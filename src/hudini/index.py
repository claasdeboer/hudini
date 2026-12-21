"""A persistent index of one archive, in one SQLite file.

To list an archive, :class:`hudini.archive.Archive` reads the edge lines of
each log. To draw the strip of a log or to search it, the archive reads the
intervals of the log. With thousands of logs, these reads make each start of
``hudini serve`` slow. The index keeps the results of those reads, keyed by the
size and modification time of each log. As a result, a start reads only new or
changed logs.

The index is a cache. The logs stay the source of truth, and the next scan
builds a deleted index again. The index is in the cache directory of the user.
As a result, several people can browse one archive at the same time, and nobody
writes into the archive. This module does not import torch or paddleocr.
"""

import functools
import hashlib
import logging
import os
import sqlite3
import sys
import threading
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import msgspec

logger = logging.getLogger(__name__)

INDEX_VERSION = 5
"""The version of the table layout. If a file has another version, hudini
empties the file and builds it again. This reads every log of the archive."""

DERIVED_VERSION = 3
"""The version of the content of a stored strip and stored runs. Rows of an
older version stay usable, and hudini derives them again in the background. As
a result, a change of this value never empties the index of an archive."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS logs (
    name TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    first BLOB NOT NULL,
    last BLOB NOT NULL,
    strip BLOB,
    runs BLOB,
    derived INTEGER NOT NULL DEFAULT 1
);
"""

_encoder = msgspec.json.Encoder()


@dataclass(frozen=True, slots=True)
class IndexedLog:
    """What the index keeps about one finished log.

    Attributes:
        key: the ``(mtime, size)`` of the file when the archive read it. If the
            file has another key, the archive reads it again.
        first: the first line of the log, the header, as stored bytes.
        last: the last line of the log, the footer.
    """

    key: tuple[float, int]
    first: bytes
    last: bytes


def default_index_path(directory: Path | str) -> Path:
    """The path of the index of ``directory`` for the current user.

    The index is in a ``hudini`` folder in the cache directory of the platform.
    A hash of the resolved path of the archive gives the file name. As a
    result, two archives never share a file. ``HUDINI_CACHE_DIR`` names a
    different folder for the index.
    """
    resolved = str(Path(directory).expanduser().resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    override = os.environ.get("HUDINI_CACHE_DIR")
    if override:
        return Path(override) / f"index-{digest}.sqlite"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "hudini" / f"index-{digest}.sqlite"


class IndexUnavailable(Exception):
    """hudini cannot use the index file.

    The file is damaged, a newer hudini wrote it, or its folder is not
    writable. The archive works without the index, but it starts more slowly.
    """


def _guarded(fallback: Callable[[], object]) -> Callable:
    """Change a failure of the file into a warning and a fallback answer.

    The index is a cache. If its file breaks while the server runs (a full
    disk, or a file that is deleted or damaged from outside), the archive
    continues without the index. The current request does not fail.
    """

    def wrap(method: Callable) -> Callable:
        @functools.wraps(method)
        def guarded(self: "ArchiveIndex", *args: object, **kwargs: object) -> object:
            if self.failed is not None:
                return fallback()
            try:
                return method(self, *args, **kwargs)
            except sqlite3.Error as error:
                self.failed = str(error)
                logger.warning(
                    "the index %s stopped working (%s). hudini goes on without it", self.path, error
                )
                return fallback()

        return guarded

    return wrap


def _private_file(path: Path) -> None:
    """Make the index file readable only by its owner, before SQLite opens it.

    The index holds text from the videos, and some of this text is popup
    messages. Other users of the machine must not read it. SQLite gives its
    ``-wal`` and ``-shm`` files the mode of the main file. On Windows, the
    cache folder of the user is already private.
    """
    if not path.parent.exists():
        path.parent.mkdir(parents=True, mode=0o700)
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    for companion in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        try:
            if companion.exists() and companion.stat().st_mode & 0o077:
                companion.chmod(0o600)
        except OSError:
            logger.debug("could not narrow the mode of %s", companion)


class ArchiveIndex:
    """The index file of one archive.

    One connection serves all threads of the process, behind a lock. Another
    process on the same file waits for its turn. Each method is one short
    transaction.
    """

    def __init__(self, path: Path | str) -> None:
        """Open or create the index file.

        Raises:
            IndexUnavailable: the file is damaged, a newer hudini wrote it, or
                hudini cannot create it.
        """
        self.path = Path(path)
        self.failed: str | None = None
        """Why the open file failed, or None."""
        self._lock = threading.Lock()
        connection: sqlite3.Connection | None = None
        try:
            _private_file(self.path)
            connection = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False)
            self._connection = connection
            self._open()
        except IndexUnavailable:
            if connection is not None:
                connection.close()
            raise
        except sqlite3.DatabaseError as error:
            if connection is not None:
                connection.close()
            raise IndexUnavailable(
                f"the index {self.path} is damaged ({error}). "
                "hudini index --rebuild builds it new, or delete the file"
            ) from error
        except (sqlite3.Error, OSError) as error:
            if connection is not None:
                connection.close()
            raise IndexUnavailable(f"the index {self.path} cannot be used ({error})") from error

    def _open(self) -> None:
        # The file is a cache in the user's own cache directory: a
        # write-ahead log without a sync per commit makes many small
        # writes cheap, and a file lost to a crash is built again.
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        with self._lock, self._connection:
            self._connection.executescript(_SCHEMA)
            row = self._connection.execute(
                "SELECT value FROM meta WHERE key = 'version'"
            ).fetchone()
            if row is not None and row[0].isdigit() and int(row[0]) > INDEX_VERSION:
                raise IndexUnavailable(
                    f"the index {self.path} was written by a newer hudini. "
                    "Update hudini, or name another file with --index"
                )
            if row is None or row[0] != str(INDEX_VERSION):
                self._connection.execute("DELETE FROM logs")
                self._connection.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('version', ?)",
                    (str(INDEX_VERSION),),
                )

    def close(self) -> None:
        """Close the file. After this call, the index is not usable."""
        with self._lock:
            self._connection.close()

    @_guarded(dict)
    def logs(self) -> dict[str, IndexedLog]:
        """Every indexed log by name, without its strip and runs."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT name, mtime, size, first, last FROM logs"
            ).fetchall()
        return {
            name: IndexedLog(key=(mtime, size), first=first, last=last)
            for name, mtime, size, first, last in rows
        }

    @_guarded(lambda: None)
    def put(self, logs: list[tuple[str, tuple[float, int], bytes, bytes]]) -> None:
        """Store the edge lines of some logs, each as ``(name, key,
        first, last)``, in one transaction. A changed log loses its
        strip and runs, which belonged to the old content."""
        if not logs:
            return
        with self._lock, self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO logs (name, mtime, size, first, last, strip, runs) "
                "VALUES (?, ?, ?, ?, ?, NULL, NULL)",
                [(name, key[0], key[1], first, last) for name, key, first, last in logs],
            )

    @_guarded(lambda: None)
    def forget(self, names: list[str]) -> None:
        """Remove the logs that are no longer in the archive."""
        if not names:
            return
        with self._lock, self._connection:
            self._connection.executemany("DELETE FROM logs WHERE name = ?", [(n,) for n in names])

    @_guarded(lambda: None)
    def derived(self, name: str, key: tuple[float, int]) -> tuple[dict, list] | None:
        """The strip and the searchable runs of one log, if the index stores
        both for this exact version of the file."""
        with self._lock:
            row = self._connection.execute(
                "SELECT strip, runs FROM logs "
                "WHERE name = ? AND mtime = ? AND size = ? AND derived <= ?",
                (name, key[0], key[1], DERIVED_VERSION),
            ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            return None
        return (
            msgspec.json.decode(zlib.decompress(row[0])),
            msgspec.json.decode(zlib.decompress(row[1])),
        )

    @_guarded(lambda: None)
    def strip_json(self, name: str, key: tuple[float, int]) -> bytes | None:
        """The strip of one log as stored JSON text, if the index stores it for
        this exact version of the file. This method reads the strip without the
        larger runs."""
        with self._lock:
            row = self._connection.execute(
                "SELECT strip FROM logs WHERE name = ? AND mtime = ? AND size = ? AND derived <= ?",
                (name, key[0], key[1], DERIVED_VERSION),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return zlib.decompress(row[0])

    @_guarded(lambda: None)
    def put_derived(self, name: str, key: tuple[float, int], strip: dict, runs: list) -> None:
        """Store the strip and the searchable runs of one log.

        If the index does not hold the log at this version of the file, nothing
        occurs.
        """
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE logs SET strip = ?, runs = ?, derived = ? "
                "WHERE name = ? AND mtime = ? AND size = ? AND derived <= ?",
                (
                    zlib.compress(_encoder.encode(strip)),
                    zlib.compress(_encoder.encode(runs)),
                    DERIVED_VERSION,
                    name,
                    key[0],
                    key[1],
                    DERIVED_VERSION,
                ),
            )

    @_guarded(lambda: (0, 0))
    def progress(self) -> tuple[int, int]:
        """The number of indexed logs that hold a current strip and runs, and
        the number of all indexed logs."""
        with self._lock:
            row = self._connection.execute(
                "SELECT count(*), "
                "sum(strip IS NOT NULL AND runs IS NOT NULL AND derived >= ?) FROM logs",
                (DERIVED_VERSION,),
            ).fetchone()
        return int(row[1] or 0), int(row[0])

    @_guarded(list)
    def pending(self) -> list[str]:
        """The indexed logs whose strip and runs are missing or of an
        older version."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT name FROM logs WHERE strip IS NULL OR runs IS NULL OR derived < ? "
                "ORDER BY name",
                (DERIVED_VERSION,),
            ).fetchall()
        return [name for (name,) in rows]
