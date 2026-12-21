"""Reads one directory tree of logs for the web viewer.

:class:`Archive` keeps an inventory of the ``.hudini.jsonl.gz`` logs in a
directory tree. It answers the questions of the archive page: which videos
exist, their summaries, and which entries match a query. A scan reads only the
first and last lines of each file. This module does not import torch or
paddleocr.
"""

import gzip
import logging
import math
import os
import threading
import zlib
from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path

import msgspec

from hudini.catalog import Catalog
from hudini.corrections import correct, rules_from_settings
from hudini.index import ArchiveIndex
from hudini.schema import (
    APPENDIX_MARK,
    FOOTER_MARK,
    LOG_VERSION,
    Engine,
    Footer,
    Header,
    decode_appendix,
    decode_footer,
    decode_header,
)
from hudini.search import (
    OPT_IN_KINDS,
    Run,
    Token,
    names_kind,
    parse_query,
    run_matches,
    run_matches_any,
)
from hudini.storage import load, tail_lengths
from hudini.views import (
    Interval,
    LaneName,
    Summary,
    fold_runs,
    fold_text,
    interval_view,
    intervals_from_appendix,
)

logger = logging.getLogger(__name__)

LOG_SUFFIX = ".hudini.jsonl.gz"
PARTIAL_LOG_SUFFIX = ".hudini.jsonl.partial"
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".avi")
TAIL_WINDOW_BYTES = 2**20
HEAD_PROBE_BYTES = 2**16
SCAN_WORKERS = 8
STRIP_BINS = 240
STRIP_ACTIVE_LEVELS = 3
MAX_HIT_TIMES = 400


class EntryState(StrEnum):
    """What the archive knows about one log."""

    COMPLETE = "complete"
    RUNNING = "running"
    OUTDATED = "outdated"


# The lanes whose runs a search can match, and the kind each reads as.
SEARCH_LANES: dict[str, str] = {
    LaneName.INSTRUMENT: "instrument",
    LaneName.PEDAL_YELLOW: "pedal",
    LaneName.PEDAL_BLUE: "pedal",
    LaneName.POPUP: "popup",
    LaneName.BANNER: "banner",
    LaneName.LASER: "laser",
    LaneName.NO_UI: "noui",
    LaneName.OFFSCREEN: "offscreen",
    LaneName.TOOL_ASSOCIATION: "association",
}
# The label of an event whose kind says it all, as the timeline page
# words it.
FIXED_LABELS = {
    "laser": "Laser on",
    "noui": "No interface",
    "association": "Tool association",
    "warning": "Warning",
}
SYSTEM_MESSAGE_TYPE = "system_message"
CAMERA_NAME = "endoscope"
CONTROL_GAP_S = 1.0
"""Two periods under control with a gap of this length or less are one period.
The status reading can stop for a moment while the surgeon keeps control of an
arm. The timeline page joins these periods with the same rule."""


@dataclass(frozen=True, slots=True)
class RunGroup:
    """The runs of one video that are the same event at different times.

    One run of the group represents all of them. The group also holds the start
    and the end of each run, in the order of the video. If the stored run has
    no end, the end is NaN.
    """

    run: Run
    starts: array
    ends: array


def _grouped(rows: list[list]) -> list[RunGroup]:
    """Stored runs (see :meth:`hudini.search.Run.to_wire`) as groups of
    the same event."""
    groups: dict[tuple, RunGroup] = {}
    for row in rows:
        kind, arm, value, start, instrument, pedal, end = row
        key = (kind, arm, value, instrument, pedal)
        group = groups.get(key)
        if group is None:
            group = groups[key] = RunGroup(
                Run(kind, arm, value, start, instrument, pedal, end), array("d"), array("d")
            )
        group.starts.append(start)
        group.ends.append(float("nan") if end is None else end)
    return list(groups.values())


@dataclass(frozen=True, slots=True)
class Hits:
    """The hits of a query inside one video.

    Attributes:
        count: the number of interval runs that match.
        times: the start of each run that matches, in seconds, from first to
            last. At most ``MAX_HIT_TIMES`` entries, spread evenly.
        ends: the end of each of those runs, in the order of ``times``, or None
            where the index does not know it yet.
        arms: the arm of each of those runs, or None for a run that is on no
            arm.
    """

    count: int
    times: tuple[float, ...]
    ends: tuple[float | None, ...] = ()
    arms: tuple[int | None, ...] = ()


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    """One log in the archive, as the archive page shows it.

    Attributes:
        name: the path of the log inside the archive without the log suffix, in
            POSIX form. This name identifies the log in the full archive.
        state: COMPLETE for a sealed log with a current summary, RUNNING for a
            partial log, OUTDATED for a sealed log whose summary version is not
            current.
        summary: the typed summary for a COMPLETE entry, and None for other
            entries.
        progress: the parsed fraction, 0-1, for a RUNNING entry with a known
            video duration, and None for other entries.
    """

    name: str
    path: Path
    state: EntryState
    header: Header
    footer: Footer | None = None
    summary: Summary | None = None
    progress: float | None = None


def log_locale(header: Header) -> str:
    """The catalog locale that hudini used to parse the log.

    It is ``en`` if the log does not record a locale.
    """
    catalog_engine = header.engines.get(Engine.CATALOG)
    if catalog_engine is None or catalog_engine.locale is None:
        return "en"
    return catalog_engine.locale


def _head_line(head: bytes) -> bytes | None:
    """The first decompressed line in a gzip head probe.

    It is None if the probe stops before a newline.
    """
    decompressor = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
    text = decompressor.decompress(head)
    newline = text.find(b"\n")
    if newline < 0:
        return None
    return text[:newline]


def _edge_lines(path: Path) -> tuple[bytes, bytes, bytes]:
    """Line 1 and the last two lines that are not empty.

    This function does not parse the body.

    A ``.gz`` file with a tail pointer costs three small reads. The first read
    is the head probe. Then one seek reads the footer member, and one seek
    reads the appendix member. A ``.gz`` file without a tail pointer costs one
    streaming decompression pass. For a plain path (the ``.partial`` form), the
    function reads only the head and a tail window. If a line is not there, the
    result for that line is empty bytes.
    """
    if path.suffix == ".gz":
        with path.open("rb") as file:
            head = file.read(HEAD_PROBE_BYTES)
            lengths = tail_lengths(head)
            first = _head_line(head) if lengths is not None else None
            if lengths is not None and first is not None:
                appendix_length, footer_length = lengths
                size = file.seek(0, os.SEEK_END)
                file.seek(size - footer_length)
                last = gzip.decompress(file.read(footer_length)).strip()
                second_last = b""
                if appendix_length:
                    file.seek(size - footer_length - appendix_length)
                    second_last = gzip.decompress(file.read(appendix_length)).strip()
                return first, second_last, last
        first = b""
        second_last = b""
        last = b""
        with gzip.open(path, "rb") as file:
            for line in file:
                if not line.strip():
                    continue
                if not first:
                    first = line
                second_last = last
                last = line
        return first, second_last, last
    with path.open("rb") as file:
        first = file.readline()
        file.seek(0, os.SEEK_END)
        size = file.tell()
        window = min(size, TAIL_WINDOW_BYTES)
        file.seek(size - window)
        chunk = file.read(window)
    lines = [line for line in chunk.splitlines() if line.strip()]
    if window < size and lines:
        lines = lines[1:]
    last = lines[-1] if lines else b""
    second_last = lines[-2] if len(lines) >= 2 else b""
    if not first.strip():
        first = b""
    return first, second_last, last


def _maybe_footer(line: bytes) -> Footer | None:
    entry = msgspec.json.decode(line)
    if isinstance(entry, dict) and entry.get("hudini") == FOOTER_MARK:
        return decode_footer(line)
    return None


def _cached_intervals(second_last: bytes) -> list[Interval] | None:
    """The appendix intervals from the second-to-last line.

    It is None if this line is not an appendix or if its version is not
    current.
    """
    if not second_last:
        return None
    entry = msgspec.json.decode(second_last)
    if not (isinstance(entry, dict) and entry.get("hudini") == APPENDIX_MARK):
        return None
    return intervals_from_appendix(decode_appendix(second_last))


def _maybe_time_s(line: bytes) -> float | None:
    """The ``t`` of an observation line, or None if the line is not an
    observation line. The parse can still write to the tail of a partial file,
    so the last line can be incomplete."""
    try:
        entry = msgspec.json.decode(line)
    except msgspec.DecodeError:
        return None
    if isinstance(entry, dict) and isinstance(entry.get("t"), (int, float)):
        return float(entry["t"])
    return None


class ArchiveUnavailable(OSError):
    """hudini cannot read the folder of the archive.

    For example, the network share is not available, the drive is unmounted, or
    someone moved the folder.
    """


class _NotYet(Exception):
    """A log without a header.

    Its parse started a short time ago and did not write the header yet.
    """


_READ_ERRORS = (OSError, EOFError, zlib.error, ValueError, msgspec.MsgspecError)
"""The exceptions that a read of a damaged, foreign, or missing log can raise.
"""


def _why_unreadable(error: Exception) -> str:
    """One short line that tells the person who looks at the archive why a log
    is not in the listing."""
    if isinstance(error, PermissionError):
        return "no permission to read it"
    if isinstance(error, FileNotFoundError):
        return "a link to a file that does not exist"
    if isinstance(error, (EOFError, zlib.error, gzip.BadGzipFile)):
        return "the file is damaged or cut off"
    if isinstance(error, OSError):
        return f"it cannot be read ({error.strerror or error})"
    text = str(error)
    if text.startswith("unsupported log version"):
        return f"written by another hudini version ({text.split(';')[0].removeprefix('unsupported ')}, this one reads log version {LOG_VERSION})"
    return "not a hudini log, or a damaged one"


class Archive:
    """A reader over one directory tree of logs, with an inventory.

    The archive finds logs only in :meth:`scan`. This method walks the tree and
    rebuilds the inventory. :meth:`entries` and :meth:`search` read the
    inventory and do not touch the filesystem. The archive memoizes the reads
    of each file across scans, keyed by name, mtime, and size.

    With an ``index``, these reads also stay after the process stops. A new
    ``Archive`` on the same index lists the directory from a walk alone. It
    serves strips and hits and opens no log. Without an index, the archive
    writes nothing.
    """

    def __init__(self, directory: Path | str, index: ArchiveIndex | None = None) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.index = index
        self._memo: dict[str, tuple[tuple[float, int], ArchiveEntry]] = {}
        self._inventory: list[ArchiveEntry] = []
        self._scan_lock = threading.Lock()
        self._intervals: dict[str, tuple[tuple[float, int], list[Interval]]] = {}
        self._catalogs: dict[str, Catalog] = {}
        self._runs: dict[str, tuple[tuple[float, int], dict, list[RunGroup]]] = {}
        # The logs a scan could not list, by name, with the reason and the
        # size and date it judged. An unchanged one is not read again.
        self._broken: dict[str, tuple[tuple[float, int], str]] = {}
        self.unreadable: dict[str, str] = {}
        """The logs that the last scan was not able to list, by path in the
        archive. Each log has the reason."""
        self.unavailable: str | None = None
        """Why the last scan was not able to read the folder, or None. If it is
        not None, the inventory stays the inventory from the scan before."""

    def restore(self) -> bool:
        """Fill the inventory from the index alone.

        This method touches no file.

        The inventory then shows what the last scan found, and a later
        :meth:`scan` corrects it. On a network share, the request for the size
        and date of each file takes most of the time of a scan. This method
        gives a listing immediately instead of after half a minute.

        Returns:
            Whether the index held logs. Without an index, or with an empty
                index, the inventory does not change.
        """
        if self.index is None:
            return False
        indexed = self.index.logs()
        if not indexed:
            return False
        found = []
        for relative, known in indexed.items():
            try:
                entry = self._entry_from_lines(
                    self.directory / relative, relative, known.first, known.last
                )
            except _READ_ERRORS:
                # The scan judges the file itself.
                continue
            self._memo[relative] = (known.key, entry)
            found.append(entry)
        found.sort(key=lambda entry: entry.name)
        self._inventory = found
        return True

    @property
    def scanning(self) -> bool:
        """Whether a scan runs at this moment."""
        return self._scan_lock.locked()

    def scan(self) -> list[ArchiveEntry]:
        """Walk the tree and rebuild the inventory.

        The scan finds every log in the directory and in its subfolders. It
        reads the edges of new and changed files on a thread pool. Only one
        scan runs at a time. If a call arrives while another scan runs, the
        call waits for that scan and returns its inventory.
        """
        if not self._scan_lock.acquire(blocking=False):
            with self._scan_lock:
                return self._inventory
        try:
            self._inventory = self._walk()
            self.unavailable = None
        except ArchiveUnavailable as error:
            # Keep the last inventory, and the index as it is: the logs
            # are not gone, the folder is out of reach for now.
            self.unavailable = str(error)
            logger.warning("%s", error)
        finally:
            self._scan_lock.release()
        return self._inventory

    def _walk(self) -> list[ArchiveEntry]:
        """Walk the tree and return the inventory that it finds.

        The walk leaves out a log that it cannot list and names the log in
        :attr:`unreadable`. It lists every other log. A subfolder that the walk
        cannot read keeps the logs that it held at the last scan. The walk
        follows links to logs, but not links to folders. A link to a folder can
        show the same logs two times, or make a loop that does not end.

        Raises:
            ArchiveUnavailable: the walk cannot read the folder itself.
        """
        try:
            with os.scandir(self.directory):
                pass
        except OSError as error:
            raise ArchiveUnavailable(
                f"the folder {self.directory} cannot be read ({error.strerror or error})"
            ) from error
        found: list[ArchiveEntry] = []
        unread: list[tuple[Path, str, tuple[float, int]]] = []
        unreadable: dict[str, str] = {}
        indexed = self.index.logs() if self.index is not None else {}
        seen: set[str] = set()
        out_of_reach: list[str] = []

        def note(error: OSError) -> None:
            if error.filename is None:
                return
            relative = Path(error.filename).relative_to(self.directory).as_posix()
            if relative == ".":
                raise ArchiveUnavailable(
                    f"the folder {self.directory} cannot be read ({error.strerror or error})"
                ) from error
            out_of_reach.append(relative)
            unreadable[f"{relative}/"] = f"the folder cannot be read ({error.strerror or error})"

        for parent, _subdirectories, files in os.walk(self.directory, onerror=note):
            for file_name in files:
                if not file_name.endswith((LOG_SUFFIX, PARTIAL_LOG_SUFFIX)):
                    continue
                path = Path(parent) / file_name
                relative = path.relative_to(self.directory).as_posix()
                try:
                    stat = path.stat()
                except FileNotFoundError as error:
                    # Gone since the folder was listed, or a link to
                    # nothing.
                    if path.is_symlink():
                        unreadable[relative] = _why_unreadable(error)
                    continue
                except OSError as error:
                    unreadable[relative] = _why_unreadable(error)
                    continue
                seen.add(relative)
                key = (stat.st_mtime, stat.st_size)
                memoized = self._memo.get(relative)
                if memoized is not None and memoized[0] == key:
                    found.append(memoized[1])
                    continue
                broken = self._broken.get(relative)
                if broken is not None and broken[0] == key:
                    unreadable[relative] = broken[1]
                    continue
                known = indexed.get(relative)
                if known is not None and known.key == key:
                    # The index holds this very file's edge lines: no read.
                    try:
                        entry = self._entry_from_lines(path, relative, known.first, known.last)
                    except _READ_ERRORS:
                        unread.append((path, relative, key))
                        continue
                    self._memo[relative] = (key, entry)
                    found.append(entry)
                    continue
                unread.append((path, relative, key))
        # A folder out of reach keeps what it held: its logs are not
        # gone, only unreachable for now.
        for folder in out_of_reach:
            for relative, (key, entry) in list(self._memo.items()):
                if relative.startswith(f"{folder}/") and relative not in seen:
                    seen.add(relative)
                    found.append(entry)
            for relative in indexed:
                if relative.startswith(f"{folder}/"):
                    seen.add(relative)
        if unread:
            fresh: list[tuple[str, tuple[float, int], bytes, bytes]] = []
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
                read = pool.map(lambda task: self._try_entry(task[0], task[1]), unread)
                for (_path, relative, key), (entry, lines, problem) in zip(
                    unread, read, strict=True
                ):
                    if entry is None:
                        self._memo.pop(relative, None)
                        if problem is not None:
                            self._broken[relative] = (key, problem)
                            unreadable[relative] = problem
                        continue
                    self._broken.pop(relative, None)
                    self._memo[relative] = (key, entry)
                    found.append(entry)
                    # A running parse changes with every line: never stored.
                    if entry.state is not EntryState.RUNNING and lines is not None:
                        fresh.append((relative, key, *lines))
            if self.index is not None:
                self.index.put(fresh)
        if self.index is not None:
            self.index.forget([name for name in indexed if name not in seen])
        for relative in [name for name in self._memo if name not in seen]:
            del self._memo[relative]
        self.unreadable = dict(sorted(unreadable.items()))
        if unreadable:
            logger.warning(
                "could not list %d %s", len(unreadable), "log" if len(unreadable) == 1 else "logs"
            )
        found.sort(key=lambda entry: entry.name)
        return found

    def _try_entry(
        self, path: Path, relative: str
    ) -> tuple["ArchiveEntry | None", tuple[bytes, bytes] | None, str | None]:
        """Read the edges of one log.

        Return its entry and the lines that the function read, or the reason
        why the listing cannot include the log. If the parse did not write the
        header yet, the result has no entry and no reason. The listing includes
        the log when it has a header.
        """
        try:
            first, last = self._read_lines(path)
            if not first.strip():
                if path.name.endswith(PARTIAL_LOG_SUFFIX):
                    raise _NotYet
                raise EOFError("empty")
            return self._entry_from_lines(path, relative, first, last), (first, last), None
        except _NotYet:
            return None, None, None
        except _READ_ERRORS as error:
            logger.debug("cannot list %s: %s", relative, error)
            return None, None, _why_unreadable(error)

    def entries(self) -> list[ArchiveEntry]:
        """The inventory of the last scan, sorted by name.

        It is empty before the first :meth:`scan`. It reads no file.
        """
        return self._inventory

    def lists(self, name: str) -> bool:
        """Whether the inventory holds a finished log named ``name``.

        It reads no file, because on a network share each request to the folder
        costs a round trip.
        """
        return f"{name}{LOG_SUFFIX}" in self._memo

    def search(self, query: str) -> list[ArchiveEntry]:
        """The inventory entries that match ``query``, in the order of the
        inventory. An empty query matches all entries. See :meth:`find`."""
        return [entry for entry, _hits in self.find(query)]

    def find(self, query: str) -> list[tuple[ArchiveEntry, "Hits | None"]]:
        """The entries that match ``query``, each with its hits.

        The query uses the filter language of the timeline page (see
        :mod:`hudini.search`). The archive applies the query to the events of
        each video. A video matches if at least one of its events matches, and
        its hits are those events. As a result, the count equals the number of
        events that the timeline page lists when the video opens with the same
        filter.

        The file name also takes part. A ``name:`` token must be part of the
        name. A plain word that is part of the name matches without an event.
        If the name alone matches all tokens of an entry, the entry has no hits
        (None). A parse that is not finished has no events yet, so the search
        finds it only by its name.

        A negated token excludes a full video. ``-pedal:fire`` lists the videos
        without a FIRE press. ``-name:test`` lists the videos whose name does
        not contain "test". If only negated tokens find a video, the video has
        no hits.
        """
        tokens = parse_query(query)
        found: list[tuple[ArchiveEntry, Hits | None]] = []
        # An archive repeats itself: the same press of the same pedal
        # on the same instrument, thousands of times. Each distinct
        # event is judged once per search.
        verdicts: dict[tuple, bool] = {}
        excluded: dict[tuple, bool] = {}
        for entry in self._inventory:
            name = fold_text(entry.name)
            wanted = [token for token in tokens if not token.negated]
            banned = [token for token in tokens if token.negated]
            if any(token.field == "name" and token.text not in name for token in wanted):
                continue
            # A negated name, or a negated plain word the name holds.
            if any(token.field in ("name", None) and token.text in name for token in banned):
                continue
            asked = [
                token
                for token in wanted
                if token.field != "name" and not (token.field is None and token.text in name)
            ]
            banned = [token for token in banned if token.field != "name"]
            if entry.state is EntryState.RUNNING:
                if not asked:
                    found.append((entry, None))
                continue
            try:
                if banned and self._holds_any(entry, banned, excluded):
                    continue
                if not asked:
                    found.append((entry, None))
                    continue
                hits = self._hits(entry, asked, verdicts)
            except _READ_ERRORS:
                # The log changed, vanished or broke since the scan:
                # it answers no search until the next scan judges it.
                logger.warning("could not search %s", entry.name)
                continue
            if hits.count:
                found.append((entry, hits))
        return found

    def intervals(self, name: str) -> list[Interval]:
        """The intervals of one video, with the corrections of the log applied
        and repeated readings joined (see :func:`hudini.views.fold_runs`).

        All that the viewer shows and counts comes from this method. As a
        result, the archive page and the timeline page agree on what an event
        is.

        A log with a current appendix gives its cached intervals in one tail
        read. For all other logs, the method derives the intervals from the
        body. The method memoizes the results by name, mtime, and size.

        Raises:
            FileNotFoundError: no finished log named ``name``.
        """
        path = self.directory / f"{name}{LOG_SUFFIX}"
        stat = path.stat()
        key = (stat.st_mtime, stat.st_size)
        memoized = self._intervals.get(name)
        if memoized is not None and memoized[0] == key:
            return memoized[1]
        _first, second_last, _last = _edge_lines(path)
        intervals = _cached_intervals(second_last)
        if intervals is None:
            log = load(path)
            catalog = self._catalog(log_locale(log.header))
            patches = correct(log, rules_from_settings(log.header.corrections), catalog)
            intervals = interval_view(log, patches, catalog)
        intervals = fold_runs(intervals)
        self._intervals[name] = (key, intervals)
        return intervals

    def strip(self, name: str, bins: int = STRIP_BINS) -> dict:
        """The instrument timeline of one video, reduced to ``bins`` columns.

        The archive page draws one small strip per row from this result. Each
        arm lists runs ``[first_bin, bin_count, name_index, level]``. A run
        gives the instrument that covers most of each bin. It also gives how
        much of the bin the arm was under surgeon control, from 0 (none) to
        ``STRIP_ACTIVE_LEVELS`` (all).

        ``names`` holds the instrument names that the ``name_index`` values
        point to. An arm that holds the camera gets the name ``CAMERA_NAME``.
        ``no_ui`` lists the spans without an interface as ``[start_s, end_s]``.

        Raises:
            FileNotFoundError: no finished log named ``name``.
        """
        if bins != STRIP_BINS:
            return self._strip_of(self.intervals(name), bins)
        return self._derived(name)[0]

    def strip_json(self, name: str) -> bytes:
        """The strip of :meth:`strip` at its default width, as JSON text.

        If the index has stored text for the strip, the method returns that
        text unchanged, because a page asks for hundreds of strips.

        Raises:
            FileNotFoundError: no finished log named ``name``.
        """
        listed = self._memo.get(f"{name}{LOG_SUFFIX}")
        if self.index is not None and listed is not None:
            stored = self.index.strip_json(f"{name}{LOG_SUFFIX}", listed[0])
            if stored is not None:
                return stored
        return msgspec.json.encode(self.strip(name))

    def _derived(self, name: str, *, again: bool = False) -> tuple[dict, list["RunGroup"]]:
        """The strip and the searchable runs of one log.

        If the index holds them for this version of the file, they come from
        the index. If not, the method derives them from the intervals. With an
        index, it also stores them for the next time. With ``again``, the
        method derives them from the intervals and ignores the stored data.

        The runs come in groups, because a video has the same event hundreds of
        times and a search examines each different event once.
        """
        memoized = None if again else self._runs.get(name)
        relative = f"{name}{LOG_SUFFIX}"
        # Reuse the scan's size and date: on a network share each stat
        # is a round trip.
        listed = self._memo.get(relative)
        if listed is not None:
            key = listed[0]
        else:
            stat = (self.directory / relative).stat()
            key = (stat.st_mtime, stat.st_size)
        if memoized is not None and memoized[0] == key:
            return memoized[1], memoized[2]
        stored = None
        if self.index is not None and not again:
            stored = self.index.derived(relative, key)
        if stored is not None:
            strip, rows = stored
        else:
            intervals = self.intervals(name)
            strip = self._strip_of(intervals, STRIP_BINS)
            rows = [run.to_wire() for run in self._runs_of(intervals, self._types(name))]
            if self.index is not None:
                self.index.put_derived(relative, key, strip, rows)
        runs = _grouped(rows)
        self._runs[name] = (key, strip, runs)
        return strip, runs

    def _types(self, name: str) -> dict[str, str]:
        """The class of each instrument in one log's summary, by name."""
        memoized = self._memo.get(f"{name}{LOG_SUFFIX}")
        if memoized is None or memoized[1].summary is None:
            return {}
        return {use.name: use.type for use in memoized[1].summary.instruments}

    def _runs_of(self, intervals: list[Interval], types: dict[str, str]) -> list[Run]:
        """The searchable events of one video, the same as the timeline page
        makes them. Each event has the instrument that was on its arm. A system
        message in the name field counts as a popup. The arm that holds the
        camera counts as an instrument."""
        mounts: dict[int, list[tuple[float, float, str]]] = {}
        runs: list[Run] = []
        for interval in intervals:
            if interval.arm is None:
                continue
            if interval.lane == LaneName.ROLE and interval.value == "camera":
                mounts.setdefault(interval.arm, []).append(
                    (interval.start_s, interval.end_s, CAMERA_NAME)
                )
            elif (
                interval.lane == LaneName.INSTRUMENT
                and interval.value
                and types.get(interval.value) != SYSTEM_MESSAGE_TYPE
            ):
                mounts.setdefault(interval.arm, []).append(
                    (interval.start_s, interval.end_s, interval.value)
                )
        for arm, spans in mounts.items():
            spans.sort()
            for start_s, end_s, name in spans:
                runs.append(Run("instrument", arm, name, start_s, instrument=name, end_s=end_s))
        runs.extend(self._control_runs(intervals, mounts))

        def mounted(arm: int | None, at_s: float) -> str | None:
            for start_s, end_s, name in mounts.get(arm, []) if arm is not None else []:
                if start_s <= at_s < end_s:
                    return name
            return None

        for interval in intervals:
            kind = SEARCH_LANES.get(interval.lane)
            value = interval.value
            if interval.lane == LaneName.STATUS:
                kind = "warning" if value == "warning" else None
            if kind is None:
                continue
            pedal = None
            if kind == "instrument":
                if not value or types.get(value) != SYSTEM_MESSAGE_TYPE:
                    continue
                kind = "popup"
            elif kind == "pedal":
                pedal = "yellow" if interval.lane == LaneName.PEDAL_YELLOW else "blue"
                value = value or f"{pedal} press"
            elif kind in ("popup", "banner"):
                if not value:
                    continue
            elif kind == "offscreen":
                value = f"Off-screen, bar {value}" if value else "Off-screen"
            else:
                value = FIXED_LABELS[kind]
            runs.append(
                Run(
                    kind,
                    interval.arm,
                    value,
                    interval.start_s,
                    instrument=mounted(interval.arm, interval.start_s),
                    pedal=pedal,
                    end_s=interval.end_s,
                )
            )
        runs.sort(key=lambda run: run.start_s)
        return runs

    def enrich(self, progress: Callable[[int, int], None] | None = None) -> int:
        """Derive and store the strip and runs of each indexed log that does
        not have them or holds them in an older form. Then later strips and
        searches open no log.

        The method calls ``progress(done, total)`` after each log. It returns
        the number of derived logs. Without an index, this method does nothing,
        because the results do not stay after the call.
        """
        if self.index is None:
            return 0
        pending = self.index.pending()
        for done, relative in enumerate(pending, start=1):
            try:
                self._derived(relative.removesuffix(LOG_SUFFIX), again=True)
            except (OSError, ValueError, msgspec.MsgspecError):
                # A log that vanished or cannot be read stays pending.
                # The listing already shows what is known about it.
                logger.warning("could not index %s", relative)
            if progress is not None:
                progress(done, len(pending))
        return len(pending)

    def warm(self) -> None:
        """Load the stored strip and runs of each log into memory, so that the
        first search does not wait for them. This method reads only the index.
        It leaves a log without current data in the index to :meth:`enrich`."""
        if self.index is None:
            return
        for entry in list(self._inventory):
            if entry.state is EntryState.RUNNING or entry.name in self._runs:
                continue
            relative = f"{entry.name}{LOG_SUFFIX}"
            listed = self._memo.get(relative)
            if listed is None:
                continue
            stored = self.index.derived(relative, listed[0])
            if stored is not None:
                self._runs[entry.name] = (listed[0], stored[0], _grouped(stored[1]))

    def _control_runs(
        self, intervals: list[Interval], mounts: dict[int, list[tuple[float, float, str]]]
    ) -> list[Run]:
        """One run for each period that an arm is under the control of the
        surgeon, with the name of the instrument on the arm. The arm of the
        camera gets the name ``CAMERA_NAME``. A period ends where the
        instrument changes."""
        driven: dict[int, list[tuple[float, float]]] = {}
        for interval in intervals:
            if (
                interval.arm is not None
                and interval.lane == LaneName.STATUS
                and interval.value in ("active", "warning")
            ):
                driven.setdefault(interval.arm, []).append((interval.start_s, interval.end_s))
        runs: list[Run] = []
        for arm, spans in driven.items():
            # The camera wins where the arm also names an instrument,
            # as on the timeline page.
            held = sorted(mounts.get(arm, []), key=lambda mount: mount[2] != CAMERA_NAME)
            pieces: list[tuple[float, float, str]] = []
            for start_s, end_s in sorted(spans):
                edges = {start_s, end_s}
                for mount_start, mount_end, _name in held:
                    edges.update(
                        edge for edge in (mount_start, mount_end) if start_s < edge < end_s
                    )
                ordered = sorted(edges)
                for left, right in pairwise(ordered):
                    middle = (left + right) / 2
                    name = next((name for a, b, name in held if a <= middle < b), None)
                    if name is not None:
                        pieces.append((left, right, name))
            joined: list[list] = []
            for left, right, name in pieces:
                last = joined[-1] if joined else None
                if last and last[2] == name and left - last[1] <= CONTROL_GAP_S:
                    last[1] = right
                else:
                    joined.append([left, right, name])
            runs.extend(
                Run("control", arm, name, left, instrument=name, end_s=right)
                for left, right, name in joined
            )
        return runs

    def _strip_of(self, intervals: list[Interval], bins: int) -> dict:
        duration = max((interval.end_s for interval in intervals), default=0.0)
        if duration <= 0:
            return {"bins": bins, "duration_s": 0.0, "names": [], "arms": [], "no_ui": []}
        width = duration / bins
        names: list[str] = []
        name_index: dict[str, int] = {}
        mounted: dict[int, list[dict[int, float]]] = {}
        active: dict[int, list[float]] = {}
        shown: set[int] = set()

        def spread(start_s: float, end_s: float) -> list[tuple[int, float]]:
            first = min(bins - 1, int(start_s / width))
            last = min(bins - 1, int(end_s / width))
            return [
                (index, min(end_s, (index + 1) * width) - max(start_s, index * width))
                for index in range(first, last + 1)
            ]

        for interval in intervals:
            if interval.arm is None:
                continue
            if interval.lane == LaneName.INSTRUMENT and interval.value:
                label = interval.value
            elif interval.lane == LaneName.ROLE and interval.value == "camera":
                label = CAMERA_NAME
            elif interval.lane == LaneName.STATUS:
                # A tile with a status is a tile the interface showed,
                # with or without an instrument on its arm.
                shown.add(interval.arm)
                if interval.value in ("active", "warning"):
                    levels = active.setdefault(interval.arm, [0.0] * bins)
                    for index, seconds in spread(interval.start_s, interval.end_s):
                        levels[index] += seconds
                continue
            else:
                continue
            if label not in name_index:
                name_index[label] = len(names)
                names.append(label)
            columns = mounted.setdefault(interval.arm, [{} for _ in range(bins)])
            # The camera role outranks an instrument reading on the same arm.
            weight = 2.0 if label == CAMERA_NAME else 1.0
            for index, seconds in spread(interval.start_s, interval.end_s):
                column = columns[index]
                column[name_index[label]] = column.get(name_index[label], 0.0) + seconds * weight

        # Every arm whose tile the interface showed gets a row, also one
        # that never held an instrument: its row is empty. A strip with
        # two rows would read as two tiles found, when four were there
        # and two were empty.
        arms = []
        for arm in sorted(shown | set(mounted)):
            levels = active.get(arm, [0.0] * bins)
            runs: list[list[int]] = []
            for index, column in enumerate(mounted.get(arm, [])):
                if not column:
                    continue
                winner = max(column, key=lambda key: column[key])
                share = min(1.0, levels[index] / width)
                level = 0 if share <= 0 else max(1, round(share * STRIP_ACTIVE_LEVELS))
                last = runs[-1] if runs else None
                if last and last[0] + last[1] == index and last[2] == winner and last[3] == level:
                    last[1] += 1
                else:
                    runs.append([index, 1, winner, level])
            arms.append({"arm": arm, "runs": runs})
        no_ui = [
            [interval.start_s, interval.end_s]
            for interval in intervals
            if interval.lane == LaneName.NO_UI
        ]
        return {
            "bins": bins,
            "duration_s": round(duration, 3),
            "names": names,
            "arms": arms,
            "no_ui": no_ui,
        }

    def pedal_labels(self, entry: ArchiveEntry) -> dict[str, dict[str, tuple[str, ...]]]:
        """The pedal labels of each instrument in the summary of an entry, by
        instrument name and pedal color. They come from the catalog of the
        locale of the log. The result leaves out instruments without pedal
        facts."""
        if entry.summary is None:
            return {}
        catalog = self._catalog(log_locale(entry.header))
        labels = {}
        for use in entry.summary.instruments:
            found = catalog.pedal_labels(use.name)
            if found is not None:
                labels[use.name] = found
        return labels

    def hits(self, entry: ArchiveEntry, query: str) -> Hits | None:
        """The hits of ``query`` inside one entry: the events that match the
        query, as the timeline page lists them.

        The method returns None if the query has no token that an event can
        match (it is empty, or it only names the file). It also returns None if
        the entry is a parse that is not finished.
        """
        asked = [token for token in parse_query(query) if token.field != "name"]
        if all(token.negated for token in asked) or entry.state is EntryState.RUNNING:
            return None
        return self._hits(entry, asked, {})

    def _holds_any(
        self, entry: ArchiveEntry, tokens: list[Token], verdicts: dict[tuple, bool]
    ) -> bool:
        """Whether any event of one video matches any of ``tokens``."""
        types = self._types(entry.name)
        types.setdefault(CAMERA_NAME, CAMERA_NAME)
        for group in self._derived(entry.name)[1]:
            run = group.run
            key = (
                run.kind,
                run.arm,
                run.value,
                run.instrument,
                run.pedal,
                types.get(run.value),
                types.get(run.instrument) if run.instrument else None,
            )
            verdict = verdicts.get(key)
            if verdict is None:
                verdict = verdicts[key] = run_matches_any(run, tokens, types)
            if verdict:
                return True
        return False

    def _hits(self, entry: ArchiveEntry, tokens: list[Token], verdicts: dict[tuple, bool]) -> Hits:
        types = self._types(entry.name)
        types.setdefault(CAMERA_NAME, CAMERA_NAME)
        # A kind that is off until asked for answers only a query that
        # names it, as the timeline page lists it only then.
        left_out = {kind for kind in OPT_IN_KINDS if not names_kind(tokens, kind)}
        matched: list[RunGroup] = []
        for group in self._derived(entry.name)[1]:
            run = group.run
            if run.kind in left_out:
                continue
            # What a verdict depends on: the event without its moment,
            # and the classes of the instruments it names.
            key = (
                run.kind,
                run.arm,
                run.value,
                run.instrument,
                run.pedal,
                types.get(run.value),
                types.get(run.instrument) if run.instrument else None,
            )
            verdict = verdicts.get(key)
            if verdict is None:
                verdict = verdicts[key] = run_matches(run, tokens, types)
            if verdict:
                matched.append(group)
        if not matched:
            return Hits(count=0, times=(), ends=(), arms=())
        if len(matched) == 1:
            group = matched[0]
            hits = list(zip(group.starts, group.ends, [group.run.arm] * len(group.starts)))
        else:
            # Each group is in the order of the video. Together they
            # are put back into it.
            hits = sorted(
                (
                    hit
                    for group in matched
                    for hit in zip(group.starts, group.ends, [group.run.arm] * len(group.starts))
                ),
                key=lambda hit: hit[0],
            )
        count = len(hits)
        if count > MAX_HIT_TIMES:
            step = count / MAX_HIT_TIMES
            hits = [hits[int(index * step)] for index in range(MAX_HIT_TIMES)]
        return Hits(
            count=count,
            times=tuple(start for start, _, _ in hits),
            ends=tuple(None if math.isnan(end) else end for _, end, _ in hits),
            arms=tuple(arm for _, _, arm in hits),
        )

    def video_path(self, name: str) -> Path | None:
        """The video file for ``name``, next to its log, or None.

        The method looks for the file name that the header of the log records.
        Then it looks for the basename of the log with a common video suffix.
        """
        memoized = self._memo.get(f"{name}{LOG_SUFFIX}") or self._memo.get(
            f"{name}{PARTIAL_LOG_SUFFIX}"
        )
        candidates = []
        if memoized is not None:
            candidates.append((self.directory / name).parent / memoized[1].header.video.filename)
        candidates.extend(self.directory / f"{name}{suffix}" for suffix in VIDEO_SUFFIXES)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _catalog(self, locale: str) -> Catalog:
        if locale not in self._catalogs:
            self._catalogs[locale] = Catalog.load(locale=locale)
        return self._catalogs[locale]

    def _read_lines(self, path: Path) -> tuple[bytes, bytes]:
        """The first and the last line of one log: the only read a
        listing needs."""
        first, _second_last, last = _edge_lines(path)
        return bytes(first), bytes(last)

    def _entry_from_lines(
        self, path: Path, relative: str, first: bytes, last: bytes
    ) -> ArchiveEntry:
        header = decode_header(first)
        name = relative.removesuffix(LOG_SUFFIX).removesuffix(PARTIAL_LOG_SUFFIX)
        footer = None if path.name.endswith(PARTIAL_LOG_SUFFIX) else _maybe_footer(last)
        if footer is None:
            return ArchiveEntry(
                name=name,
                path=path,
                state=EntryState.RUNNING,
                header=header,
                progress=self._progress(header, last),
            )
        summary = Summary.from_footer(footer)
        if summary is None:
            return ArchiveEntry(
                name=name, path=path, state=EntryState.OUTDATED, header=header, footer=footer
            )
        return ArchiveEntry(
            name=name,
            path=path,
            state=EntryState.COMPLETE,
            header=header,
            footer=footer,
            summary=summary,
        )

    def _progress(self, header: Header, last: bytes) -> float | None:
        duration = header.video.duration_s
        time_s = _maybe_time_s(last)
        if duration is None or duration <= 0 or time_s is None:
            return None
        return min(1.0, round(time_s / duration, 4))
