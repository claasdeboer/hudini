"""How the archive, its index and the server cope with what goes wrong
in a real archive: damaged logs, logs of other hudini versions, links,
folders that cannot be read, a share that goes away, a broken index."""

import gzip
import json
import os
import sqlite3
import sys
import threading
import zlib
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path

import pytest

from hudini import archive as archive_module
from hudini.archive import Archive, EntryState
from hudini.cli import main
from hudini.index import INDEX_VERSION, ArchiveIndex, IndexUnavailable
from hudini.web.server import ArchiveServer, make_server
from tests.test_index import _write_log

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX links and file modes")
NOT_ROOT = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads every file"
)


def _newer_log(directory: Path, stem: str) -> Path:
    """A log as a future hudini with another log format would write it."""
    good = _write_log(directory, f"{stem}_template")
    lines = gzip.decompress(good.read_bytes()).split(b"\n")
    lines[0] = lines[0].replace(b'"log_version":1', b'"log_version":2')
    good.unlink()
    path = directory / f"{stem}.hudini.jsonl.gz"
    path.write_bytes(gzip.compress(b"\n".join(lines)))
    return path


def _names(archive: Archive) -> list[str]:
    return [entry.name for entry in archive.entries()]


@pytest.fixture
def reads(monkeypatch) -> list[Path]:
    """Every log the archive opens, in order."""
    opened: list[Path] = []
    real = archive_module._edge_lines

    def spy(path: Path):
        opened.append(Path(path))
        return real(path)

    monkeypatch.setattr(archive_module, "_edge_lines", spy)
    return opened


class TestDamagedLogs:
    @pytest.mark.parametrize(
        ("content", "reason"),
        [
            (b"", "damaged or cut off"),
            (b"hello world" * 50, "damaged or cut off"),
            (gzip.compress(b"{not json\n"), "not a hudini log"),
            (gzip.compress(b'{"a": 1}\n'), "not a hudini log"),
        ],
        ids=["empty", "garbage", "bad json", "no header"],
    )
    def test_a_bad_log_is_named_and_the_rest_listed(self, tmp_path, content, reason):
        _write_log(tmp_path, "good")
        (tmp_path / "bad.hudini.jsonl.gz").write_bytes(content)
        archive = Archive(tmp_path)
        archive.scan()
        assert _names(archive) == ["good"]
        assert list(archive.unreadable) == ["bad.hudini.jsonl.gz"]
        assert reason in archive.unreadable["bad.hudini.jsonl.gz"]

    def test_a_cut_off_log_is_named(self, tmp_path):
        good = _write_log(tmp_path, "good")
        data = good.read_bytes()
        (tmp_path / "cut.hudini.jsonl.gz").write_bytes(data[: len(data) // 2])
        archive = Archive(tmp_path)
        archive.scan()
        assert _names(archive) == ["good"]
        assert "cut.hudini.jsonl.gz" in archive.unreadable

    def test_a_log_of_a_newer_hudini_says_so(self, tmp_path):
        _write_log(tmp_path, "good")
        _newer_log(tmp_path, "future")
        archive = Archive(tmp_path)
        archive.scan()
        assert _names(archive) == ["good"]
        assert "another hudini version" in archive.unreadable["future.hudini.jsonl.gz"]

    def test_a_parse_that_has_just_begun_is_neither_listed_nor_named(self, tmp_path):
        _write_log(tmp_path, "good")
        (tmp_path / "new.hudini.jsonl.partial").write_bytes(b"")
        archive = Archive(tmp_path)
        archive.scan()
        assert _names(archive) == ["good"]
        assert archive.unreadable == {}

    def test_an_unchanged_bad_log_is_not_read_again(self, tmp_path, reads):
        _write_log(tmp_path, "good")
        (tmp_path / "bad.hudini.jsonl.gz").write_bytes(b"garbage")
        archive = Archive(tmp_path)
        archive.scan()
        reads.clear()
        archive.scan()
        assert reads == []
        assert "bad.hudini.jsonl.gz" in archive.unreadable

    def test_a_repaired_log_is_listed(self, tmp_path):
        bad = tmp_path / "late.hudini.jsonl.gz"
        bad.write_bytes(b"garbage")
        archive = Archive(tmp_path)
        archive.scan()
        bad.unlink()
        _write_log(tmp_path, "late")
        archive.scan()
        assert _names(archive) == ["late"]
        assert archive.unreadable == {}

    def test_a_search_skips_a_log_that_broke_after_the_scan(self, tmp_path):
        _write_log(tmp_path, "good")
        broken = _write_log(tmp_path, "broken")
        archive = Archive(tmp_path)
        archive.scan()
        broken.write_bytes(b"garbage")
        found = archive.find("pedal:fire")
        assert [entry.name for entry, _hits in found] == ["good"]


@POSIX
class TestLinks:
    def test_a_link_to_a_log_is_listed(self, tmp_path):
        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()
        outside = _write_log(tmp_path, "outside")
        (archive_dir / "linked.hudini.jsonl.gz").symlink_to(outside)
        archive = Archive(archive_dir)
        archive.scan()
        assert _names(archive) == ["linked"]

    def test_a_link_to_nothing_is_named(self, tmp_path):
        _write_log(tmp_path, "good")
        (tmp_path / "gone.hudini.jsonl.gz").symlink_to(tmp_path / "nowhere")
        archive = Archive(tmp_path)
        archive.scan()
        assert _names(archive) == ["good"]
        assert "does not exist" in archive.unreadable["gone.hudini.jsonl.gz"]

    def test_a_link_to_a_folder_is_not_followed(self, tmp_path):
        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()
        _write_log(archive_dir, "good")
        other = tmp_path / "other"
        other.mkdir()
        _write_log(other, "far")
        (archive_dir / "other").symlink_to(other)
        # A loop as well: the walk must end.
        (archive_dir / "loop").symlink_to(archive_dir)
        archive = Archive(archive_dir)
        archive.scan()
        assert _names(archive) == ["good"]


@POSIX
@NOT_ROOT
class TestPermissions:
    def test_a_log_that_cannot_be_read_is_named(self, tmp_path):
        _write_log(tmp_path, "good")
        secret = _write_log(tmp_path, "secret")
        secret.chmod(0)
        try:
            archive = Archive(tmp_path)
            archive.scan()
        finally:
            secret.chmod(0o644)
        assert _names(archive) == ["good"]
        assert archive.unreadable["secret.hudini.jsonl.gz"] == "no permission to read it"

    def test_a_folder_that_cannot_be_read_keeps_its_logs(self, tmp_path):
        _write_log(tmp_path, "good")
        sub = tmp_path / "sub"
        sub.mkdir()
        _write_log(sub, "inner")
        index = ArchiveIndex(tmp_path.parent / f"{tmp_path.name}.sqlite")
        archive = Archive(tmp_path, index=index)
        archive.scan()
        sub.chmod(0)
        try:
            archive.scan()
        finally:
            sub.chmod(0o755)
        assert _names(archive) == ["good", "sub/inner"]
        assert "sub/" in archive.unreadable
        assert "sub/inner.hudini.jsonl.gz" in index.logs()


class TestLostFolder:
    def test_a_folder_out_of_reach_keeps_the_last_listing_and_the_index(self, tmp_path):
        archive_dir = tmp_path / "share"
        archive_dir.mkdir()
        _write_log(archive_dir, "case_001")
        index = ArchiveIndex(tmp_path / "index.sqlite")
        archive = Archive(archive_dir, index=index)
        archive.scan()
        archive_dir.rename(tmp_path / "away")
        archive.scan()
        assert _names(archive) == ["case_001"]
        assert archive.unavailable is not None
        assert "cannot be read" in archive.unavailable
        assert list(index.logs()) == ["case_001.hudini.jsonl.gz"]
        (tmp_path / "away").rename(archive_dir)
        archive.scan()
        assert archive.unavailable is None

    def test_a_log_that_vanishes_is_not_found(self, tmp_path):
        log = _write_log(tmp_path, "case_001")
        archive = Archive(tmp_path)
        archive.scan()
        log.unlink()
        with pytest.raises(FileNotFoundError):
            archive.intervals("case_001")


class TestBrokenIndex:
    def test_a_damaged_file_is_refused(self, tmp_path):
        path = tmp_path / "index.sqlite"
        path.write_bytes(b"this is no database" * 100)
        with pytest.raises(IndexUnavailable, match="damaged"):
            ArchiveIndex(path)

    def test_a_file_of_a_newer_hudini_is_refused_and_left_alone(self, tmp_path):
        path = tmp_path / "index.sqlite"
        ArchiveIndex(path).close()
        with sqlite3.connect(path) as connection:
            connection.execute(
                "UPDATE meta SET value = ? WHERE key = 'version'", (str(INDEX_VERSION + 1),)
            )
        connection.close()
        with pytest.raises(IndexUnavailable, match="newer hudini"):
            ArchiveIndex(path)
        with sqlite3.connect(path) as connection:
            (version,) = connection.execute(
                "SELECT value FROM meta WHERE key = 'version'"
            ).fetchone()
        connection.close()
        assert version == str(INDEX_VERSION + 1)

    @POSIX
    @NOT_ROOT
    def test_a_folder_that_cannot_be_written_is_refused(self, tmp_path):
        locked = tmp_path / "locked"
        locked.mkdir(mode=0o500)
        try:
            with pytest.raises(IndexUnavailable, match="cannot be used"):
                ArchiveIndex(locked / "cache" / "index.sqlite")
        finally:
            locked.chmod(0o755)

    def test_a_file_that_breaks_while_open_is_dropped(self, tmp_path, caplog):
        (tmp_path / "logs").mkdir()
        _write_log(tmp_path / "logs", "one")
        index = ArchiveIndex(tmp_path / "index.sqlite")
        archive = Archive(tmp_path / "logs", index=index)
        archive.scan()
        index._connection.close()
        assert index.logs() == {}
        assert index.failed is not None
        assert "stopped working" in caplog.text
        # The archive goes on without it.
        _write_log(tmp_path / "logs", "two")
        archive.scan()
        assert _names(archive) == ["one", "two"]
        assert index.progress() == (0, 0)

    def test_rows_of_a_newer_hudini_are_neither_read_nor_overwritten(self, tmp_path):
        index = ArchiveIndex(tmp_path / "index.sqlite")
        key = (1.0, 10)
        index.put([("a.hudini.jsonl.gz", key, b"first", b"last")])
        index.put_derived("a.hudini.jsonl.gz", key, {"strip": 1}, [])
        with index._connection:
            index._connection.execute("UPDATE logs SET derived = derived + 1")
        assert index.derived("a.hudini.jsonl.gz", key) is None
        assert index.strip_json("a.hudini.jsonl.gz", key) is None
        index.put_derived("a.hudini.jsonl.gz", key, {"strip": 2}, [])
        (strip,) = index._connection.execute("SELECT strip FROM logs").fetchone()
        assert zlib.decompress(strip) == b'{"strip":1}'


class TestIndexCommand:
    def test_a_damaged_index_says_how_to_fix_it(self, tmp_path, capsys):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "one")
        index_file = tmp_path / "index.sqlite"
        index_file.write_bytes(b"this is no database" * 100)
        assert main(["index", str(logs), "--index", str(index_file)]) == 1
        assert "--rebuild" in capsys.readouterr().err

    def test_rebuild_starts_a_fresh_file_without_the_old_write_ahead_log(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "one")
        index_file = tmp_path / "index.sqlite"
        index_file.write_bytes(b"this is no database" * 100)
        (tmp_path / "index.sqlite-wal").write_bytes(b"stale")
        assert main(["index", str(logs), "--index", str(index_file), "--rebuild"]) == 0
        assert list(ArchiveIndex(index_file).logs()) == ["one.hudini.jsonl.gz"]

    def test_unreadable_logs_are_named(self, tmp_path, capsys):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "one")
        (logs / "bad.hudini.jsonl.gz").write_bytes(b"garbage")
        assert main(["index", str(logs), "--index", str(tmp_path / "index.sqlite")]) == 0
        assert "not listed: bad.hudini.jsonl.gz" in capsys.readouterr().err


@pytest.fixture
def live(tmp_path) -> Iterator[tuple[ArchiveServer, Path]]:
    archive_dir = tmp_path / "share"
    archive_dir.mkdir()
    _write_log(archive_dir, "case_001")
    (archive_dir / "bad.hudini.jsonl.gz").write_bytes(b"garbage")
    instance = make_server(archive_dir, port=0)
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance, archive_dir
    instance.shutdown()
    thread.join(timeout=5)
    instance.server_close()


def _get(server: ArchiveServer, method: str, path: str) -> tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    connection.request(method, path)
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response.status, body


class TestServer:
    def test_the_listing_names_what_it_could_not_list(self, live):
        server, _directory = live
        status, body = _get(server, "GET", "/api/videos")
        listing = json.loads(body)
        assert status == 200
        assert [row["name"] for row in listing["videos"]] == ["case_001"]
        assert list(listing["unreadable"]) == ["bad.hudini.jsonl.gz"]
        assert listing["unreadable_count"] == 1
        assert listing["unavailable"] is None

    def test_a_lost_folder_keeps_the_listing_and_says_so(self, live, tmp_path):
        server, directory = live
        _get(server, "GET", "/api/videos")
        directory.rename(tmp_path / "away")
        status, body = _get(server, "POST", "/api/refresh")
        listing = json.loads(body)
        assert status == 200
        assert [row["name"] for row in listing["videos"]] == ["case_001"]
        assert "cannot be read" in listing["unavailable"]
        status, _body = _get(server, "GET", "/api/intervals/case_001")
        assert status == 404

    def test_the_page_names_its_archive(self, live, tmp_path):
        server, _directory = live
        _status, body = _get(server, "GET", "/")
        assert f'<meta name="hudini-archive" content="{server.archive_key}">'.encode() in body
        other = make_server(tmp_path, port=0)
        try:
            assert other.archive_key != server.archive_key
        finally:
            other.server_close()


def test_a_running_parse_with_a_header_is_still_listed(tmp_path):
    good = _write_log(tmp_path, "done")
    lines = gzip.decompress(good.read_bytes()).split(b"\n")
    (tmp_path / "busy.hudini.jsonl.partial").write_bytes(lines[0] + b"\n")
    archive = Archive(tmp_path)
    archive.scan()
    states = {entry.name: entry.state for entry in archive.entries()}
    assert states["busy"] is EntryState.RUNNING
    assert sorted(states) == ["busy", "done"]
