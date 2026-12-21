"""Tests for hudini.index and for an Archive that reads through it."""

import gzip
import stat
import sys
from pathlib import Path

import msgspec
import pytest

from hudini import archive as archive_module
from hudini.archive import Archive, EntryState
from hudini.cli import main
from hudini.index import INDEX_VERSION, ArchiveIndex, default_index_path
from hudini.schema import Header, Observation, Signal, VideoInfo
from hudini.storage import LogWriter
from hudini.views import INTERVALS_VERSION

RUNS = [
    {
        "lane": "instrument",
        "arm": 1,
        "column": 1,
        "start_s": 0.0,
        "end_s": 100.0,
        "value": "sureform 60",
    },
    {"lane": "status", "arm": 1, "column": 1, "start_s": 0.0, "end_s": 100.0, "value": "active"},
    {
        "lane": "pedal_yellow",
        "arm": 1,
        "column": 1,
        "start_s": 10.0,
        "end_s": 12.0,
        "value": "fire",
    },
]


def _write_log(directory: Path, stem: str, runs: list[dict] | None = None) -> Path:
    header = Header(
        log_version=1,
        version="1.0.0",
        created_at="2026-08-14T12:00:00+02:00",
        video=VideoInfo(
            filename=f"{stem}.mp4", width=1920, height=1080, codec="h264", duration_s=100.0
        ),
        requested=("status",),
        signals=(Signal.LAYOUT, Signal.STATUS),
        rates={Signal.LAYOUT: 1.0, Signal.STATUS: 1.0},
        batch_size=1,
        device="cpu",
    )
    path = directory / f"{stem}.hudini.jsonl.gz"
    with LogWriter(path) as writer:
        writer.write_header(header)
        writer.write(
            Observation(time_s=0.0, frame=0, signal=Signal.LAYOUT, key=(), value=None, score=1.0)
        )
        writer.set_intervals(INTERVALS_VERSION, runs if runs is not None else RUNS)
    return path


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


class TestScanThroughTheIndex:
    def test_a_second_process_lists_the_archive_without_opening_a_log(self, tmp_path, reads):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        _write_log(logs, "b")
        index_file = tmp_path / "index.sqlite"

        first = Archive(logs, index=ArchiveIndex(index_file))
        assert [entry.name for entry in first.scan()] == ["a", "b"]
        assert len(reads) == 2

        reads.clear()
        second = Archive(logs, index=ArchiveIndex(index_file))
        entries = second.scan()
        assert [entry.name for entry in entries] == ["a", "b"]
        assert entries[0].header.video.duration_s == 100.0
        assert reads == []

    def test_only_a_changed_log_is_read_again(self, tmp_path, reads):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        changed = _write_log(logs, "b")
        index_file = tmp_path / "index.sqlite"
        Archive(logs, index=ArchiveIndex(index_file)).scan()

        _write_log(logs, "b", runs=[*RUNS, RUNS[2] | {"start_s": 50.0, "end_s": 51.0}])
        reads.clear()
        Archive(logs, index=ArchiveIndex(index_file)).scan()
        assert reads == [changed]

    def test_a_new_log_appears_and_a_deleted_one_goes(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        gone = _write_log(logs, "a")
        index = ArchiveIndex(tmp_path / "index.sqlite")
        Archive(logs, index=index).scan()

        gone.unlink()
        _write_log(logs, "c")
        entries = Archive(logs, index=index).scan()
        assert [entry.name for entry in entries] == ["c"]
        assert set(index.logs()) == {"c.hudini.jsonl.gz"}

    def test_a_running_parse_is_listed_but_not_stored(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "done")
        # A partial log is plain JSON lines: reuse the finished header line.
        partial = logs / "live.hudini.jsonl.partial"
        with gzip.open(logs / "done.hudini.jsonl.gz", "rb") as finished:
            partial.write_bytes(finished.readline())
        index = ArchiveIndex(tmp_path / "index.sqlite")
        entries = Archive(logs, index=index).scan()
        states = {entry.name: entry.state for entry in entries}
        assert states["live"] is EntryState.RUNNING
        assert set(index.logs()) == {"done.hudini.jsonl.gz"}

    def test_without_an_index_nothing_is_written(self, tmp_path):
        _write_log(tmp_path, "a")
        Archive(tmp_path).scan()
        assert [path.name for path in tmp_path.iterdir()] == ["a.hudini.jsonl.gz"]


class TestRestore:
    def test_the_inventory_comes_back_without_touching_a_file(self, tmp_path, reads, monkeypatch):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        _write_log(logs, "b")
        index_file = tmp_path / "index.sqlite"
        Archive(logs, index=ArchiveIndex(index_file)).scan()

        reads.clear()
        walked: list[str] = []
        monkeypatch.setattr(archive_module.os, "walk", lambda *args: walked.append("walk") or [])
        again = Archive(logs, index=ArchiveIndex(index_file))
        assert again.restore() is True
        assert [entry.name for entry in again.entries()] == ["a", "b"]
        assert again.entries()[0].header.video.duration_s == 100.0
        assert reads == []
        assert walked == []

    def test_a_scan_afterwards_corrects_it(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        gone = _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        Archive(logs, index=ArchiveIndex(index_file)).scan()
        gone.unlink()
        _write_log(logs, "c")

        again = Archive(logs, index=ArchiveIndex(index_file))
        again.restore()
        assert [entry.name for entry in again.entries()] == ["a"]
        assert [entry.name for entry in again.scan()] == ["c"]

    def test_nothing_to_restore_without_an_index_or_with_an_empty_one(self, tmp_path):
        _write_log(tmp_path, "a")
        assert Archive(tmp_path).restore() is False
        empty = Archive(tmp_path, index=ArchiveIndex(tmp_path / "x" / "index.sqlite"))
        assert empty.restore() is False
        assert empty.entries() == []

    def test_restored_strips_and_hits_need_no_file(self, tmp_path, monkeypatch):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        first = Archive(logs, index=ArchiveIndex(index_file))
        first.scan()
        first.enrich()

        again = Archive(logs, index=ArchiveIndex(index_file))
        again.restore()
        (entry,) = again.entries()
        monkeypatch.setattr(
            again, "intervals", lambda name: (_ for _ in ()).throw(AssertionError(name))
        )
        monkeypatch.setattr(
            archive_module.Path,
            "stat",
            lambda self, **kw: (_ for _ in ()).throw(AssertionError("stat")),
        )
        assert again.hits(entry, "action:fire").times == (10.0,)
        assert again.strip("a")["arms"]


class TestDerived:
    def test_strips_and_hits_come_from_the_index_once_stored(self, tmp_path, monkeypatch):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        first = Archive(logs, index=ArchiveIndex(index_file))
        (entry,) = first.scan()
        assert first.enrich() == 1
        strip = first.strip("a")
        hits = first.hits(entry, "action:fire")

        second = Archive(logs, index=ArchiveIndex(index_file))
        (entry,) = second.scan()

        def no_intervals(name: str):
            raise AssertionError(f"read the intervals of {name}")

        monkeypatch.setattr(second, "intervals", no_intervals)
        assert second.strip("a") == strip
        assert second.hits(entry, "action:fire") == hits
        assert hits is not None and hits.times == (10.0,)
        assert second.enrich() == 0

    def test_a_strip_is_handed_on_as_stored_without_reading_the_runs(self, tmp_path, monkeypatch):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        first = Archive(logs, index=ArchiveIndex(index_file))
        first.scan()
        # Not indexed yet: derived on the spot.
        assert msgspec.json.decode(first.strip_json("a")) == first.strip("a")
        first.enrich()

        second = Archive(logs, index=ArchiveIndex(index_file))
        second.restore()
        monkeypatch.setattr(
            second, "_derived", lambda *a, **k: (_ for _ in ()).throw(AssertionError("derived"))
        )
        assert msgspec.json.decode(second.strip_json("a")) == first.strip("a")

    def test_an_older_form_stays_usable_and_is_derived_again(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        first = Archive(logs, index=ArchiveIndex(index_file))
        (entry,) = first.scan()
        first.enrich()
        hits = first.hits(entry, "action:fire")
        index = first.index
        strip, _runs = index.derived("a.hudini.jsonl.gz", index.logs()["a.hudini.jsonl.gz"].key)
        # Rows of an older version of what is stored.
        with index._connection:
            index._connection.execute("UPDATE logs SET derived = derived - 1")
        index.close()

        second = Archive(logs, index=ArchiveIndex(index_file))
        second.restore()
        (entry,) = second.entries()
        assert second.strip("a") == strip
        assert second.hits(entry, "action:fire") == hits
        assert second.enrich() == 1
        assert second.enrich() == 0

    def test_a_changed_log_is_derived_again(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index = ArchiveIndex(tmp_path / "index.sqlite")
        archive = Archive(logs, index=index)
        (entry,) = archive.scan()
        archive.enrich()
        assert archive.hits(entry, "action:fire").count == 1

        _write_log(logs, "a", runs=[*RUNS, RUNS[2] | {"start_s": 50.0, "end_s": 51.0}])
        fresh = Archive(logs, index=index)
        (entry,) = fresh.scan()
        assert index.pending() == ["a.hudini.jsonl.gz"]
        assert fresh.hits(entry, "action:fire").count == 2

    def test_enrich_reports_its_progress(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        _write_log(logs, "b")
        archive = Archive(logs, index=ArchiveIndex(tmp_path / "index.sqlite"))
        archive.scan()
        seen: list[tuple[int, int]] = []
        archive.enrich(lambda done, total: seen.append((done, total)))
        assert seen == [(1, 2), (2, 2)]


class TestIndexFile:
    def test_another_version_is_emptied(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        index = ArchiveIndex(index_file)
        Archive(logs, index=index).scan()
        assert index.logs()
        with index._connection:
            index._connection.execute("UPDATE meta SET value = ? WHERE key = 'version'", ("0",))
        index.close()

        reopened = ArchiveIndex(index_file)
        assert reopened.logs() == {}
        row = reopened._connection.execute(
            "SELECT value FROM meta WHERE key = 'version'"
        ).fetchone()
        assert row[0] == str(INDEX_VERSION)

    def test_each_archive_has_its_own_file_outside_the_archive(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HUDINI_CACHE_DIR")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        monkeypatch.setattr("sys.platform", "linux")
        one = default_index_path(tmp_path / "one")
        two = default_index_path(tmp_path / "two")
        assert one != two
        assert one.parent == tmp_path / "cache" / "hudini"
        assert default_index_path(tmp_path / "one") == one


class TestIndexCommand:
    def test_it_builds_the_index_and_prints_its_path(self, tmp_path, capsys):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "a")
        index_file = tmp_path / "index.sqlite"
        assert main(["index", str(logs), "--index", str(index_file)]) == 0
        out = capsys.readouterr().out
        assert "1 logs, 1 newly indexed" in out
        assert str(index_file) in out
        assert ArchiveIndex(index_file).pending() == []

        assert main(["index", str(logs), "--index", str(index_file)]) == 0
        assert "1 logs, 0 newly indexed" in capsys.readouterr().out

    def test_a_missing_directory_is_an_error(self, tmp_path, capsys):
        assert main(["index", str(tmp_path / "nope")]) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
class TestPrivateFile:
    """The index holds text from the videos: only its owner reads it."""

    def test_a_new_index_and_its_folder_are_private(self, tmp_path):
        path = tmp_path / "cache" / "hudini" / "index.sqlite"
        index = ArchiveIndex(path)
        index.put([])
        index.close()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        for companion in path.parent.glob("index.sqlite-*"):
            assert stat.S_IMODE(companion.stat().st_mode) & 0o077 == 0

    def test_an_older_readable_index_is_narrowed(self, tmp_path):
        path = tmp_path / "index.sqlite"
        ArchiveIndex(path).close()
        path.chmod(0o644)
        ArchiveIndex(path).close()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_a_folder_that_exists_keeps_its_mode(self, tmp_path):
        folder = tmp_path / "shared"
        folder.mkdir(mode=0o755)
        folder.chmod(0o755)
        ArchiveIndex(folder / "index.sqlite").close()
        assert stat.S_IMODE(folder.stat().st_mode) == 0o755
