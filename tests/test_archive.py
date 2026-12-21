"""Unit tests for hudini.archive.

Real files under tmp_path — the directory is the unit here.
"""

import gzip
from collections.abc import Callable
from pathlib import Path

import pytest

from hudini.archive import (
    TAIL_WINDOW_BYTES,
    Archive,
    EntryState,
    log_locale,
)
from hudini.schema import (
    Header,
    Observation,
    PedalColor,
    PodStatus,
    Signal,
    Status,
    VideoInfo,
    encode,
)
from hudini.storage import LogWriter
from hudini.views import (
    INTERVALS_VERSION,
    SUMMARY_VERSION,
    InstrumentUse,
    RunTotals,
    Summary,
)


@pytest.fixture
def make_summary() -> Callable[..., Summary]:
    """Build a summary with overridable instruments, actions, and texts."""

    def _make(
        instruments: tuple[InstrumentUse, ...] = (),
        presses_by_action: dict[str, int] | None = None,
        popup_texts: tuple[str, ...] = (),
        banner_texts: tuple[str, ...] = (),
    ) -> Summary:
        return Summary(
            instruments=instruments,
            instrument_changes=0,
            presses={color: RunTotals(count=0, duration_s=0.0) for color in PedalColor},
            presses_by_action=presses_by_action or {},
            laser=RunTotals(count=0, duration_s=0.0),
            offscreen=(),
            tool_association=(),
            popup_count=len(popup_texts),
            popup_texts=popup_texts,
            banner_duration_s=0.0,
            banner_texts=banner_texts,
            warning_duration_s=0.0,
            no_ui_duration_s=0.0,
        )

    return _make


@pytest.fixture
def make_header() -> Callable[..., Header]:
    def _make(filename: str = "case.mp4", duration_s: float | None = 100.0) -> Header:
        return Header(
            log_version=1,
            version="1.0.0",
            created_at="2026-08-14T12:00:00+02:00",
            video=VideoInfo(
                filename=filename,
                width=1920,
                height=1080,
                codec="h264",
                duration_s=duration_s,
            ),
            requested=("status",),
            signals=(Signal.LAYOUT, Signal.STATUS),
            rates={Signal.LAYOUT: 1.0, Signal.STATUS: 1.0},
            batch_size=1,
            device="cpu",
        )

    return _make


@pytest.fixture
def make_observation() -> Callable[..., Observation]:
    def _make(time_s: float = 0.0, signal: Signal = Signal.STATUS) -> Observation:
        value = None if signal is Signal.LAYOUT else PodStatus(status=Status.ACTIVE)
        return Observation(
            time_s=time_s, frame=int(time_s), signal=signal, key=(2,), value=value, score=0.9
        )

    return _make


@pytest.fixture
def write_log(make_header, make_observation, make_summary) -> Callable[..., Path]:
    """Write one finished log into a directory, with a summary by default."""

    def _write(
        directory: Path,
        stem: str,
        summary: Summary | None = None,
        summary_version: int = SUMMARY_VERSION,
        with_summary: bool = True,
    ) -> Path:
        path = directory / f"{stem}.hudini.jsonl.gz"
        with LogWriter(path) as writer:
            writer.write_header(make_header(filename=f"{stem}.mp4"))
            writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
            writer.write(make_observation(time_s=1.0, signal=Signal.LAYOUT))
            if with_summary:
                writer.set_summary(summary_version, (summary or make_summary()).to_wire())
        return path

    return _write


@pytest.fixture
def write_partial(make_header, make_observation) -> Callable[..., Path]:
    """Write one .partial log: header plus observations, no footer."""

    def _write(directory: Path, stem: str, last_time_s: float = 50.0) -> Path:
        path = directory / f"{stem}.hudini.jsonl.partial"
        lines = [
            encode(make_header(filename=f"{stem}.mp4")),
            encode(make_observation(time_s=0.0, signal=Signal.LAYOUT)),
            encode(make_observation(time_s=last_time_s, signal=Signal.LAYOUT)),
        ]
        path.write_bytes(b"\n".join(lines) + b"\n")
        return path

    return _write


class TestEntries:
    def test_states_and_summaries_per_file_kind(
        self, tmp_path, write_log, write_partial, make_summary
    ):
        write_log(tmp_path, "b_complete", summary=make_summary())
        write_log(tmp_path, "c_outdated", summary_version=SUMMARY_VERSION + 1)
        write_partial(tmp_path, "a_running", last_time_s=50.0)
        entries = Archive(tmp_path).scan()
        assert [(entry.name, entry.state) for entry in entries] == [
            ("a_running", EntryState.RUNNING),
            ("b_complete", EntryState.COMPLETE),
            ("c_outdated", EntryState.OUTDATED),
        ]
        assert entries[0].summary is None
        assert entries[1].summary is not None
        assert entries[2].summary is None

    def test_a_partial_log_reports_progress_from_header_duration(self, tmp_path, write_partial):
        write_partial(tmp_path, "case", last_time_s=50.0)
        (entry,) = Archive(tmp_path).scan()
        assert entry.progress == 0.5

    def test_a_partial_larger_than_the_tail_window_still_reports_progress(
        self, tmp_path, make_header, make_observation
    ):
        path = tmp_path / "case.hudini.jsonl.partial"
        lines = [encode(make_header(filename="case.mp4", duration_s=50000.0))]
        lines.extend(
            encode(make_observation(time_s=float(t), signal=Signal.LAYOUT)) for t in range(25000)
        )
        path.write_bytes(b"\n".join(lines) + b"\n")
        assert path.stat().st_size > TAIL_WINDOW_BYTES
        (entry,) = Archive(tmp_path).scan()
        assert entry.progress == round(24999 / 50000, 4)

    def test_a_sealed_log_without_a_summary_is_outdated(self, tmp_path, write_log):
        write_log(tmp_path, "case", with_summary=False)
        (entry,) = Archive(tmp_path).scan()
        assert entry.state is EntryState.OUTDATED

    def test_non_log_files_are_ignored(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        (tmp_path / "case.mp4").write_bytes(b"")
        (tmp_path / "notes.txt").write_text("not a log")
        assert [entry.name for entry in Archive(tmp_path).scan()] == ["case"]

    def test_a_nested_log_is_named_by_its_relative_path(self, tmp_path, write_log):
        nested = tmp_path / "2026-08" / "case_002"
        nested.mkdir(parents=True)
        write_log(nested, "part_002")
        write_log(tmp_path, "flat")
        assert [entry.name for entry in Archive(tmp_path).scan()] == [
            "2026-08/case_002/part_002",
            "flat",
        ]

    def test_an_unchanged_file_is_not_read_again(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        archive = Archive(tmp_path)
        (first,) = archive.scan()
        (second,) = archive.scan()
        assert second is first

    def test_a_changed_file_is_read_again(self, tmp_path, write_log, make_summary):
        write_log(tmp_path, "case")
        archive = Archive(tmp_path)
        (before,) = archive.scan()
        summary = make_summary(popup_texts=("Move grip to match instrument",))
        write_log(tmp_path, "case", summary=summary)
        (after,) = archive.scan()
        assert before.summary.popup_texts == ()
        assert after.summary.popup_texts == ("Move grip to match instrument",)

    def test_entries_reads_the_inventory_without_a_scan(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        archive = Archive(tmp_path)
        assert archive.entries() == []
        archive.scan()
        (entry,) = archive.entries()
        assert entry.name == "case"

    def test_a_legacy_single_stream_log_still_reads(self, tmp_path, write_log):
        path = write_log(tmp_path, "case")
        path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes())))
        archive = Archive(tmp_path)
        (entry,) = archive.scan()
        assert entry.state is EntryState.COMPLETE
        assert archive.intervals("case")

    def test_a_deleted_log_stays_listed_until_the_next_scan(self, tmp_path, write_log):
        path = write_log(tmp_path, "case")
        archive = Archive(tmp_path)
        archive.scan()
        path.unlink()
        assert len(archive.entries()) == 1
        assert archive.scan() == []


class TestIntervals:
    def test_intervals_come_from_the_views_with_header_rules(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        intervals = Archive(tmp_path).intervals("case")
        assert intervals
        assert all(interval.end_s > interval.start_s for interval in intervals)

    def test_a_missing_log_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Archive(tmp_path).intervals("missing")

    def test_a_nested_name_reaches_its_log(self, tmp_path, write_log):
        nested = tmp_path / "sub"
        nested.mkdir()
        write_log(nested, "case")
        assert Archive(tmp_path).intervals("sub/case")

    def test_a_current_appendix_answers_without_derivation(
        self, tmp_path, make_header, make_observation
    ):
        cached = [
            {
                "lane": "banner",
                "arm": None,
                "column": None,
                "start_s": 1.0,
                "end_s": 2.0,
                "value": "from the appendix, not the body",
            }
        ]
        path = tmp_path / "case.hudini.jsonl.gz"
        with LogWriter(path) as writer:
            writer.write_header(make_header())
            writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
            writer.set_intervals(INTERVALS_VERSION, cached)
        (interval,) = Archive(tmp_path).intervals("case")
        assert interval.value == "from the appendix, not the body"

    def test_a_stale_appendix_version_falls_back_to_the_body(
        self, tmp_path, make_header, make_observation
    ):
        cached = [
            {
                "lane": "banner",
                "arm": None,
                "column": None,
                "start_s": 1.0,
                "end_s": 2.0,
                "value": "stale",
            }
        ]
        path = tmp_path / "case.hudini.jsonl.gz"
        with LogWriter(path) as writer:
            writer.write_header(make_header())
            writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
            writer.set_intervals(INTERVALS_VERSION + 1, cached)
        intervals = Archive(tmp_path).intervals("case")
        assert all(interval.value != "stale" for interval in intervals)

    def test_intervals_memoize_until_the_file_changes(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        archive = Archive(tmp_path)
        first = archive.intervals("case")
        assert archive.intervals("case") is first
        write_log(tmp_path, "case")
        assert archive.intervals("case") is not first


class TestVideoPath:
    def test_the_header_filename_wins(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        (tmp_path / "case.mp4").write_bytes(b"")
        archive = Archive(tmp_path)
        archive.scan()
        assert archive.video_path("case") == tmp_path / "case.mp4"

    def test_a_name_suffix_probe_works_without_a_scan(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        (tmp_path / "case.mkv").write_bytes(b"")
        assert Archive(tmp_path).video_path("case") == tmp_path / "case.mkv"

    def test_no_video_gives_none(self, tmp_path, write_log):
        write_log(tmp_path, "case")
        assert Archive(tmp_path).video_path("case") is None

    def test_a_nested_video_sits_next_to_its_log(self, tmp_path, write_log):
        nested = tmp_path / "sub"
        nested.mkdir()
        write_log(nested, "case")
        (nested / "case.mp4").write_bytes(b"")
        archive = Archive(tmp_path)
        archive.scan()
        assert archive.video_path("sub/case") == nested / "case.mp4"


def test_log_locale_defaults_to_en(make_header):
    assert log_locale(make_header()) == "en"


def _run(lane: str, arm: int | None, start_s: float, end_s: float, value: str | None) -> dict:
    return {
        "lane": lane,
        "arm": arm,
        "column": arm,
        "start_s": start_s,
        "end_s": end_s,
        "value": value,
    }


@pytest.fixture
def case_archive(tmp_path, make_header, make_observation, make_summary) -> Archive:
    """One finished log whose appendix holds a small, known case: a
    stapler on arm 1 for the first half, scissors for the second, the
    camera on arm 2, two pedal presses, and one popup."""
    runs = [
        _run("instrument", 1, 0.0, 50.0, "sureform 60"),
        _run("instrument", 1, 50.0, 100.0, "monopolar curved scissors"),
        _run("status", 1, 0.0, 25.0, "active"),
        _run("status", 1, 25.0, 100.0, "inactive"),
        _run("role", 2, 0.0, 100.0, "camera"),
        _run("pedal_yellow", 1, 10.0, 12.0, "fire"),
        _run("pedal_blue", 1, 60.0, 61.0, "coag"),
        _run("popup", 1, 30.0, 31.0, "ready to fire"),
    ]
    summary = make_summary(
        instruments=(
            InstrumentUse(name="sureform 60", type="stapler", duration_s=50.0, arms=(1,)),
            InstrumentUse(
                name="monopolar curved scissors",
                type="monopolar_cautery",
                duration_s=50.0,
                arms=(1,),
            ),
        ),
        presses_by_action={"fire": 1, "coag": 1},
        popup_texts=("ready to fire",),
    )
    with LogWriter(tmp_path / "case.hudini.jsonl.gz") as writer:
        writer.write_header(make_header())
        writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
        writer.set_intervals(INTERVALS_VERSION, runs)
        writer.set_summary(SUMMARY_VERSION, summary.to_wire())
    archive = Archive(tmp_path)
    archive.scan()
    return archive


class TestStrip:
    def test_each_arm_lists_its_dominant_instrument_per_bin(self, case_archive):
        strip = case_archive.strip("case", bins=4)
        assert strip["duration_s"] == 100.0
        arms = {arm["arm"]: arm["runs"] for arm in strip["arms"]}
        names = strip["names"]
        stapler = names.index("sureform 60")
        scissors = names.index("monopolar curved scissors")
        # Arm 1: the stapler under control for one bin, idle for one,
        # then the scissors idle for two.
        assert arms[1] == [[0, 1, stapler, 3], [1, 1, stapler, 0], [2, 2, scissors, 0]]

    def test_the_camera_arm_reads_as_the_endoscope(self, case_archive):
        strip = case_archive.strip("case", bins=4)
        arms = {arm["arm"]: arm["runs"] for arm in strip["arms"]}
        assert arms[2] == [[0, 4, strip["names"].index("endoscope"), 0]]

    def test_a_log_without_runs_gives_an_empty_strip(self, tmp_path, write_log):
        write_log(tmp_path, "empty")
        strip = Archive(tmp_path).strip("empty")
        assert strip["arms"] == []


class TestHits:
    @pytest.mark.parametrize(
        ("query", "times"),
        [
            ("action:fire", (10.0,)),
            # an instrument token finds the mount and what happened on its arm
            ("instrument:stapler", (0.0, 10.0, 30.0)),
            ("instrument:stapler action:fire", (10.0,)),
            ("instrument:scissors action:fire", ()),
            ("arm:1 kind:pedal", (10.0, 60.0)),
            ("arm:2 kind:pedal", ()),
            ("popup:fire", (30.0,)),
            ("fire", (10.0, 30.0)),
            ("action:fire action:coag", (10.0, 60.0)),
            ("action:nothing_like_it", ()),
        ],
    )
    def test_a_query_marks_the_runs_it_matches(self, case_archive, query, times):
        (entry,) = case_archive.entries()
        hits = case_archive.hits(entry, query)
        assert hits is not None
        assert hits.times == times
        assert hits.count == len(times)

    @pytest.mark.parametrize("query", ["", "name:case"])
    def test_a_query_without_an_event_token_has_no_hits(self, case_archive, query):
        (entry,) = case_archive.entries()
        assert case_archive.hits(entry, query) is None

    def test_a_running_entry_has_no_hits(self, tmp_path, write_partial):
        write_partial(tmp_path, "live")
        archive = Archive(tmp_path)
        (entry,) = archive.scan()
        assert archive.hits(entry, "fire") is None


class TestPedalLabels:
    def test_the_summary_instruments_carry_their_pedal_labels(self, case_archive):
        (entry,) = case_archive.entries()
        labels = case_archive.pedal_labels(entry)
        assert labels["sureform 60"] == {"yellow": ("fire",), "blue": ("clamp",)}
        assert set(labels) == {"sureform 60", "monopolar curved scissors"}

    def test_an_entry_without_a_summary_has_none(self, tmp_path, write_log):
        write_log(tmp_path, "bare", with_summary=False)
        archive = Archive(tmp_path)
        (entry,) = archive.scan()
        assert archive.pedal_labels(entry) == {}


def test_a_strip_lists_the_spans_without_an_interface(tmp_path, make_header, make_observation):
    runs = [
        _run("instrument", 1, 0.0, 40.0, "sureform 60"),
        _run("no_ui", None, 40.0, 60.0, None),
        _run("instrument", 1, 60.0, 100.0, "sureform 60"),
    ]
    with LogWriter(tmp_path / "gap.hudini.jsonl.gz") as writer:
        writer.write_header(make_header())
        writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
        writer.set_intervals(INTERVALS_VERSION, runs)
    assert Archive(tmp_path).strip("gap")["no_ui"] == [[40.0, 60.0]]


class TestFind:
    """The archive asks the timeline page's filter of every video."""

    @pytest.fixture
    def two(self, case_archive, tmp_path, make_header, make_observation, write_partial) -> Archive:
        runs = [
            _run("instrument", 3, 0.0, 100.0, "vessel sealer extend"),
            _run("pedal_blue", 3, 20.0, 22.0, "seal"),
            _run("pedal_blue", 3, 40.0, 41.0, "seal"),
        ]
        with LogWriter(tmp_path / "other.hudini.jsonl.gz") as writer:
            writer.write_header(make_header())
            writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
            writer.set_intervals(INTERVALS_VERSION, runs)
        write_partial(tmp_path, "live_154")
        case_archive.scan()
        return case_archive

    def names(self, archive: Archive, query: str) -> list[str]:
        return [entry.name for entry in archive.search(query)]

    def test_an_empty_query_matches_everything(self, two):
        assert self.names(two, "") == ["case", "live_154", "other"]

    def test_a_period_under_control_answers_only_when_it_is_named(self, two):
        (entry,) = [entry for entry in two.entries() if entry.name == "case"]
        held = two.hits(entry, "control:stapler")
        assert (held.times, held.ends, held.arms) == ((0.0,), (25.0,), (1,))
        assert two.hits(entry, "kind:control").count == 1
        assert two.hits(entry, "control:scissors").count == 0
        # The stapler's own events, as before: its mount, its press, its popup.
        assert two.hits(entry, "instrument:sureform").count == 3
        assert self.names(two, "control:stapler") == ["case"]

    def test_control_periods_join_over_a_dropout_and_end_with_the_instrument(
        self, tmp_path, make_header, make_observation
    ):
        runs = [
            _run("instrument", 1, 0.0, 20.0, "sureform 60"),
            _run("instrument", 1, 20.0, 40.0, "cadiere forceps"),
            _run("status", 1, 0.0, 10.0, "active"),
            _run("status", 1, 10.0, 10.5, "inactive"),
            _run("status", 1, 10.5, 30.0, "active"),
            _run("status", 1, 30.0, 35.0, "inactive"),
            _run("status", 1, 35.0, 40.0, "active"),
            _run("role", 2, 0.0, 40.0, "camera"),
            _run("status", 2, 5.0, 8.0, "active"),
        ]
        with LogWriter(tmp_path / "held.hudini.jsonl.gz") as writer:
            writer.write_header(make_header())
            writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
            writer.set_intervals(INTERVALS_VERSION, runs)
        archive = Archive(tmp_path)
        (entry,) = archive.scan()
        held = archive.hits(entry, "kind:control")
        assert list(zip(held.arms, held.times, held.ends, strict=True)) == [
            (1, 0.0, 20.0),  # one period over the half-second dropout, up to the exchange
            (2, 5.0, 8.0),  # the camera
            (1, 20.0, 30.0),
            (1, 35.0, 40.0),
        ]
        assert archive.hits(entry, "control:endoscope").times == (5.0,)

    def test_a_negated_token_leaves_out_the_videos_that_hold_it(self, two):
        assert self.names(two, "-pedal:fire") == ["live_154", "other"]
        assert self.names(two, "-pedal:fire -pedal:seal") == ["live_154"]
        assert self.names(two, "kind:pedal -pedal:seal") == ["case"]
        assert self.names(two, "-name:other") == ["case", "live_154"]
        assert self.names(two, "-live") == ["case", "other"]

    def test_a_video_found_by_negated_tokens_alone_has_no_hits(self, two):
        found = {entry.name: hits for entry, hits in two.find("-pedal:fire")}
        assert found == {"live_154": None, "other": None}
        (entry,) = [entry for entry in two.entries() if entry.name == "other"]
        assert two.hits(entry, "-pedal:fire") is None

    def test_a_video_answers_when_one_of_its_events_does(self, two):
        assert self.names(two, "pedal:seal") == ["other"]
        assert self.names(two, "pedal:fire") == ["case"]

    def test_tokens_of_one_field_are_alternatives(self, two):
        assert self.names(two, "pedal:seal pedal:fire") == ["case", "other"]

    def test_fields_narrow_each_other(self, two):
        assert self.names(two, "pedal:seal arm:1") == []
        assert self.names(two, "pedal:seal arm:3") == ["other"]

    def test_the_hits_are_the_matching_events(self, two):
        ((entry, hits),) = two.find("pedal:seal")
        assert entry.name == "other"
        assert hits is not None
        assert (hits.count, hits.times) == (2, (20.0, 40.0))

    def test_a_hit_states_its_arm_and_its_end(self, two):
        ((_entry, hits),) = two.find("pedal:seal")
        assert hits is not None
        assert (hits.ends, hits.arms) == ((22.0, 41.0), (3, 3))

    def test_an_instrument_class_finds_its_instruments(self, two):
        assert self.names(two, "instrument:stapler") == ["case"]

    def test_a_name_token_must_be_part_of_the_name(self, two):
        assert self.names(two, "name:oth") == ["other"]
        assert self.names(two, "name:oth pedal:fire") == []

    def test_a_plain_word_in_the_name_needs_no_event(self, two):
        found = two.find("other")
        assert [(entry.name, hits) for entry, hits in found] == [("other", None)]

    def test_a_running_parse_is_found_by_its_name_only(self, two):
        assert self.names(two, "154") == ["live_154"]
        assert "live_154" not in self.names(two, "pedal:seal pedal:fire")

    def test_action_reads_as_pedal(self, two):
        assert self.names(two, "action:seal") == self.names(two, "pedal:seal")


def test_a_strip_gives_an_empty_tile_its_own_row(tmp_path, make_header, make_observation):
    """Four tiles, one instrument: four rows, three of them empty."""
    runs = [
        _run("status", 1, 0.0, 100.0, "inactive"),
        _run("status", 2, 0.0, 100.0, "inactive"),
        _run("status", 3, 0.0, 100.0, "active"),
        _run("status", 4, 0.0, 100.0, "inactive"),
        _run("instrument", 3, 0.0, 100.0, "sureform 60"),
    ]
    with LogWriter(tmp_path / "sparse.hudini.jsonl.gz") as writer:
        writer.write_header(make_header())
        writer.write(make_observation(time_s=0.0, signal=Signal.LAYOUT))
        writer.set_intervals(INTERVALS_VERSION, runs)
    strip = Archive(tmp_path).strip(name="sparse", bins=4)
    rows = {arm["arm"]: arm["runs"] for arm in strip["arms"]}
    assert sorted(rows) == [1, 2, 3, 4]
    assert rows[1] == rows[2] == rows[4] == []
    assert rows[3] == [[0, 4, 0, 3]]
