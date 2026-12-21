"""Tests for hudini.web.server: a live server over a tmp-path archive."""

import json
import threading
from collections.abc import Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path

import pytest

from hudini.index import ArchiveIndex
from hudini.schema import Header, Observation, PedalColor, PodStatus, Signal, Status, VideoInfo
from hudini.storage import LogWriter
from hudini.views import INTERVALS_VERSION, SUMMARY_VERSION, RunTotals, Summary
from hudini.web.server import ArchiveServer, is_loopback, local_host_name, make_server

VIDEO_BYTES = b"not really mp4, but 64 bytes of payload for range requests!!!!!!"


def _summary() -> Summary:
    return Summary(
        instruments=(),
        instrument_changes=0,
        presses={color: RunTotals(count=0, duration_s=0.0) for color in PedalColor},
        presses_by_action={"coag": 2},
        laser=RunTotals(count=0, duration_s=0.0),
        offscreen=(),
        tool_association=(),
        popup_count=0,
        popup_texts=(),
        banner_duration_s=0.0,
        banner_texts=(),
        warning_duration_s=0.0,
        no_ui_duration_s=0.0,
    )


def _write_log(directory: Path, stem: str) -> None:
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
    with LogWriter(directory / f"{stem}.hudini.jsonl.gz") as writer:
        writer.write_header(header)
        writer.write(
            Observation(time_s=0.0, frame=0, signal=Signal.LAYOUT, key=(), value=None, score=1.0)
        )
        writer.write(
            Observation(
                time_s=0.0,
                frame=0,
                signal=Signal.STATUS,
                key=(2,),
                value=PodStatus(status=Status.ACTIVE),
                score=0.9,
            )
        )
        writer.write(
            Observation(time_s=1.0, frame=1, signal=Signal.LAYOUT, key=(), value=None, score=1.0)
        )
        writer.set_intervals(
            INTERVALS_VERSION,
            [
                {
                    "lane": "status",
                    "arm": 2,
                    "column": 2,
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "value": "active",
                },
                {
                    "lane": "pedal_blue",
                    "arm": 2,
                    "column": 2,
                    "start_s": 0.4,
                    "end_s": 0.6,
                    "value": "coag",
                },
            ],
        )
        writer.set_summary(SUMMARY_VERSION, _summary().to_wire())


@pytest.fixture
def server(tmp_path) -> Iterator[ArchiveServer]:
    _write_log(tmp_path, "case_002")
    (tmp_path / "case_002.mp4").write_bytes(VIDEO_BYTES)
    instance = make_server(tmp_path, port=0)
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance
    instance.shutdown()
    thread.join(timeout=5)
    instance.server_close()


@pytest.fixture
def get(server) -> Callable[..., tuple[int, dict[str, str], bytes]]:
    """One GET against the live server: (status, headers, body)."""

    def _get(path: str, headers: dict[str, str] | None = None):
        _host, port = server.server_address[:2]
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        body = response.read()
        collected = {name.lower(): value for name, value in response.getheaders()}
        connection.close()
        return response.status, collected, body

    return _get


@pytest.fixture
def post(server) -> Callable[..., tuple[int, bytes]]:
    """One POST against the live server: (status, body)."""

    def _post(path: str, headers: dict[str, str] | None = None):
        _host, port = server.server_address[:2]
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("POST", path, headers=headers or {})
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    return _post


class TestRefresh:
    def test_a_new_log_appears_only_after_a_refresh(self, get, post, tmp_path):
        _status, _headers, body = get("/api/videos")
        assert len(json.loads(body)["videos"]) == 1
        _write_log(tmp_path, "case_017")
        _status, _headers, body = get("/api/videos")
        assert len(json.loads(body)["videos"]) == 1
        status, body = post("/api/refresh")
        assert status == 200
        assert len(json.loads(body)["videos"]) == 2

    def test_an_unknown_post_route_is_404(self, post):
        status, _body = post("/api/anything")
        assert status == 404


class TestApiVideos:
    def test_rows_carry_the_index_columns(self, get, tmp_path):
        status, _headers, body = get("/api/videos")
        assert status == 200
        listing = json.loads(body)
        assert listing["directory"] == str(Path(tmp_path).resolve())
        (row,) = listing["videos"]
        assert row["name"] == "case_002"
        assert row["state"] == "complete"
        assert row["duration_s"] == 100.0
        assert row["achieved_fps"] == 1.0
        assert row["summary"]["presses_by_action"] == {"coag": 2}

    def test_a_query_filters(self, get):
        status, _headers, body = get("/api/videos?q=coag")
        assert status == 200
        assert len(json.loads(body)["videos"]) == 1
        status, _headers, body = get("/api/videos?q=nomatch_xyz_123")
        assert json.loads(body)["videos"] == []

    def test_a_search_row_states_its_hits(self, get):
        _status, _headers, body = get("/api/videos?q=coag")
        (row,) = json.loads(body)["videos"]
        assert row["hits"] == {"count": 1, "times": [0.4], "ends": [0.6], "arms": [2]}

    def test_a_row_found_by_its_name_has_no_hits(self, get):
        _status, _headers, body = get("/api/videos?q=002")
        (row,) = json.loads(body)["videos"]
        assert "hits" not in row

    def test_an_unfiltered_row_has_no_hits(self, get):
        _status, _headers, body = get("/api/videos")
        (row,) = json.loads(body)["videos"]
        assert "hits" not in row


class TestListingFromTheIndex:
    def test_a_restart_lists_at_once_and_says_when_the_check_is_done(self, tmp_path):
        logs = tmp_path / "logs"
        logs.mkdir()
        _write_log(logs, "case_002")
        index_file = tmp_path / "index.sqlite"
        first = make_server(logs, port=0, index=ArchiveIndex(index_file))
        first.first_scan.join()
        first.server_close()

        again = make_server(logs, port=0, index=ArchiveIndex(index_file))
        thread = threading.Thread(target=again.serve_forever, daemon=True)
        thread.start()
        try:
            again.first_scan.join()
            connection = HTTPConnection(*again.server_address[:2])
            connection.request("GET", "/api/videos")
            listing = json.loads(connection.getresponse().read())
        finally:
            again.shutdown()
        assert [row["name"] for row in listing["videos"]] == ["case_002"]
        assert listing["scanning"] is False


class TestApiVideo:
    def test_one_video_comes_in_full(self, get):
        status, _headers, body = get("/api/video/case_002")
        assert status == 200
        row = json.loads(body)
        assert row["name"] == "case_002"
        assert "popup_texts" in row["summary"]
        assert "pedal_labels" in row

    def test_the_listing_leaves_the_message_texts_out(self, get):
        _status, _headers, body = get("/api/videos")
        (row,) = json.loads(body)["videos"]
        assert "popup_texts" not in row["summary"]
        assert "banner_texts" not in row["summary"]
        assert "pedal_labels" not in row

    def test_an_unknown_name_is_404(self, get):
        status, _headers, _body = get("/api/video/missing")
        assert status == 404


class TestApiStrip:
    def test_a_strip_serializes_as_json(self, get):
        status, _headers, body = get("/api/strip/case_002")
        assert status == 200
        assert {"bins", "duration_s", "names", "arms"} <= set(json.loads(body))

    def test_an_unknown_name_is_404(self, get):
        status, _headers, _body = get("/api/strip/missing")
        assert status == 404

    def test_a_traversal_name_is_404(self, get):
        status, _headers, _body = get("/api/strip/..%2Fcase_002")
        assert status == 404


class TestApiStrips:
    def ask(self, server, body: bytes) -> tuple[int, bytes]:
        _host, port = server.server_address[:2]
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("POST", "/api/strips", body=body)
        response = connection.getresponse()
        answer = response.read()
        connection.close()
        return response.status, answer

    def test_many_strips_come_in_one_answer(self, server, get):
        _status, _headers, single = get("/api/strip/case_002")
        status, body = self.ask(server, json.dumps(["case_002", "missing", "../case_002"]).encode())
        assert status == 200
        assert json.loads(body) == {"case_002": json.loads(single)}

    @pytest.mark.parametrize("body", [b"", b"not json", b'{"a": 1}', b"[1, 2]"])
    def test_a_body_that_is_not_a_list_of_names_is_refused(self, server, body):
        status, _answer = self.ask(server, body)
        assert status == 400


class TestApiIntervals:
    def test_intervals_serialize_as_json(self, get):
        status, _headers, body = get("/api/intervals/case_002")
        assert status == 200
        intervals = json.loads(body)
        assert intervals
        assert {"lane", "arm", "column", "start_s", "end_s", "value"} <= set(intervals[0])

    def test_an_unknown_name_is_404(self, get):
        status, _headers, _body = get("/api/intervals/missing")
        assert status == 404

    def test_a_nested_name_reaches_its_log(self, get, tmp_path, server):
        nested = tmp_path / "sub"
        nested.mkdir()
        _write_log(nested, "case_017")
        for path in ("/api/intervals/sub/case_017", "/api/intervals/sub%2Fcase_017"):
            status, _headers, body = get(path)
            assert status == 200
            assert json.loads(body)

    @pytest.mark.parametrize(
        "path",
        [
            "/api/intervals/..%2Fcase_002",
            "/api/intervals/%2Fetc%2Fpasswd",
            "/video/..%2F..%2Fcase_002",
        ],
    )
    def test_a_traversal_name_is_404(self, get, path):
        status, _headers, _body = get(path)
        assert status == 404


class TestVideo:
    def test_a_full_request_streams_the_file(self, get):
        status, headers, body = get("/video/case_002")
        assert status == 200
        assert body == VIDEO_BYTES
        assert headers["accept-ranges"] == "bytes"

    def test_a_range_request_returns_the_slice(self, get):
        status, headers, body = get("/video/case_002", headers={"Range": "bytes=4-9"})
        assert status == 206
        assert body == VIDEO_BYTES[4:10]
        assert headers["content-range"] == f"bytes 4-9/{len(VIDEO_BYTES)}"

    def test_an_open_ended_range_reads_to_the_end(self, get):
        status, _headers, body = get("/video/case_002", headers={"Range": "bytes=60-"})
        assert status == 206
        assert body == VIDEO_BYTES[60:]

    def test_an_unsatisfiable_range_is_416(self, get):
        status, _headers, _body = get(
            "/video/case_002", headers={"Range": f"bytes={len(VIDEO_BYTES)}-"}
        )
        assert status == 416

    def test_a_missing_video_is_404(self, get):
        status, _headers, _body = get("/video/missing")
        assert status == 404


class TestHandleError:
    def test_a_client_hangup_is_quiet(self, server, capsys):
        try:
            raise ConnectionResetError(104, "Connection reset by peer")
        except ConnectionResetError:
            server.handle_error(None, ("127.0.0.1", 1234))
        assert capsys.readouterr().err == ""

    def test_other_errors_still_report(self, server, capsys):
        try:
            raise ValueError("a real bug")
        except ValueError:
            server.handle_error(None, ("127.0.0.1", 1234))
        assert "a real bug" in capsys.readouterr().err


class TestStatic:
    def test_a_static_asset_is_served(self, get):
        status, headers, _body = get("/static/shared.js")
        assert status == 200
        assert headers["content-type"].startswith("text/javascript")

    def test_the_root_serves_the_app_shell(self, get):
        status, headers, body = get("/")
        assert status == 200
        assert headers["content-type"].startswith("text/html")
        assert b"HUDINI_EMBEDDED" in body

    def test_a_traversal_attempt_is_404(self, get):
        status, _headers, _body = get("/static/%2e%2e%2fserver.py")
        assert status == 404

    def test_an_unknown_route_is_404(self, get):
        status, _headers, _body = get("/nope")
        assert status == 404


class TestForeignRequests:
    """A page from another site must not reach the archive."""

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost:8410", "[::1]:8410"])
    def test_a_request_that_names_this_machine_is_answered(self, get, host):
        status, _headers, _body = get("/api/videos", headers={"Host": host})
        assert status == 200

    @pytest.mark.parametrize(
        "host", ["evil.example", "evil.example:8410", "127.0.0.1.evil.example"]
    )
    def test_a_request_for_another_name_is_refused(self, get, host):
        # A site that points its own name at 127.0.0.1 sends that name.
        status, _headers, body = get("/api/videos", headers={"Host": host})
        assert status == 403
        assert b"case_002" not in body

    def test_a_post_from_a_foreign_page_is_refused(self, post):
        status, _body = post("/api/refresh", headers={"Origin": "https://evil.example"})
        assert status == 403

    def test_a_post_from_the_app_itself_is_answered(self, post, server):
        _host, port = server.server_address[:2]
        status, _body = post("/api/refresh", headers={"Origin": f"http://127.0.0.1:{port}"})
        assert status == 200

    def test_a_server_opened_to_the_network_leaves_the_name_alone(self, tmp_path):
        _write_log(tmp_path, "case_002")
        instance = make_server(tmp_path, host="0.0.0.0", port=0)
        try:
            assert not instance.local_only
        finally:
            instance.server_close()

    @pytest.mark.parametrize(
        ("host", "loopback"),
        [
            ("127.0.0.1", True),
            ("::1", True),
            ("localhost", True),
            ("0.0.0.0", False),
            ("10.0.0.5", False),
        ],
    )
    def test_loopback_addresses(self, host, loopback):
        assert is_loopback(host) is loopback

    @pytest.mark.parametrize(
        ("value", "local"),
        [
            ("localhost", True),
            ("http://localhost:8410", True),
            ("[::1]:8410", True),
            ("null", False),
            ("", False),
            (None, False),
            ("http://127.0.0.1@evil.example", False),
        ],
    )
    def test_host_names(self, value, local):
        assert local_host_name(value) is local
