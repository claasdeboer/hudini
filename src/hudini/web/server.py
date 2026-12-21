"""Serves one archive over HTTP for ``hudini serve``.

Each route is one thin call into :class:`hudini.archive.Archive`. By default,
the server binds to ``127.0.0.1``, because surgical video must not become
visible on a network by accident. This module does the serialization, at the
edge. This module does not import torch or paddleocr.
"""

import hashlib
import ipaddress
import logging
import socket
import sys
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urlsplit

import msgspec

from hudini.archive import LOG_SUFFIX, Archive, ArchiveEntry, Hits
from hudini.index import ArchiveIndex

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8410
STREAM_CHUNK_BYTES = 2**20

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}
DEFAULT_CONTENT_TYPE = "application/octet-stream"

_encoder = msgspec.json.Encoder()


MAX_STRIPS = 200
"""The maximum number of strips in the answer to one request."""
MAX_STRIPS_BODY = 256 * 1024
"""The maximum size of the request body for strips that the server reads, in
bytes."""

MAX_UNREADABLE = 200
"""The maximum number of unreadable logs that one listing names. The listing
also gives the total number of unreadable logs."""

LISTING_OMITS = ("popup_texts", "banner_texts", "offscreen", "tool_association")


def video_row(
    entry: ArchiveEntry,
    hits: Hits | None = None,
    pedal_labels: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> dict:
    """One video as the pages use it.

    The row holds the header and footer facts, the entry state, and the summary
    if the entry has one. If the row answers a search, it also holds the hits
    of the query in the video.

    The listing sends one row per video. As a result, its rows leave out the
    data that only the page of one video needs. This data is the message texts
    of the summary and the pedal labels. The message texts can be hundreds of
    kilobytes of OCR readings. ``/api/video/<name>`` sends the full row, with
    ``pedal_labels``.
    """
    row: dict = {
        "name": entry.name,
        "state": entry.state,
        "duration_s": entry.header.video.duration_s,
        "parsed_at": entry.header.created_at,
        "version": entry.header.version,
        "log_version": entry.header.log_version,
        "achieved_fps": entry.footer.achieved_fps if entry.footer is not None else None,
        "progress": entry.progress,
    }
    if entry.summary is not None:
        summary = entry.summary.to_wire()
        if pedal_labels is None:
            for heavy in LISTING_OMITS:
                summary.pop(heavy, None)
        row["summary"] = summary
    if pedal_labels is not None:
        row["pedal_labels"] = pedal_labels
    if hits is not None:
        row["hits"] = {
            "count": hits.count,
            "times": list(hits.times),
            "ends": list(hits.ends),
            "arms": list(hits.arms),
        }
    return row


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "[::1]")
"""The host names that a request can use for a server that is open only to this
machine."""


def is_loopback(host: str) -> bool:
    """Whether a bind address reaches this machine only."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def local_host_name(value: str | None) -> bool:
    """Whether a ``Host`` or ``Origin`` value names this machine.

    The function does not compare the port, because the port is the business of
    the browser. The name is the part that a foreign site cannot fake.
    """
    if not value:
        return False
    name = urlsplit(value).hostname if "://" in value else urlsplit(f"//{value}").hostname
    if name is None:
        return False
    return (f"[{name}]" if ":" in name else name) in LOOPBACK_NAMES


def confined_name(name: str) -> bool:
    """Whether ``name`` stays inside the archive: a relative path that is not
    empty and has no ``..`` steps. Request names must pass this check before
    they touch the filesystem."""
    return bool(name) and not name.startswith("/") and ".." not in PurePosixPath(name).parts


class ArchiveServer(ThreadingHTTPServer):
    """The HTTP server of the archive. One instance serves one directory.

    The constructor starts the first scan of the archive on a background
    thread. As a result, the server binds and serves the page shell
    immediately. The listing route waits for that scan. Only the refresh route
    starts a new scan.
    """

    def __init__(self, address: tuple[str, int], archive: Archive) -> None:
        super().__init__(address, ArchiveRequestHandler)
        self.archive = archive
        self.local_only = is_loopback(address[0])
        self.archive_key = hashlib.sha256(str(archive.directory).encode()).hexdigest()[:16]
        self.listed = threading.Event()
        self.scanned = threading.Event()
        self.first_scan = threading.Thread(target=self._first_scan, name="hudini-scan", daemon=True)
        self.first_scan.start()

    def _first_scan(self) -> None:
        """List the archive, then fill the index in the background.

        With an index from an earlier start of the server, the listing is ready
        immediately and the scan corrects it. The listing shows this with
        ``scanning``. Without an index, the listing waits for the scan.
        """
        try:
            if self.archive.restore():
                self.listed.set()
            self.archive.scan()
        finally:
            self.listed.set()
            self.scanned.set()
        self.archive.warm()
        self.archive.enrich()

    def handle_error(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        """Keep client hang-ups silent.

        A browser stops video Range requests at each seek. As a result, a reset
        or a broken pipe during a response is normal operation, not an error.
        All other errors still get the standard traceback.
        """
        kind = sys.exc_info()[0]
        if kind is not None and issubclass(kind, (BrokenPipeError, ConnectionResetError)):
            logger.debug("client %s hung up mid-response", client_address)
            return
        super().handle_error(request, client_address)


class ArchiveRequestHandler(BaseHTTPRequestHandler):
    """Routes GET requests to the archive, and one POST request: the rescan."""

    server: ArchiveServer

    def log_message(self, format: str, *args: object) -> None:
        logger.debug("%s %s", self.address_string(), format % args)

    def _foreign(self) -> bool:
        """Refuse a request that a web page from a different site made.

        A server only for this machine answers only requests that name this
        machine. A site that points its own domain at 127.0.0.1 (DNS rebinding)
        sends its own name as ``Host``, and the server refuses it. A page from
        a different origin can still send a POST without access to the answer.
        As a result, the server also refuses a POST that states a foreign
        ``Origin``. A server that the user opens to the network on purpose
        (``--host``) does not do these checks.
        """
        if not self.server.local_only:
            return False
        if local_host_name(self.headers.get("Host")):
            if self.command != "POST" or "Origin" not in self.headers:
                return False
            if local_host_name(self.headers.get("Origin")):
                return False
        self.send_error(HTTPStatus.FORBIDDEN, "hudini answers requests from this machine only")
        return True

    def do_POST(self) -> None:
        if self._foreign():
            return
        path = urlsplit(self.path).path
        if path == "/api/strips":
            self._api_strips()
            return
        if path != "/api/refresh":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        archive = self.server.archive
        entries = archive.scan()
        threading.Thread(target=archive.enrich, name="hudini-index", daemon=True).start()
        self._listing([(entry, None) for entry in entries])

    def do_GET(self) -> None:
        if self._foreign():
            return
        parts = urlsplit(self.path)
        segments = [unquote(part) for part in parts.path.split("/") if part]
        if not segments:
            self._static("app.html")
        elif segments[0] == "static" and len(segments) == 2:
            self._static(segments[1])
        elif segments == ["api", "videos"]:
            query = parse_qs(parts.query).get("q", [""])[0]
            self._api_videos(query)
        elif segments[:2] == ["api", "intervals"] and len(segments) >= 3:
            self._api_intervals("/".join(segments[2:]))
        elif segments[:2] == ["api", "video"] and len(segments) >= 3:
            self._api_video("/".join(segments[2:]))
        elif segments[:2] == ["api", "strip"] and len(segments) >= 3:
            self._api_strip("/".join(segments[2:]))
        elif segments[0] == "video" and len(segments) >= 2:
            self._video("/".join(segments[1:]))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _api_videos(self, query: str) -> None:
        self.server.listed.wait()
        archive = self.server.archive
        found = archive.find(query) if query else [(entry, None) for entry in archive.entries()]
        self._listing(found)

    def _listing(self, found: list[tuple[ArchiveEntry, Hits | None]]) -> None:
        """Send the listing: one row per entry, with its hits if the listing
        answers a search."""
        archive = self.server.archive
        rows = [video_row(entry, hits) for entry, hits in found]
        self._json(
            {
                "directory": str(archive.directory),
                "videos": rows,
                # True while the directory is still being checked: the
                # rows may be a moment behind what is on disk.
                "scanning": archive.scanning or not self.server.scanned.is_set(),
                # How far the background indexing is: logs whose strip
                # and search data are ready, of all indexed logs.
                "indexed": (
                    list(archive.index.progress())
                    if archive.index is not None and archive.index.failed is None
                    else None
                ),
                # The logs the scan could not list, each with why.
                "unreadable": dict(list(archive.unreadable.items())[:MAX_UNREADABLE]),
                "unreadable_count": len(archive.unreadable),
                # Why the folder could not be read at all: the rows are
                # then those of the last scan that could.
                "unavailable": archive.unavailable,
            }
        )

    def _api_video(self, name: str) -> None:
        """One video's row in full, for its own page."""
        self.server.listed.wait()
        archive = self.server.archive
        entry = next((entry for entry in archive.entries() if entry.name == name), None)
        if not confined_name(name) or entry is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._json(video_row(entry, pedal_labels=archive.pedal_labels(entry)))

    def _api_strip(self, name: str) -> None:
        # The inventory says whether the log exists: asking the folder
        # for every row costs a round trip each on a network share.
        self.server.listed.wait()
        archive = self.server.archive
        if not confined_name(name) or not archive.lists(name):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            strip = archive.strip_json(name)
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._json_text(strip)

    def _api_strips(self) -> None:
        """Many strips in one answer.

        The body is a JSON list of names. The answer maps each known name to
        its strip. As a result, a page of rows asks once instead of once per
        row. The answer leaves out names that the archive does not list.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_STRIPS_BODY:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        try:
            names = msgspec.json.decode(self.rfile.read(length), type=list[str])
        except msgspec.MsgspecError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        self.server.listed.wait()
        archive = self.server.archive
        # Each strip is JSON text already: join them without decoding.
        members = []
        for name in names[:MAX_STRIPS]:
            if not confined_name(name) or not archive.lists(name):
                continue
            try:
                members.append(_encoder.encode(name) + b":" + archive.strip_json(name))
            except (OSError, ValueError, msgspec.MsgspecError):
                continue
        self._json_text(b"{" + b",".join(members) + b"}")

    def _api_intervals(self, name: str) -> None:
        archive = self.server.archive
        if not confined_name(name) or not (archive.directory / f"{name}{LOG_SUFFIX}").is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._json([asdict(interval) for interval in archive.intervals(name)])

    def _json(self, payload: object) -> None:
        self._json_text(_encoder.encode(payload))

    def _json_text(self, body: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name: str) -> None:
        path = (STATIC / name).resolve()
        if path.parent != STATIC.resolve() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        if name == "app.html":
            # Tags the page with its archive, so a remembered listing is
            # shown only for the same archive. A hash hides the path.
            tag = f'<meta name="hudini-archive" content="{self.server.archive_key}">'
            body = body.replace(b"<head>", f"<head>\n{tag}".encode(), 1)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES.get(path.suffix, DEFAULT_CONTENT_TYPE))
        self.send_header("Content-Length", str(len(body)))
        # The scripts depend on each other: a browser that keeps one
        # from an older version next to a newer one runs a broken app.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _video(self, name: str) -> None:
        archive = self.server.archive
        path = archive.video_path(name) if confined_name(name) else None
        if path is None or not path.resolve().is_relative_to(archive.directory):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        start, end = self._requested_range(size)
        if start is None or end is None:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return
        partial = self.headers.get("Range") is not None
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES.get(path.suffix, DEFAULT_CONTENT_TYPE))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self._stream(path, start, end)

    def _requested_range(self, size: int) -> tuple[int | None, int | None]:
        """The byte range to send: the full file without a Range header, the
        requested slice with one, and (None, None) if the server cannot satisfy
        the range."""
        header = self.headers.get("Range")
        if header is None:
            return 0, size - 1
        unit, equals, spans = header.partition("=")
        if unit != "bytes" or not equals:
            return None, None
        first, dash, last = spans.split(",")[0].strip().partition("-")
        if not dash or not (first or last):
            return None, None
        if not first:
            start = max(0, size - int(last))
            return start, size - 1
        start = int(first)
        end = int(last) if last else size - 1
        if start >= size or start > end:
            return None, None
        return start, min(end, size - 1)

    def _stream(self, path: Path, start: int, end: int) -> None:
        remaining = end - start + 1
        with path.open("rb") as file:
            file.seek(start)
            while remaining > 0:
                chunk = file.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def make_server(
    directory: Path | str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    index: ArchiveIndex | None = None,
) -> ArchiveServer:
    """The archive server. It is bound, but it does not serve yet.

    Port 0 binds an ephemeral port. ``server_address`` gives the real port. The
    caller owns ``serve_forever`` and the shutdown. With an ``index``, the
    listing stays after a restart. Without an index, each start reads every
    log.
    """
    return ArchiveServer((host, port), Archive(directory, index=index))


def serve(directory: Path | str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Serve one archive until an interrupt stops the server."""
    with make_server(directory, host=host, port=port) as server:
        bound_host, bound_port = server.server_address[:2]
        logger.info("serving %s at http://%s:%s/", directory, bound_host, bound_port)
        server.serve_forever()
