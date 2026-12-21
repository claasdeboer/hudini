"""Defines the line types of hudini log format 1, with their encoder and
decoders.

A log file has one JSON line per entry: a :class:`Header`, :class:`Observation`
lines, an optional :class:`Appendix`, and a :class:`Footer`. This module
contains every wire type, the encoder, the decoders, and the generated JSON
Schema. ``python -m hudini.schema`` prints the schema. All boxes are in
full-frame pixels. This module does not import torch or paddleocr.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

import msgspec

LOG_VERSION = 1
HEADER_MARK = "header"
APPENDIX_MARK = "appendix"
FOOTER_MARK = "footer"


class Signal(StrEnum):
    """The signal names, which are also the registry keys, the spec names, and
    the wire values."""

    LAYOUT = "layout"
    STATUS = "status"
    ARM = "arm"
    INSTRUMENT = "instrument"
    PEDALS = "pedals"
    PEDAL_LABEL = "pedal_label"
    LASER = "laser"
    POPUPS = "popups"
    BANNER = "banner"
    OFFSCREEN = "offscreen"
    TOOL_ASSOCIATION = "tool_association"


class Engine(StrEnum):
    """The shared engines a sensor can require."""

    OCR = "ocr"
    CATALOG = "catalog"


class PedalColor(StrEnum):
    """The two pedal cells of an instrument pod."""

    YELLOW = "yellow"
    BLUE = "blue"


class Role(StrEnum):
    """What a pod column controls."""

    CAMERA = "camera"
    INSTRUMENT = "instrument"


class Status(StrEnum):
    """What a status pod shows."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    WARNING = "warning"


class OffscreenBarStatus(StrEnum):
    """What an off-screen indicator bar shows. A bar cannot show a warning."""

    ACTIVE = "active"
    INACTIVE = "inactive"


class OCRWindow(StrEnum):
    """The status-pod crop that won an instrument read."""

    WIDE = "wide"
    NARROW = "narrow"


class Box(msgspec.Struct, frozen=True):
    """A rectangle in full-frame pixels."""

    x: int
    y: int
    w: int
    h: int


class PodGeometry(msgspec.Struct, frozen=True, omit_defaults=True):
    """The geometry of one pod column.

    Attributes:
        column: 1-4, from left to right.
        role: what the column controls.
        box: the status pod, or None if the segmentation of the pod failed.
        popups: the boxes of the popup segments, from the pod upward.
    """

    column: int
    role: Role
    box: Box | None = None
    popups: tuple[Box, ...] = ()


class FrameGeometry(msgspec.Struct, frozen=True, tag="geometry", omit_defaults=True):
    """All the UI geometry that the pixels of one frame give.

    It holds no pixels.

    Attributes:
        region: the active (non-letterboxed) area.
        pods: one entry for each column.
        banner: the system-status strip, if the frame has one.
    """

    region: Box
    pods: tuple[PodGeometry, ...] = ()
    banner: Box | None = None

    @property
    def popup_counts(self) -> tuple[int, ...]:
        """The popup count of each column, in pod order."""
        return tuple(len(pod.popups) for pod in self.pods)


class PodStatus(msgspec.Struct, frozen=True, tag="status"):
    """The status a pod shows."""

    status: Status


class ArmDigit(msgspec.Struct, frozen=True, tag="digit"):
    """The arm number 1-4 that a sensor reads from the digit circle of a
    pod."""

    digit: int


class Instrument(msgspec.Struct, frozen=True, tag="instrument", omit_defaults=True):
    """An instrument read that matches a catalog entry.

    Attributes:
        name: the catalog display name in the locale of the parse.
        match: the catalog match ratio, 0-100.
        raw: the OCR text that the match used.
        window: the pod crop that won the read.
        reload_color: the canonical stapler reload color, if that alias
            matched.
    """

    name: str
    match: float
    raw: str
    window: OCRWindow
    reload_color: str | None = None


class Press(msgspec.Struct, frozen=True, tag="press"):
    """Whether a pedal cell is pressed."""

    pressed: bool


class PedalLabel(msgspec.Struct, frozen=True, tag="label"):
    """The action label text that a sensor reads from a pressed pedal cell."""

    text: str


class Laser(msgspec.Struct, frozen=True, tag="laser"):
    """Whether the laser readout of the camera pod shows ON."""

    on: bool


class PopupMessage(msgspec.Struct, frozen=True):
    """One popup message and the segment box that the sensor read it from."""

    text: str
    box: Box


class PopupStack(msgspec.Struct, frozen=True, tag="popups", omit_defaults=True):
    """The popup messages of a column, from the bottom up.

    An empty stack is a valid reading.
    """

    messages: tuple[PopupMessage, ...] = ()

    @property
    def texts(self) -> tuple[str, ...]:
        """The message texts in stack order.

        These texts are the identity of the stack, without boxes.
        """
        return tuple(message.text for message in self.messages)


class Banner(msgspec.Struct, frozen=True, tag="banner"):
    """The system-status banner text."""

    text: str


class OffscreenBar(msgspec.Struct, frozen=True, omit_defaults=True):
    """One off-screen indicator bar that the detector found.

    Attributes:
        score: the detector confidence, 0-1.
        box: the bar.
        status: what the bar shows, or None if the detector class is unknown.
        arm: the arm number on the ends of the bar, or None if the sensor gives
            no number.
    """

    score: float
    box: Box
    status: OffscreenBarStatus | None = None
    arm: int | None = None


class OffscreenBars(msgspec.Struct, frozen=True, tag="offscreen", omit_defaults=True):
    """All off-screen indicator bars on one frame."""

    bars: tuple[OffscreenBar, ...] = ()


class ToolBadge(msgspec.Struct, frozen=True, omit_defaults=True):
    """One tool-association badge that the detector found.

    Attributes:
        score: the detector confidence, 0-1.
        box: the badge.
        arm: the arm number of the badge class, or None if it is not readable.
    """

    score: float
    box: Box
    arm: int | None = None


class ToolBadges(msgspec.Struct, frozen=True, tag="badges", omit_defaults=True):
    """All tool-association badges on one frame."""

    badges: tuple[ToolBadge, ...] = ()


Value = (
    FrameGeometry
    | PodStatus
    | ArmDigit
    | Instrument
    | Press
    | PedalLabel
    | Laser
    | PopupStack
    | Banner
    | OffscreenBars
    | ToolBadges
)


class Observation(
    msgspec.Struct,
    frozen=True,
    rename={"time_s": "t", "frame": "f", "signal": "s", "key": "k", "value": "v", "score": "c"},
):
    """One fact that one sensor read at one time.

    ``value`` carries the three-way contract. A payload updates the key. None
    is definite absence and clears the key. No observation at all means that
    the sensor had no answer.

    Attributes:
        time_s: the presentation time in seconds.
        frame: the index of the source frame.
        key: the sensor-private identity, for example ``(column,)`` or
            ``(column, color)``. It is empty for a frame-level signal.
        score: the confidence in the value, 0-1.
    """

    time_s: float
    frame: int
    signal: Signal
    key: tuple[int | PedalColor, ...]
    value: Value | None
    score: float


class VideoInfo(msgspec.Struct, frozen=True, omit_defaults=True):
    """The container facts of the input video.

    Where possible, the names are the ffprobe names.

    Attributes:
        sha256: the hash of the input file, or None if the parse did not
            calculate a hash.
        frame_rate: the average rate in frames per second, if the container
            gives one.
        duration_s: the duration in seconds, if the container gives one.
    """

    filename: str
    width: int
    height: int
    codec: str
    sha256: str | None = None
    frame_rate: float | None = None
    duration_s: float | None = None


class ModelInfo(msgspec.Struct, frozen=True, omit_defaults=True):
    """The provenance of one checkpoint.

    Attributes:
        threshold: the minimum confidence of the parse, for detector
            checkpoints.
    """

    file: str
    sha256: str
    threshold: float | None = None


class EngineInfo(msgspec.Struct, frozen=True, omit_defaults=True):
    """One shared engine and the signals that use it to read."""

    used_by: tuple[Signal, ...]
    model: str | None = None
    locale: str | None = None


CorrectionSetting = str | float | int | bool | tuple[str, ...] | None


class Header(msgspec.Struct, frozen=True, tag_field="hudini", tag=HEADER_MARK, omit_defaults=True):
    """The first line of a log.

    The line starts with ``"hudini": "header"``. The key is the magic of the
    file. The value names the line kind.

    Attributes:
        log_version: the version of the log format.
        version: the version of the hudini package that wrote the log.
        created_at: the ISO timestamp of the start of the parse.
        requested: the signal tokens that the user asked for.
        signals: the signals of the parse, after dependency expansion.
        rates: the configured rate for each signal, in frames per second.
        corrections: the fields of each declared correction, with its name.
            These are the informative defaults of ``version``. Settings that a
            reader gives at read time have priority.
    """

    log_version: int
    version: str
    created_at: str
    video: VideoInfo
    requested: tuple[str, ...]
    signals: tuple[Signal, ...]
    rates: dict[Signal, float]
    batch_size: int
    device: str
    models: dict[str, ModelInfo] = {}
    engines: dict[Engine, EngineInfo] = {}
    corrections: tuple[dict[str, CorrectionSetting], ...] = ()


class Appendix(
    msgspec.Struct, frozen=True, tag_field="hudini", tag=APPENDIX_MARK, omit_defaults=True
):
    """The second-to-last line of a finished log: cached derived views.

    The line starts with ``"hudini": "appendix"``. Its content comes from the
    body, and a reader can skip it without loss of the record. A reader uses
    the intervals only if ``intervals_version`` matches the version that the
    reader knows. Otherwise, the reader derives the intervals from the body.
    The content must be equal to a new calculation from the body under the
    correction rules of the header.

    Attributes:
        intervals_version: the version of the interval shape and the lane
            vocabulary.
        intervals: the corrected intervals as plain JSON objects.
    """

    intervals_version: int
    intervals: list[dict]


class Footer(msgspec.Struct, frozen=True, tag_field="hudini", tag=FOOTER_MARK, omit_defaults=True):
    """The last line of a log: the completeness seal and a digest of the body.

    The line starts with ``"hudini": "footer"``. A file without a footer is a
    partial parse. A reader can derive all fields except ``runtime_s`` from the
    body. The digest must be equal to a new calculation from the body.

    Attributes:
        observations: the number of body lines.
        frames_sampled: the number of ``layout`` observations.
        achieved_fps: the sampling rate that the parse got from the source.
        runtime_s: the wall-clock duration of the parse in seconds.
        summary_version: the version of the embedded summary shape.
        summary: the case summary as a plain JSON object. A reader must convert
            it to the typed shape only if ``summary_version`` matches. As a
            result, an old shape cannot break the read.
    """

    observations: int
    frames_sampled: int
    achieved_fps: float
    runtime_s: float
    summary_version: int | None = None
    summary: dict | None = None


@dataclass(frozen=True, slots=True)
class Log:
    """The in-memory form of one log file.

    Iteration over a Log gives its observations. As a result, views accept a
    Log or a plain sequence of observations through one signature.

    Attributes:
        appendix: None for a partial file or for a log without an appendix.
        footer: None for a partial file.
    """

    header: Header
    observations: tuple[Observation, ...]
    appendix: "Appendix | None" = None
    footer: Footer | None = None

    def __iter__(self) -> Iterator[Observation]:
        return iter(self.observations)

    def __len__(self) -> int:
        return len(self.observations)


_encoder = msgspec.json.Encoder()
_header_decoder = msgspec.json.Decoder(Header)
_observation_decoder = msgspec.json.Decoder(Observation)
_appendix_decoder = msgspec.json.Decoder(Appendix)
_footer_decoder = msgspec.json.Decoder(Footer)


def encode(entry: Header | Observation | Appendix | Footer) -> bytes:
    """One log entry as its JSON line, without a trailing newline."""
    return _encoder.encode(entry)


def decode_header(line: bytes | str) -> Header:
    """Decode line 1 of a log.

    Raises:
        ValueError: the line is not a header, or its log version is not
            ``LOG_VERSION``.
    """
    header = _header_decoder.decode(line)
    if header.log_version != LOG_VERSION:
        raise ValueError(f"unsupported log version {header.log_version}. Supported: {LOG_VERSION}")
    return header


def decode_appendix(line: bytes | str) -> Appendix:
    """Decode the appendix line of a finished log.

    Raises:
        ValueError: the line is not an appendix.
    """
    return _appendix_decoder.decode(line)


def decode_observation(line: bytes | str) -> Observation:
    """Decode one body line.

    Raises:
        ValueError: the line is not a valid observation.
    """
    return _observation_decoder.decode(line)


def decode_footer(line: bytes | str) -> Footer:
    """Decode the last line of a finished log.

    Raises:
        ValueError: the line is not a footer.
    """
    return _footer_decoder.decode(line)


def json_schema() -> dict:
    """The JSON Schema of the four line shapes, generated from the structs.

    The schema lists the shapes under ``anyOf``. The ``hudini`` key names the
    line kind: ``header``, ``appendix``, or ``footer``. A line without this key
    is an observation.
    """
    shapes, definitions = msgspec.json.schema_components((Header, Observation, Appendix, Footer))
    return {"$defs": definitions, "anyOf": list(shapes)}


if __name__ == "__main__":
    print(json.dumps(json_schema(), indent=2))
