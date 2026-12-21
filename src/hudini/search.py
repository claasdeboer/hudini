"""The filter language of the viewer, for the archive.

The timeline page filters the events of one video with a small language:
``arm:3 pedal:coag "tip in cannula"``. The archive page applies the same query
to each video. This module matches ``timeline_model.js`` token for token. As a
result, the hit count of the archive for a video equals the number of events in
its timeline for the same filter.

A token is a field and a text. Tokens of one field are alternatives, and
different fields narrow each other. An event must contain all plain words.
``pedal:cut pedal:coag arm:1`` is cut or coag, on arm 1. A token with a minus
in front excludes what it matches: ``-pedal:fire`` leaves out each FIRE press.
This module does not import torch or paddleocr.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from hudini.views import fold_text as _fold_text

# A search folds the text of every distinct event of an archive, and
# the next search folds the same texts again: each is folded once.
fold_text = lru_cache(maxsize=1 << 20)(_fold_text)

QUERY_FIELDS = ("arm", "kind", "instrument", "pedal", "popup", "banner", "control", "name")
OPT_IN_KINDS = ("control",)
"""Kinds that match a query only if the query names them. A period under
control occurs hundreds of times in a video. The timeline page leaves this kind
out of its list until the user selects the kind or the query names it."""
FIELD_ALIASES = {"action": "pedal", "text": None}
KIND_LABEL = {
    "instrument": "Instrument",
    "pedal": "Pedal press",
    "popup": "Popup",
    "banner": "Banner",
    "laser": "Laser",
    "noui": "No interface",
    "offscreen": "Off-screen",
    "association": "Tool association",
    "warning": "Warning",
    "control": "Under control",
}

_TOKEN = re.compile(r'(-)?(?:([a-z]+):)?(?:"([^"]*)"?|(\S+))', re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Token:
    """One part of a query.

    Attributes:
        field: the part of the event that the text must match, or None for a
            plain word that can occur anywhere in an event.
        text: the folded text to find.
        negated: whether the token excludes what it matches.
    """

    field: str | None
    text: str
    negated: bool = False


@dataclass(frozen=True, slots=True)
class Run:
    """One searchable event of a video.

    Attributes:
        kind: one of the keys of ``KIND_LABEL``.
        arm: the arm of the event, or None for a banner.
        value: its name, action, or message text.
        start_s: the time when the event started.
        end_s: the time when the event ended, or None if it is not known.
        instrument: the instrument that was on the arm at that time. For an
            instrument run, the instrument itself.
        pedal: ``yellow`` or ``blue`` for a pedal press.

    ``end_s`` is the last field. As a result, the positional fields of a run
    give "what, where, when", and the other fields go by keyword.
    """

    kind: str
    arm: int | None
    value: str
    start_s: float
    instrument: str | None = None
    pedal: str | None = None
    end_s: float | None = None

    def to_wire(self) -> list:
        """The run as the plain list the index stores."""
        return [
            self.kind,
            self.arm,
            self.value,
            self.start_s,
            self.instrument,
            self.pedal,
            self.end_s,
        ]

    @classmethod
    def from_wire(cls, row: list) -> "Run":
        """The run a stored list holds."""
        return cls(*row)


def parse_query(query: str) -> list[Token]:
    """The tokens of a query string.

    A quoted phrase is one token. ``action:`` is the same as ``pedal:``, and
    ``text:`` is the same as a plain word. An unknown prefix is not a field:
    the prefix and its text are one plain phrase. A minus directly in front of
    a token negates the token.
    """
    tokens: list[Token] = []
    for match in _TOKEN.finditer(query):
        negated = match.group(1) is not None
        field = match.group(2).lower() if match.group(2) else None
        text = match.group(3) if match.group(3) is not None else (match.group(4) or "")
        if field in FIELD_ALIASES:
            field = FIELD_ALIASES[field]
        if field is not None and field not in QUERY_FIELDS:
            text = f"{field} {text}"
            field = None
        folded = fold_text(text)
        if folded:
            tokens.append(Token(field=field, text=folded, negated=negated))
    return tokens


def _token_matches(run: Run, token: Token, types: dict[str, str]) -> bool:
    label = fold_text(run.value)
    if token.field is None:
        own_type = types.get(run.value, "") if run.kind == "instrument" else ""
        context = run.instrument if run.kind != "instrument" else ""
        haystack = fold_text(
            f"{KIND_LABEL[run.kind]} {run.value} {own_type} {run.pedal or ''} {context or ''}"
        )
        return token.text in haystack
    if token.field == "name":
        return True
    if token.field == "arm":
        return str(run.arm) == token.text
    if token.field == "kind":
        return run.kind.startswith(token.text) or token.text in fold_text(KIND_LABEL[run.kind])
    if token.field == "instrument":
        if run.instrument is None:
            return False
        home = fold_text(f"{run.instrument} {types.get(run.instrument, '')}")
        return token.text in home
    if token.field == "pedal":
        return run.kind == "pedal" and token.text in f"{label} {run.pedal}"
    if token.field == "control":
        # The instrument under control, or its class.
        home = fold_text(f"{run.instrument} {types.get(run.instrument or '', '')}")
        return run.kind == "control" and token.text in home
    return run.kind == token.field and token.text in label


def names_kind(tokens: list[Token], kind: str) -> bool:
    """Whether a query asks for a kind by name.

    The query has a token of the field of the kind (``control:endoscope``), or
    a kind token with the same meaning (``kind:control``).
    """
    label = fold_text(KIND_LABEL[kind])
    return any(
        not token.negated
        and (
            token.field == kind
            or (token.field == "kind" and (kind.startswith(token.text) or token.text in label))
        )
        for token in tokens
    )


def run_matches(run: Run, tokens: list[Token], types: dict[str, str]) -> bool:
    """Whether one event matches a query.

    ``types`` maps instrument names to their classes, so that
    ``instrument:stapler`` finds a SureForm. If a negated token matches an
    event, the event does not match the query, also if other tokens match.
    """
    fields: dict[str, bool] = {}
    for token in tokens:
        hit = _token_matches(run, token, types)
        if token.negated:
            if hit and token.field != "name":
                return False
        elif token.field is None:
            if not hit:
                return False
        else:
            fields[token.field] = fields.get(token.field, False) or hit
    return all(fields.values())


def run_matches_any(run: Run, tokens: list[Token], types: dict[str, str]) -> bool:
    """Whether one event matches at least one of ``tokens``, with each token
    used as a positive token. The archive asks this for negated tokens: it
    leaves out a video with such an event."""
    return any(token.field != "name" and _token_matches(run, token, types) for token in tokens)
