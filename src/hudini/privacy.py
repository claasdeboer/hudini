"""Finds popups with personal data in a stored log.

The Xi writes the configured account name into some popup messages. This module
matches the popup texts of a log against bundled templates. It reports each
match as an episode with boxes, for redaction. A finding never contains the
variable part of the message. This module does not import torch or paddleocr.
"""

import re
import string
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import msgspec
from rapidfuzz import fuzz

from hudini.schema import Box, Observation, PopupMessage, PopupStack, Signal
from hudini.views import Patch, PatchAction

MATCH_THRESHOLD = 80
MIN_TAIL_LENGTH = 10
# Limits for a garbled reading next to a matched one: time apart, box
# overlap, and the weaker template match (see _matched_messages).
NEIGHBOUR_S = 2.0
NEIGHBOUR_OVERLAP = 0.5
NEIGHBOUR_THRESHOLD = 60
MASK_PREFIX = "masked:"
MASK_RULE = "privacy:mask"


class _RawEntry(msgspec.Struct, forbid_unknown_fields=True):
    id: str
    templates: dict[str, str]


_file_decoder = msgspec.json.Decoder(tuple[_RawEntry, ...])


def _bundled_templates_path() -> Path:
    return Path(__file__).parent / "assets" / "sensitive_popups.json"


@dataclass(frozen=True, slots=True)
class PopupTemplate:
    """One PII popup template for one locale.

    Attributes:
        id: the stable identifier of the message. All locales use the same
            identifier.
        locale: the UI language of ``text``.
        text: the full message in lowercase, with ``str.format`` placeholders
            for the variable spans.
        tail: the constant text after the last placeholder, as lowercase words.
            The matcher uses the tail as its anchor, because all text before it
            can be PII.
    """

    id: str
    locale: str
    text: str
    tail: str


def _normalize(text: str) -> str:
    """The form that the matcher compares: casefolded words, no punctuation."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def _derive_tail(text: str) -> str | None:
    """The literal text after the last placeholder, with normalized whitespace.

    Returns None if the template has no placeholder.
    """
    segments = list(string.Formatter().parse(text))
    if all(field_name is None for _literal, field_name, _spec, _conv in segments):
        return None
    literal, field_name, _spec, _conv = segments[-1]
    if field_name is not None:
        return ""
    return _normalize(literal)


def load_templates(path: Path | None = None) -> tuple[PopupTemplate, ...]:
    """Load and validate a template file, with one template for each locale of
    each entry.

    Args:
        path: a template file. If ``path`` is None, the function loads the
            bundled ``sensitive_popups.json``.

    Raises:
        ValueError: a duplicate id, a duplicate tail, a template that is not
            lowercase or has no placeholder, or a derived tail shorter than
            ``MIN_TAIL_LENGTH`` characters. For a malformed placeholder, the
            template parser raises the error.
        msgspec.ValidationError: the file does not match the schema.
    """
    file = path if path is not None else _bundled_templates_path()
    entries = _file_decoder.decode(file.read_bytes())
    templates: list[PopupTemplate] = []
    seen_tails: dict[str, str] = {}
    seen_ids: set[str] = set()
    for entry in entries:
        if entry.id in seen_ids:
            raise ValueError(f"duplicate template id {entry.id!r}")
        seen_ids.add(entry.id)
        for locale, text in entry.templates.items():
            where = f"template {entry.id!r} ({locale})"
            if text != text.lower():
                raise ValueError(f"{where} is not lowercase")
            tail = _derive_tail(text)
            if tail is None:
                raise ValueError(f"{where} has no placeholder")
            if len(tail) < MIN_TAIL_LENGTH:
                raise ValueError(
                    f"{where} derives the tail {tail!r}, shorter than "
                    f"{MIN_TAIL_LENGTH} characters. A short tail over-matches"
                )
            if tail in seen_tails:
                raise ValueError(f"{where} derives the same tail as {seen_tails[tail]}")
            seen_tails[tail] = where
            templates.append(PopupTemplate(id=entry.id, locale=locale, text=text, tail=tail))
    return tuple(templates)


@dataclass(frozen=True, slots=True)
class TimedBox:
    """One matched popup box at one sampled time."""

    time_s: float
    box: Box


@dataclass(frozen=True, slots=True)
class Finding:
    """One episode of one matched PII popup in one column.

    ``start_s`` and ``end_s`` round outward to the sampled frames around the
    episode. As a result, a redaction over ``[start_s, end_s)`` never covers
    less than the episode. A finding has the template and the boxes, but never
    the variable part of the message.

    Attributes:
        score: the best match ratio of the episode, 0-100.
        boxes: one entry for each matched message in each sampled frame.
        union_box: the smallest box that covers all entries of ``boxes``.
    """

    template: PopupTemplate
    score: float
    column: int
    start_s: float
    end_s: float
    boxes: tuple[TimedBox, ...]
    union_box: Box


def _best_match(
    text: str, templates: Iterable[PopupTemplate]
) -> tuple[PopupTemplate, float] | None:
    normalized = _normalize(text)
    best: tuple[PopupTemplate, float] | None = None
    for template in templates:
        # partial_ratio would score a short fragment such as "a" at 100
        # against any tail that holds it. A text shorter than the tail is
        # scored with ratio instead: a clipped tail still matches, a
        # fragment does not.
        if len(normalized) >= len(template.tail):
            score = fuzz.partial_ratio(template.tail, normalized)
        else:
            score = fuzz.ratio(template.tail, normalized)
        if score >= MATCH_THRESHOLD and (best is None or score > best[1]):
            best = (template, score)
    return best


def _union(boxes: list[Box]) -> Box:
    x0 = min(box.x for box in boxes)
    y0 = min(box.y for box in boxes)
    x1 = max(box.x + box.w for box in boxes)
    y1 = max(box.y + box.h for box in boxes)
    return Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


@dataclass
class _Episode:
    template: PopupTemplate
    column: int
    first_s: float
    last_s: float
    score: float
    boxes: list[TimedBox] = field(default_factory=list)


def _grid_spacing(sample_times: list[float]) -> float:
    if len(sample_times) < 2:
        return 0.0
    return (sample_times[-1] - sample_times[0]) / (len(sample_times) - 1)


def _close(episode: _Episode, sample_times: list[float]) -> Finding:
    before = bisect_left(sample_times, episode.first_s)
    start_s = sample_times[before - 1] if before > 0 else episode.first_s
    after = bisect_right(sample_times, episode.last_s)
    if after < len(sample_times):
        end_s = sample_times[after]
    else:
        end_s = episode.last_s + _grid_spacing(sample_times)
    return Finding(
        template=episode.template,
        score=episode.score,
        column=episode.column,
        start_s=start_s,
        end_s=end_s,
        boxes=tuple(episode.boxes),
        union_box=_union([timed.box for timed in episode.boxes]),
    )


def _stack_matches(
    obs: Observation, templates: tuple[PopupTemplate, ...]
) -> dict[tuple[str, str], tuple[PopupTemplate, float, list[Box]]]:
    """The matched templates of one popup observation, with their boxes."""
    matches: dict[tuple[str, str], tuple[PopupTemplate, float, list[Box]]] = {}
    if not isinstance(obs.value, PopupStack):
        return matches
    for message in obs.value.messages:
        best = _best_match(message.text, templates)
        if best is None:
            continue
        template, score = best
        entry = (template.id, template.locale)
        if entry in matches:
            kept_template, kept_score, boxes = matches[entry]
            matches[entry] = (kept_template, max(kept_score, score), [*boxes, message.box])
        else:
            matches[entry] = (template, score, [message.box])
    return matches


def screen(log: Iterable[Observation], templates: tuple[PopupTemplate, ...]) -> list[Finding]:
    """Find every PII popup episode in a log.

    The function examines the popup observations of each column. Consecutive
    observations that match one template make one episode. A popup observation
    of the column without that match closes the episode. The tails of all
    locales match at the same time.

    Args:
        log: the observations, sorted by time, for example a stored ``Log``.

    Returns:
        The findings, sorted by ``start_s``.
    """
    observations = list(log)
    sample_times = [obs.time_s for obs in observations if obs.signal is Signal.LAYOUT]
    open_episodes: dict[tuple[int, str, str], _Episode] = {}
    findings: list[Finding] = []
    for obs in observations:
        if obs.signal is not Signal.POPUPS:
            continue
        column = obs.key[0]
        if not isinstance(column, int):
            continue
        matches = _stack_matches(obs, templates)
        for entry_key in [key for key in open_episodes if key[0] == column]:
            _column, template_id, locale = entry_key
            if (template_id, locale) not in matches:
                findings.append(_close(open_episodes.pop(entry_key), sample_times))
        for (template_id, locale), (template, score, boxes) in matches.items():
            entry_key = (column, template_id, locale)
            episode = open_episodes.get(entry_key)
            if episode is None:
                episode = _Episode(
                    template=template,
                    column=column,
                    first_s=obs.time_s,
                    last_s=obs.time_s,
                    score=score,
                )
                open_episodes[entry_key] = episode
            episode.last_s = obs.time_s
            episode.score = max(episode.score, score)
            episode.boxes.extend(TimedBox(time_s=obs.time_s, box=box) for box in boxes)
    for episode in open_episodes.values():
        findings.append(_close(episode, sample_times))
    return sorted(findings, key=lambda finding: (finding.start_s, finding.column))


def matched_texts(log: Iterable[Observation], finding: Finding) -> tuple[str, ...]:
    """The raw texts behind one finding, only for local review.

    The texts contain the PII that the finding does not show. Thus, they must
    not go into a shared report.
    """
    texts: list[str] = []
    for obs in log:
        if obs.signal is not Signal.POPUPS or obs.key != (finding.column,):
            continue
        if not finding.start_s <= obs.time_s <= finding.end_s:
            continue
        if not isinstance(obs.value, PopupStack):
            continue
        for message in obs.value.messages:
            best = _best_match(message.text, (finding.template,))
            if best is not None and message.text not in texts:
                texts.append(message.text)
    return tuple(texts)


def _overlap(a: Box, b: Box) -> float:
    """How much two boxes share: their intersection over their union."""
    width = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    height = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a.w * a.h + b.w * b.h - shared)


def _weak_match(text: str, template: PopupTemplate) -> bool:
    """Whether a text is similar to the tail of a template at all.

    This result is sufficient next to a reading that matched, but it is never
    sufficient alone.
    """
    normalized = _normalize(text)
    if len(normalized) < len(template.tail):
        return False
    return fuzz.partial_ratio(template.tail, normalized) >= NEIGHBOUR_THRESHOLD


def _messages(obs: Observation) -> tuple[PopupMessage, ...]:
    """The messages of a popup observation."""
    if not isinstance(obs.value, PopupStack):
        raise TypeError(f"not a popup observation: {obs.signal}")
    return obs.value.messages


def _matched_messages(
    log: Iterable[Observation], templates: tuple[PopupTemplate, ...]
) -> list[tuple[Observation, list[PopupTemplate | None]]]:
    """Every popup observation, with the matched template or None for each
    message.

    A message is sensitive when its text matches a template. A garbled reading
    of such a message is also sensitive. While a popup moves in or out, OCR can
    read it when it is only half drawn. Such a reading is below the threshold,
    but it contains the name.

    The garbled reading is in the popup observation just before or after a
    matched one, in the same column. Its box overlaps the matched box. It
    counts as the same message if it is similar to the template at all, or if
    its text occurs nowhere else in the column. OCR reads a different popup in
    that place again and again with one text. A garbled reading does not repeat
    with one text.
    """
    marked = [
        (
            obs,
            [
                (_best_match(message.text, templates) or (None,))[0]
                for message in obs.value.messages
            ],
        )
        for obs in log
        if obs.signal is Signal.POPUPS and isinstance(obs.value, PopupStack)
    ]
    columns: dict[tuple, list[int]] = {}
    for index, (obs, _found) in enumerate(marked):
        columns.setdefault(obs.key, []).append(index)
    for indices in columns.values():
        direct = {index for index in indices if any(marked[index][1])}
        if not direct:
            continue
        # Where each text of the column is read, as positions in it.
        read_at: dict[str, set[int]] = {}
        for position, index in enumerate(indices):
            for message in _messages(marked[index][0]):
                read_at.setdefault(message.text, set()).add(position)
        beside = {
            position + step
            for position, index in enumerate(indices)
            if index in direct
            for step in (-1, 0, 1)
        }
        # A newly marked reading can have a garbled neighbour in turn.
        frontier = [position for position, index in enumerate(indices) if index in direct]
        while frontier:
            position = frontier.pop()
            obs, found = marked[indices[position]]
            for step in (-1, 1):
                other = position + step
                if not 0 <= other < len(indices):
                    continue
                neighbour, neighbour_found = marked[indices[other]]
                if abs(neighbour.time_s - obs.time_s) > NEIGHBOUR_S:
                    continue
                changed = False
                for at, message in enumerate(_messages(neighbour)):
                    if neighbour_found[at] is not None:
                        continue
                    for template, source in zip(found, _messages(obs), strict=True):
                        if (
                            template is None
                            or _overlap(message.box, source.box) < NEIGHBOUR_OVERLAP
                        ):
                            continue
                        if _weak_match(message.text, template) or read_at[message.text] <= beside:
                            neighbour_found[at] = template
                            changed = True
                            break
                if changed:
                    frontier.append(other)
                    beside.update((other - 1, other, other + 1))
    return marked


def mask_patches(log: Iterable[Observation], templates: tuple[PopupTemplate, ...]) -> list[Patch]:
    """Point patches that mask every matched popup text.

    Each patch replaces a matched message text with ``masked:<id>`` and keeps
    its box. As a result, the views show that a sensitive popup was there, but
    not what it said. The patches also mask garbled readings next to a match
    (see :func:`_matched_messages`). The caller must calculate the patches over
    the corrected log, so that a gap fill cannot bring back raw text.
    """
    patches: list[Patch] = []
    for obs, found in _matched_messages(log, templates):
        if not any(found):
            continue
        masked = tuple(
            message
            if template is None
            else PopupMessage(text=f"{MASK_PREFIX}{template.id}", box=message.box)
            for message, template in zip(_messages(obs), found, strict=True)
        )
        patches.append(
            Patch(
                signal=Signal.POPUPS,
                key=obs.key,
                start_s=obs.time_s,
                end_s=obs.time_s,
                action=PatchAction.SET,
                by=MASK_RULE,
                value=PopupStack(messages=masked),
            )
        )
    return patches
