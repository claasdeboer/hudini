"""Examines the log with correction rules and calculates patches for the views.

A rule examines the full log and never changes it. Each rule calculates
:class:`~hudini.views.Patch` values, and the views apply the patches when they
read the log. :func:`correct` applies the rules in order, and each rule sees
the patches of the rules before it. Series rules measure in seconds, never in
frame counts. This module does not import torch or paddleocr.
"""

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from msgspec.structs import replace

from hudini.catalog import Catalog
from hudini.layout import layout_complete
from hudini.schema import (
    ArmDigit,
    CorrectionSetting,
    FrameGeometry,
    Instrument,
    Observation,
    PedalColor,
    Press,
    Signal,
)
from hudini.views import (
    FrameState,
    LogView,
    Patch,
    PatchAction,
    apply_patches,
    payload,
)


class CorrectionSpec(Protocol):
    """One correction rule.

    Its fields declare its settings, and its one method calculates its patches.
    """

    @property
    def name(self) -> str:
        """The name of the rule, as the patches and the header record it."""
        ...

    def patches(self, view: LogView, catalog: Catalog) -> Iterable[Patch]:
        """The patches that this rule gives for the corrected-so-far log."""
        ...

    def settings(self) -> dict[str, CorrectionSetting]:
        """The header entry of the rule: its name and its declared fields."""
        ...


def correct(
    log: Iterable[Observation], specs: Iterable[CorrectionSpec], catalog: Catalog
) -> list[Patch]:
    """Apply every spec in order and return all their patches.

    Each rule sees the log with the patches of the earlier rules applied. As a
    result, the gates clear impossible presses before debounce examines the
    rest.
    """
    observations = list(log)
    patches: list[Patch] = []
    for spec in specs:
        view = LogView(observations=tuple(apply_patches(observations, patches)))
        patches.extend(spec.patches(view, catalog))
    return patches


def _run_end(times: list[float], stop: int) -> float:
    """The exclusive end time of the run that ends before index ``stop``.

    The last run has no next sample, so it uses the spacing of the samples
    before it.
    """
    if stop < len(times):
        return times[stop]
    if len(times) >= 2:
        return times[-1] + (times[-1] - times[-2])
    return times[-1]


@dataclass(frozen=True, slots=True)
class Debounce:
    """Remove runs of a non-neutral value that are shorter than
    ``min_duration_s``.

    A run is a series of consecutive observations of one key whose payload
    ``field`` holds an equal, non-neutral value. The patch gives a suppressed
    run the neutral value. That is the payload with ``field`` set to
    ``neutral``, or definite absence if ``neutral`` is None.
    """

    signal: Signal
    field: str
    min_duration_s: float
    neutral: Any = None

    @property
    def name(self) -> str:
        return f"debounce:{self.signal}"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for key, series in view.series(self.signal).items():
            times = [obs.time_s for obs in series]
            values = [
                getattr(obs.value, self.field) if obs.value is not None else None for obs in series
            ]
            start = 0
            while start < len(series):
                value = values[start]
                if value is None or value == self.neutral:
                    start += 1
                    continue
                stop = start + 1
                while stop < len(series) and values[stop] == value:
                    stop += 1
                end_s = _run_end(times, stop)
                if end_s - times[start] < self.min_duration_s:
                    source = series[start].value
                    if self.neutral is None or source is None:
                        patched = None
                    else:
                        patched = replace(source, **{self.field: self.neutral})
                    yield Patch(
                        signal=self.signal,
                        key=key,
                        start_s=times[start],
                        end_s=end_s,
                        action=PatchAction.SET,
                        by=self.name,
                        value=patched,
                    )
                start = stop


@dataclass(frozen=True, slots=True)
class FillGap:
    """Fill short neutral gaps between equal neighbors.

    A gap is a sequence of observations whose payload ``field`` holds
    ``neutral``. Definite absence also counts as neutral. The rule fills a gap
    only if the values on the two sides are equal by ``field`` and the gap is
    at most ``max_duration_s`` long. The rule never fills a gap at the start or
    end of a series. The patch gives the gap the value before it.
    """

    signal: Signal
    field: str
    max_duration_s: float
    neutral: Any = None

    @property
    def name(self) -> str:
        return f"fill:{self.signal}"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for key, series in view.series(self.signal).items():
            times = [obs.time_s for obs in series]
            values = [
                getattr(obs.value, self.field) if obs.value is not None else None for obs in series
            ]
            start = 0
            while start < len(series):
                if not (values[start] is None or values[start] == self.neutral):
                    start += 1
                    continue
                stop = start
                while stop < len(series) and (values[stop] is None or values[stop] == self.neutral):
                    stop += 1
                bracketed = 0 < start and stop < len(series)
                if bracketed and times[stop] - times[start] <= self.max_duration_s:
                    before, after = values[start - 1], values[stop]
                    if before is not None and before == after:
                        yield Patch(
                            signal=self.signal,
                            key=key,
                            start_s=times[start],
                            end_s=times[stop],
                            action=PatchAction.SET,
                            by=self.name,
                            value=series[start - 1].value,
                        )
                start = stop


@dataclass(frozen=True, slots=True)
class CompleteLayout:
    """Make the views show an incomplete layout as no UI.

    A layout is complete when every pod has a box and one pod is the camera. In
    a video without UI, steel shafts and tissue edges make one or two pod boxes
    per frame, but never a complete row. The rule keeps a run of incomplete
    layouts if complete layouts are on the two sides of it and it is at most
    ``max_gap_s`` long. The layout of a real UI can lose a pod for a frame or
    two.
    """

    max_gap_s: float

    @property
    def name(self) -> str:
        return "complete_layout"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for key, series in view.series(Signal.LAYOUT).items():
            times = [obs.time_s for obs in series]
            complete = [
                isinstance(obs.value, FrameGeometry) and layout_complete(obs.value)
                for obs in series
            ]
            incomplete = [
                isinstance(obs.value, FrameGeometry) and not layout_complete(obs.value)
                for obs in series
            ]
            start = 0
            while start < len(series):
                if not incomplete[start]:
                    start += 1
                    continue
                stop = start
                while stop < len(series) and incomplete[stop]:
                    stop += 1
                bracketed = (
                    0 < start and stop < len(series) and complete[start - 1] and complete[stop]
                )
                if not (bracketed and times[stop] - times[start] <= self.max_gap_s):
                    yield Patch(
                        signal=Signal.LAYOUT,
                        key=key,
                        start_s=times[start],
                        end_s=_run_end(times, stop),
                        action=PatchAction.SET,
                        by=self.name,
                        value=None,
                    )
                start = stop


_RELEASED = Press(pressed=False)


def _fresh_presses(fs: FrameState) -> Iterator[Observation]:
    for obs in fs.fresh:
        if obs.signal is Signal.PEDALS and isinstance(obs.value, Press) and obs.value.pressed:
            yield obs


def _release(obs: Observation, by: str) -> Patch:
    return Patch(
        signal=Signal.PEDALS,
        key=obs.key,
        start_s=obs.time_s,
        end_s=obs.time_s,
        action=PatchAction.SET,
        by=by,
        value=_RELEASED,
    )


@dataclass(frozen=True, slots=True)
class PedalRequiresInstrument:
    """Remove presses on a pod that has no instrument in the state.

    The state carries the instrument forward. Thus, no instrument means that no
    sensor read an instrument before that time, and a pedal has nothing to
    operate.
    """

    @property
    def name(self) -> str:
        return "pedal_requires_instrument"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for fs in view.frames():
            for obs in _fresh_presses(fs):
                column = obs.key[0]
                if (Signal.INSTRUMENT, column) not in fs.state:
                    yield _release(obs, by=self.name)


@dataclass(frozen=True, slots=True)
class PedalRequiresAction:
    """Remove presses on a pedal for which the instrument declares no action.

    The rule acts only on known facts. An unknown instrument or missing pedal
    data gives no decision. Only a declared empty label set removes presses,
    and only for that pedal color.
    """

    @property
    def name(self) -> str:
        return "pedal_requires_action"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for fs in view.frames():
            for obs in _fresh_presses(fs):
                column, color = obs.key
                instrument = fs.state.get((Signal.INSTRUMENT, column))
                if instrument is None:
                    continue
                resolution = catalog.resolve(payload(instrument, Instrument).name)
                if resolution is None or resolution.entry.pedals is None:
                    continue
                if not resolution.entry.pedals.of(PedalColor(color)).labels:
                    yield _release(obs, by=self.name)


@dataclass(frozen=True, slots=True)
class ArmDigitUnique:
    """Keep an arm digit on at most one pod per frame.

    Each arm has a unique number, so two pods with the same digit are not
    possible. The pod with the highest score keeps the digit. The other pods
    get definite absence and keep their scores.
    """

    @property
    def name(self) -> str:
        return "arm_digit_unique"

    def settings(self) -> dict[str, CorrectionSetting]:
        return {"name": self.name, **asdict(self)}

    def patches(self, view: LogView, catalog: Catalog) -> Iterator[Patch]:
        for fs in view.frames():
            by_digit: dict[int, list[Observation]] = {}
            for obs in fs.fresh:
                if obs.signal is Signal.ARM and isinstance(obs.value, ArmDigit):
                    by_digit.setdefault(obs.value.digit, []).append(obs)
            for claimants in by_digit.values():
                if len(claimants) <= 1:
                    continue
                claimants.sort(key=lambda obs: obs.score, reverse=True)
                for loser in claimants[1:]:
                    yield Patch(
                        signal=Signal.ARM,
                        key=loser.key,
                        start_s=loser.time_s,
                        end_s=loser.time_s,
                        action=PatchAction.SET,
                        by=self.name,
                        value=None,
                    )


_GATE_RULES = {
    "pedal_requires_instrument": PedalRequiresInstrument,
    "pedal_requires_action": PedalRequiresAction,
    "arm_digit_unique": ArmDigitUnique,
}


def _neutral(entry: dict[str, CorrectionSetting], key: str = "neutral") -> CorrectionSetting:
    value = entry[key]
    return tuple(str(item) for item in value) if isinstance(value, list | tuple) else value


def _seconds(entry: dict[str, CorrectionSetting], key: str) -> float:
    value = entry[key]
    if not isinstance(value, int | float):
        raise TypeError(f"correction setting {key!r} must be a number, but it is {value!r}")
    return float(value)


def rules_from_settings(
    settings: Iterable[dict[str, CorrectionSetting]],
) -> tuple[CorrectionSpec, ...]:
    """Make the correction rules from their header entries.

    This function is the inverse of ``settings()``. As a result, a report can
    apply exactly the rules of the parse that wrote the log.

    Raises:
        ValueError: an entry names a rule that this package does not know.
        TypeError: a seconds setting is not a number.
    """
    rules: list[CorrectionSpec] = []
    for entry in settings:
        name = str(entry["name"])
        kind = name.partition(":")[0]
        if kind == "debounce":
            rules.append(
                Debounce(
                    signal=Signal(str(entry["signal"])),
                    field=str(entry["field"]),
                    min_duration_s=_seconds(entry, "min_duration_s"),
                    neutral=_neutral(entry),
                )
            )
        elif kind == "fill":
            rules.append(
                FillGap(
                    signal=Signal(str(entry["signal"])),
                    field=str(entry["field"]),
                    max_duration_s=_seconds(entry, "max_duration_s"),
                    neutral=_neutral(entry),
                )
            )
        elif kind == "complete_layout":
            rules.append(CompleteLayout(max_gap_s=_seconds(entry, "max_gap_s")))
        elif kind in _GATE_RULES:
            rules.append(_GATE_RULES[kind]())
        else:
            valid = sorted(["debounce", "fill", "complete_layout", *_GATE_RULES])
            raise ValueError(f"unknown correction rule {name!r}. Valid kinds: {valid}")
    return tuple(rules)
