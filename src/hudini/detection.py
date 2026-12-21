"""Detects boxes with RF-DETR.

:class:`Detector` holds one trained checkpoint. The checkpoint contains its
model class, its resolution, and its class names, so :func:`load_detector`
takes only the file. ``rfdetr`` is an optional dependency, the ``[rfdetr]``
extra. If ``rfdetr`` is missing, :func:`load_detector` returns None. This
module imports torch only inside its functions.
"""

import logging
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

from hudini.schema import Box

logger = logging.getLogger(__name__)

RFDETR_MODEL_NAMES = frozenset(
    {"RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRBase", "RFDETRLarge"}
)
RFDETR_PATCH_SIZE_PX = 16  # DINOv2 patch size in all RFDETR backbones
RFDETR_POSITION_EMBEDDINGS_KEY = "backbone.0.encoder.encoder.embeddings.position_embeddings"


class Detection(NamedTuple):
    """One detected box, in the pixel space of the input image.

    Attributes:
        label: the class name. If the detector has no name for the class, the
            label is the class id as a string.
        score: the confidence of the detector, rounded to four decimals.
    """

    label: str
    score: float
    box: Box


class Detector:
    """A trained RF-DETR checkpoint at its training resolution.

    ``detect`` reads one or more images in one call and never pads the batch.
    If ``batched`` is False, the detector calls the model one time for each
    image. This agrees with the fixed input shape of the compiled model.
    """

    def __init__(
        self,
        model,
        class_names: Mapping[int, str],
        threshold: float,
        batched: bool,
    ) -> None:
        self._model = model
        self._class_names = dict(class_names)
        self._threshold = threshold
        self._batched = batched

    @property
    def labels(self) -> tuple[str, ...]:
        """The class names, in class-id order."""
        return tuple(self._class_names[class_id] for class_id in sorted(self._class_names))

    def detect(self, images: list[np.ndarray]) -> list[list[Detection]]:
        """One list of detections for each RGB image, with the boxes in image
        pixels."""
        if not images:
            return []
        contiguous = [np.ascontiguousarray(image) for image in images]
        if not self._batched or len(contiguous) == 1:
            outputs = [
                self._model.predict(image, threshold=self._threshold) for image in contiguous
            ]
        else:
            outputs = self._model.predict(contiguous, threshold=self._threshold)
        return [self._decode(output) for output in outputs]

    def _decode(self, detections) -> list[Detection]:
        decoded = []
        for xyxy, class_id, confidence in zip(
            detections.xyxy, detections.class_id, detections.confidence, strict=True
        ):
            x0, y0, x1, y1 = (float(value) for value in xyxy)
            decoded.append(
                Detection(
                    label=self._class_names.get(int(class_id), str(int(class_id))),
                    score=round(float(confidence), 4),
                    box=Box(
                        x=round(x0),
                        y=round(y0),
                        w=round(x1 - x0),
                        h=round(y1 - y0),
                    ),
                )
            )
        return decoded


def _checkpoint_metadata(checkpoint: Path) -> tuple[str, int, dict[int, str]]:
    """The model class name, the training resolution, and the class names of a
    checkpoint.

    The load uses ``mmap=True``, so the weights stay on the disk. The
    resolution comes from the count of position embeddings: ``tokens - 1`` is
    ``(resolution / patch size) ** 2``.

    Raises:
        ValueError: the model name is missing or unknown, or the token
            count is not a square.
        KeyError: the checkpoint does not have a required rfdetr key.
    """
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model_name = payload.get("model_name")
    if model_name not in RFDETR_MODEL_NAMES:
        raise ValueError(f"{checkpoint}: model {model_name!r} is not a known rfdetr class")
    tokens = payload["model"][RFDETR_POSITION_EMBEDDINGS_KEY].shape[1] - 1
    side = math.isqrt(tokens)
    if side * side != tokens:
        raise ValueError(f"{checkpoint}: {tokens} position tokens is not a square grid")
    class_names = payload["args"]["class_names"]
    return model_name, side * RFDETR_PATCH_SIZE_PX, dict(enumerate(class_names))


def _adopt_library_loggers() -> None:
    """Route the rf-detr loggers through the root logging configuration.

    If hudini does not log at debug level, the loggers show only errors. The
    library gives its loggers their own handlers and level, and it stops the
    propagation. As a result, the logging configuration of hudini cannot make
    them quiet. The INFO handler of the library writes to stdout, and this
    breaks JSON output. A NullHandler stays, because the library installs its
    handlers only on a logger that has no handlers.

    Call this function after ``import rfdetr`` and before you build a model.
    The build logs warnings about the fine-tuned checkpoint, and a user
    cannot act on them.
    """
    level = logging.NOTSET if logger.isEnabledFor(logging.DEBUG) else logging.ERROR
    names = {"rf-detr", "rfdetr"} | {
        name for name in logging.Logger.manager.loggerDict if name.startswith("rfdetr.")
    }
    for name in names:
        library_logger = logging.getLogger(name)
        library_logger.handlers = [logging.NullHandler()]
        library_logger.setLevel(level)
        library_logger.propagate = True


@contextmanager
def _quiet_transformers_modeling() -> Iterator[None]:
    """Make the transformers model logger show only errors.

    If hudini logs at debug level, the logger does not change. The compile
    step traces the model. The trace reads the ``loss_function`` property of
    the DINOv2 backbone, and this property gives a warning about an unset
    ``loss_type``. The detector never calculates a loss.
    """
    modeling_logger = logging.getLogger("transformers.modeling_utils")
    previous = modeling_logger.level
    if not logger.isEnabledFor(logging.DEBUG):
        modeling_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        modeling_logger.setLevel(previous)


def load_detector(checkpoint: Path, *, threshold: float, batched: bool = False) -> Detector | None:
    """A loaded detector, or None if the detector cannot load.

    If the ``[rfdetr]`` extra is not installed or the checkpoint file is
    missing, the function gives a warning and returns None. If ``batched`` is
    False, the model compiles for single images. Then the model accepts only
    this input shape. If ``batched`` is True, the model stays uncompiled,
    because the read batches change in size and the detector never pads them.

    Raises:
        ValueError: the checkpoint names an unknown model class or has a token
            grid that is not square.
        KeyError: the checkpoint does not have a required rfdetr key.
    """
    if find_spec("rfdetr") is None:
        logger.warning("detector unavailable: install the [rfdetr] extra. Continuing without.")
        return None
    if not checkpoint.exists():
        logger.warning("detector checkpoint missing: %s. Continuing without.", checkpoint)
        return None

    import rfdetr

    _adopt_library_loggers()
    model_name, resolution, class_names = _checkpoint_metadata(checkpoint)
    model = getattr(rfdetr, model_name)(pretrain_weights=str(checkpoint), resolution=resolution)
    predictor = model if batched else _compiled(model)
    return Detector(model=predictor, class_names=class_names, threshold=threshold, batched=batched)


def _compiled(model):
    """The compiled predictor of a model, or the model itself if the compile
    fails.

    rfdetr 1.13 and later return a compiled predictor and do not change the
    model. Older versions compile the model in place and return None. Some
    PyTorch versions do not have the trace function that the compile uses.
    Then the model stays uncompiled. The detections are the same, but slower.
    A user cannot correct this, so the message is at debug level.
    """
    if not hasattr(model, "inference"):
        return model
    try:
        with _quiet_transformers_modeling():
            compiled = model.inference()
    except Exception as error:  # noqa: BLE001
        logger.debug("compilation for inference skipped: %s", error)
        return model
    return model if compiled is None else compiled
