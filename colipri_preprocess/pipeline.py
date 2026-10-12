"""High-level CoLIPri preprocessing: path in -> preprocessed image / tensor out."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torchio as tio

from .io import TypePath, read_ct
from .transforms import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_ORIENTATION,
    DEFAULT_PADDING_MODE,
    DEFAULT_SPACING,
    build_colipri_transform,
    build_paper_storage_transform,
)

__all__ = ["PreprocessConfig", "build_transform", "preprocess_ct"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Parameters for the preprocessing transform.

    Defaults reproduce ``microsoft/colipri`` exactly.
    """

    pipeline: str = "colipri"          # "colipri" (model input) or "paper" (offline A.2)
    orientation: str = DEFAULT_ORIENTATION
    # None -> resolved per pipeline in build_transform (2.0 mm colipri, 0.5 mm paper)
    spacing: float | Sequence[float] | None = None
    input_size: int | Sequence[int] = DEFAULT_INPUT_SIZE
    padding_mode: str | float = DEFAULT_PADDING_MODE
    hu_min: int = -1000
    hu_max: int = 1000
    out_min: float = -1.0
    out_max: float = 1.0
    # "paper" pipeline only:
    antialias: bool = True
    image_interpolation: str = "bspline"

    def as_dict(self) -> dict:
        return asdict(self)


def build_transform(config: PreprocessConfig) -> tio.Compose:
    """Build the TorchIO transform described by ``config``."""
    if config.pipeline == "colipri":
        return build_colipri_transform(
            orientation=config.orientation,
            spacing=DEFAULT_SPACING if config.spacing is None else config.spacing,
            input_size=config.input_size,
            padding_mode=config.padding_mode,
            hu_min=config.hu_min,
            hu_max=config.hu_max,
            out_min=config.out_min,
            out_max=config.out_max,
        )
    if config.pipeline == "paper":
        return build_paper_storage_transform(
            orientation=config.orientation,
            spacing=0.5 if config.spacing is None else config.spacing,
            hu_min=config.hu_min,
            hu_max=config.hu_max,
            out_min=config.out_min,
            out_max=config.out_max,
            antialias=config.antialias,
            image_interpolation=config.image_interpolation,
        )
    raise ValueError(f"Unknown pipeline {config.pipeline!r}; expected 'colipri' or 'paper'.")


def preprocess_ct(
    source: TypePath | tio.ScalarImage,
    config: PreprocessConfig | None = None,
    *,
    series_uid: str | None = None,
    transform: tio.Compose | None = None,
) -> tio.ScalarImage:
    """Preprocess one CT scan.

    Parameters
    ----------
    source:
        Path to a DICOM directory or a volume file, or an already-loaded
        ``tio.ScalarImage`` (in Hounsfield units).
    config:
        Preprocessing parameters (defaults reproduce CoLIPri exactly). Ignored
        if ``transform`` is given.
    series_uid:
        Optional DICOM series selector when ``source`` is a folder.
    transform:
        A pre-built transform to reuse across many scans (avoids rebuilding).

    Returns
    -------
    tio.ScalarImage
        The preprocessed image. Its ``.data`` is the ``(1, X, Y, Z)`` float32
        tensor fed to the encoder (values in ``[out_min, out_max]``).
    """
    config = config or PreprocessConfig()
    if transform is None:
        transform = build_transform(config)
    image = source if isinstance(source, tio.ScalarImage) else read_ct(source, series_uid=series_uid)
    out = transform(image)
    assert isinstance(out, tio.ScalarImage)
    return out


def to_batch(images: Sequence[tio.ScalarImage]) -> torch.Tensor:
    """Stack preprocessed images into a ``(B, 1, X, Y, Z)`` batch (as colipri does)."""
    return torch.stack([img.data.float() for img in images])
