"""Replication of the microsoft/colipri CT preprocessing pipeline.

See :mod:`colipri_preprocess.transforms` for the exact, verified pipeline.
"""

from __future__ import annotations

from .io import read_ct, read_dicom_series, list_dicom_series, save_image, save_tensor
from .pipeline import PreprocessConfig, build_transform, preprocess_ct, to_batch
from .transforms import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_ORIENTATION,
    DEFAULT_PADDING_MODE,
    DEFAULT_SPACING,
    build_colipri_transform,
    build_paper_storage_transform,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PreprocessConfig",
    "build_transform",
    "preprocess_ct",
    "to_batch",
    "build_colipri_transform",
    "build_paper_storage_transform",
    "read_ct",
    "read_dicom_series",
    "list_dicom_series",
    "save_image",
    "save_tensor",
    "DEFAULT_ORIENTATION",
    "DEFAULT_SPACING",
    "DEFAULT_INPUT_SIZE",
    "DEFAULT_PADDING_MODE",
]
