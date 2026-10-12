"""Reading CT volumes into TorchIO images and writing preprocessed outputs.

Mirrors what ``colipri.processor.Processor.process_images`` accepts (a path or a
``tio.ScalarImage``) but adds robust DICOM-series handling for real-world folders
that may contain more than one series.

Intensities are expected in Hounsfield units. SimpleITK/ITK apply the DICOM
``RescaleSlope``/``RescaleIntercept`` when reading a series, so DICOM inputs come
out in HU automatically; NIfTI/MHA/NRRD inputs must already be stored in HU.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np
import torch
import torchio as tio

try:  # SimpleITK is optional at import time; only needed for explicit DICOM handling.
    import SimpleITK as sitk
except Exception:  # pragma: no cover
    sitk = None  # type: ignore[assignment]


@contextlib.contextmanager
def _quiet_itk():
    """Silence ITK's noisy 'No Series were found' stderr warnings during scanning."""
    if sitk is None:
        yield
        return
    try:
        prev = bool(sitk.ProcessObject.GetGlobalWarningDisplay())
    except Exception:
        prev = None
    try:
        sitk.ProcessObject.SetGlobalWarningDisplay(False)
    except Exception:
        pass
    try:
        yield
    finally:
        if prev is not None:
            try:
                sitk.ProcessObject.SetGlobalWarningDisplay(prev)
            except Exception:
                pass

TypePath = str | os.PathLike

# Suffixes TorchIO/ITK read directly as a single-file volume.
_VOLUME_SUFFIXES = {
    ".nii", ".gz", ".mha", ".mhd", ".nrrd", ".nhdr", ".img", ".hdr", ".vtk", ".dcm",
}

__all__ = [
    "read_ct",
    "read_dicom_series",
    "list_dicom_series",
    "save_image",
    "save_tensor",
    "image_to_tensor",
]


def _sitk_to_image(sitk_image: "sitk.Image") -> tio.ScalarImage:
    """Convert a SimpleITK image to a ``tio.ScalarImage`` (version-robust)."""
    from_sitk = getattr(tio.ScalarImage, "from_sitk", None)
    if from_sitk is not None:
        return from_sitk(sitk_image)
    from torchio.data.io import sitk_to_nib  # fallback for older TorchIO

    data, affine = sitk_to_nib(sitk_image)
    return tio.ScalarImage(tensor=torch.as_tensor(np.asarray(data)), affine=affine)


def list_dicom_series(directory: TypePath) -> list[tuple[str, list[str]]]:
    """List ``(series_uid, sorted_file_paths)`` for every DICOM series in a folder.

    Searches ``directory`` and, if no series is found at the top level, recurses.
    """
    if sitk is None:
        raise RuntimeError("SimpleITK is required to read DICOM series but is not installed.")
    directory = str(directory)
    reader = sitk.ImageSeriesReader()
    series: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    # Always scan the whole tree (top level + every subdirectory) so nested
    # series are never missed, even when the root itself holds loose DICOM files.
    roots = [directory] + [r for r, _dirs, _files in os.walk(directory) if r != directory]
    with _quiet_itk():
        for root in roots:
            for uid in reader.GetGDCMSeriesIDs(root):
                if uid in seen:  # a series UID is unique; avoid double-counting
                    continue
                files = reader.GetGDCMSeriesFileNames(root, uid)
                if files:
                    seen.add(uid)
                    series.append((uid, list(files)))
    return series


def read_dicom_series(
    directory: TypePath, *, series_uid: str | None = None
) -> tio.ScalarImage:
    """Read a DICOM series from a folder into a ``tio.ScalarImage`` (HU).

    When several series are present, the one with the most slices is chosen
    unless ``series_uid`` selects a specific one.
    """
    if sitk is None:
        raise RuntimeError("SimpleITK is required to read DICOM series but is not installed.")
    series = list_dicom_series(directory)
    if not series:
        raise FileNotFoundError(f"No DICOM series found under {directory!r}")

    if series_uid is not None:
        match = [files for uid, files in series if uid == series_uid]
        if not match:
            available = ", ".join(uid for uid, _ in series)
            raise ValueError(f"Series {series_uid!r} not found. Available: {available}")
        files = match[0]
    else:
        files = max(series, key=lambda uf: len(uf[1]))[1]

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    return _sitk_to_image(reader.Execute())


def read_ct(path: TypePath, *, series_uid: str | None = None) -> tio.ScalarImage:
    """Read a CT volume (DICOM directory or single volume file) into a TorchIO image.

    * A directory is treated as a DICOM series (see :func:`read_dicom_series`).
    * A single file (``.nii``, ``.nii.gz``, ``.mha``, ``.nrrd``, ...) is read by
      TorchIO/ITK directly.
    """
    p = Path(path)
    if p.is_dir():
        return read_dicom_series(p, series_uid=series_uid)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    return tio.ScalarImage(str(p))


def image_to_tensor(image: tio.ScalarImage) -> torch.Tensor:
    """Return the ``(1, X, Y, Z)`` float32 tensor a single image contributes to a batch."""
    return image.data.float()


def save_image(image: tio.ScalarImage, path: TypePath) -> Path:
    """Save a (preprocessed) image as a NIfTI/ITK volume, preserving the affine."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(path))
    return path


def save_tensor(image: tio.ScalarImage, path: TypePath) -> Path:
    """Save just the intensity tensor (shape ``(1, X, Y, Z)``) as ``.pt`` or ``.npy``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = image_to_tensor(image)
    if path.suffix == ".npy":
        np.save(str(path), tensor.numpy())
    else:
        torch.save(tensor, str(path))
    return path
