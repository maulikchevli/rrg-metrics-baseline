"""CoLIPri CT preprocessing transforms.

This module rebuilds, from first principles, the exact TorchIO preprocessing
pipeline shipped with ``microsoft/colipri`` (Wald et al., 2026, arXiv:2510.15042).

Ground truth (verified byte-for-byte against the released config):

* Root config ``src/colipri/configs/config.yaml`` sets the variables::

      input_size:   192          # voxels (cube edge)
      spacing:      2            # mm, isotropic
      padding_mode: minimum      # np.pad mode used when the volume is smaller than 192^3
      orientation:  RAS          # anatomical target orientation

* Transform ``src/colipri/configs/processor/image_transform/default.yaml`` is a
  ``torchio.Compose`` of, *in this order*:

      1. ToOrientation(orientation=RAS)
      2. Resample(target=2, image_interpolation=linear,
                  label_interpolation=nearest, antialias=False)
      3. Clamp(out_min=-1000, out_max=1000)                      # Hounsfield units
      4. RescaleIntensity(in_min_max=(-1000, 1000),
                          out_min_max=(-1, 1), percentiles=(0, 100))
      5. CropOrPad(target_shape=(192, 192, 192), padding_mode=minimum)

  i.e. reorient -> resample to 2 mm iso -> clip HU to [-1000, 1000] ->
  linearly map [-1000, 1000] HU to [-1, 1] -> center crop/pad to a 192^3 cube.

The ``colipri`` package feeds ``image.data`` (shape ``(1, 192, 192, 192)``,
float32, values in ``[-1, 1]``) straight into the Primus vision encoder.

Notes
-----
* The released README repr prints ``orientation: SAR+`` for the processed image.
  That is an artifact of an old TorchIO ``__repr__``; on TorchIO 1.1.0 - 1.2.x the
  reorientation reports ``RAS`` and, crucially, produces a *byte-identical* array.
  Verified: the full pipeline output is bit-for-bit equal across TorchIO 1.1.0
  and 1.2.1 (the range pinned by colipri's ``pyproject.toml``: ``>=1.1.0,<2``).
* ``antialias=False`` matches the released processor. Down-sampling a fine
  in-plane axis (e.g. 0.7 mm -> 2 mm) therefore does *not* apply a Gaussian
  pre-filter. This is deliberate on their part; see :func:`build_paper_storage_transform`
  for the anti-aliased *offline* pipeline described in the paper's Appendix A.2.
"""

from __future__ import annotations

from typing import Sequence

import torchio as tio

# --- Ground-truth constants (microsoft/colipri configs/config.yaml) ---------
DEFAULT_ORIENTATION: str = "RAS"
DEFAULT_SPACING: float = 2.0          # mm, isotropic
DEFAULT_INPUT_SIZE: int = 192         # voxels, cube edge
DEFAULT_PADDING_MODE: str = "minimum"

HU_MIN: int = -1000                   # Hounsfield-unit clip / rescale bounds
HU_MAX: int = 1000
OUT_MIN: float = -1.0                 # model input intensity range
OUT_MAX: float = 1.0

__all__ = [
    "DEFAULT_ORIENTATION",
    "DEFAULT_SPACING",
    "DEFAULT_INPUT_SIZE",
    "DEFAULT_PADDING_MODE",
    "HU_MIN",
    "HU_MAX",
    "OUT_MIN",
    "OUT_MAX",
    "build_colipri_transform",
    "build_paper_storage_transform",
]


def build_colipri_transform(
    *,
    orientation: str = DEFAULT_ORIENTATION,
    spacing: float | Sequence[float] = DEFAULT_SPACING,
    input_size: int | Sequence[int] = DEFAULT_INPUT_SIZE,
    padding_mode: str | float = DEFAULT_PADDING_MODE,
    hu_min: int = HU_MIN,
    hu_max: int = HU_MAX,
    out_min: float = OUT_MIN,
    out_max: float = OUT_MAX,
) -> tio.Compose:
    """Return the exact CoLIPri model-input preprocessing transform.

    With all defaults this reproduces ``colipri.get_processor()._image_transform``
    bit-for-bit. Keyword overrides mirror the demo notebook's higher-resolution
    variant, e.g. ``build_colipri_transform(spacing=1.0, input_size=384)``.

    Parameters
    ----------
    orientation:
        Anatomical target orientation code passed to ``tio.ToOrientation``.
    spacing:
        Target voxel spacing in mm. A scalar means isotropic.
    input_size:
        Output cube edge length in voxels. A scalar means a cube.
    padding_mode:
        Passed to ``tio.CropOrPad``. ``"minimum"`` pads with each volume's
        minimum value (i.e. air / -1 after rescaling); a number pads with that
        constant.
    hu_min, hu_max:
        Hounsfield-unit clip window and the input range for the linear rescale.
    out_min, out_max:
        Output intensity range fed to the encoder.
    """
    if isinstance(input_size, int):
        target_shape = (input_size, input_size, input_size)
    else:
        target_shape = tuple(int(s) for s in input_size)
        if len(target_shape) != 3:
            raise ValueError(f"input_size must be an int or length-3, got {input_size!r}")

    return tio.Compose(
        [
            tio.ToOrientation(orientation=orientation),
            tio.Resample(
                target=spacing,
                image_interpolation="linear",
                label_interpolation="nearest",
                antialias=False,
            ),
            tio.Clamp(out_min=hu_min, out_max=hu_max),
            tio.RescaleIntensity(
                in_min_max=(hu_min, hu_max),
                out_min_max=(out_min, out_max),
                percentiles=(0, 100),
            ),
            tio.CropOrPad(target_shape=target_shape, padding_mode=padding_mode),
        ]
    )


def build_paper_storage_transform(
    *,
    orientation: str = DEFAULT_ORIENTATION,
    spacing: float | Sequence[float] = 0.5,
    hu_min: int = HU_MIN,
    hu_max: int = HU_MAX,
    out_min: float = OUT_MIN,
    out_max: float = OUT_MAX,
    antialias: bool = True,
    image_interpolation: str = "bspline",
) -> tio.Compose:
    """The paper's *offline / storage* preprocessing (Appendix A.2).

    Used to build the NIfTI-Zarr Gaussian pyramid the model was pre-trained from.
    It differs from :func:`build_colipri_transform` in that it:

    * rescales/clips intensities *before* resampling (``HU / 1000`` then clip),
    * resamples to 0.5 mm isotropic with **B-spline** interpolation and an
      **anti-aliasing** Gaussian filter on down-sampled axes, and
    * does **not** crop/pad to a fixed cube (crops are taken during training).

    The paper stored each volume at 0.5, 1 and 2 mm (a three-level pyramid);
    build the coarser levels by calling this with ``spacing=1.0`` / ``2.0`` or by
    successively resampling the 0.5 mm output.

    This is provided for completeness / re-training. For encoding scans with the
    released weights, use :func:`build_colipri_transform` instead.
    """
    return tio.Compose(
        [
            tio.ToOrientation(orientation=orientation),
            # "Dividing HU by 1000 ... then clipping values outside [-1, 1]"
            tio.Clamp(out_min=hu_min, out_max=hu_max),
            tio.RescaleIntensity(
                in_min_max=(hu_min, hu_max),
                out_min_max=(out_min, out_max),
                percentiles=(0, 100),
            ),
            tio.Resample(
                target=spacing,
                image_interpolation=image_interpolation,
                label_interpolation="nearest",
                antialias=antialias,
            ),
        ]
    )
