#!/usr/bin/env python3
"""Map array axes to anatomical directions from a nibabel affine.

TotalSegmentator writes masks in the input NIfTI's voxel grid, so the affine
that came with the CT tells us which array axis is Left-Right / Anterior-
Posterior / Superior-Inferior and in which direction the index increases.  The
aorta-station and effusion-hemithorax geometry need that mapping; the generic
engine primitives (diameter/volume/…) do not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None


@dataclass
class AxisRoles:
    """Which array axis carries each anatomical direction, and the sign of
    increasing index.  ``lr_axis`` is the axis index (0/1/2); ``lr_sign=+1``
    means increasing index moves toward the code letter in ``lr_pos``."""
    lr_axis: int
    ap_axis: int
    si_axis: int
    lr_pos: str  # 'L' or 'R' — anatomical direction of *increasing* lr index
    ap_pos: str  # 'A' or 'P'
    si_pos: str  # 'S' or 'I'

    def toward(self, letter: str) -> tuple[int, int]:
        """(axis, sign) such that moving in ``sign`` along ``axis`` goes toward
        the given anatomical letter (one of L/R/A/P/S/I)."""
        for axis, pos in ((self.lr_axis, self.lr_pos),
                          (self.ap_axis, self.ap_pos),
                          (self.si_axis, self.si_pos)):
            if pos == letter:
                return axis, +1
            if _opposite(pos) == letter:
                return axis, -1
        raise ValueError(f"unknown anatomical letter {letter!r}")


_OPP = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}


def _opposite(letter: str) -> str:
    return _OPP[letter]


def roles_from_axcodes(axcodes) -> AxisRoles:
    """Build :class:`AxisRoles` from a 3-tuple of orientation codes such as
    ``('L','P','S')`` (nibabel ``aff2axcodes``)."""
    axcodes = tuple(axcodes)
    if len(axcodes) != 3:
        raise ValueError(f"expected 3 axcodes, got {axcodes!r}")
    roles = {}
    for axis, code in enumerate(axcodes):
        if code in ("L", "R"):
            roles["lr"] = (axis, code)
        elif code in ("A", "P"):
            roles["ap"] = (axis, code)
        elif code in ("S", "I"):
            roles["si"] = (axis, code)
        else:
            raise ValueError(f"bad axcode {code!r}")
    if set(roles) != {"lr", "ap", "si"}:
        raise ValueError(f"axcodes {axcodes!r} do not cover L/R, A/P, S/I")
    return AxisRoles(
        lr_axis=roles["lr"][0], ap_axis=roles["ap"][0], si_axis=roles["si"][0],
        lr_pos=roles["lr"][1], ap_pos=roles["ap"][1], si_pos=roles["si"][1],
    )


def roles_from_affine(affine) -> AxisRoles:
    if nib is None:  # pragma: no cover
        raise RuntimeError("nibabel required for roles_from_affine")
    return roles_from_axcodes(nib.aff2axcodes(np.asarray(affine)))


def roles_from_nifti(path) -> AxisRoles:
    if nib is None:  # pragma: no cover
        raise RuntimeError("nibabel required for roles_from_nifti")
    return roles_from_affine(nib.load(str(path)).affine)


__all__ = ["AxisRoles", "roles_from_axcodes", "roles_from_affine",
           "roles_from_nifti"]
