"""MeasureCT geometry engine — deterministic measurements over 3D masks.

Fixed measurement API (pure functions, no GPU):
    engine       find/diameter/long_axis/short_axis/thickness/volume/recist/hu_stats
    aorta        aorta station diameter (centerline max-inscribed cross-section)
    effusion     pleural effusion thickness per hemithorax
    orientation  map array axes to anatomical directions (from a NIfTI affine)
"""
from . import engine, orientation, aorta, effusion  # noqa: F401
from .engine import (  # noqa: F401
    Component, find, volume, volume_ml, voxel_volume_mm3,
    diameter, long_axis, short_axis, max_feret, min_feret,
    recist, thickness, hu_stats, pca_extents,
)
from .orientation import (  # noqa: F401
    AxisRoles, roles_from_axcodes, roles_from_affine, roles_from_nifti,
)
from .aorta import aorta_stations, inscribed_diameters, cross_section_diameters  # noqa: F401
from .effusion import effusion_thickness, split_hemithoraces  # noqa: F401
