"""In-house COLIPRI token extraction with the orientation fix; otherwise the original extractor, unchanged.

Bug: extract_inhouse_colipri_embeddings._affine builds the torchio affine straight from the NPZ's ITK direction/origin,
which are LPS, while torchio (nibabel) affines are RAS. ToOrientation('RAS') therefore left the CT mirrored L<->R and
A<->P relative to the mask sidecars (inhouse_weights_v2/v3, built from NIfTI with correct affines) and to CT-RATE.
Fix: LPS -> RAS (negate the x and y world rows). Same CLI as the original script.
"""
import importlib.util
import sys

import numpy as np

SRC = "/workspace/code/image_route/inhouse/scripts/extract_inhouse_colipri_embeddings.py"
spec = importlib.util.spec_from_file_location("extract_inhouse_colipri_embeddings", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_lps_affine = m._affine


def _affine_ras(z):
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ _lps_affine(z)


m._affine = _affine_ras
if __name__ == "__main__":
    sys.exit(m.main())
