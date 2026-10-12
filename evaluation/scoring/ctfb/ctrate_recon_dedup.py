"""One-reconstruction-per-(patient, study) selection for CT-RATE.

CT-RATE ships multiple reconstructions of the same scan
(`<split>_<patient>_<study>_<recon>.nii.gz`, e.g. `valid_1_a_1`, `valid_1_a_2`).
Evaluating every reconstruction over-weights studies that happen to have more of
them and treats near-duplicate volumes as independent samples. We therefore keep
exactly one reconstruction per (patient, study).

Selection rule is copied verbatim from the sibling `probe_bench` project
(`scripts/paper_patient_groups.py::ctrate_dedup_keep`) so the eval unit is
identical across projects: **keep the lowest reconstruction index per
(patient, study)**. Deterministic and id-only, so the kept set is reproducible
and paired comparisons across models stay valid. Unparseable ids are kept once.

CT-RATE validation: 3,039 volumes -> 1,564 studies (1,304 patients).
"""
from __future__ import annotations

import re

# `<split>_<patient>` (e.g. valid_1) _ `<study>` (e.g. a) _ `<recon>` (e.g. 2)
_RECON_RE = re.compile(r"([a-z]+_\d+)_([A-Za-z0-9]+)_(\d+)$")


def parse_key_recon(volume_name: str) -> tuple[tuple, int]:
    """`valid_1_a_2[.nii.gz]` -> (key=("valid_1", "a"), recon=2). Unparseable -> (key, 0)."""
    stem = volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name
    m = _RECON_RE.match(stem)
    if m:
        return (m.group(1), m.group(2)), int(m.group(3))
    return (stem,), 0


def lowest_recon_indices(volume_names) -> list[int]:
    """Row indices keeping the lowest-recon volume per (patient, study), sorted."""
    best: dict[tuple, tuple[int, int]] = {}  # key -> (recon, row_idx)
    for i, v in enumerate(volume_names):
        key, recon = parse_key_recon(str(v))
        if key not in best or recon < best[key][0]:
            best[key] = (recon, i)
    return sorted(idx for _, idx in best.values())
