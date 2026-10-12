"""CT-CHAT on CT-RATE (the original baselines/ct_chat_merlin/run_ct_chat.py, unchanged) with the HU bug fixed at runtime: the runner
applied the metadata RescaleSlope/Intercept (-1024 / -8192) to CT-RATE NIfTIs that are already in HU (2026-10-12 audit:
426 studies got identical embeddings, the rest lost their lungs). Here every volume gets slope 1 / intercept 0 and keeps
the metadata spacing.    cd /workspace/code/runs/legacy_eval && .venv/bin/python <this file> encode|generate ...
"""
import sys

sys.path.insert(0, "/workspace/code/baselines/ct_chat_merlin")
import run_ct_chat as C  # noqa: E402

_meta = C._load_ct_rate_metadata


def _meta_hu(vol_name):
    m = _meta(vol_name)
    return None if m is None else dict(m, slope=1.0, intercept=0.0)


C._load_ct_rate_metadata = _meta_hu

if __name__ == "__main__":
    C.main()
