"""Phase 2 of the in-house orientation re-runs (2026-11-24): the TRAIN-side cohort, shared contract of zfix2_seg,
zfix2_img and zfix2_sym. Stdlib only. Phase 1 (zfix/, test cohort, test table orientation/zfix.tsv) is never modified:
train-side code reuses the phase-1 modules with the env overrides below (orient.py, vista_labels.py, vista_zfix.py,
zfix/seg/*, zfix/imaging/*, zfix/symbolic/* all read them).

Train-side cohort ("train cohort") = union of
  MANIFEST_TRAIN  (3,038: 2,884 train + 152 dev + 2; segmentation / symbolic worksheets; same columns as the test manifest)
  TRAIN_REPORTS   (2,936 rows; COLIPRI ft12 training set) and DEV_REPORTS (153 rows; ft12 eval-during-training set)
The test cohort (2,953) is never part of it.

Job-name contract (group zfix2_seg provides, the others depend on):
  TABLE_JOB     builds TRAIN_TABLE (accnr, flip_z, source) for every train-cohort accnr, same rule as make_zfix.py
  VISTA_GATE    train VISTA labels in use (VISTA_TRAIN_INDEX) are upright: vista_zfix sanity on the train cohort passed
  SEG_GATE      train effusion + nodule masks (SEG_ROOT/lung_masks/<acc>/) complete and sane: zfix_seg sanity passed
"""
from __future__ import annotations

import csv
from pathlib import Path

EB = Path(__file__).resolve().parents[2]                     # external_baselines
REPO = EB.parent
WORK = REPO / "runs/external_baselines/inhouse_rerun"
DERIVED = Path("/workspace/data/inhouse/derived_inhouse_rerun")   # restricted tree (image-derived files)

COHORTS = Path("/workspace/code/text_route/report_writer/data/cohorts")
MANIFEST_TRAIN = COHORTS / "inhouse_seg_manifest_train.csv"
SRC_INHOUSE = Path("/workspace/code/image_route/inhouse")
TRAIN_REPORTS = SRC_INHOUSE / "reports/inhouse_train_reports.csv"
DEV_REPORTS = SRC_INHOUSE / "reports/inhouse_dev_reports.csv"

TRAIN_TABLE = WORK / "orientation/zfix_train.tsv"
VISTA_TRAIN_ORIG = Path("/workspace/data/vista_multilabels/inhouse_train")
VISTA_TRAIN_ZFIX = Path("/workspace/data/vista_multilabels/inhouse_train_zfix")
VISTA_TRAIN_WORK = WORK / "vista_zfix_train"
VISTA_TRAIN_INDEX = VISTA_TRAIN_WORK / "index.tsv"
SEG_WORK = WORK / "zfix2_seg"                                 # text records of the train eff/nod segmentation
SEG_ROOT = DERIVED / "zfix2_seg"                              # masks: SEG_ROOT/lung_masks/<acc>/ (restricted tree)

TABLE_JOB = "zfix2_seg.table"
VISTA_GATE = "zfix2_seg.vista_sanity"
SEG_GATE = "zfix2_seg.sanity"

# env for any train-side job that calls phase-1 code (orient / vista_labels / vista_zfix / zfix.seg read these)
TRAIN_ENV = {
    "INHOUSE_ZFIX_TABLE": str(TRAIN_TABLE),
    "VISTA_ORIG_DIR": str(VISTA_TRAIN_ORIG),
    "VISTA_ZFIX_DIR": str(VISTA_TRAIN_ZFIX),
    "VISTA_ZFIX_INDEX": str(VISTA_TRAIN_INDEX),
    "VISTA_ZFIX_WORK": str(VISTA_TRAIN_WORK),
    "VISTA_ZFIX_MANIFEST": str(MANIFEST_TRAIN),
    "ZFIX_SEG_WORK": str(SEG_WORK),
    "ZFIX_SEG_ROOT": str(SEG_ROOT),
    "IM_DERIVED": str(DERIVED),
}


def export_line(extra: dict | None = None) -> str:
    """`export K=V ...` for a job command (values have no spaces or quotes)"""
    env = dict(TRAIN_ENV, **(extra or {}))
    return "export " + " ".join(f"{k}={v}" for k, v in env.items())


def _accs(csv_path: Path) -> list[str]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [r["VolumeName"].removesuffix(".nii.gz").removesuffix(".npz") for r in csv.DictReader(f)]


def train_cohort() -> list[str]:
    """every train-side accnr, manifest order first, then report-only accnrs in report order (no duplicates)"""
    seen, out = set(), []
    for p in (MANIFEST_TRAIN, TRAIN_REPORTS, DEV_REPORTS):
        for a in _accs(p):
            if a not in seen:
                seen.add(a)
                out.append(a)
    return out
