"""Shared bits of the zfix2_seg component (phase 2, TRAIN cohort). Stdlib only (imported by done checks under the
launcher's python3 before any phase-1 module is loaded).

  content_for(table)  per-accnr content / header-code table written next to an orientation table by train_table.py
                      (zfix_train.tsv -> zfix_train.vista_content.tsv; column 'header' = the header code used by the rule)
  summary_for(table)  zfix_train.summary.json / .txt
  header_codes(table) accnr -> header code from content_for(table) ({} if missing)
  require_train_env(keys)  refuse to start a wrapper of phase-1 code unless the env points at the TRAIN side
                      (TRAIN_ENV values): the phase-1 modules default to the TEST cohort's table / index / work dirs and
                      would overwrite phase-1 outputs if an export were missing. ZFIX2_SEG_TEST=1 (tests only) instead
                      requires every key to be set and to differ from the phase-1 default.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EB = HERE.parents[2]                                  # external_baselines
if str(EB) not in sys.path:
    sys.path.append(str(EB))
from inhouse_rerun.zfix2 import train_env as T  # noqa: E402

# MANIFEST_TRAIN rows (2,884 train + 152 dev + 2); the phase-1 seg driver refuses a manifest of another size (ZFIX_SEG_N)
N_TRAIN_MANIFEST = 3038
# VISTA re-run stage dir (vista_zfix.py default for VISTA_ZFIX_DIR=inhouse_train_zfix; set explicitly so it is visible)
VISTA_TRAIN_STAGE = T.VISTA_TRAIN_ZFIX.parent / (T.VISTA_TRAIN_ZFIX.name + "_stage")
# NPZ cache the stored train COLIPRI tokens were extracted from (image_route/inhouse/scripts/extract_inhouse_colipri_embeddings.py
# --npz-dir default, used unchanged by image_route/inhouse/extract_ofix.py; ext_train*.log: err=0 for all 3,089 report
# accnrs). Only its headers (direction / spacing / origin, LPS) are read, by the table job.
NPZ_DIR = Path("/workspace/data/inhouse/preprocessed")
# the 53 report-only accnrs = the broken-geometry exclusions of the train series (non-uniform slice spacing,
# max_dev > 0.5 mm; inhouse_seg/MASKS_INVENTORY.md): never converted to NIfTI, so no VISTA label / lung masks ever existed
EXCLUDED_TRAIN = Path("/workspace/third_party/lexpert/results/inhouse_dataset/excluded_accnrs_train.txt")

# environment of every job that runs phase-1 seg code on the train cohort (TRAIN_ENV + the seg driver's two size knobs)
SEG_ENV = dict(T.TRAIN_ENV, ZFIX_SEG_SRC_MANIFEST=str(T.MANIFEST_TRAIN), ZFIX_SEG_N=str(N_TRAIN_MANIFEST))
VISTA_ENV = dict(T.TRAIN_ENV, VISTA_ZFIX_STAGE=str(VISTA_TRAIN_STAGE))

# phase-1 defaults that a train-side wrapper must never fall back to (test-cohort outputs)
_P1 = {
    "INHOUSE_ZFIX_TABLE": str(T.WORK / "orientation/zfix.tsv"),
    "VISTA_ORIG_DIR": "/workspace/data/vista_multilabels/inhouse_test",
    "VISTA_ZFIX_DIR": "/workspace/data/vista_multilabels/inhouse_test_zfix",
    "VISTA_ZFIX_INDEX": str(T.WORK / "vista_zfix/index.tsv"),
    "VISTA_ZFIX_WORK": str(T.WORK / "vista_zfix"),
    "VISTA_ZFIX_MANIFEST": "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv",
    "VISTA_ZFIX_STAGE": "/workspace/data/vista_multilabels/inhouse_test_zfix_stage",
    "ZFIX_SEG_WORK": str(T.WORK / "zfix_seg"),
    "ZFIX_SEG_ROOT": str(T.DERIVED / "zfix_seg"),
    "ZFIX_SEG_SRC_MANIFEST": "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv",
    "ZFIX_SEG_N": "2953",
}
SEG_KEYS = ("INHOUSE_ZFIX_TABLE", "VISTA_ORIG_DIR", "VISTA_ZFIX_DIR", "VISTA_ZFIX_INDEX", "ZFIX_SEG_WORK", "ZFIX_SEG_ROOT",
            "ZFIX_SEG_SRC_MANIFEST", "ZFIX_SEG_N")
VISTA_KEYS = ("INHOUSE_ZFIX_TABLE", "VISTA_ORIG_DIR", "VISTA_ZFIX_DIR", "VISTA_ZFIX_INDEX", "VISTA_ZFIX_WORK",
              "VISTA_ZFIX_MANIFEST", "VISTA_ZFIX_STAGE")


def content_for(table) -> Path:
    t = Path(table)
    return t.with_name(t.name[:-4] + ".vista_content.tsv" if t.name.endswith(".tsv") else t.name + ".vista_content.tsv")


def summary_for(table, ext="json") -> Path:
    t = Path(table)
    return t.with_name((t.name[:-4] if t.name.endswith(".tsv") else t.name) + f".summary.{ext}")


def header_codes(table) -> dict:
    try:
        with open(content_for(table), newline="", encoding="utf-8") as f:
            return {r["accnr"]: (r.get("header") or "").strip() for r in csv.DictReader(f, delimiter="\t")}
    except (OSError, KeyError):
        return {}


def require_train_env(keys, want=None):
    want = dict(SEG_ENV, **VISTA_ENV) if want is None else want
    if os.environ.get("ZFIX2_SEG_TEST") == "1":
        bad = [k for k in keys if not os.environ.get(k) or os.path.normpath(os.environ[k]) == os.path.normpath(_P1[k])]
        if bad:
            raise SystemExit(f"[zfix2_seg] test mode: {bad} unset or equal to the phase-1 (test cohort) default")
        return
    bad = [f"{k}={os.environ.get(k)!r} (want {want[k]})" for k in keys if os.environ.get(k) != want[k]]
    if bad:
        raise SystemExit("[zfix2_seg] refusing to run phase-1 code outside the train env: " + "; ".join(bad))
