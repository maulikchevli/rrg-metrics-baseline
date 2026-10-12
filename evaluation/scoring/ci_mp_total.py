"""CT-RATE measurement precision/F1 under the DECK definition — total-emit mP.

The deck's Frame-2 mP = matched-GT / TOTAL emitted (across ALL predicted
studies, incl. studies with no GT measurement — so over-emission/hallucination
is penalised). ci_bootstrap.py's measurement mP uses the GT-having scope only
(denominator 841), which inflates it ~7 pts. This script bootstraps the deck
definition at the study grain so Frame-2 mP/mF1 can be CI-decorated.

Per study (dedup to lowest recon):
  emit    = #findings with a size_mm in the prediction (ALL studies)
  pt_rec  = #GT point-measurements matched   (0 if no GT)
  pt_gt   = #GT point-measurements           (0 if no GT)
Bootstrap studies -> mP = 100*Σpt_rec/Σemit ; mR = 100*Σpt_rec/Σpt_gt ;
mF1 = harmonic(mP, mR).

Writes: BOOTSTRAP_DIR/mp_total_ci.json   {arm: {mP:{pt,lo,hi}, mF1:{...}}}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE_DIR = "/workspace/code"
sys.path.insert(0, BASE_DIR)
from vlm_rrg.eval.measurement_metrics import (  # noqa: E402
    _import_extractor_helpers, load_gt, build_predictions, score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, BOOTSTRAP_DIR, MEASUREMENT_GT_CSV  # noqa: E402


def _per_study(arm, extract_findings, lri, gt_union) -> list[dict]:
    mf, *_ = build_predictions(arm.normalized_path, extract_findings, lri)
    u = score(mf, gt_union, return_per_study=True)
    ps = {r["study"]: r for r in u.get("per_study", [])}
    recs = []
    for s, findings in mf.items():
        emit = sum(1 for f in findings if f.get("size_mm") is not None)
        r = ps.get(s)
        recs.append({"emit": emit,
                     "pt_rec": (r["pt_rec"] if r else 0),
                     "pt_gt": (r["pt_gt"] if r else 0)})
    return recs


def _bootstrap(recs: list[dict], B: int, seed: int) -> dict:
    S = len(recs)
    emit = np.array([r["emit"] for r in recs], float)
    rec = np.array([r["pt_rec"] for r in recs], float)
    gt = np.array([r["pt_gt"] for r in recs], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))

    def _pt(e, m, g):
        mP = 100.0 * m / e if e else np.nan
        mR = 100.0 * m / g if g else np.nan
        mF1 = 2 * mP * mR / (mP + mR) if (mP == mP and mR == mR and (mP + mR)) else np.nan
        return mP, mR, mF1

    mP_b = np.empty(B); mF1_b = np.empty(B)
    for b in range(B):
        i = idx[b]
        p, _, f = _pt(emit[i].sum(), rec[i].sum(), gt[i].sum())
        mP_b[b] = p; mF1_b[b] = f
    pP, _, pF1 = _pt(emit.sum(), rec.sum(), gt.sum())

    def ci(arr, point):
        a = arr[~np.isnan(arr)]
        return {"point": float(point),
                "ci_lo": float(np.percentile(a, 2.5)) if a.size else float("nan"),
                "ci_hi": float(np.percentile(a, 97.5)) if a.size else float("nan"),
                "n_studies": S}
    return {"mP": ci(mP_b, pP), "mF1": ci(mF1_b, pF1)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    extract_findings, lri = _import_extractor_helpers()
    gt_union, _gt_strict, _n = load_gt(MEASUREMENT_GT_CSV)

    out: dict = {}
    for arm in ARMS:
        if arm.dataset != "ct_rate" or arm.skip_measurement:
            continue
        if not arm.normalized_path.exists():
            continue
        recs = _per_study(arm, extract_findings, lri, gt_union)
        tot_emit = sum(r["emit"] for r in recs)
        if tot_emit == 0:
            continue
        res = _bootstrap(recs, args.bootstrap_B, args.seed)
        out[arm.name] = {"display": arm.display, "group": arm.group, **res}
        print(f"  {arm.name:30s} mP {res['mP']['point']:5.1f} "
              f"[{res['mP']['ci_lo']:.1f},{res['mP']['ci_hi']:.1f}]  "
              f"mF1 {res['mF1']['point']:5.1f} [{res['mF1']['ci_lo']:.1f},{res['mF1']['ci_hi']:.1f}]")

    (BOOTSTRAP_DIR / "mp_total_ci.json").write_text(json.dumps(out, indent=2))
    print(f"[mp-total] wrote mp_total_ci.json ({len(out)} arms)")


if __name__ == "__main__":
    main()
