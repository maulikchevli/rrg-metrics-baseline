"""Reviewer-defense controls for the measurement claims (CT-RATE arms).

Two sub-commands, both CPU-only, both reuse the EXACT deck scorer
(vlm_rrg.eval.measurement_metrics) + arm registry (ci_arms) so the observed
numbers reproduce tables_only_with_CIs.

  permutation  (#1) Over-emission / chance-recall null.
      For each arm, re-match its emitted sizes against OTHER studies' GT
      (K random study permutations). Reports observed union recall & w2mm,
      the permutation-null mean + 95% range, net = observed - null, and an
      empirical p (fraction of permutations whose recall >= observed).
      An over-emitter (prompt: ~11k emits) gets a HIGH null floor; net recall
      is the honest "how much is real vs closest-candidate chance" number.

  provenance   (#2b) Mask-geometry traceability for EVERY arm.
      Reference = the per-study worksheet items with provenance=="mask-geometry"
      (records_vista_val_fixed; includes non-reported values => not threshold-
      limited). For each arm, the share of emitted mm-numbers within tol of a
      mask-geometry value for the SAME study. Symbolic should be ~high (their
      numbers come from the worksheet); image arms low => their numbers are
      not mask-real. This is the honest precision replacement that does NOT
      penalise emitting a true number the terse reference happened to omit.

(#2 inv-num for the blank 2B rows is just `ci_fab.py` over all arms -- run from
the launcher, not here.)
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = "/workspace/code"
sys.path.insert(0, BASE_DIR)
from vlm_rrg.eval.measurement_metrics import (  # noqa: E402
    _import_extractor_helpers, load_gt, build_predictions, score, study,
)

CI_SCRIPTS = Path("/workspace/code/evaluation/scoring")
sys.path.insert(0, str(CI_SCRIPTS))
from ci_arms import ARMS, MEASUREMENT_GT_CSV  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
WORKSHEET_DIR = Path(
    "/workspace/code/text_route/vista_worksheets/value_dump/records_vista_val_fixed"
)
NUM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm)", re.I)
SEED = 20261007


def _ct_rate_arms():
    return [a for a in ARMS if a.dataset == "ct_rate" and not getattr(a, "skip_measurement", False)
            and a.normalized_path.exists()]


# ----------------------------------------------------------------- permutation


def permutation_null(K: int) -> dict:
    extract_findings, lri = _import_extractor_helpers()
    gt_union, _gt_strict, n_gt = load_gt(MEASUREMENT_GT_CSV)
    keys = list(gt_union.keys())
    n = len(keys)
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(n) for _ in range(K)]
    print(f"[perm] GT studies = {n_gt}; K = {K} permutations\n", flush=True)

    def recall_w2(mf, gt):
        r = score(mf, gt)
        return r["recall"], (r["w2"] or 0.0), r["emit"]

    out: dict = {}
    for arm in _ct_rate_arms():
        mf, *_ = build_predictions(arm.normalized_path, extract_findings, lri)
        obs_rec, obs_w2, emit = recall_w2(mf, gt_union)
        null_rec = np.empty(K)
        null_w2 = np.empty(K)
        for b, p in enumerate(perms):
            gt_perm = {keys[i]: gt_union[keys[p[i]]] for i in range(n)}
            null_rec[b], null_w2[b], _ = recall_w2(mf, gt_perm)
        net = obs_rec - float(null_rec.mean())
        p_emp = float((null_rec >= obs_rec).mean())
        rec = {
            "display": arm.display, "group": arm.group, "emit": int(emit),
            "obs_recall": round(obs_rec, 2),
            "null_recall_mean": round(float(null_rec.mean()), 2),
            "null_recall_lo": round(float(np.percentile(null_rec, 2.5)), 2),
            "null_recall_hi": round(float(np.percentile(null_rec, 97.5)), 2),
            "net_recall": round(net, 2),
            "p_emp": p_emp,
            "obs_w2mm": round(obs_w2, 2),
            "null_w2mm_mean": round(float(null_w2.mean()), 2),
        }
        out[arm.name] = rec
        print(f"  {arm.display:28s} emit={emit:6d}  obs_rec={obs_rec:5.1f}  "
              f"null={rec['null_recall_mean']:5.1f}[{rec['null_recall_lo']:.1f},{rec['null_recall_hi']:.1f}]  "
              f"NET={net:5.1f}  p={p_emp:.3f}   obs_w2={obs_w2:5.1f} null_w2={rec['null_w2mm_mean']:5.1f}",
              flush=True)
    return out


# ------------------------------------------------------------------ provenance


def _worksheet_values() -> dict[str, list[float]]:
    """study_id -> list of mask-geometry size_mm values (union over recons)."""
    ws: dict[str, list[float]] = defaultdict(list)
    files = sorted(glob.glob(str(WORKSHEET_DIR / "*.json")))
    for fp in files:
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        s = study(d.get("VolumeName", Path(fp).stem + ".nii.gz"))
        for it in d.get("items", []):
            if it.get("provenance") == "mask-geometry" and it.get("size_mm") is not None:
                ws[s].append(float(it["size_mm"]))
    print(f"[prov] worksheet: {len(files)} records -> {len(ws)} studies with mask-geometry values",
          flush=True)
    return ws


def _pred_numbers_mm(text: str) -> list[float]:
    out = []
    for v, u in NUM.findall(text or ""):
        try:
            x = float(v.replace(",", "."))
        except ValueError:
            continue
        out.append(x * 10.0 if u.lower() == "cm" else x)
    return out


def _study_of(vn: str) -> str:
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", vn))


def provenance(tol_mm: float, B: int) -> dict:
    ws = _worksheet_values()
    rng = np.random.default_rng(SEED)
    out: dict = {}
    for arm in _ct_rate_arms():
        # per-scan (emit, traceable)
        per = defaultdict(lambda: [0, 0])  # study -> [emit, traceable]
        with open(arm.normalized_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                vn = r.get("volume_name") or r.get("VolumeName") or ""
                s = _study_of(vn)
                wv = ws.get(s, [])
                for pv in _pred_numbers_mm(r.get("prediction", "")):
                    per[s][0] += 1
                    if any(abs(pv - w) <= tol_mm for w in wv):
                        per[s][1] += 1
        studies = list(per.keys())
        emit = np.array([per[s][0] for s in studies], float)
        trc = np.array([per[s][1] for s in studies], float)
        tot_e, tot_t = emit.sum(), trc.sum()
        if tot_e == 0:
            continue
        S = len(studies)
        boots = np.empty(B)
        idx = rng.integers(0, S, size=(B, S))
        for b in range(B):
            i = idx[b]
            e = emit[i].sum()
            boots[b] = (100.0 * trc[i].sum() / e) if e else np.nan
        bc = boots[~np.isnan(boots)]
        rec = {
            "display": arm.display, "group": arm.group,
            "mask_traceable_pct": round(100.0 * tot_t / tot_e, 2),
            "ci_lo": round(float(np.percentile(bc, 2.5)), 2) if bc.size else None,
            "ci_hi": round(float(np.percentile(bc, 97.5)), 2) if bc.size else None,
            "total_emit": int(tot_e), "total_traceable": int(tot_t), "n_studies": S,
            "tol_mm": tol_mm,
        }
        out[arm.name] = rec
        print(f"  {arm.display:28s} mask-traceable {rec['mask_traceable_pct']:5.1f}% "
              f"[{rec['ci_lo']},{rec['ci_hi']}]  (emit={int(tot_e)}, trc={int(tot_t)})", flush=True)
    return out


# --------------------------------------------------------------- volume sweep

# finding_type -> governing classifier label (reportability prob lives in
# findings_classifier). Geometry items (aorta, ...) carry no label and fall back
# to their native `reportable` flag (normal-caliber => dropped first).
FT2LABEL = {
    "nodule": "Lung nodule",
    "pleural_effusion": "Pleural effusion",
    "pericardial_effusion": "Pericardial effusion",
    "lymph_node": "Lymphadenopathy",
}


def _item_score(item: dict, fc: dict) -> float:
    ft = item.get("finding_type")
    lab = FT2LABEL.get(ft)
    if lab is not None and lab in fc:
        return float(fc[lab])
    if item.get("classifier_prob") is not None:
        return float(item["classifier_prob"])
    return 1.0 if item.get("reportable") else 0.0


def _load_worksheet_items():
    """study -> list of {finding_type, size_mm, score}. 'all' set."""
    per: dict[str, list[dict]] = defaultdict(list)
    for fp in sorted(glob.glob(str(WORKSHEET_DIR / "*.json"))):
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        fc = d.get("findings_classifier", {})
        if not fc:
            continue
        s = study(d.get("VolumeName", Path(fp).stem + ".nii.gz"))
        for it in d.get("items", []):
            if it.get("size_mm") is None:
                continue
            per[s].append({"finding_type": it["finding_type"],
                           "size_mm": float(it["size_mm"]),
                           "score": _item_score(it, fc),
                           "labelled": it.get("finding_type") in FT2LABEL})
    return per


def _mf_at_threshold(items_by_study, tau, labelled_only):
    mf: dict[str, list[dict]] = defaultdict(list)
    emit = 0
    for s, items in items_by_study.items():
        for it in items:
            if labelled_only and not it["labelled"]:
                continue
            if it["score"] >= tau:
                mf[s].append({"finding_type": it["finding_type"], "size_mm": it["size_mm"]})
                emit += 1
    return mf, emit


def _obs_null(mf, gt_union, keys, perms):
    r = score(mf, gt_union)
    obs, w2, mae = r["recall"], (r["w2"] or 0.0), r["MAE"]
    n = len(keys)
    nulls = np.empty(len(perms))
    for b, p in enumerate(perms):
        gp = {keys[i]: gt_union[keys[p[i]]] for i in range(n)}
        nulls[b] = score(mf, gp)["recall"]
    return obs, float(nulls.mean()), obs - float(nulls.mean()), w2, mae


def volume_sweep(K: int, target_per_study: float) -> dict:
    gt_union, _s, n_gt = load_gt(MEASUREMENT_GT_CSV)
    keys = list(gt_union.keys())
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(len(keys)) for _ in range(K)]
    items = _load_worksheet_items()
    N_STUDIES = 1564
    grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
            0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 0.99, 1.01]
    out: dict = {"_meta": {"target_per_study": target_per_study, "K": K,
                           "image_arm_ref": "see permutation_null.json (emit/std ~0.49, NET ~10-13)"}}
    for track, lonly in (("all_items", False), ("labelled_findings", True)):
        curve = []
        for tau in grid:
            mf, emit = _mf_at_threshold(items, tau, lonly)
            eps = emit / N_STUDIES
            obs, null, net, w2, mae = _obs_null(mf, gt_union, keys, perms)
            curve.append({"tau": tau, "emit": emit, "emit_per_study": round(eps, 3),
                          "recall": round(obs, 2), "null": round(null, 2), "net_recall": round(net, 2),
                          "w2mm": round(w2, 2), "MAE": (round(mae, 2) if mae else None)})
        # interpolate metrics at target_per_study (monotone in tau -> in eps)
        pts = sorted(curve, key=lambda r: r["emit_per_study"])
        matched = None
        for a, b in zip(pts, pts[1:]):
            if a["emit_per_study"] <= target_per_study <= b["emit_per_study"]:
                lo, hi = a, b
                span = (hi["emit_per_study"] - lo["emit_per_study"]) or 1e-9
                f = (target_per_study - lo["emit_per_study"]) / span
                matched = {m: round(lo[m] + f * (hi[m] - lo[m]), 2)
                           for m in ("recall", "net_recall", "w2mm", "MAE")
                           if lo[m] is not None and hi[m] is not None}
                matched["bracket_emit_per_study"] = [lo["emit_per_study"], hi["emit_per_study"]]
                break
        out[track] = {"curve": curve, f"matched_at_{target_per_study}_per_study": matched}
        print(f"\n[sweep:{track}] (worksheet, training-free; GT studies={n_gt})")
        print(f"  {'tau':>5s}{'emit/std':>9s}{'recall':>8s}{'null':>7s}{'NET':>7s}{'w2mm':>7s}{'MAE':>7s}")
        for r in curve:
            print(f"  {r['tau']:5.2f}{r['emit_per_study']:9.2f}{r['recall']:8.1f}{r['null']:7.1f}"
                  f"{r['net_recall']:7.1f}{r['w2mm']:7.1f}{(r['MAE'] or 0):7.2f}")
        if matched:
            print(f"  >> at matched {target_per_study}/study: "
                  f"recall={matched.get('recall')}, NET={matched.get('net_recall')}, "
                  f"w2mm={matched.get('w2mm')}, MAE={matched.get('MAE')}  "
                  f"(vs image arms NET ~10-13, MAE 6.9-9.3)")
        else:
            print(f"  >> target {target_per_study}/study not bracketed by grid")
    return out


# ------------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("permutation")
    p1.add_argument("--K", type=int, default=500)
    p1.add_argument("--out", type=Path, default=OUT_DIR / "permutation_null.json")
    p2 = sub.add_parser("provenance")
    p2.add_argument("--tol-mm", type=float, default=2.0)
    p2.add_argument("--bootstrap-B", type=int, default=1000)
    p2.add_argument("--out", type=Path, default=OUT_DIR / "mask_provenance.json")
    p3 = sub.add_parser("volume_sweep")
    p3.add_argument("--K", type=int, default=200)
    p3.add_argument("--target-per-study", type=float, default=0.49)
    p3.add_argument("--out", type=Path, default=OUT_DIR / "volume_sweep.json")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.cmd == "permutation":
        res = permutation_null(args.K)
    elif args.cmd == "provenance":
        res = provenance(args.tol_mm, args.bootstrap_B)
    else:
        res = volume_sweep(args.K, args.target_per_study)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"\n[controls] wrote -> {args.out}  ({len(res)} arms)", flush=True)


if __name__ == "__main__":
    main()
