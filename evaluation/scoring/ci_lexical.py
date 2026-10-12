"""Compute per-scan BLEU-4 / Rouge-L / F1-RadGraph for every arm, then
bootstrap at the study level (B=1000) for 95% percentile CIs.

Writes per-arm per-scan arrays to ``PERSCAN_DIR/<arm>_lexical.json`` and a
rolled-up CI table to ``BOOTSTRAP_DIR/lexical_ci.json``.

Study-id = volume_name with trailing ``_<recon_idx>.nii.gz`` stripped, so
``valid_123_a_1.nii.gz`` and ``valid_123_a_2.nii.gz`` bootstrap together.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, PERSCAN_DIR, BOOTSTRAP_DIR, Arm  # noqa: E402

# Make the vlm_rrg scorers importable without uv.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlm_rrg.eval.report_metrics import (  # noqa: E402
    _tokenize, bleu_4, rouge_l, build_reference, f1_radgraph_batch,
)


def study_of(volume_name: str) -> str:
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", volume_name))


def compute_per_scan(path: Path, *, do_radgraph: bool) -> dict:
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    if not rows:
        return {"n": 0}
    vnames = [r.get("volume_name") or r.get("VolumeName") for r in rows]
    hyps = [str(r.get("prediction", "")) for r in rows]
    # Reference = Findings ONLY (matches the original eval, the paper, and prior CT-RRG
    # work). the build_reference() concatenated Findings + Impressions, which
    # under-counted BLEU/Rouge (~20.8 vs the original ~23.9); findings-only reconciles.
    refs = [str(r.get("findings_ref", "") or "").strip() for r in rows]
    bleus = [bleu_4(h, r) for h, r in zip(hyps, refs)]
    rouges = [rouge_l(h, r) for h, r in zip(hyps, refs)]
    out = {
        "n": len(rows),
        "volume_names": vnames,
        "bleu_4": bleus,
        "rouge_l": rouges,
    }
    if do_radgraph:
        print(f"    [radgraph] batched {len(hyps)} samples...", flush=True)
        f1s = f1_radgraph_batch(hyps, refs)
        if f1s is None:
            print("    [radgraph] UNAVAILABLE", flush=True)
        else:
            out["f1_radgraph"] = f1s
    return out


def _bootstrap_mean(per_study_values: dict[str, list[float]], B: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Study-level bootstrap for a mean-metric. per_study_values maps study_id
    -> list of per-recon scores; we collapse per-recon by mean (so each
    study contributes a single value to the bootstrap mean)."""
    study_ids = list(per_study_values.keys())
    collapsed = np.array([np.mean(per_study_values[s]) for s in study_ids])
    if len(collapsed) == 0 or np.all(np.isnan(collapsed)):
        return float("nan"), float("nan"), float("nan")
    boots = np.empty(B)
    N = len(collapsed)
    idx_mat = rng.integers(0, N, size=(B, N))
    for i in range(B):
        boots[i] = collapsed[idx_mat[i]].mean()
    point = float(collapsed.mean())
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return point, lo, hi


def bootstrap_arm(per_scan: dict, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}
    if "volume_names" not in per_scan:
        return out
    vnames = per_scan["volume_names"]
    for metric in ("bleu_4", "rouge_l", "f1_radgraph"):
        if metric not in per_scan:
            continue
        vals = per_scan[metric]
        per_study: dict[str, list[float]] = {}
        for vn, v in zip(vnames, vals):
            per_study.setdefault(study_of(vn), []).append(float(v))
        point, lo, hi = _bootstrap_mean(per_study, B, rng)
        out[metric] = {
            "point": point, "ci_lo": lo, "ci_hi": hi,
            "n_studies": len(per_study), "n_scans": len(vals),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None,
                    help="Restrict to these arm names (default: all CT-RATE).")
    ap.add_argument("--radgraph", action="store_true",
                    help="Also compute F1-RadGraph (slow, needs GPU-free CPU-friendly BERT inference).")
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--force", action="store_true",
                    help="Re-compute per-scan even if cached.")
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    target_names = set(args.arms) if args.arms else None
    results: dict[str, dict] = {}
    for arm in ARMS:
        if target_names and arm.name not in target_names:
            continue
        if arm.dataset != "ct_rate":
            continue
        if arm.skip_lexical:
            print(f"[lexical] {arm.name:30s} SKIPPED (skip_lexical)")
            continue
        norm = arm.normalized_path
        if not norm.exists():
            print(f"[lexical] {arm.name:30s} MISSING normalized jsonl: {norm}")
            continue

        cache = PERSCAN_DIR / f"{arm.name}_lexical.json"
        if cache.exists() and not args.force:
            per_scan = json.loads(cache.read_text())
            # If we were asked for radgraph but the cache lacks it, re-compute.
            need_radgraph = args.radgraph and "f1_radgraph" not in per_scan
            if need_radgraph:
                print(f"[lexical] {arm.name:30s} cache missing F1-RadGraph; recomputing")
                per_scan = compute_per_scan(norm, do_radgraph=True)
                cache.write_text(json.dumps(per_scan, indent=2))
            else:
                print(f"[lexical] {arm.name:30s} using cached per-scan ({per_scan.get('n', 0)} rows)")
        else:
            print(f"[lexical] {arm.name:30s} computing per-scan from {norm.name}")
            per_scan = compute_per_scan(norm, do_radgraph=args.radgraph)
            cache.write_text(json.dumps(per_scan, indent=2))

        ci = bootstrap_arm(per_scan, B=args.bootstrap_B, seed=args.seed)
        results[arm.name] = {"display": arm.display, "group": arm.group, **ci}
        for m, s in ci.items():
            print(f"    {m:12s}  {100*s['point']:5.2f} [{100*s['ci_lo']:5.2f}, {100*s['ci_hi']:5.2f}]"
                  f"  (n_studies={s['n_studies']}, n_scans={s['n_scans']})")

    out_path = BOOTSTRAP_DIR / "lexical_ci.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[lexical] wrote -> {out_path}  ({len(results)} arms)")


if __name__ == "__main__":
    main()
