"""Re-score each normalized arm JSONL with:
  * RadBERT-18 (CT-RATE) with per-scan y_pred / y_true vectors
  * the original measurement extractor with per-study match records

Writes to:
  PERSCAN_DIR/<arm>_radbert.json
  PERSCAN_DIR/<arm>_measurement.json       (aggregate)
  PERSCAN_DIR/<arm>_measurement_per_study.json

Idempotent — skips arms that already have both files unless --force.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import (  # noqa: E402
    ARMS, PERSCAN_DIR, RADBERT_WEIGHTS, CT_RATE_GT_LABELS, MEASUREMENT_GT_CSV,
)


REPO = Path("/workspace/code")


def _radbert_output(arm_name: str) -> Path:
    return PERSCAN_DIR / f"{arm_name}_radbert.json"


def _meas_output(arm_name: str) -> Path:
    return PERSCAN_DIR / f"{arm_name}_measurement.json"


def _meas_per_study_output(arm_name: str) -> Path:
    return PERSCAN_DIR / f"{arm_name}_measurement_per_study.json"


def _run_radbert(arm, device: str) -> None:
    import importlib

    rb_mod = importlib.import_module("vlm_rrg.eval.radbert_ct")
    print(f"  [radbert] {arm.name}: scoring...", flush=True)
    metrics = rb_mod.score_predictions_jsonl(
        preds_jsonl=arm.normalized_path,
        weights_path=RADBERT_WEIGHTS,
        gt_labels_csv=CT_RATE_GT_LABELS,
        device=device,
        include_per_scan=True,
    )
    out = _radbert_output(arm.name)
    out.write_text(json.dumps(metrics, indent=2))
    print(f"  [radbert] {arm.name}: mac_F1={metrics['macro_f1']:.4f} "
          f"mic_F1={metrics['micro_f1']:.4f}  -> {out.name}")


def _run_measurement(arm) -> None:
    out_agg = _meas_output(arm.name)
    cmd = [
        sys.executable, "-m", "vlm_rrg.eval.measurement_metrics",
        "--predictions", str(arm.normalized_path),
        "--output", str(out_agg),
        "--ref-csv", str(MEASUREMENT_GT_CSV),
        "--per-scan",
    ]
    print(f"  [meas] {arm.name}: scoring...", flush=True)
    env = __import__("os").environ.copy()
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(f"  [meas] {arm.name}: FAILED rc={r.returncode}")
        print(r.stdout[-800:])
        print(r.stderr[-800:])
        return
    for line in r.stdout.splitlines()[-5:]:
        print(f"    | {line}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-radbert", action="store_true")
    ap.add_argument("--skip-measurement", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)

    target = set(args.arms) if args.arms else None
    for arm in ARMS:
        if target and arm.name not in target:
            continue
        if arm.dataset != "ct_rate":
            continue
        if not arm.normalized_path.exists():
            print(f"[rescore] {arm.name}: MISSING {arm.normalized_path}; skipping")
            continue

        if not args.skip_radbert and not arm.skip_classification:
            if _radbert_output(arm.name).exists() and not args.force:
                print(f"[rescore] {arm.name}: radbert cache hit, skipping")
            else:
                _run_radbert(arm, device=args.device)

        if not args.skip_measurement and not arm.skip_measurement:
            if _meas_per_study_output(arm.name).exists() and not args.force:
                print(f"[rescore] {arm.name}: measurement cache hit, skipping")
            else:
                _run_measurement(arm)


if __name__ == "__main__":
    main()
