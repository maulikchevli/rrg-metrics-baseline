"""Bootstrap classification + measurement CIs from per-scan arrays.

Study-level resampling, B=1000, 95% percentile CIs. For each bootstrap draw,
we resample STUDIES with replacement, then re-aggregate the point-estimate
at the aggregate level (so micro-F1, MAE etc. are correctly recomputed).

Reads:
  PERSCAN_DIR/<arm>_radbert.json       -> per-scan y_pred/y_true (N, 18)
  PERSCAN_DIR/<arm>_measurement_per_study.json -> union/strict per-study records

Writes:
  BOOTSTRAP_DIR/classification_ci.json
  BOOTSTRAP_DIR/measurement_ci.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, PERSCAN_DIR, BOOTSTRAP_DIR  # noqa: E402


def study_of(volume_name: str) -> str:
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", volume_name))


# ------------------------------------------------------------ classification


def _classification_point(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Recompute macro / micro P/R/F1 from (N, C) 0/1 arrays."""
    assert y_pred.shape == y_true.shape
    C = y_pred.shape[1]
    macro_terms = np.zeros(C)
    macro_prec_terms = np.zeros(C)
    macro_rec_terms = np.zeros(C)
    tp_all = fp_all = fn_all = 0
    for j in range(C):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        macro_terms[j] = f1
        macro_prec_terms[j] = prec
        macro_rec_terms[j] = rec
        tp_all += tp; fp_all += fp; fn_all += fn
    mic_P = tp_all / max(tp_all + fp_all, 1)
    mic_R = tp_all / max(tp_all + fn_all, 1)
    mic_F1 = 2 * mic_P * mic_R / max(mic_P + mic_R, 1e-12)
    return {
        "macro_f1": float(macro_terms.mean()),
        "macro_precision": float(macro_prec_terms.mean()),
        "macro_recall": float(macro_rec_terms.mean()),
        "micro_f1": float(mic_F1),
        "micro_precision": float(mic_P),
        "micro_recall": float(mic_R),
    }


def _lowest_recon_index(volume_name: str) -> int:
    """valid_123_a_3.nii.gz -> 3. Used to dedup to the lowest-recon scan per
    study — matches the original convention in baselines/ct_chat_merlin/ctrate_recon_dedup.py."""
    m = re.search(r"_(\d+)\.nii\.gz$", volume_name)
    return int(m.group(1)) if m else 0


def _dedup_lowest_recon(vnames: list[str]) -> list[int]:
    """Return the indices to KEEP: lowest recon index per study."""
    best: dict[str, tuple[int, int]] = {}   # study -> (recon_idx, row_idx)
    for i, vn in enumerate(vnames):
        s = study_of(vn)
        ri = _lowest_recon_index(vn)
        if s not in best or ri < best[s][0]:
            best[s] = (ri, i)
    return sorted(v[1] for v in best.values())


def _bootstrap_classification(arm_name: str, B: int, seed: int) -> dict | None:
    path = PERSCAN_DIR / f"{arm_name}_radbert.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    ps = doc.get("per_scan")
    if not ps:
        return None
    vnames_all = ps["volume_names"]
    y_pred_all = np.array(ps["y_pred"], dtype=np.int32)
    y_true_all = np.array(ps["y_true"], dtype=np.int32)
    # Dedup to lowest-recon per study so bootstrap grain and point-estimate
    # grain both match the original tables_only.tex convention. Affects only
    # multi-recon arms (CT-CHAT, Merlin); no-op for 1-recon arms.
    keep_idx = _dedup_lowest_recon(vnames_all)
    vnames = [vnames_all[i] for i in keep_idx]
    y_pred = y_pred_all[keep_idx]
    y_true = y_true_all[keep_idx]
    # One row = one study after dedup, so resampling is directly at study level.
    S = len(vnames)
    assert S == len({study_of(v) for v in vnames}), "dedup should yield one scan per study"
    rng = np.random.default_rng(seed)
    boots = {k: np.empty(B) for k in ("macro_f1", "macro_precision", "macro_recall",
                                      "micro_f1", "micro_precision", "micro_recall")}
    for b in range(B):
        idx = rng.integers(0, S, size=S)
        m = _classification_point(y_pred[idx], y_true[idx])
        for k, v in m.items():
            boots[k][b] = v
    point = _classification_point(y_pred, y_true)
    out = {}
    for k, v in point.items():
        out[k] = {
            "point": float(v),
            "ci_lo": float(np.percentile(boots[k], 2.5)),
            "ci_hi": float(np.percentile(boots[k], 97.5)),
            "n_studies": S,
            "n_scans_raw": int(y_pred_all.shape[0]),
        }
    return out


# ------------------------------------------------------------- measurement


def _measurement_point(records: list[dict]) -> dict[str, float]:
    pt_gt = sum(r["pt_gt"] for r in records)
    pt_rec = sum(r["pt_rec"] for r in records)
    w2 = sum(r["w2"] for r in records)
    b_gt = sum(r["b_gt"] for r in records)
    b_ok = sum(r["b_ok"] for r in records)
    emit = sum(r["emit"] for r in records)
    ae = [a for r in records for a in r["ae"]]
    recall = 100.0 * pt_rec / pt_gt if pt_gt else float("nan")
    mae = float(np.mean(ae)) if ae else float("nan")
    w2mm = 100.0 * w2 / pt_rec if pt_rec else float("nan")
    band = 100.0 * b_ok / b_gt if b_gt else float("nan")
    # mP = precision = matched / emitted (penalises over-emission)
    mp = 100.0 * pt_rec / emit if emit else float("nan")
    mr = recall
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else float("nan")
    return {
        "recall": recall, "MAE": mae, "w2mm": w2mm, "band": band,
        "emit": float(emit), "mP": mp, "mR": mr, "mF1": mf1,
    }


def _bootstrap_measurement(arm_name: str, B: int, seed: int) -> dict | None:
    path = PERSCAN_DIR / f"{arm_name}_measurement_per_study.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    out: dict[str, dict] = {}
    for subset in ("union", "strict"):
        records = doc.get(subset) or []
        if not records:
            continue
        S = len(records)
        rng = np.random.default_rng(seed if subset == "union" else seed + 1)
        metric_keys = ("recall", "MAE", "w2mm", "band", "emit", "mP", "mR", "mF1")
        boots = {k: np.empty(B) for k in metric_keys}
        for b in range(B):
            idx = rng.integers(0, S, size=S)
            m = _measurement_point([records[i] for i in idx])
            for k in metric_keys:
                boots[k][b] = m[k]
        point = _measurement_point(records)
        out[subset] = {}
        for k in metric_keys:
            # Drop nan-only boots (would occur if the resample has no GT at all).
            arr = boots[k]
            arr_clean = arr[~np.isnan(arr)]
            if arr_clean.size == 0:
                lo = hi = float("nan")
            else:
                lo = float(np.percentile(arr_clean, 2.5))
                hi = float(np.percentile(arr_clean, 97.5))
            out[subset][k] = {
                "point": float(point[k]),
                "ci_lo": lo, "ci_hi": hi,
                "n_studies": S,
            }
    return out


# ------------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)
    target = set(args.arms) if args.arms else None

    class_results: dict[str, dict] = {}
    meas_results: dict[str, dict] = {}

    for arm in ARMS:
        if target and arm.name not in target:
            continue
        if arm.dataset != "ct_rate":
            continue
        cls = _bootstrap_classification(arm.name, args.bootstrap_B, args.seed)
        if cls:
            print(f"[cls]  {arm.name:30s} "
                  f"macF1 {100*cls['macro_f1']['point']:5.2f} [{100*cls['macro_f1']['ci_lo']:5.2f}, {100*cls['macro_f1']['ci_hi']:5.2f}]  "
                  f"micF1 {100*cls['micro_f1']['point']:5.2f} [{100*cls['micro_f1']['ci_lo']:5.2f}, {100*cls['micro_f1']['ci_hi']:5.2f}]")
            class_results[arm.name] = {"display": arm.display, "group": arm.group, **cls}
        meas = _bootstrap_measurement(arm.name, args.bootstrap_B, args.seed)
        if meas and "union" in meas:
            u = meas["union"]
            print(f"[meas] {arm.name:30s} "
                  f"rec {u['recall']['point']:5.2f} [{u['recall']['ci_lo']:5.2f}, {u['recall']['ci_hi']:5.2f}]  "
                  f"MAE {u['MAE']['point']:5.2f} [{u['MAE']['ci_lo']:5.2f}, {u['MAE']['ci_hi']:5.2f}]")
            meas_results[arm.name] = {"display": arm.display, "group": arm.group, **meas}

    out_cls = BOOTSTRAP_DIR / "classification_ci.json"
    out_cls.write_text(json.dumps(class_results, indent=2))
    print(f"\n[cls]  wrote -> {out_cls}  ({len(class_results)} arms)")

    out_meas = BOOTSTRAP_DIR / "measurement_ci.json"
    out_meas.write_text(json.dumps(meas_results, indent=2))
    print(f"[meas] wrote -> {out_meas}  ({len(meas_results)} arms)")


if __name__ == "__main__":
    main()
