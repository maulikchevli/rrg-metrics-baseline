"""in-house RATE-87 classification CIs.

Uses the original cached per-arm RATE judge outputs
(``rate_de/rate_out/<rate_arm>/questions.csv``) + the shared 87-label parquet
GT at ``results/experiment_inhouse/gt_labels.csv``. Mirrors the logic of the original
``score_arm_f1.py`` but writes to our CI tree and uses our bootstrap
conventions.

Per in-house arm:
  * Load questions.csv → wide 87-label pred matrix on accnr index
  * Load GT → wide 87-label matrix on accnr index
  * Join on common accnrs
  * Bootstrap B=1000 at the scan grain (one row = one accnr; no multi-recon)
  * Macro-F1 (per-label average), Micro-F1 (flattened)

Writes:
  PERSCAN_DIR/<arm>_inhouse_rate87.json   per-scan 87-dim bool matrices
  BOOTSTRAP_DIR/inhouse_rate87_ci.json    per-arm CIs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
    """Binary F1 — stdlib-only to avoid the sklearn dep. Matches sklearn behavior
    for 0/1 arrays with ``zero_division`` for the 0/0 case."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp + fp == 0 or tp + fn == 0:
        p = (zero_division if tp + fp == 0 else tp / (tp + fp))
        r = (zero_division if tp + fn == 0 else tp / (tp + fn))
    else:
        p = tp / (tp + fp); r = tp / (tp + fn)
    if p + r == 0:
        return float(zero_division)
    return float(2 * p * r / (p + r))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import (  # noqa: E402
    INHOUSE_ARMS, INHOUSE_RATE_GT_LABELS, INHOUSE_RATE_Q2L, PERSCAN_DIR, BOOTSTRAP_DIR,
)


def _macro_micro_pr(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Returns macro/micro P, R, F1. (N, C) 0/1 arrays."""
    C = ref.shape[1]
    per_f1 = [float(f1_score(ref[:, i], pred[:, i], zero_division=0)) for i in range(C)]
    tp = int(((pred == 1) & (ref == 1)).sum())
    fp = int(((pred == 1) & (ref == 0)).sum())
    fn = int(((pred == 0) & (ref == 1)).sum())
    mic_p = tp / max(tp + fp, 1)
    mic_r = tp / max(tp + fn, 1)
    mic_f1 = 2 * mic_p * mic_r / max(mic_p + mic_r, 1e-12)
    return {
        "macro_f1": float(np.mean(per_f1)),
        "micro_f1": float(mic_f1),
        "micro_precision": float(mic_p),
        "micro_recall": float(mic_r),
    }


def _question_matrix(final_results_json: Path, q2l: dict, labels: list[str]) -> pd.DataFrame:
    """Flatten the original final_results.json qa_results into a per-accnr wide
    87-label 0/1 DataFrame. ``final_results.json`` schema::

        {<accnr>: {qa_results: {<category>: [{<question>: "Yes"|"No"}, ...], ...}, ...}, ...}

    questions.csv (which the original score_arm_f1.py reads) is owner-private, but
    final_results.json has group-read, so we use that.
    """
    data = json.load(open(final_results_json))
    rows = []
    unmapped: set[str] = set()
    for accnr, scan in data.items():
        qa = scan.get("qa_results") or {}
        for _cat, items in qa.items():
            for item in items:
                for question, answer in item.items():
                    label = q2l.get(question)
                    if label is None:
                        unmapped.add(question)
                        continue
                    yes = 1 if str(answer).strip().lower() == "yes" else 0
                    rows.append({"report_id": accnr, "label": label, "yes": yes})
    if unmapped:
        print(f"  WARN {len(unmapped)} unmapped questions; first={next(iter(unmapped))!r}")
    df = pd.DataFrame(rows)
    wide = df.pivot_table(index="report_id", columns="label", values="yes",
                          aggfunc="first", fill_value=0)
    return wide.reindex(columns=labels, fill_value=0).astype(np.int8)


def bootstrap_arm(pred: np.ndarray, ref: np.ndarray, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    N = ref.shape[0]
    boots = {k: np.empty(B) for k in ("macro_f1", "micro_f1", "micro_precision", "micro_recall")}
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        m = _macro_micro_pr(pred[idx], ref[idx])
        for k, v in m.items():
            boots[k][b] = v
    point = _macro_micro_pr(pred, ref)
    return {
        k: {
            "point": float(v),
            "ci_lo": float(np.percentile(boots[k], 2.5)),
            "ci_hi": float(np.percentile(boots[k], 97.5)),
            "n_studies": int(N),
        }
        for k, v in point.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    q2l = json.load(open(INHOUSE_RATE_Q2L))
    labels = list(dict.fromkeys(q2l.values()))
    gt = pd.read_csv(INHOUSE_RATE_GT_LABELS).set_index("accnr")[labels].astype(np.int8)
    print(f"[inhouse-rate87] {len(labels)} labels, {len(gt)} GT accnrs")

    target = set(args.arms) if args.arms else None
    results: dict[str, dict] = {}

    for arm in INHOUSE_ARMS:
        if target and arm.name not in target:
            continue
        final_json = arm.rate_arm_dir / "final_results.json"
        if not final_json.exists():
            print(f"[inhouse-rate87] {arm.name}: MISSING {final_json}")
            continue
        wide = _question_matrix(final_json, q2l, labels)
        common = gt.index.astype(str).intersection(wide.index.astype(str))
        if len(common) == 0:
            print(f"[inhouse-rate87] {arm.name}: no common accnrs")
            continue
        ref = gt.loc[common].values.astype(np.int8)
        pred = wide.loc[common].values.astype(np.int8)
        # Save per-scan arrays so re-bootstraps don't require re-parsing
        ps_path = PERSCAN_DIR / f"{arm.name}_rate87.json"
        ps_path.write_text(json.dumps({
            "accnrs": list(map(str, common)),
            "labels": labels,
            "y_pred": pred.tolist(),
            "y_true": ref.tolist(),
        }))

        ci = bootstrap_arm(pred, ref, args.bootstrap_B, args.seed)
        results[arm.name] = {"display": arm.display, "group": arm.group, "ft": arm.ft, **ci}
        print(f"  {arm.name:25s} (ft={arm.ft:>3s}) "
              f"macF1 {100*ci['macro_f1']['point']:5.2f} [{100*ci['macro_f1']['ci_lo']:5.2f}, {100*ci['macro_f1']['ci_hi']:5.2f}]  "
              f"micF1 {100*ci['micro_f1']['point']:5.2f} [{100*ci['micro_f1']['ci_lo']:5.2f}, {100*ci['micro_f1']['ci_hi']:5.2f}]  "
              f"(n={ci['macro_f1']['n_studies']})")

    out = BOOTSTRAP_DIR / "inhouse_rate87_ci.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[inhouse-rate87] wrote -> {out}  ({len(results)} arms)")


if __name__ == "__main__":
    main()
