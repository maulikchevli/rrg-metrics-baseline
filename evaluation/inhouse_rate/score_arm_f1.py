#!/usr/bin/env python3
"""Score ONE arm's RATE questions.csv against the shared 87-label parquet GT.

Generalizes report_generation/evaluation/rate_inhouse_analysis.py (which is hardwired
to exactly ct_chat+merlin) to a single arbitrary arm, so we can score the symbolic
and main arms one at a time as each RATE run finishes. Same Yes/No convention,
same 87-label canonical order, same sklearn f1 → numbers are directly comparable
to the existing ct_chat/merlin reference.

  python score_arm_f1.py <arm_name> <questions.csv> [--bootstrap 500]
      → writes evaluation/inhouse_rate/results/<arm_name>.json  (macro/micro F1 + per-class)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

GT = "/workspace/code/runs/results/experiment_inhouse/gt_labels.csv"
SIDE = "/workspace/code/runs/results/experiment_inhouse/inhouse_chest_ct_question_to_label.json"
RESULTS = Path("/workspace/code/evaluation/inhouse_rate/results")


def question_matrix(questions_csv, q2l, labels):
    df = pd.read_csv(questions_csv)
    df["yes"] = df["answer"].fillna("").astype(str).str.strip().str.lower().eq("yes").astype(int)
    df["label"] = df["question"].map(q2l)
    unmapped = df[df["label"].isna()]["question"].drop_duplicates()
    if len(unmapped):
        print(f"  WARN {len(unmapped)} unmapped question texts; first={unmapped.iloc[0]!r}")
        df = df.dropna(subset=["label"])
    wide = df.pivot_table(index="report_id", columns="label", values="yes",
                          aggfunc="first", fill_value=0)
    return wide.reindex(columns=labels, fill_value=0).astype(np.int8)


def macro_micro(pred, ref):
    per = [float(f1_score(ref[:, i], pred[:, i], zero_division=0)) for i in range(ref.shape[1])]
    return float(np.mean(per)), float(f1_score(ref.flatten(), pred.flatten(), zero_division=0)), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("questions_csv")
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    q2l = json.load(open(SIDE))
    labels = list(dict.fromkeys(q2l.values()))
    gt = pd.read_csv(GT).set_index("accnr")[labels].astype(np.int8)
    wide = question_matrix(a.questions_csv, q2l, labels)

    common = gt.index.astype(str).intersection(wide.index.astype(str))
    if len(common) == 0:
        raise SystemExit(f"{a.arm}: no paired accnrs between GT and {a.questions_csv}")
    ref = gt.loc[common].values.astype(np.int8)
    pred = wide.loc[common].values.astype(np.int8)
    macro, micro, per = macro_micro(pred, ref)

    ci = {}
    if a.bootstrap:
        rng = np.random.default_rng(a.seed); n = ref.shape[0]; ma, mi = [], []
        for _ in range(a.bootstrap):
            idx = rng.integers(0, n, size=n)
            m, u, _ = macro_micro(pred[idx], ref[idx]); ma.append(m); mi.append(u)
        ci = {"macro_f1": [float(np.quantile(ma, .025)), float(np.quantile(ma, .975))],
              "micro_f1": [float(np.quantile(mi, .025)), float(np.quantile(mi, .975))]}

    prev = ref.mean(axis=0)
    out = {
        "arm": a.arm, "n_reports": int(len(common)), "n_labels": len(labels),
        "macro_f1": macro, "micro_f1": micro, "ci95": ci,
        "per_class": [{"label": l, "prevalence": float(prev[i]),
                       "n_pos_gt": int(ref[:, i].sum()), "f1": float(per[i])}
                      for i, l in enumerate(labels)],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    dst = RESULTS / f"{a.arm}.json"
    json.dump(out, open(dst, "w"), indent=2)
    cis = ""
    if ci:
        cis = f"  macroCI[{ci['macro_f1'][0]:.3f},{ci['macro_f1'][1]:.3f}]"
    print(f"  {a.arm:16s} n={len(common):5d}  macroF1={macro:.4f}  microF1={micro:.4f}{cis}  -> {dst.name}")


if __name__ == "__main__":
    main()
