#!/usr/bin/env python3
"""Populate records' classifier block from RATE-judge labels extracted from reports
(the report-derived, no-embeddings path for the LoRA fix). Used for TRAIN records:
the judge reads each train Befund and answers the 87 presence questions; we treat those
Yes/No answers as the train label set and write them into the records' classifier block
exactly like build_prompt_records.py does for test (so build_informed_worksheet renders
an identical CLASSIFIER block → the LoRA learns worksheet→Befund with real categorical signal).

present label -> findings_classifier[label]=1.0 + sections_present[label].reportable=True
absent  label -> findings_classifier[label]=0.0 (shown as 'absent', not reported)

Usage:
  populate_records_from_questions.py --questions <rate questions.csv> \
      --records <src records dir> --out <out dir>
"""
import argparse, os, json, glob, copy, csv, sys
import pandas as pd

SIDE = "/workspace/code/runs/results/experiment_inhouse/inhouse_chest_ct_question_to_label.json"


def label_matrix(questions_csv):
    """report_id x 87-label {0,1} from a RATE questions.csv (same logic as score_arm_f1.question_matrix)."""
    q2l = json.load(open(SIDE))
    labels = list(dict.fromkeys(q2l.values()))          # canonical 87-label order
    df = pd.read_csv(questions_csv)
    df["yes"] = df["answer"].fillna("").astype(str).str.strip().str.lower().eq("yes").astype(int)
    df["label"] = df["question"].map(q2l)
    n_unmapped = int(df["label"].isna().sum())
    df = df.dropna(subset=["label"])
    wide = df.pivot_table(index="report_id", columns="label", values="yes",
                          aggfunc="max", fill_value=0)
    wide = wide.reindex(columns=labels, fill_value=0).astype(int)
    return wide, labels, n_unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    wide, labels, n_unmapped = label_matrix(a.questions)
    print(f"[labels] {len(wide)} reports x {len(labels)} labels  (unmapped question rows: {n_unmapped})")
    print(f"[labels] mean positives/report = {wide.values.sum(1).mean():.1f}")
    lut = {str(rid): row for rid, row in zip(wide.index.astype(str), wide.values)}

    n = n_skip = 0; n_present = []
    for p in sorted(glob.glob(os.path.join(a.records, "*.json"))):
        acc = os.path.basename(p)[:-5]
        rec = copy.deepcopy(json.load(open(p)))
        if acc not in lut:                               # judge produced no row for this scan
            n_skip += 1
            json.dump(rec, open(os.path.join(a.out, os.path.basename(p)), "w"), ensure_ascii=False)
            continue
        present = lut[acc]
        rec["findings_classifier"] = {labels[j]: (1.0 if present[j] else 0.0) for j in range(len(labels))}
        sp = rec.setdefault("sections_present", {}); k = 0
        for j in range(len(labels)):
            if present[j]:
                sp[labels[j]] = {"prob": 1.0, "reportable": True, "reason": "report-derived"}
                k += 1
        rec["n_reportable_sections"] = int(rec.get("n_reportable_sections", 0)) + k
        json.dump(rec, open(os.path.join(a.out, os.path.basename(p)), "w"), ensure_ascii=False)
        n += 1; n_present.append(k)

    import statistics as st
    print(f"wrote {n} populated records (+{n_skip} pass-through) -> {a.out}")
    if n_present:
        print(f"mean {st.mean(n_present):.1f} present/record (min {min(n_present)}, max {max(n_present)})")


if __name__ == "__main__":
    sys.exit(main())
