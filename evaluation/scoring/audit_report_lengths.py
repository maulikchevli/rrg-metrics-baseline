"""Audit RadBERT-tokenizer lengths of every scored report file.

RadBERT-18 scoring (vlm_rrg/eval/radbert_ct.py) tokenizes each report with
  tokenizer(text, padding="max_length", truncation=True, max_length=512)
i.e. the WHOLE report -> one 18-way multi-label prediction, with everything
past 512 RoBERTa tokens (incl. 2 special tokens => 510 content) silently
DROPPED. If a model writes reports longer than that, findings mentioned in the
tail never reach the classifier -> under-counted positives -> deflated recall/F1.

This script loads the exact RadBERT tokenizer and reports, per model, the token
length distribution of the text RadBERT actually sees (the normalized/*.jsonl
files are the real scorer inputs), how many exceed 512/510, and does the same
for the CT-RATE reference reports (the GT side).
"""
from __future__ import annotations
import glob, json, os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

BACKBONE_ID = "zzxslp/RadBERT-RoBERTa-4m"
CAP = 512          # scorer max_length
CONTENT_CAP = 510  # minus <s> </s>
NORM = Path("/workspace/code/runs/ci/normalized")
VAL_REPORTS = Path("/workspace/data/ct_rate/reports/validation_reports.csv")


def tok_lengths(tok, texts):
    """True (untruncated) token length incl. special tokens, matching the scorer's tokenizer call."""
    out = []
    B = 256
    for i in range(0, len(texts), B):
        enc = tok(texts[i:i + B], add_special_tokens=True, truncation=False, padding=False)
        out.extend(len(ids) for ids in enc["input_ids"])
    return np.array(out)


def summarize(name, lens):
    n = len(lens)
    over512 = int((lens > CAP).sum())
    over510 = int((lens > CONTENT_CAP).sum())
    return {
        "model": name, "n": n,
        "mean": float(lens.mean()), "median": float(np.median(lens)),
        "p90": float(np.percentile(lens, 90)), "p95": float(np.percentile(lens, 95)),
        "p99": float(np.percentile(lens, 99)), "max": int(lens.max()),
        "n_over_512": over512, "pct_over_512": 100.0 * over512 / n,
        "n_over_510": over510, "pct_over_510": 100.0 * over510 / n,
    }


def load_jsonl_preds(path):
    texts = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        texts.append(str(r.get("prediction") or r.get("report") or ""))
    return texts


def main():
    print(f"[load] RadBERT tokenizer {BACKBONE_ID} (offline)")
    tok = AutoTokenizer.from_pretrained(BACKBONE_ID, do_lower_case=True)

    rows = []

    # --- GT reference side (what produced valid_predicted_labels.csv) ---
    if VAL_REPORTS.exists():
        df = pd.read_csv(VAL_REPORTS)
        find = df["Findings_EN"].fillna("").astype(str).tolist()
        rows.append(summarize("[GT] Findings_EN", tok_lengths(tok, find)))
        fi = (df["Findings_EN"].fillna("").astype(str) + " " +
              df["Impressions_EN"].fillna("").astype(str)).tolist()
        rows.append(summarize("[GT] Findings+Impr", tok_lengths(tok, fi)))

    # --- every scored model file ---
    for path in sorted(glob.glob(str(NORM / "*.jsonl"))):
        name = Path(path).stem
        texts = load_jsonl_preds(path)
        if not texts:
            continue
        rows.append(summarize(name, tok_lengths(tok, texts)))

    # --- print table ---
    hdr = f"{'model':<34}{'n':>6}{'mean':>7}{'med':>6}{'p90':>6}{'p95':>6}{'p99':>6}{'max':>7}{'>512':>7}{'%>512':>8}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['model']:<34}{r['n']:>6}{r['mean']:>7.0f}{r['median']:>6.0f}"
              f"{r['p90']:>6.0f}{r['p95']:>6.0f}{r['p99']:>6.0f}{r['max']:>7}"
              f"{r['n_over_512']:>7}{r['pct_over_512']:>7.1f}%")

    out = NORM.parent / "report_length_audit.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\n[done] wrote {out}")
    worst = sorted([r for r in rows if not r['model'].startswith('[GT]')],
                   key=lambda r: r['pct_over_512'], reverse=True)
    print("\nModels most affected by the 512-token cap:")
    for r in worst[:8]:
        print(f"  {r['model']:<34} {r['pct_over_512']:>5.1f}% over 512  (max {r['max']}, p95 {r['p95']:.0f})")


if __name__ == "__main__":
    main()
