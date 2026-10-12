#!/usr/bin/env python3
"""Convert every RRG arm's raw output → a RATE input CSV (accnr, generated_report).

Two source formats:
  - main 3D-VLM : one JSONL, rows {"volume_name": "<accnr>.nii.gz", "prediction": "..."}
  - symbolic    : a directory of per-scan JSON, {"stem": "<accnr>", "report": "..."}

accnr == the volume stem (verified: symbolic stems intersect gt_labels.csv 1:1),
so no ID mapping is needed. We only emit rows whose report text is non-empty.

Output: evaluation/inhouse_rate/arms/<arm>.csv  with header  accnr,generated_report
Idempotent; safe to re-run as FT arms grow (it re-reads the current file each time).
"""
from __future__ import annotations
import csv, json, os, sys

ROOT = "/workspace/code/shared/segmentation_inhouse"
BASE_DIR = f"{ROOT}/inhouse_image/out"
SYM = f"{ROOT}/symbolic/data"
OUT = f"{ROOT}/rate_de/arms"

# arm -> ("jsonl"|"dir", path).  Order = scoring priority (most important first).
ARMS = [
    ("symbolic_raw",         "dir", f"{SYM}/reports_raw"),           # deterministic template (no LLM)
    ("symbolic_ctrate_noft", "dir", f"{SYM}/reports_ctrate_noft"),   # CT-RATE lora2b_vista (STALE), English out (no-FT)
    ("symbolic_ctrate_noft_fixed", "dir", f"{SYM}/reports_ctrate_noft_fixed"),  # FIXED CT-RATE adapter lora2b_clf (736) + populated records
    ("symbolic_ctrate_noft_full", "dir", f"{SYM}/reports_ctrate_noft_full"),  # FULLY-TRAINED CT-RATE adapter lora2b_clf_n22914 + populated records
    ("symbolic_prompt", "dir",   f"{SYM}/reports_de_prompt"),
    ("symbolic_prompt_fixed", "dir", f"{SYM}/reports_de_prompt_fixed"),  # classifier-block FIX (BUG B), greedy
    ("symbolic_prompt_fixed_s", "dir", f"{SYM}/reports_de_prompt_fixed_s"),  # classifier-block FIX, sampled (anti-collapse)
    ("symbolic_prompt_fixed_s_ck", "dir", f"{SYM}/reports_de_prompt_fixed_s_ck"),  # + enumerate-every-present checklist
    ("symbolic_lora_fixed", "dir", f"{SYM}/reports_de_lora_fixed"),  # FT LoRA on classifier-populated train records
    ("global_noft",     "jsonl", f"{BASE_DIR}/global_noft.jsonl"),
    ("lesion_noft",     "jsonl", f"{BASE_DIR}/lesion_noft.jsonl"),
    ("anat_noft",       "jsonl", f"{BASE_DIR}/anat_noft.jsonl"),
    ("symbolic_lora",   "dir",   f"{SYM}/reports_de_lora"),
    ("global_ft",       "jsonl", f"{BASE_DIR}/global_ft.jsonl"),
    ("lesion_ft",       "jsonl", f"{BASE_DIR}/lesion_ft.jsonl"),
    ("anat_ft",         "jsonl", f"{BASE_DIR}/anat_ft.jsonl"),
    ("hybrid_noft",     "jsonl", f"{BASE_DIR}/hybrid_noft.jsonl"),
]


def rows_jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            acc = d.get("volume_name", d.get("stem", "")).replace(".nii.gz", "")
            yield acc, (d.get("prediction") or "").strip()


def rows_dir(path):
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".json"):
            continue
        d = json.load(open(os.path.join(path, fn)))
        acc = (d.get("stem") or d.get("VolumeName", "").replace(".nii.gz", "")
               or fn.replace(".json", ""))
        yield acc, (d.get("report") or "").strip()


def main():
    only = set(sys.argv[1:])  # optionally restrict to named arms
    os.makedirs(OUT, exist_ok=True)
    for arm, kind, src in ARMS:
        if only and arm not in only:
            continue
        if not os.path.exists(src):
            print(f"  {arm:16s} SKIP (no source {src})")
            continue
        gen = rows_jsonl(src) if kind == "jsonl" else rows_dir(src)
        n = n_empty = 0
        seen = set()
        dst = os.path.join(OUT, f"{arm}.csv")
        with open(dst, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["accnr", "generated_report"])
            for acc, rep in gen:
                if not acc or acc in seen:
                    continue
                if not rep:
                    n_empty += 1
                    continue
                seen.add(acc)
                w.writerow([acc, rep])
                n += 1
        print(f"  {arm:16s} {n:5d} reports  ({n_empty} empty skipped)  -> {dst}")


if __name__ == "__main__":
    main()
