#!/usr/bin/env python3
"""Scoped-target SFT data (the Arm-A-style fix for the ~16% ungroundable-number problem).

Reads the existing data/sft/{train,dev}.jsonl, and for each pair drops the target-report
SENTENCES whose measurements don't ground to the record (identified by writer.verify_numbers).
This removes the ungroundable measurements the model was learning to hallucinate (extra-thoracic
organ sizes, vessel-caliber upgrades, micronodule enumerations) while keeping the groundable +
qualitative content. Output: data/sft_scoped/{train,dev}.jsonl (same schema).
"""
from __future__ import annotations

import json
import os
import re
import sys

RW = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RW, "..", "..", "shared", "segmentation_toolbox"))
sys.path.insert(0, RW)
import writer as W  # noqa: E402

SRC = os.path.join(RW, "data", "sft")
OUT = os.path.join(RW, "data", "sft_scoped")
RECDIR = os.path.join(RW, "records_train_grounded")
_ORPHAN = re.compile(r"unverified measurement '([^']+)'")
_SENT = re.compile(r"(?<=[.;])\s+")   # split on sentence/clause boundaries


def scope_target(target: str, rec: dict) -> tuple[str, int]:
    """Drop sentences containing an ungroundable measurement. Returns (scoped, n_dropped_meas)."""
    issues = W.verify_numbers(target, rec)
    if not issues:
        return target, 0
    orphans = [m.group(1) for i in issues for m in [_ORPHAN.search(i)] if m]
    if not orphans:
        return target, 0
    kept_lines = []
    for line in target.split("\n"):
        if not line.strip() or line.strip().rstrip(":").isupper():   # blank or a header (FINDINGS:/IMPRESSION:)
            kept_lines.append(line)
            continue
        sents = _SENT.split(line)
        sents = [s for s in sents if not any(o in s for o in orphans)]
        kept_lines.append(" ".join(sents))
    scoped = "\n".join(kept_lines)
    scoped = re.sub(r"\n{3,}", "\n\n", scoped).strip()
    return scoped, len(orphans)


def process(split: str):
    src = os.path.join(SRC, f"{split}.jsonl")
    rows = [json.loads(l) for l in open(src) if l.strip()]
    os.makedirs(OUT, exist_ok=True)
    n_scoped = n_meas_dropped = n_now_clean = 0
    with open(os.path.join(OUT, f"{split}.jsonl"), "w") as f:
        for ex in rows:
            rec = json.load(open(os.path.join(RECDIR, ex["stem"] + ".json")))
            tgt = ex["messages"][-1]["content"]
            scoped, dropped = scope_target(tgt, rec)
            if dropped:
                n_scoped += 1
                n_meas_dropped += dropped
            ex["messages"][-1]["content"] = scoped
            if not W.verify_numbers(scoped, rec):
                n_now_clean += 1
            f.write(json.dumps(ex) + "\n")
    print(f"[{split}] {len(rows)} pairs | scoped {n_scoped} | measurements dropped {n_meas_dropped} "
          f"| now number-clean {n_now_clean}/{len(rows)} ({100*n_now_clean/len(rows):.0f}%)")


if __name__ == "__main__":
    for s in ("train", "dev"):
        process(s)
    print(f"-> {OUT}/{{train,dev}}.jsonl")
