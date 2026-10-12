#!/usr/bin/env python3
"""Aggregate per-arm RATE F1 JSONs → one categorization-F1 table (+ markdown).

Reads evaluation/inhouse_rate/results/<arm>.json (written by score_arm_f1.py) and prints
a table ordered by the paper's arm grouping, with the German/English language tag
and the conditioning family, so the categorization column drops straight into the
results block next to measurement-recall. Writes results/f1_table.md too.
"""
from __future__ import annotations
import glob, json, os
from pathlib import Path

RESULTS = Path("/workspace/code/evaluation/inhouse_rate/results")

# arm -> (family, condition, output language)
META = {
    "symbolic_raw":         ("symbolic", "raw",       "EN"),  # deterministic template
    "symbolic_ctrate_noft": ("symbolic", "no-FT/CTR", "EN"),  # CT-RATE lora2b_vista, English out
    "symbolic_prompt": ("symbolic",   "no-FT", "DE"),
    "symbolic_lora":   ("symbolic",   "FT",    "DE"),
    "global_noft":     ("3DVLM-glob", "no-FT", "EN"),
    "global_ft":       ("3DVLM-glob", "FT",    "DE"),
    "lesion_noft":     ("3DVLM-les",  "no-FT", "EN"),
    "lesion_ft":       ("3DVLM-les",  "FT",    "DE"),
    "anat_noft":       ("3DVLM-anat", "no-FT", "EN"),
    "anat_ft":         ("3DVLM-anat", "FT",    "DE"),
    "hybrid_noft":     ("3DVLM-hyb",  "no-FT", "EN"),
}
ORDER = list(META)


def _ci(d, key):
    c = d.get("ci95", {}).get(key)
    return f"[{c[0]:.3f},{c[1]:.3f}]" if c else ""


def main():
    rows = []
    for arm in ORDER:
        p = RESULTS / f"{arm}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        fam, cond, lang = META[arm]
        rows.append((arm, fam, cond, lang, d["n_reports"], d["macro_f1"], d["micro_f1"],
                     _ci(d, "macro_f1"), _ci(d, "micro_f1")))
    if not rows:
        print("  (no results yet — results/<arm>.json not written)")
        return

    hdr = f"| {'arm':16s} | {'family':11s} | {'cond':5s} | lang | {'n':>5s} | {'macroF1':>8s} | {'microF1':>8s} | macroF1 95%CI |"
    sep = "|" + "|".join("-" * (len(c) + 2) for c in
                         ["x" * 16, "x" * 11, "x" * 5, "lang", "x" * 5, "x" * 8, "x" * 8, "macroF1 95%CI"]) + "|"
    lines = [hdr, sep]
    for arm, fam, cond, lang, n, ma, mi, mac, mic in rows:
        lines.append(f"| {arm:16s} | {fam:11s} | {cond:5s} | {lang:4s} | {n:5d} | {ma:8.4f} | {mi:8.4f} | {mac:13s} |")
    table = "\n".join(lines)
    print(table)
    (RESULTS / "f1_table.md").write_text(
        "# German label-F1 (RATE, Qwen3-30B-A3B-FP8 judge, 87 findings vs parquet GT)\n\n"
        + table + "\n")
    print(f"\n  wrote {RESULTS/'f1_table.md'}")


if __name__ == "__main__":
    main()
