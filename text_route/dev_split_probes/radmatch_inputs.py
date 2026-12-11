#!/usr/bin/env python3
"""RadMatch inputs for the new CT-RATE text-route arms: one "obs" pair per study and arm, with the reference text taken
from the stored inputs (runs/external_baselines/green/inputs_ctrate.jsonl, its "control" rows), so the stored 29,716
judged pairs are never touched: the run goes to its own OUT.
    python3 radmatch_inputs.py <out.jsonl> "<system name>=<reports.csv>" ...      (CT-RATE reports.csv, VolumeName)"""
import csv, json, re, sys
from pathlib import Path
csv.field_size_limit(10 ** 9)
R = Path(__file__).resolve().parents[2]
ref = {}
for l in open(R / "runs/external_baselines/green/inputs_ctrate.jsonl"):
    r = json.loads(l)
    if r["kind"] == "control":
        ref[r["study"]] = r["reference"]
out = open(sys.argv[1], "w")
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    rows = {re.sub(r"_\d+\.nii\.gz$", "", r["VolumeName"]): r["generated_report"]
            for r in csv.DictReader(open(path, newline="", encoding="utf-8"))}
    miss = sorted(set(ref) - set(rows))
    if miss:
        raise SystemExit(f"{name}: {len(miss)} studies without a report, e.g. {miss[:3]}")
    for st in sorted(ref):
        out.write(json.dumps({"id": f"obs|{name}|{st}", "system": name, "kind": "obs", "study": st,
                              "reference": ref[st], "candidate": rows[st]}) + "\n")
print(f"{len(sys.argv) - 2} systems x {len(ref)} studies -> {sys.argv[1]}")
