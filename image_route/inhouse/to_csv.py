"""<arm>.jsonl (volume_name, prediction) -> rate_de arm CSV (accnr, generated_report), the format every in-house scorer
reads; same rule as the existing imaging-arm CSVs (accnr = volume_name without .nii.gz)."""
import csv
import json
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src) if l.strip()]
tmp = dst + ".tmp"
with open(tmp, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["accnr", "generated_report"])
    w.writerows([r["volume_name"].replace(".nii.gz", ""), r["prediction"]] for r in rows)
os.replace(tmp, dst)
print(f"{len(rows)} rows -> {dst}")
