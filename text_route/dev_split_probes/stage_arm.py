#!/usr/bin/env python3
"""Register one generated arm and hand it to the shared scoring (baselines/inhouse_rerun/scoring/score.sh):
  1. text_route/pipeline/export_reports.py with ROOT = text_route/dev_split_probes  -> text_route/dev_split_probes/reports/<ds>/<stem>.csv + index.json
  2. scoring source: ctrate -> runs/external_baselines/ctrate/<stem>/reports.csv (VolumeName)
                     inhouse -> runs/external_baselines/inhouse/<stem>/{reports.csv (VolumeName = accnr.nii.gz), rate_arm.csv (accnr)}
A source dir that already holds a different reports.csv is never overwritten (use a new stem).
    <py> stage_arm.py <ctrate|inhouse> <stem> <reports_dir> [key=value ...]"""
import csv, filecmp, os, subprocess, sys
from pathlib import Path
csv.field_size_limit(10 ** 9)
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
ds, stem, src = sys.argv[1:4]; meta = sys.argv[4:]
subprocess.run([sys.executable, str(R / "text_route/pipeline/export_reports.py"), str(HERE), ds, stem, src, *meta], check=True)
exp = HERE / "reports" / ds / f"{stem}.csv"
rows = list(csv.DictReader(open(exp, newline="", encoding="utf-8")))
for r in rows:  # the in-house export keys rows by accnr
    r.setdefault("VolumeName", r.get("accnr", ""))
dst = R / "runs/external_baselines" / ("ctrate" if ds == "ctrate" else "inhouse") / stem
dst.mkdir(parents=True, exist_ok=True)
tmp = dst / "reports.csv.new"
with open(tmp, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["VolumeName", "generated_report"])
    for r in rows:
        v = r["VolumeName"]
        w.writerow([v if v.endswith(".nii.gz") else v + ".nii.gz", r["generated_report"]])
old = dst / "reports.csv"
if old.exists() and not filecmp.cmp(old, tmp, shallow=False):
    tmp.unlink(); raise SystemExit(f"{old} exists with other content: use a new stem")
os.replace(tmp, old)
if ds == "inhouse":
    with open(dst / "rate_arm.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["accnr", "generated_report"])
        for r in rows:
            w.writerow([r["VolumeName"].replace(".nii.gz", ""), r["generated_report"]])
print(f"{stem}: {len(rows)} reports -> {dst}")
