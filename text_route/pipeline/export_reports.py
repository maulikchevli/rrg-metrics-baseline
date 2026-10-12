"""Export one arm's generated reports to <ROOT>/reports/<dataset>/<arm>.csv and register it in <ROOT>/index.json
(+ regenerate <ROOT>/README.md), so every symbolic_ofix output is findable in one place.

    python export_reports.py <ROOT> <dataset: ctrate|inhouse> <arm> <reports_dir> [key=value ...]
reports_dir holds per-study *.json (key "report") and/or *.txt. CT-RATE keys get ".nii.gz" (VolumeName), in-house keys
are accnrs. key=value pairs (writer=, worksheets=, adapter=, log=, note=) are stored in the index entry.
"""
import csv
import glob
import json
import os
import sys
import time

ROOT, DS, ARM, SRC = sys.argv[1:5]
meta = dict(kv.split("=", 1) for kv in sys.argv[5:])
rows = {}
for p in sorted(glob.glob(os.path.join(SRC, "*.json")) + glob.glob(os.path.join(SRC, "*.txt"))):
    stem = os.path.basename(p).rsplit(".", 1)[0]
    if stem in rows or stem in ("reports",) or (stem.startswith("_") and DS == "ctrate"):
        continue                          # (in-house accnrs can start with "_": never skip those)
    if p.endswith(".json"):
        try:
            d = json.load(open(p))
        except Exception:  # noqa: BLE001
            continue
        txt = d.get("report") if isinstance(d, dict) else None
        if txt is None:
            continue
    else:
        txt = open(p).read()
    rows[stem] = txt
key = "VolumeName" if DS == "ctrate" else "accnr"
os.makedirs(os.path.join(ROOT, "reports", DS), exist_ok=True)
out = os.path.join(ROOT, "reports", DS, f"{ARM}.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([key, "generated_report"])
    for k, t in rows.items():
        w.writerow([k + ".nii.gz" if DS == "ctrate" and not k.endswith(".nii.gz") else k, t])
idx_p = os.path.join(ROOT, "index.json")
idx = json.load(open(idx_p)) if os.path.exists(idx_p) else {}
idx.setdefault(DS, {})[ARM] = {"reports_csv": out, "reports_dir": os.path.abspath(SRC), "n_reports": len(rows),
                               "updated": time.strftime("%F %T"), **meta}
json.dump(idx, open(idx_p, "w"), indent=1)
lines = ["# symbolic_ofix — symbolic arms re-run on orientation-fixed worksheets", "",
         "Bug: the LUNA16 nodule mask is stored RAS while CT / VISTA lobes / TS effusion are LPS (CT-RATE; in-house: see "
         "logs), and the geometry engine combined arrays by index -> nodule lobe/side/HU features were read at the mirror "
         "image. Fix: every mask + CT reoriented (and resampled if needed) to the CT grid before geometry "
         "(text_route/pipeline/rebuild_records.py). Pipeline: text_route/pipeline/run_symbolic_ofix.sh.", "",
         "| dataset | arm | n | reports csv | writer | worksheets | updated |", "|---|---|---|---|---|---|---|"]
for ds, arms in sorted(idx.items()):
    for a, e in sorted(arms.items()):
        lines.append(f"| {ds} | {a} | {e['n_reports']} | `{e['reports_csv']}` | {e.get('writer', '')} | "
                     f"{e.get('worksheets', '')} | {e['updated']} |")
open(os.path.join(ROOT, "README.md"), "w").write("\n".join(lines) + "\n")
print(f"[export] {DS}/{ARM}: {len(rows)} reports -> {out}")
