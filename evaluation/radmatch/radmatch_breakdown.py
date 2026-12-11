"""RadMatch broken down by attribute, like CT-FineBench's presence / location / size sub-scores (CT-RATE).

From the judge's per-report outputs (records/{obs,control}/<system>/radmatch_results/attribute_errors and findings_gt),
over the radiologist's SIGNIFICANT findings (critical, urgent, notable) that the judge matched to a finding of the report:
  status_flipped  share whose match the report calls normal although the radiologist calls it abnormal (or the
                  reverse): a major clinical_status error. RadMatch judges no other attribute of such a pair.
  side, location, diagnosis   among the remaining pairs (both reports agree on the status): share with a major
                  laterality / location / diagnosis error
  size            among those pairs whose reference finding states a measurement: share with a major measurement
                  error (RadMatch rates an omitted size minor unless it hides a clinical threshold)
No CIs yet (descriptive counts).

    python3 radmatch_breakdown.py   -> runs/evaluation/radmatch/radmatch_attribute_breakdown.json
"""
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.environ.get("RADMATCH_RUN") or os.path.normpath(os.path.join(HERE, "../../runs/evaluation/radmatch"))
SIG = {"critical", "urgent", "notable"}

out = {}
for d in sorted(glob.glob(f"{RUN}/records/control/*") + glob.glob(f"{RUN}/records/obs/*")):
    b, c = f"{d}/radmatch_results", collections.Counter()
    for f in glob.glob(f"{b}/attribute_errors/*.json"):
        st = os.path.basename(f)
        gt = {g["finding_id"]: g for g in json.load(open(f"{b}/findings_gt/{st}"))}
        for r in json.load(open(f)).get("muc_records", []):
            if r.get("gt_significance") not in SIG:
                continue
            errs = (r.get("structured_errors") or []) + (r.get("text_errors") or [])
            major = {e.get("dimension") for e in errs if e.get("severity") == "major"}
            c["matched"] += 1
            if "clinical_status" in major:
                c["status_flipped"] += 1
                continue
            c["agree"] += 1
            for k, dim in (("side", "laterality"), ("location", "location"), ("diagnosis", "diagnosis")):
                c[k] += dim in major
            if gt.get(r["gt_id"], {}).get("measurements"):
                c["agree_with_ref_size"] += 1
                c["size"] += "measurement" in major
    n, na, ns = c["matched"], c["agree"], c["agree_with_ref_size"]
    out[os.path.basename(d)] = {
        "counts": dict(c),
        "status_flipped_pct": 100 * c["status_flipped"] / n if n else None,
        "side_pct": 100 * c["side"] / na if na else None,
        "location_pct": 100 * c["location"] / na if na else None,
        "diagnosis_pct": 100 * c["diagnosis"] / na if na else None,
        "size_pct": 100 * c["size"] / ns if ns else None}
p = f"{RUN}/radmatch_attribute_breakdown.json"
json.dump(out, open(p, "w"), indent=1)
for k, v in out.items():
    print(f"{k:28s} flipped {v['status_flipped_pct']:5.1f} | side {v['side_pct']:5.1f} loc {v['location_pct']:5.1f} "
          f"diag {v['diagnosis_pct']:5.1f} | size {v['size_pct']:5.1f} (n={v['counts'].get('agree_with_ref_size', 0)})")
print("->", p)
