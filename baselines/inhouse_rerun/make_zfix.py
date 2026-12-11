"""Build orientation/zfix.tsv (read by orient.py) from vista_content_table.tsv.

  --rule content  (default) flip_z=1 where the VISTA organ order along raw k contradicts the header's third axis; volumes
                  without a clear vote get the majority decision of confidently voted volumes with the same header code
  --rule none     trust every header (flip_z=0 everywhere), e.g. if orientation_check.py shows the headers are right

    python3 make_zfix.py [--rule content|none]
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "runs/external_baselines/inhouse_rerun/orientation"
MANIFEST = Path("/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--rule", choices=("content", "none"), default="content")
a = ap.parse_args()
rows = {r["accnr"]: r for r in csv.DictReader(open(D / "vista_content_table.tsv", newline=""), delimiter="\t")}
want = [r["VolumeName"][:-7] for r in csv.DictReader(open(MANIFEST, newline="", encoding="utf-8"))]
vote = defaultdict(Counter)
for r in rows.values():
    h, c = r.get("header_k_toward", ""), r.get("content_k_toward", "")
    if h in ("S", "I") and c in ("S", "I"):
        vote[r["header"]][int(h != c)] += 1
out, why = [], Counter()
for acc in want:
    r = rows.get(acc, {})
    h, c = r.get("header_k_toward", ""), r.get("content_k_toward", "")
    if a.rule == "none":
        f, src = 0, "rule_none"
    elif h in ("S", "I") and c in ("S", "I"):
        f, src = int(h != c), "vista_content"
    elif h in ("S", "I") and vote.get(r.get("header", "")):
        f, src = vote[r["header"]].most_common(1)[0][0], f"majority_{r['header']}"
    else:
        f, src = 0, "unknown_header_kept"
    out.append((acc, f, src))
    why[(r.get("header", "?"), f, src)] += 1
with open(D / "zfix.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["accnr", "flip_z", "source"])
    w.writerows(out)
for k, n in sorted(why.items(), key=lambda x: -x[1]):
    print(n, k)
print(f"wrote {D / 'zfix.tsv'}: {len(out)} volumes, {sum(f for _, f, _ in out)} flipped (rule {a.rule})")
