"""Post-merge check (and done-check) for an AdaRAG-CT output dir; stdlib only.
  python3 merge_check.py ctrate|inhouse OUT_DIR [--quiet]
Exit 0 iff reports.csv (and, in-house, rate_arm.csv) is at least as new as every part file, holds every volume any
part holds, and covers >= 99% of the cohort (1,564 CT-RATE eval volumes / 2,953 in-house). Missing volumes are left
out of reports.csv (never written as empty reports, which RATE / CT-FineBench would score as "nothing found");
missing-organ volumes are NOT missing: they carry zero-filled organ vectors and have a report (build_index.py).
Also prints the number of empty generated reports.
"""
import csv
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import cohort as C  # noqa: E402
from common import ctrate  # noqa: E402

csv.field_size_limit(10 ** 9)


def rows(p, key):
    with open(p, newline="", encoding="utf-8") as f:
        return {r[key]: r["generated_report"] for r in csv.DictReader(f)}


def main(argv):
    quiet = "--quiet" in argv
    argv = [a for a in argv if a != "--quiet"]
    cohort, d = argv[0], Path(argv[1])
    parts = glob.glob(str(d / "parts" / "*.csv"))
    rep = d / "reports.csv"
    if not parts or not rep.is_file():
        quiet or print("no parts or no reports.csv")
        return 1
    newest = max(os.path.getmtime(p) for p in parts)
    have = set(ctrate.done_volumes(d))
    got = rows(rep, "VolumeName")
    total = len(ctrate.eval_volumes()) if cohort == "ctrate" else len(C._load(cohort))
    probs = []
    if os.path.getmtime(rep) < newest:
        probs.append("reports.csv older than a part file")
    if set(got) != have:
        probs.append(f"reports.csv has {len(got)} rows, parts hold {len(have)} volumes")
    if cohort != "ctrate":
        ra = d / "rate_arm.csv"
        if not ra.is_file() or os.path.getmtime(ra) < newest or len(rows(ra, "accnr")) != len(got):
            probs.append("rate_arm.csv missing/stale")
    miss = total - len(got)
    if miss > 0.01 * total:
        probs.append(f"{miss} of {total} volumes without a report (> 1%)")
    empty = sum(1 for t in got.values() if not t.strip())
    if not quiet:
        print(f"{cohort} {d.name}: {len(got)}/{total} reports, {miss} missing, {empty} empty; "
              + ("OK" if not probs else "PROBLEMS: " + "; ".join(probs)))
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
