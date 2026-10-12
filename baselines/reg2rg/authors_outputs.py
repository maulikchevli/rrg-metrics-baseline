"""Convert the Reg2RG authors' released CT-RATE validation predictions into reports.csv.

The official repo ships the authors' own outputs for the RadGenome-ChestCT validation set
(= our 1,564 eval volumes): results/Reg2RG_radgenome/radgenome_combined_reports_rm_region_text.csv
(region prefixes already stripped by their rm_region_text.py, the same post-processing as
infer.py). Written as arm `reg2rg_authors`, a reference row and the target our own Reg2RG
run should reproduce up to sampling noise.

    python reg2rg/authors_outputs.py
"""
import csv
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from common.ctrate import ReportWriter, eval_volumes, merge_parts, results_dir  # noqa: E402

SRC = (BASE / "_work/third_party/reg2rg/results/Reg2RG_radgenome/"
       "radgenome_combined_reports_rm_region_text.csv")
ARM = "reg2rg_authors"


def main():
    with open(SRC, newline="") as f:
        rows = list(csv.DictReader(f))
    preds = {}
    for r in rows:
        v = r["AccNum"] if r["AccNum"].endswith(".nii.gz") else r["AccNum"] + ".nii.gz"
        preds[v] = " ".join(r["Pred_combined_report"].split())
    vols = eval_volumes()
    missing = [v for v in vols if v not in preds]
    if missing:
        sys.exit(f"{len(missing)} eval volumes missing from {SRC.name}: {missing[:3]}")
    out = results_dir(ARM)
    w = ReportWriter(out, ARM, tag="released")
    for v in w.todo(vols):
        w.write(v, preds[v], raw=None, source=str(SRC.relative_to(BASE)))
    w.close()
    n, miss = merge_parts(out)
    print(f"{ARM}: {n} reports -> {out}/reports.csv ({miss} missing)")


if __name__ == "__main__":
    main()
