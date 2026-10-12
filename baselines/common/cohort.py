"""Evaluation cohorts other than CT-RATE for the external-baseline runners (CT-RATE stays in ctrate.py).

inhouse: the in-house cohort; every volume is a chest CT with a German report.
     Test split = 2,953 volumes, listed with their NIfTI paths in the original segmentation manifest
     (columns VolumeName = '<accnr>.nii.gz', nifti_path). The NIfTIs are int16 HU with the native LPS affine
     (rebuilt from the NPZ cache by inhouse_seg/npz_or_dicom_to_nifti.py, no resampling or clipping).

    python -m common.cohort --merge inhouse <out_dir>    # parts/*.csv -> reports.csv + rate_arm.csv
"""
import argparse
import csv
from pathlib import Path

if __package__:
    from . import ctrate
else:  # python common/cohort.py
    import ctrate

MANIFESTS = {
    "inhouse": Path("/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"),
}
RESULTS = {"inhouse": ctrate.REPO / "runs" / "external_baselines" / "inhouse"}
_CACHE = {}


def _load(cohort):
    if cohort not in _CACHE:
        with open(MANIFESTS[cohort], newline="", encoding="utf-8") as f:
            _CACHE[cohort] = {r["VolumeName"]: Path(r["nifti_path"]) for r in csv.DictReader(f)}
    return _CACHE[cohort]


def volumes(cohort, args):
    """Same --volumes / --shard / --limit semantics as ctrate.resolve_volumes, on the cohort's list."""
    if args.volumes:
        return [v.strip() for v in args.volumes.split(",") if v.strip()]
    return ctrate.select(list(_load(cohort)), limit=args.limit, shard=args.shard)


def path(cohort, volume_name):
    return _load(cohort)[volume_name]


def results_dir(cohort, arm):
    return RESULTS[cohort] / arm


def merge(cohort, out_dir):
    """parts/*.csv -> reports.csv (VolumeName,generated_report; manifest order) and rate_arm.csv
    (accnr,generated_report; accnr = VolumeName without .nii.gz), the input format of inhouse_seg/rate_de."""
    out_dir = Path(out_dir)
    rows = ctrate._read_parts(out_dir)
    order = [v for v in _load(cohort) if v in rows]
    with open(out_dir / "reports.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName", "generated_report"])
        w.writerows([v, rows[v]] for v in order)
    with open(out_dir / "rate_arm.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["accnr", "generated_report"])
        w.writerows([v[:-7] if v.endswith(".nii.gz") else v, rows[v]] for v in order)
    return len(order), len(_load(cohort)) - len(order)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", nargs=2, metavar=("COHORT", "OUT_DIR"))
    a = ap.parse_args()
    if a.merge:
        n, miss = merge(*a.merge)
        print(f"merged {n} rows -> {a.merge[1]}/reports.csv + rate_arm.csv ({miss} of {len(_load(a.merge[0]))} missing)")
