"""Shared CT-RATE validation I/O contract for every external-baseline runner.

Adapted from the original scaffold (vlm-v-novtoken-rrg/baselines/common/ctrate.py) so the
eval unit is identical to the baselines already in the CI tables:
  * volumes: CT-RATE official validation, one reconstruction per (patient, study),
    lowest reconstruction index kept -> 1,564 volumes (ctrate_val_1564.txt; same set
    as nvreason_ct / arm2_perceiver reports.csv);
  * output: CSV with columns VolumeName,generated_report (VolumeName incl. ".nii.gz").

HU NOTE (re-verified 2026-10-10 on 6 random volumes): the NIfTIs on disk are ALREADY
in Hounsfield units (air ~ -1000; scl_slope/scl_inter NaN; header zooms == metadata
spacing). validation_metadata.csv still lists RescaleIntercept -1024 / -8192 from the
original DICOMs. Runners must read the volumes as-is and must NOT apply the metadata
rescale, even where an official script written for the original release does so.

Sharding: each job writes its own part file (<out>/parts/<tag>.csv) so several GPUs
can work on one arm without interleaved appends. `done` is the union over all parts,
so a resumed run may use a different shard count. `merge_parts` builds reports.csv.

Pure stdlib (+ numpy for `hu_sanity`) so it imports in every env (python >= 3.8).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent            # baselines/
REPO = BASE.parent                                        # vlm_rrg/
WORK = BASE / "_work"                                     # envs, clones, caches (gitignored)
VAL_ROOT = Path("/workspace/data/ct_rate/validation")
REPORTS_CSV = Path("/workspace/data/ct_rate/reports/validation_reports.csv")
METADATA_CSV = Path("/workspace/third_party/CT-CHAT/llava/train/validation_metadata.csv")
RESULTS_ROOT = REPO / "runs" / "external_baselines" / "ctrate"
VOLUME_LIST = BASE / "ctrate_val_1564.txt"

# `<split>_<patient>` (e.g. valid_1) _ `<study>` (e.g. a) _ `<recon>` (e.g. 2)
_RECON_RE = re.compile(r"([a-z]+_\d+)_([A-Za-z0-9]+)_(\d+)$")


def parse_key_recon(volume_name):
    """`valid_1_a_2[.nii.gz]` -> (key=("valid_1", "a"), recon=2). Unparseable -> (key, 0)."""
    stem = volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name
    m = _RECON_RE.match(stem)
    if m:
        return (m.group(1), m.group(2)), int(m.group(3))
    return (stem,), 0


def lowest_recon_indices(volume_names):
    """Row indices keeping the lowest-recon volume per (patient, study), sorted."""
    best = {}  # key -> (recon, row_idx)
    for i, v in enumerate(volume_names):
        key, recon = parse_key_recon(str(v))
        if key not in best or recon < best[key][0]:
            best[key] = (recon, i)
    return sorted(idx for _, idx in best.values())


def all_validation_names():
    with open(REPORTS_CSV, newline="") as f:
        names = [row["VolumeName"] for row in csv.DictReader(f)]
    return sorted(set(names))


def eval_volumes():
    """The 1,564 eval volumes (VolumeName incl. .nii.gz), deterministic order."""
    if VOLUME_LIST.exists():
        return [l.strip() for l in VOLUME_LIST.read_text().splitlines() if l.strip()]
    names = all_validation_names()
    return [names[i] for i in lowest_recon_indices(names)]


def volume_path(volume_name):
    """valid_12_b_1.nii.gz -> /workspace/data/ct_rate/validation/valid_12/valid_12_b/valid_12_b_1.nii.gz"""
    stem = volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name
    patient = stem.rsplit("_", 2)[0]
    study = stem.rsplit("_", 1)[0]
    return VAL_ROOT / patient / study / (stem + ".nii.gz")


def metadata_row(volume_name):
    """validation_metadata.csv row (spacing etc.). Do NOT use its RescaleIntercept (see HU NOTE)."""
    global _META
    try:
        _META
    except NameError:
        with open(METADATA_CSV, newline="") as f:
            _META = {r["VolumeName"]: r for r in csv.DictReader(f)}
    return _META[volume_name]


def select(volumes, limit=None, shard=None):
    """Optional --shard i/n (round-robin) then --limit N subsetting."""
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        volumes = volumes[i::n]
    if limit:
        volumes = volumes[: int(limit)]
    return volumes


def hu_sanity(arr):
    """True iff a volume looks HU-calibrated (central-crop 5th percentile in air/lung range)."""
    import numpy as np
    a = np.asarray(arr)
    c = a[a.shape[0] // 4: 3 * a.shape[0] // 4, a.shape[1] // 4: 3 * a.shape[1] // 4]
    return float(np.percentile(c, 5)) < -500.0


def results_dir(arm):
    return RESULTS_ROOT / arm


def add_common_args(ap):
    """Standard runner CLI. The GPU is chosen by run.sh via CUDA_VISIBLE_DEVICES."""
    ap.add_argument("--shard", default=None, help="i/n round-robin shard of the 1,564 volumes")
    ap.add_argument("--limit", type=int, default=None, help="first N volumes of the shard (smoke tests)")
    ap.add_argument("--volumes", default=None, help="comma-separated VolumeNames (overrides list)")
    ap.add_argument("--out-dir", default=None, help="default: runs/external_baselines/ctrate/<arm>")
    ap.add_argument("--dry-run", action="store_true",
                    help="run preprocessing only (no weights, no generation); prints tensor stats")
    return ap


def part_tag(shard=None, limit=None, volumes=None):
    if volumes:
        return "adhoc"
    tag = "all" if not shard else shard.replace("/", "of")
    return tag + (f"_limit{limit}" if limit else "")


def resolve_volumes(args):
    if args.volumes:
        return [v.strip() for v in args.volumes.split(",") if v.strip()]
    return select(eval_volumes(), limit=args.limit, shard=args.shard)


class ReportWriter:
    """Append-only, resumable writer for one job: <out_dir>/parts/<tag>.csv (+ <tag>.raw.jsonl).

    Rows already present in ANY part are skipped on restart; every row is flushed
    immediately so a killed job loses at most the volume in flight.
    """

    def __init__(self, out_dir, arm, tag="all"):
        self.out_dir = Path(out_dir)
        self.parts = self.out_dir / "parts"
        self.parts.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.parts / f"{tag}.csv"
        self.raw_path = self.parts / f"{tag}.raw.jsonl"
        self.arm = arm
        self.done = done_volumes(self.out_dir)
        new = not self.csv_path.exists()
        self._csv_f = open(self.csv_path, "a", newline="")
        self._csv = csv.writer(self._csv_f)
        if new:
            self._csv.writerow(["VolumeName", "generated_report"])
            self._csv_f.flush()
        self._raw_f = open(self.raw_path, "a")

    def todo(self, volumes):
        return [v for v in volumes if v not in self.done]

    def write(self, volume_name, report, raw=None, **extra):
        report = (report or "").strip()
        self._csv.writerow([volume_name, report])
        self._csv_f.flush()
        rec = {"VolumeName": volume_name, "arm": self.arm, "report": report, "raw": raw,
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        rec.update(extra)
        self._raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._raw_f.flush()
        self.done.add(volume_name)

    def close(self):
        self._csv_f.close()
        self._raw_f.close()


def _read_parts(out_dir):
    rows = {}
    parts = Path(out_dir) / "parts"
    for p in sorted(parts.glob("*.csv")) if parts.exists() else []:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                rows.setdefault(r["VolumeName"], r["generated_report"])
    return rows


def done_volumes(out_dir):
    return set(_read_parts(out_dir))


def merge_parts(out_dir):
    """Write <out_dir>/reports.csv from all parts, in eval order. Returns (n_rows, n_missing)."""
    rows = _read_parts(out_dir)
    order = eval_volumes()
    keep = [v for v in order if v in rows] + sorted(v for v in rows if v not in set(order))
    out = Path(out_dir) / "reports.csv"
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName", "generated_report"])
        for v in keep:
            w.writerow([v, rows[v]])
    tmp.replace(out)
    return len(keep), len([v for v in order if v not in rows])


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CT-RATE eval-set checks / merge helper")
    ap.add_argument("--merge", metavar="OUT_DIR", help="merge parts/*.csv into OUT_DIR/reports.csv")
    a = ap.parse_args()
    if a.merge:
        n, miss = merge_parts(a.merge)
        print(f"merged {n} rows -> {a.merge}/reports.csv ({miss} of 1564 missing)")
        sys.exit(0)
    vols = eval_volumes()
    print(len(vols), "eval volumes; first", vols[:3])
    missing = [v for v in vols if not volume_path(v).exists()]
    print("missing files:", len(missing), missing[:5])
