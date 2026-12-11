"""Progress / done checks for the launcher (stdlib only, fast; prints "<done>/<total>").
  python3 status.py feat  <cohort> <feat_dir> <shard i/n> [--selection SEL] [--zfix TSV]   feature NPZs of a shard
  python3 status.py index <cohort> <index_dir> <feat_dir> --selection SEL     index built from the current features
  python3 status.py calib <feat_dir> <n>                                      calibration NPZs (all shards)
  python3 status.py gen   <cohort> <out_dir> <shard i/n> [--index DIR]        reports of a shard (any part file)
  python3 status.py rows  <out_dir> <total>                                   report rows of an ad-hoc run (smoke)
  add --done to exit 0 iff the job is complete, 1 otherwise.

Done semantics (markers.py): the runners tolerate a few unreadable volumes, so feat/gen/index are done iff the job's
own completion marker exists and matches its inputs (feat: the selection's recipe digest, in-house also the sha256 of
the orientation table; index: that digest and the stamp of the feature NPZs; gen: the index it generated from). Without --selection / --index (manual
use) a shard also counts as done when every volume has its output.
In-house feature / index dirs live in the restricted derived tree: where it is unreadable (the sandbox) a check exits 1
with one line on stderr, never a traceback.
"""
import csv
import glob
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import cohort as C  # noqa: E402
from common import ctrate  # noqa: E402
import markers  # noqa: E402

csv.field_size_limit(10 ** 9)
if os.environ.get("ADARAG_INHOUSE_MANIFEST"):          # tests: synthetic in-house cohort (as volumes.py)
    C.MANIFESTS["inhouse"] = Path(os.environ["ADARAG_INHOUSE_MANIFEST"])


def vols(cohort, shard):
    v = ctrate.eval_volumes() if cohort == "ctrate" else list(C._load(cohort))
    return ctrate.select(v, shard=shard)


def stem(v):
    return v[:-7] if v.endswith(".nii.gz") else v


def opt(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        val = argv[i + 1]
        del argv[i:i + 2]
        return val
    return None


def digest(sel):
    """Recipe digest of selection.json, or None while it does not exist yet (-> not done)."""
    try:
        return markers.sel_digest(sel)
    except (OSError, ValueError, KeyError):
        return None


def reported(d):
    have = set()
    for p in glob.glob(str(Path(d) / "parts" / "*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            have |= {r["VolumeName"] for r in csv.DictReader(f)}
    return have


def main(argv):
    argv = list(argv)
    done_mode = "--done" in argv
    argv = [x for x in argv if x != "--done"]
    sel, index, zfix = opt(argv, "--selection"), opt(argv, "--index"), opt(argv, "--zfix")
    kind = argv[0]
    complete = None                            # None -> "n >= total"
    if kind == "feat":
        cohort, d = argv[1], Path(argv[2])
        shard = argv[3] if len(argv) > 3 else None
        vs = vols(cohort, shard)
        n = sum(npz_exists(d / f"{stem(v)}.npz") for v in vs)
        m = markers.read(markers.feat_marker(d, shard))
        if sel:
            complete = bool(m) and digest(sel) is not None and m.get("selection") == digest(sel)
            if complete and zfix:              # in-house: features made under the current orientation table
                complete = Path(zfix).is_file() and m.get("zfix_sha256") == markers.file_sha256(zfix)
        elif m:
            complete = True
    elif kind == "index":
        cohort, ix, fd = argv[1], Path(argv[2]), Path(argv[3])
        vs = vols(cohort, None)
        fstamp, n = markers.features_stamp(fd, [stem(v) for v in vs])
        m = markers.read(markers.index_marker(ix))
        complete = bool(m) and m.get("features_stamp") == fstamp and (not sel or (digest(sel) is not None
                                                                                 and m.get("selection") == digest(sel)))
        n, vs = int(bool(complete)), [0]
    elif kind == "calib":                     # all shards together (calibration is small)
        d, total = Path(argv[1]), int(argv[2])
        n = sum(markers.is_npz_output(p) for p in glob.glob(str(d / "*.npz")))
        vs = range(total)
    elif kind == "rows":                      # report rows of an ad-hoc run (smoke): rows <out_dir> <total>
        d, total = Path(argv[1]), int(argv[2])
        n, vs = len(reported(d)), range(total)
    elif kind == "gen":
        cohort, d = argv[1], Path(argv[2])
        shard = argv[3] if len(argv) > 3 else None
        vs = vols(cohort, shard)
        have = reported(d)
        n = sum(v in have for v in vs)
        m = markers.read(markers.gen_marker(d, shard))
        if index:
            complete = bool(m) and m.get("index_stamp") is not None and m.get("index_stamp") == markers.index_stamp(index)
        elif m:
            complete = True
    else:
        raise SystemExit(__doc__)
    total = len(vs)
    print(f"{n}/{total}")
    if done_mode:
        ok = complete if complete is not None else n >= total
        return 0 if ok else 1
    return 0


def npz_exists(p):
    try:
        return Path(p).is_file()
    except OSError:
        return False


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except OSError as e:          # e.g. the restricted derived tree is not readable from this shell
        print(f"status.py: cannot read: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
