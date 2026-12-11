"""Per-organ split of the corrected in-house VISTA labels into ZP.split_dir(acc) (the per-organ layout
text_route/pipeline/rebuild_records.py reads), exactly as the stored worksheets got theirs: inhouse_seg/symbolic/split_vista_all.py
-> measurement_benchmark/vista_adapter.split_vista_multilabel(label, dir, mapping=TS_TO_VISTA) (25 uint8 masks with the
label's affine/header). Only the INPUT changes: the label comes from inhouse_rerun/vista_labels.label_path (re-segmented
on orientation-corrected input, corrected affine, for flip_z=1; the original label otherwise), never the old split files.

    <eval venv python> split_vista.py run [--workers 32] [--volumes a,b]    (re)split stale / missing volumes
    python3 split_vista.py check [--quiet] [--volumes a,b]                 exit 0 = every volume split from its current
                                                                           label, or a tolerated recorded failure
    python3 split_vista.py progress                                        <done>/<total>

Stale protection: <split_dir>/_split.json stamps the label path / source / size / mtime, the flip_z, the orientation
table sha256 and the VISTA index sha256; a volume whose stamp differs is re-split into a fresh temp dir and swapped in
(split_vista_all.py skipped any dir that already had aorta.nii.gz, so stale files could survive; here they cannot).
Before splitting, the label is verified on the CORRECTED CT grid (vista_labels.check_grid vs orient.load: shape + affine).
A volume without a usable label is recorded in runs/symbolic_zfix/inhouse/split_failures.tsv (max(1, 1%) tolerated: its
worksheet then has no VISTA organs, as a stored worksheet without split files had none).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

STAMP = "_split.json"
VERSION = 1
TS_NAMES = ["aorta", "brachiocephalic_trunk", "superior_vena_cava", "inferior_vena_cava", "heart", "thyroid_gland",
            "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
            "lung_lower_lobe_right", "liver", "spleen", "kidney_left", "kidney_right", "adrenal_gland_left",
            "adrenal_gland_right", "pancreas", "gallbladder", "kidney_cyst_left", "kidney_cyst_right", "trachea",
            "esophagus", "pulmonary_vein", "atrial_appendage_left"]           # vista_adapter.TS_TO_VISTA keys (checked)


def _zp():
    from inhouse_rerun.zfix.seg import paths as ZP
    return ZP


def expected_stamp(acc: str, zsha: str, isha: str) -> dict:
    from inhouse_rerun import orient, vista_labels as VL
    lab = VL.label_path(acc)                                   # raises if the volume has no usable label
    st = os.stat(lab)
    return {"version": VERSION, "accnr": acc, "label": str(lab), "label_source": VL.source(acc),
            "label_size": st.st_size, "label_mtime_ns": st.st_mtime_ns, "flip_z": int(orient.flip_z(acc)),
            "zfix_sha256": zsha, "vista_index_sha256": isha, "files": TS_NAMES}


def _index_sha() -> str:
    from inhouse_rerun import vista_labels as VL
    return C.sha256_file(VL.INDEX)


def current(acc: str, zsha: str, isha: str) -> tuple[bool, str]:
    d = _zp().split_dir(acc)
    have = C.read_json(d / STAMP)
    if not have:
        return False, "no stamp"
    try:
        want = expected_stamp(acc, zsha, isha)
    except Exception as e:  # noqa: BLE001
        return False, f"label: {type(e).__name__}: {e}"
    if have != want:
        diff = sorted(k for k in want if have.get(k) != want[k])
        return False, f"stale ({', '.join(diff)})"
    if not all((d / f"{n}.nii.gz").is_file() for n in TS_NAMES):
        return False, "split files missing"
    return True, "ok"


def read_failures() -> dict:
    if not C.SPLIT_FAIL.is_file():
        return {}
    with open(C.SPLIT_FAIL, newline="", encoding="utf-8") as f:
        return {r["accnr"]: r["reason"] for r in csv.DictReader(f, delimiter="\t")}


def write_failures(fails: dict):
    C.SPLIT_FAIL.parent.mkdir(parents=True, exist_ok=True)
    with open(C.SPLIT_FAIL, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["accnr", "reason"])
        w.writerows(sorted(fails.items()))


def split_one(args):
    acc, zsha, isha = args
    import nibabel as nib
    import numpy as np
    sys.path.insert(0, str(C.MB))
    from vista_adapter import split_vista_multilabel, TS_TO_VISTA
    from inhouse_rerun import orient, vista_labels as VL
    try:
        ok, why = current(acc, zsha, isha)
        if ok:
            return acc, "skip", ""
        assert list(TS_TO_VISTA) == TS_NAMES, "vista_adapter.TS_TO_VISTA changed"
        stamp = expected_stamp(acc, zsha, isha)
        nifti = C.manifest_nifti()[acc]
        img = orient.load(nifti, acc)                         # header only: corrected CT grid
        lab = nib.load(stamp["label"])
        VL.check_grid(lab, img, what=acc)                     # label on the corrected grid (shape + affine)
        d = _zp().split_dir(acc)
        tmp = d.with_name(f".{d.name}.tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        written = split_vista_multilabel(stamp["label"], str(tmp), mapping=TS_TO_VISTA)
        for name, _ in written:                               # every mask carries the label's (corrected) grid
            m = nib.load(str(tmp / f"{name}.nii.gz"))
            if m.shape[:3] != lab.shape[:3] or not np.allclose(m.affine, lab.affine, atol=1e-4):
                raise RuntimeError(f"{name}: split mask grid differs from its label")
        if d.exists():
            shutil.rmtree(d)
        os.replace(tmp, d)
        C.write_json(d / STAMP, stamp)                        # last: the stamp means 'complete'
        return acc, "ok", why
    except Exception as e:  # noqa: BLE001
        return acc, "fail", f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"


def cmd_run(a):
    os.umask(0o007)
    vols = _vols(a)
    zsha, isha = C.zfix_sha(), _index_sha()
    fails = read_failures()
    from multiprocessing import Pool
    n = {"ok": 0, "skip": 0, "fail": 0}
    C.say(f"split {len(vols)} volumes -> {_zp().SPLIT} ({a.workers} workers)")
    with Pool(a.workers) as pool:
        for i, (acc, st, why) in enumerate(pool.imap_unordered(split_one, [(v, zsha, isha) for v in vols]), 1):
            n[st] += 1
            if st == "fail":
                fails[acc] = why
                print(f"  [FAIL] {acc}: {why}", flush=True)
            else:
                fails.pop(acc, None)
            if i % 100 == 0 or i == len(vols):
                print(f"  {i}/{len(vols)} {n}", flush=True)
    write_failures(fails)
    rc = cmd_check(argparse.Namespace(quiet=False, volumes=a.volumes))
    C.write_json(C.ih("split_check.json"), {"time": C.now(), "counts": n, "failures": fails, "passed": rc == 0,
                                             "zfix_sha256": zsha, "vista_index_sha256": isha})
    return rc


def _vols(a):
    return [C.accnr_of(v) for v in a.volumes.split(",") if v.strip()] if a.volumes else C.cohort()


def cmd_check(a):
    vols = _vols(a)
    try:
        zsha, isha = C.zfix_sha(), _index_sha()
        fails = read_failures()
        bad = []
        for acc in vols:
            ok, why = current(acc, zsha, isha)
            if not ok:
                bad.append((acc, why))
    except Exception as e:  # noqa: BLE001  (e.g. the derived tree is unreadable in the sandbox)
        if not a.quiet:
            print(f"check failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    rec = [b for b in bad if b[0] in fails]
    unrec = [b for b in bad if b[0] not in fails]
    ok = not unrec and len(rec) <= C.shard_tolerance(len(vols))
    if not a.quiet:
        print(f"{len(vols) - len(bad)}/{len(vols)} split current; recorded failures {len(rec)} "
              f"(allowed {C.shard_tolerance(len(vols))}); not current {len(unrec)}: {unrec[:5]}")
    return 0 if ok else 1


def cmd_progress(a):
    try:
        zsha, isha = C.zfix_sha(), _index_sha()
        vols = C.cohort()
        n = sum(current(v, zsha, isha)[0] for v in vols)
    except Exception:  # noqa: BLE001
        print(f"?/{len(C.cohort())}")
        return 0
    print(f"{n}/{len(vols)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--workers", type=int, default=32); r.add_argument("--volumes", default="")
    c = sp.add_parser("check"); c.add_argument("--quiet", action="store_true"); c.add_argument("--volumes", default="")
    sp.add_parser("progress")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "check": cmd_check, "progress": cmd_progress}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
