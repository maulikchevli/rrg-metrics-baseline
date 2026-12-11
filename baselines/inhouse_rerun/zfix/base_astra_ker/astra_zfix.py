#!/usr/bin/env python
"""Astra on the in-house test cohort with the orientation fix -> registry stem astra_zfix (replaces the stored row astra).

Recipe = the stored in-house row (run_inhouse_baselines.sh -> astra/run.sh infer <gpu> --cohort inhouse --shard i/8 ->
astra/infer.py with its defaults): the official infer_one_ct.load_ct (MONAI LoadImaged -> EnsureChannelFirstd ->
Orientationd RAS -> CropForegroundd HU > -1000 -> Resized (224, 224, 160) area -> window [-1000, 200] -> [0, 1]),
AstraInference(use_lora=False) + converted_weights.pth, greedy, min/max_new_tokens 2/600, bf16 autocast,
repetition_penalty 1.05 from the pinned generation_config, threaded prefetch 2, 16 CPU threads. astra/infer.py and the
official clone are imported unchanged; this wrapper only swaps call-time globals:

  infer_one_ct.LoadImaged    -> LoadImaged(keys, reader=OrientNibabelReader()): MONAI's own NibabelReader whose read()
                                returns inhouse_rerun/orient.load(path, VolumeName) instead of nib.load(path) (then
                                MONAI's correct_nifti_header_if_necessary and get_data as before). The image carries the
                                zfix-corrected affine (column 3 negated for the 2,449 flip_z=1 scans, unchanged for the
                                rest), so the official Orientationd(RAS) builds the CT-RATE anatomical layout. THE ONLY
                                CHANGE to the stored row. (The official LoadImaged picks NibabelReader for .nii.gz: itk
                                is not installed and nibabel is the last registered reader.)
  infer.preprocess           -> the same call + the model-input signature (sha256 of the [1,1,224,224,160] tensor)
  infer.ReportWriter         -> also records flip_z, header / used axcodes, input_sha16, route=zfix, recipe values and
                                peak VRAM in every raw.jsonl record
  infer.log                  -> also notes infer.py's per-volume 'FAILED <volume> (k consecutive)' lines (failure record)

Extra flags (everything else is astra/infer.py's CLI; --cohort is forced to inhouse; recipe flags are refused):
  --pick smoke|dryrun        volumes from manifest + zfix table (zb_check.py pick -> inhouse_rerun/pick.py)
  --orient-check JSON        CPU, no model: for each selected volume run load_ct through the zfix reader AND through
                             the untouched official LoadImaged (= the stored, header-only route) and write a record:
                             flip_z=1 must give exactly the z-reversed tensor, flip_z=0 the identical tensor (exit 1
                             otherwise); per volume the zfix sha the GPU run must reproduce (smoke-check)
  --no-zfix                  positive control (dry-run / orient-check only): the untouched official LoadImaged
  --save-input DIR           tests: save each model-input tensor as <accnr>.npy (test manifest or derived tree only)
Generation guards: --out-dir required and never a stored row's dir; rows in the out dir that fail the zfix provenance
check (another flip_z, no route=zfix, other recipe) -> exit 3; code + table sha256 logged and appended to
parts/<tag>.run_config.jsonl. Exit codes: 0 done (or every volume left is a tolerated recorded failure), 1 volumes
failed and are not yet tolerated (shard runs: inhouse_rerun/shard_failures.py record), 2 = 5 consecutive failures
(infer.py abort), 3 stale out dir.

    python astra_zfix.py --shard i/n --out-dir runs/external_baselines/inhouse/astra_zfix     (env: astra/env.sh)
    python astra_zfix.py --pick dryrun --orient-check <work>/zfix_base/astra/orient_check.json
Env: INHOUSE_ZFIX_TABLE (orientation table), ZFIX_BASE_MANIFEST (cohort manifest; tests only).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # never drop __pycache__ into the shared tree
HERE = Path(__file__).resolve().parent                  # inhouse_rerun/zfix/base_astra_ker
EB = HERE.parents[2]                                    # external_baselines
ASTRA_DIR = EB / "astra"
sys.path.insert(0, str(ASTRA_DIR))
import infer as A  # noqa: E402  (astra/infer.py, unchanged; puts astra/ and baselines/ on sys.path)
import astra_lib as L  # noqa: E402
from common import cohort, ctrate  # noqa: E402
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.zfix.base_astra_ker import zb_check as C  # noqa: E402
from inhouse_rerun.zfix.base_astra_ker import zb_common as Z  # noqa: E402

if Path(A.__file__).resolve() != (ASTRA_DIR / "infer.py").resolve():
    raise SystemExit(f"imported {A.__file__}, expected {ASTRA_DIR / 'infer.py'}")

ARM = "astra"
COHORT = C.COHORT
SLICE_AXIS = -1                    # [1, 1, 224, 224, 160] after Orientationd RAS: the last axis runs inferior -> superior
FIXED_FLAGS = ("--max-new-tokens", "--min-new-tokens", "--dtype", "--source", "--radgenome-root", "--compare-sources")
ORIENT, SIG, FAILS = {}, {}, {}    # VolumeName -> orientation fields / model-input signature / error of this run
RECIPE: dict = {}
STATE = {"zfix": True, "save": None}
_ORIG = {k: getattr(A, k) for k in ("preprocess", "ReportWriter", "log")}
_FAIL_RE = re.compile(r"^FAILED (\S+) \(\d+ consecutive\): (.*)")
_OFFICIAL = {}                     # the official module + its own LoadImaged (kept for the uncorrected control)


# ------------------------------------------------------------------------------------------------ the reader (the fix)
def read_oriented(name):
    """orient.load(path, VolumeName): nibabel image with the zfix-corrected affine (sform + qform)."""
    v = Z.volume_of_path(name)
    img = orient.load(name, v)
    flip = orient.flip_z(v)
    raw = orient.fix_affine(img.affine, v) if flip else img.affine        # negating column 3 twice = the raw header
    ORIENT[v] = Z.orient_fields(v, raw, img.affine, flip)
    if flip or ORIENT[v]["axcodes_used"] != "LPS":
        ctrate.log(f"reorient {v}: header {ORIENT[v]['axcodes_header']}, flip_z={int(flip)} -> "
                   f"{ORIENT[v]['axcodes_used']} -> Orientationd RAS")
    return img


def _reader_class():
    from monai.data import NibabelReader
    from monai.data.utils import correct_nifti_header_if_necessary
    from monai.utils import ensure_tuple

    class OrientNibabelReader(NibabelReader):
        """monai.data.NibabelReader (MONAI 1.3.0) with read() = its own body except nib.load(name) ->
        orient.load(name, VolumeName). The official default reader passes no nib.load kwargs."""

        def read(self, data, **kwargs):
            kw = {**self.kwargs, **kwargs}
            if kw:
                raise ValueError(f"OrientNibabelReader: nib.load kwargs are not supported ({kw})")
            names = ensure_tuple(data)
            imgs = [correct_nifti_header_if_necessary(read_oriented(n)) for n in names]
            return imgs if len(names) > 1 else imgs[0]

    return OrientNibabelReader


def loadimaged_zfix(*args, **kwargs):
    """Stand-in for infer_one_ct.LoadImaged (looked up at call time inside build_preprocess)."""
    if "reader" in kwargs or len(args) > 1:
        raise RuntimeError("infer_one_ct.build_preprocess is expected to call LoadImaged(keys=[...]) only")
    return _OFFICIAL["LoadImaged"](*args, reader=_reader_class()(), **kwargs)


def set_route(zfix):
    off = _OFFICIAL["mod"]
    off.LoadImaged = loadimaged_zfix if zfix else _OFFICIAL["LoadImaged"]
    STATE["zfix"] = bool(zfix)


# ------------------------------------------------------------------------------------------------ recording wrappers
def preprocess_signed(off, path):
    """infer.preprocess (official load_ct, unchanged) + the model-input signature."""
    img, sec = _ORIG["preprocess"](off, path)
    v = Z.volume_of_path(path)
    SIG[v] = {"input_sha16": Z.sha16(img), "input_shape": [int(s) for s in img.shape]}
    if STATE["save"]:
        import numpy as np
        np.save(Path(STATE["save"]) / f"{orient.accnr_of(v)}.npy", img.numpy())
    return img, sec


class OrientRecordingWriter(_ORIG["ReportWriter"]):
    def write(self, volume_name, report, raw=None, **extra):
        extra.update(ORIENT.pop(volume_name, {}))
        extra.update(SIG.pop(volume_name, {}))
        extra.update(RECIPE)
        extra["route"] = C.ROUTE if STATE["zfix"] else "uncorrected"
        extra.update(Z.peak_fields())
        return super().write(volume_name, report, raw=raw, **extra)


def log_noting_failures(msg):
    m = _FAIL_RE.match(str(msg))
    if m:
        FAILS[m.group(1)] = m.group(2)
    return _ORIG["log"](msg)


def install(zfix=True):
    if not _OFFICIAL:
        off = L.import_official()
        _OFFICIAL.update(mod=off, LoadImaged=off.LoadImaged)
    set_route(zfix)
    A.preprocess = preprocess_signed
    A.ReportWriter = OrientRecordingWriter
    A.log = log_noting_failures


# ------------------------------------------------------------------------------------------------ CPU orientation check
def orient_check(args, record, picked):
    """zfix route vs the untouched official route (= stored row) per volume; no model."""
    import torch
    torch.set_num_threads(args.cpu_threads)
    off = _OFFICIAL["mod"]
    t = orient._table()
    vols = cohort.volumes(COHORT, args)
    per, reasons = [], []
    for v in vols:
        p = cohort.path(COHORT, v)
        try:
            set_route(True)
            z, _ = A.preprocess(off, p)
            zs, of = SIG.pop(v), ORIENT.pop(v)
            set_route(False)
            c, _ = A.preprocess(off, p)
            cs = SIG.pop(v)
        except Exception as e:  # noqa: BLE001
            reasons.append(f"{v}: {type(e).__name__}: {e}")
            per.append({"volume": v, "ok": False, "error": f"{type(e).__name__}: {e}"})
            continue
        finally:
            set_route(True)
        flip = bool(t[orient.accnr_of(v)])
        rel = Z.relation(z, c, SLICE_AXIS)
        want = "z-reversed" if flip else "identical"
        ok = rel == want and of["flip_z"] == int(flip)
        if not ok:
            reasons.append(f"{v}: flip_z={int(flip)} expected {want}, got {rel}")
        per.append({"volume": v, **of, "zfix_sha16": zs["input_sha16"], "uncorrected_sha16": cs["input_sha16"],
                    "shape": zs["input_shape"], "relation": rel, "expected": want, "ok": ok})
        ctrate.log(f"[astra-zfix orient-check] {v}: header {of['axcodes_header']} flip_z={of['flip_z']} used "
                   f"{of['axcodes_used']} -> zfix vs stored route: {rel} ({'ok' if ok else 'WRONG'})")
    flips = [d.get("flip_z") for d in per if "flip_z" in d]
    if not (1 in flips and 0 in flips):
        reasons.append("the checked volumes do not cover both flip_z=1 and flip_z=0")
    rec = {"arm": ARM, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": not reasons, "reasons": reasons,
           "volumes": vols, "picked": picked, "zfix_table": str(orient.TABLE),
           "zfix_sha256": C.sha256_file(orient.TABLE), "slice_axis": SLICE_AXIS, "per_volume": per,
           "code_sha256_16": {Path(f).name: C.sha256_file(f, 16) for f in code_files()}}
    Z.write_orient_record(record, rec)
    ctrate.log(f"[astra-zfix orient-check] {'PASSED' if not reasons else 'FAILED'}: {len(per)} volumes -> {record}"
               + ("" if not reasons else f" | {reasons[:3]}"))
    return 0 if not reasons else 1


def code_files():
    off = _OFFICIAL.get("mod")
    return [ASTRA_DIR / "infer.py", ASTRA_DIR / "astra_lib.py", Path(__file__), Path(orient.__file__),
            Path(C.__file__), Path(Z.__file__), Path(SF.__file__)] + ([Path(off.__file__)] if off else [])


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--pick", choices=("smoke", "dryrun"), default=None)
    pre.add_argument("--orient-check", default=None)
    pre.add_argument("--no-zfix", action="store_true")
    pre.add_argument("--save-input", default=None)
    own, rest = pre.parse_known_args(argv)
    bad = [x for x in rest if x.split("=", 1)[0] in FIXED_FLAGS]
    if bad:
        raise SystemExit(f"[astra-zfix] {bad}: recipe flags are fixed to the stored row's values")
    peek = argparse.ArgumentParser(add_help=False)
    for f in ("--cohort", "--out-dir", "--volumes", "--shard", "--limit"):
        peek.add_argument(f, default=None)
    peek.add_argument("--dry-run", action="store_true")
    pk, _ = peek.parse_known_args(rest)
    if pk.cohort not in (None, COHORT):
        raise SystemExit("[astra-zfix] in-house runner: --cohort inhouse only (CT-RATE: astra/infer.py)")
    if pk.cohort is None:
        rest += ["--cohort", COHORT]
    picked = None
    if own.pick:
        if pk.volumes or pk.shard or pk.limit:
            raise SystemExit("[astra-zfix] --pick cannot be combined with --volumes / --shard / --limit")
        picked = C.pick(own.pick)
        rest.append("--volumes=" + ",".join(picked))
    if own.no_zfix and not (pk.dry_run or own.orient_check):
        raise SystemExit("[astra-zfix] --no-zfix is the uncorrected positive control: --dry-run / tests only")
    Z.check_save_dir(own.save_input)
    install(zfix=not own.no_zfix)
    STATE["save"] = own.save_input
    sys.argv = [str(ASTRA_DIR / "infer.py")] + rest
    args = A.parse_args()                       # astra/infer.py's own CLI: its defaults are the stored recipe
    RECIPE.update(max_new_tokens=args.max_new_tokens, min_new_tokens=args.min_new_tokens, dtype=args.dtype)
    if own.orient_check:
        return orient_check(args, own.orient_check, picked)
    t = orient._table()
    ctrate.log(f"[astra-zfix] route={'zfix' if STATE['zfix'] else 'UNCORRECTED (control)'} | zfix {orient.TABLE} sha "
               f"{C.sha256_file(orient.TABLE, 16)} ({sum(t.values())}/{len(t)} flip_z=1) | picked={picked} | "
               f"recipe {RECIPE}")
    recorded = not (args.dry_run or args.volumes or args.limit)
    if not args.dry_run:
        Z.refuse_stored_out(ARM, args.out_dir)
        out = Path(args.out_dir)
        info = Z.base_info(ARM, argv, code_files(), picked)
        info.update(args={k: v for k, v in vars(args).items()}, recipe=dict(RECIPE), env=L.env_report())
        rc = Z.guard_and_record(ARM, out, ctrate.part_tag(args.shard, args.limit, args.volumes), info, ctrate.log,
                                own_vols=cohort.volumes(COHORT, args))
        if rc:
            return rc
    FAILS.clear()
    rc = A.main()                               # infer.py: 0 all done, 3 some volumes failed, 1 aborted
    if args.dry_run:
        return rc
    if rc == 1:
        return 2                                # 5 consecutive failures (or setup abort): infrastructure, fails the shard
    if rc not in (0, 3):
        return rc
    if not recorded:                            # smoke / ad-hoc lists stay strict
        return 0 if rc == 0 else 1
    return Z.record_failures(ARM, Path(args.out_dir), args.shard, FAILS, ctrate.log)


if __name__ == "__main__":
    sys.exit(main())
