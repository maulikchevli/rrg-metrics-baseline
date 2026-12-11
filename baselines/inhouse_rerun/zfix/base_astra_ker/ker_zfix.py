#!/usr/bin/env python
"""Ker-VLJEPA-3B (224 px) on the in-house test cohort with the orientation fix -> registry stem ker_vljepa_3b_zfix
(replaces the stored row ker_vljepa_3b_size224).

Recipe = the stored in-house row (rerun_fix/run_all.sh ARMS=jepa_inhouse, jmri(): source ker_vljepa_3b/env.sh; KER_SIZE=224
ker_vljepa_3b/infer_inhouse.py --shard i/n --out-dir ...): ker_vljepa_3b/infer.py unchanged with infer_size.apply() (every
slice clipped [-997, 888] HU, z-scored, nearest-resized to 224 x 224, slice i = vol[:, :, i] of the L,P,S volume),
Guided-Chest-CT-LeJEPA ViT-L CLS per slice (TF32), the official KerVLJEPA.generate defaults (T 0.6, top-p 0.9, rep 1.1,
no-repeat 4-gram, 384 tokens) seeded per volume with 20261010 + crc32(VolumeName), the bf16 slice-count fix. Volume list,
NIfTI paths and arm name as infer_inhouse.py (cohort manifest; arm field 'ker_vljepa_3b_size224').

The single change: infer_inhouse.py reorients every volume to L,P,S from its RAW header (2,449 L,P,I headers whose pixels
already run inferior -> superior were turned upside down). Here nib.load is patched exactly as there (a wrapper around
the saved original nib.load, which never calls orient.load: no recursion), but get_fdata() reorients to L,P,S from the
header of inhouse_rerun/orient.load(path, VolumeName), i.e. the zfix-corrected affine (column 3 negated when
flip_z=1). orient.load's internal nib.load call gets the wrapper, whose header / affine / dataobj are the raw image's.
For CT-RATE-like correct headers (flip_z=0, L,P,S) it is a no-op as before; odd codes go through the corrected affine.
The wrapper also records flip_z / header / used axcodes, and the patched infer.preprocess the model-input signature
(sha256 of the (S, 1, 224, 224) slice tensor); the patched ReportWriter writes them, route=zfix, ker_size and peak VRAM
into every raw.jsonl record; the patched ctrate.log notes infer.py's 'FAILED <volume>' lines (failure record).

Extra flags (everything else is infer.py's CLI; recipe flags --seed / --strict-fp32 / --slice-batch / --cpu-check are
refused, KER_SIZE must be unset or 224):
  --pick smoke|dryrun        volumes from manifest + zfix table (zb_check.py pick -> inhouse_rerun/pick.py)
  --orient-check JSON        CPU, no model: per selected volume the slice tensor through the zfix loader and through
                             the uncorrected header-only loader (= the stored infer_inhouse.py route); flip_z=1 must give
                             exactly the slice-reversed tensor, flip_z=0 the identical one (exit 1 otherwise)
  --no-zfix                  positive control (dry-run / orient-check only): reorient from the raw header
  --save-input DIR           tests: save each model-input slice tensor as <accnr>.npy
Generation guards, exit codes and env as astra_zfix.py (0 done / tolerated, 1 volumes failed not yet tolerated, 2 = 5
consecutive failures, 3 stale out dir). Env: KER_DIR / LEJEPA_DIR / LLM_DIR (ker_vljepa_3b/env.sh),
INHOUSE_ZFIX_TABLE, ZFIX_BASE_MANIFEST (tests only).

    python ker_zfix.py --shard i/n --out-dir runs/external_baselines/inhouse/ker_vljepa_3b_zfix   (env: ker_vljepa_3b/env.sh)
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
KER_DIR_CODE = EB / "ker_vljepa_3b"
if os.environ.get("KER_SIZE", "224") != "224":
    raise SystemExit(f"[ker-zfix] KER_SIZE={os.environ['KER_SIZE']}: the stored row is the 224 px recipe")
os.environ["KER_SIZE"] = "224"                          # infer_size reads it at import
sys.path.insert(0, str(KER_DIR_CODE))
import infer as I  # noqa: E402  (ker_vljepa_3b/infer.py, unchanged; puts baselines/ on sys.path)
import infer_size  # noqa: E402
from common import cohort, ctrate  # noqa: E402
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.zfix.base_astra_ker import zb_check as C  # noqa: E402
from inhouse_rerun.zfix.base_astra_ker import zb_common as Z  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from nibabel import orientations as O  # noqa: E402

if Path(I.__file__).resolve() != (KER_DIR_CODE / "infer.py").resolve():
    raise SystemExit(f"imported {I.__file__}, expected {KER_DIR_CODE / 'infer.py'}")

ARM = "ker"
COHORT = C.COHORT
SIZE = 224
SLICE_AXIS = 0                     # model input (S, 1, 224, 224): slice 0 = most inferior (CT-RATE raw order)
LPS = O.axcodes2ornt(("L", "P", "S"))
FIXED_FLAGS = ("--seed", "--strict-fp32", "--slice-batch", "--cpu-check")
ORIENT, SIG, FAILS = {}, {}, {}
STATE = {"zfix": True, "save": None, "current": None}
_load = nib.load                   # the original loader (the patch below never calls orient.load)
_ORIG = {"ReportWriter": ctrate.ReportWriter, "log": ctrate.log}
_FAIL_RE = re.compile(r"\] FAILED (\S+): (.*)")


class ZfixReoriented:
    """nib.load(...) result whose get_fdata() is in the CT-RATE voxel order (L,P,S), reoriented from the header of
    orient.load(path, VolumeName) (zfix-corrected affine). Every other attribute is the raw image's."""

    def __init__(self, img, path):
        self.img, self.path, self.name = img, str(path), Z.volume_of_path(path)

    def __getattr__(self, k):                    # header / affine / dataobj / shape of the raw image (orient.load uses them)
        if k == "img" or k.startswith("__"):
            raise AttributeError(k)
        return getattr(self.img, k)

    def get_fdata(self, *a, **kw):
        v = self.name
        if STATE["zfix"]:
            aff = np.asarray(orient.load(self.path, v).affine)   # the corrected header (orient.load -> nib.load = this
            flip = orient.flip_z(v)                               # patch -> the original loader: no recursion)
        else:                                                     # positive control: the stored infer_inhouse.py route
            aff, flip = np.asarray(self.img.affine), False
        ORIENT[v] = Z.orient_fields(v, self.img.affine, aff, flip)
        STATE["current"] = v
        if flip or ORIENT[v]["axcodes_used"] != "LPS":
            ctrate.log(f"reorient {v}: header {ORIENT[v]['axcodes_header']}, flip_z={int(flip)} -> voxel order "
                       f"{ORIENT[v]['axcodes_used']} -> LPS")
        return O.apply_orientation(self.img.get_fdata(*a, **kw), O.ornt_transform(O.io_orientation(aff), LPS))


def _patched_load(p, *a, **kw):
    return ZfixReoriented(_load(p, *a, **kw), p)


class OrientRecordingWriter(_ORIG["ReportWriter"]):
    def write(self, volume_name, report, raw=None, **extra):
        extra.update(ORIENT.pop(volume_name, {}))
        extra.update(SIG.pop(volume_name, {}))
        extra["ker_size"] = SIZE
        extra["route"] = C.ROUTE if STATE["zfix"] else "uncorrected"
        extra.update(Z.peak_fields())
        return super().write(volume_name, report, raw=raw, **extra)


def log_noting_failures(msg):
    m = _FAIL_RE.search(str(msg).split("\n", 1)[0])
    if m:
        FAILS[m.group(1)] = m.group(2)
    return _ORIG["log"](msg)


def install(zfix=True):
    if not getattr(install, "done", False):
        infer_size.apply()                                       # I.preprocess = 224 px resize, I.ARM = ..._size224
        _ORIG["preprocess"] = I.preprocess
        install.done = True

        def preprocess_signed(vol):
            x = _ORIG["preprocess"](vol)
            v = STATE["current"]
            SIG[v] = {"input_sha16": Z.sha16(x), "input_shape": [int(s) for s in x.shape]}
            if STATE["save"]:
                np.save(Path(STATE["save"]) / f"{orient.accnr_of(v)}.npy", x.numpy())
            return x

        I.preprocess = preprocess_signed
    nib.load = _patched_load
    STATE["zfix"] = bool(zfix)
    ctrate.resolve_volumes = lambda args: cohort.volumes(COHORT, args)
    ctrate.volume_path = lambda v: cohort.path(COHORT, v)
    ctrate.results_dir = lambda arm: cohort.results_dir(COHORT, arm)    # never used: --out-dir is required
    ctrate.ReportWriter = OrientRecordingWriter
    ctrate.log = log_noting_failures


def model_input(v):
    """The exact infer.main input path: nib.load(path).get_fdata() -> float32 -> I.preprocess."""
    vol = np.asarray(nib.load(str(ctrate.volume_path(v))).get_fdata(), dtype=np.float32)
    return I.preprocess(vol)


def orient_check(args, record, picked):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 8))
    t = orient._table()
    vols = cohort.volumes(COHORT, args)
    per, reasons = [], []
    for v in vols:
        try:
            STATE["zfix"] = True
            z = model_input(v)
            zs, of = SIG.pop(v), ORIENT.pop(v)
            STATE["zfix"] = False
            c = model_input(v)
            cs = SIG.pop(v)
            ORIENT.pop(v, None)
        except Exception as e:  # noqa: BLE001
            reasons.append(f"{v}: {type(e).__name__}: {e}")
            per.append({"volume": v, "ok": False, "error": f"{type(e).__name__}: {e}"})
            continue
        finally:
            STATE["zfix"] = True
        flip = bool(t[orient.accnr_of(v)])
        rel = Z.relation(z, c, SLICE_AXIS)
        want = "z-reversed" if flip else "identical"
        ok = rel == want and of["flip_z"] == int(flip)
        if not ok:
            reasons.append(f"{v}: flip_z={int(flip)} expected {want}, got {rel}")
        per.append({"volume": v, **of, "zfix_sha16": zs["input_sha16"], "uncorrected_sha16": cs["input_sha16"],
                    "shape": zs["input_shape"], "relation": rel, "expected": want, "ok": ok})
        ctrate.log(f"[ker-zfix orient-check] {v}: header {of['axcodes_header']} flip_z={of['flip_z']} used "
                   f"{of['axcodes_used']} -> zfix vs stored route: {rel} ({'ok' if ok else 'WRONG'})")
    flips = [d.get("flip_z") for d in per if "flip_z" in d]
    if not (1 in flips and 0 in flips):
        reasons.append("the checked volumes do not cover both flip_z=1 and flip_z=0")
    rec = {"arm": ARM, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": not reasons, "reasons": reasons,
           "volumes": vols, "picked": picked, "zfix_table": str(orient.TABLE),
           "zfix_sha256": C.sha256_file(orient.TABLE), "slice_axis": SLICE_AXIS, "ker_size": SIZE, "per_volume": per,
           "code_sha256_16": {Path(f).name: C.sha256_file(f, 16) for f in code_files()}}
    Z.write_orient_record(record, rec)
    ctrate.log(f"[ker-zfix orient-check] {'PASSED' if not reasons else 'FAILED'}: {len(per)} volumes -> {record}"
               + ("" if not reasons else f" | {reasons[:3]}"))
    return 0 if not reasons else 1


def code_files():
    return [KER_DIR_CODE / "infer.py", KER_DIR_CODE / "infer_size.py", Path(__file__), Path(orient.__file__),
            Path(C.__file__), Path(Z.__file__), Path(SF.__file__), Path(os.environ["KER_DIR"]) / "model.py"]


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
        raise SystemExit(f"[ker-zfix] {bad}: recipe flags are fixed to the stored row's values")
    peek = argparse.ArgumentParser(add_help=False)
    for f in ("--out-dir", "--volumes", "--shard", "--limit"):
        peek.add_argument(f, default=None)
    peek.add_argument("--dry-run", action="store_true")
    pk, _ = peek.parse_known_args(rest)
    picked = None
    if own.pick:
        if pk.volumes or pk.shard or pk.limit:
            raise SystemExit("[ker-zfix] --pick cannot be combined with --volumes / --shard / --limit")
        picked = C.pick(own.pick)
        rest.append("--volumes=" + ",".join(picked))
        pk.volumes = ",".join(picked)
    if own.no_zfix and not (pk.dry_run or own.orient_check):
        raise SystemExit("[ker-zfix] --no-zfix is the uncorrected positive control: --dry-run / tests only")
    Z.check_save_dir(own.save_input)
    install(zfix=not own.no_zfix)
    STATE["save"] = own.save_input
    if own.orient_check:
        sel = argparse.Namespace(volumes=pk.volumes, shard=pk.shard, limit=pk.limit)
        return orient_check(sel, own.orient_check, picked)
    t = orient._table()
    ctrate.log(f"[ker-zfix] route={'zfix' if STATE['zfix'] else 'UNCORRECTED (control)'} | zfix {orient.TABLE} sha "
               f"{C.sha256_file(orient.TABLE, 16)} ({sum(t.values())}/{len(t)} flip_z=1) | picked={picked} | "
               f"KER_SIZE={SIZE} arm={I.ARM}")
    recorded = not (pk.dry_run or pk.volumes or pk.limit)
    if not pk.dry_run:
        Z.refuse_stored_out(ARM, pk.out_dir)
        out = Path(pk.out_dir)
        info = Z.base_info(ARM, argv, code_files(), picked)
        import torch
        import transformers
        info.update(recipe={"seed_base": 20261010, "decoding": dict(I.GEN), "ker_size": SIZE, "arm": I.ARM,
                            "encoder": "tf32"},
                    env={"torch": torch.__version__, "transformers": transformers.__version__,
                         "nibabel": nib.__version__, "ker_dir": os.environ.get("KER_DIR"),
                         "lejepa_dir": os.environ.get("LEJEPA_DIR"), "llm_dir": os.environ.get("LLM_DIR")})
        own = cohort.volumes(COHORT, argparse.Namespace(volumes=pk.volumes, shard=pk.shard, limit=pk.limit))
        rc = Z.guard_and_record(ARM, out, ctrate.part_tag(pk.shard, pk.limit, pk.volumes), info, ctrate.log,
                                own_vols=own)
        if rc:
            return rc
    FAILS.clear()
    sys.argv = [str(KER_DIR_CODE / "infer.py")] + rest
    rc = I.main()                               # infer.py: 0 all done, 1 some volumes failed, 2 = 5 consecutive failures
    if pk.dry_run or rc not in (0, 1):
        return rc
    if not recorded:
        return rc
    return Z.record_failures(ARM, Path(pk.out_dir), pk.shard, FAILS, ctrate.log)


if __name__ == "__main__":
    sys.exit(main())
