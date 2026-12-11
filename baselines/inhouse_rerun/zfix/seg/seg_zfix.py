"""zfix_seg driver: effusion + LUNA16 nodule masks for all 2,953 in-house test scans on orientation-corrected input.

    python seg_zfix.py plan   [--check]                          manifest (mask_dir -> paths.lung_mask_dir), patched sources
    python seg_zfix.py smoke  --kind eff|nod [--check]           GPU: pick.smoke_volumes() -> smoke dirs, gate record
    python seg_zfix.py shard  --kind eff|nod --shard i/n [--check|--status]   GPU: one shard (rows[i::n] of the manifest)
    python seg_zfix.py sanity [--check] [--workers 16]           CPU gate zfix_seg.sanity (sanity_metrics.py)
    python seg_zfix.py status                                    one line per stage
    python seg_zfix.py calibrate [--n 200] [--workers 8]         sanity metrics on public CT-RATE val -> calibration_ctrate.json

Jobs run it with the original runners' interpreter (recipe.VPY, .venv_unified: nibabel, torch); --check / --status also
run under the launcher's plain python3 (numpy only) and exit 1 quietly where the derived tree is unreadable.
Text outputs (manifest, shard / smoke / sanity records, provenance, failure records) go to $ZFIX_SEG_WORK (default
runs/external_baselines/inhouse_rerun/zfix_seg); masks only to paths.ROOT (cfg["derived"]/zfix_seg).

Shard rules (as MedGemma / ClinFusion, inhouse_rerun/shard_failures.py): before the runner starts, partial or stale
outputs of the shard's volumes (a file missing, header grid not the corrected grid, JSON unreadable) are removed; the
runner (run_<kind>_zfix.py, --skip-existing) runs; every volume it wrote is fully validated (grids.validate: corrected
grid, dtype, label values, JSON recipe knobs) and removed if invalid; failed volumes get one more runner pass right
away; the failure record parts/<i>of<n>.failed.tsv counts attempts (CUDA OOM never counts). Done = the shard record says
ok under the current orientation table / manifest / runner pins AND every shard volume has all its files or is a
recorded failure (<= max(1, 1%) of the shard). A runner exit != 0 (model load, CUDA, vol-1 gate, recipe guard) is an
infrastructure failure: no failure records, the job fails and the launcher retries it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    _here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]
    sys.path.append(str(next(p for p in _here.parents if (p / "inhouse_rerun" / "jobspec.py").is_file())))
    __package__ = "inhouse_rerun.zfix.seg"       # noqa: A001
    import inhouse_rerun.zfix.seg  # noqa: E402,F401

from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402

from . import grids  # noqa: E402
from . import paths as ZP  # noqa: E402
from . import recipe  # noqa: E402

SEG = Path(__file__).resolve().parent
EB = next(p for p in SEG.parents if (p / "inhouse_rerun" / "jobspec.py").is_file())
REPO = EB.parent
WORK = Path(os.environ.get("ZFIX_SEG_WORK", REPO / "runs/external_baselines/inhouse_rerun/zfix_seg"))
SRC_MANIFEST = Path(os.environ.get("ZFIX_SEG_SRC_MANIFEST", recipe.SRC_MANIFEST))
N_COHORT = int(os.environ.get("ZFIX_SEG_N", "2953"))
VPY = os.environ.get("ZFIX_SEG_PY", recipe.VPY)
RUNNER = {"eff": SEG / "run_effusion_zfix.py", "nod": SEG / "run_nodule_zfix.py"}
KINDS = ("eff", "nod")
COVERAGE_TOL = 0.005                  # sanity: <= max(1, 0.5%) of the cohort may lack masks (recorded failures)
CALIB = SEG / "calibration_ctrate.json"
# smoke: flip_z=0 volumes must reproduce the old masks (same input, same recipe; GPU kernels may differ slightly)
SMOKE_EFF_DICE, SMOKE_EFF_MINVOX = 0.90, 200
SMOKE_NOD_DICE, SMOKE_NOD_MINVOX = 0.70, 50


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def zsha():
    return sha256_file(orient.TABLE)


def manifest_path():
    return WORK / "manifest.csv"


def meta_path():
    return WORK / "manifest.meta.json"


def read_rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def shard_rows(rows, i, n):
    return rows[i::n]                 # the runners' own partition (run_*_fast.py: rows[i::n])


def _shard(s):
    i, n = (int(x) for x in s.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"bad --shard {s}")
    return i, n


def kdir(kind):
    return WORK / kind


def shard_tag(i, n):
    return f"{i}of{n}"


def shard_record(kind, i, n):
    return kdir(kind) / f"shard_{shard_tag(i, n)}.json"


def fingerprints():
    return {"zfix_sha256": zsha(), "manifest_sha256": sha256_file(manifest_path()) if manifest_path().is_file() else "",
            "orig_sha256": dict(recipe.ORIG_SHA256)}


def header_codes():
    """accnr -> NIfTI header code from vista_content_table.tsv next to the orientation table ('' if unknown)."""
    try:
        with open(orient.TABLE.with_name("vista_content_table.tsv"), newline="", encoding="utf-8") as f:
            return {r["accnr"]: (r.get("header") or "").strip() for r in csv.DictReader(f, delimiter="\t")}
    except (OSError, KeyError):
        return {}


# ======================================================================================================== plan
def cmd_plan(a):
    m = read_json(meta_path())
    fresh = bool(m) and m.get("zfix_sha256") == zsha() and m.get("orig_sha256") == recipe.ORIG_SHA256 \
        and m.get("lung_masks_root") == str(ZP.LUNG_MASKS) and manifest_path().is_file() \
        and m.get("manifest_sha256") == sha256_file(manifest_path()) and m.get("n") == N_COHORT
    if a.check:
        return 0 if fresh else 1
    from . import patchrun
    src = read_rows(SRC_MANIFEST)
    names = [r["VolumeName"] for r in src]
    if len(set(names)) != len(names) or len(names) != N_COHORT:
        raise SystemExit(f"[zfix_seg] {SRC_MANIFEST}: {len(set(names))} unique of {len(names)} rows, expected {N_COHORT}")
    missing = []
    flips = Counter()
    for v in names:
        try:
            flips[int(orient.flip_z(v))] += 1
        except KeyError:
            missing.append(v)
    if missing:
        raise SystemExit(f"[zfix_seg] {len(missing)} manifest volumes not in {orient.TABLE} (e.g. {missing[:3]})")
    rows = [dict(r, mask_dir=str(ZP.lung_mask_dir(r["VolumeName"]))) for r in src]
    cols = list(src[0].keys())
    tmp = manifest_path().with_name(f".manifest.csv.tmp{os.getpid()}")
    manifest_path().parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, manifest_path())
    pd = WORK / "patched"
    pshas = {}
    for k in KINDS:
        s = patchrun.patched_source(k)                   # refuses a changed runner / a missing patch anchor
        atomic_write(pd / f"{k}.py", s)
        atomic_write(pd / f"{k}.diff", patchrun.diff(k))
        pshas[k] = hashlib.sha256(s.encode()).hexdigest()
    meta = {"zfix_table": str(orient.TABLE), "zfix_sha256": zsha(), "src_manifest": str(SRC_MANIFEST),
            "src_manifest_sha256": sha256_file(SRC_MANIFEST), "manifest_sha256": sha256_file(manifest_path()),
            "n": len(rows), "flip_z": {str(k): v for k, v in sorted(flips.items())},
            "lung_masks_root": str(ZP.LUNG_MASKS), "orig": recipe.ORIG, "orig_sha256": dict(recipe.ORIG_SHA256),
            "patched_sha256": pshas, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write(meta_path(), json.dumps(meta, indent=1) + "\n")
    log(f"wrote {manifest_path()}: {len(rows)} volumes (flip_z=1: {flips[1]}, flip_z=0: {flips[0]}), masks -> "
        f"{ZP.LUNG_MASKS}; patched runners + diffs -> {pd}")
    return 0


def require_plan():
    if cmd_plan(argparse.Namespace(check=True)) != 0:
        raise SystemExit(f"[zfix_seg] {manifest_path()} missing or stale (orientation table / runner pins changed): "
                         f"run `seg_zfix.py plan`")
    return read_rows(manifest_path())


# ======================================================================================================== runner
def gpu_arg():
    g = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if g.isdigit():
        return g
    if os.environ.get("ZFIX_SEG_TEST"):
        return "0"
    raise SystemExit(f"[zfix_seg] need exactly one GPU in CUDA_VISIBLE_DEVICES (got {g!r}); the launcher sets it")


def run_runner(kind, manifest, extra, tag, signature="basic", prov=None, outdir=None):
    """One run of the patched runner (subprocess, stdout to this job's log). -> (rc, failures dict, run record)."""
    outdir = Path(outdir or (kdir(kind) / "runs"))
    fails_p, rec_p = outdir / f"{tag}.failures.json", outdir / f"{tag}.runrec.json"
    for p in (fails_p, rec_p):
        p.unlink(missing_ok=True)
    env = dict(os.environ)
    for k, v in recipe.RECIPE_ENV.items():
        env.setdefault(k, v)
    env.update(ZFIX_SEG_FAILURES=str(fails_p), ZFIX_SEG_RUNREC=str(rec_p), ZFIX_SEG_SIGNATURE=signature,
               ZFIX_SEG_PROV=str(prov or (kdir(kind) / "prov" / f"{tag}.tsv")), INHOUSE_ZFIX_TABLE=str(orient.TABLE))
    env.pop("PYTHONPATH", None)
    cmd = [VPY, str(RUNNER[kind]), "--manifest", str(manifest), "--gpu", gpu_arg()] + list(extra) + recipe.ARGS[kind]
    log(f"runner: {' '.join(cmd)}  (cwd {recipe.MB})")
    t0 = time.time()
    rc = subprocess.run(cmd, env=env, cwd=recipe.MB).returncode
    log(f"runner exit {rc} after {(time.time() - t0) / 60:.1f} min")
    return rc, (read_json(fails_p) or {}), (read_json(rec_p) or {})


# ======================================================================================================== shard
def shard_state(kind, rows, i, n):
    vols = shard_rows(rows, i, n)
    done = [r["VolumeName"] for r in vols if grids.complete(kind, r["mask_dir"])]
    return vols, done


def cmd_shard(a):
    kind = a.kind
    i, n = _shard(a.shard)
    tag = shard_tag(i, n)
    if a.status:
        try:
            rows = read_rows(manifest_path()) if manifest_path().is_file() else \
                [dict(r, mask_dir=str(ZP.lung_mask_dir(r["VolumeName"]))) for r in read_rows(SRC_MANIFEST)]
            vols, done = shard_state(kind, rows, i, n)
            print(f"{len(done)}/{len(vols)}")
        except OSError:
            print("0/0")
        return 0
    if a.check:
        try:
            if cmd_plan(argparse.Namespace(check=True)) != 0:
                return 1
            rec = read_json(shard_record(kind, i, n)) or {}
            fp = fingerprints()
            if not (rec.get("ok") and all(rec.get(k) == v for k, v in fp.items())):
                return 1
            vols, done = shard_state(kind, read_rows(manifest_path()), i, n)
            # an output changed after the record (replaced / re-made by hand) is not validated: not done
            t_rec = float(rec.get("time_epoch") or 0)
            by = {r["VolumeName"]: r for r in vols}
            if any(os.stat(Path(by[v]["mask_dir"]) / f).st_mtime > t_rec + 2 for v in done for f in grids.files(kind)):
                return 1
            left = [r["VolumeName"] for r in vols if r["VolumeName"] not in set(done)]
            return 0 if SF.tolerated(left, SF.read(kdir(kind), tag), len(vols)) else 1
        except OSError:
            return 1
    rows = require_plan()
    vols = shard_rows(rows, i, n)
    by = {r["VolumeName"]: r for r in vols}
    log(f"{kind} shard {i}/{n}: {len(vols)} volumes; masks -> {ZP.LUNG_MASKS}")
    # 1. partial / stale outputs of this shard go (header-level check; the runner then redoes them)
    n_rm = 0
    for r in vols:
        d = Path(r["mask_dir"])
        if not d.is_dir():
            continue
        have = [f for f in grids.files(kind) if (d / f).is_file()]
        if have and len(have) < len(grids.files(kind)):
            n_rm += grids.remove_outputs(kind, d) > 0
            continue
        if have:
            ok, msg, _ = grids.validate(kind, d, r["VolumeName"], r["nifti_path"], full=False)
            if not ok:
                log(f"stale/invalid {r['VolumeName']}: {msg} -> removed")
                n_rm += grids.remove_outputs(kind, d) > 0
        grids.remove_tmp(kind, d)              # this kind's temp names only (the other kind may be writing here now)
    before = {v for v in by if grids.complete(kind, by[v]["mask_dir"])}
    log(f"{len(before)} volumes already done, {n_rm} partial/stale removed, {len(vols) - len(before)} to run")
    rc, runrec, attempt = 0, {}, 0
    left, ok_tol, fails = [], True, {}
    validated = set(before)
    while True:
        attempt += 1
        todo = [v for v in by if not grids.complete(kind, by[v]["mask_dir"])]
        if not todo and attempt > 1:
            break
        if todo:
            rc, rfails, runrec = run_runner(kind, manifest_path(), ["--shard", f"{i}/{n}", "--skip-existing"],
                                            f"{tag}.a{attempt}")
            if rc != 0:
                atomic_write(shard_record(kind, i, n), json.dumps(dict(
                    fingerprints(), shard=f"{i}/{n}", kind=kind, ok=False, runner_rc=rc,
                    reason="runner exit != 0 (infrastructure: model / CUDA / vol-1 gate / recipe guard)",
                    time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1) + "\n")
                log(f"INFRASTRUCTURE FAILURE: runner exit {rc}; no failure records written")
                return rc if rc not in (0, None) else 1
        else:
            rfails = {}
        fails = {}
        for v, r in by.items():
            d = Path(r["mask_dir"])
            if grids.complete(kind, d):
                if v not in validated:
                    ok, msg, _ = grids.validate(kind, d, v, r["nifti_path"], full=True)
                    if ok:
                        validated.add(v)
                    else:
                        log(f"INVALID output {v}: {msg} -> removed")
                        grids.remove_outputs(kind, d)
                        fails[v] = f"invalid output: {msg}"
            else:
                fails[v] = rfails.get(v, "no output (see job log)")
        done = [v for v in by if grids.complete(kind, by[v]["mask_dir"])]
        left, ok_tol = SF.record(kdir(kind), tag, list(by), done, fails)
        log(f"attempt {attempt}: {len(done)}/{len(by)} done, {len(fails)} failed this run, left {len(left)}, "
            f"tolerated {ok_tol}")
        if not left or ok_tol or attempt >= 2:
            break
    rec = dict(fingerprints(), shard=f"{i}/{n}", kind=kind, mine=len(by), done=len(by) - len(left),
               failed={v: fails.get(v, "") for v in left}, left=left, ok=bool(ok_tol), runner_rc=rc,
               attempts=attempt, gpu_peak_reserved_gib=runrec.get("gpu_peak_reserved_gib"),
               gpu_peak_allocated_gib=runrec.get("gpu_peak_allocated_gib"), time=time.strftime("%Y-%m-%dT%H:%M:%S"),
               time_epoch=time.time())
    atomic_write(shard_record(kind, i, n), json.dumps(rec, indent=1) + "\n")
    log(f"{kind} shard {i}/{n} finished: {rec['done']}/{len(by)}, left {len(left)} -> {'OK' if ok_tol else 'NOT OK'}; "
        f"GPU peak reserved {rec['gpu_peak_reserved_gib']} GiB")
    return 0 if ok_tol else 1


# ======================================================================================================== smoke
def smoke_volumes():
    from inhouse_rerun import pick
    return pick.smoke_volumes(zfix=str(orient.TABLE), manifest=SRC_MANIFEST)


def smoke_record(kind):
    return WORK / "smoke" / f"{kind}.json"


def _dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    return 1.0 if sa + sb == 0 else 2.0 * int((a & b).sum()) / (sa + sb)


def compare_old(kind, vol, new_dir, old_dir, nifti, flip):
    """Old mask (header-based run) vs new one for a smoke volume. -> (hard_ok, details)."""
    import nibabel as nib
    import numpy as np
    out = {"old_dir": str(old_dir)}
    od = Path(old_dir)
    try:
        if not all((od / f).is_file() for f in grids.files(kind)):
            return True, dict(out, note="old masks not present / not readable here: not compared")
    except OSError:
        return True, dict(out, note="old mask dir not readable here: not compared")
    raw = nib.load(str(nifti))
    shp_old, aff_old = grids.expected(kind, raw.shape, raw.affine)       # the old run used the RAW header
    hard = True
    for f in [x for x in grids.files(kind) if x.endswith(".nii.gz")]:
        o, nw = nib.load(str(od / f)), nib.load(str(Path(new_dir) / f))
        g_ok = grids.same_grid(o, shp_old, aff_old)
        out[f"{f}:old_grid_is_raw_header_formula"] = g_ok
        out[f"{f}:same_shape"] = tuple(o.shape) == tuple(nw.shape)
        oa, na = np.asarray(o.dataobj) > 0, np.asarray(nw.dataobj) > 0
        out[f"{f}:old_vox"], out[f"{f}:new_vox"] = int(oa.sum()), int(na.sum())
        hard &= g_ok and out[f"{f}:same_shape"] and o.get_data_dtype() == nw.get_data_dtype()
        if not flip and tuple(o.shape) == tuple(nw.shape):
            d = _dice(oa, na)
            out[f"{f}:dice_old_new"] = round(d, 4)
            thr, mv = (SMOKE_EFF_DICE, SMOKE_EFF_MINVOX) if kind == "eff" else (SMOKE_NOD_DICE, SMOKE_NOD_MINVOX)
            same = d >= thr if max(oa.sum(), na.sum()) >= mv else abs(int(oa.sum()) - int(na.sum())) <= mv
            out[f"{f}:reproduces_old"] = bool(same)
            hard &= same
    if kind == "nod":
        jo = json.loads((od / ZP.NODULE_JSON).read_text())
        jn = json.loads((Path(new_dir) / ZP.NODULE_JSON).read_text())
        knobs = {k: (jo.get(k), jn.get(k)) for k in recipe.JSON_KNOBS}
        out["json_knobs_old_eq_new"] = all(np.asarray(x, dtype=object).tolist() == np.asarray(y, dtype=object).tolist()
                                           for x, y in knobs.values())
        out["n_detections_old_new"] = [jo.get("n_detections"), jn.get("n_detections")]
        hard &= out["json_knobs_old_eq_new"]
        if not flip:
            no, nn = int(jo.get("n_detections") or 0), int(jn.get("n_detections") or 0)
            out["n_detections_close"] = abs(no - nn) <= max(3, int(0.2 * no))
            hard &= out["n_detections_close"]
    return bool(hard), out


def cmd_smoke(a):
    kind = a.kind
    rec_p = smoke_record(kind)
    if a.check:
        try:
            r = read_json(rec_p) or {}
            return 0 if (r.get("passed") and r.get("zfix_sha256") == zsha() and r.get("orig_sha256") == recipe.ORIG_SHA256
                         and r.get("volumes") == smoke_volumes()) else 1
        except (OSError, SystemExit):
            return 1
    import nibabel as nib  # noqa: F401  (fail early outside the runners' venv)
    require_plan()
    vols = smoke_volumes()
    src = {r["VolumeName"]: r for r in read_rows(SRC_MANIFEST)}
    tdir = WORK / "smoke" / kind
    odir = ZP.ROOT / "smoke" / kind
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    rec_p.unlink(missing_ok=True)
    man = tdir / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["VolumeName", "nifti_path", "mask_dir", "has_aorta_gt", "has_effusion_gt"])
        for v in vols:
            d = odir / orient.accnr_of(v)
            if d.exists():
                shutil.rmtree(d)                      # fresh outputs every attempt (never --skip-existing here)
            w.writerow([v, src[v]["nifti_path"], d, src[v].get("has_aorta_gt", ""), src[v].get("has_effusion_gt", "")])
    log(f"{kind} smoke on {vols} -> {odir}")
    rc, rfails, runrec = run_runner(kind, man, [], "smoke", signature="anat", prov=tdir / "prov.tsv", outdir=tdir)
    prov = {}
    if (tdir / "prov.tsv").is_file():
        with open(tdir / "prov.tsv", newline="", encoding="utf-8") as f:
            prov = {r["VolumeName"]: r for r in csv.DictReader(f, delimiter="\t")}
    reasons, per = [], []
    if rc != 0:
        reasons.append(f"runner exit {rc}")
    for v in vols:
        d = odir / orient.accnr_of(v)
        flip = orient.flip_z(v)
        e = {"VolumeName": v, "flip_z": int(flip), "error": rfails.get(v)}
        okv, msg, info = grids.validate(kind, d, v, src[v]["nifti_path"], full=True) if grids.complete(kind, d) \
            else (False, "outputs missing", {})
        e.update(valid=okv, validate=msg, **info)
        p = prov.get(v, {})
        e.update({k: p.get(k) for k in ("header", "corrected", "input_axcodes", "input_shape", "sig_liver", "sig_lungs",
                                       "sig_trachea", "sig_heart", "sig_upper", "sig_lower", "sig_upright",
                                       "sig_lobes_ok", "sig_error")})
        e["prov_flip_z"] = p.get("flip_z")
        checks = {"outputs_valid": okv, "prov_flip_z_matches_table": p.get("flip_z") == str(int(flip)),
                  "model_input_RAS": p.get("input_axcodes") == "RAS",
                  "model_input_upright": p.get("sig_upright") == "1",
                  "header_z_fixed": (not flip) or (bool(p.get("header")) and bool(p.get("corrected"))
                                                  and p["header"][2] != p["corrected"][2])}
        hard_old, old = compare_old(kind, v, d, src[v]["mask_dir"], src[v]["nifti_path"], flip) if okv else (True, {})
        checks["old_masks_consistent"] = hard_old
        e["old"] = old
        e["checks"] = checks
        for k, c in checks.items():
            if not c:
                reasons.append(f"{v}: {k} failed ({e.get('validate') if k == 'outputs_valid' else ''}"
                               f"{e.get('sig_error') or ''})")
        per.append(e)
    passed = not reasons
    rec = {"passed": passed, "reasons": reasons or ["all smoke checks passed"], "kind": kind, "volumes": vols,
           "zfix_sha256": zsha(), "orig_sha256": dict(recipe.ORIG_SHA256), "runner_rc": rc,
           "gpu_peak_reserved_gib": runrec.get("gpu_peak_reserved_gib"),
           "gpu_peak_allocated_gib": runrec.get("gpu_peak_allocated_gib"), "per_volume": per,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write(rec_p, json.dumps(rec, indent=1, default=str) + "\n")
    for e in per:
        log(f"  {e['VolumeName']:24s} flip_z={e['flip_z']} {e.get('header')}->{e.get('corrected')} input "
            f"{e.get('input_axcodes')} liver {e.get('sig_liver')} lungs {e.get('sig_lungs')} upright "
            f"{e.get('sig_upright')} valid {e['valid']} old {e['checks']['old_masks_consistent']}")
    log(f"zfix_seg {kind} smoke {'PASSED' if passed else 'FAILED'}: {'; '.join(rec['reasons'])[:600]}; GPU peak "
        f"reserved {rec['gpu_peak_reserved_gib']} GiB -> {rec_p}")
    return 0 if passed else 1


# ======================================================================================================== sanity
def _sanity_one(r):
    import nibabel as nib
    from inhouse_rerun import vista_labels as VL
    from . import sanity_metrics as SM
    v = r["VolumeName"]
    out = {"VolumeName": v, "accnr": orient.accnr_of(v)}
    try:
        out["flip_z"] = int(orient.flip_z(v))
        d = Path(r["mask_dir"])
        if not all(grids.complete(k, d) for k in KINDS):
            out["status"] = "missing"
            out["missing_files"] = ",".join(f for f in ZP.LUNG_MASK_FILES if not (d / f).is_file())
            return out
        ref = orient.load(r["nifti_path"], v)
        for k in KINDS:
            ok, msg, _ = grids.validate(k, d, v, r["nifti_path"], full=False, ref=ref)
            if not ok:
                out["status"], out["error"] = "grid", f"{k}: {msg}"
                return out
        lab = VL.load_checked(v, ref)
        out["label_source"] = VL.source(v)
        out.update(SM.volume_metrics(lab, nib.load(str(d / ZP.NODULE_MASK)),
                                     nib.load(str(d / ZP.EFFUSION_FILES[0])), nib.load(str(d / ZP.EFFUSION_FILES[1]))))
        bad = [k for k in ("ple_values_ok", "peri_values_ok") if out.get(k) == 0]
        out["status"] = "values" if bad else "ok"
    except Exception as e:  # noqa: BLE001
        out["status"], out["error"] = "error", f"{type(e).__name__}: {str(e)[:200]}"
    return out


def shard_fingerprint():
    h = hashlib.sha256()
    for k in KINDS:
        for p in sorted(kdir(k).glob("shard_*.json")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def cmd_sanity(a):
    out_json, out_tsv = WORK / "sanity.json", WORK / "sanity.tsv"
    if a.check:
        try:
            s = read_json(out_json) or {}
            return 0 if (s.get("passed") and s.get("zfix_sha256") == zsha()
                         and s.get("manifest_sha256") == sha256_file(manifest_path())
                         and s.get("shard_fingerprint") == shard_fingerprint()) else 1
        except OSError:
            return 1
    import numpy as np
    from . import sanity_metrics as SM
    rows = require_plan()
    hdr = header_codes()
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(_sanity_one, rows, chunksize=4)
    for r in res:
        r["header_nifti"] = hdr.get(r["accnr"], "")
    keys = []
    for r in res:
        keys += [k for k in r if k not in keys]
    tmp = out_tsv.with_name(f".{out_tsv.name}.tmp{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    os.replace(tmp, out_tsv)
    st = Counter(r["status"] for r in res)
    good = [r for r in res if r["status"] == "ok"]
    allowed = max(1, int(COVERAGE_TOL * len(rows)))
    n_missing = st.get("missing", 0)
    groups = {f"flip_z={g}": SM.summarize([r for r in good if r.get("flip_z") == g]) for g in (0, 1)}
    by_hf = {}
    for r in good:
        by_hf.setdefault(f"{r['header_nifti'] or '?'}/flip_z={r['flip_z']}", []).append(r)
    by_hf = {k: SM.summarize(v) for k, v in sorted(by_hf.items())}
    crit, info = SM.criteria(groups)
    crit[f"missing<={allowed}"] = {"value": n_missing, "threshold": allowed, "op": "<=", "pass": n_missing <= allowed,
                                   "margin": allowed - n_missing}
    nbad = sum(st.get(k, 0) for k in ("grid", "values", "error"))
    crit["grid_values_errors==0"] = {"value": nbad, "threshold": 0, "op": "<=", "pass": nbad == 0, "margin": -nbad}
    passed = all(c["pass"] for c in crit.values())
    reasons = [f"{'ok' if c['pass'] else 'FAIL'} {k}: {c['value']} (margin {c['margin']})" for k, c in crit.items()]
    recs = {}
    for k in KINDS:
        recs.update({v: f"{k}: {e} [{n} failed runs]" for v, (n, e) in SF.read(kdir(k)).items()})
    missing = {r["VolumeName"]: recs.get(r["VolumeName"], r.get("missing_files", "")) for r in res
               if r["status"] == "missing"}
    with open(WORK / "missing.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["VolumeName", "reason"])
        w.writerows(sorted(missing.items()))
    s = {"passed": passed, "reasons": reasons + [f"info {x}" for x in info], "criteria": crit, "status_counts": dict(st),
         "by_flip_z": groups, "by_header_flip": by_hf, "missing": missing,
         "problems": {r["VolumeName"]: f"{r['status']}: {r.get('error', '')}" for r in res
                      if r["status"] in ("grid", "values", "error")},
         "liver_below_lungs_by_flip": {g: groups[g].get("liver_below_lungs") for g in groups},
         "reference_old_masks": "audit 2026-11-22 (token level, lesion v3 sidecar): nodule in-lung 0.645 (L,P,I) vs "
                                "0.748 (L,P,S); not the same metric as nod_in_lung here",
         "calibration": str(CALIB), "thresholds": SM.CRIT, "zfix_sha256": zsha(),
         "manifest_sha256": sha256_file(manifest_path()), "shard_fingerprint": shard_fingerprint(),
         "n": len(rows), "seconds": round(time.time() - t0), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write(out_json, json.dumps(s, indent=1, default=str) + "\n")
    for line in s["reasons"]:
        log(line)
    for g, sm in groups.items():
        log(f"  {g}: n={sm['n']} nodule in-lung {sm['nod_in_lung_pooled']} (z-flipped {sm['nod_in_lung_zflip_pooled']}); "
            f"pleural near-lung {sm['ple_near_lung_median']} (z-flipped {sm['ple_near_lung_zflip_median']}), height "
            f"{sm['ple_rel_height_median']} (n={sm['n_pleural_ge_min']}); pericardial near-heart "
            f"{sm['peri_near_heart_median']} (n={sm['n_pericardial_ge_min']})")
    log(f"zfix_seg sanity {'PASSED' if passed else 'FAILED'}: "
        + "; ".join(r for r in reasons if r.startswith("FAIL"))[:500] + f" -> {out_json}")
    return 0 if passed else 1


# ======================================================================================================== calibrate
def _calib_one(t):
    import nibabel as nib
    from . import sanity_metrics as SM
    vol, mdir, lab = t
    try:
        d = Path(mdir)
        r = SM.volume_metrics(nib.load(lab), nib.load(str(d / "luna_nodules.nii.gz")),
                              nib.load(str(d / "pleural_effusion.nii.gz")), nib.load(str(d / "pericardial_effusion.nii.gz")))
        r["VolumeName"] = vol
        return r
    except Exception as e:  # noqa: BLE001
        return {"VolumeName": vol, "error": f"{type(e).__name__}: {e}"}


def cmd_calibrate(a):
    """Public CT-RATE val: LUNA16 masks from the same runner + knobs (luna_nodules.nii.gz), TS Dataset315 effusions
    (TotalSegmentator CLI, native grid) and the VISTA labels -> the same metrics, for the gate thresholds."""
    import random
    from multiprocessing import Pool
    import numpy as np
    from . import sanity_metrics as SM
    mroot, lroot = Path("/workspace/data/ct_rate/masks/ct_rate_val"), Path("/workspace/data/ct_rate/vista_multilabels/ct_rate_val")
    vols = sorted(p.name for p in mroot.iterdir() if (p / "luna_nodules.nii.gz").is_file()
                  and (p / "pleural_effusion.nii.gz").is_file() and (lroot / p.name / f"{p.name}_trans.nii.gz").is_file())
    random.Random(0).shuffle(vols)
    vols = sorted(vols[:a.n])
    items = [(v, str(mroot / v), str(lroot / v / f"{v}_trans.nii.gz")) for v in vols]
    with Pool(a.workers) as pool:
        res = pool.map(_calib_one, items, chunksize=2)
    good = [r for r in res if "error" not in r]
    sm = SM.summarize(good)

    def pct(k, rows):
        v = [r[k] for r in rows if r.get(k) is not None]
        return {q: round(float(np.percentile(v, q)), 4) for q in (5, 25, 50, 75, 95)} if v else None
    ple = [r for r in good if (r.get("ple_ml") or 0) >= SM.MIN_PLE_ML]
    peri = [r for r in good if (r.get("peri_ml") or 0) >= SM.MIN_PERI_ML]
    # bootstrap of the group statistics on n=500-volume samples (spread to expect between two healthy groups)
    rng = np.random.default_rng(0)
    boots = {k: [] for k in ("nod_in_lung_pooled", "ple_near_lung_median", "ple_rel_height_median",
                              "peri_near_heart_median")}
    for _ in range(200):
        b = SM.summarize([good[j] for j in rng.integers(0, len(good), size=min(500, len(good)))])
        for k in boots:
            if b.get(k) is not None:
                boots[k].append(b[k])
    out = {"source": "CT-RATE val (public): luna_nodules.nii.gz (run_nodule_fast LUNA16 knobs), TS Dataset315 "
                     "pleural/pericardial_effusion.nii.gz, VISTA multilabels", "n_requested": a.n, "n_ok": len(good),
           "errors": [r for r in res if "error" in r][:10], "summary": sm,
           "percentiles": {"nod_in_lung": pct("nod_in_lung", [r for r in good if r.get("nod_vox")]),
                           "nod_in_lung_zflip": pct("nod_in_lung_zflip", [r for r in good if r.get("nod_vox")]),
                           "ple_near_lung": pct("ple_near_lung", ple), "ple_near_lung_zflip": pct("ple_near_lung_zflip", ple),
                           "ple_rel_height": pct("ple_rel_height", ple), "peri_near_heart": pct("peri_near_heart", peri),
                           "peri_near_heart_zflip": pct("peri_near_heart_zflip", peri)},
           "bootstrap_n500_p2.5_p97.5": {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
                                          for k, v in boots.items() if v},
           "volumes": vols, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    dst = Path(a.out) if a.out else CALIB
    atomic_write(dst, json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("n_ok", "summary", "percentiles", "bootstrap_n500_p2.5_p97.5")}, indent=1))
    return 0


# ======================================================================================================== status
def cmd_status(a):
    parts = [f"plan {'ok' if cmd_plan(argparse.Namespace(check=True)) == 0 else 'not done'}"]
    for k in KINDS:
        parts.append(f"smoke_{k} {'passed' if cmd_smoke(argparse.Namespace(kind=k, check=True)) == 0 else '-'}")
    try:
        rows = read_rows(manifest_path())
        for k in KINDS:
            parts.append(f"{k} {sum(grids.complete(k, r['mask_dir']) for r in rows)}/{len(rows)}")
    except OSError:
        pass
    parts.append(f"sanity {'passed' if cmd_sanity(argparse.Namespace(check=True)) == 0 else '-'}")
    print("; ".join(parts))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("smoke")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("shard")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--shard", required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--status", action="store_true")
    p = sub.add_parser("sanity")
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    sub.add_parser("status")
    p = sub.add_parser("calibrate")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "smoke": cmd_smoke, "shard": cmd_shard, "sanity": cmd_sanity, "status": cmd_status,
            "calibrate": cmd_calibrate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
