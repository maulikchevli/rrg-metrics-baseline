"""VISTA-3D re-run ("vista_zfix") on orientation-corrected in-house test volumes, for every volume whose existing label
(/workspace/data/vista_multilabels/inhouse_test) cannot be used: flip_z == 1 in the orientation table (VISTA saw those scans
upside down), plus any flip_z == 0 volume whose label is missing or not on the NIfTI's grid.

Same model, bundle, configs and venv as the original in-house labels (the run_vista_seg_parallel.sh, multilabel mode,
"everything" label prompt, uint8 output with 255 = NaN fill). Differences, all deliberate:
  * input: the bundle reads the staged <accnr>.nii.gz symlinks through vista_shim/sitecustomize.py, which swaps in
    orient.load(path) (corrected affine; voxel data untouched). No image copies are written.
  * output: a NEW dir (vista_labels.ZFIX_DIR, default /workspace/data/vista_multilabels/inhouse_test_zfix/<accnr>/
    <accnr>_trans.nii.gz) in the original voxel grid with the corrected header. Each label is written to a per-shard
    stage dir first, verified (readable, uint8, shape == image, affine == orient.fix_affine(image affine)) and only then
    moved into place, so a killed job never leaves a truncated "done" file.
  * one single-GPU bundle process per job (the GPU comes from CUDA_VISIBLE_DEVICES, set by the launcher); never the
    shared /workspace/data/vista_stage dirs and never the run_vista_seg*.sh defaults (CT-RATE train dirs, _reset_dir).

    python vista_zfix.py plan   [--check]                   CPU: index.tsv (which label each volume uses) + meta.json
    python vista_zfix.py seg    --shard i/n [--check|--status]   GPU (VISTA venv python): segment this shard's volumes
    python vista_zfix.py sanity [--check]                   CPU: organ-order / heart-volume gate on the labels in use
    python vista_zfix.py status                             one-line overview

sanity.json (vista_zfix/sanity.json): top-level passed (+ the older "pass") and reasons (one line per criterion), criteria
{name: value, threshold, op, pass, margin = value - threshold} (the bool-only "checks" kept), pass rates by_source and
by_header_flip ("<NIfTI header code>/flip_z=<0|1>", header code from orientation/vista_content_table.tsv, else read from
the NIfTI); the job log ends with a one-line verdict.
Paths: vista_labels.{ORIG_DIR,ZFIX_DIR,INDEX}; work files in runs/external_baselines/inhouse_rerun/vista_zfix/.
Env overrides (tests): VISTA_ZFIX_MANIFEST, VISTA_ZFIX_STAGE, VISTA_ZFIX_WORK, VISTA_PY, VISTA_REPO, plus those of
vista_labels.py and orient.py (INHOUSE_ZFIX_TABLE).
"""
from __future__ import annotations

import argparse
import csv
import errno
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orient  # noqa: E402
import vista_labels as VL  # noqa: E402

REPO = HERE.parents[1]
MANIFEST = Path(os.environ.get("VISTA_ZFIX_MANIFEST",
                               "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"))
WORK = Path(os.environ.get("VISTA_ZFIX_WORK", REPO / "runs/external_baselines/inhouse_rerun/vista_zfix"))
STAGE_ROOT = Path(os.environ.get("VISTA_ZFIX_STAGE", str(VL.ZFIX_DIR.parent / (VL.ZFIX_DIR.name + "_stage"))))
VISTA_REPO = Path(os.environ.get("VISTA_REPO",
                                 "/workspace/code/evaluation/vendored/NV-Segment-CTMR/NV-Segment-CT"))
VISTA_PY = os.environ.get("VISTA_PY", "/workspace/code/evaluation/.venv_vista/bin/python")
SHIM = HERE / "vista_shim"
# configs/inference.json: everything_labels = 1..132 minus these (never in a multilabel); 0 = background, 255 = NaN fill
NEVER = {2, 16, 18, 20, 21, 23, 24, 25, 26, 27, 128, 129, 130, 131, 132}
ALLOWED = (set(range(0, 133)) - NEVER) | {VL.NAN_FILL}
FAIL_TOLERANCE = 0.01          # a seg shard may finish with up to max(1, 1%) volumes VISTA cannot segment (listed)

# sanity gate (calibrated on CT-RATE val labels, n=250: 98.8% pass; in-house LPS-coded labels: ~97%; the original LPI-coded
# in-house labels: 0% pass, because their lobes contradict the tissue-following organs)
HEART_MIN_ML = 100.0
GATE_PASS = 0.95
GATE_ZFIX_MEDIAN_HEART_ML = 350.0   # degraded upside-down labels: median 142 mL; good labels: 524-651 mL
GROUPS = {"liver": [1], "spleen": [3], "heart": [115], "trachea": [57], "upper": [28, 30], "lower": [29, 32],
          "lungs": [28, 29, 30, 31, 32], "thyroid": [126]}


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def manifest_rows():
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return [(orient.accnr_of(r["VolumeName"]), r["VolumeName"], r["nifti_path"]) for r in csv.DictReader(f)]


def read_index():
    if not VL.index_is_fresh(VL.INDEX):
        raise SystemExit(f"[vista_zfix] {VL.INDEX} missing or stale (orientation table changed): run `vista_zfix.py plan`")
    with open(VL.INDEX, newline="", encoding="utf-8") as f:
        return {r["accnr"]: r for r in csv.DictReader(f, delimiter="\t")}


def index_sha():
    return VL.sha256_file(VL.INDEX) if VL.INDEX.is_file() else ""


# ----------------------------------------------------------------------------------------------------------------- plan
def _retire_stale_zfix(acc, nifti):
    """A label already in ZFIX_DIR that is not on the CURRENT corrected grid (made under an earlier orientation table)
    would count as done for `seg`: move it aside so the volume is re-segmented. Returns a note for the index."""
    import nibabel as nib
    f = final_path(acc)
    if not f.is_file():
        return ""
    try:
        VL.check_grid(nib.load(str(f)), orient.load(nifti, acc), what=acc)
        return ""
    except Exception:  # noqa: BLE001
        os.replace(f, f.with_name(f"{f.name}.stale-{time.strftime('%Y%m%d%H%M%S')}"))
        return "; stale_zfix_label_retired"


def _plan_one(t):
    acc, vol, nifti = t
    import nibabel as nib
    try:
        flip = orient.flip_z(acc)
    except KeyError as e:
        return acc, vol, nifti, "", "none", f"not_in_orientation_table: {e}"
    if not Path(nifti).is_file():
        return acc, vol, nifti, int(flip), "none", "nifti_missing"
    if flip:
        return acc, vol, nifti, 1, "zfix", "flip_z" + _retire_stale_zfix(acc, nifti)
    lp = VL.file_for(VL.ORIG_DIR, acc)
    if not lp.is_file():
        return acc, vol, nifti, 0, "zfix", "orig_label_missing" + _retire_stale_zfix(acc, nifti)
    try:
        VL.check_grid(nib.load(str(lp)), orient.load(nifti, acc), what=acc)
    except Exception as e:  # noqa: BLE001
        return (acc, vol, nifti, 0, "zfix", f"orig_label_grid_mismatch: {str(e).splitlines()[0][:120]}"
                + _retire_stale_zfix(acc, nifti))
    return acc, vol, nifti, 0, "orig", "header_ok"


def cmd_plan(a):
    if a.check:
        ok = VL.index_is_fresh(VL.INDEX)
        if ok:
            want = {acc for acc, _, _ in manifest_rows()}
            with open(VL.INDEX, newline="", encoding="utf-8") as f:
                have = {r["accnr"] for r in csv.DictReader(f, delimiter="\t")}
            ok = want <= have
        return 0 if ok else 1
    if not orient.TABLE.is_file():
        raise SystemExit(f"[vista_zfix] orientation table missing: {orient.TABLE} (make_zfix.py)")
    sha = VL.sha256_file(orient.TABLE)
    rows = manifest_rows()
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        res = pool.map(_plan_one, rows, chunksize=16)
    cnt = Counter((r[3], r[4], r[5].split(":")[0]) for r in res)
    lines = ["\t".join(["accnr", "VolumeName", "nifti_path", "flip_z", "source", "reason"])]
    lines += ["\t".join(str(x).replace("\t", " ") for x in r) for r in res]
    atomic_write(VL.INDEX, "\n".join(lines) + "\n")
    meta = {"zfix_table": str(orient.TABLE), "zfix_sha256": sha, "manifest": str(MANIFEST), "n": len(res),
            "orig_dir": str(VL.ORIG_DIR), "zfix_dir": str(VL.ZFIX_DIR),
            "counts": {f"flip_z={k[0]} source={k[1]} reason={k[2]}": v for k, v in sorted(cnt.items(), key=str)},
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write(VL.meta_path(VL.INDEX), json.dumps(meta, indent=1) + "\n")
    for k, v in meta["counts"].items():
        log(f"{v:5d}  {k}")
    log(f"wrote {VL.INDEX}: {len(res)} volumes, {sum(r[4] == 'zfix' for r in res)} to re-segment, "
        f"{sum(r[4] == 'none' for r in res)} without usable input")
    return 0


# ------------------------------------------------------------------------------------------------------------------ seg
def _shard(s):
    i, n = (int(x) for x in s.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"bad --shard {s}")
    return i, n


def final_path(acc):
    return VL.file_for(VL.ZFIX_DIR, acc)


def shard_volumes(idx, i, n):
    """Static partition of the sorted re-segment list: a restarted worker never overlaps another worker's volumes."""
    allz = sorted((acc for acc, r in idx.items() if r["source"] == "zfix"), key=lambda acc: f"{acc}.nii.gz")
    return allz[i::n]


def shard_result_path(i, n):
    return WORK / f"seg_s{i}of{n}.json"


def validate_label(acc, f, nifti):
    """Raise unless f is a complete VISTA multilabel for acc on the corrected grid."""
    import nibabel as nib
    import numpy as np
    lab = nib.load(str(f))
    data = np.asarray(lab.dataobj)             # full decompress: catches truncated files
    VL.check_grid(lab, orient.load(nifti, acc), what=acc)
    if data.dtype != np.uint8:
        raise ValueError(f"{acc}: dtype {data.dtype} (expected uint8)")
    u = set(int(x) for x in np.unique(data))
    if not u <= ALLOWED:
        raise ValueError(f"{acc}: unexpected label values {sorted(u - ALLOWED)[:10]}")
    if not (u - {0, VL.NAN_FILL}):
        raise ValueError(f"{acc}: empty label map")


def _move(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        src.unlink()


def promote(outdir: Path, idx):
    """Verify every finished label under the stage output dir and move it into ZFIX_DIR."""
    n_ok = 0
    if not outdir.is_dir():
        return 0
    for d in sorted(outdir.iterdir()):
        f = d / f"{d.name}_trans.nii.gz"
        if not f.is_file():
            continue
        acc = d.name
        if acc not in idx:
            log(f"WARNING: stage output for unknown volume {acc!r}; removed")
            f.unlink()
            continue
        try:
            validate_label(acc, f, idx[acc]["nifti_path"])
            _move(f, final_path(acc))
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            log(f"REJECTED {acc}: {type(e).__name__}: {str(e)[:300]}")
            f.unlink()
        try:
            d.rmdir()
        except OSError:
            pass
    return n_ok


def run_bundle(batch, idx, stage: Path):
    inp, out, tmp = stage / "input", stage / "output", stage / "tmp"
    shutil.rmtree(inp, ignore_errors=True)
    for d in (inp, out, tmp / "mpl"):
        d.mkdir(parents=True, exist_ok=True)
    for acc in batch:
        os.symlink(os.path.abspath(idx[acc]["nifti_path"]), inp / f"{acc}.nii.gz")
    env = dict(os.environ)
    env.update(PYTHONPATH=str(SHIM) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
               VISTA_ZFIX_INPUT_DIR=str(inp), VISTA_NO_EMPTY_CACHE="1", INHOUSE_ZFIX_TABLE=str(orient.TABLE.resolve()),
               TMPDIR=str(tmp), MPLCONFIGDIR=str(tmp / "mpl"), HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    cmd = [VISTA_PY, "-m", "monai.bundle", "run",
           "--config_file=['configs/inference.json','configs/batch_inference.json']",
           f"--input_dir={inp}", f"--output_dir={out}", "--output_dtype=$np.uint8"]
    log(f"bundle: {len(batch)} volume(s) | CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} | {' '.join(cmd)}")
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=str(VISTA_REPO), env=env).returncode
    log(f"bundle exit {rc} after {time.time() - t0:.0f}s")
    return rc


def seg_state(idx, i, n):
    mine = shard_volumes(idx, i, n)
    done = [acc for acc in mine if final_path(acc).is_file()]
    return mine, done


def cmd_seg(a):
    i, n = _shard(a.shard)
    if a.status and not VL.index_is_fresh(VL.INDEX):    # before `plan`: estimate from the table's flip_z=1 volumes
        try:
            with open(orient.TABLE, newline="", encoding="utf-8") as f:
                fl = sorted((r["accnr"] for r in csv.DictReader(f, delimiter="\t") if r["flip_z"].strip() == "1"),
                            key=lambda acc: f"{acc}.nii.gz")
            print(f"0/{len(fl[i::n])}")
        except OSError:
            print("0/0")
        return 0
    idx = read_index()
    mine, done = seg_state(idx, i, n)
    resf = shard_result_path(i, n)
    if a.status:
        print(f"{len(done)}/{len(mine)}")
        return 0
    if a.check:
        if len(done) == len(mine):
            return 0
        try:
            r = json.loads(resf.read_text())
        except (OSError, ValueError):
            return 1
        failed = set(r.get("failed", {}))
        ok = (r.get("ok") and r.get("index_sha256") == index_sha()
              and all(acc in failed or final_path(acc).is_file() for acc in mine))
        return 0 if ok else 1
    if not Path(VISTA_PY).exists() or not (VISTA_REPO / "configs" / "inference.json").is_file():
        raise SystemExit(f"[vista_zfix] VISTA venv/bundle missing: {VISTA_PY} / {VISTA_REPO}")
    stage = STAGE_ROOT / f"s{i}of{n}"
    log(f"shard {i}/{n}: {len(mine)} volumes, {len(done)} already done; stage {stage}; out {VL.ZFIX_DIR}")
    n_prev = promote(stage / "output", idx)
    if n_prev:
        log(f"promoted {n_prev} finished label(s) left by an earlier run")
    todo = [acc for acc in mine if not final_path(acc).is_file()]
    attempts, failed = Counter(), {}
    single, single_fail_streak = False, 0
    t_job = time.time()
    while todo:
        batch = todo[:1] if single else list(todo)
        rc = run_bundle(batch, idx, stage)
        promote(stage / "output", idx)
        todo = [acc for acc in todo if not final_path(acc).is_file()]
        nd = len(mine) - len(todo) - len(failed)
        el = time.time() - t_job
        log(f"progress {nd}/{len(mine)} ({len(failed)} failed) after {el / 60:.1f} min")
        if single:
            acc = batch[0]
            if final_path(acc).is_file():
                single, single_fail_streak = False, 0
            else:
                attempts[acc] += 1
                if attempts[acc] >= 2:
                    failed[acc] = f"bundle exit {rc}; no valid output in 2 single-volume runs"
                    todo.remove(acc)
                    single_fail_streak += 1
                    log(f"GIVING UP on {acc} ({failed[acc]})")
                    if single_fail_streak >= 3:
                        log("ABORT: 3 volumes in a row fail on their own -> systematic problem, not a bad volume")
                        break
        elif todo:
            single = True          # isolate the volume the batch stopped at, then batch again
    remaining = [acc for acc in mine if not final_path(acc).is_file()]
    ok = (set(remaining) <= set(failed)) and len(failed) <= max(1, int(FAIL_TOLERANCE * len(mine)))
    atomic_write(resf, json.dumps({"shard": f"{i}/{n}", "index_sha256": index_sha(), "mine": len(mine),
                                   "done": len(mine) - len(remaining), "failed": failed, "remaining": remaining,
                                   "ok": bool(ok), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1) + "\n")
    shutil.rmtree(stage / "input", ignore_errors=True)
    log(f"shard {i}/{n} finished: {len(mine) - len(remaining)}/{len(mine)} labels, {len(failed)} failed -> "
        f"{'OK' if ok else 'NOT OK'}")
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------------------------- sanity
def label_stats(t):
    """Organ centroids in WORLD coordinates of the label's own header (RAS+: +x = patient right, +z = superior)."""
    acc, path = t
    import nibabel as nib
    import numpy as np
    r = {"accnr": acc, "label": str(path)}
    try:
        lab = nib.load(str(path))
        a = np.asarray(lab.dataobj)
        A = lab.affine
        ml = abs(float(np.linalg.det(A[:3, :3]))) / 1000.0
        r["header"] = "".join(nib.aff2axcodes(A))
        for name, ids in GROUPS.items():
            m = np.isin(a, ids)
            c = int(m.sum())
            r[f"{name}_ml"] = round(c * ml, 1)
            if c:
                w = A @ np.r_[np.argwhere(m).mean(0), 1.0]
                r[f"{name}_x"], r[f"{name}_z"] = round(float(w[0]), 1), round(float(w[2]), 1)
            else:
                r[f"{name}_x"] = r[f"{name}_z"] = None
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return r


def judge(r):
    """Per volume: do the lobes agree with the tissue-following organs, and is the heart a plausible size?"""
    if r.get("error"):
        return False, f"error {r['error'][:60]}"
    z = lambda k: r.get(f"{k}_z")  # noqa: E731
    if z("upper") is None or z("lower") is None:
        return False, "no_lobes"
    for hi, lo in (("trachea", "liver"), ("lungs", "liver"), ("trachea", "heart")):
        if z(hi) is not None and z(lo) is not None:
            tissue_up = z(hi) > z(lo)
            break
    else:
        return False, "no_reference_organs"
    if not tissue_up:
        return False, "tissue_organs_upside_down"
    if not z("upper") > z("lower"):
        return False, "lobes_upside_down"
    if r["heart_ml"] < HEART_MIN_ML:
        return False, f"heart_{r['heart_ml']:.0f}ml"
    return True, "ok"


def header_codes(idx):
    """accnr -> axis code of the NIfTI header (LPI, LPS, PRS, ...): orientation/vista_content_table.tsv next to the
    orientation table (column 'header'), else read from the NIfTI itself, '?' if neither works."""
    codes = {}
    ct = orient.TABLE.with_name("vista_content_table.tsv")
    try:
        with open(ct, newline="", encoding="utf-8") as f:
            codes = {r["accnr"]: (r.get("header") or "").strip() for r in csv.DictReader(f, delimiter="\t")}
    except (OSError, KeyError):
        pass
    import nibabel as nib
    for acc, r in idx.items():
        if not codes.get(acc):
            try:
                codes[acc] = "".join(nib.aff2axcodes(nib.load(r["nifti_path"]).affine))
            except Exception:  # noqa: BLE001
                codes[acc] = "?"
    return codes


def criterion(value, threshold):
    """One gate criterion as recorded in sanity.json (value >= threshold)."""
    ok = value is not None and value >= threshold
    return {"value": value, "threshold": threshold, "op": ">=", "pass": bool(ok),
            "margin": None if value is None else round(value - threshold, 4)}


def cmd_sanity(a):
    out_json, out_tsv = WORK / "sanity.json", WORK / "sanity.tsv"
    if a.check:
        try:
            s = json.loads(out_json.read_text())
            ok = s.get("passed", s.get("pass"))
            return 0 if ok and s.get("index_sha256") == index_sha() and VL.index_is_fresh() else 1
        except (OSError, ValueError):
            return 1
    import numpy as np
    idx = read_index()
    hdr = header_codes(idx)
    items, missing = [], []
    for acc, r in idx.items():
        p = VL.file_for(VL.ZFIX_DIR if r["source"] == "zfix" else VL.ORIG_DIR, acc)
        if r["source"] == "none" or not p.is_file():
            missing.append(acc)
        else:
            items.append((acc, p))
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        stats = pool.map(label_stats, items, chunksize=4)
    rows = []
    for s in stats:
        ok, why = judge(s)
        s.update(source=idx[s["accnr"]]["source"], flip_z=idx[s["accnr"]]["flip_z"], header_nifti=hdr[s["accnr"]],
                 pass_=int(ok), why=why)
        rows.append(s)
    for acc in missing:
        rows.append({"accnr": acc, "source": idx[acc]["source"], "flip_z": idx[acc]["flip_z"],
                     "header_nifti": hdr[acc], "pass_": 0, "why": "label_missing"})
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = out_tsv.with_name(f".{out_tsv.name}.tmp{os.getpid()}")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_tsv)

    def summ(rs):
        if not rs:
            return {"n": 0}
        hearts = [r["heart_ml"] for r in rs if r.get("heart_ml") is not None]
        lr = [r["liver_x"] > r["spleen_x"] for r in rs if r.get("liver_x") is not None and r.get("spleen_x") is not None]
        return {"n": len(rs), "pass_rate": round(float(np.mean([r["pass_"] for r in rs])), 4),
                "median_heart_ml": round(float(np.median(hearts)), 1) if hearts else None,
                "thyroid_present": round(float(np.mean([(r.get("thyroid_ml") or 0) > 1 for r in rs])), 3),
                "liver_right_of_spleen": round(float(np.mean(lr)), 4) if lr else None,
                "why": dict(Counter(r["why"] for r in rs).most_common())}
    by = {"all": summ(rows), "zfix": summ([r for r in rows if r["source"] == "zfix"]),
          "orig": summ([r for r in rows if r["source"] == "orig"])}
    groups = sorted({(r["header_nifti"], str(r["flip_z"])) for r in rows}, key=lambda k: (k[1], k[0]))
    by_hf = {f"{h}/flip_z={fz}": summ([r for r in rows if (r["header_nifti"], str(r["flip_z"])) == (h, fz)])
             for h, fz in groups}
    crit = {"all_pass_rate>=0.95": criterion(by["all"].get("pass_rate"), GATE_PASS),
            "all_liver_right_of_spleen>=0.95": criterion(by["all"].get("liver_right_of_spleen"), GATE_PASS)}
    if by["zfix"]["n"] >= 20:
        crit["zfix_pass_rate>=0.95"] = criterion(by["zfix"]["pass_rate"], GATE_PASS)
        crit[f"zfix_median_heart>={GATE_ZFIX_MEDIAN_HEART_ML:.0f}ml"] = \
            criterion(by["zfix"]["median_heart_ml"], GATE_ZFIX_MEDIAN_HEART_ML)
    checks = {k: c["pass"] for k, c in crit.items()}
    ok = all(checks.values())
    reasons = [f"{'ok' if c['pass'] else 'FAIL'} {k.split('>=')[0]}: {c['value']} (need >= {c['threshold']}, margin "
               f"{'n/a' if c['margin'] is None else format(c['margin'], '+g')})" for k, c in crit.items()]
    if by["zfix"]["n"] < 20:
        reasons.append(f"info zfix criteria not applied: {by['zfix']['n']} re-segmented labels (< 20)")
    s = {"passed": ok, "pass": ok, "reasons": reasons, "criteria": crit, "checks": checks, "by_source": by,
         "by_header_flip": by_hf, "index_sha256": index_sha(), "heart_min_ml": HEART_MIN_ML,
         "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write(out_json, json.dumps(s, indent=1) + "\n")
    for line in reasons:
        log(line)
    for k, g in by_hf.items():
        log(f"  {k:16s} n={g['n']:5d} pass {g['pass_rate']:.3f}  median heart {g['median_heart_ml']} mL  "
            f"top reasons {dict(list(g['why'].items())[:3])}")
    worst = min(by_hf.items(), key=lambda kv: kv[1]["pass_rate"]) if by_hf else None
    log(f"vista_zfix sanity {'PASSED' if ok else 'FAILED'}: "
        + "; ".join(f"{k.split('>=')[0]} {c['value']} (>= {c['threshold']}, {'n/a' if c['margin'] is None else format(c['margin'], '+g')})"
                    for k, c in crit.items())
        + (f"; lowest group {worst[0]} {worst[1]['pass_rate']:.3f} (n={worst[1]['n']})" if worst else "")
        + f" -> {out_json}")
    return 0 if ok else 1


def cmd_status(a):
    try:
        idx = read_index()
    except SystemExit as e:
        print(str(e))
        return 0
    allz = [acc for acc, r in idx.items() if r["source"] == "zfix"]
    done = sum(final_path(acc).is_file() for acc in allz)
    print(f"index {len(idx)} volumes; re-segment {done}/{len(allz)} done; sanity "
          f"{'pass' if cmd_sanity(argparse.Namespace(check=True)) == 0 else 'not passed'}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("seg")
    p.add_argument("--shard", required=True, help="i/n")
    p.add_argument("--check", action="store_true")
    p.add_argument("--status", action="store_true")
    p = sub.add_parser("sanity")
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "seg": cmd_seg, "sanity": cmd_sanity, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
