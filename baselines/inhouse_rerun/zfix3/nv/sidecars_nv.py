"""NV-grid mask sidecars (anatomical_weights = v2, 63 VISTA slots; anatomical_weights_v3 = v3, 61 VISTA + 3 lesion
slots) for the zfix3_nv arms (jobs zfix3_nv.sidecars_<side>, and the smoke part of zfix3_nv.smoke_<arm>).

Recipe = scripts/extract_nvreason_ct_anatomical_weights.py, which built the stored emb/inhouse_nvreason_ct/
anatomical_weights{,_v3}/{test,train} (pipeline.sh weights(): --ct-dir <NIfTI set> --mask-root <VISTA> --ext-root
<lung masks> --general-mask-affine, 48 workers). Its own _init_worker (the authors' ops, label twins, slot table) and
_process_one (CT through LoadImaged / EnsureTyped / Orientationd / Spacingd / SpatialPadd, chest-crop box from the image,
masks onto the CT grid through their affines, the same ops + crop + transpose for the labels, mask_to_patch_weights,
both payloads with the same format_version / labels_yaml / geometry stamps, every 25th scan verified against
ImageLoader3D.load_image) run UNCHANGED, in spawned workers. What changes is only where the geometry and masks come from:
  * CT header: the authors' LoadImaged instance is the corrected one of nvload.py (affine = orient.fix_affine), and the
    module's nibabel handle loads the CT through orient.load (same correction), so its CT-affine consistency check,
    the mask-to-CT mapping and the label MetaTensor all use the corrected frame; masks are loaded as stored;
  * VISTA label: inhouse_rerun/vista_labels.label_path(acc) (vista_zfix re-segmentation with the corrected affine for
    flip_z=1, the original label for flip_z=0), checked against the corrected NIfTI header first
    (vista_labels.load_checked(acc, orient.load(nifti))) instead of <mask-root>/<acc>/<acc>_trans.nii.gz;
  * lesion masks (v3 slots 61-63): zfix/seg/paths.LUNG_MASKS/<acc>/ (ZFIX_SEG_ROOT: phase-1 zfix_seg for the test side,
    zfix2_seg for the train side; corrected affine in the files). Each present mask must lie in the CORRECTED world box
    of the scan (phase-1 build_sidecars.check_lesion_box: IoU >= 0.6 and above the raw-header IoU for flip_z=1), else the
    volume fails instead of entering z-reversed. A missing file is a zero row, as stored.
Per volume and version a status row (phase-1 zimg.STATUS_COLS; input_r_up / input_r_flip hold the organ signature on the
NV grid: lung minus liver z-centroid (S axis) and spleen minus liver x-centroid (L axis): both > 0 upright / liver on the
patient's right; error = provenance: label path, lesion box IoUs, fallback crop, verified), the shard_failures.py
failure record (2 attempts), summary.json per version, and manifest.jsonl (_process_one's own records: the stored
builder's manifest format, read by check_lesion.py). A sidecar whose status row does not match the current table /
flip_z / label is deleted and rebuilt (stale guard).

    <.venv python> sidecars_nv.py --work W --derived D --side test|train [--smoke] [--workers 24] [--no-nifti-check]
    (cwd = PYTHONPATH = repo; INHOUSE_ZFIX_TABLE, VISTA_ZFIX_INDEX / VISTA_ORIG_DIR / VISTA_ZFIX_DIR, ZFIX_SEG_ROOT,
    HF_HOME = /workspace/data/hf_cache)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

if str(N.EB) not in sys.path:
    sys.path.insert(0, str(N.EB))
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import vista_labels as VL  # noqa: E402
from inhouse_rerun.zfix.seg import paths as ZP  # noqa: E402

SLOT = {"liver": 35, "spleen": 36, "left_lung": 49, "right_lung": 50}   # identical in labels v2 and v3 (slots 0-58)
LESION_FILES = ("lung_nodules.nii.gz", "pleural_effusion.nii.gz", "pericardial_effusion.nii.gz")
_W: dict = {}


def weights_module():
    """scripts/extract_nvreason_ct_anatomical_weights.py, loaded as is under its own name"""
    name = "extract_nvreason_ct_anatomical_weights_zfix3"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, N.WEIGHTS)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def _p1_build_sidecars():
    """phase-1 build_sidecars (for check_lesion_box only; never its builder)"""
    name = "build_sidecars"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, N.P1 / "build_sidecars.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


class NibZfix:
    """nibabel stand-in for the weight module: the CT (a file in ct_dir) through orient.load (corrected header, data
    untouched), everything else (labels, lesion masks: corrected affines in the files) through nibabel as stored"""

    def __init__(self, ct_dir):
        import nibabel
        self._nib = nibabel
        self.ct_dir = Path(ct_dir).resolve()

    def load(self, filename, *args, **kw):
        p = Path(str(filename))
        if p.resolve().parent == self.ct_dir and p.name.endswith(".nii.gz"):
            return orient.load(p)
        return self._nib.load(str(filename), *args, **kw)

    def __getattr__(self, name):
        return getattr(self._nib, name)


def _label_for(root, stem):
    return VL.label_path(stem)


def winit(wargs, ct_dir, loader_factory=None):
    """worker initializer: the stored _init_worker after the three source swaps"""
    import nvload
    W = weights_module()
    W.nib = NibZfix(ct_dir)
    W.resolve_mask_path = _label_for
    if loader_factory is None:
        W.load_nvreason_ct_loader = lambda repo, rev: nvload.zfix_loader(repo, rev, get_transforms=True)
    else:                                               # tests
        W.load_nvreason_ct_loader = lambda repo, rev: nvload.zfix_loader(repo, rev, get_transforms=True,
                                                                          _load=loader_factory)
    W._init_worker(wargs)
    _W.update(ct_dir=str(ct_dir), nifti_check=wargs.get("_nifti_check", True))


def organ_signature(w):
    """(K, 13824) weights on the NV grid (S, P, L) -> (lung z - liver z, spleen x - liver x) occupancy centroids"""
    idx = np.arange(N.TOKEN_SEQ)
    ZZ, X = (idx // 576).astype(float), (idx % 24).astype(float)

    def cen(slots, ax):
        m = sum(w[s].astype(np.float64) for s in slots)
        t = m.sum()
        return float((ax * m).sum() / t) if t > 0 else float("nan")
    return (cen([SLOT["left_lung"], SLOT["right_lung"]], ZZ) - cen([SLOT["liver"]], ZZ),
            cen([SLOT["spleen"]], X) - cen([SLOT["liver"]], X))


def task(item):
    """one volume: corrected-source checks, then the stored _process_one -> (acc, status, flip_z, sig, info, record)"""
    import torch
    i, acc, nifti_path = item
    W = weights_module()
    a = W._CTX["args"]
    fz = int(orient.flip_z(acc))
    try:
        vpath = VL.label_path(acc)
        if not Path(vpath).is_file():
            return acc, "failed", fz, None, f"no VISTA label at {vpath}", None
        if Path(nifti_path).resolve().parent != Path(_W["ct_dir"]).resolve():
            return acc, "failed", fz, None, f"NIfTI {nifti_path} not in {_W['ct_dir']}", None
        import nibabel as nib
        if _W["nifti_check"]:
            lab = VL.load_checked(acc, orient.load(nifti_path, acc))       # label grid == corrected image grid
        else:
            lab = nib.load(str(vpath))
        info = {"label": str(vpath), "source": VL.source(acc)}
        mdir = Path(a["ext_root"]) / acc
        BS = _p1_build_sidecars()
        for f in LESION_FILES:
            p = mdir / f
            info[f] = ("iou %.2f/%.2f" % BS.check_lesion_box(p, lab, acc)) if p.is_file() else "absent"
        info["lesion_dir"] = mdir.is_dir()
        for p in (Path(a["out_v1"]) / f"{acc}.pt", Path(a["out_v3"]) / f"{acc}.pt"):
            p.unlink(missing_ok=True)
        r = W._process_one((i, acc))
        if r.get("status") != "ok":
            return acc, "failed", fz, None, json.dumps(r)[:300], r
        w63 = torch.load(Path(a["out_v1"]) / f"{acc}.pt", map_location="cpu", weights_only=False)["weights"].float().numpy()
        info.update(fallback_crop=r.get("fallback_crop"), verified=r.get("verified"))
        return acc, "ok", fz, organ_signature(w63), info, r
    except Exception as e:  # noqa: BLE001
        return acc, "failed", fz, None, f"{type(e).__name__}: {e}", None


def build_wargs(W, out_v1, out_v3, ext_root, ct_dir, verify_every, nifti_check, repo=None, revision=None):
    from vlm_rrg.models.vlm_3d.nvreason_encoder import NVREASON_CT_REPO, NVREASON_CT_REVISION
    keep_v3 = W._check_v3_table(Path(W.LABELS_V2), Path(W.LABELS_V3))
    return {"nvreason_repo": repo or NVREASON_CT_REPO, "revision": revision or NVREASON_CT_REVISION, "threads": 2,
            "verify_every": verify_every, "ct_root": "/workspace/data/ct_rate", "ct_dir": str(ct_dir),
            "mask_root": "<inhouse_rerun/vista_labels.label_path>", "ext_root": str(ext_root),
            "general_mask_affine": True, "out_v1": str(out_v1), "out_v3": str(out_v3), "labels_v2": W.LABELS_V2,
            "labels_v3": W.LABELS_V3, "keep_v3": keep_v3, "_nifti_check": nifti_check}


def main(argv=None, loader_factory=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--side", required=True, choices=N.SIDES)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--verify-every", type=int, default=25)
    ap.add_argument("--no-nifti-check", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    Z = N.patch_side(N.phase1(), a.side, a.work, "sidecars")
    prep = N.read_json(N.wdir(a.work, a.side) / "prep.json") or {}
    zsha = N.sha256(orient.TABLE)
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or prep["zfix_sha256"] != zsha:
        print(f"[zfix3_nv.sidecars] orientation table {orient.TABLE} is not the one prep used ({prep.get('zfix')})")
        return 2
    rows = N.read_tsv(N.cohort_tsv(a.work, a.side, "sidecars"))
    nifti = {r["accnr"]: r["nifti_path"] for r in rows}
    if a.smoke:
        accs = [orient.accnr_of(v) for v in Z.smoke_volumes(a.work) if orient.accnr_of(v) in nifti]
    else:
        accs = [r["accnr"] for r in rows]
    ct_dirs = {str(Path(nifti[x]).parent) for x in accs}
    if len(ct_dirs) != 1:
        print(f"[zfix3_nv.sidecars] the cohort's NIfTIs are not in one directory: {sorted(ct_dirs)[:3]}")
        return 2
    ct_dir = ct_dirs.pop()
    out = {v: Z.sidecar_dir(a.derived, v, a.smoke) for v in ("v2", "v3")}
    rec = {v: Z.sc_rec_dir(a.work, v, a.smoke) for v in ("v2", "v3")}
    for v in out:
        out[v].mkdir(parents=True, exist_ok=True)
        rec[v].mkdir(parents=True, exist_ok=True)
    tag = "smoke" if a.smoke else "all"
    st = {v: Z.read_status(rec[v]) for v in out}
    todo, keep = [], []
    for k, acc in enumerate(accs):
        good = True
        for v in out:
            p, r = out[v] / f"{acc}.pt", st[v].get(acc)
            good &= bool(p.exists() and r is not None and r["status"] == "ok" and r["zfix_sha256"] == zsha
                         and r["flip_z"] == str(int(orient.flip_z(acc))) and Z.file_matches(p, r)
                         and r.get("error", "").startswith(str(VL.label_path(acc))))
        if good:
            keep.append(acc)
        else:
            for v in out:
                (out[v] / f"{acc}.pt").unlink(missing_ok=True)
            todo.append((k, acc, nifti[acc]))
    print(f"[zfix3_nv.sidecars {a.side}{' smoke' if a.smoke else ''}] {len(accs)} volumes: {len(keep)} current, "
          f"{len(todo)} to build ({a.workers} workers; CT dir {ct_dir}; lesion masks {ZP.LUNG_MASKS}) -> "
          f"{out['v2']} + {out['v3']}", flush=True)
    W = weights_module()
    wargs = build_wargs(W, out["v2"], out["v3"], ZP.LUNG_MASKS, ct_dir, a.verify_every, not a.no_nifti_check)
    res = []
    if todo:
        ctx = mp.get_context("spawn")                   # as the stored builder: fresh interpreters per worker
        with ctx.Pool(max(1, min(a.workers, len(todo))), initializer=winit,
                      initargs=(wargs, ct_dir, loader_factory)) as pool:
            for k, r in enumerate(pool.imap_unordered(task, todo, chunksize=2)):
                res.append(r)
                if k % 400 == 0 and k:
                    print(f"[zfix3_nv.sidecars] {k}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
    man = rec["v3"] / "manifest.jsonl"
    old_man = {}
    if man.exists():
        for line in open(man, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                old_man[d.get("stem")] = d
    for acc, status, fz, sig, info, r in res:
        old_man.pop(acc, None)
        if r is not None:
            old_man[acc] = r
    tmp = man.with_name(f".{man.name}.tmp")
    tmp.write_text("".join(json.dumps(old_man[x]) + "\n" for x in accs if x in old_man))
    os.replace(tmp, man)
    reasons_all, fails = [], []
    for v in ("v2", "v3"):
        fpath = rec[v] / "failed" / f"{tag}.tsv"
        old = {r["accnr"]: (int(r["attempts"]), r["error"]) for r in Z.read_tsv(fpath)} if fpath.exists() else {}
        rows_v = [[st[v][x][c] for c in Z.STATUS_COLS] for x in keep]
        fails = []
        for acc, status, fz, sig, info, r in res:
            if status == "ok":
                s = (out[v] / f"{acc}.pt").stat()
                prov = info["label"] + " | " + "; ".join(f"{k}={x}" for k, x in info.items() if k != "label")
                rows_v.append([acc, "ok", fz, zsha, s.st_size, s.st_mtime_ns, f"{sig[0]:.3f}", f"{sig[1]:.3f}", prov])
                old.pop(acc, None)
            else:
                err = " ".join(str(info).split())[:300]
                rows_v.append([acc, "failed", fz, zsha, "", "", "", "", err])
                old[acc] = (old.get(acc, (0, ""))[0] + 1, err)
                fails.append((acc, err))
        Z.write_tsv(rec[v] / "status" / f"{tag}.tsv", Z.STATUS_COLS, rows_v)
        if old:
            Z.write_tsv(fpath, ["accnr", "error", "attempts"], [[x, e, n] for x, (n, e) in sorted(old.items())])
        elif fpath.exists():
            fpath.unlink()
        okn = sum(1 for r in rows_v if r[1] == "ok")
        allowed = 0 if a.smoke else Z.merge_allowed()
        reasons = []
        if len(accs) - okn > allowed:
            reasons.append(f"{len(accs) - okn} volumes without a sidecar (> {allowed} allowed), e.g. {fails[:2]}")
        no_dir = sum(1 for r in rows_v if r[1] == "ok" and "lesion_dir=False" in r[8])
        if v == "v3" and no_dir > max(1, int(0.01 * len(accs))):
            reasons.append(f"lesion mask dir missing for {no_dir} volumes (zfix_seg / zfix2_seg incomplete?)")
        Z.write_json(rec[v] / "summary.json", {
            "ok": not reasons, "reasons": reasons, "version": v, "side": a.side, "smoke": a.smoke, "n": len(accs),
            "n_ok": okn, "n_failed": len(accs) - okn, "failed": fails[:50], "lesion_dirs_missing": no_dir,
            "zfix_sha256": zsha, "nifti_check": not a.no_nifti_check, "ct_dir": ct_dir, "lesion_root": str(ZP.LUNG_MASKS),
            "builder": str(N.WEIGHTS), "time": time.strftime("%F %T"), "seconds": round(time.time() - t0, 1)})
        reasons_all += [f"{v}: {x}" for x in reasons]
        if any(old.get(x, (0,))[0] < 2 for x, _ in fails):
            reasons_all.append("__retry__")
    okn = len(keep) + sum(1 for r in res if r[1] == "ok")
    print(f"[zfix3_nv.sidecars {a.side}{' smoke' if a.smoke else ''}] ok {okn}/{len(accs)} in "
          f"{(time.time() - t0) / 60:.1f} min; " + ("OK" if not [x for x in reasons_all if x != "__retry__"]
                                                     else "FAIL: " + "; ".join(reasons_all)), flush=True)
    if a.smoke:
        return 0 if okn == len(accs) else 1
    if "__retry__" in reasons_all:
        return 1                                        # failures not yet recorded twice: the job re-runs once
    return 2 if reasons_all else 0


if __name__ == "__main__":
    sys.exit(main())
