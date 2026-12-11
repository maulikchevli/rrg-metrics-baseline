"""Mask sidecars v2 (anat, 63 VISTA slots) and v3 (lesion, 61 VISTA slots + 3 lesion-mask slots) for the zfix imaging
arms (jobs zfix_img.sidecar_v2 / sidecar_v3 and the v2 / v3 part of zfix_img.smoke_anat / smoke_lesion).

Recipe = image_route/inhouse/scripts/extract_inhouse_weights_v3.py, which built the stored emb/inhouse_weights_v2/test (--labels-yaml
configs/vlm_3d/anatomical_labels_v2.yaml) and emb/inhouse_weights_v3/test. Its own _init (slot table, external-lesion slot
map, build_mask_transform = ToOrientation RAS + 2 mm nearest + CropOrPad 192^3), _lesion_row and mask_to_patch_weights are
used as they are; per volume the payload is the stored one ({"weights": (K, 13824) fp16, "format_version":
anatomical_weights_v1 | anatomical_weights_v3, "num_slots", "labels_yaml"}). The change is only WHERE the masks come from:
  * VISTA label: inhouse_rerun/vista_labels.label_path(acc) instead of /workspace/data/vista_multilabels/inhouse_test: the
    vista_zfix re-segmentation for flip_z=1 (corrected affine already in the file: never flipped a second time), the
    original label for flip_z=0 (byte-identical inputs to the stored build). Checked against the orientation-corrected
    NIfTI header (vista_labels.load_checked(acc, orient.load(nifti_path, acc))).
  * lesion masks (v3 slots 61-63, lung_nodules / pleural_effusion / pericardial_effusion): zfix/seg/paths.py
    lung_mask_dir(acc) (re-made on orientation-corrected input, corrected affine in the file) instead of
    /workspace/data/inhouse/<acc>/. Each present mask must lie in the CORRECTED world box of the scan
    (axis-aligned world bounding box of its grid vs the VISTA label's: IoU >= 0.6, and above the IoU with the raw-header
    box for flip_z=1 scans); a mask on the raw header fails the volume instead of entering z-reversed. A missing file is a
    zero row, as in the stored build.
Per volume a status row (zimg.STATUS_COLS; input_r_up / input_r_flip hold the organ signature: lung minus liver z and
liver minus spleen x centroid on the 24^3 grid) and, for failures, the shard_failures.py record (2 attempts). A sidecar
without a status row for the current table / flip_z / label is deleted and rebuilt (stale guard).

    <.venv python> build_sidecars.py --work W --derived D --version v2|v3 [--smoke] [--workers 24] [--no-nifti-check]
    (PYTHONPATH = image_route/inhouse, cwd = image_route/inhouse, INHOUSE_ZFIX_TABLE, VISTA_ZFIX_INDEX / VISTA_ZFIX_WORK (arms/vista_zfix.py
    env_prefix), IM_DERIVED; --no-nifti-check only for tests where the in-house NIfTIs are unreadable)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

if str(Z.EB) not in sys.path:
    sys.path.insert(0, str(Z.EB))
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import vista_labels as VL  # noqa: E402
from inhouse_rerun.zfix.seg import paths as ZP  # noqa: E402

BOX_IOU_MIN = 0.6
SLOT = {"liver": 35, "spleen": 36, "left_lung": 49, "right_lung": 50}       # identical in labels v2 and v3 (slots 0-58)
_M = {}


def orig_module():
    """image_route/inhouse/scripts/extract_inhouse_weights_v3.py, loaded as is (its _init / _lesion_row / CTX are used unchanged)"""
    if "m" not in _M:
        spec = importlib.util.spec_from_file_location("extract_inhouse_weights_v3_zfix", Z.ORIG_SIDECAR)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _M["m"] = m
    return _M["m"]


def world_box(affine, shape):
    a = np.asarray(affine, float)
    n = np.asarray(shape[:3], float) - 1
    corners = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])])
    w = (a @ corners.T).T[:, :3]
    return w.min(0), w.max(0)


def box_iou(b1, b2):
    lo, hi = np.maximum(b1[0], b2[0]), np.minimum(b1[1], b2[1])
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    v1, v2 = float(np.prod(b1[1] - b1[0])), float(np.prod(b2[1] - b2[0]))
    return inter / (v1 + v2 - inter) if (v1 + v2 - inter) > 0 else 0.0


def raw_affine(corrected, acc):
    """the header affine before the z fix (fix_affine is its own inverse)"""
    return orient.fix_affine(corrected, acc)


def check_lesion_box(mask_path, label_img, acc):
    """-> (iou_corrected, iou_raw); raises if the mask is not in the corrected world box of the scan"""
    import nibabel as nib
    im = nib.load(str(mask_path))
    b = world_box(im.affine, im.shape)
    bc = world_box(label_img.affine, label_img.shape)
    br = world_box(raw_affine(label_img.affine, acc), label_img.shape)
    ic, ir = box_iou(b, bc), box_iou(b, br)
    if ic < BOX_IOU_MIN or (orient.flip_z(acc) and ic <= ir):
        raise ValueError(f"{Path(mask_path).name}: world box IoU with the corrected scan {ic:.2f}, with the raw header "
                         f"{ir:.2f} (needs >= {BOX_IOU_MIN} and above raw): mask not on the orientation-corrected frame")
    return ic, ir


def organ_signature(w):
    """(K, 13824) weights -> (lung_z - liver_z, liver_x - spleen_x) occupancy centroids on the RAS 24^3 grid"""
    idx = np.arange(Z.TOKEN_SEQ)
    X, ZZ = (idx // 576).astype(float), (idx % 24).astype(float)

    def cen(slots, ax):
        m = sum(w[s].astype(np.float64) for s in slots)
        t = m.sum()
        return float((ax * m).sum() / t) if t > 0 else float("nan")
    dz = cen([SLOT["left_lung"], SLOT["right_lung"]], ZZ) - cen([SLOT["liver"]], ZZ)
    dx = cen([SLOT["liver"]], X) - cen([SLOT["spleen"]], X)
    return dz, dx


def compute(acc, im, mask_dir=None):
    """(K, 13824) float32 weights of the label image `im` (+ lesion rows from mask_dir for v3), exactly the arithmetic of
    the stored _one(): transform(LabelMap(label, label affine)) -> mask_to_patch_weights; lesion slots via _lesion_row.
    Needs init_ctx(version, ...) first. -> (weights, info)"""
    import torchio as tio
    m = orig_module()
    C = m._CTX
    arr = np.asarray(im.dataobj, dtype=np.uint8)
    m192 = C["transform"](tio.LabelMap(tensor=arr[None], affine=im.affine)).data[0].numpy().astype(np.uint8)
    weights = m.mask_to_patch_weights(m192, C["ids"])
    info = {}
    if C["ext_slots"]:
        mdir = Path(mask_dir) if mask_dir is not None else ZP.lung_mask_dir(acc)
        info["lesion_dir"] = mdir.is_dir()
        for slot, fname in C["ext_slots"].items():
            p = mdir / fname
            if p.is_file():
                info[fname] = "iou %.2f/%.2f" % check_lesion_box(p, im, acc)
            else:
                info[fname] = "absent"
            weights[slot] = m._lesion_row(mdir, fname)
    return weights, info


def one(acc, nifti_path, out_dir, nifti_check, version):
    """the stored _one() with the zfix mask sources; returns (acc, status, flip_z, sig, info|error)"""
    import nibabel as nib
    import torch
    m = orig_module()
    C = m._CTX
    op = Path(out_dir) / f"{acc}.pt"
    fz = int(orient.flip_z(acc))
    try:
        vpath = VL.label_path(acc)
        if not Path(vpath).is_file():
            return acc, "failed", fz, None, f"no VISTA label at {vpath}"
        if nifti_check:
            im = VL.load_checked(acc, orient.load(nifti_path, acc))       # label grid == corrected image grid
        else:
            im = nib.load(str(vpath))
        weights, linfo = compute(acc, im)
        info = {"label": str(vpath), "source": VL.source(acc), **linfo}
        fmt = "anatomical_weights_v3" if "v3" in C["labels_rel"] else "anatomical_weights_v1"
        assert fmt == Z.SIDECAR_FMT[version] and weights.shape[0] == Z.SIDECAR_SLOTS[version], (fmt, weights.shape)
        tmp = op.with_suffix(".pt.tmp")
        torch.save({"weights": torch.from_numpy(weights).to(torch.float16), "format_version": fmt,
                    "num_slots": C["nslots"], "labels_yaml": C["labels_rel"]}, tmp)
        tmp.replace(op)
        return acc, "ok", fz, organ_signature(weights), info
    except Exception as e:  # noqa: BLE001
        return acc, "failed", fz, None, f"{type(e).__name__}: {e}"


def init_ctx(version, out_dir):
    m = orig_module()
    labels_rel = Z.SIDECAR_YAML[version]
    m._init(str(Z.BR / labels_rel), "test", str(out_dir), labels_rel)     # the stored initializer, unchanged
    return m


def _worker_init(version, out_dir):
    try:                                    # thread counts never change nearest-neighbour results; avoid 24 x 384 threads
        import torch
        torch.set_num_threads(1)
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", 2)))
    except Exception:  # noqa: BLE001
        pass
    init_ctx(version, out_dir)


def _task(args):
    return one(*args)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--version", required=True, choices=["v2", "v3"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-nifti-check", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    zsha = Z.sha256(orient.TABLE)
    coh = {c[0]: c for c in Z.cohort(a.work)}
    nifti = {r["VolumeName"]: r["nifti_path"] for r in Z.read_tsv(Z.wdir(a.work) / "cohort.tsv")}
    vols = Z.smoke_volumes(a.work) if a.smoke else list(coh)
    accs = [Z.accnr_of(v) for v in vols]
    out = Z.sidecar_dir(a.derived, a.version, a.smoke)
    rec = Z.sc_rec_dir(a.work, a.version, a.smoke)
    out.mkdir(parents=True, exist_ok=True)
    tag = "smoke" if a.smoke else "all"
    # stale guard + skip: a sidecar is kept only if its status row matches table, flip_z, label and file
    st = Z.read_status(rec)
    todo, keep = [], {}
    for v, acc in zip(vols, accs):
        p = out / f"{acc}.pt"
        r = st.get(acc)
        if (p.exists() and r is not None and r["status"] == "ok" and r["zfix_sha256"] == zsha
                and r["flip_z"] == str(int(orient.flip_z(acc))) and Z.file_matches(p, r)
                and r.get("error", "").startswith(str(VL.label_path(acc)))):
            keep[acc] = r
        else:
            if p.exists():
                p.unlink()
            todo.append((acc, nifti[v], str(out), not a.no_nifti_check, a.version))
    print(f"[zfix_img.sidecars {a.version}{' smoke' if a.smoke else ''}] {len(accs)} volumes: {len(keep)} current, "
          f"{len(todo)} to build ({a.workers} workers) -> {out}", flush=True)
    res = []
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(todo))), mp_context=get_context("fork"),
                                 initializer=_worker_init, initargs=(a.version, str(out))) as pool:
            futs = [pool.submit(_task, t) for t in todo]
            for k, f in enumerate(as_completed(futs)):
                res.append(f.result())
                if k % 400 == 0 and k:
                    print(f"[zfix_img.sidecars {a.version}] {k}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
    # records
    fpath = rec / "failed" / f"{tag}.tsv"
    old = {r["accnr"]: (int(r["attempts"]), r["error"]) for r in Z.read_tsv(fpath)} if fpath.exists() else {}
    rows = [[r[c] for c in Z.STATUS_COLS] for r in keep.values()]
    fails, sig_rows = [], []
    for acc, status, fz, sig, info in res:
        if status == "ok":
            s = (out / f"{acc}.pt").stat()
            # 'error' column carries the provenance (label path; lesion box IoUs) for ok rows
            prov = info["label"] + (" | " + "; ".join(f"{k}={v}" for k, v in info.items() if k not in ("label",))
                                    if len(info) > 1 else "")
            rows.append([acc, "ok", fz, zsha, s.st_size, s.st_mtime_ns, f"{sig[0]:.3f}", f"{sig[1]:.3f}", prov])
            old.pop(acc, None)
        else:
            err = " ".join(str(info).split())[:300]
            rows.append([acc, "failed", fz, zsha, "", "", "", "", err])
            old[acc] = (old.get(acc, (0, ""))[0] + 1, err)
            fails.append((acc, err))
    Z.write_tsv(rec / "status" / f"{tag}.tsv", Z.STATUS_COLS, rows)
    if old:
        Z.write_tsv(fpath, ["accnr", "error", "attempts"], [[x, e, n] for x, (n, e) in sorted(old.items())])
    elif fpath.exists():
        fpath.unlink()
    okn = sum(1 for r in rows if r[1] == "ok")
    allowed = 0 if a.smoke else Z.merge_allowed()
    lesion_absent = {}
    if a.version == "v3":
        for r in rows:
            if r[1] == "ok":
                for f in ("lung_nodules.nii.gz", "pleural_effusion.nii.gz", "pericardial_effusion.nii.gz"):
                    if f"{f}=absent" in r[8]:
                        lesion_absent[f] = lesion_absent.get(f, 0) + 1
                if "lesion_dir=False" in r[8]:
                    lesion_absent["<whole dir>"] = lesion_absent.get("<whole dir>", 0) + 1
    no_dir = lesion_absent.get("<whole dir>", 0)
    reasons = []
    if len(accs) - okn > allowed:
        reasons.append(f"{len(accs) - okn} volumes without a sidecar (> {allowed} allowed), e.g. {fails[:2]}")
    if a.version == "v3" and no_dir > max(1, int(0.01 * len(accs))):
        reasons.append(f"lesion mask dir missing for {no_dir} volumes (zfix_seg incomplete?)")
    summ = {"ok": not reasons, "reasons": reasons, "version": a.version, "smoke": a.smoke, "n": len(accs), "n_ok": okn,
            "n_failed": len(accs) - okn, "failed": fails[:50], "lesion_files_absent": lesion_absent,
            "zfix_sha256": zsha, "nifti_check": not a.no_nifti_check, "time": time.strftime("%F %T"),
            "seconds": round(time.time() - t0, 1)}
    Z.write_json(rec / "summary.json", summ)
    print(f"[zfix_img.sidecars {a.version}{' smoke' if a.smoke else ''}] ok {okn}/{len(accs)} in "
          f"{(time.time() - t0) / 60:.1f} min; {'OK' if not reasons else 'FAIL: ' + '; '.join(reasons)}", flush=True)
    if a.smoke:
        return 0 if okn == len(accs) else 1
    if any(old.get(x, (0,))[0] < 2 for x, _ in fails):
        return 1                            # failures not yet recorded twice: the job re-runs once (shard_failures rule)
    return 2 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
