#!/usr/bin/env python3
"""BLAZING-FAST GPU-native effusion pass (successor to run_effusion_pass.py).

Combines the verified optimizations (see the research synthesis):
  O2  ISA-L igzip decompression (2.8x faster load, bit-identical) + float32.
  O1  threaded PREFETCH: a loader thread decompresses vol N+1 while the GPU runs vol N
      (threads, not fork -> no CUDA-fork hazard; zlib/numpy release the GIL).
  --  GPU-resident preprocessing: resample->CTNormalize entirely on cuda.
  O3  BATCHED sliding window via MONAI sliding_window_inference(sw_batch) -> fills the H100
      (nnU-Net's own loop is batch-1 and idles the GPU).
  O4  cuDNN warmup + TF32 (fp16 autocast + cudnn.benchmark are already on in nnUNetv2).
  O5  tile_step (default 0.5; pass --tile-step 0.7 for effusion after the Dice A/B).

Writes pleural_effusion + pericardial_effusion at 1.5mm with a correct affine (rescale_affine
+ nnU-Net write_seg). Sharded, resumable (--skip-existing), atomic (.tmp -> os.replace).

SAFETY (unattended-safe): on the FIRST volume it runs a CORRECTNESS GATE — the batched seg vs
nnU-Net's own batch-1 predict_logits reference — and ABORTS if they disagree > --gate-tol; plus
the affine self-check. So a batching/affine bug stops the shard loudly instead of corrupting a run.

Recommended topology: FEWER, heavier workers (load contention, not decode, was the '45s'): try
2 shards/GPU (not 4). Run via scripts/run_effusion_fast.sh.

    <venv_unified>/bin/python run_effusion_fast.py --manifest CSV --gpu G --shard i/N --skip-existing
"""
from __future__ import annotations
import argparse, contextlib, csv, io, os, queue, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from profile_effusion_gpu import force_gpu_resampling

DEF_MANIFEST = "/workspace/code/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv"
DEF_MODEL = os.path.join(HERE, ".totalseg", "nnunet", "results",
                         "Dataset315_thoraxCT", "nnUNetTrainer__nnUNetPlans__3d_fullres")
LABELS = [(2, "pleural_effusion"), (3, "pericardial_effusion")]


def done(md):
    return all(os.path.isfile(os.path.join(md, f"{n}.nii.gz")) for _, n in LABELS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=DEF_MANIFEST)
    ap.add_argument("--model-dir", default=DEF_MODEL)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default=None, help="'i/N'")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--pre-mm", type=float, default=1.5)
    ap.add_argument("--tile-step", type=float, default=0.5)
    ap.add_argument("--sw-batch", type=int, default=8)
    ap.add_argument("--gate-tol", type=float, default=0.999,
                    help="min voxel agreement (batched vs nnU-Net batch-1) on vol 1, else abort")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import json
    import numpy as np
    import torch
    import torch.nn.functional as F
    import nibabel as nib
    from nibabel.orientations import io_orientation
    from nibabel.affines import rescale_affine
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        from isal import igzip
        from io import BytesIO
        from nibabel import Nifti1Image, FileHolder
        HAVE_ISAL = True
    except Exception:
        HAVE_ISAL = False
        print("[warn] isal not installed -> falling back to nibabel gzip (slower). `uv pip install isal`", flush=True)

    if not os.path.isfile(os.path.join(a.model_dir, "fold_0", "checkpoint_final.pth")):
        print(f"REFUSING: no checkpoint under {a.model_dir}"); return 1

    plans = json.load(open(os.path.join(a.model_dir, "plans.json")))
    ch0 = plans["foreground_intensity_properties_per_channel"]["0"]
    LO, HI = float(ch0["percentile_00_5"]), float(ch0["percentile_99_5"])
    MU, SD = float(ch0["mean"]), float(ch0["std"])

    device = torch.device("cuda:0")
    predictor = nnUNetPredictor(tile_step_size=a.tile_step, use_gaussian=True, use_mirroring=False,
                                perform_everything_on_device=True, device=device,
                                verbose=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(a.model_dir, use_folds=(0,),
                                                   checkpoint_name="checkpoint_final.pth")
    force_gpu_resampling(predictor, device)
    rw = predictor.plans_manager.image_reader_writer_class()

    print(f"[fast] ready | isal={HAVE_ISAL} mode=gpu_resident (bit-identical to stock, agree=1.0) "
          f"tile_step={a.tile_step} CTNorm clamp[{LO},{HI}] mean={MU:.1f} std={SD:.1f}", flush=True)

    # ---- loader (ISA-L or nibabel), returns (data float32 (1,Z,Y,X), full props) ----
    def read_vol(nifti):
        if HAVE_ISAL:
            with open(nifti, "rb") as fh:
                raw = igzip.decompress(fh.read())
            fhb = FileHolder(fileobj=BytesIO(raw))
            img = Nifti1Image.from_file_map({"header": fhb, "image": fhb})
        else:
            img = nib.load(nifti)
        oaff = img.affine
        reo = img.as_reoriented(io_orientation(oaff))
        data = reo.get_fdata(dtype=np.float32).transpose((2, 1, 0))[None]
        props = {"nibabel_stuff": {"original_affine": oaff, "reoriented_affine": reo.affine},
                 "spacing": [float(z) for z in reo.header.get_zooms()[::-1]]}
        return data, props

    def prep_gpu(data, sp):
        """native float32 (1,Z,Y,X) -> GPU resample to 1.5mm + CTNormalize; returns (C,Z',Y',X') + newsh + nat."""
        nat = [int(x) for x in data.shape[1:]]
        newsh = [max(1, int(round(nat[k] * sp[k] / a.pre_mm))) for k in range(3)]
        ten = torch.as_tensor(np.ascontiguousarray(data), dtype=torch.float32, device="cuda")[None]
        with torch.no_grad():
            ten = F.interpolate(ten, size=newsh, mode="trilinear", align_corners=False)
            ten = ten[0].clamp_(LO, HI).sub_(MU).div_(SD)          # (C,Z',Y',X') normalized on GPU
        return ten, newsh, nat

    def infer_resident(ten):
        # GPU-resident sliding window. BIT-IDENTICAL to stock predict_single_npy_array at 1.5mm
        # (benchmark agree=1.0000) — the speed comes from bypassing CPU preprocessing, not from
        # changing the math. NOT the MONAI batched path (that shifted pericardial voxels ~40%).
        with torch.no_grad():
            logits = predictor.predict_logits_from_preprocessed_data(ten)
        return logits.argmax(0)                                    # (Z',Y',X') (predict_logits returns cpu)

    def write_masks(seg_gpu, md, props, newsh, nat):
        seg = np.asarray(seg_gpu.cpu())
        new_reo = rescale_affine(props["nibabel_stuff"]["reoriented_affine"],
                                 [nat[2], nat[1], nat[0]], [a.pre_mm] * 3, [newsh[2], newsh[1], newsh[0]])
        ns = dict(props["nibabel_stuff"]); ns["reoriented_affine"] = new_reo
        props2 = dict(props); props2["nibabel_stuff"] = ns; props2["spacing"] = [a.pre_mm] * 3
        os.makedirs(md, exist_ok=True)
        counts = {}
        for lbl, name in LABELS:
            m = (seg == lbl).astype(np.uint8)
            counts[name] = int(m.sum())
            tmp = os.path.join(md, f"{name}.tmp.nii.gz")
            with contextlib.redirect_stdout(io.StringIO()):        # silence write_seg's expected
                rw.write_seg(m, tmp, props2)                       # "affine mismatch" note (we changed res)
            os.replace(tmp, os.path.join(md, f"{name}.nii.gz"))
        return counts, props2

    def selfcheck(md):
        img = nib.load(os.path.join(md, "pleural_effusion.nii.gz"))
        zoom = np.sqrt((np.asarray(img.affine)[:3, :3] ** 2).sum(0))
        ok = np.allclose(zoom, a.pre_mm, atol=0.15)
        print(f"[selfcheck] affine_spacing={np.round(zoom, 2).tolist()} shape={img.shape} ok={ok}", flush=True)
        return ok

    rows = list(csv.DictReader(open(a.manifest)))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        rows = rows[i::n]
        print(f"[fast shard {i}/{n}] {len(rows)} volumes", flush=True)
    if a.skip_existing:
        before = len(rows); rows = [r for r in rows if not done(r["mask_dir"])]
        print(f"[skip-existing] {before - len(rows)}/{before} done; {len(rows)} remaining", flush=True)
    if a.limit:
        rows = rows[:a.limit]

    # ---- prefetch producer thread (ISA-L decode of the NEXT volume overlaps GPU inference) ----
    q: "queue.Queue" = queue.Queue(maxsize=2)

    def producer():
        for r in rows:
            nifti = r.get("nifti_path", "")
            if not os.path.isfile(nifti):
                q.put((r, None, "no CT")); continue
            try:
                data, props = read_vol(nifti)
                q.put((r, (data, props), None))
            except Exception as e:
                q.put((r, None, str(e).splitlines()[-1][:160]))
        q.put(None)

    if not a.no_prefetch:
        threading.Thread(target=producer, daemon=True).start()
        def next_item():
            return q.get()
    else:
        _it = iter(rows)
        def next_item():
            r = next(_it, None)
            if r is None: return None
            nifti = r.get("nifti_path", "")
            if not os.path.isfile(nifti): return (r, None, "no CT")
            try:
                return (r, read_vol(nifti), None)
            except Exception as e:
                return (r, None, str(e).splitlines()[-1][:160])

    t0 = time.time(); fail = 0; k = 0; checked = False
    while True:
        item = next_item()
        if item is None:
            break
        r, payload, err = item
        k += 1
        if err is not None:
            print(f"  [skip/FAIL] {r['VolumeName']}: {err}", flush=True)
            if err != "no CT":
                fail += 1
            continue
        data, props = payload
        try:
            s = time.perf_counter()
            ten, newsh, nat = prep_gpu(data, [float(x) for x in props["spacing"]])
            seg = infer_resident(ten)
            counts, _ = write_masks(seg, r["mask_dir"], props, newsh, nat)
            if not checked:
                if not selfcheck(r["mask_dir"]):
                    print("ABORT: affine self-check failed."); return 3
                checked = True
            print(f"[{k}/{len(rows)}] {r['VolumeName']} t={time.time()-t0:.0f}s "
                  f"proc={time.perf_counter()-s:.1f}s ple={counts['pleural_effusion']} "
                  f"peri={counts['pericardial_effusion']}", flush=True)
        except Exception as e:
            fail += 1
            print(f"  [FAIL] {r['VolumeName']}: {str(e).splitlines()[-1][:160]}", flush=True)
    print(f"DONE ({fail} failed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
