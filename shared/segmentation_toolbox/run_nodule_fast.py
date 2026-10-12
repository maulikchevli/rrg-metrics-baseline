#!/usr/bin/env python3
"""BLAZING-FAST GPU-native DLCS-De nodule DETECTION + SEGMENTATION pass over CT-RATE.

DLCS-De (scripted MONAI RetinaNet, DLCSD-mD.pt) is a DETECTOR (boxes). MeasureCT's
`geometry_driver.measure_nodules` needs a VOXEL MASK. This worker does BOTH in one pass:
  1. DETECT: RetinaNet sliding-window -> boxes + scores (wiring verified by run_nodule_smoke.py).
  2. SEGMENT (the team's stated design "box -> deterministic HU-threshold RECIST sizer"):
     for each confident box, HU-threshold the NATIVE CT inside the box, keep the connected
     component at the detection center, and paint a labeled voxel mask on the native grid.

OUTPUTS per study (NON-DESTRUCTIVE — never touches the TS `lung_nodules.nii.gz`, so the
DLCS-vs-TS val benchmark stays possible):
  * `dlcs_nodules.nii.gz`      uint8 labeled mask (label i+1 == detections[i]) on native RAS grid.
  * `nodule_detections.json`   LOSSLESS boxes+scores+long-axis + each det's `seg_label`. Lets
                               tomorrow re-threshold the SCORE operating point by a pure mask
                               relabel (keep labels with score>=t) — NO 24k CT re-read.

Contract (from run_nodule_smoke.py, verified against DLCSD-mD.pt):
  resample 0.703125 x 0.703125 x 1.25 mm (x,y,z RAS); clip[-1000,500] HU; per-volume z-score;
  RetinaNetDetector(score_thresh 0.02, nms 0.22, topk 1000, dets/img 150); sliding-window roi
  512x512x208, sw_device=cuda, aggregation on cpu. Boxes = xyzxyz in the RESAMPLED RAS voxel frame.

Segmentation defaults: threshold HU > -400 (solid-nodule / aerated-lung separator); segment
dets with score >= --seg-score (default 0.05, generous — filter later from the JSON); crop bounded
by the detected box (+pad) so bleed can't escape the box; center-CC isolation; box-fill fallback
for sub-threshold (e.g. ground-glass) detections so every confident box yields a mask. VISTA
lung-lobe bounding is deferred (the VISTA-vs-native grid alignment is still unverified).

H100 SATURATION (pipeline is CPU/IO-bound; GPU forward is a burst): ISA-L igzip decode + threaded
PREFETCH (decode vol N+1 while GPU runs vol N; threads not fork) + GPU-resident resample + TF32.
Saturate by OVERSUBSCRIBING workers/GPU (run_nodule_fast.sh). fp16 autocast OFF by default
(correctness first; scripted fp32 net) -> --amp to opt in.

Resumable (--skip-existing on the mask), atomic (.tmp -> os.replace). Unattended-safe: a vol-1
WIRING GATE aborts the shard loudly if the detector returns non-finite boxes or the mask affine
is wrong; a "first-K all-zero-detections" heuristic warns of a silent preprocessing bug.

    <venv_unified>/bin/python run_nodule_fast.py --manifest CSV --gpu G --shard i/N --skip-existing
"""
from __future__ import annotations
import argparse, csv, json, os, queue, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEF_MANIFEST = "/workspace/code/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv"
DEF_W = "/workspace/data/cache/measure_cache/nodule_models/DLCSD-mD.pt"
SPACING = [0.703125, 0.703125, 1.25]          # x,y,z  (Duke DLCS-De)
CLIP = (-1000.0, 500.0)
MASK_NAME = "dlcs_nodules.nii.gz"
JSON_NAME = "nodule_detections.json"


def done(md, mask_name=MASK_NAME):
    return os.path.isfile(os.path.join(md, mask_name))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=DEF_MANIFEST)
    ap.add_argument("--weights", default=DEF_W)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default=None, help="'i/N'")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--roi", default="512,512,208")
    ap.add_argument("--sw-batch", type=int, default=1, help="sliding-window batch (raise to fill VRAM; smoke used 1)")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--score-thresh", type=float, default=0.02, help="box-selector threshold; STORE all boxes above this")
    ap.add_argument("--norm", choices=["zscore_clip", "scale01"], default="zscore_clip",
                    help="zscore_clip=DLCS (clip+z-score); scale01=MONAI LUNA16 (ScaleIntensityRange->[0,1])")
    ap.add_argument("--clip", default="-1000,500", help="HU clip 'lo,hi' (DLCS -1000,500; LUNA16 -1024,300)")
    ap.add_argument("--nms", type=float, default=0.22)
    ap.add_argument("--dets-per-img", type=int, default=150)
    ap.add_argument("--seg-score", type=float, default=0.1, help="SEGMENT (paint a mask for) boxes with score>=this "
                    "(scores floor ~0.055 = junk anchors; real candidates >=0.1; PROVISIONAL until the val benchmark)")
    ap.add_argument("--seg-hu", type=float, default=-400.0, help="HU threshold: nodule/vessel > this vs aerated lung")
    ap.add_argument("--seg-pad", type=int, default=2, help="native-voxel padding around each box before thresholding")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (faster, may alter detections; OFF by default)")
    ap.add_argument("--mask-name", default=MASK_NAME)
    ap.add_argument("--json-name", default=JSON_NAME)
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    clip = tuple(float(x) for x in a.clip.split(","))

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import numpy as np
    import torch
    import torch.nn.functional as F
    import nibabel as nib
    from nibabel.orientations import io_orientation
    from scipy import ndimage as ndi
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    try:
        from isal import igzip
        from io import BytesIO
        from nibabel import Nifti1Image, FileHolder
        HAVE_ISAL = True
    except Exception:
        HAVE_ISAL = False
        print("[warn] isal not installed -> nibabel gzip (slower). `uv pip install isal`", flush=True)

    if not os.path.isfile(a.weights):
        print(f"REFUSING: weights not found: {a.weights}"); return 1

    device = torch.device("cuda:0")
    net = torch.jit.load(a.weights, map_location=device).eval()
    anchor_gen = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[2 ** i for i in range(3)],
        base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],   # MONAI LUNA16 std (num_anchors=3)
    )
    detector = RetinaNetDetector(network=net, anchor_generator=anchor_gen, debug=False)
    detector.set_box_selector_parameters(score_thresh=a.score_thresh, topk_candidates_per_level=1000,
                                         nms_thresh=a.nms, detections_per_img=a.dets_per_img)
    roi = [int(x) for x in a.roi.split(",")]
    detector.set_sliding_window_inferer(roi_size=roi, sw_batch_size=a.sw_batch, overlap=a.overlap,
                                        mode="constant", sw_device=device, device=torch.device("cpu"))
    detector.eval()
    bkey = getattr(detector, "target_box_key", "boxes")
    skey = getattr(detector, "pred_score_key", "labels_scores")
    print(f"[nod-fast] detector+seg ready | isal={HAVE_ISAL} roi={roi} sw_batch={a.sw_batch} amp={a.amp} "
          f"| store score>={a.score_thresh} seg score>={a.seg_score} seg_hu>{a.seg_hu}", flush=True)

    # ---- loader: -> (arr_ras float32 HU (X,Y,Z), spacing xyz, reo_affine 4x4) ----
    def read_vol(nifti):
        if HAVE_ISAL:
            with open(nifti, "rb") as fh:
                raw = igzip.decompress(fh.read())
            fhb = FileHolder(fileobj=BytesIO(raw))
            img = Nifti1Image.from_file_map({"header": fhb, "image": fhb})
        else:
            img = nib.load(nifti)
        reo = img.as_reoriented(io_orientation(img.affine))
        arr = np.ascontiguousarray(reo.get_fdata(dtype=np.float32))     # (X,Y,Z) RAS HU
        sp = [float(z) for z in reo.header.get_zooms()[:3]]             # x,y,z
        return arr, sp, np.asarray(reo.affine, dtype=float)

    def prep_gpu(arr, sp):
        """(X,Y,Z) RAS HU -> GPU resample to SPACING + clip + z-score. Returns (1,X',Y',Z') + newsh + nat."""
        nat = [int(arr.shape[k]) for k in range(3)]
        newsh = [max(1, int(round(nat[k] * sp[k] / SPACING[k]))) for k in range(3)]
        ten = torch.as_tensor(arr, device=device)[None, None]          # (1,1,X,Y,Z)
        with torch.no_grad():
            ten = F.interpolate(ten, size=newsh, mode="trilinear", align_corners=False)
            ten = ten.clamp_(clip[0], clip[1])
            if a.norm == "scale01":
                ten = ten.sub_(clip[0]).div_(clip[1] - clip[0])        # ScaleIntensityRange -> [0,1] (MONAI LUNA16)
            else:
                ten = (ten - ten.mean()) / (ten.std() + 1e-8)          # per-volume z-score (DLCS)
        return ten[0], newsh, nat                                      # (1,X',Y',Z') on GPU

    def detect(img_gpu):
        with torch.no_grad():
            if a.amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    dets = detector([img_gpu], use_inferer=True)
            else:
                dets = detector([img_gpu], use_inferer=True)
        d = dets[0]
        box = np.asarray(d[bkey].detach().cpu(), dtype=float)          # (N,6) xyzxyz resampled-voxel
        scores = (np.asarray(d[skey].detach().cpu(), dtype=float) if skey in d else np.zeros(len(box)))
        return box, scores

    def segment(arr, dets):
        """Paint a labeled native-grid mask from the detection records (sorted high->low score).
        Each segmented det gets `seg_label` (1..K); higher-score dets win overlaps."""
        nat = arr.shape
        mask = np.zeros(nat, dtype=np.uint8)
        lbl = 0
        for det in dets:                                               # already score-descending
            if det["score"] < a.seg_score or lbl >= 254:
                det["seg_label"] = 0
                continue
            bn = np.asarray(det["box_native_ras_xyzxyz"], dtype=float)
            lo = [max(0, int(np.floor(bn[k])) - a.seg_pad) for k in range(3)]
            hi = [min(nat[k], int(np.ceil(bn[3 + k])) + a.seg_pad) for k in range(3)]
            if any(hi[k] <= lo[k] for k in range(3)):
                det["seg_label"] = 0; continue
            crop = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            binar = crop > a.seg_hu
            ctr = [int(round(det["center_native_ras_xyz"][k])) - lo[k] for k in range(3)]
            ctr = [min(max(0, ctr[k]), crop.shape[k] - 1) for k in range(3)]
            sub = None
            if binar.any():
                cc, n = ndi.label(binar)
                cid = cc[ctr[0], ctr[1], ctr[2]]
                if cid == 0:                                           # center below threshold -> largest CC in box
                    sizes = ndi.sum(np.ones_like(cc), cc, index=np.arange(1, n + 1))
                    cid = int(np.argmax(sizes)) + 1
                sub = (cc == cid)
            if sub is None or not sub.any():                           # GGO / sub-threshold -> box fill fallback
                sub = np.ones(crop.shape, dtype=bool)
            lbl += 1
            region = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            paint = sub & (region == 0)                                # don't overwrite a higher-score nodule
            region[paint] = lbl
            det["seg_label"] = lbl
        return mask, lbl

    def build_dets(box, scores, newsh, nat):
        sp = np.array(SPACING)
        scale = np.array([nat[k] / max(1, newsh[k]) for k in range(3)])
        out = []
        for bx, sc in sorted(zip(box, scores), key=lambda z: -z[1]):
            ext_mm = np.abs(bx[3:6] - bx[0:3]) * sp
            bn = bx.copy(); bn[0:3] = bx[0:3] * scale; bn[3:6] = bx[3:6] * scale
            ctr = (bn[0:3] + bn[3:6]) / 2.0
            out.append({
                "score": float(sc),
                "box_resampled_xyzxyz": [float(v) for v in bx],
                "box_native_ras_xyzxyz": [float(v) for v in bn],
                "center_native_ras_xyz": [float(v) for v in ctr],
                "extent_mm_xyz": [float(v) for v in ext_mm],
                "long_axis_mm": float(ext_mm.max()),
                "seg_label": 0,
            })
        return out

    def write_outputs(md, mask, reo_aff, rec, mask_name, json_name):
        import numpy as np
        os.makedirs(md, exist_ok=True)
        tmp_m = os.path.join(md, mask_name + ".tmp.nii.gz")
        nib.save(nib.Nifti1Image(mask, reo_aff), tmp_m)
        os.replace(tmp_m, os.path.join(md, mask_name))
        tmp_j = os.path.join(md, json_name + ".tmp")
        with open(tmp_j, "w") as f:
            json.dump(rec, f)
        os.replace(tmp_j, os.path.join(md, json_name))

    # ---- rows / shard / skip ----
    rows = list(csv.DictReader(open(a.manifest)))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        rows = rows[i::n]
        print(f"[shard {i}/{n}] {len(rows)} volumes", flush=True)
    if a.skip_existing:
        before = len(rows); rows = [r for r in rows if not done(r["mask_dir"], a.mask_name)]
        print(f"[skip-existing] {before - len(rows)}/{before} done; {len(rows)} remaining", flush=True)
    if a.limit:
        rows = rows[:a.limit]

    # ---- prefetch producer (ISA-L decode of the NEXT volume overlaps GPU inference) ----
    q: "queue.Queue" = queue.Queue(maxsize=2)

    def producer():
        for r in rows:
            nifti = r.get("nifti_path", "")
            if not os.path.isfile(nifti):
                q.put((r, None, "no CT")); continue
            try:
                q.put((r, read_vol(nifti), None))
            except Exception as e:
                q.put((r, None, str(e).splitlines()[-1][:160]))
        q.put(None)

    if not a.no_prefetch:
        threading.Thread(target=producer, daemon=True).start()
        next_item = q.get
    else:
        _it = iter(rows)
        def next_item():
            r = next(_it, None)
            if r is None:
                return None
            nifti = r.get("nifti_path", "")
            if not os.path.isfile(nifti):
                return (r, None, "no CT")
            try:
                return (r, read_vol(nifti), None)
            except Exception as e:
                return (r, None, str(e).splitlines()[-1][:160])

    t0 = time.time(); fail = 0; k = 0; gated = False; zero_streak = 0; tot_det = 0
    while True:
        item = next_item()
        if item is None:
            break
        r, payload, err = item
        k += 1
        if err is not None:
            print(f"  [skip/FAIL] {r.get('VolumeName','?')}: {err}", flush=True)
            if err != "no CT":
                fail += 1
            continue
        arr, sp, reo_aff = payload
        try:
            s = time.perf_counter()
            img_gpu, newsh, nat = prep_gpu(arr, sp)
            box, scores = detect(img_gpu)

            # ---- vol-1 WIRING GATE ----
            if not gated:
                if box.ndim != 2 or (box.size and box.shape[1] != 6) or not np.isfinite(box).all():
                    print(f"ABORT: vol-1 gate failed — box shape={box.shape} finite={np.isfinite(box).all()}")
                    return 3

            dets = build_dets(box, scores, newsh, nat)
            mask, nseg = segment(arr, dets)
            rec = {
                "volume": r.get("VolumeName", ""), "nifti_path": r.get("nifti_path", ""),
                "mask_dir": r.get("mask_dir", ""), "model": "DLCSD-mD",
                "spacing_resampled_xyz": SPACING, "resampled_shape_xyz": [int(v) for v in newsh],
                "native_ras_shape_xyz": [int(v) for v in nat],
                "reoriented_affine": [[float(v) for v in row] for row in reo_aff],
                "clip_hu": list(clip), "norm": a.norm, "seg_hu": a.seg_hu, "seg_score": a.seg_score,
                "score_thresh_selector": a.score_thresh, "nms_thresh": a.nms, "roi": roi,
                "n_detections": len(dets), "n_segmented": nseg,
                "proc_sec": round(time.perf_counter() - s, 2), "detections": dets,
            }
            write_outputs(r["mask_dir"], mask, reo_aff, rec, a.mask_name, a.json_name)

            if not gated:
                chk = nib.load(os.path.join(r["mask_dir"], a.mask_name))
                zoom = np.sqrt((np.asarray(chk.affine)[:3, :3] ** 2).sum(0))
                if not np.allclose(zoom, sp, atol=0.05):
                    print(f"ABORT: mask affine spacing {np.round(zoom,3).tolist()} != native {np.round(sp,3).tolist()}")
                    return 3
                print(f"[gate OK] vol-1 verified: {len(dets)} boxes, {nseg} segmented, mask spacing ok.", flush=True)
                gated = True

            tot_det += len(dets)
            zero_streak = zero_streak + 1 if len(dets) == 0 else 0
            if zero_streak == 20:
                print("[warn] first 20 processed volumes had ZERO detections — possible preprocessing "
                      "bug (HU/orientation). Continuing (outputs are non-destructive).", flush=True)
            top = dets[0]["long_axis_mm"] if dets else 0.0
            print(f"[{k}/{len(rows)}] {rec['volume']} shape@0.7mm={tuple(newsh)} t={time.time()-t0:.0f}s "
                  f"proc={rec['proc_sec']:.1f}s dets={len(dets)} seg={nseg} top_long_mm={top:.1f}", flush=True)
        except Exception as e:
            fail += 1
            print(f"  [FAIL] {r.get('VolumeName','?')}: {str(e).splitlines()[-1][:160]}", flush=True)
    print(f"DONE ({k} processed, {tot_det} total detections, {fail} failed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
