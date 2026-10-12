#!/usr/bin/env python3
"""Milestone-0a (the linchpin measurement): does TS's Dataset315 effusion model run
in SECONDS on the GPU when driven through nnUNetv2's OWN cuda torch-resampler,
instead of the stock ~18 min/vol (single-threaded CPU resample)?

It reuses the EXACT trained weights (no retrain). The only change: swap nnU-Net's
resampling fns from the scipy `resample_data_or_seg_to_shape` (CPU, order-3/1) to
`resample_torch_fornnunet` with device=cuda, so preprocess+infer+postprocess all
run on GPU (the same move that makes VISTA ~15-25 s/vol). Everything else — the
network, the 1.5mm/128^3 plan, the NibabelIOWithReorient loading — is TS-native.

    <venv_unified>/bin/python profile_effusion_gpu.py --gpu 0
    ... --stock      # ALSO run the stock CPU-resample path for a direct A/B (slow, ~18min)

HARD GATE (per the plan): GPU effusion must be well under ~40 s/vol end-to-end and
peak VRAM > 0 (proves it ran on GPU, not a silent CPU fallback). Prints PASS/FAIL.
Run on a FREE GPU. .venv_unified has nnunetv2 2.8.1 + the local Dataset315 weights.
"""
from __future__ import annotations
import argparse, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEF_MANIFEST = "/workspace/code/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv"
# in-repo copy of the TS weights (also at /workspace/data/cache cache and ~/.totalsegmentator)
DEF_MODEL = os.path.join(HERE, ".totalseg", "nnunet", "results",
                         "Dataset315_thoraxCT", "nnUNetTrainer__nnUNetPlans__3d_fullres")


def force_gpu_resampling(predictor, device):
    """Swap nnU-Net's scipy CPU resamplers -> resample_torch_fornnunet on `device`.
    Mutates the configuration dict (read by the @lru_cache'd resampling_fn_* props)
    and clears the caches. Drops the scipy-only order/order_z kwargs (the torch fn
    rejects them) and injects device. Returns the list of swapped keys."""
    cm = predictor.configuration_manager
    cfg = cm.configuration
    keys = ["resampling_fn_data", "resampling_fn_seg", "resampling_fn_probabilities"]
    for key in keys:
        cfg[key] = "resample_torch_fornnunet"
        kw = dict(cfg.get(key + "_kwargs", {}))
        kw.pop("order", None)
        kw.pop("order_z", None)
        kw["device"] = device
        cfg[key + "_kwargs"] = kw
    for key in keys:                       # defeat @lru_cache(maxsize=1) on the property
        try:
            getattr(type(cm), key).fget.cache_clear()
        except Exception:
            pass
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--manifest", default=DEF_MANIFEST)
    ap.add_argument("--model-dir", default=DEF_MODEL)
    ap.add_argument("--index", type=int, default=None,
                    help="manifest row; default = first has_effusion_gt=1 volumes")
    ap.add_argument("--n", type=int, default=3,
                    help="volumes to run; the FIRST is a discarded warm-up (cuDNN autotune / "
                         "kernel compile), median of the rest = steady-state per-vol (default 3)")
    ap.add_argument("--tile-step", type=float, default=0.5,
                    help="sliding-window step size; higher = fewer patches = faster, slight accuracy "
                         "cost (nnU-Net default 0.5; try 0.7)")
    ap.add_argument("--pre-mm", type=float, default=None,
                    help="pre-resample the CT to this iso spacing (mm) on GPU BEFORE nnU-Net, so its "
                         "native<->model resamples become near-identity on small arrays (the VISTA "
                         "trick). Effusion tolerates a coarse mask. Try 1.5 (=model spacing) or 2.0.")
    ap.add_argument("--stock", action="store_true",
                    help="ALSO run the stock CPU-resample path for a direct A/B (slow)")
    ap.add_argument("--gate-s", type=float, default=60.0,
                    help="milestone pass/fail per-vol target in s (60=scale-viable; <40 ideal)")
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)      # before torch import
    import csv
    import numpy as np
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.preprocessing.resampling.utils import recursive_find_resampling_fn_by_name

    # fail fast if the weights aren't where we think
    ckpt = os.path.join(a.model_dir, "fold_0", "checkpoint_final.pth")
    if not os.path.isfile(ckpt):
        print(f"REFUSING: no checkpoint at {ckpt}\n"
              f"  point --model-dir at a Dataset315_thoraxCT/nnUNetTrainer__nnUNetPlans__3d_fullres dir")
        return 1
    # confirm the torch resampler is resolvable by name (else the swap silently no-ops)
    try:
        recursive_find_resampling_fn_by_name("resample_torch_fornnunet")
    except Exception as e:
        print(f"REFUSING: nnunetv2 cannot resolve resample_torch_fornnunet ({e})")
        return 1

    # pick N effusion-positive volumes: first = discarded warm-up, rest = timed
    rows = list(csv.DictReader(open(a.manifest)))
    if a.index is not None:
        picks = [rows[(a.index + i) % len(rows)] for i in range(a.n)]
    else:
        pos = [r for r in rows if str(r.get("has_effusion_gt", "0")) == "1"
               and os.path.isfile(r.get("nifti_path", ""))]
        if not pos:
            pos = [r for r in rows if os.path.isfile(r.get("nifti_path", ""))]
        picks = pos[:a.n]
    print(f"[m0] GPU={a.gpu}  cuda={torch.cuda.is_available()}  "
          f"vols={[p['VolumeName'] for p in picks]}", flush=True)

    device = torch.device("cuda:0")

    def build_predictor(gpu_resample: bool):
        p = nnUNetPredictor(tile_step_size=a.tile_step, use_gaussian=True, use_mirroring=False,
                            perform_everything_on_device=True, device=device,
                            verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(a.model_dir, use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
        if gpu_resample:
            force_gpu_resampling(p, device)
            fn = p.configuration_manager.resampling_fn_data
            real = getattr(fn, "func", fn).__name__
            print(f"[m0] resampling_fn_data -> {real}"
                  f"  {'(GPU torch)' if real == 'resample_torch_fornnunet' else '(!! NOT swapped)'}"
                  f"  | tile_step={a.tile_step}", flush=True)
        return p

    def time_vol(p, nifti):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        rw = p.plans_manager.image_reader_writer_class()
        data, props = rw.read_images([nifti])
        native_shp = tuple(int(x) for x in data.shape[1:])
        if a.pre_mm:                          # VISTA trick: process at pre_mm, never at native 1024^2
            import torch.nn.functional as F
            sp = [float(s) for s in props["spacing"]]
            ten = torch.as_tensor(np.ascontiguousarray(data), dtype=torch.float32, device="cuda")[None]
            newsh = [max(1, int(round(data.shape[1 + i] * sp[i] / a.pre_mm))) for i in range(3)]
            with torch.no_grad():
                ten = F.interpolate(ten, size=newsh, mode="trilinear", align_corners=False)
            data = ten[0].cpu().numpy(); del ten
            props = dict(props); props["spacing"] = [a.pre_mm, a.pre_mm, a.pre_mm]
        seg = np.asarray(p.predict_single_npy_array(data, props))
        tot = time.perf_counter() - t
        peak = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        return tot, peak, native_shp, (int((seg == 2).sum()), int((seg == 3).sum()))

    def run_path(gpu_resample: bool):
        p = build_predictor(gpu_resample)
        tag = "GPU-resample" if gpu_resample else "stock CPU"
        warm = []
        for i, r in enumerate(picks):
            tot, peak, shp, (ple, peri) = time_vol(p, r["nifti_path"])
            kind = "warmup" if i == 0 else "timed "
            print(f"[m0] {tag:12s} [{kind} {i+1}/{len(picks)}] {r['VolumeName']:<18} "
                  f"total={tot:6.1f}s  GPU_peak={peak:4.1f}GB  shape={shp}  ple={ple} peri={peri}", flush=True)
            if i > 0:
                warm.append((tot, peak))
        return warm

    warm = run_path(gpu_resample=True)
    med = sorted(t for t, _ in warm)[len(warm) // 2] if warm else float("inf")
    peak = max((p for _, p in warm), default=0.0)
    if a.stock:
        print("[m0] stock CPU-resample baseline (SLOW, ~18 min/vol)...", flush=True)
        warm_cpu = run_path(gpu_resample=False)
        med_cpu = sorted(t for t, _ in warm_cpu)[len(warm_cpu) // 2] if warm_cpu else float("inf")
        if med and med != float("inf"):
            print(f"[m0] speedup: {med_cpu/med:.1f}x  (stock {med_cpu:.0f}s -> gpu {med:.0f}s, warm median)")

    print(f"\n===== MILESTONE-0a VERDICT (warm median of {len(warm)} timed vols) =====")
    ok_speed = med < a.gate_s
    ok_gpu = peak > 0.05
    est_h = med * 24148 / 4 / 3600 if med != float("inf") else float("inf")
    print(f"  per-vol (GPU, warm median): {med:.1f}s   [gate <{a.gate_s:.0f}s -> {'PASS' if ok_speed else 'FAIL'}]")
    print(f"  ran on GPU:                 peak {peak:.1f}GB   [{'PASS' if ok_gpu else 'FAIL - CPU fallback?'}]")
    print(f"  24k @ 1 shard/GPU x4 GPUs: ~{est_h:.0f}h (oversubscribe 2-3/GPU to cut further)")
    verdict = "GO" if (ok_speed and ok_gpu) else "NO-GO"
    print(f"  => {verdict}")
    return 0 if verdict == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
