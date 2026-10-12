#!/usr/bin/env python3
"""VISTA-3D anatomy segmentation pipeline for MeasureCT.

Replaces the slow TotalSegmentator `total` (104-organ) CPU grind with VISTA-3D
on GPU. Wraps VISTA's OWN validated MONAI-bundle batch inference (we do NOT
reimplement its model/transforms) and adds the three things it doesn't do:

  1. STAGE   scattered manifest CTs  -> a flat input_dir VISTA can batch over
  2. INFER   torchrun monai.bundle   -> one multilabel .nii.gz per input (GPU)
  3. SPLIT   multilabel              -> <mask_dir>/<organ>.nii.gz  (vista_adapter)

Resume-safe (skip-existing on aorta.nii.gz). Effusion + screening-nodules stay on
TS (separate small subtasks); this pipeline only replaces the anatomy bottleneck.

Runs on the GPU box in the VISTA venv (see setup_vista_venv.sh). Modes:
    --dry           plan only (stage nothing, print the torchrun command)
    --smoke N       do N volumes end-to-end then stop  (ALWAYS run this first)
    (default)       full manifest, skip-existing
"""
from __future__ import annotations
import argparse, csv, glob, os, shutil, subprocess, sys
import vista_adapter as VA


def _reset_dir(d: str):
    """Wipe + recreate a staging dir so a run sees EXACTLY what we stage into it."""
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)


def _vol_stem(volume_name: str) -> str:
    return volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name


def _ml_path(ml_dir: str, stem: str) -> str:
    """Where the bundle writes a study's multilabel under a (shared) output dir."""
    return os.path.join(ml_dir, stem, f"{stem}_trans.nii.gz")


def load_todo(manifest: str, skip_existing: bool, multilabel_dir: str | None = None):
    rows = list(csv.DictReader(open(manifest)))
    todo = []
    for r in rows:
        if not r.get("nifti_path") or not os.path.isfile(r["nifti_path"]):
            continue
        if skip_existing:
            stem = _vol_stem(r["VolumeName"])
            # multilabel mode: a study is "done" when its ONE multilabel exists (persistent,
            # shared across restarts -> real resume). Legacy mode: the per-organ aorta.nii.gz.
            done = (os.path.isfile(_ml_path(multilabel_dir, stem)) if multilabel_dir
                    else os.path.isfile(os.path.join(r["mask_dir"], "aorta.nii.gz")))
            if done:
                continue
        todo.append(r)
    return rows, todo


def stage(todo, input_dir: str):
    """Symlink each CT into a flat input_dir as <stem>.nii.gz; return stem->mask_dir."""
    os.makedirs(input_dir, exist_ok=True)
    stem2mask = {}
    for r in todo:
        stem = _vol_stem(r["VolumeName"])
        link = os.path.join(input_dir, stem + ".nii.gz")
        if not os.path.islink(link) and not os.path.exists(link):
            os.symlink(os.path.abspath(r["nifti_path"]), link)
        stem2mask[stem] = r["mask_dir"]
    return stem2mask


def bundle_cmd(nproc: int, input_dir: str, output_dir: str) -> list:
    """The bundle's batch inference command.

    nproc<=1 -> the bundle's OWN documented NON-distributed invocation (inference.json +
    batch_inference.json, no torchrun, no DDP/NCCL/DistributedSampler — see the upstream
    scripts/test_batch_inference.sh). Inference needs no gradient sync, so one single-GPU
    worker per GPU over disjoint shards is the recommended full-run path (run_vista_seg_parallel.sh).

    nproc>1 -> the DDP path: mgpu_inference.json under torchrun (kept for a single 3-GPU
    launch). `--standalone` picks a RANDOM free rendezvous port so concurrent torchruns
    never collide on the default 29500. Invoked as `<venv-python> -m torch.distributed.run`
    so it resolves from the VISTA venv regardless of PATH."""
    io = _io_overrides()
    if nproc <= 1:
        cfgs = os.environ.get("VISTA_CONFIGS",
                              "['configs/inference.json','configs/batch_inference.json']")
        return [sys.executable, "-m", "monai.bundle", "run",
                f"--config_file={cfgs}", f"--input_dir={input_dir}", f"--output_dir={output_dir}", *io]
    cfgs = os.environ.get("VISTA_CONFIGS",
                          "['configs/inference.json','configs/batch_inference.json','configs/mgpu_inference.json']")
    return [sys.executable, "-m", "torch.distributed.run",
            "--standalone", f"--nproc_per_node={nproc}", "-m", "monai.bundle", "run",
            f"--config_file={cfgs}", f"--input_dir={input_dir}", f"--output_dir={output_dir}", *io]


def _io_overrides() -> list:
    """Data-I/O tuning (the pipeline is I/O-bound, not GPU-bound). Overridable via env.

    - output_dtype uint8: the multilabel is a LABEL map (ints 0..132 + a 255 nan-fill),
      but the bundle default saves float32 -> 4x the bytes + 4x the gzip on every write
      AND on the reread-to-split. uint8 cuts that path 4x. (VISTA_OUT_DTYPE=int16 for the
      cautious; =float32 to disable.)
    NOTE on num_workers: the bundle's preprocessing runs EnsureTyped(device=cuda) INSIDE
    the dataloader, so num_workers>0 forks CUDA-touching workers -> "Cannot re-initialize
    CUDA in forked subprocess" and ZERO outputs. Keep it 0; parallelism already comes from
    the N independent processes (run_vista_seg_parallel.sh). Only raise VISTA_NUM_WORKERS
    if you ALSO move preprocessing off the GPU (EnsureTyped device=cpu).
    """
    ov = []
    dt = os.environ.get("VISTA_OUT_DTYPE", "uint8")
    if dt and dt != "float32":
        ov.append(f"--output_dtype=$np.{dt}")
    nw = os.environ.get("VISTA_NUM_WORKERS", "0")   # 0 = safe (GPU preprocessing forbids fork)
    if str(nw) != "0":
        ov.append(f"--dataloader#num_workers={nw}")
    return ov


def find_output(output_dir: str, stem: str):
    """VISTA/MONAI SaveImage naming varies (stem/, _seg, _trans...); match by stem."""
    hits = sorted(glob.glob(os.path.join(output_dir, "**", f"*{stem}*.nii.gz"), recursive=True))
    return hits[0] if hits else None


def _index_outputs(output_dir: str) -> dict:
    """One recursive walk -> {stem: path}. The bundle writes output_dir/<stem>/<stem>_trans.nii.gz
    (see upstream scripts/test_batch_inference.sh), so the parent-dir name IS the stem. Indexing
    once avoids an O(n^2) per-stem recursive glob when splitting an 8k-volume shard."""
    index = {}
    for p in glob.glob(os.path.join(output_dir, "**", "*.nii.gz"), recursive=True):
        index.setdefault(os.path.basename(os.path.dirname(p)), p)
    return index


def split_outputs(stem2mask: dict, output_dir: str, extras: bool):
    index = _index_outputs(output_dir)
    done = fail = 0
    for stem, mask_dir in stem2mask.items():
        out = index.get(stem) or find_output(output_dir, stem)  # fallback for odd naming
        if not out:
            print(f"  [MISS] no VISTA output for {stem}", flush=True); fail += 1; continue
        try:
            VA.split_vista_multilabel(out, mask_dir, extras=extras)
            done += 1
        except Exception as e:
            print(f"  [FAIL] split {stem}: {str(e).splitlines()[-1][:80]}", flush=True); fail += 1
    return done, fail


def _split_one(task):
    out, mask_dir, extras = task
    try:
        VA.split_vista_multilabel(out, mask_dir, extras=extras)
        return True
    except Exception as e:
        return f"FAIL {os.path.basename(os.path.dirname(out))}: {str(e).splitlines()[-1][:80]}"


def split_existing(manifest: str, stage_base: str, extras: bool, workers: int, only_missing: bool):
    """CPU-only: split multilabels ALREADY produced under stage_base (e.g. a crashed/killed run's
    p<N>/w*/output tree) into per-organ masks — so their GPU work isn't thrown away on relaunch.
    Maps each multilabel to its mask_dir via the manifest (stem = parent-dir name = VolumeName)."""
    from concurrent.futures import ProcessPoolExecutor
    stem2mask = {_vol_stem(r["VolumeName"]): r["mask_dir"] for r in csv.DictReader(open(manifest))}
    outs = glob.glob(os.path.join(stage_base, "**", "*_trans.nii.gz"), recursive=True)
    tasks, seen = [], set()
    for out in outs:
        stem = os.path.basename(os.path.dirname(out))
        md = stem2mask.get(stem)
        if not md or stem in seen:
            continue
        seen.add(stem)
        if only_missing and os.path.isfile(os.path.join(md, "aorta.nii.gz")):
            continue
        tasks.append((out, md, extras))
    print(f"[split-only] {len(outs)} multilabels under {stage_base} -> {len(tasks)} to split "
          f"({workers} workers){' [only-missing]' if only_missing else ''}", flush=True)
    done = fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_split_one, tasks, chunksize=4), 1):
            if r is True:
                done += 1
            else:
                fail += 1; print("  " + r, flush=True)
            if i % 1000 == 0:
                print(f"[split-only] {i}/{len(tasks)} ...", flush=True)
    print(f"[split-only] DONE: {done} split ok, {fail} failed -> per-organ masks written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--vista-repo", default=os.environ.get("VISTA_REPO", ""),
                    help="path to cloned Project-MONAI/VISTA/vista3d (has configs/)")
    ap.add_argument("--stage-base", default=os.environ.get("VISTA_STAGE", "/workspace/data/cache/vista_stage"))
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                    help="regenerate ALL studies, overwriting existing masks (e.g. replace TS "
                         "anatomy with VISTA for a consistent set). Bundle-level output resume "
                         "still applies, so this stays resume-safe within a run.")
    ap.add_argument("--extras", action="store_true", help="also emit VISTA tumor classes")
    ap.add_argument("--smoke", type=int, default=0, help="do N volumes then stop")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--split-only", action="store_true",
                    help="NO inference (no GPU): split multilabels already under --stage-base into "
                         "per-organ masks, so a crashed run's GPU work is preserved before relaunch.")
    ap.add_argument("--split-workers", type=int, default=32, help="CPU processes for --split-only")
    ap.add_argument("--only-missing", action="store_true",
                    help="with --split-only, skip studies that already have masks (don't overwrite)")
    ap.add_argument("--multilabel-dir", default=os.environ.get("VISTA_ML_DIR", ""),
                    help="MULTILABEL MODE: write ONE multilabel .nii.gz per study to this SHARED "
                         "persistent dir (no 25-file split; resume = multilabel exists). All parallel "
                         "workers share it (disjoint studies -> safe).")
    a = ap.parse_args()
    a.no_split = bool(a.multilabel_dir)   # multilabel mode never splits

    if a.split_only:
        split_existing(a.manifest, a.stage_base, a.extras, a.split_workers, a.only_missing)
        return

    if not a.vista_repo or not os.path.isdir(os.path.join(a.vista_repo, "configs")):
        sys.exit(f"REFUSING: --vista-repo must point at VISTA/vista3d (with configs/); got '{a.vista_repo}'")

    n_gpus = max(1, len([g for g in a.gpus.split(",") if g != ""]))
    _, todo = load_todo(a.manifest, a.skip_existing, a.multilabel_dir or None)
    if a.smoke:
        todo = todo[:a.smoke]
        # Smoke must be HERMETIC: its own stage dirs, wiped each run, so the bundle's
        # build_input_list (which scans the WHOLE input_dir) sees EXACTLY these volumes.
        # The shared "input/" dir accumulates symlinks across resumed full runs, which
        # would otherwise silently balloon a "SMOKE=1" test into many volumes.
        input_dir = os.path.join(a.stage_base, "smoke_input")
        output_dir = os.path.join(a.stage_base, "smoke_output")
        _reset_dir(input_dir); _reset_dir(output_dir)
    else:
        input_dir = os.path.join(a.stage_base, "input")
        # RESET the input dir every launch. `todo` is already only-remaining (load_todo skips
        # studies whose multilabel exists), so a clean stage = EXACTLY the remaining volumes.
        # Reusing the dir accumulated stale symlinks across relaunches (each resume piled its
        # whole shard on top of the last), ballooning it to ~9k inputs; the bundle scans the
        # WHOLE input_dir and its output-skip did NOT reliably recognize our nested
        # <stem>/<stem>_trans.nii.gz outputs, so it RE-segmented finished studies (net progress
        # froze, stems written twice). Wiping first makes the bundle physically unable to touch
        # done work — resume correctness no longer depends on the bundle's skip logic.
        _reset_dir(input_dir)
        # multilabel mode: ONE shared persistent output dir (the deliverable, resume anchor);
        # legacy mode: per-(stage_base) scratch output that later gets split into masks.
        output_dir = a.multilabel_dir if a.multilabel_dir else os.path.join(a.stage_base, "output")
    print(f"[vista-seg] to segment: {len(todo)} volumes | stage={a.stage_base} | gpus={a.gpus}"
          f"{' | SMOKE '+str(a.smoke) if a.smoke else ''}", flush=True)
    if not todo:
        print("[vista-seg] nothing to do (all masks present)."); return

    stem2mask = stage(todo, input_dir)
    # Never launch more ranks than volumes: mgpu_inference.json builds a MONAI
    # DistributedSampler(even_divisible=False) that raises "the dataset length is less
    # than the number of participating ranks" whenever #GPUs > #volumes — exactly what
    # `SMOKE=1 ... "0,1,2"` hit (1 volume, 3 ranks). Clamp so 1 volume -> 1 rank.
    nproc = max(1, min(n_gpus, len(stem2mask)))
    if nproc < n_gpus:
        print(f"[vista-seg] clamping to {nproc} GPU(s): {len(stem2mask)} volume(s) < {n_gpus} GPUs", flush=True)
    cmd = bundle_cmd(nproc, input_dir, output_dir)
    print("[vista-seg] inference:", " ".join(cmd), flush=True)
    if a.dry:
        print("[DRY] staged", len(stem2mask), "CTs; would run the above in", a.vista_repo); return

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus)
    # Neutralize VISTA's per-patch torch.cuda.empty_cache() (vista3d.py:443 etc.): it forces a
    # full GPU sync every sliding-window patch (~27x/vol) — serializing CPU<->GPU (~2x slower
    # single-process, measured) AND thrashing the CUDA driver malloc lock across the parallel
    # workers (GPU idle at 0%, ~217s/vol). Injected via a sitecustomize shim on PYTHONPATH so
    # we don't edit installed packages. ZERO-RISK to output. Disable with VISTA_NO_EMPTY_CACHE=0.
    if os.environ.get("VISTA_NO_EMPTY_CACHE", "1") == "1":
        shim = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vista_noec")
        env["PYTHONPATH"] = shim + os.pathsep + env.get("PYTHONPATH", "")
        env["VISTA_NO_EMPTY_CACHE"] = "1"
    r = subprocess.run(cmd, cwd=a.vista_repo, env=env)
    if r.returncode != 0:
        sys.exit(f"VISTA inference exited {r.returncode}")

    if a.no_split:
        print(f"[vista-seg] multilabel mode: {len(stem2mask)} multilabels in {output_dir} (no split)", flush=True)
        return
    done, fail = split_outputs(stem2mask, output_dir, a.extras)
    print(f"[vista-seg] split {done} ok, {fail} failed -> per-organ masks in each mask_dir", flush=True)


if __name__ == "__main__":
    main()
