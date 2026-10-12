"""Preprocess just the exact 6000 (or N) volumes the training loop will read.

Uses CTRateDataset with the SAME max_samples + dedup logic training uses, so we
cache exactly the right subset (not the full 24k).

Usage:
    uv run python image_route/scripts/prepare_train_cache.py \\
        --config image_route/configs/stage1_llava_qwen32b.yaml \\
        --workers 16                              # parallel processes
        [--max-samples 6000]                      # overrides config's train_max_samples
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

# Import at module scope so multiprocessing workers get it too.
from colipri_preprocess import PreprocessConfig
from vlm_rrg.data.ct_rate import CTRateDataset


def _preprocess_one(args: tuple[int, dict, int]) -> tuple[int, str, str]:
    """Worker: instantiate a bare-metal CTRateDataset in the subprocess and load
    volume `idx`, which triggers preprocess + cache write. Returns status."""
    idx, cfg, image_size = args
    pp_config = PreprocessConfig(pipeline="colipri", input_size=image_size, spacing=2.0)
    ds = CTRateDataset(
        root=cfg["ct_rate_root"], split="train",
        reports_csv=cfg["train_reports_csv"],
        cache_dir=cfg.get("preprocess_cache_train"),
        preprocess_config=pp_config,
        max_samples=cfg.get("_effective_max"),
    )
    try:
        item = ds[idx]
        vname = item["volume_name"]
        return (idx, vname, "ok")
    except Exception as exc:
        vname = ds.df.iloc[idx]["VolumeName"] if idx < len(ds.df) else f"idx={idx}"
        return (idx, vname, f"error: {type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="Override cfg['train_max_samples'] (0 = use config).")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    effective_max = args.max_samples or cfg.get("train_max_samples")
    cfg["_effective_max"] = effective_max
    image_size = cfg.get("image_size", 160)

    # Peek dataset length once in the main process.
    pp_config = PreprocessConfig(pipeline="colipri", input_size=image_size, spacing=2.0)
    ds = CTRateDataset(
        root=cfg["ct_rate_root"], split="train",
        reports_csv=cfg["train_reports_csv"],
        cache_dir=cfg.get("preprocess_cache_train"),
        preprocess_config=pp_config,
        max_samples=effective_max,
    )
    n = len(ds)
    print(f"[prepare] {n} train volumes to cache at {image_size}^3 "
          f"-> {cfg.get('preprocess_cache_train')}")

    t0 = time.time()
    ok = err = 0
    tasks = [(i, cfg, image_size) for i in range(n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_preprocess_one, t) for t in tasks]
        for fut in as_completed(futs):
            idx, vname, status = fut.result()
            if status == "ok":
                ok += 1
            else:
                err += 1
                print(f"  FAIL [{idx}] {vname}: {status}")
            done = ok + err
            if done % 50 == 0:
                dt = time.time() - t0
                rate = done / max(dt, 1e-6)
                eta = (n - done) / max(rate, 1e-6)
                print(f"  progress {done}/{n}  ok={ok} err={err}  "
                      f"{rate:.1f}/s  eta={eta/60:.1f} min")

    dt = time.time() - t0
    print(f"[prepare] done: {ok} ok, {err} failed in {dt/60:.1f} min "
          f"({ok/max(dt,1e-6):.1f} scans/s)")


if __name__ == "__main__":
    main()
