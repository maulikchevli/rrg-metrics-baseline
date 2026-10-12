"""Preprocess a CT-RATE split (train or validation) to disk at the configured
image_size. Uses CTRateDataset with the SAME dedup + max_samples logic training
or eval will use, so the cache matches what the model will actually read.

Usage:
    uv run python image_route/scripts/prepare_ctrate_cache.py \\
        --config image_route/configs/stage1_llava_qwen32b.yaml \\
        --split train \\
        --workers 16 \\
        [--max-samples N]              # overrides config's {split}_max_samples

    uv run python image_route/scripts/prepare_ctrate_cache.py \\
        --config image_route/configs/eval_full_val.yaml \\
        --split validation \\
        --workers 16                   # caches the whole val cohort
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from colipri_preprocess import PreprocessConfig
from vlm_rrg.data.ct_rate import CTRateDataset


_CSV_KEY = {"train": "train_reports_csv", "validation": "val_reports_csv"}
_CACHE_KEY = {"train": "preprocess_cache_train", "validation": "preprocess_cache_val"}
_MAX_KEY = {"train": "train_max_samples", "validation": "val_max_samples"}


def _preprocess_one(args: tuple[int, dict, int, str]) -> tuple[int, str, str]:
    idx, cfg, image_size, split = args
    pp_config = PreprocessConfig(pipeline="colipri", input_size=image_size, spacing=2.0)
    ds = CTRateDataset(
        root=cfg["ct_rate_root"], split=split,
        reports_csv=cfg[_CSV_KEY[split]],
        cache_dir=cfg[_CACHE_KEY[split]],
        preprocess_config=pp_config,
        max_samples=cfg.get("_effective_max"),
    )
    try:
        item = ds[idx]
        return (idx, item["volume_name"], "ok")
    except Exception as exc:
        vname = ds.df.iloc[idx]["VolumeName"] if idx < len(ds.df) else f"idx={idx}"
        return (idx, vname, f"error: {type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "validation"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="Override cfg['{split}_max_samples'] (0 = use config; unset in "
                         "config = full split).")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cache_dir = cfg.get(_CACHE_KEY[args.split])
    if not cache_dir:
        raise SystemExit(f"config has no {_CACHE_KEY[args.split]}; set it to a path.")
    effective_max = args.max_samples or cfg.get(_MAX_KEY[args.split])
    cfg["_effective_max"] = effective_max
    image_size = cfg.get("image_size", 192)

    pp_config = PreprocessConfig(pipeline="colipri", input_size=image_size, spacing=2.0)
    ds = CTRateDataset(
        root=cfg["ct_rate_root"], split=args.split,
        reports_csv=cfg[_CSV_KEY[args.split]],
        cache_dir=cache_dir,
        preprocess_config=pp_config,
        max_samples=effective_max,
    )
    n = len(ds)
    print(f"[prepare] {n} {args.split} volumes to cache at {image_size}^3 -> {cache_dir}")

    t0 = time.time()
    ok = err = 0
    tasks = [(i, cfg, image_size, args.split) for i in range(n)]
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
