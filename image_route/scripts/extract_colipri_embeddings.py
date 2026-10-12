"""Precompute COLIPRI dense patch embeddings for all CT-RATE scans (train + val)
and save them to disk as one .pt per scan.

Per-scan output: {"tokens": tensor[N, 768] bf16} where N = 13824 for 192^3 input.

Reads from the existing preprocessed image cache under
/workspace/data/ct_rate/_colipri_cache/{train,validation}/ so we don't repeat the
TorchIO transform.

Resumable: skips scans whose output .pt already exists on disk (with a shape
check, so an old-truncated file gets recomputed).

Usage:
    uv run python image_route/scripts/extract_colipri_embeddings.py \\
        --config image_route/configs/stage2_full24k_qwen3_5_2b.yaml \\
        --split train \\
        --batch-size 16 \\
        --gpu 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from colipri_preprocess import PreprocessConfig
from vlm_rrg.data.ct_rate import CTRateDataset
from vlm_rrg.models.vlm_3d.encoder import ColipriEncoder


class _ErrorTolerantDataset(torch.utils.data.Dataset):
    """Wraps CTRateDataset so a corrupt/unreadable NIfTI does not kill the run.
    Bad samples are yielded as {'__error__': str, 'volume_name': str} and skipped
    downstream by the collator."""

    def __init__(self, base: CTRateDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        try:
            return self.base[idx]
        except Exception as e:
            try:
                vn = str(self.base.df.iloc[idx]["VolumeName"])
            except Exception:
                vn = f"idx_{idx}"
            return {"__error__": f"{type(e).__name__}: {str(e)[:200]}", "volume_name": vn}


_CSV_KEY   = {"train": "train_reports_csv", "validation": "val_reports_csv"}
_CACHE_KEY = {"train": "preprocess_cache_train", "validation": "preprocess_cache_val"}
_MAX_KEY   = {"train": "train_max_samples", "validation": "val_max_samples"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--split", choices=["train", "validation"], required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4,
                   help="Dataloader workers for reading the preprocessed .pt caches.")
    p.add_argument("--gpu", type=int, default=0,
                   help="Which CUDA device to use for encoder forward.")
    p.add_argument("--max-samples", type=int, default=0,
                   help="Override cfg's {split}_max_samples (0 = use cfg / all).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Override cfg's embeddings_dir_{split}.")
    p.add_argument("--stride", type=int, default=1,
                   help="Split work across N parallel instances (default: 1, no split).")
    p.add_argument("--offset", type=int, default=0,
                   help="Offset within stride, 0..stride-1 (default: 0). "
                        "Two parallel workers: (stride=2, offset=0) and (stride=2, offset=1).")
    return p.parse_args()


def _resolve_out_dir(cfg: dict, split: str, cli_override: Path | None) -> Path:
    if cli_override is not None:
        out = cli_override
    else:
        key = f"embeddings_dir_{split}"
        base = cfg.get(key)
        if base is None:
            root = cfg.get("embeddings_root", "/workspace/data/ct_rate_embeddings")
            base = f"{root}/{split}"
        out = Path(base)
    out.mkdir(parents=True, exist_ok=True)
    return out


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    image_size = cfg.get("image_size", 192)
    out_dir = _resolve_out_dir(cfg, args.split, args.out_dir)
    expected_seq_len = (image_size // 8) ** 3   # Primus-M has 8^3 patch

    print(f"[extract] split={args.split}  out={out_dir}  "
          f"image_size={image_size}  expected_seq_len={expected_seq_len}")

    # ---- data ----------------------------------------------------------------
    pp_config = PreprocessConfig(pipeline="colipri", input_size=image_size, spacing=2.0)
    # Extraction always processes the FULL split unless the user explicitly
    # passes --max-samples on the CLI. The config's train_max_samples /
    # val_max_samples are training-time concepts (subset for training,
    # short in-loop eval) and must not silently cap extraction.
    effective_max = args.max_samples if args.max_samples > 0 else None
    base_ds = CTRateDataset(
        root=cfg["ct_rate_root"],
        split=args.split,
        reports_csv=cfg[_CSV_KEY[args.split]],
        cache_dir=cfg.get(_CACHE_KEY[args.split]),
        preprocess_config=pp_config,
        max_samples=effective_max,
    )
    ds: torch.utils.data.Dataset = _ErrorTolerantDataset(base_ds)

    # Optional stride/offset split so we can run K parallel extractors on
    # different GPUs. Each takes indices `range(offset, N, stride)`.
    if args.stride > 1:
        indices = list(range(args.offset, len(ds), args.stride))
        ds = torch.utils.data.Subset(ds, indices)
        print(f"[extract] stride={args.stride} offset={args.offset}: "
              f"{len(indices)} of {len(base_ds)} scans assigned to this worker")

    n = len(ds)
    print(f"[extract] dataset has {n} scans (this worker)")

    # Build a collator that filters bad samples, stacks volumes, keeps names,
    # and forwards any errors for logging.
    def _collate(batch):
        errors = [b for b in batch if "__error__" in b]
        good   = [b for b in batch if "__error__" not in b]
        return {
            "volume":       torch.stack([b["volume"] for b in good], dim=0) if good else None,
            "volume_name": [b["volume_name"] for b in good],
            "errors":       errors,
        }

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, collate_fn=_collate,
    )

    # ---- encoder -------------------------------------------------------------
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = ColipriEncoder(freeze=True).to(device).eval()
    print(f"[extract] encoder loaded on {device}")

    # ---- extract -------------------------------------------------------------
    ok = err = skipped = 0
    t0 = time.time()
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            # Log bad samples surfaced by the error-tolerant dataset.
            for e in batch["errors"]:
                err += 1
                print(f"[extract] BAD FILE (name={e['volume_name']}): {e['__error__']}",
                      flush=True)

            names = batch["volume_name"]
            if not names:  # entire batch was bad
                continue

            # Filter samples that already have a valid cached embedding.
            to_run: list[tuple[int, str]] = []
            for i, vn in enumerate(names):
                out_path = out_dir / (vn.replace(".nii.gz", ".pt"))
                if out_path.exists():
                    try:
                        cached = torch.load(out_path, map_location="cpu", weights_only=True)
                        if (isinstance(cached, dict) and "tokens" in cached
                                and cached["tokens"].shape[0] == expected_seq_len):
                            skipped += 1
                            continue
                    except Exception:
                        pass  # bad file, recompute
                to_run.append((i, vn))

            if not to_run:
                continue

            vols = batch["volume"][[i for i, _ in to_run]].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens = encoder(vols.float())    # (B_sub, N, 768) bf16 via autocast

            tokens_cpu = tokens.to(torch.bfloat16).cpu()
            for (_, vn), tok in zip(to_run, tokens_cpu):
                out_path = out_dir / (vn.replace(".nii.gz", ".pt"))
                # .clone() forces a fresh storage of only this scan's ~21 MB.
                # Without it, .contiguous() is a no-op on the stride-contiguous
                # view into the batch tensor, and torch.save writes the entire
                # (batch_size * 13824 * 768 * 2) bytes for every scan (~8x bloat).
                torch.save({"tokens": tok.clone()}, out_path)
                ok += 1

            done = ok + skipped + err
            if batch_idx % 5 == 0:
                dt = time.time() - t0
                rate = (ok + err) / max(dt, 1e-6)
                eta = (n - done) / max(rate, 1e-6) if rate > 0 else 0
                print(f"[extract] {done}/{n}  ok={ok} skipped={skipped} err={err}  "
                      f"{rate:.2f}/s  eta={eta/60:.1f} min")

    dt = time.time() - t0
    print(f"[extract] done: {ok} written, {skipped} skipped (already cached), "
          f"{err} failed in {dt/60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[extract] interrupted", file=sys.stderr)
        sys.exit(130)
