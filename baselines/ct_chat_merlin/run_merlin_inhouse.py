"""Merlin inference on the in-house chest-CT cohort (NPZ-cached).

Mirrors run_merlin_radchest.py but consumes the in-house NPZ schema
(image / direction / spacing / origin) and defaults to `--all-organs` —
the 4-organ truncation bug is documented in [[project_merlin_rerun]];
all 13 organ-system prompts are now the standard.

The stored affine = direction @ diag(spacing) maps voxel (i, j, k) → LPS,
and the cohort has 6 distinct axcodes values, so the affine + LPS space
declaration is the only correct way to reorient. We wrap the volume as a
MetaTensor with `meta={"space": SpaceKeys.LPS}` so Orientation("RAS")
resamples to Merlin's canonical orientation regardless of native order.

Output: CSV with columns accnr, generated_report (one row per series,
joined across the 13 organ-system sections).

Usage:
    python -m inference.run_merlin_inhouse \\
        --manifest-csv results/experiment_inhouse/volume_manifest.csv \\
        --output-csv results/experiment_inhouse/merlin/reports.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))


_HU_WARN_BUDGET = 10
_hu_warn_count = 0


def _maybe_warn_hu(accnr: str, arr: np.ndarray) -> None:
    global _hu_warn_count
    if _hu_warn_count >= _HU_WARN_BUDGET:
        return
    lo, hi = float(arr.min()), float(arr.max())
    if lo > -200 or hi - lo < 100:
        _hu_warn_count += 1
        print(f"[run_merlin_inhouse] suspect HU range accnr={accnr} "
              f"min={lo:.1f} max={hi:.1f} (expected air≈-1000, water≈0).",
              file=sys.stderr)
        if _hu_warn_count == _HU_WARN_BUDGET:
            print("[run_merlin_inhouse] further HU-range warnings suppressed.",
                  file=sys.stderr)


class InhouseMerlinDataset(torch.utils.data.Dataset):
    """CPU workers load NPZ + materialize 4×4 LPS affine."""

    def __init__(self, manifest_csv, skip_accnrs=None):
        df = pd.read_csv(manifest_csv)
        if not {"accnr", "npz_path"}.issubset(df.columns):
            raise ValueError(f"{manifest_csv}: need columns accnr, npz_path")
        skip = set(str(a) for a in (skip_accnrs or []))
        todo = []
        n_skip = n_missing = 0
        for _, row in df.iterrows():
            accnr = str(row["accnr"])
            path = Path(row["npz_path"])
            if accnr in skip:
                n_skip += 1
                continue
            if not path.exists():
                n_missing += 1
                continue
            todo.append((accnr, str(path)))
        self.items = todo
        print(f"  InhouseMerlinDataset: {len(todo)} todo "
              f"({n_skip} already done, {n_missing} missing)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        accnr, path = self.items[idx]
        with np.load(path) as npz:
            img = npz["image"].astype(np.float32, copy=False)
            spacing = npz["spacing"].astype(np.float32, copy=False)
            direction = npz["direction"].astype(np.float32, copy=False)
            origin = npz["origin"].astype(np.float32, copy=False)
        affine = np.eye(4, dtype=np.float32)
        affine[:3, :3] = direction @ np.diag(spacing)
        affine[:3, 3] = origin
        _maybe_warn_hu(accnr, img)
        return {
            "accnr": accnr,
            "image": torch.from_numpy(img),       # (X, Y, Z) float32
            "affine": torch.from_numpy(affine),   # 4×4 float32
        }


def _merlin_gpu_preprocess(raw_image, affine, device):
    """LPS-affine-aware Merlin preprocessing → (1, 224, 224, 160), [0, 1]."""
    from monai.transforms import (
        Compose, Orientation, Spacing, ScaleIntensityRange,
        CenterSpatialCrop, SpatialPad,
    )
    from monai.data.meta_tensor import MetaTensor
    from monai.utils.enums import SpaceKeys

    t = raw_image.to(device, non_blocking=True).unsqueeze(0)  # (1, X, Y, Z)
    mt = MetaTensor(t, affine=affine.to(torch.float64),
                    meta={"space": SpaceKeys.LPS})

    compose = Compose([
        Orientation(axcodes="RAS"),
        Spacing(pixdim=(1.5, 1.5, 3.0), mode="bilinear"),
        ScaleIntensityRange(a_min=-1000.0, a_max=1000.0,
                            b_min=0.0, b_max=1.0, clip=True),
        SpatialPad(spatial_size=(224, 224, 160)),
        CenterSpatialCrop(roi_size=(224, 224, 160)),
    ])
    out = compose(mt)
    return out.as_tensor().contiguous().float()


CHEST_ORGANS = ["lower thorax", "circulatory", "lymph nodes", "musculoskeletal"]
ALL_ORGANS = [
    "lower thorax", "liver", "gallbladder", "spleen", "pancreas",
    "adrenal glands", "kidneys", "bowel", "peritoneum", "pelvic",
    "circulatory", "lymph nodes", "musculoskeletal",
]


def generate(manifest_csv, output_csv, device="cuda:0", num_workers=4,
             batch_size=4, all_organs=True, max_new_tokens=128):
    from torch.utils.data import DataLoader
    from merlin import Merlin
    from transformers import StoppingCriteria

    class EosListStoppingCriteria(StoppingCriteria):
        def __init__(self, eos_sequence=[48134]):
            self.eos_sequence = eos_sequence

        def __call__(self, input_ids, scores, **kwargs):
            last_ids = input_ids[:, -len(self.eos_sequence):].tolist()
            return self.eos_sequence in last_ids

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    existing_records = []
    already_done: set[str] = set()
    if output_csv.exists():
        edf = pd.read_csv(output_csv)
        existing_records = edf.to_dict("records")
        already_done = set(str(a) for a in edf["accnr"])
        print(f"Resuming: {len(already_done)} already in {output_csv}")

    ds = InhouseMerlinDataset(manifest_csv, skip_accnrs=already_done)

    if len(ds) == 0:
        # Skip the ~27 GB Merlin checkpoint load on resume runs that have no
        # work to do (avoids OOM on a GPU also hosting an sglang server).
        pd.DataFrame(existing_records).to_csv(output_csv, index=False)
        print(f"Nothing to generate; existing {len(existing_records)} rows "
              f"preserved at {output_csv}")
        return

    def _collate(batch):
        return {
            "accnr":  [b["accnr"] for b in batch],
            "image":  [b["image"] for b in batch],
            "affine": [b["affine"] for b in batch],
        }

    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        collate_fn=_collate, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    print("Loading Merlin...")
    model = Merlin(RadiologyReport=True)
    model.eval()
    model.to(device)

    organs = ALL_ORGANS if all_organs else CHEST_ORGANS
    print(f"Generating {len(organs)} organ-system sections per volume "
          f"(max_new_tokens={max_new_tokens} per organ)")

    results = list(existing_records)
    SAVE_EVERY = 50
    last_saved = len(results)

    for batch in tqdm(loader, desc="Merlin (in-house)"):
        imgs = []
        for raw, aff in zip(batch["image"], batch["affine"]):
            imgs.append(_merlin_gpu_preprocess(raw, aff, device))
        images = torch.stack(imgs, dim=0)
        B = images.shape[0]

        organ_reports: dict[int, list[str]] = {i: [] for i in range(B)}
        try:
            for organ in organs:
                prefix_in = [f"Generate a radiology report for {organ}###\n"] * B
                generations = model.generate(
                    images, prefix_in,
                    do_sample=False, num_beams=1,
                    repetition_penalty=1.2,
                    max_new_tokens=max_new_tokens,
                    stopping_criteria=[EosListStoppingCriteria()],
                )
                for j, gen in enumerate(generations):
                    organ_reports[j].append(gen.split("###")[0].strip())
            for j in range(B):
                results.append({
                    "accnr": batch["accnr"][j],
                    "generated_report": " ".join(organ_reports[j]),
                })
        except Exception as e:
            print(f"  Batch error at {batch['accnr'][0]}: {e}", file=sys.stderr)
            for a in batch["accnr"]:
                results.append({"accnr": a, "generated_report": ""})

        if len(results) - last_saved >= SAVE_EVERY:
            pd.DataFrame(results).to_csv(output_csv, index=False)
            last_saved = len(results)

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"Saved {len(results)} reports → {output_csv}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest-csv", required=True,
                   help="CSV with columns accnr, npz_path "
                        "(built by build_inhouse_reference_csv.py).")
    p.add_argument("--output-csv", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=128)
    # Default ON for in-house; the 4-organ truncation bug is documented.
    p.add_argument("--chest-only", action="store_true",
                   help="Use only the 4 chest-relevant organs (CHEST_ORGANS). "
                        "Default is all 13 organ systems Merlin was trained on.")
    args = p.parse_args()
    generate(
        manifest_csv=args.manifest_csv,
        output_csv=args.output_csv,
        device=args.device,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        all_organs=not args.chest_only,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
