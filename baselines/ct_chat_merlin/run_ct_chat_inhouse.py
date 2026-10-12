"""CT-CHAT inference on the in-house chest-CT cohort (NPZ-cached).

Structurally mirrors run_ct_chat_radchest.py but consumes the in-house
NPZ schema produced by probe_bench's `scripts/inhouse_convert_dicom_to_npz`:

  image:     int16 [X, Y, Z]   HU (SITK rescale already applied)
  direction: float32 [3, 3]    LPS direction cosines (cols = axis dirs)
  spacing:   float32 [3]       mm per voxel (X, Y, Z)
  origin:    float32 [3]       LPS world coord of voxel (0, 0, 0)

The stored affine = direction @ diag(spacing); LPS. This means we don't
assume an axis order like the RadChest path does — the cohort has 6
distinct axcodes values, so the affine is the only correct reorientation
key. MetaTensor is built with `meta={"space": SpaceKeys.LPS}` so MONAI's
Orientation reads the affine correctly (defaults to RAS interpretation,
which would silently mirror L↔R and A↔P on the ~half of volumes whose
native axcodes are not RAS — see probe_bench lessons §5).

The CT-CLIP encoder expects (D, H, W) = (240, 480, 480) after Orientation
"SLP" + Spacing (1.5, 0.75, 0.75) mm + intensity normalize to [-1, 1].

Usage:
    # encode
    python -m inference.run_ct_chat_inhouse encode \\
        --manifest-csv results/experiment_inhouse/volume_manifest.csv \\
        --encoder-ckpt /workspace/checkpoints/clip_visual_encoder.pth \\
        --output-dir results/experiment_inhouse/ct_chat/embeddings

    # generate
    python -m inference.run_ct_chat_inhouse generate \\
        --embeddings-dir results/experiment_inhouse/ct_chat/embeddings \\
        --model-path /workspace/checkpoints/CT-CHAT/llama_3.1_8b \\
        --model-base /workspace/checkpoints/Meta-Llama-3.1-8B-Instruct \\
        --output-csv results/experiment_inhouse/ct_chat/reports.csv
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path("/workspace/third_party")  # upstream clones (CT-CHAT, CT-CLIP, Merlin)
sys.path.insert(0, str(PROJECT_ROOT / "CT-CHAT"))
sys.path.insert(0, str(PROJECT_ROOT / "CT-CLIP" / "transformer_maskgit"))
sys.path.insert(0, str(PROJECT_ROOT / "CT-CLIP" / "CT_CLIP"))


_HU_WARN_BUDGET = 10
_hu_warn_count = 0


def _maybe_warn_hu(accnr: str, arr: np.ndarray) -> None:
    """Same Philips-per-slice-rescale guard as probe_bench's `_maybe_warn_hu`.

    SITK applies one Rescale Slope/Intercept to the entire series — Philips
    reconstructions sometimes vary slope per slice, yielding wrong HU
    silently. Suspect ranges: lo > -200 (no air) or peak-to-peak < 100 HU.
    """
    global _hu_warn_count
    if _hu_warn_count >= _HU_WARN_BUDGET:
        return
    lo, hi = float(arr.min()), float(arr.max())
    if lo > -200 or hi - lo < 100:
        _hu_warn_count += 1
        print(f"[run_ct_chat_inhouse] suspect HU range accnr={accnr} "
              f"min={lo:.1f} max={hi:.1f} (expected air≈-1000, water≈0).",
              file=sys.stderr)
        if _hu_warn_count == _HU_WARN_BUDGET:
            print("[run_ct_chat_inhouse] further HU-range warnings suppressed.",
                  file=sys.stderr)


class InhouseVolumeDataset(torch.utils.data.Dataset):
    """CPU workers: load NPZ + materialize affine. GPU-side preprocess runs in main loop."""

    def __init__(self, manifest_csv, skip_existing_dir=None):
        df = pd.read_csv(manifest_csv)
        if not {"accnr", "npz_path"}.issubset(df.columns):
            raise ValueError(f"{manifest_csv}: need columns accnr, npz_path")
        skip_dir = Path(skip_existing_dir) if skip_existing_dir else None
        n_skip = n_missing = 0
        todo = []
        for _, row in df.iterrows():
            accnr = str(row["accnr"])
            path = Path(row["npz_path"])
            if skip_dir is not None and (skip_dir / f"{accnr}.npz").exists():
                n_skip += 1
                continue
            if not path.exists():
                n_missing += 1
                continue
            todo.append((accnr, str(path)))
        self.items = todo
        print(f"  InhouseVolumeDataset: {len(todo)} todo "
              f"({n_skip} already encoded, {n_missing} missing)")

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
            "image": torch.from_numpy(img),       # [X, Y, Z] float32
            "affine": torch.from_numpy(affine),   # 4×4
        }


def _gpu_preprocess_inhouse(raw_image, affine, device):
    """in-house-cohort GPU preprocessing for CT-CLIP. Returns (1, 240, 480, 480).

    `raw_image` is (X, Y, Z) float32 CPU tensor with full LPS affine. We wrap
    as a MetaTensor declared LPS so Orientation("SLP") resamples correctly
    regardless of native axcodes (the cohort has 6 different orientations).
    """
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
        Orientation(axcodes="SLP"),  # CT-CLIP canonical: D=Superior, H=Left, W=Posterior
        Spacing(pixdim=(1.5, 0.75, 0.75), mode="trilinear", align_corners=False),
        ScaleIntensityRange(a_min=-1000.0, a_max=1000.0,
                            b_min=-1.0, b_max=1.0, clip=True),
        CenterSpatialCrop(roi_size=(240, 480, 480)),
        SpatialPad(spatial_size=(240, 480, 480), value=-1.0, method="symmetric"),
    ])
    out = compose(mt)
    return out.as_tensor().contiguous()  # (1, 240, 480, 480)


def encode_volumes(manifest_csv, encoder_ckpt, output_dir,
                   device="cuda:0", num_workers=4):
    from transformer_maskgit import CTViT
    from torch.utils.data import DataLoader

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading CTViT encoder from {encoder_ckpt}...")
    encoder = CTViT(
        dim=512, codebook_size=8192, image_size=480,
        patch_size=20, temporal_patch_size=10,
        spatial_depth=4, temporal_depth=4,
        dim_head=32, heads=8,
    ).to(device).eval()
    encoder.load(str(encoder_ckpt))

    ds = InhouseVolumeDataset(manifest_csv, skip_existing_dir=output_dir)

    def _collate(batch):
        return batch[0]

    loader = DataLoader(
        ds, batch_size=1, num_workers=num_workers, collate_fn=_collate,
        pin_memory=True, persistent_workers=(num_workers > 0),
    )

    print(f"Encoding {len(ds)} volumes...")
    for item in tqdm(loader, desc="Encoding (in-house)"):
        out_path = output_dir / f"{item['accnr']}.npz"
        # np.savez auto-appends ".npz" if the path doesn't already end in one.
        # Our tmp must end in ".npz" so the file numpy actually writes is the
        # one we then rename — otherwise the rename target doesn't exist.
        tmp_path = output_dir / f"{item['accnr']}.tmp.npz"
        try:
            x = _gpu_preprocess_inhouse(item["image"], item["affine"], device=device)
            with torch.no_grad():
                encoded = encoder(x.unsqueeze(0), return_encoded_tokens=True)
            np.savez(str(tmp_path), arr=encoded.cpu().numpy())
            tmp_path.replace(out_path)
        except Exception as e:
            print(f"  Error on {item['accnr']}: {e}", file=sys.stderr)
            if tmp_path.exists():
                tmp_path.unlink()
            continue
    print(f"Done. Embeddings → {output_dir}")


def generate_reports_inhouse(embeddings_dir, manifest_csv, model_path, model_base,
                         output_csv, device="cuda:0", batch_size=4,
                         max_new_tokens=512, temperature=0.0):
    """Generate reports from in-house-cohort embeddings.

    `manifest_csv` (column `accnr`) drives which embeddings to process.
    Embeddings live at `embeddings_dir/{accnr}.npz`. This shape supports
    the 4-GPU parallel pattern: encode writes all shards to the SAME
    embeddings_dir (filenames keyed by unique accnr, no collisions);
    each generate process is given a different shard manifest + its own
    output CSV. Combine the per-shard CSVs afterward with a dedup-on-accnr
    concat (mirrors scripts/combine_and_eval_merlin_full13.sh)."""
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import tokenizer_image_token
    from llava.utils import disable_torch_init

    disable_torch_init()

    embeddings_dir = Path(embeddings_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    existing = []
    already_done: set[str] = set()
    if output_csv.exists():
        edf = pd.read_csv(output_csv)
        existing = edf.to_dict("records")
        already_done = set(str(a) for a in edf["accnr"])
        print(f"Resuming: {len(already_done)} already in {output_csv}")

    # Compute todo BEFORE loading the model. Loading the LLaVA stack is ~15 GB
    # of GPU memory; on a resume run where nothing's left to do, paying that
    # cost is wasted and on a shared GPU (e.g. one also hosting an sglang
    # server) it will OOM.
    df = pd.read_csv(manifest_csv)
    if "accnr" not in df.columns:
        raise ValueError(f"{manifest_csv}: missing accnr column")
    accnrs = [str(a) for a in df["accnr"].tolist()]
    todo: list[Path] = []
    n_missing = 0
    for accnr in accnrs:
        if accnr in already_done:
            continue
        p = embeddings_dir / f"{accnr}.npz"
        if not p.exists():
            n_missing += 1
            continue
        todo.append(p)
    print(f"To generate: {len(todo)} "
          f"(of {len(accnrs)} in manifest; {len(already_done)} already done, "
          f"{n_missing} embeddings missing)")

    if not todo:
        # Nothing to do; rewrite the existing CSV (no-op if it already exists)
        # so the combine step downstream sees a fresh file.
        pd.DataFrame(existing).to_csv(output_csv, index=False)
        print(f"Nothing to generate; existing {len(existing)} rows preserved at {output_csv}")
        return

    model_name = Path(model_path).name
    lowered = model_name.lower()
    prefix = []
    if "llava" not in lowered: prefix.append("llava")
    if "lora" not in lowered: prefix.append("lora")
    if prefix:
        model_name = "-".join(prefix) + "-" + model_name
    print(f"Loading CT-CHAT: {model_name}...")
    tokenizer, model, _, _ = load_pretrained_model(
        str(model_path), str(model_base), model_name, device=device,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    conv_mode = "llama3"
    conv = conv_templates[conv_mode].copy()
    prompt = "<image>\nGenerate radiology report for the CT.<report_generation>"
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()
    base_input_ids = tokenizer_image_token(
        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)

    results = list(existing)
    SAVE_EVERY = 50
    last_saved = len(results)

    for start in tqdm(range(0, len(todo), batch_size),
                      desc=f"Generating (B={batch_size})"):
        chunk = todo[start:start + batch_size]
        imgs, sizes, names = [], [], []
        for p in chunk:
            # Tolerant load: a half-written .npz (BadZipFile / EOFError)
            # used to kill the whole shard. Skip it with a marker row
            # instead so the rest of the shard still finishes.
            try:
                arr = np.load(str(p))["arr"]
            except (zipfile.BadZipFile, EOFError, OSError, ValueError) as e:
                print(f"  Skipping unreadable embedding {p.name}: {e}",
                      file=sys.stderr)
                results.append({"accnr": p.stem, "generated_report": ""})
                continue
            imgs.append(torch.tensor(arr).to(model.device, dtype=torch.float16))
            sizes.append(arr.size)
            names.append(p.stem)
        if not imgs:
            continue

        B = len(imgs)
        images_batch = torch.cat(imgs, dim=0)
        input_ids_batch = base_input_ids.repeat(B, 1)
        attn_mask = torch.ones_like(input_ids_batch)

        try:
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids_batch, attention_mask=attn_mask,
                    images=images_batch, image_sizes=sizes,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    max_new_tokens=max_new_tokens, use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for i, nm in enumerate(names):
                gen = tokenizer.decode(output_ids[i], skip_special_tokens=True).strip()
                if conv.roles[1] and gen.startswith(conv.roles[1]):
                    gen = gen[len(conv.roles[1]):].strip()
                results.append({"accnr": nm, "generated_report": gen})
        except Exception as e:
            print(f"  Batch error at {names[0]}: {e}", file=sys.stderr)
            for nm in names:
                results.append({"accnr": nm, "generated_report": ""})

        if len(results) - last_saved >= SAVE_EVERY:
            pd.DataFrame(results).to_csv(output_csv, index=False)
            last_saved = len(results)

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"Saved {len(results)} reports → {output_csv}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("encode")
    e.add_argument("--manifest-csv", required=True,
                   help="CSV with columns accnr, npz_path "
                        "(built by build_inhouse_reference_csv.py).")
    e.add_argument("--encoder-ckpt", required=True)
    e.add_argument("--output-dir", required=True)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--num-workers", type=int, default=4)

    g = sub.add_parser("generate")
    g.add_argument("--embeddings-dir", required=True)
    g.add_argument("--manifest-csv", required=True,
                   help="CSV with column 'accnr'. Used to filter which "
                        "embeddings to generate from — pass a shard manifest "
                        "for parallel runs.")
    g.add_argument("--model-path", required=True)
    g.add_argument("--model-base", required=True)
    g.add_argument("--output-csv", required=True)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.0)

    args = p.parse_args()
    if args.command == "encode":
        encode_volumes(
            manifest_csv=args.manifest_csv,
            encoder_ckpt=args.encoder_ckpt,
            output_dir=args.output_dir,
            device=args.device, num_workers=args.num_workers,
        )
    else:
        generate_reports_inhouse(
            embeddings_dir=args.embeddings_dir,
            manifest_csv=args.manifest_csv,
            model_path=args.model_path, model_base=args.model_base,
            output_csv=args.output_csv, device=args.device,
            batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )


if __name__ == "__main__":
    main()
