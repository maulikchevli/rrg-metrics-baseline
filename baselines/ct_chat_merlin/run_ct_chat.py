"""CT-CHAT inference pipeline for report generation on CT-RATE.

Two-stage pipeline:
1. Encode CT volumes into embeddings using CT-CLIP's CTViT encoder
2. Generate reports using CT-CHAT's LLaVA-style model

Usage:
    # Step 1: Encode volumes (run once, reuse embeddings)
    python -m inference.run_ct_chat encode \
        --data-dir /workspace/data/ct_rate/validation \
        --reports-csv /workspace/data/ct_rate/reports/validation_reports.csv \
        --encoder-ckpt /path/to/clip_visual_encoder.pth \
        --output-dir ./results/ct_chat_embeddings \
        --device cuda:0

    # Step 2: Generate reports from embeddings
    python -m inference.run_ct_chat generate \
        --embeddings-dir ./results/ct_chat_embeddings \
        --reports-csv /workspace/data/ct_rate/reports/validation_reports.csv \
        --model-path /path/to/ct_chat_model \
        --model-base /path/to/base_llm \
        --output-csv ./results/generated_reports/ct_chat_reports.csv \
        --device cuda:0
"""

import argparse
import csv
import sys
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add CT-CHAT and CT-CLIP to path
PROJECT_ROOT = Path("/workspace/third_party")  # upstream clones (CT-CHAT, CT-CLIP, Merlin)
CT_CHAT_DIR = PROJECT_ROOT / "CT-CHAT"
CT_CLIP_DIR = PROJECT_ROOT / "CT-CLIP"
sys.path.insert(0, str(CT_CHAT_DIR))
sys.path.insert(0, str(CT_CLIP_DIR / "transformer_maskgit"))
sys.path.insert(0, str(CT_CLIP_DIR / "CT_CLIP"))


# --- Encoding utilities (from CT-CHAT/llava/serve/encode_script.py) ---

def resize_array(array, current_spacing, target_spacing):
    """Resize 3D volume to match target voxel spacing."""
    original_shape = array.shape[2:]
    scaling_factors = [
        current_spacing[i] / target_spacing[i] for i in range(len(original_shape))
    ]
    new_shape = [
        int(original_shape[i] * scaling_factors[i]) for i in range(len(original_shape))
    ]
    resized = F.interpolate(
        array, size=new_shape, mode="trilinear", align_corners=False
    )
    return resized.cpu().numpy()


_METADATA_CACHE: dict[str, dict] = {}


def _load_ct_rate_metadata(vol_name: str) -> dict | None:
    """Look up slope/intercept/spacing for a CT-RATE volume from the shipped metadata CSV.

    CT-RATE NIfTI headers have NaN slope/intercept; the real values come from
    CT-CHAT/llava/train/{train,validation}_metadata.csv. Returns None if not found.
    """
    if not _METADATA_CACHE:
        meta_dir = Path("/workspace/third_party/CT-CHAT/llava/train")
        for csv in ("train_metadata.csv", "validation_metadata.csv"):
            p = meta_dir / csv
            if not p.exists():
                continue
            df = pd.read_csv(p, low_memory=False)
            for _, row in df.iterrows():
                xy = row["XYSpacing"]
                if isinstance(xy, str):
                    xy = float(xy.strip("[]").split(",")[0])
                _METADATA_CACHE[row["VolumeName"]] = {
                    "slope": float(row["RescaleSlope"]),
                    "intercept": float(row["RescaleIntercept"]),
                    "xy_spacing": float(xy),
                    "z_spacing": float(row["ZSpacing"]),
                }
    return _METADATA_CACHE.get(vol_name)


def nii_to_tensor(path: str | Path, device: str = "cuda", use_guard: bool = True) -> torch.Tensor:
    """Load and preprocess a NIfTI CT volume for CT-CLIP encoding.

    Preprocessing: resample to 0.75x0.75x1.5mm, clip [-1000,1000] HU,
    normalize to [-1,1], crop/pad to 480x480x240.

    CT-RATE NIfTI headers carry NaN slope/intercept; real values live in the
    shipped metadata CSV. We prefer metadata; fall back to header + defaults
    (slope=1, intercept=0) for non-CT-RATE inputs.

    If use_guard=False, applies slope*raw+intercept unconditionally (matches
    CT-CHAT's canonical encode_script.py, which was presumably what the LoRA
    was trained against). If use_guard=True, detects pre-HU-calibrated volumes
    and skips the rescale on those, preserving volume identity at the cost of
    being out-of-distribution for the trained model.

    Returns tensor of shape (1, 240, 480, 480) on the specified device.
    """
    path = Path(path)
    nii_img = nib.load(str(path))
    img_data = nii_img.get_fdata()
    header = nii_img.header

    meta = _load_ct_rate_metadata(path.name)
    if meta is not None:
        slope = meta["slope"]
        intercept = meta["intercept"]
        xy_spacing = meta["xy_spacing"]
        z_spacing = meta["z_spacing"]
    else:
        pixdim = header.get_zooms()
        xy_spacing = float(pixdim[0]) if len(pixdim) >= 3 else 1.0
        z_spacing = float(pixdim[2]) if len(pixdim) >= 3 else 1.0
        raw_slope = header.get("scl_slope", 1)
        raw_inter = header.get("scl_inter", 0)
        slope = 1.0 if raw_slope is None or np.isnan(float(raw_slope)) else float(raw_slope)
        intercept = 0.0 if raw_inter is None or np.isnan(float(raw_inter)) else float(raw_inter)

    # CT-RATE has two co-existing storage conventions: some volumes carry raw
    # DICOM pixels that need slope*raw+intercept to become HU; others were already
    # HU-calibrated before being written to NIfTI. Applying the official rescale
    # to an already-HU volume drives every voxel below -1000, collapses std to 0,
    # and makes CT-CLIP's VQ snap every such volume to the same codebook entries.
    # Detect the pre-calibrated case by checking if the post-rescale distribution
    # is physically impossible for a chest CT (no voxel above -500 HU).
    rescaled = slope * img_data + intercept
    if use_guard and (rescaled.max() < -500 or rescaled.mean() < -2000):
        img_data = img_data  # raw is already in HU
    else:
        img_data = rescaled

    # Clip HU range
    img_data = np.clip(img_data, -1000, 1000)

    # Transpose to (D, H, W) then add batch/channel dims
    img_data = img_data.transpose(2, 0, 1)
    tensor = torch.tensor(img_data).unsqueeze(0).unsqueeze(0)

    # Resample to target spacing
    current = (z_spacing, xy_spacing, xy_spacing)
    target = (1.5, 0.75, 0.75)
    img_data = resize_array(tensor, current, target)[0][0]

    # Back to (H, W, D) for crop/pad
    img_data = np.transpose(img_data, (1, 2, 0))

    # Normalize to [-1, 1]
    img_data = (img_data / 1000.0).astype(np.float32)

    tensor = torch.tensor(img_data)
    target_shape = (480, 480, 240)
    h, w, d = tensor.shape
    dh, dw, dd = target_shape

    # Center crop
    h_start = max((h - dh) // 2, 0)
    w_start = max((w - dw) // 2, 0)
    d_start = max((d - dd) // 2, 0)
    tensor = tensor[
        h_start : h_start + min(dh, h),
        w_start : w_start + min(dw, w),
        d_start : d_start + min(dd, d),
    ]

    # Pad if needed
    pad_h_before = (dh - tensor.size(0)) // 2
    pad_h_after = dh - tensor.size(0) - pad_h_before
    pad_w_before = (dw - tensor.size(1)) // 2
    pad_w_after = dw - tensor.size(1) - pad_w_before
    pad_d_before = (dd - tensor.size(2)) // 2
    pad_d_after = dd - tensor.size(2) - pad_d_before
    tensor = F.pad(
        tensor,
        (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after),
        value=-1,
    )

    # (H, W, D) -> (D, H, W), add batch dim
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


class CTVolumeDataset(torch.utils.data.Dataset):
    """Per-worker: loads NIfTI + metadata on CPU. Returns raw float32 array + spacings.

    Preprocessing stays on GPU in _gpu_preprocess to keep workers I/O-bound.
    """

    def __init__(self, data_dir, volume_names, skip_existing_dir=None):
        self.data_dir = Path(data_dir)
        todo = []
        for v in volume_names:
            if skip_existing_dir is not None and (
                Path(skip_existing_dir) / v.replace(".nii.gz", ".npz")
            ).exists():
                continue
            todo.append(v)
        self.volume_names = todo

    def __len__(self):
        return len(self.volume_names)

    def __getitem__(self, idx):
        vol_name = self.volume_names[idx]
        parts = vol_name.replace(".nii.gz", "").split("_")
        path = (
            self.data_dir
            / f"{parts[0]}_{parts[1]}"
            / f"{parts[0]}_{parts[1]}_{parts[2]}"
            / vol_name
        )
        if not path.exists():
            return {"vol_name": vol_name, "missing": True}

        nii = nib.load(str(path))
        img = nii.get_fdata().astype(np.float32)

        meta = _load_ct_rate_metadata(vol_name)
        if meta is None:
            header = nii.header
            pixdim = header.get_zooms()
            meta = {
                "slope": 1.0,
                "intercept": 0.0,
                "xy_spacing": float(pixdim[0]) if len(pixdim) >= 3 else 1.0,
                "z_spacing": float(pixdim[2]) if len(pixdim) >= 3 else 1.0,
            }

        return {
            "vol_name": vol_name,
            "missing": False,
            "image": torch.from_numpy(img),
            "slope": float(meta["slope"]),
            "intercept": float(meta["intercept"]),
            "xy_spacing": float(meta["xy_spacing"]),
            "z_spacing": float(meta["z_spacing"]),
        }


def _gpu_preprocess(
    raw_image: torch.Tensor,
    slope: float,
    intercept: float,
    xy_spacing: float,
    z_spacing: float,
    device: str,
    use_guard: bool = True,
) -> torch.Tensor:
    """GPU-native equivalent of nii_to_tensor. Returns (1, 240, 480, 480) on device.

    Assumes raw_image is (H, W, D) float32 CPU tensor (direct from nibabel).
    """
    from monai.transforms import Compose, ScaleIntensityRange, Spacing, CenterSpatialCrop, SpatialPad
    from monai.data import MetaTensor

    t = raw_image.to(device, non_blocking=True).unsqueeze(0)  # (1, H, W, D)

    rescaled = slope * t + intercept
    if use_guard and (rescaled.max().item() < -500 or rescaled.mean().item() < -2000):
        pass  # already HU, keep t
    else:
        t = rescaled

    affine = torch.diag(torch.tensor([xy_spacing, xy_spacing, z_spacing, 1.0], dtype=torch.float64))
    mt = MetaTensor(t, affine=affine)

    compose = Compose([
        ScaleIntensityRange(a_min=-1000.0, a_max=1000.0, b_min=-1.0, b_max=1.0, clip=True),
        Spacing(pixdim=(0.75, 0.75, 1.5), mode="trilinear", align_corners=False),
        CenterSpatialCrop(roi_size=(480, 480, 240)),
        SpatialPad(spatial_size=(480, 480, 240), value=-1.0, method="symmetric"),
    ])
    out = compose(mt)
    return out.as_tensor().permute(0, 3, 1, 2).contiguous()  # (1, 240, 480, 480)


def encode_volumes(
    data_dir: str | Path,
    reports_csv: str | Path,
    encoder_ckpt: str | Path,
    output_dir: str | Path,
    device: str = "cuda:0",
    use_guard: bool = True,
    num_workers: int = 4,
):
    """Encode all CT volumes via DataLoader(num_workers) + GPU preprocessing.

    CPU workers: NIfTI load + metadata lookup. GPU: HU guard + MONAI resample/crop/pad + CTViT forward.
    """
    from transformer_maskgit import CTViT
    from torch.utils.data import DataLoader

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading CTViT encoder from {encoder_ckpt}...")
    image_encoder = CTViT(
        dim=512, codebook_size=8192, image_size=480,
        patch_size=20, temporal_patch_size=10,
        spatial_depth=4, temporal_depth=4,
        dim_head=32, heads=8,
    ).to(device).eval()
    image_encoder.load(str(encoder_ckpt))

    df = pd.read_csv(reports_csv)
    volume_names = df["VolumeName"].tolist()

    ds = CTVolumeDataset(data_dir, volume_names, skip_existing_dir=output_dir)
    skipped = len(volume_names) - len(ds)

    def _collate(batch):
        return batch[0]  # batch_size=1 returns single dict

    loader = DataLoader(
        ds, batch_size=1, num_workers=num_workers,
        collate_fn=_collate, pin_memory=True, persistent_workers=(num_workers > 0),
    )

    print(f"Encoding {len(ds)} volumes ({skipped} already done, skipping)...")

    for item in tqdm(loader, desc="Encoding"):
        if item["missing"]:
            print(f"  Warning: {item['vol_name']} not on disk, skipping")
            continue
        vol_name = item["vol_name"]
        npz_path = output_dir / vol_name.replace(".nii.gz", ".npz")
        try:
            x = _gpu_preprocess(
                item["image"], item["slope"], item["intercept"],
                item["xy_spacing"], item["z_spacing"],
                device=device, use_guard=use_guard,
            )
            with torch.no_grad():
                encoded = image_encoder(x.unsqueeze(0), return_encoded_tokens=True)
            np.savez(str(npz_path), arr=encoded.cpu().numpy())
        except Exception as e:
            print(f"  Error encoding {vol_name}: {e}")
            continue

    print(f"Done. Embeddings saved to {output_dir}")


def generate_reports(
    embeddings_dir: str | Path,
    reports_csv: str | Path,
    model_path: str | Path,
    model_base: str | Path,
    output_csv: str | Path,
    device: str = "cuda:0",
    temperature: float = 0.0,
    max_new_tokens: int = 512,
    load_4bit: bool = False,
    batch_size: int = 4,
):
    """Generate reports from pre-encoded CT embeddings using CT-CHAT (batched).

    The prompt is identical across volumes, so all input_ids have the same length.
    That lets us stack image tensors and input_ids into batch-of-B and call
    model.generate once per batch — ~Bx speedup vs batch_size=1.
    """
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import tokenizer_image_token
    from llava.utils import disable_torch_init

    disable_torch_init()

    embeddings_dir = Path(embeddings_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Load model (same logic as before: infer "llava-lora-" prefix for builder).
    model_name = Path(model_path).name
    lowered = model_name.lower()
    prefix = []
    if "llava" not in lowered:
        prefix.append("llava")
    if "lora" not in lowered:
        prefix.append("lora")
    if prefix:
        model_name = "-".join(prefix) + "-" + model_name
    print(f"Loading CT-CHAT model: {model_name}...")
    tokenizer, model, _, context_len = load_pretrained_model(
        str(model_path), str(model_base), model_name,
        load_4bit=load_4bit, device=device,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    df = pd.read_csv(reports_csv)
    volume_names = df["VolumeName"].tolist()

    conv_mode = "llama3"
    conv = conv_templates[conv_mode].copy()
    prompt = "<image>\nGenerate radiology report for the CT.<report_generation>"
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()
    base_input_ids = tokenizer_image_token(
        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)  # (1, seq_len)

    results = []

    for start in tqdm(range(0, len(volume_names), batch_size), desc=f"Generating (B={batch_size})"):
        chunk = volume_names[start:start + batch_size]
        imgs, sizes, names = [], [], []
        for vn in chunk:
            p = embeddings_dir / vn.replace(".nii.gz", ".npz")
            if not p.exists():
                results.append({"VolumeName": vn, "generated_report": "", "error": "embedding not found"})
                continue
            arr = np.load(str(p))["arr"]
            imgs.append(torch.tensor(arr).to(model.device, dtype=torch.float16))
            sizes.append(arr.size)
            names.append(vn)

        if not imgs:
            continue

        B = len(imgs)
        images_batch = torch.cat(imgs, dim=0)  # (B, t, h, w, dim)
        input_ids_batch = base_input_ids.repeat(B, 1)  # (B, seq_len)
        attn_mask = torch.ones_like(input_ids_batch)

        try:
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids_batch,
                    attention_mask=attn_mask,
                    images=images_batch,
                    image_sizes=sizes,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for i, vn in enumerate(names):
                generated = tokenizer.decode(output_ids[i], skip_special_tokens=True).strip()
                if conv.roles[1] and generated.startswith(conv.roles[1]):
                    generated = generated[len(conv.roles[1]):].strip()
                results.append({"VolumeName": vn, "generated_report": generated})
        except Exception as e:
            print(f"  Error in batch starting at {names[0]}: {e}")
            for vn in names:
                results.append({"VolumeName": vn, "generated_report": ""})

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(results)} reports to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="CT-CHAT inference pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Encode subcommand
    enc_parser = subparsers.add_parser("encode", help="Encode CT volumes with CT-CLIP")
    enc_parser.add_argument("--data-dir", type=str, required=True)
    enc_parser.add_argument("--reports-csv", type=str, required=True)
    enc_parser.add_argument("--encoder-ckpt", type=str, required=True)
    enc_parser.add_argument("--output-dir", type=str, required=True)
    enc_parser.add_argument("--device", type=str, default="cuda:0")
    enc_parser.add_argument("--no-guard", action="store_true",
                            help="Disable HU double-rescale guard (matches CT-CHAT canonical preprocessing)")
    enc_parser.add_argument("--num-workers", type=int, default=4,
                            help="DataLoader workers for CPU-side NIfTI load (default: 4)")

    # Generate subcommand
    gen_parser = subparsers.add_parser("generate", help="Generate reports with CT-CHAT")
    gen_parser.add_argument("--embeddings-dir", type=str, required=True)
    gen_parser.add_argument("--reports-csv", type=str, required=True)
    gen_parser.add_argument("--model-path", type=str, required=True)
    gen_parser.add_argument("--model-base", type=str, required=True)
    gen_parser.add_argument("--output-csv", type=str, required=True)
    gen_parser.add_argument("--device", type=str, default="cuda:0")
    gen_parser.add_argument("--temperature", type=float, default=0.0)
    gen_parser.add_argument("--max-new-tokens", type=int, default=512)
    gen_parser.add_argument("--load-4bit", action="store_true")
    gen_parser.add_argument("--batch-size", type=int, default=4,
                            help="Batch size for batched LLaVA generation (default: 4)")

    args = parser.parse_args()

    if args.command == "encode":
        encode_volumes(
            data_dir=args.data_dir,
            reports_csv=args.reports_csv,
            encoder_ckpt=args.encoder_ckpt,
            output_dir=args.output_dir,
            device=args.device,
            use_guard=not args.no_guard,
            num_workers=args.num_workers,
        )
    elif args.command == "generate":
        generate_reports(
            embeddings_dir=args.embeddings_dir,
            reports_csv=args.reports_csv,
            model_path=args.model_path,
            model_base=args.model_base,
            output_csv=args.output_csv,
            device=args.device,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            load_4bit=args.load_4bit,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
