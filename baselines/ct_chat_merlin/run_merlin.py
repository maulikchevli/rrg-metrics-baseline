"""Merlin inference pipeline for report generation on CT-RATE.

Merlin generates per-organ-system reports using RadLLaMA-7B with LoRA.
Note: Merlin was trained on abdominal CT, not chest CT (domain mismatch).

Usage:
    python -m inference.run_merlin \
        --data-dir /workspace/data/ct_rate/validation \
        --reports-csv /workspace/data/ct_rate/reports/validation_reports.csv \
        --output-csv ./results/generated_reports/merlin_reports.csv \
        --device cuda:0
"""

import argparse
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

# Add Merlin to path
PROJECT_ROOT = Path("/workspace/third_party")  # upstream clones (CT-CHAT, CT-CLIP, Merlin)
MERLIN_DIR = PROJECT_ROOT / "Merlin"
sys.path.insert(0, str(MERLIN_DIR))

# Merlin's organ systems (from the demo)
ORGAN_SYSTEMS = [
    "lower thorax",
    "liver",
    "gallbladder",
    "spleen",
    "pancreas",
    "adrenal glands",
    "kidneys",
    "bowel",
    "peritoneum",
    "pelvic",
    "circulatory",
    "lymph nodes",
    "musculoskeletal",
]

# For chest CT, these are the most relevant organ systems
CHEST_RELEVANT_ORGANS = [
    "lower thorax",
    "circulatory",
    "lymph nodes",
    "musculoskeletal",
]


def generate_reports(
    data_dir: str | Path,
    reports_csv: str | Path,
    output_csv: str | Path,
    device: str = "cuda:0",
    organ_systems: list[str] | None = None,
    all_organs: bool = False,
    batch_size: int = 1,
):
    """Generate reports for CT-RATE volumes using Merlin.

    Args:
        data_dir: Root directory of CT-RATE dataset.
        reports_csv: CSV with VolumeName column listing volumes to process.
        output_csv: Path to save generated reports CSV.
        device: CUDA device.
        organ_systems: List of organ systems to generate for.
            Defaults to chest-relevant organs only.
        all_organs: If True, generate for all 13 organ systems.
        batch_size: Batch size for inference.
    """
    from merlin import Merlin
    from merlin.data import DataLoader
    from transformers import StoppingCriteria

    class EosListStoppingCriteria(StoppingCriteria):
        def __init__(self, eos_sequence=[48134]):
            self.eos_sequence = eos_sequence

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            last_ids = input_ids[:, -len(self.eos_sequence):].tolist()
            return self.eos_sequence in last_ids

    warnings.filterwarnings("ignore")

    if organ_systems is None:
        organ_systems = ORGAN_SYSTEMS if all_organs else CHEST_RELEVANT_ORGANS

    data_dir = Path(data_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Load volume list
    df = pd.read_csv(reports_csv)
    volume_names = df["VolumeName"].tolist()

    # Resume support: skip volumes already in output_csv
    existing_results = []
    already_done = set()
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        existing_results = existing_df.to_dict("records")
        already_done = set(existing_df["VolumeName"])
        print(f"Resuming: {len(already_done)} volumes already in {output_csv}, skipping")

    # Build datalist with paths to NIfTI files (skipping already-done)
    datalist = []
    valid_volume_names = []

    for vol_name in volume_names:
        if vol_name in already_done:
            continue
        parts = vol_name.replace(".nii.gz", "").split("_")
        split = parts[0]
        patient_id = parts[1]
        scan_id = parts[2]
        patient_folder = f"{split}_{patient_id}"
        scan_folder = f"{split}_{patient_id}_{scan_id}"
        nii_path = data_dir / patient_folder / scan_folder / vol_name

        if nii_path.exists():
            datalist.append({"image": str(nii_path)})
            valid_volume_names.append(vol_name)
        else:
            print(f"  Warning: {nii_path} not found, skipping")

    if not datalist:
        print("No valid volumes found.")
        return

    print(f"Found {len(datalist)} volumes. Loading Merlin...")

    # Load model
    cache_dir = str(output_csv.parent / "merlin_cache")
    dataloader = DataLoader(
        datalist=datalist,
        cache_dir=cache_dir,
        batchsize=batch_size,
        shuffle=False,
        num_workers=4,
    )

    model = Merlin(RadiologyReport=True)
    model.eval()
    model.to(device)

    # Generate reports (incremental save every SAVE_EVERY volumes)
    SAVE_EVERY = 50
    results = list(existing_results)
    vol_idx = 0
    last_saved = len(results)

    for batch in tqdm(dataloader, desc="Generating reports"):
        images = batch["image"].to(device)
        current_batch_size = images.shape[0]

        organ_reports = defaultdict(list)
        for organ in organ_systems:
            prefix = f"Generate a radiology report for {organ}###\n"
            prefix_in = [prefix] * current_batch_size
            generations = model.generate(
                images,
                prefix_in,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.2,
                max_new_tokens=128,
                stopping_criteria=[EosListStoppingCriteria()],
            )
            for j, gen in enumerate(generations):
                organ_reports[j].append(gen.split("###")[0].strip())

        for j in range(current_batch_size):
            full_report = " ".join(organ_reports[j])
            results.append({
                "VolumeName": valid_volume_names[vol_idx + j],
                "generated_report": full_report,
            })

        vol_idx += current_batch_size

        # Incremental save
        if len(results) - last_saved >= SAVE_EVERY:
            pd.DataFrame(results).to_csv(output_csv, index=False)
            last_saved = len(results)

    # Final save
    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(results)} reports to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Merlin report generation on CT-RATE")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Root directory of CT-RATE dataset")
    parser.add_argument("--reports-csv", type=str, required=True,
                        help="CSV with VolumeName column")
    parser.add_argument("--output-csv", type=str, required=True,
                        help="Output CSV path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--all-organs", action="store_true",
                        help="Generate for all 13 organ systems (default: chest-relevant only)")
    parser.add_argument("--batch-size", type=int, default=1)

    args = parser.parse_args()

    generate_reports(
        data_dir=args.data_dir,
        reports_csv=args.reports_csv,
        output_csv=args.output_csv,
        device=args.device,
        all_organs=args.all_organs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
