"""MedARC on the CT-RATE validation set via the official evaluator (see PREPROCESSING.md).

Builds a LLaVA-style manifest for this job's volumes and runs MedARC's own V3 evaluator
(Qwen-VL-Series-Finetune/src/eval/eval_med_MedARC_V3.py: visual attention + text similarity + online
3DINO saliency) unmodified, with the paper configuration from scripts_med/eval_stage_3_volume_dins_common.sh
(tau 0.9, rho 0.05, text 0.3, 3DINO 0.3, greedy, 1,024 new tokens for reports, 128 frames, <=384x384).
Its predictions_volume_dins_v3.jsonl (resumable) is then written to parts/<tag>.csv like every other arm.

    python infer.py [--shard i/n] [--limit N] [--volumes a,b] [--out-dir DIR] [--dry-run] [--prompt TEXT]
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import cohort, ctrate  # noqa: E402

ARM = "medarc"
THREE_DINO_ROOT = Path(os.environ["THREE_DINO_ROOT"])
# The CT-RATE report manifest MedARC was trained/evaluated with (validation_reports_cleaned_med_readable.json)
# is not public, and the paper does not state the instruction. The only report prompt in the official repo
# is the manifest example in dataset/README.md: "<video>\nDescribe the findings." We use it.
PROMPT = "Describe the findings."


def official_args(manifest, raw_dir, mode):
    """eval_stage_3_volume_dins_common.sh COMMON_ARGS + run_reports(), paper defaults, V3."""
    return [
        "eval_med_MedARC_V3.py", "--mode", mode,
        "--model-path", os.environ["MODEL_PATH"], "--model-base", os.environ["MODEL_BASE"],
        "--image-folder", str(ctrate.VAL_ROOT), "--data-path", str(manifest), "--output-dir", str(raw_dir),
        "--dtype", "bf16", "--device-map", "auto", "--attn-implementation", "sdpa",
        "--num-beams", "1", "--temperature", "0.0", "--top-p", "0.9",
        "--nframes", "128", "--video-min-pixels", "100352", "--video-max-pixels", "147456",
        "--num-save-samples", "32", "--sample-seed", "42",
        "--volume-dins-tau", "0.9", "--volume-dins-temperature", "2.0", "--volume-dins-contextual-ratio", "0.05",
        "--volume-dins-text-weight", "0.3", "--volume-dins-text-temperature", "0.07",
        "--volume-dins-vfm-weight", "0.3", "--volume-dins-vfm-temperature", "0.2",
        "--three-dino-root", str(THREE_DINO_ROOT),
        "--three-dino-config-file", str(THREE_DINO_ROOT / "dinov2/configs/train/vit3d_highres"),
        "--three-dino-checkpoint", str(THREE_DINO_ROOT / "3dino_vit_weights.pth"),
        "--three-dino-device", "cuda", "--three-dino-output-dtype", "float16",
        "--max-new-tokens", "1024",
    ]


def references():
    with open(ctrate.REPORTS_CSV, newline="", encoding="utf-8") as f:
        return {r["VolumeName"]: (r.get("Findings_EN") or "").strip() for r in csv.DictReader(f)}


def write_part(raw_dir, out_dir, tag):
    """The V3 evaluator's predictions_volume_dins_v3.jsonl (record_id = VolumeName) -> parts/<tag>.csv + .raw.jsonl."""
    rows = {}
    for pred in sorted(raw_dir.glob("predictions*.jsonl")):
        for ln in open(pred, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                rows[r.get("record_id") or r["sample_id"].split("::")[0]] = r
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    with open(parts / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName", "generated_report"])
        for v, r in rows.items():
            w.writerow([v, (r.get("prediction") or "").strip()])
    with open(parts / f"{tag}.raw.jsonl", "w", encoding="utf-8") as f:
        for v, r in rows.items():
            f.write(json.dumps({"VolumeName": v, "arm": ARM, **r}, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    ap = ctrate.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--cohort", choices=["ctrate", "inhouse"], default="ctrate",
                    help="inhouse: the in-house chest-CT test set (common/cohort.py); absolute NIfTI paths")
    args = ap.parse_args()

    if args.cohort == "ctrate":
        vols = ctrate.resolve_volumes(args)
        video = lambda v: str(ctrate.volume_path(v).relative_to(ctrate.VAL_ROOT))  # noqa: E731
        default_out = ctrate.results_dir(ARM)
    else:
        vols = cohort.volumes(args.cohort, args)
        video = lambda v: str(cohort.path(args.cohort, v))  # noqa: E731  (absolute: the evaluator keeps it)
        default_out = cohort.results_dir(args.cohort, ARM)
    tag = ctrate.part_tag(args.shard, args.limit, args.volumes)
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    raw_dir = out_dir / "medarc_raw" / tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    done_elsewhere = set()          # volumes already reported by other jobs (e.g. the smoke test)
    for p in (out_dir / "parts").glob("*.csv") if (out_dir / "parts").exists() else []:
        if p.stem != tag:
            with open(p, newline="", encoding="utf-8") as f:
                done_elsewhere |= {r["VolumeName"] for r in csv.DictReader(f)}
    todo = [v for v in vols if v not in done_elsewhere]
    refs = references() if args.cohort == "ctrate" else {}   # only used by the evaluator's metric mode
    records = [{"id": v, "video": video(v),
                "conversations": [{"from": "human", "value": "<video>\n" + args.prompt},
                                  {"from": "gpt", "value": refs.get(v, "")}]} for v in todo]
    manifest = raw_dir / "manifest.json"
    manifest.write_text(json.dumps(records, ensure_ascii=False))
    ctrate.log(f"{len(vols)} volumes selected, {len(vols) - len(todo)} done in other parts, {len(todo)} in "
               f"{manifest} (the evaluator resumes from {raw_dir / 'predictions_volume_dins_v3.jsonl'}) | prompt {args.prompt!r}")
    if todo:
        import eval_med_volume_dins_common as medarc   # official evaluator (PYTHONPATH from env.sh)
        sys.argv = official_args(manifest, raw_dir, "dry-run" if args.dry_run else "infer")
        medarc.main(version=3)
    if args.dry_run:
        return 0
    n = write_part(raw_dir, out_dir, tag)
    ctrate.log(f"done: {n}/{len(todo)} reports -> {out_dir / 'parts' / (tag + '.csv')}")
    return 0 if n >= len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
