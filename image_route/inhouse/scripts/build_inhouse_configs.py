#!/usr/bin/env python3
"""Generate _inhouse (train) + _inhouse_eval (infer) config twins from the source configs.

Loads each source YAML, applies in-house overrides (cached embeddings + German report CSVs +
warm-start from the CT-RATE checkpoint), writes the twins next to the sources. DRY — no
hand-authored 100-line YAMLs.
"""
from __future__ import annotations
import argparse, os, sys, yaml

CFG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "configs", "vlm_3d")
CKPT = "/workspace/checkpoints"

# arm -> (source config stem, CT-RATE checkpoint dir, needs_weights_sidecar)
ARMS = {
    "global": ("perceiver_qwen3vl_2b", f"{CKPT}/perceiver_qwen3vl_2b_ddp4", False),
    "lesion": ("anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
               f"{CKPT}/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion", True),
    "anat":   ("anatomical_medarc_selectmerge_qwen3_5_2b",
               f"{CKPT}/anatomical_medarc_selectmerge_qwen3_5_2b", True),
    # hybrid: v3-labels (compatible with our v3 sidecar), readable ckpt — the GPU3 arm
    # (replaces anat-v1, whose v2-labels config is incompatible with the v3 sidecar).
    "hybrid": ("anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid",
               f"{CKPT}/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid", True),
}


def build(arm, repo, emb_root, rep_root, out_root, epochs):
    stem, ckpt, needs_w = ARMS[arm]
    src = os.path.join(CFG_DIR, f"{stem}.yaml")
    if not os.path.isfile(src):
        sys.exit(f"source config missing: {src}")
    cfg = yaml.safe_load(open(src))

    common = {
        "dedup_recons": False,                       # in-house: opaque accnr stems break the CT-RATE regex
        "ct_rate_root": "/workspace/data/ct_rate",     # valid dir, unused in cached mode
        "preprocess_cache_train": None, "preprocess_cache_val": None,
        "embeddings_dir_train": f"{emb_root}/inhouse/train",
        "train_reports_csv": f"{rep_root}/inhouse_train_reports.csv",
        "init_from_ckpt": ckpt,                     # warm-start (no-FT weights as FT init)
        "epochs": epochs,
        "two_stage_warmup": {"stage1_frac": 0.10, "stage2_frac": 0.03},  # warm-started: don't burn steps
        "val_max_samples": 64,
        "num_workers": 4,                           # 3 arms + symbolic -> avoid ZFS-ARC thrash
        # single-GPU (not the DDP4): bs8 OOMs a 2B; bs2xaccum12 = same eff batch 24
        "per_device_batch_size": 2, "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 12, "gradient_checkpointing": True,
        "wandb_project": None,
    }
    if needs_w:
        lv = "v2" if "v2" in cfg.get("anatomical_labels_config", "") else "v3"  # match the config's labels
        common["weights_dir_train"] = f"{emb_root}/inhouse_weights_{lv}/train"
        common["weights_dir_val"]   = f"{emb_root}/inhouse_weights_{lv}/train"

    # --- train twin: val = dev (in-loop) ---
    tr = dict(cfg); tr.update(common)
    tr["val_reports_csv"] = f"{rep_root}/inhouse_dev_reports.csv"
    tr["embeddings_dir_val"] = f"{emb_root}/inhouse/train"     # dev accnrs live in train emb
    tr["output_dir"] = f"{out_root}/{arm}_inhouse_ft"
    tr["run_name"] = f"{arm}_inhouse_ft"
    yaml.safe_dump(tr, open(os.path.join(CFG_DIR, f"{stem}_inhouse.yaml"), "w"), sort_keys=False)

    # --- eval twin: val = held-out TEST ---
    ev = dict(cfg); ev.update(common)
    ev["val_reports_csv"] = f"{rep_root}/inhouse_test_reports.csv"
    ev["embeddings_dir_val"] = f"{emb_root}/inhouse/test"
    if needs_w:
        lv = "v2" if "v2" in cfg.get("anatomical_labels_config", "") else "v3"
        ev["weights_dir_val"] = f"{emb_root}/inhouse_weights_{lv}/test"
    ev["val_max_samples"] = None
    ev["output_dir"] = f"{out_root}/{arm}_inhouse_ft"
    yaml.safe_dump(ev, open(os.path.join(CFG_DIR, f"{stem}_inhouse_eval.yaml"), "w"), sort_keys=False)
    print(f"[{arm}] wrote {stem}_inhouse.yaml + {stem}_inhouse_eval.yaml (weights={needs_w})",
          file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(CFG_DIR).replace("/configs", ""))
    ap.add_argument("--emb-root", required=True)   # <inhouse_image>/emb
    ap.add_argument("--rep-root", required=True)    # <inhouse_image>/reports
    ap.add_argument("--out-root", required=True)    # <inhouse_image>/out
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--arms", default="global,lesion,anat")
    a = ap.parse_args()
    for arm in a.arms.split(","):
        build(arm.strip(), a.repo, a.emb_root, a.rep_root, a.out_root, a.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
