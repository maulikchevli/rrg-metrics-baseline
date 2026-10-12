"""Orientation-fix twins of the in-house imaging-arm configs -> configs/<stem>_inhouse[_eval]_ofix.yaml.
Same recipe; only the token dirs (emb/inhouse -> emb/inhouse_ofix), the FT output dir, the run name and the FT epochs change.
FT epochs default 4 (EPOCHS=...): in the old 12-epoch runs the dev loss bottomed at epoch 4 (lesion 1.259, anat 1.265,
global 1.241 @4.07) and rose to ~1.58 by epoch 12 (overfitting), and the FT evals used the epoch-12 model."""
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BR = "/workspace/code/image_route/inhouse"
SRC = Path(BR) / "image_route/configs"
ARMS = {"global": "perceiver_qwen3vl_2b", "lesion": "anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
        "anat": "anatomical_medarc_selectmerge_qwen3_5_2b",
        "hybrid": "anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid"}
(HERE / "configs").mkdir(exist_ok=True)
for arm, stem in ARMS.items():
    for suf in ("_inhouse", "_inhouse_eval"):
        cfg = yaml.safe_load(open(SRC / f"{stem}{suf}.yaml"))
        changed = []
        for k, v in cfg.items():
            if isinstance(v, str) and f"{BR}/emb/inhouse/" in v:
                cfg[k] = v.replace(f"{BR}/emb/inhouse/", f"{BR}/emb/inhouse_ofix/"); changed.append(k)
        assert sorted(changed) == ["embeddings_dir_train", "embeddings_dir_val"], (stem, suf, changed)
        cfg["output_dir"] = f"{BR}/out_ofix/{arm}_inhouse_ft"
        if suf == "_inhouse":
            cfg["run_name"] = f"{arm}_inhouse_ft_ofix"
            cfg["epochs"] = int(os.environ.get("EPOCHS", "4"))
            # fallback twin with the original micro-batch (2 x 12): used if the faster variant fails (e.g. OOM)
            yaml.safe_dump(cfg, open(HERE / "configs" / f"{stem}{suf}_ofix_bs2.yaml", "w"), sort_keys=False)
            # same effective batch (2 x 12 = 24), bigger micro-batches: the old runs spent ~1.8 s per 2-sample
            # micro-batch (~15x the compute; flash-attn-2 + grad checkpointing keep memory small)
            bs = int(os.environ.get("FT_BS", "8")); eff = cfg["per_device_batch_size"] * cfg["gradient_accumulation_steps"]
            assert eff % bs == 0, (eff, bs)
            cfg["per_device_batch_size"], cfg["gradient_accumulation_steps"] = bs, eff // bs
            cfg["per_device_eval_batch_size"] = bs
        yaml.safe_dump(cfg, open(HERE / "configs" / f"{stem}{suf}_ofix.yaml", "w"), sort_keys=False)
        print(f"[{arm}] {stem}{suf}_ofix.yaml: {', '.join(changed)} -> emb/inhouse_ofix; output_dir -> out_ofix")
