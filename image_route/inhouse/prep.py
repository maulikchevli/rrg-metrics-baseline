"""CPU preflight for orchestrate_imaging.py: imports (inhouse_image code copy), NPZ dir, checkpoints, config twins; then the
token-extraction shards (VolumeName lists; test = held-out, train = train + dev), one CSV per shard and split."""
import csv
import os
import sys

out, n = sys.argv[1], int(sys.argv[2])
import colipri_preprocess  # noqa: E402,F401
import vlm_rrg  # noqa: E402,F401
from vlm_rrg.models.vlm_3d.encoder import ColipriEncoder  # noqa: E402,F401

BR = "/workspace/code/image_route/inhouse"
HERE = os.path.dirname(os.path.abspath(__file__))
assert os.access("/workspace/data/inhouse/preprocessed", os.R_OK), "cannot read the NPZ dir"
for ck in ("perceiver_qwen3vl_2b_ddp4", "anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
           "anatomical_medarc_selectmerge_qwen3_5_2b", "anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid"):
    assert os.path.isdir(f"/workspace/checkpoints/{ck}"), f"missing checkpoint {ck}"
assert len([f for f in os.listdir(f"{HERE}/configs") if f.endswith("_ofix.yaml")]) == 8, "run make_configs.py"
csv.field_size_limit(10 ** 9)
os.makedirs(out, exist_ok=True)
for split, srcs in (("test", ["inhouse_test_reports.csv"]), ("train", ["inhouse_train_reports.csv", "inhouse_dev_reports.csv"])):
    vols = list(dict.fromkeys(r["VolumeName"] for s in srcs for r in csv.DictReader(open(f"{BR}/reports/{s}", newline=""))))
    for i in range(n):
        with open(f"{out}/{split}_{i}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["VolumeName"]); w.writerows([v] for v in vols[i::n])
    print(f"{split}: {len(vols)} volumes -> {n} shards")
print("preflight OK")
