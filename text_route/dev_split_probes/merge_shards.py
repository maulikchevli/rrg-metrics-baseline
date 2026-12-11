#!/usr/bin/env python3
"""Merge the CPU shard caches of extract_dev.py into one lexpert cache, in dev_ids.csv order.
    <lexpert py> merge_shards.py <variant> [<dev_ids.csv>]     -> emb/dev_<variant>.pt (+ .json)"""
import json, sys, time
from pathlib import Path
import pandas as pd, torch
HERE = Path(__file__).resolve().parent
v = sys.argv[1]; ids_csv = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "dev_ids.csv")
parts = [torch.load(HERE / f"emb/shards/dev_{v}_s{k}.pt", map_location="cpu", weights_only=False) for k in range(4)]
want = list(pd.read_csv(ids_csv)["VolumeName"].astype(str))
row = {}
for p in parts:
    if [str(c) for c in p["label_columns"]] != [str(c) for c in parts[0]["label_columns"]]:
        raise SystemExit("label columns differ between shards")
    for i, vid in enumerate(p["ids"]):
        row[str(vid)] = (p, i)
miss = [w for w in want if w not in row]
if miss:
    raise SystemExit(f"{len(miss)} dev volumes missing from the shards, e.g. {miss[:3]}")
out = dict(parts[0])
out["ids"] = want
out["embeddings"] = torch.stack([row[w][0]["embeddings"][row[w][1]] for w in want])
out["labels"] = torch.stack([row[w][0]["labels"][row[w][1]] for w in want])
if out.get("groups") is not None:
    out["groups"] = [row[w][0]["groups"][row[w][1]] for w in want]
dst = HERE / f"emb/dev_{v}.pt"
torch.save(out, dst)
json.dump({"variant": v, "n": len(want), "from": "4 CPU shards (extract_dev.py)", "time": time.strftime("%Y-%m-%dT%H:%M:%S")},
          open(dst.with_suffix(".json"), "w"), indent=1)
print(f"merged {len(want)} -> {dst}")
