#!/usr/bin/env python3
"""COLIPRI-CRM pooled embeddings (lexpert recipe: configs/extract/colipri_ctrate.yaml, pool+project+normalize) for a
list of CT-RATE volumes, in one of two orientation variants:

  stored  lexpert's CT-RATE path unchanged. This is the path behind lexpert/results/embeddings/colipri-crm_ctrate.pt,
          the val cache that the stored CT-RATE probe used; the dev probe for the CT-RATE test set must see the same
          input as that cache.
  ras     the torchio worker gets diag(-1,-1,1,1) @ affine. lexpert's _LoadCTRateNii hands torchio an LPS affine,
          which torchio reads as RAS (zfix README: L/R and A/P mirrored). zfix fixed this for the in-house loader
          (pool.ras_worker, keyed on _space == 'LPS'); _LoadCTRateNii sets no _space, so here the flip is applied to
          every sample that carries an affine. The in-house zfix embeddings are on this corrected input, so the
          probe that is applied in-house is fitted on this variant.

    <lexpert venv> extract_dev.py --variant stored|ras --ids <csv with VolumeName> --data-dir /workspace/data/ct_rate/train
                                  --out <emb.pt> [--limit N] [--capture <inputs.pt>]

lexpert code is imported unchanged (read only). Output: the lexpert cache format (batch.save) + a json record.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

LEX = Path("/workspace/third_party/lexpert")
CONFIG = LEX / "configs/extract/colipri_ctrate.yaml"
LABELS = Path("/workspace/data/ct_rate/reports/train_predicted_labels.csv")
META_TRAIN = Path("/workspace/data/ct_rate/train_metadata.csv")
META_VAL = Path("/workspace/data/ct_rate/validation_metadata.csv")
LABELS_VAL = Path("/workspace/data/ct_rate/reports/valid_predicted_labels.csv")


def ras_worker(worker):
    import numpy as np
    flip = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)

    def fn(sample):
        if sample.get("affine") is not None:
            sample = dict(sample)
            sample["affine"] = flip @ np.asarray(sample["affine"], dtype=np.float32)
        return worker(sample)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("stored", "ras"), required=True)
    ap.add_argument("--ids", required=True, help="csv with a VolumeName column")
    ap.add_argument("--data-dir", default="/workspace/data/ct_rate/train")
    ap.add_argument("--split", choices=("train", "val"), default="train", help="which labels/metadata csv to use")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--capture", default=None, help="save the model inputs (smoke only)")
    a = ap.parse_args()
    a.out, a.ids = str(Path(a.out).resolve()), str(Path(a.ids).resolve())
    a.capture = str(Path(a.capture).resolve()) if a.capture else None

    import pandas as pd
    import torch
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    want = list(pd.read_csv(a.ids)["VolumeName"].astype(str))
    if a.limit:
        want = want[: a.limit]
    lab = pd.read_csv(LABELS if a.split == "train" else LABELS_VAL)
    sub = lab[lab["VolumeName"].isin(set(want))]
    missing = sorted(set(want) - set(sub["VolumeName"]))
    if missing:
        raise SystemExit(f"{len(missing)} volumes without labels, e.g. {missing[:3]}")
    labels_csv = out.with_suffix(".labels.csv")
    sub.to_csv(labels_csv, index=False)

    os.chdir(LEX)
    sys.path.insert(0, str(LEX))
    from omegaconf import OmegaConf
    import scripts.extract as X
    from lexpert.embeddings import extract_embeddings
    cfg = OmegaConf.load(CONFIG)
    cfg.dataset.labels_csv = str(labels_csv)
    cfg.dataset.data_dir = a.data_dir
    cfg.dataset.metadata_csv = str(META_TRAIN if a.split == "train" else META_VAL)
    cfg.cache_path = str(out)
    extractor = X._build_extractor(cfg)
    if a.variant == "ras":
        extractor.worker_preprocess = ras_worker(extractor.worker_preprocess)
    dataset = X._build_dataset(cfg, extractor)
    got = [str(d["id"]) for d in dataset.data]
    lost = sorted(set(want) - set(got))
    if lost:
        raise SystemExit(f"dataset dropped {len(lost)} volumes (no metadata or file?), e.g. {lost[:3]}")

    captured = {}
    if a.capture:
        emb0 = extractor.embed

        def embed(volume, meta=None):
            captured[len(captured)] = volume.detach().float().cpu().clone()
            return emb0(volume, meta)
        extractor.embed = embed

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nw = int(os.environ.get("DEVPROBE_LOADER_WORKERS", cfg.loader.get("num_workers", 8)))
    t0 = time.time()
    batch = extract_embeddings(extractor=extractor, dataset=dataset, dataset_name=cfg.dataset.name, device=dev,
                               num_workers=nw, prefetch_factor=(int(cfg.loader.get("prefetch_factor", 4)) if nw else None),
                               pin_memory=cfg.loader.get("pin_memory"))
    secs = time.time() - t0
    tmp = out.with_name(out.name + ".partial")
    batch.save(tmp)
    os.replace(tmp, out)                      # atomic: the launcher never sees a half-written cache
    if a.capture:
        torch.save({"ids": list(batch.ids), "inputs": [captured[i] for i in range(len(captured))]}, a.capture)
    rec = {"variant": a.variant, "n": len(batch.ids), "seconds": round(secs, 1), "device": str(dev),
           "config": str(CONFIG), "ids_csv": a.ids, "labels_csv": str(labels_csv), "data_dir": a.data_dir,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(rec, open(out.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
