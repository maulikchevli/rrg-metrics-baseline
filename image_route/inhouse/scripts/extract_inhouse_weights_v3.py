#!/usr/bin/env python3
"""Anatomical_weights_v3 sidecar for the in-house cohort (CPU, MULTIPROCESS) — anat/lesion arms.

Per accnr, build (64,13824) fp16 slot->patch weights matching the v3 format:
  slots 0-60  = VISTA multilabel occupancy (from anatomical_labels_v3.yaml ids)
  slots 61-63 = external lesion masks (lung_nodules / pleural / pericardial effusion).
Runs one process pool (32 workers) — the tio resample per accnr is ~25s single-threaded,
so this MUST be parallel. Run ONCE (both splits); the arms skip it via the .done sentinel.

  python scripts/extract_inhouse_weights_v3.py --reports reports/inhouse_train_reports.csv \
      --split train --out-dir emb/inhouse_weights_v3/train --workers 32
"""
from __future__ import annotations
import argparse, csv, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import nibabel as nib
import torch
import torchio as tio

from medregion_preprocess.anatomical_pool import (
    N_PATCHES, build_mask_transform, load_slot_table, mask_to_patch_weights)
from medregion_preprocess.vista3d import resolve_mask_path

DEFAULT_LABELS_YAML = "image_route/configs/anatomical_labels_v3.yaml"
# external lesion masks fill the [-1]-id slots IN ORDER (v3 has 3; v2 has none)
LESION_FILES = ["lung_nodules.nii.gz", "pleural_effusion.nii.gz", "pericardial_effusion.nii.gz"]
VISTA_ROOT = {"train": "/workspace/data/cache/vista_multilabels/inhouse_train",
              "test":  "/workspace/data/cache/vista_multilabels/inhouse_test"}
LESION_ROOT = {"train": "/workspace/data/inhouse/lung_masks_train",
               "test":  "/workspace/data/inhouse/lung_masks"}

_CTX: dict = {}


def _init(yaml_path: str, split: str, out_dir: str, labels_rel: str):
    names, ids = load_slot_table(Path(yaml_path))
    _CTX["names"], _CTX["ids"] = names, ids
    # external-lesion slots = those with ids == [-1], mapped to LESION_FILES in order
    ext = [k for k, i in enumerate(ids) if list(i) == [-1]]
    _CTX["ext_slots"] = {slot: LESION_FILES[j] for j, slot in enumerate(ext) if j < len(LESION_FILES)}
    _CTX["nslots"] = len(names)
    _CTX["labels_rel"] = labels_rel
    _CTX["transform"] = build_mask_transform()
    _CTX["vroot"] = Path(VISTA_ROOT[split]); _CTX["lroot"] = Path(LESION_ROOT[split])
    _CTX["out"] = Path(out_dir)


def _lesion_row(mask_dir: Path, fname: str) -> np.ndarray:
    p = mask_dir / fname
    if not p.is_file():
        return np.zeros(N_PATCHES, dtype=np.float32)
    im = nib.load(str(p))
    arr = (np.asarray(im.dataobj) > 0).astype(np.uint8)
    m192 = _CTX["transform"](tio.LabelMap(tensor=arr[None], affine=im.affine)).data[0].numpy().astype(np.uint8)
    return mask_to_patch_weights(m192, [[1]])[0]


def _one(acc: str):
    op = _CTX["out"] / f"{acc}.pt"
    if op.exists():
        return (acc, "skip")
    try:
        vpath = resolve_mask_path(_CTX["vroot"], acc)
        if not Path(vpath).is_file():
            return (acc, "no-vista")
        im = nib.load(str(vpath))
        arr = np.asarray(im.dataobj, dtype=np.uint8)
        m192 = _CTX["transform"](tio.LabelMap(tensor=arr[None], affine=im.affine)).data[0].numpy().astype(np.uint8)
        weights = mask_to_patch_weights(m192, _CTX["ids"])          # (N,13824); [-1] slots zero
        mask_dir = _CTX["lroot"] / acc
        for slot, fname in _CTX["ext_slots"].items():
            weights[slot] = _lesion_row(mask_dir, fname)
        # main model accepts format_version 'anatomical_weights_v1' (63-slot, labels_v2.yaml)
        # or 'anatomical_weights_v3' (64-slot, labels_v3.yaml). NOT 'v2'.
        fmt = "anatomical_weights_v3" if "v3" in _CTX["labels_rel"] else "anatomical_weights_v1"
        tmp = op.with_suffix(".pt.tmp")
        torch.save({"weights": torch.from_numpy(weights).to(torch.float16),
                    "format_version": fmt, "num_slots": _CTX["nslots"],
                    "labels_yaml": _CTX["labels_rel"]}, tmp)
        tmp.replace(op)
        return (acc, "ok")
    except Exception as e:  # noqa: BLE001
        return (acc, f"err:{type(e).__name__}:{e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--labels-yaml", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[3]
    labels_rel = a.labels_yaml or DEFAULT_LABELS_YAML     # relative path (stamped into cache)
    yaml_path = str(repo / labels_rel)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    nslots = len(load_slot_table(Path(yaml_path))[0])

    with open(a.reports) as f:
        accnrs = [r["VolumeName"].replace(".nii.gz", "") for r in csv.DictReader(f)]
    if a.limit:
        accnrs = accnrs[:a.limit]
    print(f"[weights] {len(accnrs)} accnrs split={a.split} slots={nslots} "
          f"labels={labels_rel} workers={a.workers} -> {out}", flush=True)

    n = {}; t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(yaml_path, a.split, str(out), labels_rel)) as pool:
        for i, fut in enumerate(as_completed([pool.submit(_one, x) for x in accnrs])):
            _, st = fut.result(); k = st.split(":")[0]; n[k] = n.get(k, 0) + 1
            if i % 400 == 0 and i:
                print(f"[weights-v3] {i}/{len(accnrs)} {n} {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"[weights-v3] DONE {n} in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0 if (n.get("ok", 0) + n.get("skip", 0)) else 1


if __name__ == "__main__":
    sys.exit(main())
