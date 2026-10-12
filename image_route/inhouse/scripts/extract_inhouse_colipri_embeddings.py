#!/usr/bin/env python3
"""Extract COLIPRI dense patch embeddings for the in-house(=CT) cohort from our NPZ cache.

Fork of extract_colipri_embeddings.py that reads OUR per-accnr NPZ (int16 HU [X,Y,Z] +
LPS direction/spacing/origin) instead of CTRateDataset — so no nii.gz / CT-RATE cache
needed. Same output contract: <accnr>.pt = {"tokens": (13824,768) bf16}. Resumable.

  PYTHONPATH=<inhouse_image> python scripts/extract_inhouse_colipri_embeddings.py \
      --accnrs <csv-with-accnr-col> --npz-dir /workspace/data/inhouse/preprocessed \
      --out-dir emb/inhouse/train --gpu 0
"""
from __future__ import annotations
import argparse, csv, sys, time
from pathlib import Path
import numpy as np
import torch
import torchio as tio

from colipri_preprocess import PreprocessConfig
from colipri_preprocess.pipeline import preprocess_ct
from vlm_rrg.models.vlm_3d.encoder import ColipriEncoder

IMAGE_SIZE = 192
EXPECTED_SEQ = (IMAGE_SIZE // 8) ** 3   # 13824


def _affine(z) -> np.ndarray:
    """4x4 affine from NPZ direction(3x3)/spacing(3)/origin(3) (LPS)."""
    d = np.asarray(z["direction"], dtype=np.float64).reshape(3, 3)
    s = np.asarray(z["spacing"], dtype=np.float64).ravel()[:3]
    o = np.asarray(z["origin"], dtype=np.float64).ravel()[:3]
    A = np.eye(4)
    A[:3, :3] = d @ np.diag(s)
    A[:3, 3] = o
    return A


def _load_accnrs(path: str, col: str) -> list[str]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    key = col if rows and col in rows[0] else list(rows[0].keys())[0]
    return [str(r[key]).replace(".nii.gz", "") for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accnrs", required=True, help="CSV with an accnr/VolumeName column")
    ap.add_argument("--accnr-col", default="accnr")
    ap.add_argument("--npz-dir", default="/workspace/data/inhouse/preprocessed")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    accnrs = _load_accnrs(a.accnrs, a.accnr_col)
    if a.limit:
        accnrs = accnrs[:a.limit]
    pp = PreprocessConfig(pipeline="colipri", input_size=IMAGE_SIZE, spacing=2.0)
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = ColipriEncoder(freeze=True).to(device).eval()
    print(f"[inhouse-extract] {len(accnrs)} accnrs -> {out} on {device}", flush=True)

    ok = skip = err = 0
    t0 = time.time()
    with torch.inference_mode():
        for i, acc in enumerate(accnrs):
            op = out / f"{acc}.pt"
            if op.exists():
                try:
                    c = torch.load(op, map_location="cpu", weights_only=True)
                    if isinstance(c, dict) and c.get("tokens") is not None \
                            and c["tokens"].shape[0] == EXPECTED_SEQ:
                        skip += 1; continue
                except Exception:
                    pass
            npz = Path(a.npz_dir) / f"{acc}.npz"
            if not npz.is_file():
                err += 1; print(f"[inhouse-extract] MISSING npz {acc}", flush=True); continue
            try:
                z = np.load(npz)
                hu = np.asarray(z["image"]).astype(np.float32)          # [X,Y,Z]
                img = tio.ScalarImage(tensor=hu[None], affine=_affine(z))  # (1,X,Y,Z)
                vol = preprocess_ct(source=img, config=pp).data.float()    # (1,192,192,192) in [-1,1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    tok = encoder(vol[None].to(device))                    # (1,N,768)
                assert tok.shape[1] == EXPECTED_SEQ, f"seq {tok.shape[1]} != {EXPECTED_SEQ}"
                torch.save({"tokens": tok[0].to(torch.bfloat16).cpu().clone()}, op)
                ok += 1
            except Exception as e:  # noqa: BLE001
                err += 1; print(f"[inhouse-extract] ERR {acc}: {type(e).__name__}: {e}", flush=True)
            if i % 50 == 0 and i:
                r = (ok + err) / max(time.time() - t0, 1e-6)
                print(f"[inhouse-extract] {i}/{len(accnrs)} ok={ok} skip={skip} err={err} "
                      f"{r:.2f}/s", flush=True)
    print(f"[inhouse-extract] DONE ok={ok} skip={skip} err={err} in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0 if ok or skip else 1


if __name__ == "__main__":
    sys.exit(main())
