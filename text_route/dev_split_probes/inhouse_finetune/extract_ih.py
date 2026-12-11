#!/usr/bin/env python3
"""COLIPRI-CRM pooled embeddings for in-house scans through the verified NIfTI route of the zfix pool
(baselines/inhouse_rerun/zfix/symbolic/pool.py reference_input): NIfTI -> inhouse_rerun.orient.load (flip
table) -> COLIPRI's own image transform -> ColipriExtractor.embed (pool, project, normalize; configs/extract/colipri_inhouse.yaml).
pool.py's smoke found this input equal to the stored cache's input (r >= 0.999).

  smoke  --smoke N: N test scans (both flip_z strata) through this route, cosine against their rows in the stored test
         cache (IH_EMB). Exit 1 if min cosine < 0.99. Writes <out>.json.
  train  all ids of --ids; labels = the 87 worksheet labels (question_to_label order) from patients_train.csv; groups =
         PatientID. Anatomical gate on every model input (pool.signature): lungs above abdominal soft tissue and bone mass
         posterior in >= 90% of scans (stored test cache: 97-98% and 97-99.6%), else exit 1 and nothing is written.

    <lexpert venv> extract_ih.py --ids train_ids.csv --table zfix_all.tsv --out emb/train_ras.pt
    <lexpert venv> extract_ih.py --smoke 16 --test-manifest <manifest_test_zfix.csv> --ref <IH_EMB> --table zfix_all.tsv --out emb/smoke.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

LEX = Path("/workspace/third_party/lexpert")
CONFIG = LEX / "configs/extract/colipri_inhouse.yaml"
EB = Path("/workspace/code/baselines")
Q2L = "/workspace/code/evaluation/results/experiment_inhouse/inhouse_hospital_chest_ct_question_to_label.json"
PATIENTS = "/workspace/code/shared/segmentation_inhouse/symbolic/data/patients_train.csv"


def signature(v) -> dict:
    """copy of zfix/symbolic/pool.signature: model input [1,192,192,192] after ToOrientation SAR, [-1,1] = HU [-1000,1000]"""
    import numpy as np
    v = v.detach().float().cpu().numpy()[0]
    idx = [np.arange(n, dtype=np.float64) / (n - 1) for n in v.shape]

    def cen(m, ax):
        w = m.sum(axis=tuple(a for a in range(3) if a != ax)).astype(np.float64)
        return float((w * idx[ax]).sum() / w.sum()) if w.sum() > 0 else float("nan")
    lung = (v > -0.95) & (v < -0.5); soft = (v > -0.1) & (v < 0.2); bone = v > 0.3
    return {"lung_minus_soft_s": cen(lung, 0) - cen(soft, 0), "bone_a": cen(bone, 1)}


class NiftiSet:
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import numpy as np
        import torch
        import torchio as tio
        from inhouse_rerun import orient
        acc, path = self.items[i]
        img = orient.load(path, acc)
        data = np.asarray(img.dataobj, dtype=np.float32)
        t = self.transform(tio.ScalarImage(tensor=torch.from_numpy(data)[None], affine=img.affine))
        return acc, t.data.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="csv: VolumeName (accnr), patient, nifti_path")
    ap.add_argument("--table", required=True, help="orientation table (accnr, flip_z) covering every scan used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--test-manifest")
    ap.add_argument("--ref")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("IHFT_LOADER_WORKERS", 8)))
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["INHOUSE_ZFIX_TABLE"] = str(Path(a.table).resolve())   # read by orient at import
    import csv
    import numpy as np
    import torch
    sys.path.insert(0, str(EB))

    labels = groups = None
    if a.smoke:
        ref = torch.load(a.ref, map_location="cpu", weights_only=False)
        rid = [str(i) for i in ref["ids"]]; pos = {k: j for j, k in enumerate(rid)}
        flips = {r["accnr"]: r["flip_z"] for r in csv.DictReader(open(a.table), delimiter="\t")}
        man = [(r["VolumeName"].replace(".nii.gz", ""), r["nifti_path"]) for r in csv.DictReader(open(a.test_manifest))]
        man = [m for m in man if m[0] in pos]
        k = a.smoke // 2
        items = [m for m in man if flips.get(m[0]) == "0"][:k] + [m for m in man if flips.get(m[0]) == "1"][:a.smoke - k]
    else:
        rows = list(csv.DictReader(open(a.ids)))
        items = [(r["VolumeName"], r["nifti_path"]) for r in rows]
        if a.limit:
            items = items[: a.limit]; rows = rows[: a.limit]
        q2l = json.load(open(Q2L)); L87 = list(dict.fromkeys(q2l.values()))
        lab = {r["accnr"]: r for r in csv.DictReader(open(PATIENTS))}
        miss = [i for i, _ in items if i not in lab]
        if miss:
            raise SystemExit(f"{len(miss)} scans without labels, e.g. {miss[:3]}")
        labels = torch.tensor([[float(lab[i][c]) > 0.5 for c in L87] for i, _ in items], dtype=torch.float32)
        pat = {r["VolumeName"]: r["patient"] for r in rows}
        groups = [pat[i] for i, _ in items]

    os.chdir(LEX); sys.path.insert(0, str(LEX))
    from omegaconf import OmegaConf
    import scripts.extract as X
    cfg = OmegaConf.load(CONFIG)
    extractor = X._build_extractor(cfg)
    ds = NiftiSet(items, extractor._processor._image_transform)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers,
                                         prefetch_factor=4 if a.workers else None, persistent_workers=a.workers > 0)
    it = iter(loader)                         # fork the loader workers before CUDA is initialised
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor.to(dev)
    t0 = time.time(); ids, embs, sigs = [], [], []
    for n, (acc, x) in enumerate(it, 1):
        sigs.append(signature(x))
        embs.append(extractor.embed(x, None)); ids.append(acc)
        if n % 100 == 0 or n == len(ds):
            print(f"[extract] {n}/{len(ds)}  {(time.time() - t0) / n:.2f} s/scan", flush=True)
    if ids != [i for i, _ in items]:
        raise SystemExit("output order != input order")
    E = torch.stack(embs)
    lung_ok = float(np.mean([s["lung_minus_soft_s"] > 0 for s in sigs]))
    bone_ok = float(np.mean([s["bone_a"] < 0.5 for s in sigs]))
    rec = {"mode": "smoke" if a.smoke else "train", "n": len(ids), "seconds": round(time.time() - t0, 1),
           "device": str(dev), "table": os.environ["INHOUSE_ZFIX_TABLE"], "config": str(CONFIG),
           "share_lung_above_soft": lung_ok, "share_bone_posterior": bone_ok, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.smoke:
        R = torch.nn.functional.normalize(ref["embeddings"][[pos[i] for i in ids]].float(), dim=1)
        cos = (torch.nn.functional.normalize(E, dim=1) * R).sum(1).tolist()
        rec.update({"ref": a.ref, "cosine": dict(zip(ids, [round(c, 5) for c in cos])), "min_cosine": min(cos),
                    "median_cosine": float(np.median(cos)), "passed": min(cos) >= 0.99})
        json.dump(rec, open(out.with_suffix(".json"), "w"), indent=1)
        print(json.dumps({k: rec[k] for k in ("n", "min_cosine", "median_cosine", "passed")}), flush=True)
        sys.exit(0 if rec["passed"] else 1)
    rec["passed"] = lung_ok >= 0.9 and bone_ok >= 0.9
    json.dump(rec, open(out.with_suffix(".json"), "w"), indent=1)
    if not rec["passed"]:
        raise SystemExit(f"anatomical gate failed: lungs above soft tissue {lung_ok:.3f}, bone posterior {bone_ok:.3f}")
    tmp = out.with_name(out.name + ".partial")
    torch.save({"embeddings": E, "labels": labels, "ids": ids, "label_columns": L87, "model_name": "colipri-crm",
                "dataset_name": "inhouse_train_nifti_ras", "groups": groups}, tmp)
    os.replace(tmp, out)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
