"""Cross-cohort comparable classification on the 14 SHARED labels.

CT-RATE (RadBERT-18) and in-house (RATE-87) use different taxonomies -> not
comparable. Following ../probe_bench's cross-dataset concept mapping
(results/labels_overlap.csv), 14 of the CT-RATE-18 labels have a clean in-house
counterpart; the other 4 (Medical material, Arterial wall calcification, Lung
opacity, Pulmonary fibrotic sequela) have no in-house analogue and are dropped.

We collapse BOTH cohorts onto these 14 labels and compute mac-F1 / mic-F1 / CRG
so one set of columns is directly comparable across cohorts.
  CT-RATE : select the 14 columns from the 18-label RadBERT matrix.
  in-house     : for each of the 14, OR the mapped RATE-87 columns.

Writes: BOOTSTRAP_DIR/shared14_ci.json (CT-RATE), BOOTSTRAP_DIR/inhouse_shared14_ci.json (in-house)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, INHOUSE_ARMS, PERSCAN_DIR, BOOTSTRAP_DIR, CT_RATE_GT_LABELS  # noqa: E402
from ci_crg import _crg, _dedup  # noqa: E402

# 14 shared labels: CT-RATE-18 name -> in-house RATE-87 label(s) (OR-ed). From
# probe_bench results/labels_overlap.csv (CT-RATE ∩ in-house). Coronary-wall-calc uses
# probe_bench's cross-dataset "cardiac_calcification" (valve_calcifications); the
# literal alternative heart__coronary_atherosclerosis is one line away.
SHARED: list[tuple[str, list[str]]] = [
    ("Cardiomegaly", ["heart__cardiomegaly"]),
    ("Pericardial effusion", ["heart__pericardial_effusion"]),
    ("Coronary artery wall calcification", ["heart__valve_calcifications"]),
    ("Hiatal hernia", ["mediastinum__hiatal_hernia"]),
    ("Lymphadenopathy", ["mediastinum__lymphadenopathy"]),
    ("Emphysema", ["lungs__emphysema_centrilobular", "lungs__emphysema_paraseptal"]),
    ("Atelectasis", ["lungs__atelectasis"]),
    ("Lung nodule", ["nodule__solid", "nodule__part_solid", "nodule__ground_glass"]),
    ("Pleural effusion", ["pleura__effusion"]),
    ("Mosaic attenuation pattern", ["ild__mosaic_attenuation"]),
    ("Peribronchial thickening", ["bronchi__peribronchial_thickening"]),
    ("Consolidation", ["lungs__consolidation"]),
    ("Bronchiectasis", ["bronchi__bronchiectasis"]),
    ("Interlobular septal thickening", ["ild__septal_thickening"]),
]
CT_SHARED = [c for c, _ in SHARED]


def _ct18_order() -> list[str]:
    with open(CT_RATE_GT_LABELS) as f:
        header = next(csv.reader(f))
    return [h for h in header if h != "VolumeName"]


def _clf(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    C = y_pred.shape[1]
    f1s = []
    tp_a = fp_a = fn_a = 0
    for j in range(C):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f1s.append(2 * p * r / max(p + r, 1e-12))
        tp_a += tp; fp_a += fp; fn_a += fn
    mp = tp_a / max(tp_a + fp_a, 1); mr = tp_a / max(tp_a + fn_a, 1)
    micf1 = 2 * mp * mr / max(mp + mr, 1e-12)
    return {"mac_f1": float(np.mean(f1s)), "mic_f1": float(micf1), "crg": _crg(y_pred, y_true)}


def _boot(y_pred: np.ndarray, y_true: np.ndarray, B: int, seed: int) -> dict:
    N = y_pred.shape[0]
    rng = np.random.default_rng(seed)
    keys = ("mac_f1", "mic_f1", "crg")
    bo = {k: np.empty(B) for k in keys}
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        m = _clf(y_pred[idx], y_true[idx])
        for k in keys:
            bo[k][b] = m[k]
    pt = _clf(y_pred, y_true)
    out = {}
    for k in keys:
        a = bo[k][~np.isnan(bo[k])]
        out[k] = {"point": float(pt[k]),
                  "ci_lo": float(np.percentile(a, 2.5)) if a.size else float("nan"),
                  "ci_hi": float(np.percentile(a, 97.5)) if a.size else float("nan"),
                  "n_studies": int(N)}
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    ct18 = _ct18_order()
    ct_idx = [ct18.index(c) for c in CT_SHARED]   # 14 column indices into the 18

    # ---- CT-RATE: select the 14 columns
    ct: dict = {}
    for arm in ARMS:
        if arm.dataset != "ct_rate":
            continue
        p = PERSCAN_DIR / f"{arm.name}_radbert.json"
        if not p.exists():
            continue
        ps = json.loads(p.read_text()).get("per_scan")
        if not ps:
            continue
        keep = _dedup(ps["volume_names"])
        yp = np.array(ps["y_pred"], np.int32)[keep][:, ct_idx]
        yt = np.array(ps["y_true"], np.int32)[keep][:, ct_idx]
        ct[arm.name] = {"display": arm.display, "group": arm.group,
                        **_boot(yp, yt, args.bootstrap_B, args.seed)}
        print(f"[s14 ct ] {arm.name:26s} macF1 {100*ct[arm.name]['mac_f1']['point']:5.1f}  "
              f"CRG {ct[arm.name]['crg']['point']:.3f}")
    (BOOTSTRAP_DIR / "shared14_ci.json").write_text(json.dumps(ct, indent=2))

    # ---- in-house: OR the mapped RATE-87 columns into the 14
    inhouse: dict = {}
    for arm in INHOUSE_ARMS:
        p = PERSCAN_DIR / f"{arm.name}_rate87.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        labels = d["labels"]
        li = {l: i for i, l in enumerate(labels)}
        cols = []
        for _ct, mlabs in SHARED:
            idxs = [li[m] for m in mlabs if m in li]
            cols.append(idxs)
        yp87 = np.array(d["y_pred"], np.int32)
        yt87 = np.array(d["y_true"], np.int32)
        yp = np.stack([(yp87[:, ix].max(axis=1) if ix else np.zeros(yp87.shape[0], np.int32)) for ix in cols], axis=1)
        yt = np.stack([(yt87[:, ix].max(axis=1) if ix else np.zeros(yt87.shape[0], np.int32)) for ix in cols], axis=1)
        inhouse[arm.name] = {"display": arm.display, "group": arm.group, "ft": arm.ft,
                         **_boot(yp, yt, args.bootstrap_B, args.seed)}
        print(f"[s14 inhouse] {arm.name:26s} macF1 {100*inhouse[arm.name]['mac_f1']['point']:5.1f}  "
              f"CRG {inhouse[arm.name]['crg']['point']:.3f}")
    (BOOTSTRAP_DIR / "inhouse_shared14_ci.json").write_text(json.dumps(inhouse, indent=2))
    print(f"[s14] wrote shared14_ci.json ({len(ct)}) + inhouse_shared14_ci.json ({len(inhouse)})")


if __name__ == "__main__":
    main()
