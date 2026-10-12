"""CRG Score (Hamamci et al. 2025, arXiv:2505.17167) + study-level bootstrap CI.

Distribution-aware, label-based clinical metric. Binary-label form:
  T = total label slots, A = #GT-positive labels (TN ignored)
  w_TP = w_FN = (T - A) / (2A) ,  w_FP = 1
  s = TP*w_TP - FN*w_FN - FP*w_FP ;  S_max = A*w_TP
  CRG = S_max / (2*S_max - s)          -> 1 perfect, 1/3 trivial, range [0,1]
Dataset-level (NOT report-averaged): TP/FN/FP and T/A are totals over the
resampled studies, so w is recomputed per bootstrap draw.

Computed from the per-scan label matrices already on disk:
  CT-RATE : per_scan/<arm>_radbert.json  (18-label RadBERT), dedup lowest recon
  in-house     : per_scan/<arm>_rate87.json   (87-label RATE, 1 scan/study)

Writes: BOOTSTRAP_DIR/crg_ci.json (CT-RATE), BOOTSTRAP_DIR/inhouse_crg_ci.json (in-house)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, INHOUSE_ARMS, PERSCAN_DIR, BOOTSTRAP_DIR  # noqa: E402


def _crg(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    T = int(y_true.size)
    A = int(y_true.sum())
    if A == 0 or A == T:
        return float("nan")
    w = (T - A) / (2.0 * A)
    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    s = TP * w - FN * w - FP * 1.0
    S_max = A * w
    return S_max / (2.0 * S_max - s)


def _bootstrap(y_pred: np.ndarray, y_true: np.ndarray, B: int, seed: int) -> dict:
    N = y_pred.shape[0]
    rng = np.random.default_rng(seed)
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        boots[b] = _crg(y_pred[idx], y_true[idx])
    arr = boots[~np.isnan(boots)]
    return {"point": float(_crg(y_pred, y_true)),
            "ci_lo": float(np.percentile(arr, 2.5)) if arr.size else float("nan"),
            "ci_hi": float(np.percentile(arr, 97.5)) if arr.size else float("nan"),
            "n_studies": int(N)}


def _study(v: str) -> str:
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", v))


def _recon(v: str) -> int:
    m = re.search(r"_(\d+)\.nii\.gz$", v)
    return int(m.group(1)) if m else 0


def _dedup(vnames: list[str]) -> list[int]:
    best: dict[str, tuple[int, int]] = {}
    for i, vn in enumerate(vnames):
        s, r = _study(vn), _recon(vn)
        if s not in best or r < best[s][0]:
            best[s] = (r, i)
    return sorted(v[1] for v in best.values())


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    # ---- CT-RATE (18-label RadBERT)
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
        yp = np.array(ps["y_pred"], np.int32)[keep]
        yt = np.array(ps["y_true"], np.int32)[keep]
        ct[arm.name] = {"display": arm.display, "group": arm.group,
                        **_bootstrap(yp, yt, args.bootstrap_B, args.seed)}
        print(f"[crg ct ] {arm.name:28s} {ct[arm.name]['point']:.3f} "
              f"[{ct[arm.name]['ci_lo']:.3f},{ct[arm.name]['ci_hi']:.3f}]")
    (BOOTSTRAP_DIR / "crg_ci.json").write_text(json.dumps(ct, indent=2))

    # ---- in-house (87-label RATE)
    inhouse: dict = {}
    for arm in INHOUSE_ARMS:
        p = PERSCAN_DIR / f"{arm.name}_rate87.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        yp = np.array(d["y_pred"], np.int32)
        yt = np.array(d["y_true"], np.int32)
        inhouse[arm.name] = {"display": arm.display, "group": arm.group, "ft": arm.ft,
                         **_bootstrap(yp, yt, args.bootstrap_B, args.seed)}
        print(f"[crg inhouse] {arm.name:28s} {inhouse[arm.name]['point']:.3f} "
              f"[{inhouse[arm.name]['ci_lo']:.3f},{inhouse[arm.name]['ci_hi']:.3f}]")
    (BOOTSTRAP_DIR / "inhouse_crg_ci.json").write_text(json.dumps(inhouse, indent=2))
    print(f"[crg] wrote crg_ci.json ({len(ct)}) + inhouse_crg_ci.json ({len(inhouse)})")


if __name__ == "__main__":
    main()
