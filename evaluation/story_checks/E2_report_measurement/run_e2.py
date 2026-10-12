"""E2 in-house measurement against the radiologist reports (replaces the worksheet-based mP / mR in the in-house lead
table, after review feedback). All 15 in-house lead-table systems plus the six re-run image arms (*_imgfix).

Matching = the report part of ci_inhouse_measurement.score_arm_per_study, unchanged: every mm/cm number of the generated
report (_nums_mm) is matched one-to-one to the numbers of the reference befund within max(1 mm, 10%) (greedy by
increasing difference, as _one_to_one with _NUMT). Each system is scored on its own prediction file, befund looked up in
targets_test.csv (as the existing scorer).
  mP  = matched / emitted numbers, on de-duplicated reports (score_collapsed.collapse, the lead tables' mP rule)
  mR  = matched / the befund's numbers (raw reports)
  mF1 = harmonic of mP and mR;  MAE = mean |difference| over the matched pairs (raw reports)
Study bootstrap B=1000, seed 20261007. Per-system null of mR: K=500 study permutations (as A3), NET with CI.

    python3 run_e2.py     (CPU, ~2 min on 32 cores)
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
import ci_inhouse_measurement as M  # noqa: E402

sys.path.insert(0, str(C.SCORES))
from score_collapsed import collapse  # noqa: E402

K = 500
BEFUND = {r["accnr"]: r["befund"] for r in csv.DictReader(open(M.TARGETS_CSV, newline=""))}
G: dict = {}


def pairs(ps, rs):
    """ci_inhouse_measurement._one_to_one with _NUMT, returning the matched |p - r|."""
    cand = sorted((abs(p - r), i, j) for i, p in enumerate(ps) for j, r in enumerate(rs) if abs(p - r) <= M._NUMT(r))
    up, ur, out = set(), set(), []
    for d, i, j in cand:
        if i not in up and j not in ur:
            up.add(i); ur.add(j); out.append(d)
    return out


def metrics(s):
    """s (..., 6) = [m, pred, gt, m_c, pred_c, abs] sums -> dict"""
    with np.errstate(invalid="ignore", divide="ignore"):
        P = 100 * s[..., 3] / s[..., 4]
        R = 100 * s[..., 0] / s[..., 2]
        return {"mP": P, "mR": R, "mF1": 2 * P * R / (P + R), "MAE": s[..., 5] / s[..., 0],
                "mP_raw": 100 * s[..., 0] / s[..., 1]}


def run(key):
    preds = G[key]
    keys = sorted(preds)
    ps = [M._nums_mm(preds[k]) for k in keys]
    psc = [M._nums_mm(collapse(preds[k])[0]) for k in keys]
    rs = [M._nums_mm(BEFUND.get(k, "")) for k in keys]
    rec = np.zeros((len(keys), 6))
    for i in range(len(keys)):
        pr = pairs(ps[i], rs[i])
        rec[i] = [len(pr), len(ps[i]), len(rs[i]), len(pairs(psc[i], rs[i])), len(psc[i]), sum(pr)]
    W = np.stack([np.bincount(b, minlength=len(keys)) for b in C.boot_idx(len(keys))]).astype(float)
    pt, bt = metrics(rec.sum(0)), metrics(W @ rec)
    out = {"display": C.display("inhouse", key.replace("_prefix", "").replace("_imgfix", "")), "n": len(keys),
           "emit": int(rec[:, 1].sum())}
    for k in pt:
        v = float(pt[k])
        out[k] = {"point": v if v == v else None, "ci": list(C.ci(bt[k])) if v == v else None}
    # per-system null of mR: prediction of study i against the befund numbers of study p(i)
    idx = [i for i, k in enumerate(keys) if k in BEFUND]
    n = len(idx)
    rng = np.random.default_rng(C.SEED)
    gt = rec[idx, 2]
    hit = rec[idx, 0]
    hn = np.zeros(n); gn = np.zeros(n); null = np.empty(K)
    for b in range(K):
        p = rng.permutation(n)
        h = np.array([len(pairs(ps[idx[i]], rs[idx[p[i]]])) for i in range(n)], float)
        null[b] = 100 * h.sum() / gt.sum()
        hn += h; gn += gt[p]
    hn /= K; gn /= K
    Wn = np.stack([np.bincount(b, minlength=n) for b in C.boot_idx(n)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ob, nb = 100 * (Wn @ hit) / (Wn @ gt), 100 * (Wn @ hn) / (Wn @ gn)
    obs = 100 * hit.sum() / gt.sum()
    out["mR_null"] = {"mean": float(null.mean()), "range": list(C.ci(null)), "net": float(obs - null.mean()),
                      "net_ci": list(C.ci(ob - nb)), "net_norm": float(100 * (obs - null.mean()) / (100 - null.mean())),
                      "net_norm_ci": list(C.ci(100 * (ob - nb) / (100 - nb)))}
    return key, out


def main():
    import score_loc as SL
    _, sy = C.reports("inhouse")
    prefix = {n: p for n, _, _, p in SL.inhouse_arms()}          # the original (mirrored-token) image-arm reports
    for k, _, g in C.INHOUSE_SYSTEMS:
        if g == "image":                       # every image arm: the original run, plus the active re-run if any
            G[f"{k}_prefix"] = prefix[k]
            if k in C.IMGFIX and (C.IMGFIX_REPORTS / f"{C.IMGFIX[k]}.csv").exists():
                G[f"{k}_imgfix"] = C._csv_preds(C.IMGFIX_REPORTS / f"{C.IMGFIX[k]}.csv", "accnr")
        else:
            G[k] = sy[k]
    res = {"systems": {}}
    with Pool(min(32, len(G))) as pool:
        for key, out in pool.imap_unordered(run, list(G)):
            res["systems"][key] = out
            g = lambda m: out[m]["point"] if out[m]["point"] is not None else float("nan")  # noqa: E731
            print(f"  {key:34s} emit {out['emit']:6d}  mP {g('mP'):5.1f} (raw {g('mP_raw'):5.1f})  mR {g('mR'):5.1f} "
                  f"null {out['mR_null']['mean']:5.1f} NET {out['mR_null']['net']:+5.1f}  mF1 {g('mF1'):5.1f}  MAE {g('MAE'):.2f}",
                  flush=True)
    (HERE / "e2_report_measurement.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
