"""A3 (location): per-system null for the localization metrics with the unchanged scorer (loc_extract.extract +
score_loc.study_counts): each system's reports scored against other studies' references, K=100 random derangements.

Metrics: side F1, lobe F1, segment F1 (finding-aware), lobe F1 | detection, lobe F1 any (finding-agnostic).
Null = mean over K of the micro F1; NET = score - null; NET interval = patient-level bootstrap (B=1000) of
F1(obs counts) - F1(K-averaged counts of the same prediction studies).

    python3 a3_loc.py [--datasets ctrate inhouse]     (CPU, ~1-2 min on 64 cores; reads both cohorts' report texts)
A run on a subset of cohorts keeps the other cohort's entries of a3_loc.json as they are.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from loc_extract import extract  # noqa: E402
from score_loc import study_counts  # noqa: E402

K = 100
METRICS = {"side": "aware_side", "lobe": "aware_lobe", "seg": "aware_seg", "lobe_det": "det_lobe", "lobe_any": "agn_lobe"}
G: dict = {}


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * 2 * tp / (2 * tp + fp + fn)


def counts_matrix(gold_list, pred_list):
    """-> (n, len(METRICS), 3)"""
    out = np.zeros((len(pred_list), len(METRICS), 3))
    for i, (g, p) in enumerate(zip(gold_list, pred_list)):
        r = study_counts(g, p)
        out[i] = [r[k] for k in METRICS.values()]
    return out


def run(job):
    ds, key = job
    keys, gold = G[ds]["keys"], G[ds]["gold"]
    _, sy = C.reports(ds)
    preds = [extract(sy[key].get(s, "")) for s in keys]
    obs = counts_matrix(gold, preds)
    D = G[ds]["D"]
    null_f, avg = [], np.zeros_like(obs)
    for d in D:
        c = counts_matrix([gold[j] for j in d], preds)
        null_f.append(f1(c.sum(0)))
        avg += c
    avg /= len(D)
    null_f = np.array(null_f)                          # (K, M)
    W = C.boot_weights(keys)
    ob, nb = f1(C.bsum(W, obs)), f1(C.bsum(W, avg))  # (B, M)
    score = f1(obs.sum(0))
    out = {}
    for m, name in enumerate(METRICS):
        nm = float(null_f[:, m].mean())
        out[name] = {"score": float(score[m]), "score_ci": C.ci(ob[:, m]), "null": nm, "null_range": C.ci(null_f[:, m]),
                     "net": float(score[m]) - nm, "net_ci": C.ci(ob[:, m] - nb[:, m]),
                     "net_norm": 100 * (float(score[m]) - nm) / (100 - nm),
                     "net_norm_ci": C.ci(100 * (ob[:, m] - nb[:, m]) / (100 - nb[:, m])),
                     "counts": obs.sum(0)[m].astype(int).tolist()}
    return ds, key, out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctrate", "inhouse"], choices=["ctrate", "inhouse"])
    dss = ap.parse_args().datasets
    jobs = []
    for ds in dss:
        ref, _ = C.reports(ds)
        keys = sorted(ref)
        with Pool(64) as pool:
            gold = pool.map(extract, [ref[s] for s in keys], chunksize=32)
        G[ds] = {"keys": keys, "gold": gold, "D": C.derangements(len(keys), K)}
        jobs += [(ds, k) for k, _, _ in C.systems(ds)]
    old = json.loads((HERE / "a3_loc.json").read_text()) if (HERE / "a3_loc.json").exists() else {}
    res = {ds: ({} if ds in dss else old.get(ds, {})) for ds in ("ctrate", "inhouse")}
    with Pool(min(64, len(jobs))) as pool:
        for ds, key, out in pool.imap_unordered(run, jobs):
            res[ds][key] = {"display": C.display(ds, key), **out}
            print(f"  {ds:6s} {key:32s} " + "  ".join(f"{m} {v['score']:.1f}/{v['null']:.1f}/{v['net']:+.1f}"
                                                       for m, v in out.items()), flush=True)
    for ds in dss:
        res[ds]["_lobe_net_ci_includes_zero"] = [k for k, v in res[ds].items() if not k.startswith("_")
                                                 and v["lobe"]["net_ci"][0] <= 0 <= v["lobe"]["net_ci"][1]]
    (HERE / "a3_loc.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
