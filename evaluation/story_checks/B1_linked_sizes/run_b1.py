"""B1 sizes linked to findings: P/R/F1 @2 mm and @20%, MAE, nodule size-bin agreement, strict (same-side) variant,
with control row and per-system null (K=100 derangements) and NET, both cohorts.

Matching: within a study and finding class, greedy one-to-one matching of generated and reference sizes by smallest
absolute difference (strict: a pair is allowed only if the two sides agree when both state one). TP@2mm = matched
pairs with |g - r| <= 2 mm; TP@20% = matched pairs with |g - r| <= 0.2 r (same matching). P = TP / emitted sizes,
R = TP / reference sizes, F1 = 2TP / (emitted + reference) (micro over studies), MAE over all matched pairs.
Nodule bins (<6, 6-<8, 8-<15, >=15 mm): share of reference nodule sizes whose matched generated nodule size is in the
same bin. Pooled lesion = NOD + LN + OPAC (matching stays within class).

    python3 run_b1.py [--datasets ctrate inhouse]       (CPU; ~2-4 min on 64 cores; reads both cohorts' report texts)
CIs: patient-level bootstrap (common.boot_weights). A run on a subset of cohorts keeps the other cohort's entries.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from size_extract import CLASSES, LESION, extract_sizes  # noqa: E402

K = 100
CI = {c: i for i, c in enumerate(CLASSES)}
F = ["tp2", "tp20", "gen", "ref", "abs", "nm", "s_tp2", "s_tp20", "s_abs", "s_nm", "bin", "s_bin"]
FI = {f: i for i, f in enumerate(F)}
BINS = (6, 8, 15)
G: dict = {}


def _bin(x):
    return sum(x >= b for b in BINS)


def _match(gen, ref, strict):
    pairs = sorted((abs(g[0] - r[0]), i, j) for i, g in enumerate(gen) for j, r in enumerate(ref)
                   if not (strict and g[1] and r[1] and g[1] != r[1]))
    ug, ur, out = set(), set(), []
    for d, i, j in pairs:
        if i not in ug and j not in ur:
            ug.add(i); ur.add(j); out.append((gen[i][0], ref[j][0]))
    return out


def study_vec(gen: dict, ref: dict) -> np.ndarray:
    """gen/ref: {cls: [(mm, side)]} -> (len(CLASSES), len(F))"""
    v = np.zeros((len(CLASSES), len(F)))
    for c in set(gen) | set(ref):
        g, r = gen.get(c, []), ref.get(c, [])
        row = v[CI[c]]
        row[FI["gen"]], row[FI["ref"]] = len(g), len(r)
        if not g or not r:
            continue
        for strict, pre in ((False, ""), (True, "s_")):
            m = _match(g, r, strict)
            row[FI[pre + "tp2"]] = sum(abs(a - b) <= 2 for a, b in m)
            row[FI[pre + "tp20"]] = sum(abs(a - b) <= 0.2 * b for a, b in m)
            row[FI[pre + "abs"]] = sum(abs(a - b) for a, b in m)
            row[FI[pre + "nm"]] = len(m)
            if c == "NOD":
                row[FI[pre + "bin"]] = sum(_bin(a) == _bin(b) for a, b in m)
    return v


def metrics(s: np.ndarray) -> dict:
    """s: (..., len(F)) summed counts -> dict of arrays"""
    with np.errstate(invalid="ignore", divide="ignore"):
        g, r = s[..., FI["gen"]], s[..., FI["ref"]]
        out = {}
        for pre in ("", "s_"):
            for tol in ("2", "20"):
                tp = s[..., FI[f"{pre}tp{tol}"]]
                out[f"{pre}P{tol}"], out[f"{pre}R{tol}"], out[f"{pre}F{tol}"] = 100 * tp / g, 100 * tp / r, 200 * tp / (g + r)
            out[f"{pre}MAE"] = s[..., FI[f"{pre}abs"]] / s[..., FI[f"{pre}nm"]]
            out[f"{pre}bin"] = 100 * s[..., FI[f"{pre}bin"]] / r
        out["emitted"], out["reference"] = g, r
    return out


def pooled(arr):
    """arr (..., len(CLASSES), len(F)) -> dict scope -> (..., len(F)); bins only meaningful for NOD."""
    les = arr[..., [CI[c] for c in LESION], :].sum(-2)
    allc = arr.sum(-2)
    return {"lesion": les, "all_linked": allc, **{c: arr[..., CI[c], :] for c in CLASSES}}


def by_class(sizes):
    d = {}
    for cls, side, lobe, mm, _ in sizes.items:
        d.setdefault(cls, []).append((mm, side))
    return d


def _extract(t):
    return by_class(extract_sizes(t))


def boot_weights(keys):
    """(B, n) patient-level resample weights of the studies `keys` (common.boot_weights)"""
    return C.boot_weights(keys)


def summarize(obs, null_avg=None, null_per_perm=None, W=None):
    """obs (n, CL, F) -> {scope: {metric: {score, ci, [null, null_range, net, net_ci]}}}"""
    n = obs.shape[0]
    flat = obs.reshape(n, -1)
    bo = (W @ flat).reshape(W.shape[0], *obs.shape[1:])
    P, PB = pooled(obs.sum(0)), pooled(bo)
    if null_avg is not None:
        NB = pooled((W @ null_avg.reshape(n, -1)).reshape(W.shape[0], *obs.shape[1:]))
        NP = pooled(null_per_perm)            # (K, CL, F) -> per scope (K, F)
    out = {}
    for scope in P:
        m, mb = metrics(P[scope]), metrics(PB[scope])
        d = {}
        for k in m:
            if k in ("bin", "s_bin") and scope != "NOD":       # size bins are defined for nodules only
                continue
            v = float(m[k])
            if v != v:
                continue
            e = {"score": v, "ci": C.ci(mb[k])}
            if null_avg is not None:
                nk = metrics(NP[scope])[k]
                nm = float(np.nanmean(nk)) if np.isfinite(nk).any() else float("nan")
                nbk = metrics(NB[scope])[k]
                e.update({"null": nm, "null_range": C.ci(nk), "net": v - nm, "net_ci": C.ci(mb[k] - nbk)})
                if "MAE" not in k and k not in ("emitted", "reference"):
                    e.update({"net_norm": 100 * (v - nm) / (100 - nm), "net_norm_ci": C.ci(100 * (mb[k] - nbk) / (100 - nbk))})
            d[k] = e
        out[scope] = d
    return out


def run_system(job):
    ds, key = job
    keys, ref = G[ds]["keys"], G[ds]["ref"]
    _, sy = C.reports(ds)
    gen = G[ds]["gen"][key]
    obs = np.stack([study_vec(gen[i], ref[i]) for i in range(len(keys))])
    D = G[ds]["D"]
    acc = np.zeros_like(obs)
    per_perm = np.zeros((len(D), *obs.shape[1:]))
    for k, d in enumerate(D):
        v = np.stack([study_vec(gen[i], ref[d[i]]) for i in range(len(keys))])
        acc += v
        per_perm[k] = v.sum(0)
    acc /= len(D)
    res = summarize(obs, acc, per_perm, G[ds]["W"])
    return ds, key, res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctrate", "inhouse"], choices=["ctrate", "inhouse"])
    dss = ap.parse_args().datasets
    t0 = time.time()
    jobs = []
    for ds in dss:
        ref_txt, sy = C.reports(ds)
        keys = sorted(ref_txt)
        texts = [ref_txt[s] for s in keys]
        names = [k for k, _, _ in C.systems(ds) if k not in C.ALIAS]
        for k in names:
            texts += [sy[k].get(s, "") for s in keys]
        with Pool(64) as pool:
            ex = pool.map(_extract, texts, chunksize=64)
        n = len(keys)
        G[ds] = {"keys": keys, "ref": ex[:n], "D": C.derangements(n, K), "W": boot_weights(keys),
                 "gen": {k: ex[(i + 1) * n:(i + 2) * n] for i, k in enumerate(names)}}
        for a, b in C.ALIAS.items():
            if ds == "ctrate":
                G[ds]["gen"][a] = G[ds]["gen"][b]
        # reference class counts (incl. unlinked / negated), with the raw extraction
        cnt = {}
        for s in keys:
            z = extract_sizes(ref_txt[s])
            for it in z.items:
                cnt[it[0]] = cnt.get(it[0], 0) + 1
            cnt["unlinked"] = cnt.get("unlinked", 0) + len(z.unlinked)
            cnt["negated"] = cnt.get("negated", 0) + len(z.negated)
        G[ds]["ref_counts"] = cnt
        print(f"[{ds}] extracted {len(texts)} texts in {time.time() - t0:.0f}s; reference sizes: {cnt}", flush=True)
        jobs += [(ds, k) for k, _, _ in C.systems(ds)]
    res = {ds: {"reference_size_counts": G[ds]["ref_counts"], "systems": {}} for ds in G}
    for ds in G:            # controls: reference vs itself, control row (score_loc pairing)
        keys, ref = G[ds]["keys"], G[ds]["ref"]
        pos = {s: i for i, s in enumerate(keys)}
        pair = C.chance_pairing(keys)
        self_ = np.stack([study_vec(ref[i], ref[i]) for i in range(len(keys))])
        ctrl = np.stack([study_vec(ref[pos[pair[s]]], ref[i]) for i, s in enumerate(keys)])
        res[ds]["ref_self"] = summarize(self_, W=G[ds]["W"])
        res[ds]["control"] = summarize(ctrl, W=G[ds]["W"])
    with Pool(min(64, len(jobs))) as pool:
        for ds, key, r in pool.imap_unordered(run_system, jobs):
            res[ds]["systems"][key] = {"display": C.display(ds, key), **r}
            L = r["lesion"]
            g = lambda m, f="score": L.get(m, {}).get(f, float("nan"))  # noqa: E731
            print(f"  {ds:6s} {key:32s} lesion P2 {g('P2'):5.1f} R2 {g('R2'):5.1f} F2 {g('F2'):5.1f} null {g('F2', 'null'):5.1f} "
                  f"NET {g('F2', 'net'):5.1f}  R2null {g('R2', 'null'):5.1f}  sF2 {g('s_F2'):5.1f} MAE {g('MAE'):5.2f} "
                  f"bin {r['NOD'].get('bin', {}).get('score', float('nan')):5.1f}", flush=True)
    # the existing size-only metric next to it (A3)
    a3 = json.loads((C.OUT / "A3_system_floors/a3_meas.json").read_text())
    for ds in res:
        for k, v in res[ds]["systems"].items():
            m = a3[ds].get(k)
            if m:
                v["size_only_existing"] = {"recall": m["obs_recall"], "null": m["null_recall_mean"], "net": m["net"],
                                           "net_ci": m["net_ci"], "net_norm": m.get("net_norm"),
                                           "net_norm_ci": m.get("net_norm_ci")}
    old = json.loads((HERE / "b1_linked_sizes.json").read_text()) if (HERE / "b1_linked_sizes.json").exists() else {}
    for ds in ("ctrate", "inhouse"):
        if ds not in res and ds in old:
            res[ds] = old[ds]
    (HERE / "b1_linked_sizes.json").write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
