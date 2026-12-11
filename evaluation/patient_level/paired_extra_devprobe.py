"""Paired patient-level cells that paired_vs_tw(_devprobe).py does not compute, for the captions' former TBDs
(figures fig:app-overview, fig:app-published, fig:routes; 2026-12-09):

  ctrate   ROUGE-L        every row (published, image route, text route, report of another patient) minus the trained
                          writer; spread.py's per-report ROUGE-L (repository LCS F1, repository tokenizer), mean over
                          studies, as the overlap table
           CT-FineBench   image-route and text-route rows (the published rows are in paired_vs_trained_writer_devprobe)
           size P, size R linked-size precision / recall within 2 mm (B1 'lesion' P2 / R2), every row
  inhouse  CT-FineBench   every row with in-house judge scores (micro: correct answers / questions, studies with
                          questions in both); the report of another patient has no in-house CT-FineBench
           size P, size R only with --inhouse-sizes (reads the in-house report texts: run it in the user's shell)

Same reference rows (dev-split probe arms), patient bootstrap (common.boot_weights, B = 1000, seed 20261007) and cell
format as paired_vs_tw.py. Writes a NEW file; paired_vs_trained_writer_devprobe.json is untouched.

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 paired_extra_devprobe.py [--inhouse-sizes]
    -> evaluation/patient_level/paired_extra_devprobe.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_vs_tw_devprobe as D  # noqa: E402  (sets the devprobe stems on paired_vs_tw)

P = D.P
C, B1 = P.C, P.B1
sys.path.insert(0, str(P.REPO / "combine_out/paper"))
import spread as SP  # noqa: E402  (the paper's per-report BLEU-4 / ROUGE-L)

OUT = HERE / "paired_extra_devprobe.json"
IH_STORED_CTFB = {"inhouse_medarc": P.SC / "inhouse_baselines/per_scan/inhouse_medarc_inhouse_ctfb.json"}


def mean_cell(keys, xa, xb):
    return P.cell(keys, lambda W: C.bmean(W, xa), lambda W: C.bmean(W, xb), xa.mean(), xb.mean())


def size_pr_cell(va, vb, keys, m):
    get = lambda v, W: B1.metrics(B1.pooled(np.einsum("bn,ncf->bcf", W, v))["lesion"])[m]  # noqa: E731
    pt = lambda v: float(B1.metrics(B1.pooled(v.sum(0))["lesion"])[m])  # noqa: E731
    return P.cell(keys, lambda W: get(va, W), lambda W: get(vb, W), pt(va), pt(vb))


def ih_ctfb(key, how):
    p = IH_STORED_CTFB.get(key) or P.SC / f"inhouse_missing_{key}/per_scan/inhouse_{key}_inhouse_ctfb.json"
    return json.loads(Path(p).read_text())["per_study"]


def ctrate(pool):
    res = {m: {} for m in ("ROUGE-L", "CT-FineBench", "size P", "size R")}
    systems = P.CT_PUB + P.CT_IMG + P.CT_TXT + [P.CT_TW]
    twn = P.CT_TW[0]
    ref, sy = C.reports("ctrate")
    keys = sorted(ref)
    pair = C.chance_pairing(keys)
    texts = {n: P.texts_of("ctrate", k, how, sy) for n, k, how in systems}
    texts[P.CONTROL] = {s: ref[pair[s]] for s in keys}
    rl = {}
    for n, t in texts.items():
        sc = pool.map(SP._pair, [("ctrate", t.get(s, ""), ref[s]) for s in keys], chunksize=16)
        rl[n] = np.array([x[1] for x in sc], float)
    for n in texts:
        if n != twn:
            res["ROUGE-L"][n] = mean_cell(keys, rl[n], rl[twn])
    ctfb_tw = P.ctfb_per_study(P.CT_TW[1], P.CT_TW[2])
    for n, k, how in P.CT_IMG + P.CT_TXT:
        res["CT-FineBench"][n] = P.ctfb_cell(P.ctfb_per_study(k, how), ctfb_tw)
    kv, V, _ = P.size_vectors("ctrate", systems, need_loc=False)
    for n in V:
        if n == twn:
            continue
        for m, b in (("size P", "P2"), ("size R", "R2")):
            res[m][n] = {"note": "no sizes"} if n in P.NO_SIZES else size_pr_cell(V[n], V[twn], kv, b)
    return res, {n: float(v.mean()) for n, v in rl.items()}


def inhouse(with_sizes):
    tw = P.IH_TW["noft"]
    rows = P.IH_PUB + P.IH_IMG["noft"] + P.IH_TXT
    res = {m: {} for m in ("CT-FineBench", "size P", "size R")}
    ptw = ih_ctfb(tw[1], tw[2])
    for n, k, how in rows:
        res["CT-FineBench"][n] = P.ctfb_cell(ih_ctfb(k, how), ptw)
    if with_sizes:
        kv, V, _ = P.size_vectors("inhouse", rows + [tw], need_loc=False)
        for n in V:
            if n == tw[0]:
                continue
            for m, b in (("size P", "P2"), ("size R", "R2")):
                res[m][n] = {"note": "no sizes"} if n in P.NO_SIZES else size_pr_cell(V[n], V[tw[0]], kv, b)
    return {m: v for m, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inhouse-sizes", action="store_true", help="also in-house size P / R (reads in-house reports)")
    a = ap.parse_args()
    t0 = time.time()
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    with Pool(64) as pool:
        ct, rl_points = ctrate(pool)
    res = {"_meta": {"what": "system minus Trained writer, paired patient-level bootstrap (extra metrics)",
                     "B": C.B, "seed": C.SEED, "reference": {"ctrate": P.CT_TW[1], "inhouse": P.IH_TW["noft"][1]},
                     "rougeL_points_ctrate": rl_points, "time": time.strftime("%F %T")},
           "ctrate": ct, "inhouse": inhouse(a.inhouse_sizes)}
    if not a.inhouse_sizes:      # keep in-house size cells of an earlier --inhouse-sizes run
        for m in ("size P", "size R"):
            kept = {s: v for s, v in old.get("inhouse", {}).get(m, {}).items() if "diff" in v or "note" in v}
            if kept:
                res["inhouse"][m] = kept
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")
    for c in ("ctrate", "inhouse"):
        for m, d in res[c].items():
            for s, v in d.items():
                if "diff" in v:
                    print(f"  {c:8s} {m:12s} {s:26s} {v['score']:6.1f} - {v['tw_score']:6.1f} = {v['diff']:+6.1f} "
                          f"[{v['lo']:+6.1f}, {v['hi']:+6.1f}] p {v['p']:.3f} n {v['n']}")


if __name__ == "__main__":
    main()
