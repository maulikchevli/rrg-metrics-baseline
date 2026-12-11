#!/usr/bin/env python3
"""Chance check for the FORA comparison, with the paper's definitions (story checks A3 location, B1 linked sizes):
  - per-system null: the system's own reports scored against OTHER studies' references, K random derangements
    (common.derangements, seed 20261007); null = mean over K;
  - NET = score - null; NET% = 100 (score - null) / (100 - null). Intervals: study bootstrap (B = 1000) of
    the score minus the K-averaged null counts of the same studies (as a3_loc.py / run_b1.summarize);
  - control row: another study's reference scored as the report (common.chance_pairing).
Same systems and studies as score_partial.py. Prints numbers only (no report text), so it can run on the in-house
cohort.
    .venv/bin/python baselines/fora/score_chance.py --ds inhouse [--k 100]
Writes runs/external_baselines/fora_launch/scores_chance_<ds>.{md,json}.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_partial as SP  # noqa: E402

C, B1 = SP.C, SP.B1
from loc_extract import extract  # noqa: E402
from score_loc import study_counts  # noqa: E402

LOCM = SP.LOCM
G: dict = {}


def loc_counts(golds, preds):
    return np.array([[study_counts(g, p)[k] for k in LOCM.values()] for g, p in zip(golds, preds)], dtype=float)


def run(name):
    keys, gold, refsz, D, W = G["keys"], G["gold"], G["refsz"], G["D"], G["W"]
    rep = G["systems"][name]
    preds = [extract(rep.get(s, "")) for s in keys]
    gens = [B1._extract(rep.get(s, "")) for s in keys]
    obs = loc_counts(gold, preds)
    null_f, avg = [], np.zeros_like(obs)
    osz = np.stack([B1.study_vec(g, r) for g, r in zip(gens, refsz)])
    acc, per_perm = np.zeros_like(osz), np.zeros((len(D), *osz.shape[1:]))
    for k, d in enumerate(D):
        c = loc_counts([gold[j] for j in d], preds)
        null_f.append(SP.f1(c.sum(0)))
        avg += c
        v = np.stack([B1.study_vec(gens[i], refsz[d[i]]) for i in range(len(keys))])
        acc += v
        per_perm[k] = v.sum(0)
    avg /= len(D)
    acc /= len(D)
    null_f = np.array(null_f)
    score = SP.f1(obs.sum(0))
    ob, nb = SP.f1(np.einsum("bn,nmk->bmk", W, obs)), SP.f1(np.einsum("bn,nmk->bmk", W, avg))
    out = {}
    for m, k in enumerate(LOCM):
        nm = float(null_f[:, m].mean())
        out[k] = dict(score=float(score[m]), score_ci=C.ci(ob[:, m]), null=nm, net=float(score[m]) - nm,
                      net_ci=C.ci(ob[:, m] - nb[:, m]), net_norm=100 * (float(score[m]) - nm) / (100 - nm),
                      net_norm_ci=C.ci(100 * (ob[:, m] - nb[:, m]) / (100 - nb[:, m])))
    sz = B1.summarize(osz, acc, per_perm, W)
    for k, (scope, metric) in {"size P@2": ("lesion", "P2"), "size R@2": ("lesion", "R2"), "size F1@2": ("lesion", "F2"),
                               "nod. bin": ("NOD", "bin")}.items():
        e = sz.get(scope, {}).get(metric)
        if e:
            out[k] = dict(score=e["score"], score_ci=e["ci"], null=e.get("null"), net=e.get("net"), net_ci=e.get("net_ci"),
                          net_norm=e.get("net_norm"), net_norm_ci=e.get("net_norm_ci"))
    return name, out


def control(keys, ref, gold, refsz, W):
    pair = C.chance_pairing(keys)
    rep = {s: ref[pair[s]] for s in keys}
    obs = loc_counts(gold, [extract(rep[s]) for s in keys])
    ob = SP.f1(np.einsum("bn,nmk->bmk", W, obs))
    out = {k: dict(score=float(v), score_ci=C.ci(ob[:, m])) for m, (k, v) in enumerate(zip(LOCM, SP.f1(obs.sum(0))))}
    osz = np.stack([B1.study_vec(B1._extract(rep[s]), r) for s, r in zip(keys, refsz)])
    sz = B1.summarize(osz, None, None, W)
    for k, (scope, metric) in {"size P@2": ("lesion", "P2"), "size R@2": ("lesion", "R2"), "size F1@2": ("lesion", "F2"),
                               "nod. bin": ("NOD", "bin")}.items():
        e = sz.get(scope, {}).get(metric)
        if e:
            out[k] = dict(score=e["score"], score_ci=e["ci"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["inhouse", "ctrate"], default="inhouse")
    ap.add_argument("--k", type=int, default=100, help="random derangements for the per-system null")
    a = ap.parse_args()
    eb = SP.REPO / "runs/external_baselines"
    ref, sy = C.reports(a.ds)
    systems = {}
    for label, sub in (("FORA (meas. on)", "fora_meas"), ("FORA (meas. off)", "fora")):
        r = SP.fora_reports(eb / SP.FORA_DIR[a.ds] / sub)
        if r:
            systems[label] = r
    for k, d in SP.SYSTEMS[a.ds]:
        systems[d] = sy[k]
    fora = [v for n, v in systems.items() if n.startswith("FORA")]
    keys = sorted(s for s in fora[0] if s in ref and all(s in r for r in systems.values()))
    print(f"{a.ds}: {len(keys)} studies; per-system null over K={a.k} derangements", flush=True)
    gold = [extract(ref[s]) for s in keys]
    refsz = [B1._extract(ref[s]) for s in keys]
    W = C.boot_weights(keys)                              # patient level
    G.update(keys=keys, gold=gold, refsz=refsz, D=C.derangements(len(keys), a.k), W=W, systems=systems)
    with Pool(len(systems)) as pool:
        res = dict(pool.map(run, list(systems)))
    ctrl = control(keys, ref, gold, refsz, W)
    names = list(systems)
    cols = list(LOCM) + ["size P@2", "size R@2", "size F1@2", "nod. bin"]
    lines = [f"{a.ds}: {len(keys)} studies, per-system null K={a.k}", "",
             "Cells: score / null -> NET% [95% CI]   (NET% = 100 (score - null) / (100 - null))", "",
             "| metric | " + " | ".join(names) + " | control row |", "|---" * (len(names) + 2) + "|"]
    for c in cols:
        cells = []
        for n in names:
            e = res[n].get(c)
            if not e or e["score"] != e["score"]:
                cells.append("–")
            elif e.get("null") is None or e["net_norm"] is None:
                cells.append(f"{e['score']:.1f}")
            else:
                lo, hi = e["net_norm_ci"]
                cells.append(f"{e['score']:.1f} / {e['null']:.1f} -> {e['net_norm']:.1f} [{lo:.1f}, {hi:.1f}]")
        ce = ctrl.get(c)
        cells.append("–" if not ce or ce["score"] != ce["score"] else f"{ce['score']:.1f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    out = eb / "fora_launch" / f"scores_chance_{a.ds}"
    out.with_suffix(".md").write_text(text + "\n")
    out.with_suffix(".json").write_text(json.dumps(dict(ds=a.ds, n=len(keys), k=a.k, systems=res, control=ctrl), indent=1))
    print(f"\nwritten: {out}.md / .json")


if __name__ == "__main__":
    main()
