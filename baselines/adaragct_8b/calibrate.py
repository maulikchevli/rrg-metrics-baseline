"""Score every calibration variant against the authors' released CT-RATE val embeddings, choose the in-house recipe
automatically, and gate the in-house branch.  CPU.

  python calibrate.py --calib-dir DIR --out-dir DIR          -> selection.json, calibration_report.json, variants.tsv
  python calibrate.py --gate DIR/selection.json              -> exit 0 if the in-house gate passed, 1 otherwise

Reference scales (from the released valid_embeds.npz itself, so the thresholds are not tuned by hand):
  random-pair cosine of two different studies (p50/p90/p99) = what an unrelated volume scores;
  recon-pair cosine of two reconstructions of the same study  = what "same anatomy, different input" scores.
Organ selection: among the variants available in-house (VISTA masks: raw or cc1pct; HU asis/meta_guard; weights
best_e2e/official; window own/multi) the one with the highest mean over organs of the median per-volume cosine
(ours vs released; a missing feature where the authors have one counts as cosine 0) wins.
In-house gate (abort -> no in-house extraction/generation): for EVERY organ the chosen variant needs
  (a) median cosine >= the random-pair p90 of that organ (closer to the authors' vector than 90% of unrelated studies
      are to each other), and
  (b) top-1 identification >= 50%: among all 2,987 released vectors the nearest one to ours belongs to the same study
      (chance ~0.07%).
A pipeline error (orientation, HU, mask/label mix-up, wrong weights) gives random-level cosines and ~0% identification,
while honest mask noise (VISTA instead of TotalSegmentator) keeps the vector near the authors' one; the thresholds sit
between the two. Whole-CT (CT-CLIP) variants are ranked by the median cosine of ct_clip_max (the feature the model
uses; ties by ct_clip_avg) but NOT gated: no known CT-CLIP preprocessing reproduces the authors' token grids (checked
against their released ORCA-3DCT tokens), and ct_clip_max is nearly constant across volumes (random-pair median 0.989),
so its effect is measured end to end by adaragct_8b_ours instead.
Also reported: VISTA-vs-TS mask effect, the z-flip control, the HU evidence (no collapse of the 426 intercept -8192
volumes), the img2img recipe (overlap@20 of cosine top-20 against train_embeds with the released img2img_top20.json),
and the retrieval stage of the released predictions (two-stage vs text2text) -> selection["retrieval_stage"].
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volumes as V  # noqa: E402

ORGANS = V.ORGANS
INHOUSE_MASKS = ("vista_raw", "vista_cc1pct")


def study(vid):
    m = re.match(r"(valid_\d+_[A-Za-z0-9]+)_\d+", V.stem(vid))
    return m.group(1) if m else V.stem(vid)


def unit(a):
    a = np.asarray(a, np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.where(n > 1e-8, a / np.maximum(n, 1e-12), np.nan)


def ref_scales(E, ids, rng):
    ok = np.isfinite(E).all(1)
    idx = np.where(ok)[0]
    st = np.array([study(s) for s in ids])
    a, b = rng.choice(idx, 20000), rng.choice(idx, 20000)
    keep = st[a] != st[b]
    rr = np.einsum("ij,ij->i", E[a[keep]], E[b[keep]])
    groups = collections.defaultdict(list)
    for i in idx:
        groups[st[i]].append(i)
    rc = np.array([E[g[0]] @ E[g[1]] for g in groups.values() if len(g) >= 2])
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")  # noqa: E731
    return {"random_p50": q(rr, 50), "random_p90": q(rr, 90), "random_p99": q(rr, 99),
            "recon_p10": q(rc, 10), "recon_p50": q(rc, 50), "n_recon_pairs": int(len(rc))}


def load_calib(calib_dir):
    import markers
    rows = {}
    for p in sorted(Path(calib_dir).glob("*.npz")):
        if not markers.is_npz_output(p):          # <stem>.npz.tmp.npz left by a killed extraction
            continue
        try:
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            rows[meta["volume"]] = ({k: z[k] for k in z.files if k != "meta"}, meta)
        except Exception as e:  # noqa: BLE001
            print(f"WARNING unreadable calibration file {p.name}: {type(e).__name__}: {e}")
    return rows


def organ_metrics(rows, Rv, rid, rst):
    """variant key -> per-organ metrics."""
    keys = sorted({k.rsplit("__", 1)[0] for f, _ in rows.values() for k in f if k.startswith("o__")})
    out = {}
    for vk in keys:
        per = {}
        for o in ORGANS:
            R = Rv[o]
            cs, hit_v, hit_s, n_ref, n_ours = [], [], [], 0, 0
            for vol, (f, _) in rows.items():
                if vol not in rid or not np.isfinite(R[rid[vol]]).all():
                    continue
                n_ref += 1
                x = f.get(f"{vk}__{o}")
                if x is None or not np.isfinite(x).all() or np.linalg.norm(x) < 1e-6:
                    cs.append(0.0)
                    hit_v.append(False)
                    hit_s.append(False)
                    continue
                n_ours += 1
                x = unit(x)
                sims = np.nan_to_num(R @ x, nan=-2.0)
                cs.append(float(sims[rid[vol]]))
                j = int(np.argmax(sims))
                hit_v.append(j == rid[vol])
                hit_s.append(rst[j] == study(vol))
            if not n_ref:
                continue
            per[o] = {"median_cos": float(np.median(cs)), "p10_cos": float(np.percentile(cs, 10)),
                      "mean_cos": float(np.mean(cs)), "top1_volume": float(np.mean(hit_v)),
                      "top1_study": float(np.mean(hit_s)), "coverage": n_ours / n_ref, "n": n_ref}
        if per:
            out[vk] = per
    return out


def wct_metrics(rows, C, cid):
    keys = sorted({k.rsplit("__", 1)[0] for f, _ in rows.values() for k in f if k.startswith("w__")})
    out = {}
    for vk in keys:
        r = {}
        for kind in ("max", "avg"):
            R = unit(C[f"ct_clip_{kind}"])
            cs = [float(unit(f[f"{vk}__{kind}"]) @ R[cid[vol]]) for vol, (f, _) in rows.items()
                  if vol in cid and f"{vk}__{kind}" in f]
            if cs:
                r[f"median_cos_{kind}"], r[f"p10_cos_{kind}"], r["n"] = float(np.median(cs)), float(np.percentile(cs, 10)), len(cs)
        if r:
            out[vk] = r
    return out


def parse_vk(vk):
    _, masks, hu, weights, window = vk.split("__")
    src, cc = ("ts", "raw") if masks == "ts" else (masks.split("_", 1)[0], masks.split("_", 1)[1])
    return {"masks": src, "cc": cc, "mask_tag": masks, "hu": hu, "weights": weights, "window": window}


def score(per):
    return float(np.mean([per[o]["median_cos"] for o in ORGANS if o in per])) if len(per) == len(ORGANS) else -1.0


def mask_effect(rows, sel):
    """cosine between our VISTA-mask and TS-mask features of the same volume (selected hu/weights/window)."""
    a = f"o__{sel['mask_tag']}__{sel['hu']}__{sel['weights']}__{sel['window']}"
    b = f"o__ts__{sel['hu']}__{sel['weights']}__{sel['window']}"
    res = {}
    for o in ORGANS:
        cs = []
        for f, _ in rows.values():
            x, y = f.get(f"{a}__{o}"), f.get(f"{b}__{o}")
            if x is not None and y is not None and np.isfinite(x).all() and np.isfinite(y).all():
                cs.append(float(unit(x) @ unit(y)))
        if cs:
            res[o] = {"median_cos_vista_vs_ts": float(np.median(cs)), "p10": float(np.percentile(cs, 10)), "n": len(cs)}
    return res


def hu_evidence(bundle):
    """Released val embeddings of intercept -8192 volumes are not collapsed -> no unconditional rescale."""
    meta = {r["VolumeName"]: r for r in csv.DictReader(open(V._ctrate.METADATA_CSV, newline=""))}
    z = np.load(bundle / "data/embeddings/visd_boost/valid_embeds.npz")
    ids = [str(s) for s in z["sample_ids"]]
    g = np.array([meta.get(s, {}).get("RescaleIntercept") == "-8192" for s in ids])
    E = unit(z["lung"])
    ok = np.isfinite(E).all(1)
    m8 = E[g & ok]
    std8 = float(np.nanstd(m8, 0).max()) if len(m8) else float("nan")
    return {"n_intercept_8192": int(g.sum()), "max_feature_std_8192": std8,
            "max_feature_std_1024": float(np.nanstd(E[~g & ok], 0).max()),
            "note": "an unconditional metadata rescale would make all -8192 volumes one constant input (std ~0)"}


def img2img_recipe(bundle, vols, k=20):
    import build_index
    p = bundle / "data/retrieval/img2img_top20.json"
    if not p.is_file():
        return {"skipped": "img2img_top20.json missing"}
    rel = json.load(open(p))
    zv = np.load(bundle / "data/embeddings/visd_boost/valid_embeds.npz")
    zt = np.load(bundle / "data/embeddings/visd_boost/train_embeds.npz")
    vid = {V.stem(str(s)): i for i, s in enumerate(zv["sample_ids"])}
    q = [V.stem(v) for v in vols if V.stem(v) in vid and V.stem(v) in rel]
    qe = {o: zv[o][[vid[s] for s in q]] for o in ORGANS}
    ours = build_index.img2img(q, qe, zt, k=k)
    ov, sc = [], []
    for s in q:
        for o in ORGANS:
            a = [e["image_id"] for e in ours[s].get(o, [])]
            b = [e["image_id"] for e in rel[s].get(o, [])]
            if a and b:
                ov.append(len(set(a) & set(b)) / len(b))
                sc.append(abs(ours[s][o][0]["image_score"] - rel[s][o][0]["image_score"]))
    return {"n_queries": len(q), "mean_overlap_at_20": float(np.mean(ov)) if ov else None,
            "max_abs_top1_score_diff": float(np.max(sc)) if sc else None}


def retrieval_stage(bundle, vols):
    """Fraction of released retrieval events whose 3 context sentences all lie in the two-stage candidate pool
    (organ-filtered sentences of the sample's img2img top-20 train images for the logged organ)."""
    pred = bundle / "results/adaragct_8b/infer_step_2000.jsonl"
    db = bundle / "data/retrieval/database/train_sentences_multi_label.json"
    i2i = bundle / "data/retrieval/img2img_top20.json"
    if not (pred.is_file() and db.is_file() and i2i.is_file()):
        return {"skipped": "inputs missing", "stage": "two"}
    want = {V.stem(v) for v in vols}
    sent = json.load(open(db))
    rel = json.load(open(i2i))
    ok = n = 0
    for line in open(pred):
        r = json.loads(line)
        s = V.stem(r["image"])
        if s not in want or s not in rel:
            continue
        for ev in r["retrieval_log"]:
            pool = {x["text"] for e in rel[s].get(ev["organ"], []) for x in sent.get(e["image_id"], [])
                    if ev["organ"] in x.get("organs", [])}
            if not pool:
                continue
            n += 1
            ok += _covered(ev["ctx_preview"], pool)
    frac = ok / n if n else None
    return {"events": n, "frac_two_stage_consistent": frac,
            "stage": "two" if (frac is None or frac >= 0.5) else "one"}


def _covered(ctx, pool):
    """ctx_preview = ' '.join(3 sentences): true if it can be tiled by pool sentences."""
    rest = ctx
    for t in sorted(pool, key=len, reverse=True):
        if t in rest:
            rest = rest.replace(t, " ", 1)
    return len(rest.strip()) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--bundle", default=str(V.EB / "_work/hf_adaragct"))
    ap.add_argument("--gate", metavar="SELECTION_JSON")
    ap.add_argument("--min-volumes", type=int, default=60)
    a = ap.parse_args()
    if a.gate:
        s = json.loads(Path(a.gate).read_text())
        g = s["inhouse_gate"]
        print(("PASSED" if g["passed"] else "FAILED") + " in-house gate: " + "; ".join(g["reasons"]))
        if not g["passed"]:
            print("In-house AdaRAG-CT is ABORTED: our re-implemented organ features do not reproduce the authors' "
                  "released CT-RATE embeddings well enough (see calibration_report.json). No in-house reports will be "
                  "generated for adaragct_8b.")
        return 0 if g["passed"] else 1
    bundle, out = Path(a.bundle), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_calib(a.calib_dir)
    if len(rows) < a.min_volumes:
        sys.exit(f"only {len(rows)} calibration volumes (< {a.min_volumes}); calibration incomplete")
    zv = np.load(bundle / "data/embeddings/visd_boost/valid_embeds.npz")
    rids = [str(s) for s in zv["sample_ids"]]
    rid = {s: i for i, s in enumerate(rids)}
    rst = [study(s) for s in rids]
    Rv = {o: unit(zv[o]) for o in ORGANS}
    rng = np.random.default_rng(0)
    scales = {o: ref_scales(Rv[o], rids, rng) for o in ORGANS}
    zc = np.load(bundle / "data/embeddings/ct_clip/valid_embeds.npz")
    cids = [str(s) for s in zc["sample_ids"]]
    cid = {s: i for i, s in enumerate(cids)}
    scales["ct_clip_max"] = ref_scales(unit(zc["ct_clip_max"]), cids, rng)
    scales["ct_clip_avg"] = ref_scales(unit(zc["ct_clip_avg"]), cids, rng)

    om = organ_metrics(rows, Rv, rid, rst)
    wm = wct_metrics(rows, zc, cid)
    ranked = sorted(om, key=lambda k: score(om[k]), reverse=True)
    cand = [k for k in ranked if parse_vk(k)["mask_tag"] in INHOUSE_MASKS and parse_vk(k)["hu"] != "zflip_asis"]
    if not cand:
        sys.exit("no in-house-capable organ variant was computed")
    best = cand[0]
    sel_o = parse_vk(best)
    reasons, passed = [], True
    for o in ORGANS:
        m = om[best].get(o)
        if m is None:
            passed = False
            reasons.append(f"{o}: no features")
            continue
        thr = scales[o]["random_p90"]
        ok_a, ok_b = m["median_cos"] >= thr, m["top1_study"] >= 0.5
        passed &= ok_a and ok_b
        reasons.append(f"{o}: median cos {m['median_cos']:.3f} (need >= {thr:.3f}) {'ok' if ok_a else 'LOW'}, "
                       f"top-1 study id {m['top1_study']:.2f} (need >= 0.50) {'ok' if ok_b else 'LOW'}")
    wk = sorted([k for k in wm if "zflip" not in k],
                key=lambda k: (wm[k].get("median_cos_max", -1), wm[k].get("median_cos_avg", -1)), reverse=True)
    _, path, hu = wk[0].split("__")
    sel = {"organ": {k: sel_o[k] for k in ("masks", "cc", "hu", "weights", "window")},
           "wholect": {"path": path, "hu": hu},
           "organ_variant_key": best, "organ_score": score(om[best]), "organ_metrics": om[best],
           "wholect_metrics": wm[wk[0]], "inhouse_gate": {"passed": bool(passed), "reasons": reasons},
           "n_calibration_volumes": len(rows)}
    rs = retrieval_stage(bundle, list(rows))
    sel["retrieval_stage"] = rs["stage"]
    ts_best = next((k for k in ranked if parse_vk(k)["mask_tag"] == "ts" and parse_vk(k)["hu"] != "zflip_asis"), None)
    report = {"selection": sel, "reference_scales": scales, "organ_variants": om, "wholect_variants": wm,
              "best_ts_variant": ts_best, "best_ts_score": score(om[ts_best]) if ts_best else None,
              "mask_effect_vista_vs_ts": mask_effect(rows, sel_o), "hu_evidence": hu_evidence(bundle),
              "zflip_control": om.get("o__ts__zflip_asis__best_e2e__own"),
              "zflip_control_wholect": wm.get("w__ctclip__zflip_asis"),
              "img2img_recipe": img2img_recipe(bundle, list(rows)), "retrieval_stage_check": rs}
    (out / "calibration_report.json").write_text(json.dumps(report, indent=1))
    with open(out / "variants.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["variant", "score"] + [f"{o}_{m}" for o in ORGANS for m in ("median_cos", "top1_study", "coverage")])
        for k in ranked:
            w.writerow([k, round(score(om[k]), 4)] + [round(om[k].get(o, {}).get(m, float("nan")), 4)
                                                       for o in ORGANS for m in ("median_cos", "top1_study", "coverage")])
        for k in wk:
            w.writerow([k, round(wm[k].get("median_cos_max", float("nan")), 4), "avg", round(wm[k].get("median_cos_avg", float("nan")), 4)])
    tmp = out / "selection.json.tmp"
    tmp.write_text(json.dumps(sel, indent=1))
    tmp.replace(out / "selection.json")
    print(f"organ variant: {best} (score {score(om[best]):.4f}); best TS variant: {ts_best}")
    print(f"whole-CT variant: {wk[0]} {wm[wk[0]]}")
    print(f"retrieval stage: {rs}")
    print(("PASSED" if passed else "FAILED") + " in-house gate:\n  " + "\n  ".join(reasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
