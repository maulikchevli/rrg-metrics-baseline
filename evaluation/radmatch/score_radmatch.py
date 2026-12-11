"""RadMatch on CT-RATE from the records of run_radmatch.sh (pairs.jsonl): per system its scores, its own chance level
(its reports scored against the reference of another study, one fixed pairing that the wrong-patient control row
shares) and the gain over that chance level, with 95% CIs from a patient-level bootstrap (B = 1,000, seed 20261007,
percentile; the same resampling as score_green.py): patients are drawn with replacement and bring all their studies
(CT-RATE study valid_123_a -> patient valid_123). One resampling serves score, chance level and gain, so the gain CI
is paired.

Scores (RadMatch 0.3.9, Corbiere et al., arXiv 2609.01470; judge and settings in run_config.json):
  sER   clinically significant errors per report, the paper's headline number (LOWER is better) = sFN + sFP
  sFN   significant reference findings missed or contradicted, per report
  sFP   significant claims of the candidate that the reference does not support or contradicts, per report
  aER   errors per report on findings of every significance (aFN, aFP alike); tER, cER: triage and critical tiers
  sRec  share of the significant reference findings conveyed without a major error, pooled over reports (x100)
  sPrec share of the candidate's significant findings matched without a major error, pooled over reports (x100)
Gain: error counts 100 * (chance - score) / chance (share of the chance-level errors that reading the scan removes);
sRec / sPrec 100 * (score - chance) / (100 - chance), as for GREEN. sER rewards silence (an empty report makes no
sFP), so read it with sFN / sFP, sRec and the gain.

    python3 score_radmatch.py [--scope auto|obs+control|all] [--allow-partial]

Writes radmatch_ctrate.json and radmatch_pairs.jsonl (one row per pair: scores, error counts by type and by
significance tier, attribute errors, flags) next to the records. Refuses incomplete runs unless --allow-partial. A pair
whose judgment failed (after the retries) is counted and left out of the means; so is a pair whose reports changed
since it was judged (it then counts as missing).
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(HERE, "../.."))
RUN = os.path.join(R, "runs/evaluation/radmatch")
SEED, B = 20261007, 1000
CONTROL = "Report of another patient"
COUNT = {"sER": ("significant", "errors_total"), "sFN": ("significant", "fn_total"), "sFP": ("significant", "fp_total"),
         "aER": ("all", "errors_total"), "aFN": ("all", "fn_total"), "aFP": ("all", "fp_total"),
         "tER": ("triage", "errors_total"), "cER": ("critical", "errors_total")}
RATIO = {"sRec": ("significant", "recall_hits", "gt_total"), "sPrec": ("significant", "precision_hits", "pred_total"),
         "aRec": ("all", "recall_hits", "gt_total"), "aPrec": ("all", "precision_hits", "pred_total")}

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default=os.path.join(R, "runs/external_baselines/green/inputs_ctrate.jsonl"))
ap.add_argument("--run", default=RUN, help="folder with pairs.jsonl")
ap.add_argument("--scope", default="auto", choices=["auto", "obs+control", "all"],
                help="auto: with the null pairs as soon as one of them has a record")
ap.add_argument("--out", default=None, help="default: RUN/radmatch_ctrate.json")
ap.add_argument("--pairs-out", default=None, help="default: RUN/radmatch_pairs.jsonl")
ap.add_argument("--allow-partial", action="store_true", help="score whatever pairs are done (for tests)")
a = ap.parse_args()
a.out = a.out or os.path.join(a.run, "radmatch_ctrate.json")
a.pairs_out = a.pairs_out or os.path.join(a.run, "radmatch_pairs.jsonl")
key = lambda t: hashlib.sha256(t.strip().encode("utf-8")).hexdigest()[:24]  # noqa: E731  as radmatch_ctrate.py

meta = {}
for l in open(a.inputs):
    r = json.loads(l)
    meta[r["id"]] = (r["system"], r["kind"], r["study"], key(r["reference"]), key(r["candidate"]))

pairs, stale, bad = {}, 0, 0
if not os.path.exists(os.path.join(a.run, "pairs.jsonl")):
    sys.exit(f"no records in {a.run} yet (bash {HERE}/run_radmatch.sh status)")
for l in open(os.path.join(a.run, "pairs.jsonl")):
    try:
        d = json.loads(l)
    except Exception:
        bad += 1
        continue
    m = meta.get(d.get("id"))
    if m is None:
        continue
    if (d.get("ref"), d.get("cand")) != m[3:]:
        stale += 1
        continue
    if d["status"] == "ok" or pairs.get(d["id"], {}).get("status") != "ok":
        pairs[d["id"]] = d  # the last record; an ok record is never replaced by a failed one

scope = a.scope if a.scope != "auto" else ("all" if any(meta[i][1] == "null" for i in pairs) else "obs+control")
want = {i for i, m in meta.items() if scope == "all" or m[1] != "null"}
pairs = {i: d for i, d in pairs.items() if i in want}
ok = {i: d for i, d in pairs.items() if d["status"] == "ok"}
missing = len(want) - len(pairs)
print(f"scope {scope}: {len(pairs)}/{len(want)} pairs judged ({len(ok)} ok, {len(pairs) - len(ok)} failed); {stale} "
      f"records of changed reports and {bad} unreadable lines skipped")
if missing and not a.allow_partial:
    sys.exit(f"incomplete: {missing} pairs without a record (run_radmatch.sh status); --allow-partial to score anyway")

with open(a.pairs_out, "w") as f:
    for i in sorted(pairs, key=lambda i: (meta[i][1], meta[i][0], meta[i][2])):
        d, (n, k, s) = pairs[i], meta[i][:3]
        row = {"id": i, "system": n, "kind": k, "study": s, "status": d["status"]}
        if d["status"] == "ok":
            t = d["tiers"]
            row.update({m: t[tier][field] for m, (tier, field) in COUNT.items()})
            row.update({
                # error counts by type, per significance tier (each tier includes the tiers above it)
                "errors": {tier: {"missed": v["fn_mis_total"], "contradicted": v["fn_inc_total"],
                                  "unsupported": v["fp_spu_total"], "contradicting": v["fp_inc_total"]}
                           for tier, v in t.items()},
                "findings": {tier: {"reference": v["gt_total"], "reference_conveyed": v["recall_hits"],
                                    "candidate": v["pred_total"], "candidate_credited": v["precision_hits"]}
                             for tier, v in t.items()},
                "verdicts": d["muc"], "attribute_errors": d["attr"], "n_reference_findings": d["n_gt"],
                "n_candidate_findings": d["n_pred"], "n_matches": d["n_matches"],
                "matching_fallback": d["fallback"], "empty_candidate": d["empty_candidate"],
                "calls_cut_at_max_tokens": d["usage"]["length"]})
        else:
            row.update({"failed_stage": d.get("stage"), "reason": d.get("reason")})
        f.write(json.dumps(row) + "\n")

studies = sorted({m[2] for i, m in meta.items() if i in want})
col = {s: j for j, s in enumerate(studies)}
systems = sorted({m[0] for i, m in meta.items() if i in want and m[1] == "obs"})
patient_of = lambda s: re.sub(r"_[a-z]+$", "", s)  # noqa: E731  valid_123_a -> valid_123
patients = sorted({patient_of(s) for s in studies})
prow = {p: j for j, p in enumerate(patients)}
pcol = np.array([prow[patient_of(s)] for s in studies])  # study -> its patient's row
idx = np.random.default_rng(SEED).integers(0, len(patients), size=(B, len(patients)))
W = np.stack([np.bincount(r, minlength=len(patients)) for r in idx]).astype(float)  # (B, patients): times drawn

# one vector per (system, kind, field) over the studies; NaN where a pair is missing or failed
vec = {}
for i, d in ok.items():
    n, k, s = meta[i][:3]
    for tier, v in d["tiers"].items():
        for field, x in v.items():
            vec.setdefault((n, k, tier, field), np.full(len(studies), np.nan))[col[s]] = x
nan = np.full(len(studies), np.nan)


def per_patient(v):
    good = ~np.isnan(v)
    return (np.bincount(pcol[good], weights=v[good], minlength=len(patients)),
            np.bincount(pcol[good], minlength=len(patients)).astype(float))


def boot(n, k, m):
    """point value and the (B,) bootstrap values of metric m for the pairs of (system n, kind k)"""
    with np.errstate(invalid="ignore", divide="ignore"):
        if m in COUNT:  # mean over the studies of the resampled patients
            tier, field = COUNT[m]
            v = vec.get((n, k, tier, field), nan)
            s, c = per_patient(v)
            return (float(np.nanmean(v)) if c.sum() else float("nan")), (W @ s) / (W @ c)
        tier, hit, tot = RATIO[m]  # pooled over the studies of the resampled patients, x100
        h, _ = per_patient(vec.get((n, k, tier, hit), nan))
        t, _ = per_patient(vec.get((n, k, tier, tot), nan))
        return (100 * float(h.sum() / t.sum()) if t.sum() else float("nan")), 100 * (W @ h) / (W @ t)


def ci(x):
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x.size else [None, None]


def gain(m, o, z):
    o, z = np.asarray(o, dtype=float), np.asarray(z, dtype=float)  # a chance level of 0 errors gives NaN, not an error
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * (z - o) / z if m in COUNT else 100 * (o - z) / (100 - z)


def extra(n, k):
    ids = [i for i in want if meta[i][0] == n and meta[i][1] == k]
    got = [pairs[i] for i in ids if i in pairs]
    good = [d for d in got if d["status"] == "ok"]
    stages = {}
    for d in got:
        if d["status"] != "ok":
            stages[d.get("stage", "?")] = stages.get(d.get("stage", "?"), 0) + 1
    return {"n": len(good), "failed": len(got) - len(good), "failed_by_stage": stages, "missing": len(ids) - len(got),
            "matching_fallback": sum(d["fallback"] for d in good),
            "matching_retried": sum(d["match_retries"] > 0 for d in good),
            "calls_cut_at_max_tokens": sum(d["usage"]["length"] > 0 for d in got),
            "empty_candidate": sum(d["empty_candidate"] for d in good),
            "reference_findings_per_report": float(np.mean([d["n_gt"] for d in good])) if good else None,
            "candidate_findings_per_report": float(np.mean([d["n_pred"] for d in good])) if good else None}


cfg = os.path.join(a.run, "run_config.json")
res = {"_meta": {
    "metric": "RadMatch (Corbiere et al., arXiv 2609.01470)", "judge_config": json.load(open(cfg)) if os.path.exists(cfg) else None,
    "scores": "sER/sFN/sFP/aER/aFN/aFP/tER/cER: errors per report, lower is better; sRec/sPrec/aRec/aPrec: pooled, x100",
    "main": "sER", "scope": scope, "studies": len(studies), "patients": len(patients), "B": B, "seed": SEED,
    "bootstrap": "patient level (patients drawn with replacement, all their studies), percentile",
    "pairs_expected": len(want), "pairs_judged": len(pairs), "pairs_ok": len(ok), "complete": missing == 0,
    "chance": "own reports vs the reference of one other study (the control row's pairing)",
    "gain": "error counts: 100 * (chance - score) / chance; sRec, sPrec: 100 * (score - chance) / (100 - chance)"}}
METRICS = list(COUNT) + list(RATIO)


def point_ci(n, k, m):
    p, b = boot(n, k, m)
    return {"score": p, "ci": ci(b)}, p, b


res[CONTROL] = {**{m: point_ci(CONTROL, "control", m)[0] for m in METRICS}, **extra(CONTROL, "control")}
for n in systems:
    res[n] = {}
    for m in METRICS:
        res[n][m], o_pt, o_b = point_ci(n, "obs", m)
        if scope == "all":
            z_pt, z_b = boot(n, "null", m)
            res[n][m].update({"null": z_pt, "null_ci": ci(z_b), "gain": float(gain(m, o_pt, z_pt)),
                              "gain_ci": ci(gain(m, o_b, z_b))})
    res[n]["obs"] = extra(n, "obs")
    if scope == "all":
        res[n]["chance"] = extra(n, "null")

# RadMatch's own dataset summaries (radmatch_ctrate.py --finalize), where they cover the same pairs
off = os.path.join(a.run, "official_summaries.json")
if os.path.exists(off):
    official, same, differ = json.load(open(off)), 0, []
    for k, kk in (("obs", "obs"), ("null", "chance"), ("control", None)):
        for n, o in official.get(k, {}).items():
            mine = res.get(n, {})
            cnt = (mine.get(kk) or {}).get("n") if kk else mine.get("n")
            if n not in res or cnt != o["n_reports"]:
                continue  # summary written for another set of pairs
            x = boot(n, k, "sER")[0]
            same += abs(x - o["sER"]) < 1e-9
            if abs(x - o["sER"]) >= 1e-9:
                differ.append((k, n, x, o["sER"]))
    res["_meta"]["official_summaries"] = {"groups_equal": same, "groups_different": [list(d) for d in differ]}
    print(f"sER equals RadMatch's own metrics_summary.json for {same} group(s)"
          + (f"; DIFFERENT for {differ}" if differ else ""))


def clean(x):
    """NaN (nothing scored) -> null, so the file is strict JSON"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and x != x else x


res = clean(res)
json.dump(res, open(a.out, "w"), indent=1, allow_nan=False)

fmt = lambda x, w=5, p=2: " " * (w - 3) + "nan" if x is None or x != x else f"{x:{w}.{p}f}"  # noqa: E731
rng = lambda c, p=2: f"[{fmt(c[0], 5, p)},{fmt(c[1], 5, p)}]"  # noqa: E731
print(f"{'system':28s} {'sER':>5s} {'95% CI':>13s} | {'chance':>6s} {'95% CI':>13s} | {'gain%':>5s} {'95% CI':>13s} | "
      f"{'sFN':>5s} {'sFP':>5s} {'sRec':>5s} {'sPrec':>5s} {'aER':>5s} | n ok+chance, failed, fallback, empty")
c = res[CONTROL]
print(f"{CONTROL:28s} {fmt(c['sER']['score'])} {rng(c['sER']['ci'])} | {'':6s} {'':13s} | {'':5s} {'':13s} | "
      f"{fmt(c['sFN']['score'])} {fmt(c['sFP']['score'])} {fmt(c['sRec']['score'], 5, 1)} "
      f"{fmt(c['sPrec']['score'], 5, 1)} {fmt(c['aER']['score'])} | {c['n']}, {c['failed']}, {c['matching_fallback']}, "
      f"{c['empty_candidate']}")
for n in sorted(systems, key=lambda n: 1e9 if res[n]["sER"]["score"] is None else res[n]["sER"]["score"]):
    r, s = res[n], res[n]["sER"]
    z = r.get("chance", {"n": 0, "failed": 0, "matching_fallback": 0})
    print(f"{n:28s} {fmt(s['score'])} {rng(s['ci'])} | {fmt(s.get('null'), 6)} {rng(s.get('null_ci', [None, None]))} | "
          f"{fmt(s.get('gain'), 5, 1)} {rng(s.get('gain_ci', [None, None]), 1)} | {fmt(r['sFN']['score'])} "
          f"{fmt(r['sFP']['score'])} {fmt(r['sRec']['score'], 5, 1)} {fmt(r['sPrec']['score'], 5, 1)} "
          f"{fmt(r['aER']['score'])} | {r['obs']['n']}+{z['n']}, {r['obs']['failed'] + z['failed']}, "
          f"{r['obs']['matching_fallback'] + z['matching_fallback']}, {r['obs']['empty_candidate']}")
print(f"-> {a.out}\n-> {a.pairs_out}")
