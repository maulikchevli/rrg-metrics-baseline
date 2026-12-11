#!/usr/bin/env python3
"""Before (stored probe, fitted on the test cohort) vs after (dev-fitted probe), per text-route arm, from the shared
scoring's per-stem outputs (identical code for both). Writes summary.json and prints a table; a missing score shows "-".
    python3 summarize.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; EB = R / "runs/external_baselines"
PM = EB / "inhouse_rerun/paper_metrics"; SC = EB / "ci/scores"; CI = EB / "ci"
PAIRS = [("ctrate", "Template", "sym_raw_ofix_refpipe", "sym_raw_devprobe"),
         ("ctrate", "Prompted writer", "sym_prompt_2b_ofix_refpipe", "sym_prompt_2b_devprobe"),
         ("ctrate", "Trained writer", "sym_lora2b_clf_n22914_ofix_refpipe", "sym_lora2b_clf_n22914_devprobe"),
         ("inhouse", "Template", "symbolic_raw_zfix", "symbolic_raw_devprobe"),
         ("inhouse", "Trained writer (CT-RATE, no FT)", "symbolic_ctrate_noft_zfix", "symbolic_ctrate_noft_devprobe"),
         ("inhouse", "Prompted writer", "symbolic_prompt_zfix", "symbolic_prompt_devprobe"),
         ("inhouse", "Trained writer (in-house FT, train-split probe)", "symbolic_lora_zfix", "symbolic_lora_trainprobe")]


def jl(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def sc(d, ci_key="score_ci", mult=1.0):
    if not d:
        return None
    v = d.get("score", d.get("point")); ci = d.get(ci_key) or d.get("ci") or [d.get("ci_lo"), d.get("ci_hi")]
    return [v * mult, ci[0] * mult, ci[1] * mult] if v is not None and ci and ci[0] is not None else None


def metrics(ds, stem):
    out = {}
    pm = jl(PM / (("ct_" if ds == "ctrate" else "ih_") + stem) / "results.json")
    s = next(iter(pm["systems"].values())) if pm and pm.get("systems") else None
    if s:
        out["macro-F1 (truncated)"] = sc(s["labels"]["macro_f1"], mult=100)
        out["CRG"] = sc(s["labels"].get("crg"), mult=100 if (s["labels"].get("crg") or {}).get("score", 9) <= 1 else 1)
        for k, n in (("side", "side F1"), ("lobe", "lobe F1"), ("seg", "segment F1")):
            out[n] = sc(s["location"].get(k))
        les = s["sizes"]["lesion"]
        for k, n in (("P2", "size P"), ("R2", "size R"), ("F2", "size F1")):
            out[n] = sc(les.get(k), ci_key="ci")
        out["Bin"] = sc(s["sizes"].get("NOD", {}).get("bin"), ci_key="ci")
    if ds == "ctrate":
        ch = jl(SC / f"ci_ctrate_missing_{stem}/bootstrap/classification_ci_chunk.json")
        if ch and stem in ch:
            out["macro-F1 (chunk-union)"] = sc(ch[stem]["macro_f1"], mult=100)
        cf = jl(CI / f"ctfb_missing_{stem}/bootstrap/ctfb_ci.json")
        out["CT-FineBench"] = sc(cf[stem]["micro"]) if cf and stem in cf else None
    else:
        cf = jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_ctfb_ci.json")
        k = f"inhouse_{stem}"
        out["CT-FineBench"] = sc(cf[k]["micro"]) if cf and k in cf and "micro" in cf[k] else None
    return out


def fmt(x):
    return "-" if not x else f"{x[0]:5.1f} [{x[1]:.1f}, {x[2]:.1f}]"


res = []
for ds, name, old, new in PAIRS:
    a, b = metrics(ds, old), metrics(ds, new)
    res.append({"cohort": ds, "arm": name, "stored_stem": old, "devprobe_stem": new, "stored": a, "devprobe": b})
    print(f"\n{ds:8s} {name}   ({old} -> {new})")
    ORDER = ["macro-F1 (truncated)", "macro-F1 (chunk-union)", "CRG", "CT-FineBench", "side F1", "lobe F1", "segment F1",
             "size P", "size R", "size F1", "Bin"]
    for m in [m for m in ORDER if m in a or m in b]:
        print(f"  {m:24s} {fmt(a.get(m)):22s} -> {fmt(b.get(m))}")
json.dump(res, open(HERE / "summary.json", "w"), indent=1)
print(f"\n-> {HERE / 'summary.json'}")
