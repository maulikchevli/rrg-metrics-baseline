"""Localization metric with study-level bootstrap CIs, CT-RATE + in-house (in-house) cohort, all arms.

    python score_loc.py [--datasets ctrate inhouse] [--B 1000] [--seed 20261007] [--workers 16]

Reference = the radiologist report (CT-RATE Findings_EN / in-house befund); prediction = each arm's report.
Both go through loc_extract.extract (identical rules), so reference-vs-reference = 100.

Per study and level (side, lobe, seg) three tuple sets are compared, micro-averaged (TP/FP/FN summed over studies):
  aware  {(finding class, code)}            right finding in the right place
  agn    {code}                             right place, any finding
  det    per class detected in BOTH reports: its codes (only classes the reference localizes at that level)
plus emit = % of generated reports with >= 1 lobe-level localized finding (ref_emit for the reference).
Controls: ref_self (reference vs itself) and chance (reference vs another study's reference).

Writes  loc/per_scan/<dataset>_<arm>.json  and  loc/bootstrap/loc_ci.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loc_extract import SCORED, extract  # noqa: E402

SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
sys.path.insert(0, str(SRC_SCRIPTS))
import ci_arms  # noqa: E402  (read-only use)

REPO = Path("/workspace/code")
EXT = REPO / "runs/external_baselines/ctrate"
EXT_ARMS = [("MedGemma 1.5 4B", "medgemma15_4b"), ("Astra", "astra"), ("ClinFusion-8B", "clinfusion_8b"),
            ("MedARC (4B)", "medarc"), ("Reg2RG", "reg2rg_authors"), ("AdaRAG-CT (8B)", "adaragct_8b")]
INHOUSE_EXT = [("Astra", "astra"), ("MedARC (4B)", "medarc")]
LEVELS = ("side", "lobe", "seg")
VARIANTS = ("aware", "agn", "det")
csv.field_size_limit(10 ** 9)


def study_key(v: str) -> str:
    v = v.replace(".nii.gz", "")
    return re.sub(r"_\d+$", "", v) if v.startswith("valid_") else v


# ---------------------------------------------------------------- loaders
def ctrate_reference() -> dict[str, str]:
    ref = {}
    for line in open(ci_arms.NORMALIZED_DIR / "medarc_lesion_v3.jsonl"):
        d = json.loads(line)
        ref[study_key(d["volume_name"])] = d.get("findings_ref") or ""
    return ref


def ctrate_arms() -> list[tuple[str, str, str, dict]]:
    out = []
    for a in ci_arms.iter_ct_rate_arms():
        p = ci_arms.NORMALIZED_DIR / f"{a.name}.jsonl"
        if p.exists():
            preds = {}
            for line in open(p):
                d = json.loads(line)
                preds.setdefault(study_key(d["volume_name"]), d.get("prediction") or "")
            out.append((a.name, a.display, a.group, preds))
    for disp, name in EXT_ARMS:
        p = EXT / name / "reports.csv"
        if p.exists():
            preds = {}
            for r in csv.DictReader(open(p, newline="")):
                preds.setdefault(study_key(r.get("VolumeName") or r.get("volume_name") or ""),
                                 r.get("generated_report") or "")
            out.append((name, disp, "baseline", preds))
    return out


def inhouse_reference() -> dict[str, str]:
    import ci_inhouse_measurement as M
    keep = {p.stem for p in ci_arms.INHOUSE_RECORDS_DIR.glob("*.json")}
    return {r["accnr"]: r["befund"] for r in csv.DictReader(open(M.TARGETS_CSV)) if r["accnr"] in keep}


def inhouse_arms() -> list[tuple[str, str, str, dict]]:
    import ci_inhouse_measurement as M
    arms = list(ci_arms.INHOUSE_ARMS)
    armdir = ci_arms.INHOUSE_ROOT / "rate_de" / "arms"
    have = {a.name for a in arms}
    for disp, a in INHOUSE_EXT:
        if f"inhouse_{a}" not in have and (armdir / f"{a}.csv").exists():
            arms.append(ci_arms.InhouseArm(f"inhouse_{a}", disp, "baseline", armdir / f"{a}.csv",
                                       ci_arms.INHOUSE_RATE_OUT / f"rate_{a}", ft="--"))
    out = []
    for a in arms:
        preds = {}
        for accnr, pred in M._arm_rows(a):
            preds.setdefault(accnr, pred or "")
        if preds:
            out.append((a.name, a.display, a.group, preds))
    return out


# ---------------------------------------------------------------- scoring
def _sets(ex, level):
    aware = {(c, code) for c, lv, code in ex.tuples if lv == level and c in SCORED}
    return aware, {code for _, code in aware}


def study_counts(gold, pred) -> dict:
    row = {}
    for level in LEVELS:
        ga, gn = _sets(gold, level)
        pa, pn = _sets(pred, level)
        for v, G, P in (("aware", ga, pa), ("agn", gn, pn)):
            row[f"{v}_{level}"] = (len(G & P), len(P - G), len(G - P))
        tp = fp = fn = 0
        for c in (gold.present & pred.present) & set(SCORED):
            Gc = {code for cc, code in ga if cc == c}
            if not Gc:
                continue
            Pc = {code for cc, code in pa if cc == c}
            tp += len(Gc & Pc); fp += len(Pc - Gc); fn += len(Gc - Pc)
        row[f"det_{level}"] = (tp, fp, fn)
    row["emit"] = int(any(lv == "lobe" for _, lv, _ in pred.tuples))
    row["ref_emit"] = int(any(lv == "lobe" for _, lv, _ in gold.tuples))
    return row


def _prf(tp, fp, fn):
    with np.errstate(invalid="ignore", divide="ignore"):
        P = 100 * tp / (tp + fp)
        R = 100 * tp / (tp + fn)
        F = 100 * 2 * tp / (2 * tp + fp + fn)
    return P, R, F


def bootstrap(rows: list[dict], B: int, seed: int) -> dict:
    N = len(rows)
    idx = np.random.default_rng(seed).integers(0, N, size=(B, N))
    out = {"n_studies": N}
    keys = [f"{v}_{lv}" for v in VARIANTS for lv in LEVELS]
    for k in keys:
        arr = np.array([r[k] for r in rows], dtype=float)          # (N, 3)
        tp, fp, fn = arr.sum(0)
        pt = _prf(tp, fp, fn)
        bs = arr[idx].sum(1)                                       # (B, 3)
        bt = _prf(bs[:, 0], bs[:, 1], bs[:, 2])
        for name, p, b in zip("PRF", pt, bt):
            b = b[~np.isnan(b)]
            out[f"{k}_{name}"] = {"point": float(p), "ci_lo": float(np.percentile(b, 2.5)) if b.size else float("nan"),
                                  "ci_hi": float(np.percentile(b, 97.5)) if b.size else float("nan")}
        out[f"{k}_counts"] = [int(tp), int(fp), int(fn)]
    for k in ("emit", "ref_emit"):
        arr = np.array([r[k] for r in rows], dtype=float)
        bs = arr[idx].mean(1) * 100
        out[k] = {"point": float(arr.mean() * 100), "ci_lo": float(np.percentile(bs, 2.5)),
                  "ci_hi": float(np.percentile(bs, 97.5))}
    return out


_GOLD: dict = {}


def _score_arm(job):
    ds, name, disp, group, preds, B, seed, outdir = job
    keys = sorted(_GOLD[ds])
    rows = []
    for k in keys:
        r = study_counts(_GOLD[ds][k], extract(preds.get(k, "")))
        r["study"] = k
        rows.append(r)
    (outdir / "per_scan" / f"{ds}_{name}.json").write_text(json.dumps({"records": rows}))
    ci = bootstrap(rows, B, seed)
    missing = sum(1 for k in keys if k not in preds)
    return ds, name, {"display": disp, "group": group, "n_missing_pred": missing, **ci}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ctrate", "inhouse"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--extra", nargs="*", default=[], help="ds:arm=reports.csv (VolumeName|accnr,generated_report)")
    ap.add_argument("--only-extra", action="store_true", help="score only the --extra arms (merged into loc_ci.json)")
    args = ap.parse_args()
    outdir = Path(args.out)
    (outdir / "per_scan").mkdir(parents=True, exist_ok=True)
    (outdir / "bootstrap").mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds in args.datasets:
        ref = ctrate_reference() if ds == "ctrate" else inhouse_reference()
        _GOLD[ds] = {k: extract(t) for k, t in ref.items()}
        keys = sorted(ref)
        perm = np.random.default_rng(args.seed).permutation(len(keys))
        chance = {keys[perm[i]]: ref[keys[perm[(i + 1) % len(keys)]]] for i in range(len(keys))}
        extra = []
        for spec in args.extra:
            eds, rest = spec.split(":", 1); name, path = rest.split("=", 1)
            if eds == ds:
                kcol = "VolumeName" if ds == "ctrate" else "accnr"
                extra.append((name, name, "extra", {study_key(r[kcol]): r["generated_report"] or ""
                                                     for r in csv.DictReader(open(path, newline=""))}))
        arms = extra if args.only_extra else (ctrate_arms() if ds == "ctrate" else inhouse_arms()) + extra + [
            ("ref_self", "reference vs itself", "control", ref),
            ("chance", "chance (another study's reference)", "control", chance)]
        print(f"[{ds}] {len(keys)} studies, {len(arms)} arms; reference lobe-localized: "
              f"{100 * np.mean([any(lv == 'lobe' for _, lv, _ in g.tuples) for g in _GOLD[ds].values()]):.1f}%",
              flush=True)
        jobs += [(ds, n, d, g, p, args.B, args.seed, outdir) for n, d, g, p in arms]

    results: dict = {}
    with Pool(args.workers) as pool:
        for ds, name, res in pool.imap_unordered(_score_arm, jobs):
            results.setdefault(ds, {})[name] = res
            f = lambda k: f"{res[k]['point']:5.1f}"  # noqa: E731
            print(f"  {ds:6s} {name:28s} side {f('aware_side_F')}  lobe P/R/F {f('aware_lobe_P')}/{f('aware_lobe_R')}/"
                  f"{f('aware_lobe_F')}  seg {f('aware_seg_F')}  lobe|det {f('det_lobe_F')}  agn-lobe "
                  f"{f('agn_lobe_F')}  emit {f('emit')}  miss {res['n_missing_pred']}", flush=True)
    path = outdir / "bootstrap" / "loc_ci.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for ds, arms in results.items():
        old.setdefault(ds, {}).update(arms)
    path.write_text(json.dumps(old, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
