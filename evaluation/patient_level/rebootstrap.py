"""Patient-level re-bootstrap of the CI files the paper reads that are not story-check outputs, from stored per-study
outputs only (no report text, no judge call). Writes only under evaluation/patient_level/ and
runs/external_baselines/inhouse_rerun/paper_metrics_patient/.

Bootstrap: common.boot_weights (B = 1000, seed 20261007, patients drawn with replacement, each brings all studies).
Every recomputed point is checked against the stored study-level file (identical, else the run stops).

  ctfb      every CT-FineBench CI file combine_out/paper/data.py and gen_tables.py read (micro / macro / per attribute)
            -> patient_level/ctfb/<path of the original, relative to the repo or '_src/'>; per-study scores from the
            sibling per_scan/ file the original was bootstrapped from (the ci_ctfb.py / ci_inhouse_ctfb.py definitions)
  c3        CT-FineBench with its per-system null for the CT-RATE rows scored by the inhouse_rerun pipeline
            (clinfusion_8b_pvseed, fora, fora_meas): tools.c3_entry -> patient_level/ctfb/runs/.../ctfb_missing_<s>/c3.json
  loc       evaluation/scores/loc/per_scan -> patient_level/loc/loc_ci.json (score_loc.bootstrap
            definitions, every arm incl. the control row 'chance'); data.LOCCI reads it
  inhouse   rows of t3 that come from paper_metrics ih (zfix re-runs, new baselines, FORA): labels (A2.run_system on the
            RATE-87 per-scan labels: score, gain and their CIs), location score CI (score_loc per-study counts),
            CT-FineBench (per-study judge scores). The location gain CI, linked sizes, BLEU/ROUGE and collapse need
            the in-house report texts and stay study-level (listed in each results.json under "_pending") until
            run_inhouse_reports.sh is run in a shell that may read them.

    python3 rebootstrap.py [ctfb c3 loc inhouse]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/code")
sys.path[:0] = [str(REPO / "evaluation/story_checks"), str(REPO / "evaluation/story_checks/A2_label_floors"),
                str(REPO / "combine_out/paper")]
import common as C  # noqa: E402

PL = REPO / "evaluation/patient_level"
SRC = Path("/workspace/code")
EB = REPO / "runs/external_baselines"
SC = EB / "ci/scores"
PM, PMP = EB / "inhouse_rerun/paper_metrics", EB / "inhouse_rerun/paper_metrics_patient"
LOG: list[str] = []


def jl(p):
    return json.loads(Path(p).read_text())


def out_path(p: Path) -> Path:
    p = Path(p).resolve()
    rel = p.relative_to(REPO) if str(p).startswith(str(REPO)) else Path("_src") / p.relative_to(SRC)
    return PL / "ctfb" / rel


def same(a, b, what):
    if not (a == b or (a != a and b != b) or abs(a - b) <= 1e-9 * max(1.0, abs(a))):
        raise SystemExit(f"POINT CHANGED {what}: stored {a} vs recomputed {b}")


def pctl(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x.size else (float("nan"), float("nan"))


# ------------------------------------------------------------------ CT-FineBench
def ctfb_micro_macro(ps: dict, flavor: str) -> dict:
    """flavor 'ct' = ci_ctfb._bootstrap_metric (macro over non-empty studies); 'inhouse' = ci_inhouse_ctfb._bootstrap_micro_macro"""
    studies = list(ps)
    W = C.boot_weights(studies)
    sums = np.array([sum(ps[s]) for s in studies], float)
    ns = np.array([len(ps[s]) for s in studies], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        micro_b = 100 * C.bsum(W, sums) / C.bsum(W, ns)
        if flavor == "ct":
            ne = ns > 0
            means = np.where(ne, sums / np.where(ne, ns, 1), 0.0)
            macro_b = 100 * C.bsum(W, means) / C.bsum(W, ne.astype(float))
            macro_pt = 100 * means[ne].sum() / ne.sum() if ne.any() else float("nan")
        else:
            means = np.array([np.mean(ps[s]) for s in studies], float)
            macro_b = 100 * C.bmean(W, means)
            macro_pt = 100 * means.mean()
    out = {}
    for name, pt, b in (("micro", 100 * sums.sum() / ns.sum(), micro_b), ("macro", macro_pt, macro_b)):
        lo, hi = pctl(b)
        out[name] = {"point": float(pt), "ci_lo": lo, "ci_hi": hi, "n_studies": len(studies),
                     "n_patients": C.n_patients(studies)}
    return out


def ctfb_per_attr(psa: dict) -> dict:
    studies = list(psa)
    W = C.boot_weights(studies)
    attrs = sorted({a for d in psa.values() for a in d})
    out = {}
    for a in attrs:
        sums = np.array([sum(psa[s].get(a, [])) for s in studies], float)
        ns = np.array([len(psa[s].get(a, [])) for s in studies], float)
        if ns.sum() == 0:
            continue
        nb = C.bsum(W, ns)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = np.where(nb > 0, 100 * C.bsum(W, sums) / np.where(nb > 0, nb, 1), np.nan)
        lo, hi = pctl(b)
        out[a] = {"point": float(100 * sums.sum() / ns.sum()), "ci_lo": lo, "ci_hi": hi, "n_studies": len(studies),
                  "n_patients": C.n_patients(studies)}
    return out


def ctfb_sources() -> list[tuple[Path, str]]:
    """(stored CI file, flavor) for every CT-FineBench CI file the paper reads"""
    import config as K
    import data as D
    files = set()
    for ds in ("ctrate", "inhouse"):
        for key, _, g in K.C.systems(ds, ("baseline", "image", "symbolic")):
            for attr in (False, True):
                for p, k in D._ctfb_files(ds, key, attr):
                    if D._j(p).get(k):
                        files.add(Path(p)); break
    for d in sorted(SC.glob("inhouse_missing_*/bootstrap")):                 # gen_tables: in-house zfix / new rows
        files |= {d / "inhouse_ctfb_ci.json", d / "inhouse_ctfb_perattr_ci.json"}
    for d in sorted((EB / "ci").glob("ctfb_missing_*/bootstrap")):       # CT-RATE rows of the inhouse_rerun pipeline
        files |= {d / "ctfb_ci.json", d / "ctfb_perattr_ci.json"}
    return sorted((p, "inhouse" if p.name.startswith("inhouse_") else "ct") for p in files if p.exists())


def per_scan_of(ci_file: Path, arm: str, flavor: str) -> Path:
    ps_dir = ci_file.parent.parent / "per_scan"
    if ci_file.parent == SRC / "runs/ci/bootstrap":
        ps_dir = SRC / "runs/ci/per_scan"
    name = f"{arm}_inhouse_ctfb.json" if flavor == "inhouse" else f"{arm}_ctfb.json"
    return ps_dir / name


def do_ctfb():
    for f, flavor in ctfb_sources():
        old = jl(f)
        new, attr = {}, "perattr" in f.name
        for arm, e in old.items():
            src = per_scan_of(f, arm, flavor)
            if not src.exists():
                LOG.append(f"ctfb: no per-study file for {arm} in {f} ({src}); entry left out")
                continue
            d = jl(src)
            if attr:
                r = ctfb_per_attr(d["per_study_by_attr"])
                for a, v in e.items():
                    if isinstance(v, dict) and "point" in v:
                        same(v["point"], r[a]["point"], f"{f}:{arm}:{a}")
                new[arm] = {k: v for k, v in e.items() if not (isinstance(v, dict) and "point" in v)} | r
            else:
                r = ctfb_micro_macro(d["per_study"], flavor)
                for m in ("micro", "macro"):
                    if m in e:
                        same(e[m]["point"], r[m]["point"], f"{f}:{arm}:{m}")
                new[arm] = {k: v for k, v in e.items() if k not in ("micro", "macro")} | r
            new[arm]["_source"] = str(src)
        o = out_path(f)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(new, indent=1))
        print(f"ctfb {flavor}: {len(new)}/{len(old)} arms -> {o}")


def do_c3():
    sys.path.insert(0, str(REPO / "baselines/inhouse_rerun/scoring"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("im_tools", REPO / "baselines/inhouse_rerun/scoring/tools.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    ctrl = EB / "ci/ctfb_null_fix1012/per_scan/control__chance_ctfb.json"
    for d in sorted((EB / "ci").glob("ctfb_missing_*")):
        s = d.name.removeprefix("ctfb_missing_")
        if not (d / "c3.json").exists():
            continue
        e = T.c3_entry(d / f"per_scan/{s}_ctfb.json", d / f"per_scan/{s}__null_ctfb.json", ctrl)
        old = jl(d / "c3.json")
        for k in ("score", "null", "net", "net_norm"):
            same(old[k], e[k], f"{d}/c3.json:{k}")
        o = out_path(d / "c3.json")
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(e, indent=1))
        print(f"c3 {s}: {e['score']:.1f} [{e['score_ci'][0]:.1f}, {e['score_ci'][1]:.1f}] -> {o}")


# ------------------------------------------------------------------ localization (score_loc.bootstrap)
LEVELS, VARIANTS = ("side", "lobe", "seg"), ("aware", "agn", "det")


def _prf(tp, fp, fn):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * tp / (tp + fp), 100 * tp / (tp + fn), 100 * 2 * tp / (2 * tp + fp + fn)


def loc_bootstrap(rows: list[dict]) -> dict:
    keys = [r["study"] for r in rows]
    W = C.boot_weights(keys)
    out = {"n_studies": len(rows), "n_patients": C.n_patients(keys)}
    for k in [f"{v}_{lv}" for v in VARIANTS for lv in LEVELS]:
        arr = np.array([r[k] for r in rows], float)
        tp, fp, fn = arr.sum(0)
        pt = _prf(tp, fp, fn)
        bs = C.bsum(W, arr)
        bt = _prf(bs[:, 0], bs[:, 1], bs[:, 2])
        for name, p, b in zip("PRF", pt, bt):
            lo, hi = pctl(b)
            out[f"{k}_{name}"] = {"point": float(p), "ci_lo": lo, "ci_hi": hi}
        out[f"{k}_counts"] = [int(tp), int(fp), int(fn)]
    for k in ("emit", "ref_emit"):
        arr = np.array([r[k] for r in rows], float)
        lo, hi = pctl(100 * C.bmean(W, arr))
        out[k] = {"point": float(arr.mean() * 100), "ci_lo": lo, "ci_hi": hi}
    return out


def do_loc():
    src = SC / "loc"
    old = jl(src / "bootstrap/loc_ci.json")
    new = {}
    for ds, arms in old.items():
        new[ds] = {}
        for name, e in arms.items():
            p = src / "per_scan" / f"{ds}_{name}.json"
            if not p.exists():
                LOG.append(f"loc: no per-study records for {ds}:{name}; entry left out")
                continue
            r = loc_bootstrap(jl(p)["records"])
            for k, v in e.items():
                if isinstance(v, dict) and "point" in v:
                    same(v["point"], r[k]["point"], f"loc {ds}:{name}:{k}")
            new[ds][name] = {k: v for k, v in e.items() if not (isinstance(v, dict) and "point" in v)} | r
    o = PL / "loc/loc_ci.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(new, indent=1))
    print(f"loc: {sum(len(v) for v in new.values())} arms -> {o}")


# ------------------------------------------------------------------ in-house paper_metrics rows
A3_KEYS = {"side": "aware_side", "lobe": "aware_lobe", "seg": "aware_seg", "lobe_det": "det_lobe", "lobe_any": "agn_lobe"}


def f1(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def inhouse_stems() -> list[str]:
    return sorted(p.name.removeprefix("ih_") for p in PM.glob("ih_*") if (p / "results.json").exists())


def do_inhouse():
    import run_a2 as A2
    for s in inhouse_stems():
        old = jl(PM / f"ih_{s}/results.json")
        key = old["key"]
        sysr = old["systems"][key]
        new_sys = json.loads(json.dumps(sysr))
        pending = []
        # labels: RATE-87 per-scan labels (what paper_metrics fam_labels reads)
        lab = SC / f"inhouse_missing_{s}/per_scan/inhouse_{s}_rate87.json"
        if lab.exists() and "error" not in sysr.get("labels", {"error": 1}):
            d = jl(lab)
            st, yp, yt = list(d["accnrs"]), np.array(d["y_pred"], np.int8), np.array(d["y_true"], np.int8)
            r = {"n": len(st), **A2.run_system(yp, yt, st)}
            for m, e in sysr["labels"].items():
                if isinstance(e, dict):
                    for k in ("score", "null", "net", "net_norm"):
                        same(e[k], r[m][k], f"ih {s} labels {m} {k}")
            new_sys["labels"] = r
        else:
            pending.append("labels")
        # location: score CI from score_loc's per-study counts (same scorer, same studies); gain CIs need the texts
        locp = SC / f"loc_inhouse_missing_{s}/per_scan/inhouse_{s}.json"
        if locp.exists() and "error" not in sysr.get("location", {"error": 1}):
            recs = jl(locp)["records"]
            keys = [x["study"] for x in recs]
            W = C.boot_weights(keys)
            for m, k in A3_KEYS.items():
                arr = np.array([x[k] for x in recs], float)
                same(sysr["location"][m]["score"], float(f1(arr.sum(0))), f"ih {s} location {m}")
                new_sys["location"][m]["score_ci"] = list(pctl(f1(C.bsum(W, arr))))
            pending.append("location: null / net / net_norm CIs")
        else:
            pending.append("location")
        pending += [f for f in ("sizes", "lexical", "collapse", "breakdown", "size_only_null", "strata") if f in sysr]
        res = dict(old, systems={key: new_sys}, _bootstrap="patient (partial; see _pending)", _pending=pending,
                   _derived_from=str(PM / f"ih_{s}/results.json"))
        o = PMP / f"ih_{s}"
        if (o / "results.json").exists() and not jl(o / "results.json").get("_pending"):
            print(f"inhouse {s}: full patient-level results already present, not overwritten")
            continue
        o.mkdir(parents=True, exist_ok=True)
        (o / "results.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"inhouse {s}: labels + location score CI -> {o / 'results.json'}; pending: {pending}")


def main():
    what = sys.argv[1:] or ["ctfb", "c3", "loc", "inhouse"]
    for w in what:
        {"ctfb": do_ctfb, "c3": do_c3, "loc": do_loc, "inhouse": do_inhouse}[w]()
    for m in LOG:
        print("NOTE", m)
    (PL / "rebootstrap_notes.json").write_text(json.dumps(LOG, indent=1))


if __name__ == "__main__":
    main()
