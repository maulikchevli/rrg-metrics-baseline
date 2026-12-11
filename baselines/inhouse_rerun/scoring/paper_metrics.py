"""The paper's scorers for ONE new arm: in-house (columns of t3_results_ih) or CT-RATE (columns of t2_results_ct).

Forked from runs/nvreason_ct_inhouse/score_ih.py (in-house) and runs/nvreason_ct_paper_metrics/score.py (CT-RATE): the
scorers of evaluation/story_checks (A2 labels, A3 location, A3 measurement, B1 linked sizes, A1 collapse) and
combine_out/paper (spread: BLEU-4/ROUGE-L, size_breakdown) are imported unchanged, and the arm is added in memory only
(common.reports, common.INHOUSE_LABEL_FILES / CT_LABEL_FILES). Nothing outside --out is written. Changes from the templates:
one arm per run (each arm is scored as soon as it is ready; results do not depend on which other arms are in a run,
since every bootstrap/derangement uses the paper seed per arm), no paired differences, BLEU/ROUGE guarded against an
arm without any report, per-family errors recorded instead of killing the run, and (in-house) the flip_z strata of
Side / Lobe F1 and macro-F1 (family "strata", strata.py; a diagnostic, not a column).

    paper_metrics.py ih --stem S --arm-csv rate_de/arms/S.csv --labels <inhouse score dir>/per_scan/inhouse_S_rate87.json --out D
    paper_metrics.py ct --stem S --reports ctrate/S/reports.csv --labels <ci dir>/per_scan/S_radbert.json --out D
    paper_metrics.py check-ih --out D   stored in-house rows (Astra, MedARC, Ker-VLJEPA-3B) re-scored through exactly this
                                        path from their files, compared leaf by leaf with the stored story-check JSONs
    paper_metrics.py check-ct --out D   the same for CT-RATE ClinFusion-8B, Reg2RG (authors), AdaRAG-CT (8B), plus the
                                        CT-FineBench chance entry (C3) of ClinFusion-8B and its null input file
A check exits 1 if any stored value differs (or nothing could be compared). It shows the scoring path is the paper's; it
says nothing about whether a new arm's inputs are right.

Reads the in-house reference reports (the targets_test.csv); env: OMP_NUM_THREADS=1, PYTHONPATH=<repo>.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCK = REPO / "evaluation/story_checks"
PAPER = REPO / "combine_out/paper"
for p in (PAPER, SCK / "B1_linked_sizes", SCK / "A3_system_floors", SCK / "A2_label_floors", SCK / "A1_collapse", SCK, HERE):
    sys.path.insert(0, str(p))
csv.field_size_limit(10 ** 9)

import common as C  # noqa: E402
import a3_loc as A3L  # noqa: E402
import a3_meas as A3M  # noqa: E402
import run_a1 as A1  # noqa: E402
import run_a2 as A2  # noqa: E402
import run_b1 as B1  # noqa: E402
import size_breakdown as SB  # noqa: E402
import spread as SP  # noqa: E402
from loc_extract import extract  # noqa: E402

EBR = REPO / "runs/external_baselines"
GT_KEY = {"inhouse": "symbolic_lora_fixed_ofix", "ctrate": "medarc_lesion_v3"}   # reference labels (prevalence order, A1)
CORE = ("labels", "location", "sizes", "lexical")                             # the table's families
DS = None
NEW: dict = {}        # key -> {"path": reports file, "labels": per-scan label file}
S: dict = {}          # state shared with the forked workers


def _tools():
    spec = importlib.util.spec_from_file_location("im_scoring_tools", HERE / "tools.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ the new arm, in memory only
def load_texts(path):
    """in-house: like common._csv_preds(path, 'accnr') (how score_ih and FIXED_INHOUSE load arms); CT-RATE: like
    score_loc.ctrate_arms for the external arms (first volume of a study wins)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if DS == "inhouse":
                out[C.study_key(r["accnr"])] = r["generated_report"] or ""
            else:
                out.setdefault(C.study_key(r.get("VolumeName") or r.get("volume_name") or ""), r.get("generated_report") or "")
    return out


_reports = C.reports


@lru_cache(None)
def reports(ds):
    ref, out = _reports(ds)
    if ds != DS:
        return ref, out
    return ref, {**out, **{k: load_texts(v["path"]) for k, v in NEW.items()}}


C.reports = reports


def register(key, path, labels):
    NEW[key] = {"path": Path(path), "labels": Path(labels)}
    (C.INHOUSE_LABEL_FILES if DS == "inhouse" else C.CT_LABEL_FILES)[key] = Path(labels)


# ------------------------------------------------------------------ families (score_ih.py / score.py)
def fam_labels(key):
    lab = C.labels(DS, key)
    if lab is None:
        raise FileNotFoundError(f"no per-study labels for {key}: {NEW[key]['labels']}")
    _, st, yp, yt = lab
    return {"n": len(st), **A2.run_system(yp, yt, st)}


def fam_loc(key):
    return A3L.run((DS, key))[2]


def fam_b1(key):
    return B1.run_system((DS, key))[2]


def fam_size_only_null(key):
    return A3M.inhouse_system(key)[1]


def fam_lexical(key):
    """spread.lexical: in-house BLEU-4 / ROUGE-L only for reports in the references' language (CT-RATE: always)"""
    ref, sy = C.reports(DS)
    texts = [sy[key].get(s, "") for s in S["keys"]]
    langs = Counter(SP.lang(t) for t in texts if t)
    if not langs:
        return {"lang": None, "note": "no report"}
    lg = langs.most_common(1)[0][0]
    if DS == "inhouse" and lg != S["ref_lang"]:
        return {"lang": lg}
    sc = np.array([SP._pair((DS, h, ref[s])) for h, s in zip(texts, S["keys"])])
    idx = C.boot_weights(S["keys"])                      # patient level (spread.mean_ci takes the weights)
    return {"bleu": SP.mean_ci(sc[:, 0], idx), "rouge": SP.mean_ci(sc[:, 1], idx), "lang": lg}


def fam_collapse(key):
    _, sy = C.reports(DS)
    texts = [A1.norm(sy[key].get(s, "")) for s in S["keys"]]
    cnt = Counter(texts)
    top = cnt.most_common(1)[0][0]
    idx = C.boot_weights(S["keys"])
    return {"share": {"unique": SP.mean_ci(100 * np.array([1 / cnt[t] for t in texts]), idx),
                      "top1": SP.mean_ci(100 * np.array([t == top for t in texts], float), idx)},
            "a1": {**A1.concentration(texts), **A1.diversity(texts), "mean_words": float(np.mean([len(x.split()) for x in texts])),
                   "rare_common": A1.rare_common(DS, key, S["order"], S["k_list"])}}


def fam_breakdown(key):
    g = B1.G[DS]
    n = len(g["keys"])
    return {scope: SB.summarize(np.stack([SB.study_counts(g["gen"][key][i], g["ref"][i], cls) for i in range(n)]), g["W"])
            for scope, cls in SB.SCOPES.items()}


def fam_strata(key):
    """in-house: Side / Lobe F1 and RATE-87 macro-F1 on the flip_z = 1 vs flip_z = 0 studies of zfix.tsv (strata.py;
    a diagnostic for RESULTS.md, not a table column)"""
    import strata as ST
    _, sy = C.reports(DS)
    return ST.arm_strata(A3L.G[DS]["gold"], S["keys"], sy[key], C.labels(DS, key), ST.load_zfix())


def fam_coverage(key):
    _, sy = C.reports(DS)
    return {"reports": sum(1 for s in S["keys"] if sy[key].get(s, "").strip()), "reference": len(S["keys"]),
            "rows": len(sy[key])}


def families():
    f = {"labels": fam_labels, "location": fam_loc, "sizes": fam_b1, "lexical": fam_lexical, "collapse": fam_collapse,
         "breakdown": fam_breakdown, "coverage": fam_coverage}
    if DS == "inhouse":
        f["size_only_null"] = fam_size_only_null
        f["strata"] = fam_strata
    return f


def run_job(job):
    fam, key = job
    t0 = time.time()
    try:
        r = families()[fam](key)
    except Exception as e:  # recorded, reported by the caller and the summary
        r = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=6)}
    print(f"  {fam:15s} {key:28s} {time.time() - t0:6.1f}s" + ("  ERROR " + r["error"] if "error" in r else ""), flush=True)
    return fam, key, r


def score(workers: int) -> dict:
    t0 = time.time()
    ctx = mp.get_context("fork")
    ref, sy = C.reports(DS)
    keys = sorted(ref)
    n = len(keys)
    S["keys"] = keys
    S["ref_lang"] = Counter(SP.lang(ref[s]) for s in keys).most_common(1)[0][0]
    names, _, _, yt = C.labels(DS, GT_KEY[DS])
    prev = yt.mean(0)
    S["order"] = [names[i] for i in np.argsort(prev, kind="stable") if prev[i] > 0]
    S["k_list"] = (len(S["order"]) // 4,) if DS == "inhouse" else (5, 4)
    arms = list(NEW)
    with ctx.Pool(workers) as pool:
        A3L.G[DS] = {"keys": keys, "gold": pool.map(extract, [ref[s] for s in keys], chunksize=32), "D": C.derangements(n, A3L.K)}
        ex = pool.map(B1._extract, [ref[s] for s in keys] + [sy[k].get(s, "") for k in arms for s in keys], chunksize=64)
    B1.G[DS] = {"keys": keys, "ref": ex[:n], "D": C.derangements(n, B1.K), "W": B1.boot_weights(keys),
                "gen": {k: ex[(i + 1) * n:(i + 2) * n] for i, k in enumerate(arms)}}
    print(f"[paper] {DS}: extraction done at {time.time() - t0:.0f}s; {n} reference studies; arms {arms}", flush=True)
    jobs = [(f, k) for f in families() for k in arms]
    res = {"ds": DS, "n": n, "systems": {k: {} for k in arms}}
    with ctx.Pool(min(len(jobs), max(workers, 8))) as pool:
        for fam, key, r in pool.imap_unordered(run_job, jobs):
            res["systems"][key][fam] = r
    res["errors"] = {k: {f: r["error"] for f, r in v.items() if isinstance(r, dict) and "error" in r}
                     for k, v in res["systems"].items()}
    res["seconds"] = round(time.time() - t0, 1)
    print(f"[paper] families done at {time.time() - t0:.0f}s", flush=True)
    return res


# ------------------------------------------------------------------ validation (score_ih.validate / score.validate)
def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, path + (i,))
    elif isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        yield path, float(x)


def compare(mine, stored):
    """numeric leaves present in both -> (compared, differing, largest difference, first examples)"""
    st = dict(leaves(stored or {}))
    n, bad, worst, ex = 0, 0, 0.0, []
    for p, v in leaves(mine or {}):
        if p not in st:
            continue
        n += 1
        w = st[p]
        if v != v and w != w:
            continue
        d = abs(v - w)
        if not d <= 1e-9 * max(1.0, abs(w)):
            bad += 1
            worst = max(worst, d if d == d else float("inf"))
            if len(ex) < 4:
                ex.append([".".join(map(str, p)), v, w])
    return {"compared": n, "differing": bad, "largest": worst, "examples": ex}


def validate(res, mapping):
    j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    a2, a3, b1 = j(SCK / "A2_label_floors/a2_label_floors.json"), j(SCK / "A3_system_floors/a3_loc.json"), \
        j(SCK / "B1_linked_sizes/b1_linked_sizes.json")
    a3m, a1 = j(SCK / "A3_system_floors/a3_meas.json"), j(SCK / "A1_collapse/a1_collapse.json")
    sp, sb = j(PAPER / "data/spread.json"), j(PAPER / "data/size_breakdown.json")
    out = {}
    for k, sk in mapping.items():
        r = res["systems"][k]
        g = lambda fam, *path: r.get(fam, {}) if not path else (r.get(fam, {}) or {}).get(path[0], {})  # noqa: E731
        out[sk] = {"labels": compare(g("labels"), a2[DS]["systems"].get(sk)),
                   "location": compare(g("location"), a3[DS].get(sk)),
                   "sizes": compare(g("sizes"), b1[DS]["systems"].get(sk)),
                   "lexical": compare(g("lexical"), sp["lexical"][DS]["systems"].get(sk)),
                   "collapse_share": compare(g("collapse", "share"), sp["collapse"][DS].get(sk)),
                   "collapse_a1": compare(g("collapse", "a1"), a1[DS]["rows"].get(sk)),
                   "breakdown": compare(g("breakdown"), sb[DS]["systems"].get(sk))}
        if DS == "inhouse":
            out[sk]["size_only_null"] = compare(g("size_only_null"), a3m[DS].get(sk))
    return out


def tally(validation, res, mapping):
    """-> (compared, differing, problems); a core family that compared nothing is a problem too"""
    tot = bad = 0
    probs = []
    for sk, fams in validation.items():
        for fam, c in fams.items():
            tot += c["compared"]
            bad += c["differing"]
            if c["differing"]:
                probs.append(f"{sk} {fam}: {c['differing']} differ, e.g. {c['examples'][:2]}")
        for fam in ("labels", "location", "sizes"):
            if fams[fam]["compared"] == 0:
                probs.append(f"{sk} {fam}: nothing compared")
    for k, errs in res.get("errors", {}).items():
        probs += [f"{mapping.get(k, k)} {f}: {e}" for f, e in errs.items()]
    return tot, bad, probs


# ------------------------------------------------------------------ entry points
def write(out: Path, obj):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".results.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, out / "results.json")
    print(f"[paper] wrote {out / 'results.json'}", flush=True)


def cmd_arm(a):
    global DS
    DS = "inhouse" if a.cmd == "ih" else "ctrate"
    path = a.arm_csv if DS == "inhouse" else a.reports
    key = f"new_{a.stem}"
    register(key, path, a.labels)
    res = score(a.workers)
    res.update(stem=a.stem, key=key, inputs={str(path): sha(path), str(a.labels): sha(a.labels)},
               time=time.strftime("%F %T"))
    write(Path(a.out), res)
    core_err = {f: e for f, e in res["errors"][key].items() if f in CORE}
    for f, e in res["errors"][key].items():
        print(f"[paper] {'CORE ' if f in CORE else ''}family {f} failed: {e}", flush=True)
    if core_err:
        sys.exit(1)


CHECK_IH = {   # stored key -> (report CSV, labels): the files the stored rows were scored from
    "inhouse_astra": (C.INHOUSE_ROOT / "rate_de/arms/astra.csv", None),
    "inhouse_medarc": (C.INHOUSE_ROOT / "rate_de/arms/medarc.csv", None),
    "inhouse_ker_vljepa": (C.INHOUSE_ROOT / f"rate_de/arms/{C.FIXED_INHOUSE['inhouse_ker_vljepa'][0]}.csv", None),
}
CHECK_CT = {
    "clinfusion_8b": (EBR / "ctrate/clinfusion_8b/reports.csv", None),
    "reg2rg_authors": (EBR / "ctrate/reg2rg_authors/reports.csv", None),
    "adaragct_8b": (EBR / "ctrate/adaragct_8b/reports.csv", None),
}
C3_CHECK = {"key": "clinfusion_8b", "obs": EBR / "ci/ctfb/per_scan/clinfusion_8b_ctfb.json",
            "null": EBR / "ci/ctfb_null_fix1012/per_scan/clinfusion_8b__null_ctfb.json",
            "control": EBR / "ci/ctfb_null_fix1012/per_scan/control__chance_ctfb.json",
            "null_csv": EBR / "ci/ctfb_null_fix1012/inputs/clinfusion_8b__null.csv"}


def cmd_check(a):
    global DS
    DS = "inhouse" if a.cmd == "check-ih" else "ctrate"
    table = CHECK_IH if DS == "inhouse" else CHECK_CT
    lab_files = C.INHOUSE_LABEL_FILES if DS == "inhouse" else C.CT_LABEL_FILES
    mapping = {}
    for sk, (path, labels) in table.items():
        key = f"chk_{sk}"
        register(key, path, labels or lab_files[sk])
        mapping[key] = sk
    res = score(a.workers)
    res["validation"] = validate(res, mapping)
    tot, bad, probs = tally(res["validation"], res, mapping)
    out = Path(a.out)
    if DS == "ctrate":
        T = _tools()
        try:
            mine = T.c3_entry(C3_CHECK["obs"], C3_CHECK["null"], C3_CHECK["control"])
            stored = json.loads((SCK / "C3_ctfb_null/c3_ctfb_null.json").read_text())["ctrate"]["systems"][C3_CHECK["key"]]
            c = compare(mine, stored)
            res["validation_c3"] = c
            tot, bad = tot + c["compared"], bad + c["differing"]
            if c["differing"] or not c["compared"]:
                probs.append(f"C3 {C3_CHECK['key']}: {c}")
        except Exception as e:
            probs.append(f"C3 check failed: {type(e).__name__}: {e}")
        try:
            tmp = out / "_null_input_check.csv"
            sys.argv = ["tools.py", "null-csv", "--reports", str(CHECK_CT["clinfusion_8b"][0]),
                        "--vols", str(REPO / "baselines/ctrate_val_1564.txt"), "--out", str(tmp)]
            out.mkdir(parents=True, exist_ok=True)
            T.main()
            rd = lambda p: list(csv.reader(open(p, newline="", encoding="utf-8")))  # noqa: E731
            same = rd(tmp) == rd(C3_CHECK["null_csv"])
            res["validation_null_input"] = {"identical_rows": same, "stored": str(C3_CHECK["null_csv"])}
            tot += 1
            if not same:
                bad += 1
                probs.append("null input for clinfusion_8b differs from the stored C3 input")
        except Exception as e:
            probs.append(f"null-input check failed: {type(e).__name__}: {e}")
    res.update(compared=tot, differing=bad, problems=probs, ok=not probs, time=time.strftime("%F %T"))
    write(out, res)
    for k, fams in res["validation"].items():
        for fam, c in fams.items():
            print(f"  check {k:16s} {fam:15s} compared {c['compared']:5d} differing {c['differing']:4d} largest {c['largest']:.3g}"
                  + (f"  e.g. {c['examples'][:2]}" if c["differing"] else ""))
    print(f"[paper] {DS} check: {tot} values compared, {bad} differ; {len(probs)} problem(s)")
    for p in probs:
        print(f"  PROBLEM {p}")
    if probs:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ih", "ct"):
        p = sp.add_parser(name)
        p.add_argument("--stem", required=True)
        p.add_argument("--arm-csv" if name == "ih" else "--reports", required=True)
        p.add_argument("--labels", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=64)
    for name in ("check-ih", "check-ct"):
        p = sp.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    (cmd_arm if a.cmd in ("ih", "ct") else cmd_check)(a)


if __name__ == "__main__":
    main()
