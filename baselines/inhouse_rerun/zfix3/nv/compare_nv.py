"""NV minus COLIPRI on the orientation-corrected in-house rows (job zfix3_nv.compare): per connector (Global, Anatomy
pool, Lesion pool) and FT setting (no-FT, FT), paired bootstrap differences on the same draws.

The computation is runs/nvreason_ct_inhouse/score_ih.py's paired() (the paper's scorers: evaluation/story_checks
A2 labels, A3 location, B1 linked sizes, CT-FineBench per study; common.boot_idx = B 1,000, seed 20261007; common.ci),
imported and called UNCHANGED; only its inputs are re-pointed in memory, as score_ih itself does for its arms:
  * reports       rate_de/arms/<stem>.csv (staged by scoring.ih_<stem>.stage, padded rows = empty reports)
  * RATE labels   evaluation/scores/inhouse_missing_<stem>/per_scan/inhouse_<stem>_rate87.json (.labels stage)
  * CT-FineBench  the same dir, inhouse_<stem>_inhouse_ctfb.json (.ctfb stage; as zfix2/paired/paired_zfix.py zfix_src)
  * per-study location / size counts: score_ih.fam_per_study, written under <out>/per_study (score_ih's own PER dir,
    runs/nvreason_ct_inhouse/per_study, is never written: PER is re-pointed before any call)
for the 12 arms nv_<arm>_{noft,ft}_zfix (zfix3_nv) and <arm>_{noft,ft}_zfix (COLIPRI zfix rows: zfix_img / zfix2_img).
Reported per pair (a = NV, b = COLIPRI): macro-F1 and CRG (RATE-87; studies both arms have), side / lobe / segment F1 and
lobe F1 given detection (A3), linked size P / R / F1 (B1 lesion P2 / R2 / F2), CT-FineBench micro (studies with
questions in both arms; also on studies with a report in both), each with a, b, a - b, 95% CI and whether it excludes 0,
plus the chance-corrected gains score_ih adds. Nothing outside --out is written; no report text is written.

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> <.venv python> compare_nv.py --work W [--out DIR] [--workers 64]
Output: <out>/compare.json (ok, pairs, n, inputs with sha256 = the done check) and <out>/compare.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

SCORES = N.RUNS / "ci/scores"
SCORE_IH = N.NVR / "score_ih.py"
SHOW = [("macro_f1", "Macro-F1"), ("crg", "CRG"), ("side", "Side F1"), ("lobe", "Lobe F1"), ("seg", "Segment F1"),
        ("lobe_det", "Lobe F1 given detection"), ("size_P2", "Size P"), ("size_R2", "Size R"), ("size_F2", "Size F1"),
        ("ctfb", "CT-FineBench"), ("ctfb_common", "CT-FineBench (both reported)")]


def pairs():
    out = []
    for ft in (False, True):
        for arm, A in N.ARMS.items():
            out.append((f"NV - COLIPRI, {A['name'].replace('NV ', '')}, {'FT' if ft else 'no-FT'}",
                        A["ft" if ft else "noft"], A["colipri_ft" if ft else "colipri_noft"]))
    return out


def label_file(stem):
    return SCORES / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_rate87.json"


def ctfb_file(stem):
    return SCORES / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_inhouse_ctfb.json"


def load_score_ih(per_dir: Path):
    """runs/nvreason_ct_inhouse/score_ih.py as a module (no .pyc written next to it), inputs re-pointed"""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("score_ih_zfix3", SCORE_IH)
    SI = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = SI
    spec.loader.exec_module(SI)
    SI.PER = per_dir                                     # never runs/nvreason_ct_inhouse/per_study
    SI.ctfb_file = ctfb_file
    return SI


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out or N.compare_dir(a.work))
    per = out / "per_study"
    per.mkdir(parents=True, exist_ok=True)
    P = pairs()
    keys = sorted({x for _, s, c in P for x in (s, c)})
    SI = load_score_ih(per)
    C = SI.C
    armdir = C.INHOUSE_ROOT / "rate_de/arms"
    inputs = {}
    missing = []
    for k in keys:
        for p in (armdir / f"{k}.csv", label_file(k), ctfb_file(k)):
            if p.is_file():
                inputs[str(p)] = N.sha256(p)
            else:
                missing.append(str(p))
    if missing:
        print(f"[zfix3_nv.compare] missing inputs (scoring not finished?): {missing[:4]}", flush=True)
        return 1
    C.INHOUSE_LABEL_FILES.update({k: label_file(k) for k in keys})
    base_reports = SI._reports
    cache = {}

    def reports(ds):
        if ds not in cache:
            ref, sy = base_reports(ds)
            cache[ds] = (ref, {**sy, **{k: C._csv_preds(armdir / f"{k}.csv", "accnr") for k in keys}}) if ds == SI.DS \
                else (ref, sy)
        return cache[ds]
    C.reports = reports
    DS = SI.DS
    ref, sy = C.reports(DS)
    skeys = sorted(ref)
    n = len(skeys)
    S = SI.S
    S["keys"] = skeys
    S["ref_lang"] = Counter(SI.SP.lang(ref[s]) for s in skeys).most_common(1)[0][0]
    ctx = mp.get_context("fork")
    with ctx.Pool(max(1, min(a.workers, os.cpu_count() or 1))) as pool:
        SI.A3L.G[DS] = {"keys": skeys, "gold": pool.map(SI.extract, [ref[s] for s in skeys], chunksize=32),
                        "D": C.derangements(n, SI.A3L.K)}
        ex = pool.map(SI.B1._extract, [ref[s] for s in skeys] + [sy[k].get(s, "") for k in keys for s in skeys],
                      chunksize=64)
    SI.B1.G[DS] = {"keys": skeys, "ref": ex[:n], "D": C.derangements(n, SI.B1.K), "W": SI.B1.boot_weights(n),
                   "gen": {k: ex[(i + 1) * n:(i + 2) * n] for i, k in enumerate(keys)}}
    print(f"[zfix3_nv.compare] extraction done at {time.time() - t0:.0f}s; {n} reference studies, {len(keys)} arms",
          flush=True)
    jobs = [(f, k) for f in ("labels", "location", "sizes", "per_study") for k in keys]
    res = {"systems": {k: {} for k in keys}, "n": n}
    with ctx.Pool(max(1, min(len(jobs), a.workers))) as pool:
        for fam, key, r in pool.imap_unordered(SI.run_job, jobs):
            if fam != "per_study":
                res["systems"][key][fam] = r
    S["res"] = res
    with ctx.Pool(len(P)) as pool:
        pr = dict(zip([p[0] for p in P], pool.starmap(SI.paired, [(x, y) for _, x, y in P])))
    j = {"ok": True, "what": "NV-Reason-CT encoder minus COLIPRI, orientation-corrected in-house rows (zfix), paired "
                             "bootstrap on the same draws (score_ih.paired)",
         "pairs": {t: {"a": x, "b": y, **pr[t]} for t, x, y in P}, "n_reference_studies": n,
         "systems": {k: {f: res["systems"][k].get(f) for f in ("labels", "location", "sizes")} for k in keys},
         "bootstrap": {"B": C.B, "seed": C.SEED}, "inputs": inputs, "script": str(Path(__file__).resolve()),
         "score_ih": str(SCORE_IH), "score_ih_sha256": N.sha256(SCORE_IH), "time": time.strftime("%F %T"),
         "seconds": round(time.time() - t0, 1)}
    lines = ["# NV-Reason-CT encoder minus COLIPRI, orientation-corrected in-house rows\n",
             f"Paired study bootstrap (B = {C.B}, seed {C.SEED}) on the same draws, score_ih.py paired(); "
             "a = NV (zfix3_nv), b = COLIPRI (zfix rows). value a vs b: a - b [95% CI]; * = CI excludes 0.\n"]
    head = "| Pair | " + " | ".join(h for _, h in SHOW) + " |"
    lines += [head, "|" + "---|" * (len(SHOW) + 1)]
    for t, x, y in P:
        r = pr[t]
        cells = []
        for k, _ in SHOW:
            v = r.get(k)
            cells.append("--" if not v else f"{v['a']:.1f} vs {v['b']:.1f}: {v['diff']:+.1f} [{v['ci'][0]:+.1f}, "
                         f"{v['ci'][1]:+.1f}]{'*' if v['excludes_zero'] else ''}")
        lines.append(f"| {t} (`{x}` - `{y}`) | " + " | ".join(cells) + " |")
    lines.append(f"\nStudies with RATE labels in both arms / with a report in both: "
                 + "; ".join(f"{t.split(', ', 1)[1]}: {pr[t].get('n_common_label_studies')} / "
                             f"{pr[t].get('n_common_report_studies')}" for t, _, _ in P) + "\n")
    tmp = out / ".compare.json.tmp"
    tmp.write_text(json.dumps(j, indent=1, default=float))
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / "compare.json")
    print("\n".join(lines), flush=True)
    print(f"[zfix3_nv.compare] wrote {out / 'compare.json'} and {out / 'compare.md'} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
