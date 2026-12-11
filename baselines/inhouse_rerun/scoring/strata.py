"""flip_z-stratified diagnostic of the in-house rows: Side F1 and Lobe F1 (the paper's A3 location scorer, finding-aware,
micro over studies) and RATE-87 macro-F1 (the A2 label scorer) computed separately on the studies the orientation table
flips (flip_z = 1: L,P,I header, slices really stored inferior -> superior) and on those it keeps (flip_z = 0), with
study-bootstrap 95% CIs (paper seed, B = 1,000 per stratum) and the gap flip1 - flip0 (CI from the two independent
stratum bootstraps).

Read it as a contrast, not as an effect size: the strata differ in population (the header code goes with scanner,
protocol and period), so every row may show a gap. A model that saw the flip_z = 1 scans upside down should show a
markedly more negative Side/Lobe gap than the rows whose inputs were orientation-corrected (the new rows, zfix.tsv).

    PYTHONPATH=<repo> .venv/bin/python strata.py --stored-only [--out-md P] [--out-json P] [--workers N]
        every stored in-house row of the paper (common.INHOUSE_SYSTEMS) from its stored per-study files, CPU only, read-only
        on them; writes runs/external_baselines/inhouse_rerun/strata_stored.{md,json} (aggregates only)
    strata.py --check                        exit 0 = strata_stored.json exists for the current zfix.tsv
Library: arm_strata(gold, keys, texts, labels, zfix) for one row (paper_metrics.py family "strata" for the new rows).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCK = REPO / "evaluation/story_checks"
for p in (SCK / "A3_system_floors", SCK / "A2_label_floors", SCK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402
import a3_loc as A3L  # noqa: E402
import run_a2 as A2  # noqa: E402
from loc_extract import extract  # noqa: E402

WORK = Path(os.environ.get("SCORING_WORK", REPO / "runs/external_baselines/inhouse_rerun"))
ZFIX = Path(os.environ.get("INHOUSE_ZFIX_TABLE", REPO / "runs/external_baselines/inhouse_rerun/orientation/zfix.tsv"))
LOC = {"side": 0, "lobe": 1}          # a3_loc.METRICS order: side, lobe, seg, lobe_det, lobe_any
# how each stored in-house row's model saw the volume (C5 of the review; the orientation check confirms or not)
INPUT = {"inhouse_ct_chat": "header", "inhouse_merlin": "header", "inhouse_nvreason": "header", "inhouse_astra": "header",
         "inhouse_ker_vljepa": "header", "inhouse_medarc": "raw array",
         **{f"inhouse_{a}_{t}": "header (tokens)" for a in ("global", "anat", "lesion") for t in ("noft", "ft")}}
NOTE = ("Strata differ in population (scanner, protocol and period go with the header code), so a gap by itself says "
        "little; what matters is the contrast between the orientation-corrected rows (new, zfix.tsv) and the rows that "
        "reoriented by the header (stored Astra, Ker-VLJEPA-3B, NV-Reason-CT, CT-CHAT, Merlin, the COLIPRI image rows): "
        "a model that saw the flip_z = 1 scans upside down should have a markedly more negative Side / Lobe gap. "
        "Text-route rows are written from worksheets, not images.")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_zfix(path=ZFIX) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"]) for r in csv.DictReader(f, delimiter="\t")}


def _ci(a):
    lo, hi = C.ci(a)
    return [lo, hi]


def _stat(point, boots):
    return {"v": float(point), "ci": _ci(boots)}


def _gap(a, b):
    """flip1 - flip0 with the CI of the difference of the independent stratum bootstraps"""
    if a is None or b is None:
        return None
    return {"v": a["v"] - b["v"], "ci": _ci(a["_b"] - b["_b"])}


def loc_strata(counts: np.ndarray, flips: np.ndarray, keys=None) -> dict:
    """counts (n, M, 3) per study (a3_loc.counts_matrix), flips (n,) in {0, 1, -1 unknown} -> {metric: {...}}"""
    out = {}
    for m, j in LOC.items():
        st = {}
        for z in (1, 0):
            c = counts[flips == z][:, j]
            if not len(c):
                st[z] = None
                continue
            b = A3L.f1(C.bsum(C.boot_weights([k for k, f in zip(keys, flips) if f == z]), c))      # patient level
            st[z] = {"v": float(A3L.f1(c.sum(0))), "ci": _ci(b), "n": int(len(c)), "_b": b}
        out[m] = {"flip1": st[1], "flip0": st[0], "gap": _gap(st[1], st[0])}
    return out


def label_strata(yp, yt, flips, studies=None) -> dict:
    st = {}
    for z in (1, 0):
        sel = flips == z
        if not sel.any():
            st[z] = None
            continue
        p, t = yp[sel], yt[sel]
        b = 100 * A2.boot(p, t, C.boot_weights([s for s, f in zip(studies, sel) if f]))["macro_f1"]
        st[z] = {"v": 100 * A2.score(p, t)["macro_f1"], "ci": _ci(b), "n": int(sel.sum()), "_b": b}
    return {"flip1": st[1], "flip0": st[0], "gap": _gap(st[1], st[0])}


def strip(x):
    """drop the bootstrap arrays (JSON)"""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "_b"}
    return x


def arm_strata(gold, keys, texts: dict, labels, zfix: dict) -> dict:
    """one row: gold = extract() of the references in `keys` order; texts {study: report}; labels = common.labels()
    tuple (names, studies, y_pred, y_true) or None"""
    flips = np.array([zfix.get(k, -1) for k in keys])
    preds = [extract(texts.get(k, "")) for k in keys]
    res = {"location": loc_strata(A3L.counts_matrix(gold, preds), flips, keys),
           "n_unknown_loc": int((flips == -1).sum())}
    if labels is not None:
        _, studies, yp, yt = labels
        lf = np.array([zfix.get(C.study_key(s), -1) for s in studies])
        res["macro"] = label_strata(yp, yt, lf, studies)
        res["n_unknown_labels"] = int((lf == -1).sum())
    return strip(res)


# ------------------------------------------------------------------ stored rows (CLI)
G: dict = {}


def _one(job):
    key = job
    _, sy = C.reports("inhouse")
    t0 = time.time()
    r = arm_strata(G["gold"], G["keys"], sy[key], C.labels("inhouse", key), G["zfix"])
    print(f"  {key:34s} {time.time() - t0:5.1f}s", flush=True)
    return key, r


def stored(workers: int) -> dict:
    t0 = time.time()
    ref, _ = C.reports("inhouse")
    keys = sorted(ref)
    G["keys"], G["zfix"] = keys, load_zfix()
    ctx = get_context("fork")
    with ctx.Pool(workers) as pool:
        G["gold"] = pool.map(extract, [ref[s] for s in keys], chunksize=32)
    systems = [(k, d, g) for k, d, g in C.systems("inhouse", ("baseline", "image", "symbolic"))]
    rows = {}
    with ctx.Pool(min(len(systems), workers)) as pool:
        for key, r in pool.imap_unordered(_one, [k for k, _, _ in systems]):
            rows[key] = r
    out = {"zfix": str(ZFIX), "zfix_sha256": sha256(ZFIX), "n_reference": len(keys),
           "n_flip1": int(sum(G["zfix"].get(k, -1) == 1 for k in keys)),
           "n_flip0": int(sum(G["zfix"].get(k, -1) == 0 for k in keys)), "note": NOTE, "time": time.strftime("%F %T"),
           "seconds": round(time.time() - t0, 1),
           "rows": {k: {"display": d, "group": g, "input": INPUT.get(k, "worksheet" if g == "symbolic" else "?"), **rows[k]}
                    for k, d, g in systems}}
    return out


# ------------------------------------------------------------------ rendering (also used by summary.py)
def fmt(e, signed=False):
    if not e or e.get("v") is None or e["v"] != e["v"]:
        return "--"
    s = f"{e['v']:+.1f}" if signed else f"{e['v']:.1f}"
    lo, hi = e.get("ci") or [None, None]
    if lo is not None and lo == lo:
        s += f" [{lo:+.1f}, {hi:+.1f}]" if signed else f" [{lo:.1f}, {hi:.1f}]"
    return s


def md_rows(rows):
    """[(name, input, strata result)] -> markdown table lines"""
    head = ["System", "Input orientation", "n flip1 / flip0 (loc)", "Side flip1", "Side flip0", "Side gap",
            "Lobe flip1", "Lobe flip0", "Lobe gap", "n flip1 / flip0 (labels)", "Macro-F1 flip1", "Macro-F1 flip0",
            "Macro-F1 gap"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, inp, r in rows:
        loc, mac = (r or {}).get("location") or {}, (r or {}).get("macro") or {}
        sd, lb = loc.get("side") or {}, loc.get("lobe") or {}
        n = lambda e: f"{(e.get('flip1') or {}).get('n', '--')} / {(e.get('flip0') or {}).get('n', '--')}" if e else "--"  # noqa: E731
        out.append("| " + " | ".join([name, inp, n(sd), fmt(sd.get("flip1")), fmt(sd.get("flip0")),
                                      fmt(sd.get("gap"), True), fmt(lb.get("flip1")), fmt(lb.get("flip0")),
                                      fmt(lb.get("gap"), True), n(mac), fmt(mac.get("flip1")), fmt(mac.get("flip0")),
                                      fmt(mac.get("gap"), True)]) + " |")
    return out


def write_md(res, path):
    rows = [(r["display"], r["input"], r) for r in res["rows"].values()]     # common.py names carry FT / no-FT
    txt = "\n".join([
        "# flip_z-stratified diagnostic, stored in-house rows\n",
        f"Generated {res['time']} by `baselines/inhouse_rerun/scoring/strata.py --stored-only` from the stored "
        f"per-study files (reports, RATE-87 per-scan labels; read only). Orientation table {res['zfix']} "
        f"(sha256 {res['zfix_sha256'][:12]}): {res['n_flip1']:,} reference studies with flip_z = 1, {res['n_flip0']:,} "
        f"with flip_z = 0 (of {res['n_reference']:,}).\n",
        "Side / Lobe: finding-aware location F1 (A3 scorer, micro over studies). Macro-F1: RATE-87 over 87 findings (A2 "
        "scorer) on the labelled studies with a zfix decision. value [95% CI]; gap = flip1 - flip0 [95% CI].\n",
        NOTE + "\n", *md_rows(rows), ""])
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(txt)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out-md", default=str(WORK / "strata_stored.md"))
    ap.add_argument("--out-json", default=str(WORK / "strata_stored.json"))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.check:
        try:
            sys.exit(0 if json.loads(Path(a.out_json).read_text()).get("zfix_sha256") == sha256(ZFIX) else 1)
        except (OSError, ValueError):
            sys.exit(1)
    if not a.stored_only:
        ap.error("use --stored-only (new rows get their strata from paper_metrics.py)")
    res = stored(a.workers)
    p = Path(a.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float))
    os.replace(tmp, p)
    write_md(res, a.out_md)
    print("\n".join(md_rows([(r["display"], r["input"], r) for r in res["rows"].values()])))
    print(f"[strata] wrote {a.out_md} and {a.out_json} ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
