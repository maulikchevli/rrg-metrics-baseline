"""In-house paired-difference blocks of naacl/tables/app_paired.tex for the orientation-corrected (zfix) arms.

The stored blocks came from evaluation/story_checks/A6_paired/run_a6_inhouse.py (-> a6_paired_inhouse.json, read
by combine_out/paper/tables.py::paired()) on the *_imgfix arms, which read the 2,449 L,P,I-header test scans upside
down. This script is that computation, unchanged, on other inputs:
  * localization (Side / Lobe / Segment F1, Lobe F1 given detection): per study the score_loc.study_counts tuples
    (aware_side / aware_lobe / aware_seg / det_lobe = TP, FP, FN), micro-F1 over the summed counts, paired
    patient-level bootstrap with common.boot_weights(keys) (B=1000, seed 20261007; since 2026-12-02, was the study-level
    common.boot_idx(n)) and common.ci (2.5 / 97.5 percentiles). run_a6_inhouse
    computed the tuples itself (loc_extract.extract + score_loc.study_counts on the report text); here they are READ from
    the per-study records that score_loc.py wrote with the same code (the launcher's scoring.ih_<stem>.loc stage:
    ci/scores/loc_inhouse_missing_<stem>/per_scan/inhouse_<stem>.json; stored imgfix arms: image_route/inhouse/loc/per_scan;
    original mirrored-token runs: ci/scores/loc/per_scan/inhouse_inhouse_<arm>_noft.json). So no report text is read here.
    `regress` proves the equivalence: the stored records reproduce a6_paired_inhouse.json.
  * CT-FineBench micro and its Location attribute: the cached per-study judge scores (per_study / per_study_by_attr of
    <dir>/per_scan/inhouse_<stem>_inhouse_ctfb.json), studies with questions in both arms, paired study bootstrap on them.
  * LaTeX: tables.py num() / cell() (copied below, unchanged): value with sign over its grey CI, \\nochance when the
    CI includes 0 (unrounded bounds), row labels tables.A6_METRIC / MISALIGN.

    python3 paired_zfix.py zfix     [--out DIR]     the two in-house blocks for lesion/anat_noft_zfix - global_noft_zfix
    python3 paired_zfix.py regress  [--out DIR]     the same code on the stored imgfix arms (+ the misalignment control
                                                    on the original runs) vs a6_paired_inhouse.json and app_paired.tex
    python3 paired_zfix.py misalign --global-mirror R --lesion-mirror R --global-aligned R --lesion-aligned R --out DIR
                                                    the 4-row "image tokens mirrored vs. aligned" block (zfix2_mirror)
Read-only on everything it reads; never writes under combine_out/. Default --out:
runs/external_baselines/inhouse_rerun/zfix2_paired/. Run with the repo .venv python (numpy) or any python3 with numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                      # .../inhouse_rerun/zfix2/paired
REPO = HERE.parents[3]
STORY = REPO / "evaluation/story_checks"
sys.dont_write_bytecode = True                              # importing common must not write a .pyc under combine_out/
if str(STORY) not in sys.path:
    sys.path.insert(0, str(STORY))
import common as C  # noqa: E402  (read-only: boot_idx, ci, SEED, B, IMGFIX_CI)

RUNS = REPO / "runs/external_baselines"
SCORES = RUNS / "ci/scores"
OUT = RUNS / "inhouse_rerun/zfix2_paired"
STORED_JSON = STORY / "A6_paired/a6_paired_inhouse.json"
PAPER_TEX = REPO / "naacl/tables/app_paired.tex"
IMGFIX_LOC = REPO / "image_route/inhouse/loc/per_scan"

# run_a6_inhouse.LOCM (metric -> score_loc record key; tuple = TP, FP, FN)
LOCM = {"side F1": "aware_side", "lobe F1": "aware_lobe", "segment F1": "aware_seg", "lobe F1|det": "det_lobe"}
# tables.py A6_METRIC / MISALIGN (row labels of app_paired.tex)
A6_METRIC = {"side F1": "Side F1", "lobe F1": "Lobe F1", "segment F1": "Segment F1",
             "lobe F1|det": "Lobe F1 given detection", "CTFB-mic": "CT-FineBench", "CTFB Location": "CT-FineBench, location"}
MISALIGN_ROWS = [  # (run_a6_inhouse metric name, tables.py MISALIGN label, a, b)
    ("lobe F1: lesion v3 - Global, mirrored tokens (original runs)", r"Lesion $-$ Global, tokens mirrored",
     "lesion_mirror", "global_mirror"),
    ("lobe F1: lesion v3 - Global, aligned tokens (re-run)", r"Lesion $-$ Global, tokens aligned",
     "lesion_aligned", "global_aligned"),
    ("lobe F1: Global aligned - mirrored (pooling-free control)", r"Global: aligned $-$ mirrored",
     "global_aligned", "global_mirror"),
    ("lobe F1: lesion v3 aligned - mirrored", r"Lesion: aligned $-$ mirrored", "lesion_aligned", "lesion_mirror"),
]
BLOCKS = {  # pair key of a6_paired_inhouse.json -> app_paired.tex block title
    "inhouse_lesion_noft-inhouse_global_noft": r"In-house: Lesion pool $-$ Global (Perceiver)",
    "inhouse_anat_noft-inhouse_global_noft": r"In-house: Anatomy pool $-$ Global (Perceiver)",
}
MISALIGN_TITLE = r"In-house: lobe F1, image tokens mirrored vs.\ aligned"
ZFIX = {"inhouse_global_noft": "global_noft_zfix", "inhouse_anat_noft": "anat_noft_zfix", "inhouse_lesion_noft": "lesion_noft_zfix"}
IMGFIX = {"inhouse_global_noft": "global_noft_imgfix", "inhouse_anat_noft": "anat_noft_imgfix",
          "inhouse_lesion_noft": "lesion_noft_imgfix"}


# ------------------------------------------------------------------ sources
def zfix_src(stem):
    return dict(stem=stem, loc=SCORES / f"loc_inhouse_missing_{stem}/per_scan/inhouse_{stem}.json",
                ctfb=SCORES / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_inhouse_ctfb.json")


def imgfix_src(stem):
    return dict(stem=stem, loc=IMGFIX_LOC / f"inhouse_{stem}.json",
                ctfb=C.IMGFIX_CI / stem / f"per_scan/inhouse_{stem}_inhouse_ctfb.json")


def original_loc(arm):
    """the original (pre-imgfix, tokens mirrored against the masks) in-house runs scored by score_loc.py"""
    return SCORES / f"loc/per_scan/inhouse_inhouse_{arm}_noft.json"


# ------------------------------------------------------------------ computation (run_a6_inhouse, unchanged)
def f1(c):
    return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def load_loc(path):
    """score_loc per-study records -> (sorted study keys, counts (N, len(LOCM), 3))"""
    recs = json.loads(Path(path).read_text())["records"]
    keys = [r["study"] for r in recs]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: records are not one per study in sorted order")
    arr = np.array([[r[k] for k in LOCM.values()] for r in recs], float)
    return keys, arr


def loc_diff(A, B, keys, names=tuple(LOCM)):
    W = C.boot_weights(keys)
    out = []
    for i, name in enumerate(LOCM):
        if name not in names:
            continue
        pa, pb = f1(A[:, i].sum(0)), f1(B[:, i].sum(0))
        d = f1(C.bsum(W, A[:, i])) - f1(C.bsum(W, B[:, i]))
        lo, hi = C.ci(d)
        out.append({"metric": name, "a": float(pa), "b": float(pb), "diff": float(pa - pb), "ci": [lo, hi]})
    return out


def ctfb_diff(pa_path, pb_path):
    fa = json.loads(Path(pa_path).read_text())
    fb = json.loads(Path(pb_path).read_text())
    out = []
    for name, get in (("CTFB-mic", lambda d, s: d["per_study"][s]),
                      ("CTFB Location", lambda d, s: d["per_study_by_attr"][s].get("Location"))):
        key = "per_study" if name == "CTFB-mic" else "per_study_by_attr"
        st = sorted(s for s in set(fa[key]) & set(fb[key]) if get(fa, s) and get(fb, s))
        sa, na = np.array([sum(get(fa, s)) for s in st]), np.array([len(get(fa, s)) for s in st])
        sb, nb = np.array([sum(get(fb, s)) for s in st]), np.array([len(get(fb, s)) for s in st])
        ix = C.boot_weights(st)
        d = 100 * C.bsum(ix, sa) / C.bsum(ix, na) - 100 * C.bsum(ix, sb) / C.bsum(ix, nb)
        out.append({"metric": name, "a": float(100 * sa.sum() / na.sum()), "b": float(100 * sb.sum() / nb.sum()),
                    "diff": float(100 * sa.sum() / na.sum() - 100 * sb.sum() / nb.sum()), "ci": list(C.ci(d)),
                    "n_common_studies": len(st)})
    return out


def pair_block(a_src, b_src):
    ka, A = load_loc(a_src["loc"])
    kb, B = load_loc(b_src["loc"])
    if ka != kb:
        raise SystemExit(f"study sets differ: {a_src['loc']} vs {b_src['loc']}")
    return loc_diff(A, B, ka) + ctfb_diff(a_src["ctfb"], b_src["ctfb"]), len(ka)


def misalign_block(paths: dict):
    """paths: global_mirror / lesion_mirror / global_aligned / lesion_aligned -> score_loc per-study records"""
    lobe, keys = {}, None
    for k, p in paths.items():
        kk, arr = load_loc(p)
        if keys is not None and kk != keys:
            raise SystemExit(f"study sets differ: {p}")
        keys = kk
        lobe[k] = arr[:, list(LOCM).index("lobe F1")]
    W = C.boot_weights(keys)
    out = []
    for name, _, a, b in MISALIGN_ROWS:
        A, B_ = lobe[a], lobe[b]
        pa, pb = f1(A.sum(0)), f1(B_.sum(0))
        lo, hi = C.ci(f1(C.bsum(W, A)) - f1(C.bsum(W, B_)))
        out.append({"metric": name, "a": float(pa), "b": float(pb), "diff": float(pa - pb), "ci": [lo, hi]})
    return out, len(keys)


# ------------------------------------------------------------------ LaTeX (combine_out/paper/tables.py, unchanged)
def _ok(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def num(x, nd=1, plus=False):
    if not _ok(x):
        return "--"
    r = round(float(x), nd)
    r = 0.0 if r == 0 else r
    return (r"\ensuremath{-}" if r < 0 else r"\ensuremath{+}" if plus and r > 0 else "") + f"{abs(r):.{nd}f}"


def cell(r):
    v = num(r["diff"], plus=True)
    if r["ci"][0] <= 0 <= r["ci"][1]:
        v += r"\nochance"
    return rf"\cival{{{v}}}{{{num(r['ci'][0])}}}{{{num(r['ci'][1])}}}"


def tex_block(title, rows, labels=None):
    lab = labels or {}
    head = rf"\multicolumn{{2}}{{@{{}}l}}{{\textbf{{{title}}}}} \\"
    return [head] + [f"{lab.get(r['metric'], A6_METRIC.get(r['metric'], r['metric']))} & {cell(r)} \\\\" for r in rows]


MISALIGN_LABELS = {name: lab for name, lab, _, _ in MISALIGN_ROWS}


# ------------------------------------------------------------------ commands
def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inputs_record(srcs):
    return {str(p): sha(p) for s in srcs for p in ([s["loc"], s["ctfb"]] if isinstance(s, dict) else [s])}


def cmd_zfix(out: Path):
    res, srcs, lines, ns = {}, [], [], {}
    for key, title in BLOCKS.items():
        a, b = key.split("-")
        sa, sb = zfix_src(ZFIX[a]), zfix_src(ZFIX[b])
        srcs += [sa, sb]
        res[key], ns[key] = pair_block(sa, sb)
        lines += ([r"\midrule"] if lines else []) + tex_block(title, res[key])
    meta = {"what": "app_paired.tex in-house blocks on the orientation-corrected no-FT arms (zfix): "
                    + ", ".join(f"{ZFIX[k.split('-')[0]]} - {ZFIX[k.split('-')[1]]}" for k in BLOCKS),
            "n_studies_loc": ns, "bootstrap": {"B": C.B, "seed": C.SEED}, "time": time.strftime("%F %T"),
            "inputs": inputs_record(srcs), "script": str(Path(__file__).resolve())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "a6_paired_inhouse_zfix.json").write_text(json.dumps({**res, "_meta": meta}, indent=1))
    tex = ("% in-house blocks of app_paired.tex on the zfix arms (baselines/inhouse_rerun/zfix2/paired/"
           "paired_zfix.py zfix)\n" + "\n".join(lines) + "\n")
    (out / "app_paired_inhouse_zfix_rows.tex").write_text(tex)
    for key in BLOCKS:
        print(key.replace("inhouse_", "").replace("_noft", "") + " (zfix)")
        for r in res[key]:
            print(f"   {r['metric']:14s} {r['a']:5.1f} - {r['b']:5.1f} = {r['diff']:+5.1f} "
                  f"[{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]" + (f"  n={r['n_common_studies']}" if "n_common_studies" in r else ""))
    print(tex)
    print(f"wrote {out / 'a6_paired_inhouse_zfix.json'} and {out / 'app_paired_inhouse_zfix_rows.tex'}")
    return 0


def compare(new, old, tol=1e-9):
    bad = []
    for rn, ro in zip(new, old):
        for k in ("metric", "a", "b", "diff", "ci", "n_common_studies"):
            vn, vo = rn.get(k), ro.get(k)
            if isinstance(vo, float):
                ok = abs(vn - vo) <= tol
            elif isinstance(vo, list):
                ok = all(abs(x - y) <= tol for x, y in zip(vn, vo)) and len(vn) == len(vo)
            else:
                ok = vn == vo
            if not ok:
                bad.append(f"{ro.get('metric')}.{k}: new {vn} stored {vo}")
    if len(new) != len(old):
        bad.append(f"row count {len(new)} vs {len(old)}")
    return bad


def cmd_regress(out: Path):
    stored = json.loads(STORED_JSON.read_text())
    paper = PAPER_TEX.read_text().splitlines()
    rep, allok, lines = {}, True, []
    for key, title in BLOCKS.items():
        a, b = key.split("-")
        rows, _ = pair_block(imgfix_src(IMGFIX[a]), imgfix_src(IMGFIX[b]))
        bad = compare(rows, stored[key])
        tex = tex_block(title, rows)
        i = paper.index(tex[0]) if tex[0] in paper else -1
        tex_ok = i >= 0 and paper[i:i + len(tex)] == tex
        rep[key] = {"json_equal": not bad, "json_diffs": bad, "tex_equal_to_app_paired": tex_ok}
        allok &= not bad and tex_ok
        lines += tex
    paths = {"global_mirror": original_loc("global"), "lesion_mirror": original_loc("lesion"),
             "global_aligned": imgfix_src(IMGFIX["inhouse_global_noft"])["loc"],
             "lesion_aligned": imgfix_src(IMGFIX["inhouse_lesion_noft"])["loc"]}
    rows, _ = misalign_block(paths)
    bad = compare(rows, stored["misalignment_control"])
    tex = tex_block(MISALIGN_TITLE, rows, MISALIGN_LABELS)
    i = paper.index(tex[0]) if tex[0] in paper else -1
    tex_ok = i >= 0 and paper[i:i + len(tex)] == tex
    rep["misalignment_control"] = {"json_equal": not bad, "json_diffs": bad, "tex_equal_to_app_paired": tex_ok,
                                   "inputs": {k: str(v) for k, v in paths.items()}}
    allok &= not bad and tex_ok
    rep["passed"] = bool(allok)
    rep["stored_json"] = str(STORED_JSON)
    rep["paper_tex"] = str(PAPER_TEX)
    rep["time"] = time.strftime("%F %T")
    out.mkdir(parents=True, exist_ok=True)
    (out / "regression_imgfix.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        if isinstance(v, dict):
            print(f"{k}: json equal {v['json_equal']} (max tol 1e-9), LaTeX rows == app_paired.tex {v['tex_equal_to_app_paired']}"
                  + (f"; diffs {v['json_diffs'][:3]}" if v["json_diffs"] else ""))
    print(f"REGRESSION {'PASSED' if allok else 'FAILED'} -> {out / 'regression_imgfix.json'}")
    return 0 if allok else 1


def cmd_misalign(a):
    paths = {"global_mirror": Path(a.global_mirror), "lesion_mirror": Path(a.lesion_mirror),
             "global_aligned": Path(a.global_aligned), "lesion_aligned": Path(a.lesion_aligned)}
    rows, n = misalign_block(paths)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"what": "app_paired.tex block 'In-house: lobe F1, image tokens mirrored vs. aligned' on the "
                    "orientation-corrected scans (aligned = zfix no-FT arms, mirrored = zfix2_mirror arms)",
            "n_studies": n, "bootstrap": {"B": C.B, "seed": C.SEED}, "time": time.strftime("%F %T"),
            "inputs": {k: {"path": str(p), "sha256": sha(p)} for k, p in paths.items()},
            "script": str(Path(__file__).resolve())}
    tmp = out / f".{a.name}.json.tmp"
    tmp.write_text(json.dumps({"misalignment_control": rows, "_meta": meta}, indent=1))
    tmp.replace(out / f"{a.name}.json")
    tex = ("% last block of app_paired.tex on the orientation-corrected scans (zfix2_mirror; "
           "baselines/inhouse_rerun/zfix2/paired/paired_zfix.py misalign)\n"
           + "\n".join(tex_block(MISALIGN_TITLE, rows, MISALIGN_LABELS)) + "\n")
    (out / f"{a.name}_rows.tex").write_text(tex)
    for r in rows:
        print(f"   {r['metric']:60s} {r['a']:5.1f} - {r['b']:5.1f} = {r['diff']:+5.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")
    print(tex)
    print(f"wrote {out / (a.name + '.json')} and {out / (a.name + '_rows.tex')}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["zfix", "regress", "misalign"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--name", default="misalign_paired")
    for k in ("global-mirror", "lesion-mirror", "global-aligned", "lesion-aligned"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args(argv)
    if a.cmd == "zfix":
        return cmd_zfix(Path(a.out))
    if a.cmd == "regress":
        return cmd_regress(Path(a.out))
    if not all((a.global_mirror, a.lesion_mirror, a.global_aligned, a.lesion_aligned)):
        ap.error("misalign needs --global-mirror --lesion-mirror --global-aligned --lesion-aligned")
    return cmd_misalign(a)


if __name__ == "__main__":
    sys.exit(main())
