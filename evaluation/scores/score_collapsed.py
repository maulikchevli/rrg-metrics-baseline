"""Measurement precision with repeated sentences collapsed: a robustness check against generation loops (a small
greedy-decoded model that writes "The right pulmonary artery calibration is 25 mm." 30 times emits 30 sizes). Every
sentence that repeats an earlier sentence of the same report is dropped (case/space-insensitive), and so is a final
unterminated fragment that starts like an earlier sentence (a loop cut off by the token limit). Reports without a
repeat are scored unchanged. Then exactly the deck's mP:
  CT-RATE   mp_total: matched GT sizes / all emitted sizes (ci_mp_total)       -> collapsed/mp_total_collapsed_ci.json
  in-house  mP = 100 - fabrication % vs the mask GT (ci_inhouse_measurement)       -> collapsed/inhouse_measurement_collapsed_ci.json
            (mask GT = runs/symbolic_ofix/inhouse/records_test_v2 for every arm; also mask recall / MAE with CIs)
Arms: every arm of the deck's lead tables (the original arm lists, the external baselines, the symbolic re-runs found in
runs/symbolic_ofix). Each entry: loop stats for every arm ("pct_loop": % of reports with a repeated sentence, "pct_mm_in_repeats": % of
the mm-values that sit in repeats, "n"); arms with measurements also "mP" / "mF1" (collapsed, CT with CIs) next to the
uncollapsed points "mP_orig" / "mF1_orig" (= the deck's), and recall (+ MAE in-house) before/after collapsing, which
must not change: every removed sentence has an identical copy left in the report.
    python score_collapsed.py                              (CPU, a few minutes)
"""
import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
sys.path[:0] = [str(SRC_SCRIPTS), str(REPO)]
OUT = HERE / "collapsed"
OFIX = REPO / "runs" / "symbolic_ofix"
csv.field_size_limit(10 ** 9)

import ci_arms  # noqa: E402
import ci_mp_total as MPT  # noqa: E402
import ci_inhouse_measurement as MM  # noqa: E402

# sentence end = [.!?] + space + capital/quote/bracket, unless the word before is a (German/English) abbreviation
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ\"„(])")
ABBR = re.compile(r"(?:\b(?:ca|bzw|max|min|li|re|ggf|mind|insb|evtl|vs|approx|nr|no|dr|st|abb|lig|segm|sog|zust|lat|"
                  r"med|ant|post|inf|sup|etc|incl|bds|re\.-li)|\b\w)\.$", re.I)


def _sentences(line):
    out = []
    for piece in SPLIT.split(line.strip()):
        if out and ABBR.search(out[-1]):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


def collapse(text):
    """(collapsed text, changed?)"""
    text = str(text or "")
    seen, lines, dropped = set(), [], 0
    for line in text.split("\n"):
        kept = []
        for s in _sentences(line):
            k = " ".join(s.lower().split())
            if k in seen:
                dropped += 1
                continue
            seen.add(k)
            kept.append(s)
        lines.append(kept)
    for kept in reversed(lines):                      # loop cut off by the token limit
        if kept:
            k = " ".join(kept[-1].lower().split())
            if not re.search(r"[.!?:]$", k) and any(o != k and o.startswith(k) for o in seen):
                kept.pop()
                dropped += 1
            break
    if not dropped:
        return text, False
    return "\n".join(" ".join(kept) for kept in lines).strip(), True


# ------------------------------------------------------------------ CT-RATE (mp_total)
def ct_sources():
    src = {a.name: a.normalized_path for a in ci_arms.ARMS
           if a.dataset == "ct_rate" and a.normalized_path.exists()}
    eb = REPO / "runs" / "external_baselines" / "ctrate"
    for n in ("medgemma15_4b", "astra", "reg2rg_authors", "adaragct_8b", "clinfusion_8b"):
        if (eb / n / "reports.csv").exists():
            src[n] = eb / n / "reports.csv"
    src["medarc"] = HERE / "ci_medarc" / "normalized" / "medarc.jsonl"
    for n in (736, 2884, 6000, 12000):     # imaging-token (v3 lesion) sample-scaling runs; 23,985 = medarc_lesion_v3
        f = REPO / "runs" / f"eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN{n}_fullval.jsonl"
        if f.exists():
            src[f"v3_lesion_scaleN{n}"] = f
    for d in sorted((OFIX / "ci").glob("*_ofix")):
        if (d / "normalized" / f"{d.name}.jsonl").exists():
            src[d.name] = d / "normalized" / f"{d.name}.jsonl"
    return src


def ct_rows(path):
    if path.suffix == ".csv":
        with open(path) as f:
            return [(r["VolumeName"], r.get("generated_report", "")) for r in csv.DictReader(f) if r.get("VolumeName")]
    with open(path) as f:
        return [((d := json.loads(ln)).get("volume_name") or d.get("VolumeName"), d.get("prediction") or d.get("report") or "")
                for ln in f if ln.strip()]


MM_RE = re.compile(r"\d+(?:[.,]\d+)?\s*mm")


def loops(texts):
    """% of reports with a repeated sentence, % of their mm-values that sit in repeats (removed by collapsing)"""
    n = rep = mm = mm_rep = 0
    for t in texts:
        c, ch = collapse(t)
        a, b = len(MM_RE.findall(str(t or ""))), len(MM_RE.findall(c))
        n, rep, mm, mm_rep = n + 1, rep + ch, mm + a, mm_rep + a - b
    return {"n": n, "pct_loop": 100.0 * rep / max(n, 1), "pct_mm_in_repeats": 100.0 * mm_rep / mm if mm else None}


def score_ct(tmp):
    extract_findings, lri = MPT._import_extractor_helpers()
    gt_union, _, _ = MPT.load_gt(ci_arms.MEASUREMENT_GT_CSV)
    res = {}
    for name, path in ct_sources().items():
        rows = ct_rows(path)
        res[name] = loops([p for _, p in rows])
        pts = {}
        for tag in ("orig", "coll"):
            f = Path(tmp) / f"{name}_{tag}.jsonl"
            with open(f, "w") as w:
                for v, p in rows:
                    w.write(json.dumps({"volume_name": v, "prediction": collapse(p)[0] if tag == "coll" else p}) + "\n")
            recs = MPT._per_study(SimpleNamespace(normalized_path=f), extract_findings, lri, gt_union)
            if not sum(r["emit"] for r in recs):
                break
            pts[tag] = MPT._bootstrap(recs, 1000, 20261007)
            pts[tag]["mR_pt"] = 100.0 * sum(r["pt_rec"] for r in recs) / max(1, sum(r["pt_gt"] for r in recs))
        if len(pts) == 2:
            res[name].update(mP=pts["coll"]["mP"], mF1=pts["coll"]["mF1"], mP_orig=pts["orig"]["mP"]["point"],
                             mF1_orig=pts["orig"]["mF1"]["point"], mR=pts["coll"]["mR_pt"], mR_orig=pts["orig"]["mR_pt"])
        r = res[name]
        print(f"  ct  {name:32s} loops {r['pct_loop']:5.1f}%" + (f"  mP {r['mP_orig']:5.1f} -> {r['mP']['point']:5.1f}  "
              f"mF1 {r['mF1_orig']:5.1f} -> {r['mF1']['point']:5.1f}  mR {r['mR_orig']:.2f} -> {r['mR']:.2f}"
              if "mP" in r else ""), flush=True)
    return res


# ------------------------------------------------------------------ in-house (100 - fabrication)
def inhouse_arms():
    arms = [a for a in ci_arms.INHOUSE_ARMS]
    armdir = ci_arms.INHOUSE_ROOT / "rate_de" / "arms"
    for a in ["astra", "medarc"] + sorted(p.stem for p in armdir.glob("*_ofix.csv")):
        arms.append(ci_arms.InhouseArm(f"inhouse_{a}", a, "baseline", armdir / f"{a}.csv", ci_arms.INHOUSE_RATE_OUT / f"rate_{a}",
                                   ft="--"))
    return arms


def score_inhouse():
    befunds = {r["accnr"]: r["befund"] for r in csv.DictReader(open(MM.TARGETS_CSV))}
    orig_rows, res = MM._arm_rows, {}
    # mask GT = the orientation-fixed worksheets for every arm: their effusion thicknesses are measured on the CT grid
    # (the pre-fix records had the TS effusion masks on another grid); nodule / aorta sizes are unchanged
    MM.INHOUSE_RECORDS_DIR = OFIX / "inhouse" / "records_test_v2"
    for arm in inhouse_arms():
        res[arm.name] = loops([p for _, p in orig_rows(arm)])
        pts = {}
        for tag, fn in (("orig", orig_rows), ("coll", lambda a: ((x, collapse(p)[0]) for x, p in orig_rows(a)))):
            MM._arm_rows = fn
            recs = MM.score_arm_per_study(arm, befunds)
            if not recs:
                break
            pts[tag] = MM.bootstrap_arm(recs, 1000, 20261007)
        MM._arm_rows = orig_rows
        r = res[arm.name]
        if len(pts) == 2 and pts["orig"]["fab_pct"]["point"] == pts["orig"]["fab_pct"]["point"]:
            fab = pts["coll"]["fab_pct"]
            mp = {"point": 100 - fab["point"], "ci_lo": 100 - fab["ci_hi"], "ci_hi": 100 - fab["ci_lo"]}
            rec = pts["coll"]["mask_rec"]["point"]
            r.update(mP=mp, mP_orig=100 - pts["orig"]["fab_pct"]["point"], mR=rec, mR_orig=pts["orig"]["mask_rec"]["point"],
                     MAE=pts["coll"]["MAE"]["point"], MAE_orig=pts["orig"]["MAE"]["point"],
                     mask_rec_ci=pts["coll"]["mask_rec"], MAE_ci=pts["coll"]["MAE"],
                     mF1={"point": 2 * mp["point"] * rec / (mp["point"] + rec)} if mp["point"] + rec else None)
        print(f"  inhouse {arm.name:32s} loops {r['pct_loop']:5.1f}%" + (f"  mP {r['mP_orig']:5.1f} -> {r['mP']['point']:5.1f}  "
              f"mask-rec {r['mR_orig']:.2f} -> {r['mR']:.2f}  MAE {r['MAE_orig']:.3f} -> {r['MAE']:.3f}"
              if "mP" in r else ""), flush=True)
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (OUT / "mp_total_collapsed_ci.json").write_text(json.dumps(score_ct(tmp), indent=1))
    (OUT / "inhouse_measurement_collapsed_ci.json").write_text(json.dumps(score_inhouse(), indent=1))
    print(f"wrote {OUT}/mp_total_collapsed_ci.json, inhouse_measurement_collapsed_ci.json")
