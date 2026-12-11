"""RESULTS.md for the inhouse_rerun arms: what each scoring stage has produced so far and which gate blocked what, the new
in-house rows in the t3_results_ih column layout next to the stored in-house baselines, the flip_z-stratified diagnostic,
and the CT-RATE rows (ClinFusion seed per volume vs the paper's row; calibration runs vs the authors' released reports),
with the appendix values of the new paper rows. Also writes RESULTS_rows.tex: paste-ready t3 / t2 rows in the tables'
cell layout plus the registration lines combine_out needs (as comments). Reads result and gate files only (aggregates);
an arm or stage without results is shown as missing with the reason when a gate record or the launcher state names one,
never guessed. Idempotent; run by every scoring stage at its end and by the scoring.summary job.

    PYTHONPATH=<repo> .venv/bin/python summary.py [--quiet] [--out RESULTS.md] [--rows RESULTS_rows.tex]

Paths follow score.sh (same SCORING_* overrides; test hooks: SCORING_LAUNCH = where the other components' gate records
are (default SCORING_WORK), SCORING_ORIENT = the orientation check's dir, SCORING_REG2RG_PREP = the Reg2RG prep summary,
SCORING_ARMS_ROOT = the arms' output dirs).
Stored rows: combine_out/paper/data.py (the paper's own reader); cells of RESULTS_rows.tex:
combine_out/paper/main_tables_gain.gcell (the function that wrote the paper tables' gain cells).
Gate records read (defensively; any of them may be absent or have fewer fields):
  launcher state.json (failed job -> what it blocked), orientation/summary.{json,txt}, vista_zfix/sanity.json,
  scoring/canary/result.json, reg2rg/{gate_ct_radgenome,dice_ctrate_vista,stats_*}.json, the Reg2RG in-house prep
  summary, adaragct/{smoke/smoke.json, smoke_inhouse/smoke_inhouse.json, calib/selection.json}, each arm's merge_check.json /
  missing.tsv, and the scoring stages' staged.json / rate_gate.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IM = HERE.parent
EB = IM.parent
REPO = EB.parent
sys.path.insert(0, str(EB))
sys.path.insert(0, str(REPO / "combine_out/paper"))
sys.path.insert(0, str(REPO / "evaluation/story_checks/A2_label_floors"))
csv.field_size_limit(10 ** 9)

from inhouse_rerun import registry as RG  # noqa: E402

RUNS = Path(os.environ.get("SCORING_RUNS", REPO / "runs/external_baselines"))
WORK = Path(os.environ.get("SCORING_WORK", RUNS / "inhouse_rerun"))
SC = Path(os.environ.get("SCORING_SC", RUNS / "ci/scores"))
CIR = Path(os.environ.get("SCORING_CI", RUNS / "ci"))
PM = Path(os.environ.get("SCORING_PAPER", WORK / "paper_metrics"))
SW = WORK / "scoring"
RATE_DIR = Path(os.environ.get("RATE_DIR", "/workspace/code/shared/segmentation_inhouse/rate_de"))
RATE_ARMS = Path(os.environ.get("SCORING_RATE_ARMS", RATE_DIR / "arms"))
STORED_SC = REPO / "evaluation/scores"
# gate records of the other components: under the launcher work dir (cfg["work"] = SCORING_WORK) except the orientation
# check (fixed path, orientation_check.py); the Reg2RG prep summary is the text copy prepare_inhouse.py --stats writes there
# (the mask dir's own summary lives in the restricted derived tree); the overrides are test hooks
LAUNCH = Path(os.environ.get("SCORING_LAUNCH", WORK))
ORIENT = Path(os.environ.get("SCORING_ORIENT", REPO / "runs/external_baselines/inhouse_rerun/orientation"))
PREP_INHOUSE = Path(os.environ.get("SCORING_REG2RG_PREP", LAUNCH / "reg2rg/prep_inhouse_summary.json"))
ARMS_ROOT = os.environ.get("SCORING_ARMS_ROOT")      # test hook: <root>/{inhouse,ctrate}/<stem> instead of registry.out_dir


def out_dir(key):
    a = RG.ARMS[key]
    return Path(ARMS_ROOT) / ("inhouse" if a["dataset"] == "inhouse" else "ctrate") / RG.stem(key) if ARMS_ROOT else RG.out_dir(key)
DAG = "†"
FLAG = "‡"
COLS = ["macro", "crg", "bleu", "rouge", "ctfb", "side", "lobe", "seg", "sizeP", "sizeR", "sizeF", "bin"]
HEAD = ["Macro-F1", "CRG", "BLEU-4", "ROUGE-L", "CTFB", "Side", "Lobe", "Seg.", "Size P", "Size R", "Size F1", "Bin"]
TEX_COLS = ["macro", "crg", "bleu", "rouge", "ctfb", "side", "lobe", "seg", "sizeP", "sizeR", "sizeF"]  # t2 / t3 order
REF_CT = {"clinfusion": ("clinfusion_8b", "ClinFusion-8B, paper row (seed 42 reset for every volume)"),
          "reg2rg": ("reg2rg_authors", "Reg2RG, authors' released reports (paper row)"),
          "adaragct": ("adaragct_8b", "AdaRAG-CT (8B), authors' released reports (paper row)")}
CPU_REFS = [("clinfusion_8b", "ClinFusion-8B, paper row (seed 42 per volume)", "ci_clinfusion", "clinfusion_8b"),
            ("reg2rg_authors", "Reg2RG, authors' released reports", "ci_newarms", "reg2rg_authors"),
            ("reg2rg_ours", "Reg2RG ours, earlier run (seed 20 reset per volume, RadGenome masks)", "ci_reg2rg", None),
            ("adaragct_8b", "AdaRAG-CT (8B), authors' released reports", "ci_adaragct", "adaragct_8b")]
ORIENT_NOTE = ("New rows are orientation-corrected (orientation/zfix.tsv: 2,449 of 2,953 volumes flipped in z). Stored rows "
               "whose models reoriented by the header (Astra, Ker-VLJEPA-3B 224 px, NV-Reason-CT, CT-CHAT, Merlin, our "
               "COLIPRI image rows) may be affected for about 83% of the scans; the original MedARC (4B) in-house run used "
               "the raw arrays and is probably unaffected. Pending confirmation by the orientation check (see Gates) and "
               "the flip_z-stratified diagnostic below.")


# ------------------------------------------------------------------ small readers
def jl(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fresh(stamp, *inputs):
    """True if the stamp's input hashes match the files now, False if not, None if there is no stamp"""
    st = jl(stamp)
    if not st:
        return None
    try:
        return all(st["inputs"].get(str(p)) == sha(p) for p in inputs)
    except (OSError, KeyError):
        return False


def short(e, n=90):
    e = str(e).replace("\n", " ").replace("|", "/")
    return e if len(e) <= n else e[:n - 1] + "..."


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *["| " + " | ".join(str(c) for c in r) + " |" for r in rows]]) + "\n"


def num(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


# ------------------------------------------------------------------ gate records -> (state, text)
# state: "passed" | "failed" | "soft" (failed, does not block) | None (no record yet)
def passed_of(d):
    for k in ("passed", "pass", "ok"):
        if isinstance(d, dict) and k in d:
            return bool(d[k])
    return None


def margins_txt(m):
    """margins / criteria in whatever shape the gate writes them: {name: number} or {name: {value, threshold, ...}}"""
    if not isinstance(m, dict):
        return ""
    out = []
    for k, v in m.items():
        if isinstance(v, dict):
            val = v.get("value", v.get("rate", v.get("v")))
            thr = v.get("threshold", v.get("min", v.get("need")))
            mg = v.get("margin")
            s = f"{k} {num(val)}" + (f" (need {num(thr)})" if thr is not None else "")
            if mg is not None:
                s += f" margin {mg:+.3f}" if isinstance(mg, (int, float)) else f" margin {mg}"
            out.append(s)
        else:
            out.append(f"{k} {v:+.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k} {v}")
    return "; ".join(out)


def by_header_txt(d):
    """per-(header, flip_z) pass rates, under any key that mentions the header"""
    for k, v in (d or {}).items():
        if "header" in k.lower() and isinstance(v, dict) and v:
            parts = []
            for g, e in list(v.items())[:8]:
                if isinstance(e, dict):
                    r = e.get("pass_rate", e.get("rate"))
                    parts.append(f"{g}: {num(r)} (n={e.get('n', '?')})" if r is not None else f"{g}: {short(e, 40)}")
                else:
                    parts.append(f"{g}: {num(e)}")
            return f"{k}: " + ", ".join(parts)
    return ""


def g_vista():
    d = jl(LAUNCH / "vista_zfix/sanity.json")
    if not d:
        return None, "no record (vista_zfix/sanity.json)"
    ok = passed_of(d)
    reasons = d.get("reasons") or [k for k, v in (d.get("checks") or {}).items() if not v]
    by = d.get("by_source") or {}
    txt = (f"pass rate all {num((by.get('all') or {}).get('pass_rate'))}, re-segmented "
           f"{num((by.get('zfix') or {}).get('pass_rate'))}, median heart (re-segmented) "
           f"{(by.get('zfix') or {}).get('median_heart_ml')} mL")
    for extra in (margins_txt(d.get("margins") or d.get("criteria")), by_header_txt(d)):
        if extra:
            txt += "; " + extra
    if not ok:
        txt = "; ".join(str(r) for r in reasons) + "; " + txt
    return ("passed" if ok else "failed"), txt


def g_orientation():
    d = jl(ORIENT / "summary.json")
    t = ORIENT / "summary.txt"
    if d:
        ok = passed_of(d)
        verdict = d.get("verdict") or d.get("conclusion") or d.get("result") or ""
        txt = "; ".join(x for x in (str(verdict), "; ".join(map(str, d.get("reasons") or [])),
                                    margins_txt(d.get("margins") or d.get("criteria"))) if x)
        return ("passed" if ok else "failed" if ok is False else "info"), short(txt or json.dumps(d)[:300], 400)
    if t.exists():
        lines = [ln.strip() for ln in t.read_text(errors="replace").splitlines() if ln.strip()]
        return "info", short(" / ".join(lines[:4]), 400)
    return None, "not run yet (orientation/summary.json or summary.txt)"


def g_canary():
    d = jl(SW / "canary/result.json")
    if not d:
        return None, "not run yet"
    ok = passed_of(d)
    stat = (f"{d.get('n_compared', '?')} of {d.get('n', '?')} stored reports of {d.get('source', '?')} compared, "
            f"per-label agreement {num(d.get('agreement'), 4)} (need {d.get('min_agreement')}), positive-label "
            f"agreement {num(d.get('positive_agreement'))}, macro-F1 {num(d.get('macro_f1_new'), 1)} vs stored "
            f"{num(d.get('macro_f1_stored'), 1)}; stem {d.get('stem')}")
    return ("passed" if ok else "failed"), ("; ".join(d.get("reasons") or []) + "; " if not ok else "") + stat


def g_reg2rg_repro():
    d = jl(LAUNCH / "reg2rg/gate_ct_radgenome.json")
    if not d:
        return None, "not run yet"
    ok = passed_of(d)
    rep, thr = d.get("reports") or {}, (d.get("gate") or {}).get("thresholds") or {}
    txt = (f"{rep.get('n')} reports (need >= {thr.get('min_reports', 1550)}), {rep.get('distinct')} distinct (need >= "
           f"{thr.get('min_distinct', 1200)}), prompts equal to the authors' {num(d.get('prompt_match_rate'))} (need >= "
           f"{thr.get('min_prompt_match', 0.99)}), with mm/cm {rep.get('with_mm_cm')} (authors "
           f"{((d.get('references') or {}).get('reg2rg_authors') or {}).get('with_mm_cm')})")
    if d.get("reasons"):
        txt = "; ".join(map(str, d["reasons"])) + "; " + txt
    return ("passed" if ok else "soft"), txt


def g_dice():
    d = jl(LAUNCH / "reg2rg/dice_ctrate_vista.json")
    if not d:
        return None, "not run yet"
    g = d.get("gate") or {}
    txt = ", ".join(f"{r} Dice {num(e.get('value'))} (need {e.get('min')}, margin {e.get('value', 0) - e.get('min', 0):+.3f})"
                    for r, e in g.items()) + f"; {d.get('n_volumes')} volumes"
    return ("passed" if passed_of(d) else "failed"), txt


def g_prep_inhouse():
    d = jl(PREP_INHOUSE)
    if not d:
        return None, "not run yet"
    an = d.get("grid_anatomy") or {}
    bad = [f"{k} {num(v.get('rate'))} (need {v.get('min_rate', 0.95)})" for k, v in an.items()
           if isinstance(v, dict) and v.get("rate") is not None and v.get("rate") < v.get("min_rate", 0.95)]
    txt = f"{d.get('done')}/{d.get('n')} volumes prepared, {len(d.get('failed') or {})} failed"
    if bad:
        txt += "; anatomy / label-image checks below threshold: " + ", ".join(bad)
    return ("passed" if passed_of(d) else "failed"), txt


def g_ada_smoke():
    d = jl(LAUNCH / "adaragct/smoke/smoke.json")
    if not d:
        return None, "not run yet"
    m = (d.get("mean_sim_same_volume") or 0) - (d.get("mean_sim_other_volume") or 0)
    txt = (f"{d.get('n')} volumes: identical {num(d.get('identical'))} (pass >= 0.3) or median similarity "
           f"{num(d.get('median_sim_same_volume'))} (>= 0.6) with margin {m:+.3f} (>= 0.05); empty {num(d.get('empty'))} "
           f"(<= 0.05)")
    return ("passed" if passed_of(d) else "failed"), txt


def g_ada_smoke_inhouse():
    d = jl(LAUNCH / "adaragct/smoke_inhouse/smoke_inhouse.json")
    if not d:
        return None, "not run yet"
    return ("passed" if passed_of(d) else "failed"), short("; ".join(map(str, d.get("reasons") or [])), 300)


def g_ada_gate():
    d = jl(LAUNCH / "adaragct/calib/selection.json")
    if not d or "inhouse_gate" not in d:
        return None, "not run yet"
    g = d["inhouse_gate"]
    return ("passed" if g.get("passed") else "failed"), short("; ".join(map(str, g.get("reasons") or [])), 400)


def g_merge(key):
    """merge check of one arm: n_missing / missing list (merge_check.json, missing.tsv) or the Reg2RG stats"""
    out = out_dir(key)
    d = jl(out / "merge_check.json") or {}
    miss = list(d.get("missing") or [])
    n = d.get("n_missing")
    mt = out / "missing.tsv"
    if mt.exists():
        rows = [ln.split("\t")[0] for ln in mt.read_text(errors="replace").splitlines()[1:] if ln.strip()]
        miss = miss or rows
        n = len(rows) if n is None else n
    errs = d.get("errors") or []
    if not d and not mt.exists():
        st = jl(LAUNCH / "reg2rg" / ("stats_inhouse.json" if key == "reg2rg_vistamask" else
                                     "stats_ct_vistamask.json" if key == "reg2rg_pvseed_vistamask@ct" else "_none"))
        if st:
            r = st.get("reports") or {}
            return "info", f"{r.get('n')} reports, {r.get('distinct')} distinct, {r.get('empty')} empty"
        return None, "no merge record"
    txt = f"{n if n is not None else '?'} missing" + (f" ({', '.join(map(str, miss[:10]))}"
                                                      f"{' ...' if len(miss) > 10 else ''})" if miss else "")
    if errs:
        return "failed", "; ".join(map(str, errs[:3])) + "; " + txt
    return "passed", txt


GATES = {   # job name -> (label, reader)
    "vista_zfix.sanity": ("VISTA re-run sanity (orientation)", g_vista),
    "scoring.canary_ih": ("judge canary", g_canary),
    "reg2rg.gate_ct": ("Reg2RG CT-RATE reproduction gate (soft)", g_reg2rg_repro),
    "reg2rg.dice_ct": ("Reg2RG Dice VISTA vs SAT masks", g_dice),
    "reg2rg.prep_inhouse": ("Reg2RG in-house preparation", g_prep_inhouse),
    "adaragct.smoke": ("AdaRAG-CT smoke (released embeddings)", g_ada_smoke),
    "adaragct.smoke_inhouse": ("AdaRAG-CT in-house smoke", g_ada_smoke_inhouse),
    "adaragct.gate": ("AdaRAG-CT in-house feature gate", g_ada_gate),
}
ARM_GATES = {   # upstream gates of each arm, in pipeline order (the merge and the scoring stages are added per arm)
    "reg2rg_vistamask": ["vista_zfix.sanity", "reg2rg.prep_inhouse"],
    "adaragct_8b": ["adaragct.smoke", "adaragct.gate", "vista_zfix.sanity", "adaragct.smoke_inhouse"],
    "medgemma15_4b": ["vista_zfix.sanity"], "clinfusion_8b_pvseed": ["vista_zfix.sanity"],
    "reg2rg_pvseed_vistamask@ct": ["reg2rg.dice_ct"], "adaragct_8b_ours@ct": ["adaragct.smoke"],
}


def launcher_jobs():
    return (jl(WORK / "state.json") or {}).get("jobs") or {}


def root_failed(jobs, name, depth=0):
    """job that made `name` fail or blocked it (following 'upstream X failed/blocked' reasons), else None"""
    j = jobs.get(name)
    if not j or depth > 50:
        return None
    if j.get("state") == "failed":
        return name
    m = re.match(r"upstream (\S+) (failed|blocked)", j.get("reason") or "")
    return root_failed(jobs, m.group(1), depth + 1) if j.get("state") == "blocked" and m else None


def log_reason(job):
    p = WORK / "logs" / f"{job}.log"
    try:
        lines = [ln for ln in p.read_text(errors="replace").splitlines()[-200:] if ln.strip()]
    except OSError:
        return "see its log"
    hits = [ln for ln in lines if re.search(r"FAIL|ERROR|Error|abort|ABORT|refus", ln)]
    return short((hits or lines or ["see its log"])[-1], 200)


def gate_text(job, key=None):
    """(state, label, text) for a gate job / merge job / scoring stage"""
    if job in GATES:
        lab, f = GATES[job]
        st, txt = f()
        return st, lab, txt
    if key and job == RG.ARMS[key]["merge_job"]:
        st, txt = g_merge(key)
        return st, f"merge {job}", txt
    m = re.match(r"scoring\.(ih|ct)_(.+)\.(\w+)$", job)
    if m:
        d = SW / f"{m.group(1)}_{m.group(2)}"
        rec = jl(d / ("rate_gate.json" if m.group(3) == "rate87" else "staged.json" if m.group(3) == "stage" else "_"))
        if rec and rec.get("ok") is False:
            return "failed", job, short(rec.get("error"), 200)
    return None, job, log_reason(job)


def arm_block(key):
    """-> (blocked-by text or None, list of soft flags) for one arm, from the launcher state, else from the gate records"""
    st = RG.stem(key)
    a = RG.ARMS[key]
    jobs = launcher_jobs()
    flags = []
    if key in ("reg2rg_vistamask", "reg2rg_pvseed@ct"):
        s, txt = g_reg2rg_repro()
        if s == "soft":
            flags.append(f"reproduction gate failed: {txt}")
    if jobs:      # the launcher's view is authoritative (gate files may be stale or soft)
        pre = f"scoring.{'ih' if a['dataset'] == 'inhouse' else 'ct'}_{st}."
        for n in sorted((n for n in jobs if n.startswith(pre)), key=lambda n: jobs[n].get("state") != "failed"):
            r = root_failed(jobs, n)
            if r:
                s, lab, txt = gate_text(r, key)
                return f"{'failed' if r == n else 'blocked by'} {lab}: {txt}", flags
        return None, flags
    chain = ARM_GATES.get(key, []) + [a["merge_job"]]
    if a["dataset"] == "inhouse":
        chain += [f"scoring.ih_{st}.stage", "scoring.canary_ih", f"scoring.ih_{st}.rate87"]
    else:
        chain += [f"scoring.ct_{st}.stage"]
    for g in chain:
        if g in GATES or g == a["merge_job"]:
            s, lab, txt = gate_text(g, key)
        else:
            s, lab, txt = gate_text(g, key) if (SW / g.split(".")[1]).exists() else (None, g, "")
        if s == "failed":
            return f"blocked by {lab}: {txt}", flags
    return None, flags


# ------------------------------------------------------------------ cells (report_ih.py conventions)
def import_paper():
    import config as K  # noqa: F401
    import data as D
    return K, D


def cell(D, m, gain=True):
    if not m or not D.ok(m.get("v")):
        return "--"
    s = f"{m['v']:.1f}" + (DAG if D.at_chance(m) else "")
    if D.ok(m.get("lo")):
        s += f" [{m['lo']:.1f}, {m['hi']:.1f}]"
    if gain and "s" in m and D.ok(m.get("s")):
        s += f" ({m['s']:.1f})"
    return s


def row_from_paper(D, r, ctfb):
    """paper_metrics results.json system entry -> {col: metric dict} (report_ih.row)"""
    def ok(fam):
        x = r.get(fam) or {}
        return {} if "error" in x else x
    L, N = ok("sizes").get("lesion", {}), ok("sizes").get("NOD", {})
    lab, loc, lex = ok("labels"), ok("location"), ok("lexical")
    return {"macro": D.m_frac(lab.get("macro_f1")), "crg": D.m_frac(lab.get("crg")), "bleu": lex.get("bleu"),
            "rouge": lex.get("rouge"), "ctfb": ctfb, "side": D.m_pct(loc.get("side")), "lobe": D.m_pct(loc.get("lobe")),
            "seg": D.m_pct(loc.get("seg")), "sizeP": D.m_pct(L.get("P2")), "sizeR": D.m_pct(L.get("R2")),
            "sizeF": D.m_pct(L.get("F2")), "bin": D.m_pct(N.get("bin"))}


def ch(D, m):
    if not m or "s" not in m or "null" not in m:
        return "--"
    rng = f" [{m['nlo']:.1f}, {m['nhi']:.1f}]" if "nlo" in m else ""
    return f"{m['null']:.1f}{rng}; {m['s']:.1f}{DAG if D.at_chance(m) else ''} [{m['slo']:.1f}, {m['shi']:.1f}]"


# ------------------------------------------------------------------ per-arm state
def ih_state(stem):
    d = {"staged": jl(SW / f"ih_{stem}/staged.json"), "gate": jl(SW / f"ih_{stem}/rate_gate.json"),
         "rate_run": (SW / f"ih_{stem}/rate_run.txt").read_text().strip() if (SW / f"ih_{stem}/rate_run.txt").exists() else None,
         "rate87": (jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_rate87_ci.json") or {}).get(f"inhouse_{stem}"),
         "crg": (jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_crg_ci.json") or {}).get(f"inhouse_{stem}"),
         "meas": (jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_measurement_ci.json") or {}).get(f"inhouse_{stem}"),
         "ctfb": (jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_ctfb_ci.json") or {}).get(f"inhouse_{stem}"),
         "ctfb_attr": (jl(SC / f"inhouse_missing_{stem}/bootstrap/inhouse_ctfb_perattr_ci.json") or {}).get(f"inhouse_{stem}"),
         "loc": (jl(SC / f"loc_inhouse_missing_{stem}/bootstrap/loc_ci.json") or {}).get("inhouse", {}).get(stem),
         "paper": jl(PM / f"ih_{stem}/results.json")}
    csvp = RATE_ARMS / f"{stem}.csv"
    d["csv"] = csvp if csvp.exists() else None
    d["paper_fresh"] = fresh(PM / f"ih_{stem}/.stamp.json", csvp,
                             SC / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_rate87.json") if d["paper"] and d["csv"] else None
    return d


def ct_state(stem):
    ci = SC / f"ci_ctrate_missing_{stem}/bootstrap"
    return {"staged": jl(SW / f"ct_{stem}/staged.json"),
            "cls": (jl(ci / "classification_ci.json") or {}).get(stem), "crg": (jl(ci / "crg_ci.json") or {}).get(stem),
            "lex": (jl(ci / "lexical_ci.json") or {}).get(stem), "meas": (jl(ci / "measurement_ci.json") or {}).get(stem),
            "loc": (jl(SC / f"loc_ctrate_missing_{stem}/bootstrap/loc_ci.json") or {}).get("ctrate", {}).get(stem),
            "c3": jl(CIR / f"ctfb_missing_{stem}/c3.json"),
            "ctfb_attr": (jl(CIR / f"ctfb_missing_{stem}/bootstrap/ctfb_perattr_ci.json") or {}).get(stem),
            "paper": jl(PM / f"ct_{stem}/results.json")}


def staged_txt(g):
    """'2,951/2,953 from the arm (+2 padded, 3 empty)' from a staged.json"""
    if g.get("ok") is False:
        return f"FAILED: {short(g.get('error'))}"
    n, c = g.get("n_generated", g.get("rows")), g.get("cohort", g.get("manifest", g.get("expected")))
    f = lambda x: f"{x:,}" if isinstance(x, int) else "?"  # noqa: E731
    return f"{f(n)}/{f(c)} from the arm (+{g.get('n_padded_missing', 0)} padded, {g.get('n_empty', g.get('empty', 0))} empty)"


def gate_txt(g, ok_fmt):
    if not g:
        return None
    return ok_fmt(g) if g.get("ok") else f"FAILED: {short(g.get('error'))}"


def paper_txt(p, key, fr=None):
    if not p:
        return "missing"
    errs = (p.get("errors") or {}).get(key) or {}
    s = "ok" if not errs else "errors in " + ", ".join(errs)
    return s + (" (STALE: inputs changed)" if fr is False else "")


def pt(e, scale=1.0, nd=1):
    return "--" if not e or e.get("point") is None else f"{scale * e['point']:.{nd}f}"


def why_missing(key, s):
    blk, _ = arm_block(key)
    if blk:
        return short(blk, 220)
    if s.get("gate") and not s["gate"].get("ok"):
        return "RATE gate failed: " + short(s["gate"].get("error"), 160)
    if s.get("staged") and not s["staged"].get("ok"):
        return "staging failed: " + short(s["staged"].get("error"), 160)
    return "not scored yet"


# ------------------------------------------------------------------ sections
def status_section():
    rows_ih, rows_ct = [], []
    for k, a in RG.ARMS.items():
        st = RG.stem(k)
        blk, flags = arm_block(k)
        gates = "; ".join(([short(blk, 220)] if blk else []) + [f"{FLAG} {short(f, 200)}" for f in flags]) or "ok so far"
        if a["dataset"] == "inhouse":
            s = ih_state(st)
            src = out_dir(k) / "rate_arm.csv"
            rep = (staged_txt(s["staged"]) if s["staged"] else
                   "merged, not staged" if src.exists() else "missing (not merged)")
            rate = gate_txt(s["gate"], lambda g: f"{g['answered']}/{g['staged_in_gt']} answered") or (
                "running or pending" if (RATE_DIR / f"rate_out/rate_{st}").exists() else "missing")
            if s["rate_run"]:
                rate += f" ({s['rate_run']})"
            lab = (f"n={s['rate87']['macro_f1']['n_studies']}, macro-F1 {pt(s['rate87']['macro_f1'], 100)}, "
                   f"CRG {pt(s['crg'], 100)}" if s["rate87"] else "missing")
            ctfb = f"{pt(s['ctfb']['micro'])} (n={s['ctfb']['micro'].get('n_studies')})" if s["ctfb"] else "missing"
            loc = (f"side {pt(s['loc'].get('aware_side_F'))}, lobe {pt(s['loc'].get('aware_lobe_F'))} (n={s['loc'].get('n_studies')}, "
                   f"{s['loc'].get('n_missing_pred')} without a row)" if s["loc"] else "missing")
            rows_ih.append([a["display"], f"`{st}`", rep, rate, lab, ctfb, loc,
                            paper_txt(s["paper"], f"new_{st}", s["paper_fresh"]), gates])
        else:
            s = ct_state(st)
            src = out_dir(k) / "reports.csv"
            rep = staged_txt(s["staged"]) if s["staged"] else ("merged, not staged" if src.exists() else "missing (not merged)")
            cpu = (f"RadBERT macro-F1 {pt(s['cls']['macro_f1'], 100)} (n={s['cls']['macro_f1'].get('n_studies')}), "
                   f"CRG {pt(s['crg'], 100, 3)}" if s["cls"] else "missing")
            loc = f"side {pt(s['loc'].get('aware_side_F'))}, lobe {pt(s['loc'].get('aware_lobe_F'))}" if s["loc"] else "missing"
            c3 = s["c3"]
            ctfb = (f"{c3['score']:.1f} (gain {c3['net_norm']:.1f})" if c3 else
                    ("missing" if a.get("paper_row") or os.environ.get("SCORING_CTFB_CALIB") == "1" else "not run (calibration)"))
            rows_ct.append([a["display"], f"`{st}`", rep, cpu, loc, ctfb, paper_txt(s["paper"], f"new_{st}"), gates])
    cs, ct = g_canary()
    os_, ot = g_orientation()
    out = ["## Status\n",
           f"Judge canary: **{cs or 'not run'}** ({short(ct, 300)}). Orientation check: **{os_ or 'not run'}** "
           f"({short(ot, 300)}).\n",
           "In-house (n = 2,953 volumes; a volume the arm has no report for is staged with an empty report, so every "
           "column scores all 2,953 (location and size: the 2,951 reference studies); RATE-87 must answer every staged "
           "study):\n",
           table(["System", "Stem", "Reports", "RATE-87", "Labels", "CTFB", "Location (score_loc)", "Paper metrics",
                  "Gates / blocked by"], rows_ih),
           "\nCT-RATE (n = 1,564; missing volumes padded the same way):\n",
           table(["System", "Stem", "Reports", "CPU metrics", "Location (score_loc)", "CTFB", "Paper metrics",
                  "Gates / blocked by"], rows_ct)]
    return out


def gates_section():
    out = ["## Gates and checks\n",
           "Every gate record the launcher writes, with its reason and margins (state: passed / failed / soft = failed "
           "but does not block / -- = no record yet).\n"]
    rows = []
    st, txt = g_orientation()
    rows.append(["Orientation check (orientation/summary.*)", st or "--", short(txt, 400)])
    for job, (lab, f) in GATES.items():
        s, t = f()
        rows.append([f"{lab} (`{job}`)", s or "--", short(t, 400)])
    for k, a in RG.ARMS.items():
        s, t = g_merge(k)
        rows.append([f"merge of {a['display']} (`{a['merge_job']}`)", s or "--", short(t, 300)])
        sd = jl(SW / f"{'ih' if a['dataset'] == 'inhouse' else 'ct'}_{RG.stem(k)}/staged.json")
        if sd:
            pad = sd.get("padded") or []
            rows.append([f"staging of {a['display']}", "passed" if sd.get("ok") else "failed",
                         staged_txt(sd) + (f"; padded: {', '.join(pad[:10])}{' ...' if len(pad) > 10 else ''}" if pad else "")])
    out.append(table(["Gate", "State", "Reason / margins"], rows))
    jobs = launcher_jobs()
    bad = sorted(n for n, j in jobs.items() if j.get("state") == "failed")
    if bad:
        out.append("\nFailed launcher jobs (state.json): " + "; ".join(f"`{n}`: {short(gate_text(n)[2], 160)}"
                                                                     for n in bad[:12]) + "\n")
    return out


def checks_section():
    out = ["## Checks of the scoring path\n"]
    for name, d, what in (("in-house", "_check_ih", "Astra, MedARC (4B), Ker-VLJEPA-3B"),
                          ("CT-RATE", "_check_ct", "ClinFusion-8B, Reg2RG (authors), AdaRAG-CT (8B); CTFB chance entry and "
                                                   "null input of ClinFusion-8B")):
        r = jl(PM / d / "results.json")
        if not r:
            out.append(f"- {name}: not run yet ({PM / d})")
        elif r.get("ok"):
            out.append(f"- {name}: stored rows of {what} re-scored through this path: {r['compared']:,} values, 0 differ.")
        else:
            out.append(f"- {name}: **CHECK FAILED** ({r.get('differing')} of {r.get('compared')} values differ): "
                       + "; ".join(short(p, 160) for p in (r.get("problems") or [])[:4]) + ". Do not use the paper-metric "
                       "columns until resolved.")
    out.append("\nA passing check shows the scorers and their inputs are the paper's; it does not validate a new arm's "
               "reports (orientation, decoding), only how they are scored.\n")
    return out


def coverage(stem, s):
    """reports and CT-FineBench with / without the studies the arm has no report for (score_ih.fam_coverage)"""
    ps = jl(SC / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_inhouse_ctfb.json")
    cov = (s["paper"] or {}).get("systems", {}).get(f"new_{stem}", {}).get("coverage") or {}
    lab = (s["paper"] or {}).get("systems", {}).get(f"new_{stem}", {}).get("labels") or {}
    sd = s.get("staged") or {}
    row = [f"{cov['reports']:,}" if cov else "--", f"{sd.get('n_padded_missing', '--')}",
           f"{cov['reference']:,}" if cov else "--", f"{lab['n']:,}" if lab.get("n") else "--"]
    if ps and s["csv"]:
        texts = {r["accnr"]: r["generated_report"] or "" for r in csv.DictReader(open(s["csv"], newline="", encoding="utf-8"))}
        per = ps["per_study"]
        q = [k for k in per if per[k]]
        w = [k for k in q if texts.get(k, "").strip()]
        mic = lambda st: 100 * sum(sum(per[k]) for k in st) / max(1, sum(len(per[k]) for k in st))  # noqa: E731
        row += [f"{len(q):,}", f"{mic(q):.1f}", f"{len(w):,}", f"{mic(w):.1f}"]
    else:
        row += ["--"] * 4
    return row


SZ = [("P2", "P 2 mm"), ("R2", "R 2 mm"), ("F2", "F1 2 mm"), ("P20", "P 20%"), ("R20", "R 20%"), ("F20", "F1 20%"),
      ("s_F2", "Strict F1"), ("MAE", "MAE (mm)")]
ATTRS = ["Presence", "Location", "Size", "Number", "Density", "Morphology", "Margin", "Shape", "Distribution", "Severity",
         "Type", "Diagnosis", "Etiology", "Associated", "Other"]
PARTS = [("recovered", "Recovered"), ("stated_but_off", "Stated but off"), ("not_stated", "Not stated"),
         ("confirmed", "Confirmed"), ("contradicted", "Contradicted"), ("no_reference", "No reference size")]


def appendix(D, rows, tag, ctfb_all=None):
    """the appendix values of new rows [(display, results.json system entry, {col: metric}, ctfb per-attribute dict)]:
    chance and gain, linked sizes in full, collapse, CT-FineBench by attribute (app_* tables of cohort `tag`)"""
    out = [f"\n### Chance level and gain (new rows; app_chance_{tag}_labels / _sizes)\n",
           "chance [2.5-97.5 percentile over 100 pairings]; gain [95% CI].\n"]
    cc = ["macro", "crg", "side", "lobe", "seg", "sizeP", "sizeR", "sizeF", "bin"]
    out.append(table(["System", "Macro-F1", "CRG", "Side", "Lobe", "Seg.", "Size P", "Size R", "Size F1", "Nodule bin"],
                     [[n, *[ch(D, m.get(c)) for c in cc]] for n, _, m, _ in rows]))
    out.append(f"\n### Linked sizes in full (new rows; app_sizes_{tag})\n")
    t = []
    for n, r, _, _ in rows:
        L = ((r.get("sizes") or {}).get("lesion")) or {}
        t.append([n, *[f"{L[k]['score']:.1f} [{L[k]['ci'][0]:.1f}, {L[k]['ci'][1]:.1f}]" if k in L else "--" for k, _ in SZ],
                  f"{L['emitted']['score']:,.0f}" if "emitted" in L else "--",
                  f"{L['reference']['score']:,.0f}" if "reference" in L else "--"])
    out.append(table(["System", *[h for _, h in SZ], "Sizes stated", "Reference sizes"], t))
    out.append(f"\n### Template collapse (new rows; app_collapse_{tag})\n")
    t = []
    for n, r, _, _ in rows:
        c = r.get("collapse") or {}
        if "share" not in c:
            t.append([n, *["--"] * 5])
            continue
        rc = (c["a1"].get("rare_common") or {})
        rc = next((v for kk, v in rc.items() if kk.startswith("k")), None)
        f = lambda e: f"{e['v']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]"  # noqa: E731
        g = lambda w: f"{100 * rc[w]:.1f} [{100 * rc[w + '_ci'][0]:.1f}, {100 * rc[w + '_ci'][1]:.1f}]" if rc else "--"  # noqa: E731
        t.append([n, f(c["share"]["unique"]), f(c["share"]["top1"]), g("rare"), g("common"), f"{c['a1']['mean_words']:.1f}"])
    out.append(table(["System", "Distinct reports", "Most frequent report", "Rare-label recall", "Common-label recall",
                      "Mean words"], t))
    out.append(f"\n### CT-FineBench by attribute (new rows; app_ctfb_{tag})\n")
    fa = lambda e: "--" if not e or e.get("point") is None else f"{e['point']:.1f} [{e['ci_lo']:.1f}, {e['ci_hi']:.1f}]"  # noqa: E731
    out.append(table(["System", "All", *ATTRS], [[n, cell(D, m.get("ctfb"), gain=False), *[fa((at or {}).get(x)) for x in ATTRS]]
                                               for n, _, m, at in rows]))
    out += breakdown(rows, tag)
    return out


def breakdown(rows, tag):
    """size breakdown (fam_breakdown, pooled lesion classes, 2 mm; app_size_errors)"""
    out = [f"\n### Where linked sizes go wrong (new rows; app_size_errors, {'CT-RATE' if tag == 'ct' else 'in-house'})\n",
           "Shares of n (%) [95% CI]; recovered = size recall, confirmed = size precision.\n"]
    t = []
    for n, r, _, _ in rows:
        b = ((r.get("breakdown") or {}).get("lesion")) or {}
        sh = b.get("shares") or {}
        f = lambda e: "--" if not e else f"{e['v']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]"  # noqa: E731
        t.append([n, f"{b['n_reference']:,}" if "n_reference" in b else "--", *[f(sh.get(p)) for p, _ in PARTS[:3]],
                  f"{b['n_generated']:,}" if "n_generated" in b else "--", *[f(sh.get(p)) for p, _ in PARTS[3:]]])
    out.append(table(["System", "n reference", *[h for _, h in PARTS[:3]], "n generated", *[h for _, h in PARTS[3:]]], t))
    return out


def new_ih_rows(D):
    new = {}
    for k, a in RG.ARMS.items():
        if a["dataset"] != "inhouse":
            continue
        st = RG.stem(k)
        s = ih_state(st)
        sysr = (s["paper"] or {}).get("systems", {}).get(f"new_{st}")
        if sysr:
            new[st] = (k, a, s, sysr, row_from_paper(D, sysr, D.m_pt(s["ctfb"]["micro"]) if s["ctfb"] else None))
    return new


def inhouse_section(D, K):
    out = ["## In-house cohort (columns of t3_results_ih)\n",
           "value [95% CI] (gain over chance); " + DAG + " no gain over chance; -- not applicable or missing; " + FLAG +
           " flagged (see Gates). Stored rows: the paper's result files (combine_out/paper/data.py), unchanged. New rows: "
           "the same scorers (paper_metrics.py), RATE-87 macro-F1 over 87 findings, CT-FineBench self-gold (no chance "
           "level), BLEU-4 / ROUGE-L only for systems writing German like the references.\n"]
    head = ["System", "", "n (labels)", *HEAD]
    rows = []
    for r in [r for r in D.rows("inhouse", main=True) if r["group"] in K.PUBLISHED]:
        n = (D.A2["inhouse"]["systems"].get(r["key"]) or {}).get("n")
        rows.append([r["name"], "stored", f"{n:,}" if n else "--", *[cell(D, r["m"].get(c)) for c in COLS]])
    new = new_ih_rows(D)
    for k, a in RG.ARMS.items():
        if a["dataset"] != "inhouse":
            continue
        st = RG.stem(k)
        _, flags = arm_block(k)
        nm = f"**{a['display']}**" + (f" {FLAG}" if flags else "")
        if st not in new:
            rows.append([nm, "new", "--", f"missing ({why_missing(k, ih_state(st))})", *[""] * (len(COLS) - 1)])
            continue
        _, _, s, sysr, m = new[st]
        n = (sysr.get("labels") or {}).get("n")
        rows.append([nm, "new" + (" (STALE)" if s["paper_fresh"] is False else ""), f"{n:,}" if n else "--",
                     *[cell(D, m.get(c)) for c in COLS]])
    ctrl = D.control("inhouse")
    rows.append(["Report of another patient", "control", "", *[cell(D, ctrl.get(c), gain=False) for c in COLS]])
    out.append(table(head, rows))
    runs = sorted({s["rate_run"] for _, _, s, _, _ in new.values() if s.get("rate_run")})
    out.append("\nOrientation: " + ORIENT_NOTE + " Labels n: CT-CHAT and NV-Reason-CT ran on 3,001 series (scored on the "
               "studies they have), every other row on the 2,953-volume manifest (new rows: missing volumes padded with an "
               "empty report, so n is always 2,953); location and size use the 2,951 reference studies for every row. "
               "RATE-87 batch size: stored Astra / MedARC / Ker-VLJEPA-3B rows used the default 1,024; new rows: "
               + (", ".join(runs) if runs else "see status") + " (same judge, prompts and sampling).\n")
    if not new:
        return out
    out.append("### Coverage (new rows)\n")
    out.append("Padded = cohort volumes the arm wrote no report for (staged with an empty report). CT-FineBench counts a "
               "study without a report as 0 on every question (as for the stored rows).\n")
    out.append(table(["System", "Reports", "Padded", "Reference studies", "Labelled studies", "CTFB studies", "CTFB",
                      "Studies with a report", "CTFB on those"], [[a["display"], *coverage(st, s)]
                                                                  for st, (_, a, s, _, _) in new.items()]))
    out += appendix(D, [(a["display"], r, m, s["ctfb_attr"]) for st, (_, a, s, r, m) in new.items()], "ih")
    out.append("\n### Mask-derived measurement (records_test_v2; not a t3 column)\n")
    out.append("Stored Astra and MedARC were measured against the pre-fix records, so only Ker-VLJEPA-3B (scored with "
               "records_test_v2) is shown for comparison.\n")
    t = []
    kv = jl(STORED_SC / "inhouse_fix1012_jepa_inhouse/bootstrap/inhouse_measurement_ci.json") or {}
    ms = [("mask_rec", "Mask recall"), ("w2mm", "Within 2 mm"), ("MAE", "MAE (mm)"), ("mP", "mP"), ("mR", "mR"),
          ("mF1", "mF1"), ("fab_pct", "Fabricated %")]
    fm = lambda e, k: f"{e[k]['point']:.1f} [{e[k]['ci_lo']:.1f}, {e[k]['ci_hi']:.1f}]" if e and k in e else "--"  # noqa: E731
    for name, e in [("Ker-VLJEPA-3B (stored)", kv.get("inhouse_ker_vljepa_3b_size224"))] + \
            [(a["display"], s["meas"]) for st, (_, a, s, _, _) in new.items()]:
        t.append([name, *[fm(e, k) for k, _ in ms]])
    out.append(table(["System", *[h for _, h in ms]], t))
    out.append("\n### Localization cross-check (score_loc --only-extra vs the A3 path)\n")
    t = []
    for st, (_, a, s, r, m) in new.items():
        lc = s["loc"] or {}
        dd = [(lv, (m.get(lv) or {}).get("v"), (lc.get(f"aware_{lv}_F") or {}).get("point")) for lv in ("side", "lobe", "seg")]
        t.append([a["display"], *[f"{x:.1f} / {y:.1f}" if x is not None and y is not None else "--" for _, x, y in dd],
                  "yes" if all(x is not None and y is not None and abs(x - y) < 1e-6 for _, x, y in dd) else "NO / missing"])
    out.append(table(["System", "Side (A3 / score_loc)", "Lobe", "Seg.", "Equal"], t))
    return out


def strata_section(D):
    import strata as ST
    out = ["## flip_z-stratified diagnostic (in-house)\n",
           "Side / Lobe: finding-aware location F1 (A3 scorer); Macro-F1: RATE-87 (A2 scorer); each on the studies whose "
           "volume the orientation table flips (flip1) and on the others (flip0); value [95% CI], gap = flip1 - flip0 "
           "[95% CI] (study bootstrap per stratum). " + ST.NOTE + "\n"]
    rows = []
    for st, (k, a, s, r, _) in new_ih_rows(D).items():
        e = r.get("strata") or {}
        rows.append([f"**{a['display']}** (new)", "zfix (corrected)", e if "error" not in e else None])
    stored = jl(WORK / "strata_stored.json")
    if stored:
        for k, e in stored.get("rows", {}).items():
            rows.append([e.get("display", k), e.get("input", "?"), e])          # common.py names carry FT / no-FT
    if not rows:
        out.append("No row has strata yet (stored rows: `python3 scoring/strata.py --stored-only`, job "
                   "scoring.strata_stored; new rows: paper_metrics family 'strata').\n")
        return out
    out.append("\n".join(ST.md_rows(rows)) + "\n")
    if stored:
        out.append(f"\nStored rows: strata_stored.json of {stored.get('time')} (zfix sha256 "
                   f"{str(stored.get('zfix_sha256'))[:12]}; {stored.get('n_flip1')} / {stored.get('n_flip0')} reference "
                   f"studies with flip_z = 1 / 0).\n")
    else:
        out.append("\nStored rows: not computed yet (scoring.strata_stored / strata.py --stored-only).\n")
    return out


def zfix_arms():
    """in-house orientation re-runs: registry arms that replace a stored row (registry.py _ZFIX)"""
    return [(k, a) for k, a in RG.ARMS.items() if a["dataset"] == "inhouse" and a.get("stored_key")]


def delta(D, new, old):
    if not new or not old or not D.ok(new.get("v")) or not D.ok(old.get("v")):
        return "--"
    return f"{new['v'] - old['v']:+.1f}"


def zfix_section(D):
    zf = zfix_arms()
    if not zf:
        return []
    import common as C
    cols = ["macro", "crg", "ctfb", "side", "lobe", "seg", "sizeF"]
    out = ["## Orientation re-runs (zfix phase 1): corrected vs stored in-house rows\n",
           "Each corrected row re-runs the stored row it replaces with the orientation fix and nothing else, except "
           "NV-Reason-CT, which also takes the paper's CT-RATE recipe (thinking on, 2,048 new tokens, Findings + "
           "Impression). Stored: the paper's result files (combine_out/paper/data.py, common.py key in the Replaces "
           "column). Corrected: the same scorers on the new reports (paper_metrics.py). value [95% CI]; " + DAG +
           " no gain over chance; delta = corrected - stored (point estimates). The flip_z-stratified section below "
           "shows the same rows split by whether the orientation table flips the volume.\n"]
    new = new_ih_rows(D)
    rows, pairs = [], []
    for k, a in zf:
        st = RG.stem(k)
        try:
            old = D.row_metrics("inhouse", a["stored_key"])
        except Exception as e:  # noqa: BLE001
            old = {}
            rows.append([a["display"], f"`{a['stored_key']}`", f"stored: unreadable ({type(e).__name__})",
                         *[""] * len(cols)])
        else:
            rows.append([f"**{a['display']}**", f"`{a['stored_key']}`", "stored", *[cell(D, old.get(c), gain=False) for c in cols]])
        if st not in new:
            rows.append(["", "", f"corrected: missing ({why_missing(k, ih_state(st))})", *[""] * len(cols)])
            continue
        m = new[st][4]
        rows.append(["", "", "corrected" + (" (STALE)" if new[st][2]["paper_fresh"] is False else ""),
                     *[cell(D, m.get(c), gain=False) for c in cols]])
        rows.append(["", "", "delta", *[delta(D, m.get(c), old.get(c)) for c in cols]])
        C.INHOUSE_LABEL_FILES[f"new_{st}"] = SC / f"inhouse_missing_{st}/per_scan/inhouse_{st}_rate87.json"
        pairs.append((f"new_{st}", a["stored_key"], f"{a['display']} - stored"))
    out.append(table(["System", "Replaces", "Row", *[HEAD[COLS.index(c)] for c in cols]], rows))
    try:
        pr = paired_ct(pairs, ds="inhouse")
    except Exception as e:  # noqa: BLE001
        pr = [["(paired differences failed)", f"{type(e).__name__}: {short(e, 120)}", "", ""]]
    if pr:
        out.append("\n### Paired differences, in-house RATE-87 labels (corrected - stored on the same bootstrap draws)\n")
        out.append(table(["Pair", "Studies", "Macro-F1", "CRG x100"], pr))
    return out


def paired_ct(pairs, ds="ctrate"):
    """macro-F1 / CRG differences on the same bootstrap draws (paper seed), over the studies both arms have"""
    import common as C
    import run_a2 as A2
    out = []
    for la_, lb_, title in pairs:
        A, B = C.labels(ds, la_), C.labels(ds, lb_)
        if A is None or B is None:
            continue
        pa, pb = {s: i for i, s in enumerate(A[1])}, {s: i for i, s in enumerate(B[1])}
        common = sorted(set(pa) & set(pb))
        ia, ib = [pa[s] for s in common], [pb[s] for s in common]
        ya, yb, yt = A[2][ia], B[2][ib], A[3][ia]
        if not (yt == B[3][ib]).all():
            out.append([title, "reference labels differ", "", ""])
            continue
        idx = C.boot_weights(common)                     # patient level, same draws for both
        ba, bb, sa, sb = A2.boot(ya, yt, idx), A2.boot(yb, yt, idx), A2.score(ya, yt), A2.score(yb, yt)
        cells = []
        for m in ("macro_f1", "crg"):
            lo, hi = C.ci(100 * (ba[m] - bb[m]))
            d = 100 * (sa[m] - sb[m])
            cells.append(f"{100 * sa[m]:.1f} vs {100 * sb[m]:.1f}: {d:+.1f}{'' if lo > 0 or hi < 0 else DAG} [{lo:+.1f}, {hi:+.1f}]")
        out.append([title, f"{len(common):,}", *cells])
    return out


def new_ct_rows(D):
    new = {}
    for k, a in RG.ARMS.items():
        if a["dataset"] != "ctrate":
            continue
        st = RG.stem(k)
        s = ct_state(st)
        sysr = (s["paper"] or {}).get("systems", {}).get(f"new_{st}")
        if sysr:
            new[st] = (k, a, s, sysr, row_from_paper(D, sysr, D.m_pct(s["c3"]) if s["c3"] else None))
    return new


def ctrate_section(D, K):
    import common as C
    out = ["## CT-RATE (columns of t2_results_ct)\n",
           "value [95% CI] (gain over chance); " + DAG + " no gain over chance. Paper rows: the paper's result files. New "
           "rows: the same scorers (paper_metrics.py; CT-FineBench with its chance level from the same derangement as the "
           "paper's C3, judged by the same scorer and judge). Calibration rows check our runners against the authors' "
           "released reports; they are not paper rows.\n"]
    rows, pairs, done_refs = [], [], set()
    new = new_ct_rows(D)
    for k, a in RG.ARMS.items():
        if a["dataset"] != "ctrate":
            continue
        st = RG.stem(k)
        ref, ref_name = REF_CT.get(a["module"], (None, None))
        if ref and ref not in done_refs:
            done_refs.add(ref)
            rows.append([ref_name, "stored", *[cell(D, D.row_metrics("ctrate", ref).get(c)) for c in COLS]])
        C.CT_LABEL_FILES[f"new_{st}"] = SC / f"ci_ctrate_missing_{st}/per_scan/{st}_radbert.json"
        if ref:
            pairs.append((f"new_{st}", ref, f"{a['display']} - {ref_name}"))
        _, flags = arm_block(k)
        nm = f"**{a['display']}**" + (f" {FLAG}" if flags else "")
        if st not in new:
            rows.append([nm, "new", f"missing ({why_missing(k, ct_state(st))})", *[""] * (len(COLS) - 1)])
            continue
        rows.append([nm, "new", *[cell(D, new[st][4].get(c)) for c in COLS]])
    ctrl = D.control("ctrate")
    rows.append(["Report of another patient", "control", *[cell(D, ctrl.get(c), gain=False) for c in COLS]])
    out.append(table(["System", "", *HEAD], rows))
    keys = {RG.stem(k): k for k, a in RG.ARMS.items() if a["dataset"] == "ctrate"}
    if "reg2rg_pvseed" in keys and "reg2rg_pvseed_vistamask" in keys:
        pairs.append(("new_reg2rg_pvseed_vistamask", "new_reg2rg_pvseed", "Reg2RG ours: VISTA-mapped - RadGenome masks (mask swap)"))
    pr = paired_ct(pairs)
    if pr:
        out.append("\n### Paired differences, CT-RATE labels (A - B on the same bootstrap draws)\n")
        out.append(table(["Pair", "Studies", "Macro-F1", "CRG x100"], pr))
    paper = [(a["display"], r, m, s["ctfb_attr"]) for st, (k, a, s, r, m) in new.items() if a.get("paper_row")]
    if paper:
        out.append("\n### Appendix values of the new CT-RATE paper row(s)\n")
        out.append("These replace the stored ClinFusion-8B values in t2_results_ct and in the CT appendix tables "
                   "(app_chance_ct_labels / _sizes, app_sizes_ct, app_collapse_ct, app_ctfb_ct_1/2, app_size_errors); "
                   "Figure 1 (figdata from combine_out/tables_paper.tex) needs the new ClinFusion-8B values as well.\n")
        out += appendix(D, paper, "ct")
    # same-scorer CPU metrics
    out.append("\n### Same-scorer CPU metrics, CT-RATE (score_csv_arms.py + score_loc.py)\n")
    out.append("RadBERT-18 labels, CRG, BLEU-4 / ROUGE-L (ci_lexical, per scan) and localization, all from the same scripts for "
               "new and reference runs (the reference runs' stored score dirs; read only).\n")
    loc_shared = (jl(STORED_SC / "loc/bootstrap/loc_ci.json") or {}).get("ctrate", {})
    t = []
    fm = lambda e, sc=1.0: f"{sc * e['point']:.1f} [{sc * e['ci_lo']:.1f}, {sc * e['ci_hi']:.1f}]" if e else "--"  # noqa: E731

    def cpu_row(name, cls, crg, lex, loc, meas):
        return [name, fm((cls or {}).get("macro_f1"), 100), fm((cls or {}).get("micro_f1"), 100), fm(crg, 100),
                fm((lex or {}).get("bleu_4"), 100), fm((lex or {}).get("rouge_l"), 100),
                fm((loc or {}).get("aware_side_F")), fm((loc or {}).get("aware_lobe_F")), fm((loc or {}).get("aware_seg_F")),
                fm(((meas or {}).get("union") or {}).get("recall"))]
    for key, name, d, lk in CPU_REFS:
        b = STORED_SC / d / "bootstrap"
        g = lambda f: (jl(b / f) or {}).get(key)  # noqa: E731
        if g("classification_ci.json"):
            t.append(cpu_row(name + " (stored)", g("classification_ci.json"), g("crg_ci.json"), g("lexical_ci.json"),
                             loc_shared.get(lk) if lk else None, g("measurement_ci.json")))
    for k, a in RG.ARMS.items():
        if a["dataset"] == "ctrate":
            s = ct_state(RG.stem(k))
            t.append(cpu_row(f"**{a['display']}**", s["cls"], s["crg"], s["lex"], s["loc"], s["meas"]))
    out.append(table(["System", "Macro-F1", "Micro-F1", "CRG x100", "BLEU-4", "ROUGE-L", "Side", "Lobe", "Seg.",
                      "Size recall"], t))
    am = jl(REPO / "runs/external_baselines/ctrate/adaragct_8b/authors_metrics_step_2000.json")
    if am and am.get("overall/bleu_4") is not None:
        out.append(f"\nAdaRAG-CT authors' own evaluation file (authors_metrics_step_2000.json, {am.get('num_samples', '?')} "
                   f"samples, their scorer): BLEU-4 {100 * am['overall/bleu_4']:.1f}, ROUGE-L "
                   f"{100 * am.get('overall/rouge_l', am.get('report_generation/rouge_l', float('nan'))):.1f}.\n")
    return out


# ------------------------------------------------------------------ RESULTS_rows.tex
TEX_HEAD = r"""% RESULTS_rows.tex: written by baselines/inhouse_rerun/scoring/summary.py at {time} from
% paper_metrics/{{ih_,ct_}}<stem>/results.json (+ the CT-FineBench CI / c3.json files); rewritten with RESULTS.md.
% Paste-ready rows in the cell layout of docs/paper_draft/outline_draft/tables/t3_results_ih.tex and t2_results_ct.tex
% (same macros and columns: \cival{{value}}{{lo}}{{hi}}, \gain{{value}}{{gain over chance}}; no Bin column). Those copies
% write \gain also where the gain's CI includes 0 (naacl/tables and main_tables_gain.gcell use \gainnc there, with a
% dagger): such cells are listed in a comment under each row. Nothing is bold: re-decide "best above chance" per column
% after pasting. Missing rows are listed as comments with the reason. Never edit the tables from here automatically.
"""


def doc_cell(MG, m):
    """main_tables_gain.gcell without bold and with \\gain where it writes \\gainnc (the docs copies' layout)"""
    return MG.gcell(m).replace(r"\gainnc{", r"\gain{")


def at_chance_note(D, name, m):
    cols = [h for c, h in zip(TEX_COLS, HEAD) if D.at_chance(m.get(c))]
    return [f"% {name}: no gain over chance (95% CI of the gain includes 0; \\gainnc in naacl/tables) in: {', '.join(cols)}"] \
        if cols else []


def tex_rows(D, K):
    import main_tables_gain as MG
    out = [TEX_HEAD.format(time=time.strftime("%F %T"))]
    out.append("% ---- t3_results_ih.tex, group \"Published systems\". Paper order (config.NAMES): CT-CHAT, MedGemma 1.5 4B, "
               "ClinFusion-8B,\n%      MedARC (4B), Reg2RG, AdaRAG-CT (8B), Ker-VLJEPA-3B. Columns: System, FT, Macro-F1, CRG, "
               "BLEU-4, ROUGE-L, CTFB,\n%      Side, Lobe, Seg., P, R, F1.")
    new = new_ih_rows(D)
    for k, a in RG.ARMS.items():
        if a["dataset"] != "inhouse" or a.get("stored_key"):
            continue
        st = RG.stem(k)
        _, flags = arm_block(k)
        if st not in new:
            out.append(f"% {a['display']}: no row yet ({why_missing(k, ih_state(st))})")
            continue
        m = new[st][4]
        if flags:
            out.append(f"% {a['display']}: FLAGGED: " + "; ".join(short(f, 200) for f in flags))
        out.append(" & ".join([a["display"], "--", *[doc_cell(MG, m.get(c)) for c in TEX_COLS]]) + r" \\")
        out += at_chance_note(D, a["display"], m)
    if zfix_arms():
        out.append("%\n% ---- t3_results_ih.tex, orientation re-runs (zfix phase 1): each row REPLACES the stored row named in "
                   "the comment\n%      above it (same group, same System and FT cells). Same columns as above.")
    for k, a in zfix_arms():
        st = RG.stem(k)
        grp, name, ft = a["paper"]
        out.append(f"% replaces group \"{grp}\", row {name} (FT {ft}); common.py key {a['stored_key']}, stored arm "
                   f"{a['replaces']}")
        _, flags = arm_block(k)
        if st not in new:
            out.append(f"% {a['display']}: no row yet ({why_missing(k, ih_state(st))})")
            continue
        m = new[st][4]
        if flags:
            out.append(f"% {a['display']}: FLAGGED: " + "; ".join(short(f, 200) for f in flags))
        out.append(" & ".join([name, ft, *[doc_cell(MG, m.get(c)) for c in TEX_COLS]]) + r" \\")
        out += at_chance_note(D, name, m)
    out.append("%\n% ---- t2_results_ct.tex: replaces the row ClinFusion-8B (paper row re-run with a seed per volume).\n"
               "%      Columns: System, Macro-F1, CRG, BLEU-4, ROUGE-L, CTFB, Side, Lobe, Seg., P, R, F1.")
    newc = new_ct_rows(D)
    for k, a in RG.ARMS.items():
        if a["dataset"] != "ctrate" or not a.get("paper_row"):
            continue
        st = RG.stem(k)
        name = K.NAMES.get(REF_CT.get(a["module"], (st,))[0], a["display"])
        if st not in newc:
            out.append(f"% {name}: no row yet ({why_missing(k, ct_state(st))})")
            continue
        out.append(" & ".join([name, *[doc_cell(MG, newc[st][4].get(c)) for c in TEX_COLS]]) + r" \\")
        out += at_chance_note(D, name, newc[st][4])
    out.append("%\n% ---- registration (evaluation/story_checks/common.py and combine_out/paper/config.py), then re-run "
               "A2/A3/B1/C3,\n%      spread.py and size_breakdown.py for the FULL registry (never a subset). Register a row "
               "only once it\n%      has results (main_tables_gain leaves registered systems without results out).")
    ih_all = [(k, a, RG.stem(k)) for k, a in RG.ARMS.items() if a["dataset"] == "inhouse" and not a.get("stored_key")]
    later = lambda st: "" if st in new else "   # not scored yet"  # noqa: E731
    out.append("% common.py INHOUSE_SYSTEMS: insert after (\"inhouse_ct_chat\", \"CT-CHAT\", \"baseline\"):")
    for k, a, st in ih_all:
        out.append(f'%     ("inhouse_{st}", "{a["display"]}", "baseline"),{later(st)}')
    out.append("% common.py FIXED_INHOUSE.update({   # reports rate_de/arms/<stem>.csv (staged, padded), labels / CTFB in "
               "ci/scores/inhouse_missing_<stem>")
    for k, a, st in ih_all:
        out.append(f'%     "inhouse_{st}": ("{st}", "inhouse_missing_{st}"),{later(st)}')
    out.append("% })")
    nm = {a["module"]: f'"inhouse_{st}": "{a["display"]}"' for k, a, st in ih_all}
    out.append("% config.py NAMES (row order = CT-RATE order): " + ", ".join(nm[m] for m in ("medgemma", "clinfusion") if m in nm)
               + ' after "inhouse_merlin"; ' + ", ".join(nm[m] for m in ("reg2rg", "adaragct") if m in nm) + ' after "inhouse_medarc"')
    if zfix_arms():
        out.append("% orientation re-runs: re-point the EXISTING keys at the corrected runs instead of adding systems, e.g.")
        out.append("% common.py FIXED_INHOUSE.update({   # reports rate_de/arms/<stem>.csv, labels / CTFB in ci/scores/inhouse_missing_<stem>")
        for k, a in zfix_arms():
            st = RG.stem(k)
            out.append(f'%     "{a["stored_key"]}": ("{st}", "inhouse_missing_{st}"),{later(st)}')
        out.append("% })  and remove those keys from IMGFIX (INHOUSE_LABEL_FILES applies IMGFIX after FIXED_INHOUSE). Check every other "
                   "place\n%     that reads a stored key's outputs (CT-FineBench, location loc_inhouse_missing_<stem>, sizes, "
                   "lexical) before re-running the full registry.")
    for k, a in RG.ARMS.items():
        if a["dataset"] != "ctrate" or not a.get("paper_row"):
            continue
        st, ref = RG.stem(k), REF_CT.get(a["module"], (None,))[0]
        out.append(f'% common.py: FIXED_CT["{ref}"] = "{st}"; FIXED_CT_SCORES["{ref}"] = "ctrate_missing_{st}"   (labels: '
                   f"ci/scores/ci_ctrate_missing_{st}/per_scan/{st}_radbert.json){'' if st in newc else '   # not scored yet'}")
        out.append(f'% common.py, after FIXED_CTFB is built: FIXED_CTFB["{ref}"] = (EB_RUNS / "ci/ctfb_missing_{st}/bootstrap", '
                   f'"{st}")')
        out.append(f"% C3_ctfb_null: the stored {ref} entry is the seed-42 run; use ci/ctfb_missing_{st}/c3.json (same "
                   f"derangement, control and scorer)\n%     or re-run run_c3.py with inputs/{st}__null.csv.")
        out.append(f"% Figure 1 (figdata from combine_out/tables_paper.tex) and the CT appendix tables need the new {ref} values.")
    return "\n".join(out) + "\n"


def build():
    out = ["# In-house runs of the missing external baselines: results\n",
           f"Generated {time.strftime('%F %T')} by `baselines/inhouse_rerun/scoring/summary.py` from the result "
           "files (aggregates only). Rewritten whenever a scoring stage ends. Paste-ready table rows: RESULTS_rows.tex.\n"]
    for sec in (status_section, gates_section, checks_section):
        try:
            out += sec()
        except Exception as e:     # one broken record must not hide the rest
            import traceback
            out.append(f"\n({sec.__name__} failed: {type(e).__name__}: {short(e, 200)})\n")
            traceback.print_exc()
    try:
        K, D = import_paper()
    except Exception as e:     # the stored-row reader failing must not hide the status
        out.append(f"\n(stored paper results unreadable: {type(e).__name__}: {e})\n")
        return "\n".join(out), None
    for sec in (inhouse_section, lambda D, K: zfix_section(D), lambda D, K: strata_section(D), ctrate_section):
        try:
            out += sec(D, K)
        except Exception as e:
            import traceback
            out.append(f"\n({getattr(sec, '__name__', 'section')} failed: {type(e).__name__}: {short(e, 200)})\n")
            traceback.print_exc()
    try:
        rows = tex_rows(D, K)
    except Exception as e:
        import traceback
        traceback.print_exc()
        rows = TEX_HEAD.format(time=time.strftime("%F %T")) + f"% failed: {type(e).__name__}: {short(e, 200)}\n"
    return "\n".join(out), rows


def atomic(path, txt):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(txt)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("SCORING_RESULTS", str(WORK / "RESULTS.md")))
    ap.add_argument("--rows", default=None, help="default: RESULTS_rows.tex next to --out")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    txt, rows = build()
    atomic(a.out, txt)
    if rows is not None:
        atomic(a.rows or Path(a.out).with_name("RESULTS_rows.tex"), rows)
    if not a.quiet:
        print(txt)
    print(f"[summary] wrote {a.out}" + ("" if rows is None else f" and {a.rows or Path(a.out).with_name('RESULTS_rows.tex')}"),
          file=sys.stderr)


if __name__ == "__main__":
    main()
