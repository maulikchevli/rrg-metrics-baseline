"""Every number the paper tables use, read from the result files (never typed in), plus the check against tables.tex.

Per metric a dict {v, lo, hi[, s, slo, shi, null]} on the 0-100 scale (CRG x100): score, its 95% study-bootstrap CI,
and where a per-system null exists the chance-corrected share s = 100*(score-null)/(max-null) with its CI.
  macro-F1, CRG          A2  story_checks/A2_label_floors/a2_label_floors.json (control: another study's reference)
  side / lobe / segment  A3  story_checks/A3_system_floors/a3_loc.json; control = chance row of loc_ci.json
  linked sizes, bins     B1  story_checks/B1_linked_sizes/b1_linked_sizes.json (pooled lesion classes, 2 mm / 20%)
  CT-FineBench           the CI files behind the lead tables (ci/ctfb, the original bootstrap, symbolic_ofix, imaging_ofix)
  reported row           REPORTED in runs/external_baselines/ci/patch_tables.py (read with ast)
"""
from __future__ import annotations

import ast
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import config as K

C = K.C
SC = C.OUT
TABLES = K.REPO / "combine_out/tables.tex"
SRC_BOOT = C.SRC_CI / "bootstrap"
EB = K.REPO / "runs/external_baselines/ci"
METRICS = ["macro", "crg", "side", "lobe", "seg", "sizeP", "sizeR", "sizeF", "bin", "ctfb"]   # column order of the C2 frames


def _j(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


A2, A3, B1 = (_j(SC / p) for p in ("A2_label_floors/a2_label_floors.json", "A3_system_floors/a3_loc.json",
                                   "B1_linked_sizes/b1_linked_sizes.json"))
LOCCI = _j(C.SCORES / "loc/bootstrap/loc_ci.json")
A6, A6I = _j(SC / "A6_paired/a6_paired.json"), _j(SC / "A6_paired/a6_paired_inhouse.json")
SPREAD = _j(K.HERE / "data/spread.json")          # spread.py: BLEU-4 / ROUGE-L, collapse and training-size CIs
B2, C1, A1 = _j(SC / "B2_injected/b2_injected.json"), _j(SC / "C1_template_noclf/c1_template_noclf.json"), \
    _j(SC / "A1_collapse/a1_collapse.json")


def ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def m_frac(e: dict | None) -> dict | None:
    """A2 entry (fractions) -> paper scale."""
    if not e:
        return None
    d = {"v": 100 * e["score"], "lo": 100 * e["score_ci"][0], "hi": 100 * e["score_ci"][1]}
    if "net_norm" in e:
        d.update(s=100 * e["net_norm"], slo=100 * e["net_norm_ci"][0], shi=100 * e["net_norm_ci"][1], null=100 * e["null"])
        if "null_range" in e:
            d.update(nlo=100 * e["null_range"][0], nhi=100 * e["null_range"][1])
    return d


def m_pct(e: dict | None) -> dict | None:
    """A3 / B1 entry (already in %)."""
    if not e:
        return None
    lo, hi = e.get("score_ci", e.get("ci", [None, None]))
    d = {"v": e["score"], "lo": lo, "hi": hi}
    if "net_norm" in e:
        d.update(s=e["net_norm"], slo=e["net_norm_ci"][0], shi=e["net_norm_ci"][1], null=e["null"])
        if "null_range" in e:
            d.update(nlo=e["null_range"][0], nhi=e["null_range"][1])
    return d


def m_pt(e: dict | None) -> dict | None:
    """{point, ci_lo, ci_hi} entry (loc_ci, CT-FineBench)."""
    return {"v": e["point"], "lo": e["ci_lo"], "hi": e["ci_hi"]} if e and ok(e.get("point")) else None


def at_chance(m: dict | None) -> bool:
    """chance-corrected share's CI includes 0 or lies below it"""
    return bool(m) and "slo" in m and m["slo"] <= 0


# ------------------------------------------------------------------ CT-FineBench
def _ctfb_files(ds: str, key: str, attr: bool):
    sfx = "perattr_ci.json" if attr else "ci.json"
    if ds == "ctrate":
        if key in C.FIXED_CTFB:                       # 2026-10-12 re-runs (common.FIXED_CT)
            d, k = C.FIXED_CTFB[key]
            yield d / f"ctfb_{sfx}", k
            return
        yield C.OFIX / "ctfb" / key / "bootstrap" / f"ctfb_{sfx}", key
        yield EB / "ctfb/bootstrap" / f"ctfb_{sfx}", key
        yield SRC_BOOT / f"ctfb_{sfx}", key
    else:
        if key in C.FIXED_INHOUSE:                        # in-house Ker-VLJEPA-3B (score_inhouse_arms.py)
            a, d = C.FIXED_INHOUSE[key]
            yield EB / f"scores/{d}/bootstrap" / f"inhouse_ctfb_{sfx}", f"inhouse_{a}"
            return
        if C.USE_IMGFIX and key in C.IMGFIX:
            v = C.IMGFIX[key]
            yield C.IMGFIX_CI / v / "bootstrap" / f"inhouse_ctfb_{sfx}", f"inhouse_{v}"
            return
        yield C.OFIX / "ci_inhouse" / key / "bootstrap" / f"inhouse_ctfb_{sfx}", f"inhouse_{key}"
        yield EB / "scores/inhouse_baselines/bootstrap" / f"inhouse_ctfb_{sfx}", key
        yield SRC_BOOT / f"inhouse_ctfb_{sfx}", key


C3 = _j(SC / "C3_ctfb_null/c3_ctfb_null.json")     # CT-RATE CT-FineBench with its per-system null (C3)


@lru_cache(None)
def ctfb(ds: str, key: str, attr: bool = False) -> dict | None:
    """micro CT-FineBench (in-house: self-gold micro) or {attribute: metric}; first source that has the system."""
    if not attr and key in C3.get(ds, {}).get("systems", {}):
        return m_pct(C3[ds]["systems"][key])
    for p, k in _ctfb_files(ds, key, attr):
        e = _j(p).get(k)
        if e:
            if attr:
                return {a: m_pt(x) for a, x in e.items() if isinstance(x, dict) and m_pt(x)}
            return m_pt(e.get("micro"))
    return None


# ------------------------------------------------------------------ rows
def row_metrics(ds: str, key: str) -> dict:
    a2, a3 = A2[ds]["systems"].get(key, {}), A3[ds].get(key, {})
    b1 = B1[ds]["systems"].get(key, {})
    L, N = b1.get("lesion", {}), b1.get("NOD", {})
    return {"macro": m_frac(a2.get("macro_f1")), "crg": m_frac(a2.get("crg")), "side": m_pct(a3.get("side")),
            "lobe": m_pct(a3.get("lobe")), "seg": m_pct(a3.get("seg")), "sizeP": m_pct(L.get("P2")),
            "sizeR": m_pct(L.get("R2")), "sizeF": m_pct(L.get("F2")), "bin": m_pct(N.get("bin")),
            "ctfb": ctfb(ds, key), **lexical(ds, key)}


def lexical(ds: str, key: str | None) -> dict:
    """BLEU-4 / ROUGE-L (spread.py); absent where the output language differs from the references'"""
    L = SPREAD.get("lexical", {}).get(ds, {})
    e = L.get("control", {}) if key is None else L.get("systems", {}).get(key, {})
    return {"bleu": e.get("bleu"), "rouge": e.get("rouge")}


def same_language(ds: str) -> list[str]:
    """keys of the systems whose reports are in the references' language"""
    return [k for k, e in SPREAD.get("lexical", {}).get(ds, {}).get("systems", {}).items() if "bleu" in e]


def control(ds: str) -> dict:
    cl, ch, cs = A2[ds]["control"], LOCCI[ds]["chance"], B1[ds]["control"]
    return {"macro": m_frac(cl["macro_f1"]), "crg": m_frac(cl["crg"]), "side": m_pt(ch["aware_side_F"]),
            "lobe": m_pt(ch["aware_lobe_F"]), "seg": m_pt(ch["aware_seg_F"]), "sizeP": m_pct(cs["lesion"].get("P2")),
            "sizeR": m_pct(cs["lesion"].get("R2")), "sizeF": m_pct(cs["lesion"].get("F2")),
            "bin": m_pct(cs["NOD"].get("bin")), "ctfb": m_pct(C3.get(ds, {}).get("control")), **lexical(ds, None)}


def rows(ds: str, main: bool = True) -> list[dict]:
    return [dict(r, m=row_metrics(ds, r["key"])) for r in K.systems(ds, main)]


def n_studies(ds: str) -> dict:
    return {"labels": A2[ds]["control"]["n"], "loc": LOCCI[ds]["chance"]["n_studies"]}


def _clean(cell: str) -> str:
    s = re.sub(r"\\(?:textcolor|rowcolor)\{[^}]*\}", "", cell).replace(r"\,", "").replace(r"\ ", " ")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    return " ".join(re.sub(r"[{}$]", "", s).split())


@lru_cache(None)
def reported() -> dict:
    """{system key: {metric: dict}} for the '(reported)' rows of patch_tables.REPORTED (CT-RATE)."""
    src = (EB / "patch_tables.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "REPORTED" for t in node.targets):
            out = {}
            by_disp = {d: k for k, d, _ in C.CT_SYSTEMS}
            for label, cells in ast.literal_eval(node.value).items():
                key = by_disp.get(_clean(label).removesuffix(" (reported)"))
                if key:
                    m = {}
                    if "mac-F1" in cells:
                        m["macro"] = {"v": float(cells["mac-F1"])}
                    if "CRG" in cells:
                        m["crg"] = {"v": 100 * float(cells["CRG"])}
                    out[key] = m
            # Ker-VLJEPA-3B model card (official RadBERT, 18 classes, all 2,984 validation volumes): macro-F1 .429
            out["ker_vljepa_3b"] = {"macro": {"v": 42.9}}
            return out
    return {}


def b1_full(ds: str, key: str | None) -> dict:
    """pooled-lesion P/R/F1 at 2 mm and 20%, strict F1 at 2 mm, MAE, emitted / reference counts (key None = control)"""
    L = (B1[ds]["control"] if key is None else B1[ds]["systems"].get(key, {})).get("lesion", {})
    out = {k: m_pct(L.get(k)) for k in ("P2", "R2", "F2", "P20", "R20", "F20", "s_F2", "s_F20")}
    out["MAE"] = {"v": L["MAE"]["score"], "lo": L["MAE"]["ci"][0], "hi": L["MAE"]["ci"][1]} if "MAE" in L else None
    out["emitted"], out["reference"] = (L.get(k, {}).get("score") for k in ("emitted", "reference"))
    return out


# ------------------------------------------------------------------ check against tables.tex (report, never fix)
def _frame_rows(title: str) -> dict[str, list[list[float]]]:
    tex = TABLES.read_text()
    i = tex.find(title)
    if i < 0:
        return {}
    body = tex[tex.index(r"\midrule", i): tex.index(r"\end{tabular}", i)]
    out = {}
    for ln in body.splitlines():
        if "&" not in ln or r"\multicolumn" in ln:
            continue
        cells = [c.strip() for c in re.sub(r"\\\\\s*$", "", ln.strip()).split(" & ")]
        lab = re.sub(r"\s*\^c$", "", _clean(cells[0]).replace("\\_", "_"))
        out[lab] = [[float(x) for x in re.findall(r"[-+]?\d+\.\d+", c.replace("\\tiny", " "))] for c in cells[1:]]
    return out


def check_t2() -> list[str]:
    """T2 cells against the C2 frames of tables.tex (score at the deck's precision, and its NET%)."""
    msgs = []
    titles = {"ctrate": "C2 --- unified table with per-system floors, CT-RATE",
              "inhouse": "C2 --- unified table with per-system floors, in-house"}
    for ds, t in titles.items():
        deck = _frame_rows(t)
        if not deck:
            msgs.append(f"{ds}: C2 frame not found in tables.tex")
            continue
        for r in rows(ds, main=False):
            lab = C.display(ds, r["key"])
            if lab not in deck:
                msgs.append(f"{ds} {r['name']}: no row '{lab}' in the C2 frame")
                continue
            for col, cell in zip(METRICS, deck[lab]):
                m = r["m"].get(col)
                if not cell or not m:
                    if bool(cell) != bool(m):
                        msgs.append(f"{ds} {r['name']} {col}: deck {cell or '-'} vs result file {m and round(m['v'], 1)}")
                    continue
                nd = 3 if col == "crg" else 1
                ours = round(m["v"] / 100, 3) if col == "crg" else round(m["v"], 1)
                if abs(ours - cell[0]) > 10 ** -nd / 2 + 1e-9:
                    msgs.append(f"{ds} {r['name']} {col}: deck {cell[0]} vs result file {ours}")
                if len(cell) > 1 and "s" in m and abs(round(m["s"], 1) - cell[1]) > 0.051:
                    msgs.append(f"{ds} {r['name']} {col} share: deck {cell[1]} vs result file {m['s']:.1f}")
        ctl, row = control(ds), deck.get("control row: another study's reference", [])
        for col, cell in zip(METRICS, row):
            m = ctl.get(col)
            if cell and m:
                ours = round(m["v"] / 100, 3) if col == "crg" else round(m["v"], 1)
                if abs(ours - cell[0]) > (5e-4 if col == "crg" else 0.05) + 1e-9:
                    msgs.append(f"{ds} control {col}: deck {cell[0]} vs result file {ours}")
    return msgs


def check_t1(edits: list[str], cols: list[tuple[str, str]]) -> list[str]:
    """T1 means against the B2 frame (deck column header -> B2 metric)."""
    deck = _frame_rows("B2 --- injected errors")
    msgs = []
    head = ["label F1", "CRG", "BLEU-4", "ROUGE-L", "RG-F1", "side F1", "lobe F1", "seg F1", "size R@2", "size P@2", "size F1@2"]
    deck = {k.split(" ")[0]: v for k, v in deck.items()}
    for e in edits:
        d = B2["edits"][e]["delta"]
        if e not in deck:
            msgs.append(f"T1 {e}: no row in the B2 frame")
            continue
        for metric, h in cols:
            cell = deck[e][head.index(h)]
            if not cell or metric not in d:
                continue
            nd = 3 if metric == "CRG" else 1
            if abs(round(d[metric]["mean"], nd) - cell[0]) > 10 ** -nd / 2 + 1e-9:
                msgs.append(f"T1 {e} {metric}: deck {cell[0]} vs result file {d[metric]['mean']:.{nd}f}")
    return msgs


def check_ft() -> list[str]:
    """config.FT_INHOUSE against the FT column of the deck's in-house lead table"""
    tex = TABLES.read_text()
    i = tex.index(r"in-house (internal German cohort")
    body = tex[tex.index(r"\midrule", i): tex.index(r"\end{tabular}", i)]
    alias = {"Lesion (MedARC v3)": "Lesion v3 (MedARC)", "lora (CT-RATE transfer) EN out": "lora (CT-RATE transfer, EN out)"}
    deck = {}
    for ln in body.splitlines():
        cells = [c.strip() for c in ln.split(" & ")]
        if len(cells) < 3 or r"\multicolumn" in ln or "ceiling" in ln:
            continue
        lab = _clean(cells[0]).replace(" pre-fix", "")
        lab = alias.get(lab, lab)
        ft = cells[1].replace("--", "-").replace("-", "--")
        if ft in ("no", "yes") and lab in {d.rsplit(" ", 1)[0] for _, d, g in C.INHOUSE_SYSTEMS if g == "image"}:
            lab = f"{lab} {'FT' if ft == 'yes' else 'no-FT'}"
        deck[lab] = ft
    msgs = []
    for r in K.systems("inhouse", main=False):
        d = deck.get(C.display("inhouse", r["key"]))
        if d is None:
            msgs.append(f"FT: no deck row for {C.display('inhouse', r['key'])}")
        elif d != r["ft"]:
            msgs.append(f"FT {r['name']}: deck {d} vs config {r['ft']}")
    return msgs


def check_lexical() -> list[str]:
    """CT-RATE BLEU-4 / ROUGE-L against the deck's lexical CI files. Expected differences: the deck averages over all
    3,039 scans (the paper: one report per study, as every other column) and its BLEU-4 is the repository function."""
    files = [C.OFIX / "ci/{k}/bootstrap/lexical_ci.json", SRC_BOOT / "lexical_ci.json"] + \
        sorted(str(p) for p in (C.SCORES).glob("*/bootstrap/lexical_ci.json"))
    msgs = []
    for r in K.systems("ctrate", main=False):
        e = next((_j(Path(str(f).format(k=r["key"]))).get(r["key"]) for f in files
                  if _j(Path(str(f).format(k=r["key"]))).get(r["key"])), None)
        ours = lexical("ctrate", r["key"])
        if not e or not ours["rouge"]:
            msgs.append(f"lexical {r['name']}: no deck value")
            continue
        for m, k in (("bleu", "bleu_4"), ("rouge", "rouge_l")):
            if abs(round(100 * e[k]["point"], 1) - round(ours[m]["v"], 1)) > 0.05:
                msgs.append(f"{r['name']} {m}: deck {100 * e[k]['point']:.1f} vs paper {ours[m]['v']:.1f}")
    return msgs
