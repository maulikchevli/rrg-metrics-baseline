"""A4 (worksheet contents) + A5 (why the template localizes at chance; why the in-house prompt arm names few lobes).

    python3 run_a4_a5.py      (CPU, ~1 min)

Worksheet "located item" = an item with a laterality and/or a lobe code (nodule: side + lobe, pleural effusion: side).
Expected extractor tuples of a located item: nodule/mass -> (NOD, side, R|L) and (NOD, lobe, code); pleural effusion ->
(PLEFF, side, R|L). Rendering fidelity = share of the located items the template renders (reportable) whose expected
tuples the unchanged extractor reads from the template report. Agreement = share of located items whose tuple appears
in the reference report's tuples (precision-like) and share of reference tuples of that class covered (recall-like).
"""
import csv
import glob
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from loc_extract import extract  # noqa: E402

WS = {"ctrate_template": C.OFIX / "ctrate/records_val",           # worksheets the template was rendered from
      "ctrate": C.OFIX / "ctrate/records_val_fixed",              # prompt / LoRA worksheets
      "inhouse": C.OFIX / "inhouse/records_test_fixed"}
CLS = {"nodule": "NOD", "mass": "NOD", "pleural_effusion": "PLEFF"}
A4 = C.OUT / "A4_worksheet"


def load_ws(d):
    out = {}
    for f in glob.glob(str(d / "*.json")):
        r = json.loads(Path(f).read_text())
        out[C.study_key(Path(f).stem)] = r
    return out


def located(r, reportable_only):
    """-> list of (item, expected tuple set)"""
    out = []
    for it in r["items"]:
        c = CLS.get(it["finding_type"])
        if c is None or (reportable_only and not it.get("reportable")):
            continue
        side = {"right": "R", "left": "L"}.get(it.get("laterality") or "")
        lobe = it.get("location") if (it.get("location") or "") in ("RUL", "RML", "RLL", "LUL", "LLL") else None
        exp = set()
        if side:
            exp.add((c, "side", side))
        if lobe and c == "NOD":
            exp.add((c, "lobe", lobe))
        if exp:
            out.append((it, exp))
    return out


# ------------------------------------------------------------------ A4
def a4():
    res = {}
    for name in ("ctrate", "inhouse"):
        W = load_ws(WS[name])
        n = len(W)
        per = defaultdict(lambda: Counter())
        fields = Counter()
        for r in W.values():
            for it in r["items"]:
                t = it["finding_type"]
                per[t]["items"] += 1
                per[t]["reportable"] += bool(it.get("reportable"))
                has_side = bool(it.get("laterality")); has_lobe = (it.get("location") or "") in ("RUL", "RML", "RLL", "LUL", "LLL")
                per[t]["with_side"] += has_side; per[t]["with_lobe"] += has_lobe
                per[t]["reportable_located"] += bool(it.get("reportable")) and (has_side or has_lobe)
                for k in ("laterality", "location", "third", "peripheral_central"):
                    if it.get(k) is not None:
                        fields[(t, k, str(it.get(k)))] += 1
            for sec, v in r.get("sections_present", {}).items():
                per["classifier: " + ("ext (radchest)" if v.get("ext") else "label")]["probes"] += 1
        seg = sum(1 for r in W.values() for it in r["items"] for k, v in it.items()
                  if isinstance(v, str) and re.search(r"segment|S\d|apical|basal", v, re.I))
        res[name] = {"n_worksheets": n, "per_class": {t: dict(c) for t, c in per.items()},
                     "per_class_mean_per_worksheet": {t: {k: v / n for k, v in c.items()} for t, c in per.items()},
                     "location_field_values": {f"{t}.{k}={v}": c for (t, k, v), c in fields.most_common()},
                     "segment_like_strings_in_items": seg,
                     "classifier_labels": list(next(iter(W.values()))["findings_classifier"].keys())}
    A4.mkdir(exist_ok=True)
    (A4 / "a4_worksheet.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ A5
def fmt_tuples(ex, levels=("side", "lobe", "seg")):
    return "; ".join(f"{c}/{lv}/{code}" for c, lv, code in sorted(ex.tuples, key=lambda x: (x[1], x[0], x[2]))
                     if lv in levels) or "(none)"


def fmt_items(locs):
    return "; ".join(f"{it['finding_type']} {it.get('laterality') or '-'} {it.get('location') or '-'}"
                     f" {it.get('size_mm') or ''}mm{'' if it.get('reportable') else ' (not reportable)'}"
                     for it, _ in locs) or "(none)"


def side_by_side(path, title, keys, ref, gen, W, gen_name):
    lines = [f"# {title}", "", f"{len(keys)} random studies (seed {C.SEED}). Tuples = (finding class / level / code) read "
             "by the unchanged loc extractor. Worksheet items: all located items (side and/or lobe).", ""]
    for s in keys:
        gr, gg = extract(ref.get(s, "")), extract(gen.get(s, ""))
        lines += [f"## {s}", "", "**Reference**", "", "> " + (ref.get(s, "") or "").replace("\n", " ")[:2500], "",
                  f"*tuples:* {fmt_tuples(gr)}", "", f"**{gen_name}**", "",
                  "> " + (gen.get(s, "") or "").replace("\n", " ")[:2500], "", f"*tuples:* {fmt_tuples(gg)}", "",
                  f"**Worksheet located items:** {fmt_items(located(W[s], False)) if s in W else '(no worksheet)'}", ""]
    path.write_text("\n".join(lines))


def a5():
    rng = random.Random(C.SEED)
    res = {}
    # ---- CT-RATE template
    ref, sy = C.reports("ctrate")
    tmpl = sy["sym_raw_ofix"]
    W = load_ws(WS["ctrate_template"])
    keys = sorted(ref)
    gold = {s: extract(ref[s]) for s in keys}
    gt = {s: extract(tmpl.get(s, "")) for s in keys}
    fid = Counter(); agree = Counter(); cover = Counter()
    for s in keys:
        for it, exp in located(W[s], True):
            c = CLS[it["finding_type"]]
            for t in exp:
                lv = t[1]
                fid[(c, lv, "n")] += 1; fid[(c, lv, "hit")] += t in gt[s].tuples
        for it, exp in located(W[s], True):
            c = CLS[it["finding_type"]]
            for t in exp:
                agree[(c, t[1], "n")] += 1; agree[(c, t[1], "hit")] += t in gold[s].tuples
        ws_t = set().union(*[e for _, e in located(W[s], True)]) if located(W[s], True) else set()
        for t in gold[s].tuples:
            if t[0] in ("NOD", "PLEFF") and t[1] in ("side", "lobe"):
                cover[(t[0], t[1], "n")] += 1; cover[(t[0], t[1], "hit")] += t in ws_t
    pct = lambda c, k: {f"{a}/{b}": {"n": c[(a, b, 'n')], "pct": 100 * c[(a, b, 'hit')] / c[(a, b, 'n')] if c[(a, b, 'n')] else None}  # noqa: E731
                        for a, b, _ in sorted({x for x in c if x[2] == "n"})}
    # which reference lobe tuples could the template ever produce? (classes it renders with a lobe: NOD only)
    ref_lobe = Counter(t[0] for s in keys for t in gold[s].tuples if t[1] == "lobe")
    gen_lobe = Counter(t[0] for s in keys for t in gt[s].tuples if t[1] == "lobe")
    res["ctrate_template"] = {
        "rendering_fidelity_reportable_items": pct(fid, None), "worksheet_vs_reference_agreement": pct(agree, None),
        "reference_tuples_covered_by_worksheet": pct(cover, None),
        "reference_lobe_tuples_by_class": dict(ref_lobe), "template_lobe_tuples_by_class": dict(gen_lobe),
        "share_reference_lobe_tuples_in_classes_template_localizes":
            100 * sum(v for k, v in ref_lobe.items() if k in gen_lobe) / sum(ref_lobe.values())}
    sample = rng.sample(keys, 30)
    side_by_side(HERE / "side_by_side_ctrate_template.md", "CT-RATE: reference vs template (sym_raw_ofix)",
                 sample, ref, tmpl, W, "Template report")
    # ---- in-house prompt arm
    ref_m, sy_m = C.reports("inhouse")
    pr = sy_m["symbolic_prompt_fixed_s_ofix"]
    Wm = load_ws(WS["inhouse"])
    km = sorted(ref_m)
    gp = {s: extract(pr.get(s, "")) for s in km}
    lobe_named = 100 * np.mean([any(t[1] == "lobe" for t in gp[s].tuples) for s in km])
    # crude language / lobe-word diagnostics on the raw text
    de = re.compile(r"\b(?:der|die|das|und|nicht|kein\w*|mit|ohne)\b", re.I)
    en = re.compile(r"\b(?:the|and|is|are|no|with|without|of)\b", re.I)
    lobeword = re.compile(r"lappen|lobe|\b(?:RUL|RML|RLL|LUL|LLL|OL|ML|UL)\b|lingula", re.I)
    abbr = re.compile(r"\b(?:RUL|RML|RLL|LUL|LLL)\b")
    lang = Counter("de" if len(de.findall(pr.get(s, ""))) > len(en.findall(pr.get(s, ""))) else "en" for s in km)
    ws_nod_lobe = 100 * np.mean([any(it["finding_type"] == "nodule" and it.get("reportable") and it.get("location") in
                                     ("RUL", "RML", "RLL", "LUL", "LLL") for it in Wm[s]["items"]) for s in km if s in Wm])
    res["inhouse_prompt"] = {
        "pct_reports_with_lobe_tuple": lobe_named,
        "pct_reports_with_any_lobe_word": 100 * np.mean([bool(lobeword.search(pr.get(s, ""))) for s in km]),
        "pct_reports_with_lobe_abbrev": 100 * np.mean([bool(abbr.search(pr.get(s, ""))) for s in km]),
        "pct_worksheets_with_reportable_lobed_nodule": ws_nod_lobe,
        "language_majority": dict(lang),
        "ctrate_prompt_pct_reports_with_lobe_tuple": 100 * np.mean(
            [any(t[1] == "lobe" for t in extract(sy["sym_prompt_2b_ofix"].get(s, "")).tuples) for s in keys]),
        "ctrate_template_pct_with_lobe_tuple": 100 * np.mean([any(t[1] == "lobe" for t in gt[s].tuples) for s in keys]),
        "ctrate_worksheets_with_reportable_lobed_nodule": 100 * np.mean(
            [any(it["finding_type"] == "nodule" and it.get("reportable") and it.get("location") in
                 ("RUL", "RML", "RLL", "LUL", "LLL") for it in W[s]["items"]) for s in keys])}
    side_by_side(HERE / "side_by_side_inhouse_prompt.md", "In-house: reference vs prompt arm (symbolic_prompt_fixed_s_ofix)",
                 rng.sample(km, 30), ref_m, pr, Wm, "Prompt report")
    # agreement of worksheet nodules with the reference, in studies whose reference localizes a nodule at that level
    n = {"lobe": [0, 0], "side": [0, 0]}
    for s in keys:
        for lv in ("lobe", "side"):
            if not any(t[0] == "NOD" and t[1] == lv for t in gold[s].tuples):
                continue
            for it, exp in located(W[s], True):
                for t in exp:
                    if t[0] == "NOD" and t[1] == lv:
                        n[lv][0] += 1; n[lv][1] += t in gold[s].tuples
    res["ctrate_template"]["agreement_given_reference_localizes_a_nodule"] = {
        lv: {"n": v[0], "pct": 100 * v[1] / v[0]} for lv, v in n.items()}
    # how the in-house prompt arm writes lobes (split German forms vs compounds)
    split = re.compile(r"\b(?:ober|mittl|mittel|unter)\w*\s+(?:lobe|lobus|lappen)\w*", re.I)
    comp = re.compile(r"(?:ober|mittel|unter)-?lappen|\blingula", re.I)
    eng = re.compile(r"\b(?:upper|middle|lower)\s+lobe", re.I)
    cjk = re.compile(r"[\u4e00-\u9fff]")
    res["inhouse_prompt"]["lobe_phrase_forms"] = {
        name: {"pct_split_form_lobe_phrase": 100 * np.mean([bool(split.search(T.get(s, ""))) for s in km]),
               "pct_compound_lobe_word": 100 * np.mean([bool(comp.search(T.get(s, ""))) for s in km]),
               "pct_english_lobe_phrase": 100 * np.mean([bool(eng.search(T.get(s, ""))) for s in km]),
               "pct_with_cjk_chars": 100 * np.mean([bool(cjk.search(T.get(s, ""))) for s in km])}
        for name, T in (("prompt", pr), ("reference", ref_m))}
    fx = C.OUT / "E1_extractor_fix/fix_changes.json"
    if fx.exists():
        res["inhouse_prompt"]["before_split_form_fix_pct_reports_with_lobe_tuple"] = json.loads(fx.read_text())["inhouse"][
            "symbolic_prompt_fixed_s_ofix"]["pct_with_lobe_before"]
    (HERE / "a5_template_loc.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r4 = a4()
    for ds, v in r4.items():
        print(ds, v["n_worksheets"], json.dumps({k: {kk: round(x, 3) for kk, x in c.items()} for k, c in
                                                   v["per_class_mean_per_worksheet"].items()}))
        print("   segment-like strings:", v["segment_like_strings_in_items"])
    print(json.dumps(a5(), indent=1))
