"""Paper tables (ACL two-column style) from the result files; writes tables/*.tex, each a complete float with caption.

Every number carries its 95% CI (study-level bootstrap, B = 1000, seed 20261007; each system is one run), except
counts and values reported by other authors (marked). Compact layout: scriptsize, tight rows and rules, the CI in
small grey type under each centred value, short captions. Bold = best per column among the systems of a cohort;
dagger = no gain over chance (CI of the chance-corrected gain includes 0 or lies below it) or, for changes and
differences, a CI that includes 0. Prints the check against tables.tex.

    python3 tables.py
"""
from __future__ import annotations

import json

import config as K
import data as D

OUT = K.HERE / "tables"
NA = "--"
COLS = ["macro", "crg", "bleu", "rouge", "ctfb", "side", "lobe", "seg", "sizeP", "sizeR", "sizeF", "bin"]
HEAD = {"macro": "Macro-F1", "crg": "CRG", "bleu": "BLEU-4", "rouge": "ROUGE-L", "ctfb": "CTFB", "side": "Side",
        "lobe": "Lobe", "seg": "Seg.", "sizeP": "P", "sizeR": "R", "sizeF": "F1", "bin": "Bin"}
EDIT = {"side_flip": "Side flip", "lobe_move": "Lobe move", "size_plus_2": "Size +2\\,mm", "size_plus_5": "Size +5\\,mm",
        "size_plus_10": "Size +10\\,mm", "size_delete": "Size deleted", "size_insert": "Size inserted",
        "finding_delete": "Finding deleted", "reorder": "Sentence swap"}
T1_EDITS = ["side_flip", "lobe_move", "size_plus_5", "size_delete", "finding_delete", "reorder"]
T1_COLS = [("label micro-F1", "Label F1", 1), ("CRG", "CRG", 100), ("BLEU-4", "BLEU-4", 1), ("ROUGE-L", "ROUGE-L", 1),
           ("F1-RadGraph (partial)", "F1-RadGraph", 1), ("side F1", "Side F1", 1), ("lobe F1", "Lobe F1", 1),
           ("size R@2", "Size R", 1)]
COMPACT = [r"\renewcommand{\arraystretch}{0.9}", r"\setlength{\aboverulesep}{0.2ex}", r"\setlength{\belowrulesep}{0.3ex}",
           r"\setlength{\abovecaptionskip}{3pt}"]


# ------------------------------------------------------------------ formatting
def num(x, nd: int = 1, plus: bool = False) -> str:
    if not D.ok(x):
        return NA
    r = round(float(x), nd)
    r = 0.0 if r == 0 else r
    return (r"\ensuremath{-}" if r < 0 else r"\ensuremath{+}" if plus and r > 0 else "") + f"{abs(r):.{nd}f}"


def count(n) -> str:
    return NA if n is None else f"{int(round(n)):,}".replace(",", "{,}")


def cell(m: dict | None, key=("v", "lo", "hi"), best=None, grey=False, italic=False, plus=False) -> str:
    """value (bold if best; dagger if grey: no gain over chance / CI includes 0) with its CI underneath"""
    if not m or not D.ok(m.get(key[0])):
        return NA
    v = num(m[key[0]], plus=plus)
    if best is not None and round(m[key[0]], 1) == best:
        v = rf"\textbf{{{v}}}"
    if italic:
        v = rf"\textit{{{v}}}"
    if grey:
        v += r"\nochance"
    lo, hi = m.get(key[1]), m.get(key[2])
    return rf"\cival{{{v}}}{{{num(lo)}}}{{{num(hi)}}}" if D.ok(lo) else v


def line(cells) -> str:
    return " & ".join(cells) + r" \\"


def head_cells(names) -> list[str]:
    return [rf"\multicolumn{{1}}{{c}}{{{h}}}" for h in names]


def grouped(rows, ncols: int, make, first: bool = True) -> list[str]:
    body, cur = [], None
    for r in rows:
        if r["group"] != cur:
            if cur is not None or not first:
                body.append(r"\midrule")
            cur = r["group"]
            body.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textbf{{{K.GROUPS[cur]}}}}} \\")
        body.append(make(r))
    return body


def control_rows(cells: list[str]) -> list[str]:
    return [r"\midrule", line([r"\nm{Report of\\another patient}", *cells])]


def name_of(r: dict, ft_col: bool = False) -> str:
    """paper name; a name that repeats within the in-house cohort gets its FT status unless an FT column shows it"""
    dup = sum(x["name"] == r["name"] for x in K.systems(r["ds"], main=False)) > 1
    if dup and not ft_col:      # second line, beside the CI line of the row: no extra width or height
        return rf"\nm{{{r['name']}\\({'FT' if r['ft'] == 'yes' else 'no FT'})}}"
    return r["name"]


def best_of(rows, col, key="v", low=False):
    vals = [round(r["m"][col][key], 1) for r in rows if r["m"].get(col) and D.ok(r["m"][col].get(key))]
    return (min if low else max)(vals) if vals else None


def n_text(ds: str) -> str:
    n = D.n_studies(ds)
    return (rf"$n={count(n['labels'])}$" if n["labels"] == n["loc"] else
            rf"$n={count(n['labels'])}$; {count(n['loc'])} for location and size")


def float_env(name, star, spec, head, body, caption, label, sep="2pt"):
    env = "table*" if star else "table"
    tex = "\n".join([rf"\begin{{{env}}}[t]", r"\centering", r"\scriptsize", rf"\setlength{{\tabcolsep}}{{{sep}}}", *COMPACT,
                     rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule",
                     r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}", ""])
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text(tex)


def system_names(keys, ds) -> str:
    names = [name_of(r) for r in K.systems(ds, main=False) if r["key"] in keys]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


# ------------------------------------------------------------------ main results (one table per cohort)
def metric_cells(m: dict, best: dict | None) -> list[str]:
    return [cell(m.get(c), best=(best or {}).get(c), grey=D.at_chance(m.get(c))) for c in COLS]


def results(ds: str):
    R = D.rows(ds)
    best = {c: best_of(R, c) for c in COLS}
    ih = ds == "inhouse"
    rep = {} if ih else D.reported()
    n = 1 + ih + len(COLS)

    def make(r):
        out = line([name_of(r, ft_col=True), *([r["ft"]] if ih else []), *metric_cells(r["m"], best)])
        if r["key"] in rep:
            cells = [cell(rep[r["key"]].get(c), italic=True) for c in COLS]
            out += "\n" + line([rf"\nm{{\textit{{{r['name']}}}\\\textit{{(as reported)}}}}", *([NA] if ih else []), *cells])
        return out
    body = grouped(R, n, make) + control_rows(([NA] if ih else []) + metric_cells(D.control(ds), None))
    o = 1 + ih
    head = [line(["", *([""] if ih else []), r"\multicolumn{2}{c}{Labels}", r"\multicolumn{2}{c}{Overlap}", "",
                  r"\multicolumn{3}{c}{Location F1}", r"\multicolumn{4}{c}{Size linked to the finding}"]),
            rf"\cmidrule(lr){{{o + 1}-{o + 2}}}\cmidrule(lr){{{o + 3}-{o + 4}}}\cmidrule(lr){{{o + 6}-{o + 8}}}"
            rf"\cmidrule(l){{{o + 9}-{o + 12}}}",
            line(["System", *(["FT"] if ih else []), *head_cells(HEAD[c] for c in COLS)])]
    if not ih:
        cap = (rf"Results on CT-RATE ({n_text(ds)}; one run per system; 95\% CI from a study-level bootstrap). Labels: "
               r"macro-F1 over 18 findings, CRG $\times$100. Overlap: BLEU-4, ROUGE-L. CTFB: CT-FineBench. Location: side, "
               r"lobe and segment F1 per finding. Size: precision, recall, F1 of sizes linked to the right finding within "
               r"2\,mm; Bin: nodule size-bin agreement. $^\dagger$No gain over chance, i.e.\ no better than the system's "
               r"own reports scored against other patients (Tables~\ref{tab:app-chance-ct-labels}, "
               r"\ref{tab:app-chance-ct-sizes}). Bold: best. Italic: reported by the authors. Last row: a report written "
               r"for another patient.")
    else:
        cap = (rf"Results on the in-house German cohort ({n_text(ds)}); notation as in Table~\ref{{tab:results-ct}}, "
               rf"macro-F1 over 87 findings (chance levels: Tables~\ref{{tab:app-chance-ih-labels}}, "
               rf"\ref{{tab:app-chance-ih-sizes}}). FT: writer fine-tuned on in-house reports. BLEU-4 and ROUGE-L only for "
               rf"the systems that write German like the references ({system_names(D.same_language(ds), ds)}). "
               r"CT-FineBench is self-gold here and has no chance level.")
    spec = "@{}l" + ("c" if ih else "") + "c" * len(COLS) + "@{}"
    # tab:main: the draft's text refers to the CT-RATE results table by that label
    float_env(f"t{3 if ih else 2}_results_{'ih' if ih else 'ct'}", True, spec, head, body, cap,
              "tab:results-ih" if ih else "tab:results-ct}\\label{tab:main")


def merlin():
    rows = [line([K.COHORTS[ds], *metric_cells(r["m"], None)])
            for ds in ("ctrate", "inhouse") for r in D.rows(ds, main=False) if r["key"] in K.APPENDIX_ONLY]
    head = [line(["Cohort", *head_cells(HEAD[c] for c in COLS)])]
    cap = (r"Merlin (abdominal CT reports) on both cohorts; columns and notation as in Tables~\ref{tab:results-ct} and "
           r"\ref{tab:results-ih}.")
    float_env("app_merlin", True, "@{}l" + "c" * len(COLS) + "@{}", head, rows, cap, "tab:app-merlin")


# ------------------------------------------------------------------ injected errors
def injected():
    E = D.B2["edits"]

    def c(e, k, sc):
        x = E[e]["delta"].get(k)
        if not x or not D.ok(x["mean"]):
            return NA
        return cell({"v": x["mean"] * sc, "lo": x["ci"][0] * sc, "hi": x["ci"][1] * sc}, grey=x["ci"][0] <= 0 <= x["ci"][1])
    body = [line([EDIT[e], *[c(e, k, sc) for k, _, sc in T1_COLS]]) for e in T1_EDITS]
    head = [r" & \multicolumn{5}{c}{Report-level scores} & \multicolumn{3}{c}{Location and size} \\",
            r"\cmidrule(lr){2-6}\cmidrule(l){7-9}", line(["Edit", *head_cells(h for _, h, _ in T1_COLS)])]
    part = [f"{EDIT[e].lower()} {E[e]['applied']}" for e in T1_EDITS if E[e]["applied"] != D.B2["n_sample"]]
    cap = (rf"Mean change in each score when one error is injected into a CT-RATE reference report ($n={D.B2['n_sample']}$ "
           rf"reports; {', '.join(part)}; 95\% CI from a bootstrap over reports). Label F1: micro-F1 over 18 findings; "
           r"Size R: recall of sizes linked to the right finding within 2\,mm. $^\dagger$CI includes 0. All edits: "
           r"Table~\ref{tab:app-injected}.")
    float_env("t1_injected", True, "@{}l" + "c" * len(T1_COLS) + "@{}", head, body, cap, "tab:injected", sep="4pt")

    metrics = [("label micro-F1", "Label micro-F1", 1), ("label macro-F1", "Label macro-F1", 1), ("CRG", r"CRG $\times$100", 100),
               ("BLEU-4", "BLEU-4", 1), ("ROUGE-L", "ROUGE-L", 1), ("F1-RadGraph (simple)", "F1-RadGraph, simple", 1),
               ("F1-RadGraph (partial)", "F1-RadGraph, partial", 1), ("F1-RadGraph (complete)", "F1-RadGraph, complete", 1),
               ("side F1", "Side F1", 1), ("lobe F1", "Lobe F1", 1), ("segment F1", "Segment F1", 1),
               ("size R@2", "Size R", 1), ("size P@2", "Size P", 1), ("size F1@2", "Size F1", 1),
               ("lesion size R@2", "Size R, lesions only", 1)]
    edits = list(E)
    body = [line([lab, *[c(e, k, sc) for e in edits]]) for k, lab, sc in metrics]
    head = [line(["Score", *[rf"\hd{{{EDIT[e].replace(' ', r'\\', 1)}}}" for e in edits]]),
            line([r"\textit{Reports edited}", *[str(E[e]["applied"]) for e in edits]])]
    cap = (r"All injected errors (CT-RATE): mean change [95\% CI] against the unedited report. Sizes: linked to the right "
           r"finding within 2\,mm, all size classes unless noted. BLEU-4 corrected for a bug that scores a perfect "
           r"$n$-gram precision as 0. $^\dagger$CI includes 0.")
    float_env("app_injected_full", True, "@{}l" + "c" * len(edits) + "@{}", head, body, cap, "tab:app-injected")


# ------------------------------------------------------------------ appendix: chance levels, sizes, size errors
FLOOR_SETS = {"labels": (["macro", "crg", "side", "lobe", "seg"], "labels and location"),
              "sizes": (["sizeP", "sizeR", "sizeF", "bin"], "linked sizes")}
FLOOR_HEAD = {"macro": "Macro-F1", "crg": "CRG", "side": "Side F1", "lobe": "Lobe F1", "seg": "Segment F1",
              "sizeP": "Size P", "sizeR": "Size R", "sizeF": "Size F1", "bin": "Nodule bin"}


def floors(ds: str, which: str):
    cols, what = FLOOR_SETS[which]
    R = D.rows(ds, main=False)

    def make(r):
        cells = []
        for c in cols:
            x = r["m"].get(c)
            if not x or "s" not in x:
                cells += [NA, NA]
                continue
            cells += [cell(x, key=("null", "nlo", "nhi")), cell(x, key=("s", "slo", "shi"), grey=D.at_chance(x))]
        return line([name_of(r), *cells])
    n = 1 + 2 * len(cols)
    head = [line(["", *[rf"\multicolumn{{2}}{{c}}{{{FLOOR_HEAD[c]}}}" for c in cols]]),
            "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols))),
            line(["System", *head_cells(["Chance", "Gain"] * len(cols))])]
    tag = f"{'ct' if ds == 'ctrate' else 'ih'}-{which}"
    cap = (rf"Chance level and gain over chance, {K.COHORTS[ds]}, {what}. Chance: the system's own reports scored against "
           r"other patients' references (mean and 2.5--97.5 percentile range over 100 random pairings). Gain: "
           r"$100\,(s-s_0)/(100-s_0)$ with 95\% CI. CRG $\times$100. $^\dagger$CI includes 0 or lies below it.")
    float_env(f"app_chance_{tag.replace('-', '_')}", True, "@{}l" + "c" * (n - 1) + "@{}", head, grouped(R, n, make),
              cap, f"tab:app-chance-{tag}")


SIZES = [("P2", "P"), ("R2", "R"), ("F2", "F1"), ("P20", "P"), ("R20", "R"), ("F20", "F1"), ("s_F2", "F1"), ("MAE", "MAE")]


def sizes_full(ds: str):
    R = [dict(r, b=D.b1_full(ds, r["key"])) for r in K.systems(ds, main=False)]
    best = {k: (min if k == "MAE" else max)([round(r["b"][k]["v"], 1) for r in R if r["b"].get(k)], default=None)
            for k, _ in SIZES}

    def cells(b, bb):
        return [cell(b.get(k), best=bb.get(k)) for k, _ in SIZES] + [count(b["emitted"]), count(b["reference"])]
    body = grouped(R, 11, lambda r: line([name_of(r), *cells(r["b"], best)])) + control_rows(cells(D.b1_full(ds, None), {}))
    head = [r" & \multicolumn{3}{c}{Within 2\,mm} & \multicolumn{3}{c}{Within 20\%} & \multicolumn{1}{c}{Strict} & & "
            r"\multicolumn{2}{c}{Sizes stated} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(l){10-11}",
            line(["System", *head_cells([h for _, h in SIZES[:-1]] + [r"\hd{MAE\\(mm)}", "Output", "Reference"])])]
    tag = "ct" if ds == "ctrate" else "ih"
    cap = (rf"Linked sizes in full, {K.COHORTS[ds]} (nodule or mass, lymph node, opacity): pairs within 2\,mm or 20\% of "
           r"the reference size; strict: 2\,mm and the same body side; MAE over all pairs. Sizes stated: counts over "
           r"all reports. Bold: best.")
    float_env(f"app_sizes_{tag}", True, "@{}l" + "c" * 10 + "@{}", head, body, cap, f"tab:app-sizes-{tag}")


def size_errors():
    J = json.loads((K.HERE / "data/size_breakdown.json").read_text())
    parts = ["recovered", "stated_but_off", "not_stated", "confirmed", "contradicted", "no_reference"]

    def cells(e):
        L = e["lesion"]
        sh = L["shares"]
        return [count(L["n_reference"]), *[cell(sh[p]) for p in parts[:3]], count(L["n_generated"]),
                *[cell(sh[p]) for p in parts[3:]]]
    body = []
    for i, ds in enumerate(("ctrate", "inhouse")):
        if i:
            body.append(r"\midrule\midrule")
        body.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textsc{{{K.COHORTS[ds]}}}}} \\")
        body += grouped(K.systems(ds, main=False), 9, lambda r: line([name_of(r), *cells(J[ds]["systems"][r["key"]])]),
                        first=False)
        body += control_rows(cells(J[ds]["control"]))
    head = [r" & \multicolumn{4}{c}{Reference sizes} & \multicolumn{4}{c}{Generated sizes} \\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            line(["System", *head_cells(["$n$", "Recovered", r"\hd{Stated\\but off}", r"\hd{Not\\stated}", "$n$",
                                         "Confirmed", "Contradicted", r"\hd{No reference\\size}"])])]
    cap = (r"Where linked sizes go wrong (2\,mm). Reference sizes: recovered, stated but more than 2\,mm off, or not "
           r"stated. Generated sizes: confirmed, contradicted, or without a reference size of that finding. Shares of "
           r"$n$ (\%); recovered = size recall, confirmed = size precision.")
    float_env("app_size_errors", True, "@{}l" + "c" * 8 + "@{}", head, body, cap, "tab:app-size-errors")


# ------------------------------------------------------------------ appendix: CT-FineBench, collapse, C1, A6
ATTRS = [["Presence", "Location", "Size", "Number", "Density", "Morphology", "Margin"],
         ["Shape", "Distribution", "Severity", "Type", "Diagnosis", "Etiology", "Associated", "Other"]]


def ctfb_attr(ds: str):
    R = [dict(r, a=D.ctfb(ds, r["key"], attr=True) or {}) for r in K.systems(ds, main=False)]
    for r in R:
        r["a"]["All"] = D.ctfb(ds, r["key"])
    seen = {a for r in R for a in r["a"] if r["a"][a]}
    extra = sorted(seen - {"All"} - set(ATTRS[0]) - set(ATTRS[1]))
    tag = "ct" if ds == "ctrate" else "ih"
    for part, attrs in enumerate((["All"] + ATTRS[0], ATTRS[1] + extra)):
        attrs = [a for a in attrs if a in seen]
        best = {a: max([round(r["a"][a]["v"], 1) for r in R if r["a"].get(a)], default=None) for a in attrs}
        body = grouped(R, 1 + len(attrs), lambda r: line([name_of(r), *[cell(r["a"].get(a), best=best[a]) for a in attrs]]))
        head = [line(["System", *head_cells(attrs)])]
        cap = (rf"CT-FineBench by question attribute, {K.COHORTS[ds]}, part {part + 1} of 2"
               + (" (All: every question)" if not part else "") + ". Bold: best."
               + (" Self-gold on this cohort." if ds == "inhouse" else ""))
        float_env(f"app_ctfb_{tag}_{part + 1}", True, "@{}l" + "c" * len(attrs) + "@{}", head, body, cap,
                  f"tab:app-ctfb-{tag}-{part + 1}")


def collapse(ds: str):
    A, S = D.A1[ds], D.SPREAD["collapse"][ds]
    k = f"k{A['k_list'][0]}"

    def rc(key, which):
        e = (A["rows"].get(key, {}).get("rare_common") or {}).get(k)
        if e and f"{which}_ci" in e:
            return {"v": 100 * e[which], "lo": 100 * e[f"{which}_ci"][0], "hi": 100 * e[f"{which}_ci"][1]}
        return D.SPREAD["scale"].get(key, {}).get(which)

    def cells(key):
        return [cell(S[key]["unique"]), cell(S[key]["top1"]), cell(rc(key, "rare")), cell(rc(key, "common"))]
    body = [line(["Reference reports", *cells("reference")])]
    body += grouped([r for r in K.systems(ds, main=False) if r["key"] in S], 5, lambda r: line([name_of(r), *cells(r["key"])]),
                    first=False)
    if ds == "ctrate":
        for route, ser in K.scale_series().items():
            body += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{Training pairs: "
                     rf"{'Lesion pool' if route == 'image' else 'Trained writer'}}}}} \\"]
            body += [line([count(n), *cells(key)]) for key, n in ser if key in S]
    head = [line(["", *head_cells([r"\hd{Distinct\\reports}", r"\hd{Most frequent\\report}", r"\hd{Rare-label\\recall}",
                                   r"\hd{Common-label\\recall}"])])]
    kk = A["k_list"][0]
    cap = (rf"Template collapse, {K.COHORTS[ds]}: distinct reports and most frequent report (\% of studies), and recall "
           rf"on the {kk} rarest and {kk} most common labels." + (" Training-pair rows: same recipe, fewer pairs."
                                                                  if ds == "ctrate" else ""))
    tag = "ct" if ds == "ctrate" else "ih"
    float_env(f"app_collapse_{tag}", False, "@{}l" + "c" * 4 + "@{}", head, body, cap, f"tab:app-collapse-{tag}",
              sep="1.2pt")


def template_noclf():
    S, P = D.C1["systems"], D.C1["paired_template_minus_noclf"]

    def lab(sys_, m, sc=100):
        e = S[sys_]["labels"][m]
        return {"v": sc * e["score"], "lo": sc * e["score_ci"][0], "hi": sc * e["score_ci"][1]}

    def pct(sys_, part, m):
        e = S[sys_][part][m] if part == "location" else S[sys_]["sizes"]["lesion"][m]
        lo, hi = e.get("score_ci", e.get("ci"))
        return {"v": e["score"], "lo": lo, "hi": hi}

    def diff(k, sc=1):
        d = P[k]
        return cell({"v": sc * d["diff"], "lo": sc * d["ci"][0], "hi": sc * d["ci"][1]}, plus=True,
                    grey=d["ci"][0] <= 0 <= d["ci"][1])
    rows = [("Macro-F1", lab("template", "macro_f1"), lab("template_noclf", "macro_f1"), diff("labels macro_f1")),
            ("Micro-F1", lab("template", "micro_f1"), lab("template_noclf", "micro_f1"), diff("labels micro_f1")),
            (r"CRG $\times$100", lab("template", "crg"), lab("template_noclf", "crg"), diff("labels crg", 100))]
    for k, nm in (("side", "Side F1"), ("lobe", "Lobe F1"), ("seg", "Segment F1"), ("lobe_det", "Lobe F1 given detection")):
        rows.append((nm, pct("template", "location", k), pct("template_noclf", "location", k), diff(f"location {k}")))
    a, b = pct("template", "sizes", "F2"), pct("template_noclf", "sizes", "F2")
    rows.append((r"Size F1, 2\,mm", a, b, cell({"v": a["v"] - b["v"], "lo": 0.0, "hi": 0.0} if a["v"] == b["v"] else None,
                                               grey=True)))
    body = [line([nm, cell(x), cell(y), d]) for nm, x, y, d in rows]
    head = [line(["Score", *head_cells(["Template", r"\hd{Without classifier\\sentences}", "Difference"])])]
    cap = (r"The template with and without its sentences from the label classifiers (CT-RATE); differences from a paired "
           r"bootstrap. Size statements are identical. $^\dagger$CI includes 0.")
    float_env("app_template_noclf", False, "@{}lccc@{}", head, body, cap, "tab:app-template-noclf")


A6_METRIC = {"macro-F1": "Macro-F1", "side F1": "Side F1", "lobe F1": "Lobe F1", "segment F1": "Segment F1",
             "lobe F1|det": "Lobe F1 given detection", "CT-FineBench micro": "CT-FineBench",
             "CT-FineBench Location": "CT-FineBench, location", "CTFB-mic": "CT-FineBench",
             "CTFB Location": "CT-FineBench, location", "measurement recall": "Size recall, any finding",
             "measurement NET": "Size recall above chance"}
MISALIGN = {"mirrored tokens (original runs)": r"Lesion $-$ Global, tokens mirrored",
            "aligned tokens (re-run)": r"Lesion $-$ Global, tokens aligned",
            "(pooling-free control)": r"Global: aligned $-$ mirrored", "lesion v3 aligned - mirrored": r"Lesion: aligned $-$ mirrored"}


def paired():
    def rr(r, lab=None):
        return line([lab or A6_METRIC.get(r["metric"], r["metric"]),
                     cell({"v": r["diff"], "lo": r["ci"][0], "hi": r["ci"][1]}, plus=True, grey=r["ci"][0] <= 0 <= r["ci"][1])])
    blocks = [(r"CT-RATE: Lesion pool $-$ Global (Perceiver)", D.A6["mask_pool_minus_perceiver"]),
              (r"CT-RATE: Trained writer $-$ Lesion pool", D.A6["lora_minus_lesion_v3"]),
              (r"In-house: Lesion pool $-$ Global (Perceiver)", D.A6I["inhouse_lesion_noft-inhouse_global_noft"]),
              (r"In-house: Anatomy pool $-$ Global (Perceiver)", D.A6I["inhouse_anat_noft-inhouse_global_noft"])]
    body = []
    for title, rs in blocks:
        body += ([r"\midrule"] if body else []) + [rf"\multicolumn{{2}}{{@{{}}l}}{{\textbf{{{title}}}}} \\"] + [rr(r) for r in rs]
    body += [r"\midrule", r"\multicolumn{2}{@{}l}{\textbf{In-house: lobe F1, image tokens mirrored vs.\ aligned}} \\"]
    body += [rr(r, next((v for k, v in MISALIGN.items() if r["metric"].endswith(k)), r["metric"]))
             for r in D.A6I["misalignment_control"]]
    head = [line(["Score", r"\multicolumn{1}{c}{Difference}"])]
    cap = (r"Paired differences on the studies both systems cover (95\% CI, paired bootstrap). Pooling: image tokens pooled "
           r"inside lesion or anatomy masks vs.\ globally; route: text vs.\ image tokens, all else shared. Last block: "
           r"in-house runs with image tokens mirrored against the masks. $^\dagger$CI includes 0.")
    float_env("app_paired", False, "@{}lc@{}", head, body, cap, "tab:app-paired", sep="4pt")


def main():
    injected()
    for ds in ("ctrate", "inhouse"):
        results(ds)
        for w in FLOOR_SETS:
            floors(ds, w)
        sizes_full(ds)
        ctfb_attr(ds)
        collapse(ds)
    merlin()
    size_errors()
    template_noclf()
    paired()
    msgs = D.check_t2() + D.check_t1(T1_EDITS, [("label micro-F1", "label F1"), ("CRG", "CRG"), ("BLEU-4", "BLEU-4"),
                                                ("ROUGE-L", "ROUGE-L"), ("F1-RadGraph (partial)", "RG-F1"),
                                                ("side F1", "side F1"), ("lobe F1", "lobe F1"), ("size R@2", "size R@2")])
    msgs += D.check_ft()
    lex = D.check_lexical()
    (K.HERE / "check_tables_tex.txt").write_text(
        "Paper tables vs. tables.tex (report, never fix)\n\n"
        "Results tables (C2 unified frames: scores, chance-corrected shares, control rows, CT-FineBench), injected "
        "errors (B2 frame), in-house FT column (lead table):\n" + ("\n".join(msgs) if msgs else "all equal") +
        "\n\nBLEU-4 / ROUGE-L, CT-RATE, against the deck's lexical CI files. Expected differences: the paper uses one report "
        "per study (as every other column) and the corrected BLEU-4; the deck averages over all 3,039 scans and its BLEU-4 "
        "is the repository function (image arms 1.3-2.0 lower):\n" + ("\n".join(lex) if lex else "all equal") + "\n")
    print(f"{len(list(OUT.glob('*.tex')))} floats written; check vs tables.tex: {len(msgs) or 'all equal'}; "
          f"lexical differences (expected): {len(lex)}")
    for m in msgs:
        print("  MISMATCH", m)


if __name__ == "__main__":
    main()
