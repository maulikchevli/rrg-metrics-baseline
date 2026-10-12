"""Task 3a: numbers.tex, one \\newcommand per number cited in the text, every value read from the result files.

Prefix ct = CT-RATE, ih = in-house. Counts are over the published systems of the main table (Merlin excluded, so the
counts follow config.systems and change by themselves when a system is added). CRG x100, one decimal; negative
values as \\ensuremath{-}. Each line carries the definition and, for counts, the systems counted.

    python3 make_numbers.py
"""
from __future__ import annotations

import re

import config as K
import data as D
from tables import COLS as T2COLS, num

SUB = {"macro", "lobe", "sizeF"}   # metrics whose chance-corrected gain is cited

COL = {"macro": "MacroF", "crg": "CRG", "bleu": "BLEU", "rouge": "ROUGEL", "side": "Side", "lobe": "Lobe", "seg": "Seg", "sizeP": "SizeP", "sizeR": "SizeR",
       "sizeF": "SizeF", "bin": "NodBin", "ctfb": "CTFB"}
A6M = {"macro-F1": "MacroF", "side F1": "Side", "lobe F1": "Lobe", "segment F1": "Seg", "lobe F1|det": "LobeDet",
       "CT-FineBench micro": "CTFB", "CT-FineBench Location": "CTFBLoc", "CTFB-mic": "CTFB", "CTFB Location": "CTFBLoc",
       "measurement recall": "MeasRecall", "measurement NET": "MeasRecallMinusNull"}
LINES: list[str] = []


def mac(name: str, value, comment: str):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    LINES.append(rf"\newcommand{{\{name}}}{{{value}}}  % {comment}")


def diff_block(prefix: str, rows: list[dict], a: str, b: str, what: str):
    for r in rows:
        m = A6M[r["metric"]]
        mac(f"{prefix}{m}Diff", num(r["diff"]), f"{what}: {r['metric']} A-B (A6 paired bootstrap)")
        mac(f"{prefix}{m}DiffLo", num(r["ci"][0]), "95% CI low")
        mac(f"{prefix}{m}DiffHi", num(r["ci"][1]), "95% CI high")
        mac(f"{prefix}{m}{a}", num(r["a"]), f"A ({a})")
        mac(f"{prefix}{m}{b}", num(r["b"]), f"B ({b})")


def main():
    for ds in ("ctrate", "inhouse"):
        p, R, ctl = K.PREFIX[ds], D.rows(ds), D.control(ds)
        n = D.n_studies(ds)
        LINES.append(f"% ---------------- {K.COHORTS[ds]}")
        mac(f"{p}NStudies", f"{n['labels']:,}".replace(",", "{,}"), "studies scored (labels)")
        if n["loc"] != n["labels"]:
            mac(f"{p}NStudiesLoc", f"{n['loc']:,}".replace(",", "{,}"), "studies scored (location, sizes)")
        pub = [r for r in R if r["group"] in K.PUBLISHED]
        mac(f"{p}NPublished", len(pub), "published systems in the main table: " + ", ".join(r["name"] for r in pub))
        # counts
        sel = [r for r in pub if r["m"]["macro"] and round(r["m"]["macro"]["v"], 1) <= round(ctl["macro"]["v"], 1)]
        mac(f"{p}NPubMacroAtOrBelowControl", len(sel), f"published systems with macro-F1 <= the control row "
            f"({num(ctl['macro']['v'])}): " + (", ".join(r["name"] for r in sel) or "none"))
        sel = [r for r in pub if D.at_chance(r["m"]["lobe"])]
        mac(f"{p}NPubLobeAtChance", len(sel), "published systems at chance on lobe F1 (CI of the chance-corrected share "
            "includes 0 or lies below it): " + (", ".join(r["name"] for r in sel) or "none"))
        sel = [r for r in pub if r["m"]["lobe"] and round(r["m"]["lobe"]["v"], 1) <= round(ctl["lobe"]["v"], 1)]
        mac(f"{p}NPubLobeAtOrBelowControl", len(sel), f"published systems with lobe F1 <= the control row "
            f"({num(ctl['lobe']['v'])}): " + (", ".join(r["name"] for r in sel) or "none"))
        sel = [r for r in pub if r["m"]["lobe"] and r["m"]["lobe"]["lo"] <= ctl["lobe"]["v"]]
        mac(f"{p}NPubLobeCIIncludesControl", len(sel), f"published systems whose lobe F1 95% CI reaches down to the "
            f"control row ({num(ctl['lobe']['v'])}): " + (", ".join(r["name"] for r in sel) or "none"))
        sel = [r for r in pub if r["m"]["sizeF"] and round(r["m"]["sizeF"]["s"], 1) <= 2.0]
        mac(f"{p}NPubSizeAtMostTwoPct", len(sel), "published systems whose chance-corrected share of linked-size F1 "
            "(2 mm) is at most 2%: " + (", ".join(f"{r['name']} {num(r['m']['sizeF']['s'])}" for r in sel) or "none"))
        # template and control
        tpl = next(r for r in R if r["name"] == "Template")
        for c in T2COLS:
            for who, x in (("Template", tpl["m"].get(c)), ("Control", ctl.get(c))):
                if not x:
                    continue
                what = "Template" if who == "Template" else "report of another patient"
                mac(f"{p}{who}{COL[c]}", num(x["v"]), f"{what}, {c}")
                if D.ok(x.get("lo")):
                    mac(f"{p}{who}{COL[c]}Lo", num(x["lo"]), "95% CI low")
                    mac(f"{p}{who}{COL[c]}Hi", num(x["hi"]), "95% CI high")
                if who == "Template" and c in SUB:
                    mac(f"{p}Template{COL[c]}Share", num(x["s"]), f"Template {c}, chance-corrected share (%)")
                    mac(f"{p}Template{COL[c]}ShareLo", num(x["slo"]), "95% CI low")
                    mac(f"{p}Template{COL[c]}ShareHi", num(x["shi"]), "95% CI high")
        # best linked-size F1 at 2 mm and at 20%
        for tol, tag in (("F2", "TwoMM"), ("F20", "TwentyPct")):
            for scope, rr in (("", R), ("Pub", pub)):
                cand = [(D.b1_full(ds, r["key"])[tol], r["name"]) for r in rr]
                m, nm = max(((x, n_) for x, n_ in cand if x), key=lambda t: t[0]["v"])
                ties = [n_ for x, n_ in cand if x and round(x["v"], 1) == round(m["v"], 1)]
                what = "published system" if scope else "system"
                mac(f"{p}Best{scope}SizeF{tag}", num(m["v"]), f"best linked-size F1 at {'2 mm' if tol == 'F2' else '20%'} "
                    f"over every {what} of the main table (pooled lesion classes; B1)")
                mac(f"{p}Best{scope}SizeF{tag}Lo", num(m["lo"]), "95% CI low")
                mac(f"{p}Best{scope}SizeF{tag}Hi", num(m["hi"]), "95% CI high")
                mac(f"{p}Best{scope}SizeF{tag}System", " / ".join(ties), "system(s) with that value")
    LINES.append("% ---------------- template without classifier sentences (C1, CT-RATE)")
    t = D.C1["systems"]["template_noclf"]["labels"]
    mac("ctTemplateNoClfMacroF", num(100 * t["macro_f1"]["score"]), "template without classifier sentences, macro-F1")
    mac("ctTemplateNoClfMacroFLo", num(100 * t["macro_f1"]["score_ci"][0]), "95% CI low")
    mac("ctTemplateNoClfMacroFHi", num(100 * t["macro_f1"]["score_ci"][1]), "95% CI high")
    d = D.C1["paired_template_minus_noclf"]["labels macro_f1"]
    mac("ctTemplateMinusNoClfMacroFDiff", num(d["diff"]), "template - template without classifier sentences, macro-F1")
    mac("ctTemplateMinusNoClfMacroFDiffLo", num(d["ci"][0]), "95% CI low")
    mac("ctTemplateMinusNoClfMacroFDiffHi", num(d["ci"][1]), "95% CI high")
    LINES.append("% ---------------- pooling and route differences (A6, paired study bootstrap)")
    diff_block("ctPool", D.A6["mask_pool_minus_perceiver"], "Lesion", "Global", "CT-RATE Lesion pool - Global (Perceiver)")
    diff_block("ctRoute", D.A6["lora_minus_lesion_v3"], "Writer", "Lesion", "CT-RATE Trained writer - Lesion pool")
    diff_block("ihPool", D.A6I["inhouse_lesion_noft-inhouse_global_noft"], "Lesion", "Global", "in-house Lesion pool - Global")
    diff_block("ihAnatPool", D.A6I["inhouse_anat_noft-inhouse_global_noft"], "Anat", "Global", "in-house Anatomy pool - Global")
    names = {"mirrored tokens (original runs)": "ihMirroredPoolLobe", "aligned tokens (re-run)": "ihAlignedPoolLobe",
             "(pooling-free control)": "ihGlobalAlignedMinusMirroredLobe",
             "lesion v3 aligned - mirrored": "ihLesionAlignedMinusMirroredLobe"}
    for r in D.A6I["misalignment_control"]:
        nm = next(v for k, v in names.items() if r["metric"].endswith(k))
        mac(f"{nm}Diff", num(r["diff"]), r["metric"])
        mac(f"{nm}DiffLo", num(r["ci"][0]), "95% CI low")
        mac(f"{nm}DiffHi", num(r["ci"][1]), "95% CI high")
    head = ["% numbers cited in the text; generated by evaluation/paper_tables/make_numbers.py from the result files -- do not edit",
            "% (CRG x100, one decimal; counts over the published systems of the main table, Merlin excluded)"]
    (K.HERE / "numbers.tex").write_text("\n".join(head + LINES) + "\n")
    print(f"numbers.tex: {sum(ln.startswith(chr(92)) for ln in LINES)} macros")


if __name__ == "__main__":
    main()
