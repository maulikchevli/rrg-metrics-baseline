"""Figure 1 data: every plotted value and its 95% CI read from combine_out/tables_paper.tex, then checked against
combine_out/tables.tex.

CT-RATE validation set only (n = 1,564 studies); no in-house data, no Merlin. Frames of tables_paper.tex:
  macro-F1 [95% CI]     "CT-RATE --- imaging-token vs. symbolic arms (and baselines)", column mac-F1 (RadBERT-18
                        labels); the control from "A2 --- label-metric floors, CT-RATE"
  side / lobe / seg. F1 "CT-RATE --- finding localization", its chance row is the control
  linked sizes P / R    "B1 with 95% CIs on every cell --- sizes linked to findings, CT-RATE", P@2 / R@2: pooled
                        lesion classes (nodule/mass, lymph node, opacity) matched within 2 mm, study bootstrap
The control is another patient's reference report scored as the prediction: the same study pairing in all three
frames ("chance: another study's reference" / "control row: another study's reference"). The scores the authors
report (the "(reported)" rows) are not drawn.

check() compares each plotted value with its tables.tex cell at the printed precision (the point and, where both
exist, the CI) and reports mismatches; it never changes a value.

    python figdata.py      # print the plotted values and the check
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TABLES = REPO / "combine_out/tables.tex"
PAPER = REPO / "combine_out/tables_paper.tex"

# key, family, axis label, point label in (c), row label in the tables
SYSTEMS = [
    ("ct_chat", "published", "CT-CHAT", "CT-CHAT", "CT-CHAT"),
    ("radagent", "published", "RadAgent", "RadAgent", "RadAgent"),
    ("nvreason_ct", "published", "NV-Reason-CT", "NV-Reason-CT", "NV-Reason-CT"),
    ("medgemma15_4b", "published", "MedGemma 1.5 4B", "MedGemma", "MedGemma 1.5 4B"),
    ("astra", "published", "Astra", "Astra", "Astra"),
    ("clinfusion_8b", "published", "ClinFusion-8B", "ClinFusion", "ClinFusion-8B"),
    ("medarc", "published", "MedARC (4B)", "MedARC", "MedARC (4B)"),
    ("reg2rg_authors", "published", "Reg2RG", "Reg2RG", "Reg2RG"),
    ("adaragct_8b", "published", "AdaRAG-CT (8B)", "AdaRAG-CT", "AdaRAG-CT (8B)"),
    ("ker_vljepa_3b", "published", "Ker-VLJEPA-3B", "Ker-VLJEPA", "Ker-VLJEPA-3B"),
    ("medarc_lesion_v3", "image", "Lesion pool", "Lesion pool", "MedARC lesion v3"),
    ("sym_raw_ofix", "text", "Template", "Template", "raw (template)"),
    ("sym_prompt_2b_ofix", "text", "Prompted writer", "Prompted writer", "prompt (2B)"),
    ("sym_lora2b_clf_n22914_ofix", "text", "Trained writer", "Trained writer", "lora2b (+clf, full SFT)"),
]
CONTROL_LABEL = "Report of another patient"

# frames (title prefix) and their control rows; B1CI only in tables_paper.tex, B1F (points only) in both
LEAD = "CT-RATE --- imaging-token vs."
LOCF = "CT-RATE --- finding localization"
A2F = "A2 --- label-metric floors, CT-RATE"
B1F = "B1 --- sizes linked to findings, CT-RATE"
B1CI = r"B1 with 95\% CIs on every cell --- sizes linked to findings, CT-RATE"
LOC_CONTROL = "chance: another study's reference"
STORY_CONTROL = "control row: another study's reference"
GRAINS = {"side": "Side F1", "lobe": "Lobe F1", "seg": "Seg. F1"}  # field -> column of the localization frame

NUM = r"-?\d+(?:\.\d+)?"


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def load(path: Path = PAPER) -> dict:
    """{'systems': [...], 'control': {...}}; every metric a (value, lo, hi) triple (lo/hi None if not printed), None
    for a '-' cell (P@2 of a system that states no sizes: 0/0)."""
    tex = path.read_text()
    lead, loc, b1, a2 = (read_table(tex, f) for f in (LEAD, LOCF, B1CI, A2F))

    def cell(rows, row, col):
        p, lo, hi = cell_strings(rows[row][col])
        return None if p is None else (float(p), None if lo is None else float(lo), None if hi is None else float(hi))

    systems = []
    for key, family, label, short, row in SYSTEMS:
        systems.append({
            "key": key, "family": family, "label": label, "short": short, "row": row,
            "macro_f1": cell(lead, row, "mac-F1"),
            **{f: cell(loc, row, col) for f, col in GRAINS.items()},
            "size_p": cell(b1, row, "P@2"), "size_r": cell(b1, row, "R@2"),
        })
    control = {"label": CONTROL_LABEL, "macro_f1": cell(a2, STORY_CONTROL, "mac-F1"),
               **{f: cell(loc, LOC_CONTROL, col) for f, col in GRAINS.items()},
               "size_p": cell(b1, STORY_CONTROL, "P@2"), "size_r": cell(b1, STORY_CONTROL, "R@2")}
    title = tex[tex.index(LEAD):].split("\n", 1)[0]  # "... ($n{=}1{,}564$ val)"
    n = int(re.search(r"n\{=\}([\d{},]+)", title).group(1).replace("{,}", ""))
    return {"systems": systems, "control": control, "n_studies": n}


# --------------------------------------------------------------------------- tables.tex
def _clean(cell: str) -> str:
    """LaTeX cell -> plain text (commands dropped, their arguments kept)."""
    s = re.sub(r"\\(?:textcolor|rowcolor)\{[^}]*\}", "", cell)
    s = s.replace(r"\,", "").replace(r"\ ", " ").replace(r"\%", "%")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    return " ".join(re.sub(r"[{}$]", "", s).split())


def read_table(tex: str, title: str) -> dict[str, dict[str, str]]:
    """{row label: {column name: raw cell}} of the first tabular after the frame title `title`."""
    start = tex.index(title)
    body = tex[tex.index(r"\begin{tabular}", start): tex.index(r"\end{tabular}", start)]
    rows, header = {}, None
    for line in body.splitlines():
        line = line.strip()
        if "&" not in line or r"\multicolumn" in line:
            continue
        cells = [c.strip() for c in re.sub(r"\\\\\s*$", "", line).split("&")]
        if header is None:
            header = [_clean(c) for c in cells]
        else:
            rows[_clean(cells[0]).removesuffix(" (conc.)")] = dict(zip(header[1:], cells[1:]))
    return rows


def cell_strings(cell: str) -> tuple[str | None, str | None, str | None]:
    """'\\makecell{\\textbf{43.8}\\\\\\tiny[42.8,45.0]}' -> ('43.8', '42.8', '45.0'); '10.0' -> ('10.0', None, None);
    '-' -> (None, None, None). Strings as printed, so the comparison is exact at the printed precision."""
    ci = re.search(rf"\[\s*({NUM})\s*,\s*({NUM})\s*\]", cell)
    head = re.sub(r"\\[a-zA-Z]+", "", cell[: ci.start()] if ci else cell)
    num = re.search(NUM, head)
    return (num.group() if num else None, ci.group(1) if ci else None, ci.group(2) if ci else None)


def records(d: dict, loc_fields=("side", "lobe", "seg"), loc_ci: bool = False, control_ci: bool = False,
            control_size_ci: bool = True) -> list[dict]:
    """One record per plotted value: what is drawn, where in tables_paper.tex it was read, and the tables.tex cell it
    must equal.
    loc_fields / loc_ci: the localization grains a figure draws and whether it draws their CIs; control_ci /
    control_size_ci: whether the control's macro-F1 and localization CIs / its size CIs are drawn."""
    paper = _rel(PAPER)
    out = []

    def add(panel, system, metric, triple, read_from, frame, row, col):
        """read_from: the tables_paper.tex frame of the value; frame / row / col: its tables.tex cell."""
        v, lo, hi = triple if triple is not None else (None, None, None)
        out.append({"panel": panel, "system": system, "metric": metric, "value": v, "ci_lo": lo, "ci_hi": hi,
                    "source": f"{paper}: {read_from} / {row} / {col}", "tables_frame": frame, "tables_row": row,
                    "tables_col": col})

    for s in d["systems"]:
        lab, row = s["label"], s["row"]
        add("a", lab, "macro-F1", s["macro_f1"], LEAD, LEAD, row, "mac-F1")
    c = d["control"]
    point = lambda t: (t[0], None, None)  # noqa: E731  (drawn without its CI)
    add("a", c["label"], "macro-F1", c["macro_f1"] if control_ci else point(c["macro_f1"]), A2F, A2F, STORY_CONTROL,
        "mac-F1")
    names = {"side": "side F1", "lobe": "lobe F1", "seg": "segment F1"}
    for field in loc_fields:
        metric, col = names[field], GRAINS[field]
        for s in d["systems"]:
            add("b", s["label"], metric, s[field] if loc_ci else point(s[field]), LOCF, LOCF, s["row"], col)
        add("b", c["label"], metric, c[field] if control_ci else point(c[field]), LOCF, LOCF, LOC_CONTROL, col)
    for metric, field, col in (("size recall @2 mm", "size_r", "R@2"), ("size precision @2 mm", "size_p", "P@2")):
        for s in d["systems"]:
            add("c", s["label"], metric, s[field], B1CI, B1F, s["row"], col)
        add("c", c["label"], metric, c[field] if control_size_ci else point(c[field]), B1CI, B1F, STORY_CONTROL, col)
    return out


def check(recs: list[dict], tables: Path = TABLES) -> list[dict]:
    """Fill each record's tables.tex cell and verdict ('ok...' or 'MISMATCH: ...')."""
    tex = tables.read_text()
    frames = {f: read_table(tex, f) for f in {r["tables_frame"] for r in recs}}
    for r in recs:
        raw = frames[r["tables_frame"]].get(r["tables_row"], {}).get(r["tables_col"])
        r["tables_cell"], r["check"] = "", ""
        if raw is None:
            r["check"] = "MISMATCH: no such cell in tables.tex"
            continue
        p, lo, hi = cell_strings(raw)
        r["tables_cell"] = "-" if p is None else p + (f" [{lo}, {hi}]" if lo is not None else "")
        v = r["value"]
        if v is None:
            r["check"] = "ok (n/a in both)" if p is None else f"MISMATCH: figure n/a, tables.tex {p}"
        elif p is None:
            r["check"] = f"MISMATCH: figure {v:.1f}, tables.tex -"
        elif f"{v:.1f}" != p:
            r["check"] = f"MISMATCH: figure {v:.1f}, tables.tex {p}"
        elif r["ci_lo"] is None:
            r["check"] = "ok"
        elif lo is None:
            r["check"] = "ok (point; tables.tex prints no CI)"
        elif (f"{r['ci_lo']:.1f}", f"{r['ci_hi']:.1f}") != (lo, hi):
            r["check"] = f"MISMATCH: CI figure [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}], tables.tex [{lo}, {hi}]"
        else:
            r["check"] = "ok"
    return recs


def write_csv(recs: list[dict], path: Path) -> None:
    cols = ["panel", "system", "metric", "value", "ci_lo", "ci_hi", "source", "tables_frame", "tables_row",
            "tables_col", "tables_cell", "check"]
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)  # noqa: E731
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in recs:
            w.writerow([fmt(r[c]) for c in cols])


def summary(recs: list[dict]) -> str:
    bad = [r for r in recs if not r["check"].startswith("ok")]
    noci = sum(r["check"] == "ok (point; tables.tex prints no CI)" for r in recs)
    lines = [f"tables.tex check: {len(recs)} plotted values, {len(recs) - len(bad)} equal their tables.tex cell, "
             f"{len(bad)} mismatch(es)."]
    if noci:
        lines.append(f"  {noci} of the equal values have a 95% CI in the figure that tables.tex does not print "
                     f"(panel (c), B1 P@2 / R@2, read from tables_paper.tex): only their points could be checked.")
    lines += [f"  MISMATCH panel ({r['panel']}) {r['system']} {r['metric']}: {r['check'][10:]}" for r in bad]
    return "\n".join(lines)


if __name__ == "__main__":
    recs = check(records(load()))
    for r in recs:
        v = "-" if r["value"] is None else f"{r['value']:.2f}"
        ci = f" [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]" if r["ci_lo"] is not None else ""
        print(f"({r['panel']}) {r['system'][:26]:26s} {r['metric'][:32]:32s} {v + ci:24s} tables: "
              f"{r['tables_cell']:18s} {r['check']}")
    print(summary(recs))
