"""C2 unified result tables (one per cohort) + data for a revised Figure 1 panel (c).

Per system: macro-F1 and CRG (A2), side / lobe / segment F1 (A3), linked-size P / R / F1 at 2 mm and nodule size-bin
agreement (B1, pooled lesion classes), each with its per-system NET; CT-FineBench from the lead tables of tables.tex
(no floor exists for it: Part D). Control row as its own row. Astra and NV-Reason-CT marked concurrent.

    python3 run_c2.py
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

A2 = json.loads((C.OUT / "A2_label_floors/a2_label_floors.json").read_text())
A3 = json.loads((C.OUT / "A3_system_floors/a3_loc.json").read_text())
B1 = json.loads((C.OUT / "B1_linked_sizes/b1_linked_sizes.json").read_text())
LOCCI = json.loads((C.SCORES / "loc/bootstrap/loc_ci.json").read_text())
_C3 = C.OUT / "C3_ctfb_null/c3_ctfb_null.json"          # CT-RATE CT-FineBench null (C3), when computed
C3 = json.loads(_C3.read_text()) if _C3.exists() else {}
TEX = (C.REPO / "combine_out/tables.tex").read_text()
LEAD = {"ctrate": r"CT-RATE --- imaging-token vs.\ symbolic arms", "inhouse": r"INHOUSE (internal German cohort"}
INHOUSE_LABEL = {"lora (CT-RATE transfer) \\emph{EN out}": "lora (CT-RATE transfer, EN out)", "Lesion (MedARC v3)": "Lesion v3 (MedARC)"}


def ctfb_from_tables(ds):
    """{system display: CTFB point} from the lead frame of tables.tex (CT-RATE CTFB, in-house CTFB-mic)."""
    t = TEX[TEX.index(LEAD[ds]):]
    t = t[:t.index(r"\end{tabular}")]
    out = {}
    for ln in t.split("\n"):
        cells = [c.strip() for c in ln.split(" & ")]
        if len(cells) < 4 or ln.startswith("\\rowcolor"):
            continue
        lab = INHOUSE_LABEL.get(cells[0], cells[0])
        val = cells[1] if ds == "ctrate" else cells[2]
        m = re.search(r"(\d+\.\d+)", val)
        if ds == "inhouse" and cells[1] in ("no", "yes") and not lab.startswith(("lora", "prompt")):
            lab = f"{lab} {'FT' if cells[1] == 'yes' else 'no-FT'}"
        if m:
            out[lab] = float(m.group(1))
    return out


def ncell(score, v, nd=1, scale=1.0):
    """score with the chance-corrected NET (%) underneath; in parentheses when its 95% CI includes 0."""
    if v is None or score is None or score != score or "net_norm" not in v:
        return "-"
    ns = 100 if scale != 1.0 or nd == 3 else 1          # label metrics / CRG are stored as fractions
    net, lo, hi = v["net_norm"] * ns, v["net_norm_ci"][0] * ns, v["net_norm_ci"][1] * ns
    n = f"{net:+.1f}\\%"
    n = f"({n})" if lo <= 0 <= hi else n
    return rf"\makecell{{{score:.{nd}f}\\\tiny {n}}}"


def main():
    out = {}
    GROUPS = {"baseline": "Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)"}
    for i, ds in enumerate(("ctrate", "inhouse")):
        ctfb = ctfb_from_tables(ds)
        rows, table, cur = [], [], None
        for key, disp, g in C.systems(ds, ("baseline", "image", "symbolic")):
            a2, a3, b1 = A2[ds]["systems"].get(key, {}), A3[ds][key], B1[ds]["systems"][key]
            L, N = b1["lesion"], b1["NOD"]
            r = {"system": disp, "key": key, "group": g, "concurrent": key in C.CONCURRENT,
                 "macro_f1": a2.get("macro_f1"), "crg": a2.get("crg"), "side": a3["side"], "lobe": a3["lobe"],
                 "seg": a3["seg"], "size_P2": L.get("P2"), "size_R2": L.get("R2"), "size_F2": L.get("F2"),
                 "nod_bin": N.get("bin"), "ctfb": ctfb.get(disp)}
            table.append(r)
            if g != cur:
                rows.append(("group", GROUPS[g])); cur = g
            m, c = r["macro_f1"], r["crg"]
            c3 = C3.get(ds, {}).get("systems", {}).get(key)
            rows.append(" & ".join([
                C.tex_escape(disp) + (r" $^{c}$" if r["concurrent"] else ""),
                ncell(100 * m["score"], m, scale=100) if m else "-", ncell(c["score"], c, nd=3) if c else "-",
                ncell(r["side"]["score"], r["side"]), ncell(r["lobe"]["score"], r["lobe"]), ncell(r["seg"]["score"], r["seg"]),
                f"{L['P2']['score']:.1f}" if "P2" in L else "-", f"{L['R2']['score']:.1f}",
                ncell(L["F2"]["score"], L["F2"]), ncell(N["bin"]["score"], N["bin"]) if "bin" in N else "-",
                ncell(c3["score"], c3) if c3 else (f"{r['ctfb']:.1f}" if r["ctfb"] is not None else "-")]) + r" \\")
        cl, ch, cs = A2[ds]["control"], LOCCI[ds]["chance"], B1[ds]["control"]
        rows.append(("control", "Control"))
        rows.append(" & ".join([r"\quad{\itshape control row: another study's reference}", f"{100 * cl['macro_f1']['score']:.1f}",
                                f"{cl['crg']['score']:.3f}", f"{ch['aware_side_F']['point']:.1f}", f"{ch['aware_lobe_F']['point']:.1f}",
                                f"{ch['aware_seg_F']['point']:.1f}", f"{cs['lesion']['P2']['score']:.1f}",
                                f"{cs['lesion']['R2']['score']:.1f}", f"{cs['lesion']['F2']['score']:.1f}",
                                f"{cs['NOD']['bin']['score']:.1f}",
                                f"{C3[ds]['control']['score']:.1f}" if ds in C3 else "-"]) + r" \\")
        out[ds] = {"systems": table, "control": {"macro_f1": cl["macro_f1"], "crg": cl["crg"],
                                                 "side": ch["aware_side_F"], "lobe": ch["aware_lobe_F"], "seg": ch["aware_seg_F"],
                                                 "size": cs["lesion"], "nod_bin": cs["NOD"].get("bin")}}
        lab = "RadBERT-18" if ds == "ctrate" else "RATE-87"
        note = (r"Each cell: score, and below it " + C.NET_DEF + r"; null $=$ the system's own reports against other "
                rf"studies' references ($K{{=}}100$ derangements); NET\% in parentheses when its 95\% CI (patient bootstrap "
                rf"$B{{=}}1000$) includes 0. mac-F1/CRG: {lab} labels (A2). "
                rf"Side/lobe/segment: finding-aware localization F1 (A3). Linked sizes: pooled nodule/mass, lymph node, "
                rf"opacity sizes linked to their finding, matched within 2\,mm (B1); bin $=$ nodule size-bin agreement. "
                + (r"CTFB: CT-FineBench micro, null from one derangement (C3). " if ds in C3 else
                 r"CTFB from the lead table (no floor computed). ") + r"$^{c}$ concurrent work."
                + (C.INHOUSE_IMG_NOTE if ds == "inhouse" else ""))
        title = ("C2 --- unified table with per-system floors, CT-RATE ($n{=}1{,}564$)" if ds == "ctrate"
                 else r"C2 --- unified table with per-system floors, in-house ($n{\approx}2{,}951$)")
        tex = C.frame(title, ["system", "mac-F1", "CRG", "side F1", "lobe F1", "seg F1", "size P@2", "size R@2",
                              "size F1@2", "nod.\\ bin", "CTFB"], rows, note, height="7.4cm")
        C.write_frame("C2_unified", tex, f"frame{i + 1}.tex")
    # Figure 1 panel (c): linked-size precision vs recall with the floors (CT-RATE first, in-house too)
    with open(HERE / "fig1c_linked_size_pr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cohort", "system", "group", "concurrent", "P2", "P2_lo", "P2_hi", "R2", "R2_lo", "R2_hi",
                    "null_P2", "null_R2", "F2", "F2_net", "F2_net_lo", "F2_net_hi"])
        for ds in ("ctrate", "inhouse"):
            for r in out[ds]["systems"]:
                P, R, F = r["size_P2"], r["size_R2"], r["size_F2"]
                w.writerow([ds, r["system"], r["group"], int(r["concurrent"]),
                            *(["", "", ""] if P is None else [f"{P['score']:.2f}", f"{P['ci'][0]:.2f}", f"{P['ci'][1]:.2f}"]),
                            f"{R['score']:.2f}", f"{R['ci'][0]:.2f}", f"{R['ci'][1]:.2f}",
                            "" if P is None or "null" not in P else f"{P['null']:.2f}", f"{R['null']:.2f}",
                            f"{F['score']:.2f}", f"{F['net']:.2f}", f"{F['net_ci'][0]:.2f}", f"{F['net_ci'][1]:.2f}"])
            c = out[ds]["control"]["size"]
            w.writerow([ds, "control row", "control", 0, f"{c['P2']['score']:.2f}", f"{c['P2']['ci'][0]:.2f}",
                        f"{c['P2']['ci'][1]:.2f}", f"{c['R2']['score']:.2f}", f"{c['R2']['ci'][0]:.2f}",
                        f"{c['R2']['ci'][1]:.2f}", "", "", f"{c['F2']['score']:.2f}", "", "", ""])
    (HERE / "c2_unified.json").write_text(json.dumps(out, indent=1))
    print("C2 tables + fig1c data written")


if __name__ == "__main__":
    main()
