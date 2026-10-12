"""Write the report-based in-house measurement (E2) into the in-house lead frame of combine_out/tables.tex.

    python3 apply_tables.py [tables.tex]

Only the mP / mR / mF1 / MAE cells of the in-house lead rows, the bold marks of those four columns and one footnote
sentence change. Idempotent; build_pdf.sh runs it, so it can be re-applied after any rebuild or row edit. Image rows:
the values of the version the row currently shows (pre-fix mirrored-token run or the *_imgfix re-run), recognised from
the row's own RATE-87 mac-F1 and CTFB-mic cells; a row matching neither is left unchanged and reported.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

TEX = Path(sys.argv[1]) if len(sys.argv) > 1 else C.REPO / "combine_out/tables.tex"
E2 = json.loads((HERE / "e2_report_measurement.json").read_text())["systems"]
SRC_BOOT = C.SRC_CI / "bootstrap"
LABEL = {"CT-CHAT": "inhouse_ct_chat", "Merlin": "inhouse_merlin", "NV-Reason-CT": "inhouse_nvreason", "Astra": "inhouse_astra",
         "MedARC (4B)": "inhouse_medarc", "Ker-VLJEPA-3B": "inhouse_ker_vljepa", "raw-fixed (template)": "symbolic_raw_fixed_ofix",
         r"lora (CT-RATE transfer) \emph{EN out}": "symbolic_ctrate_noft_full_ofix",
         "prompt-fixed (2B, sampled)": "symbolic_prompt_fixed_s_ofix", "lora-fixed (2B FT)": "symbolic_lora_fixed_ofix",
         "Global (Perceiver)": "inhouse_global", "Anatomical (MedARC)": "inhouse_anat", "Lesion (MedARC v3)": "inhouse_lesion"}
OLD_NOTE = (r"\textbf{mP here $=$ 1$-$fabrication} (looser than CT-RATE's matched-GT; within-table only); mR $=$ meas-rec; "
            r"mF1 $=$ harmonic.")
NEW_NOTE = (r"\textbf{Measurement against the radiologist report}: every mm/cm number of the generated report matched "
            r"one-to-one to the report's numbers within $\max(1\,$mm$, 10\%)$; \textbf{mP} $=$ matched$/$emitted, "
            r"\textbf{mR} $=$ matched$/$the report's numbers, mF1 $=$ harmonic, MAE (mm) over matched pairs, bounded by "
            r"the tolerance and not ranked. No finding types and no chance floor: for claims use the finding-linked sizes "
            r"with per-system floors (story-check frames B1/C2).")


def num(cell):
    m = re.search(r"(-?\d+\.\d+)", cell or "")
    return float(m.group(1)) if m else None


def version_points(arm):
    """{'prefix'|'imgfix': (macF1, CTFB-mic)} points as printed in the lead table"""
    out = {}
    try:
        r = json.loads((SRC_BOOT / "inhouse_rate87_ci.json").read_text())[f"inhouse_{arm}"]["macro_f1"]["point"]
        t = json.loads((SRC_BOOT / "inhouse_ctfb_ci.json").read_text())[f"inhouse_{arm}"]["micro"]["point"]
        out["prefix"] = (round(100 * r, 1), round(t, 1))
    except (KeyError, FileNotFoundError):
        pass
    v = C.IMGFIX.get(f"inhouse_{arm}")          # active re-run only (no-FT; FT once the 12-epoch re-run is final)
    if v is None:
        return out
    b = C.IMGFIX_CI / v / "bootstrap"
    try:
        r = json.loads((b / "inhouse_rate87_ci.json").read_text())[f"inhouse_{v}"]["macro_f1"]["point"]
        t = json.loads((b / "inhouse_ctfb_ci.json").read_text())[f"inhouse_{v}"]["micro"]["point"]
        out["imgfix"] = (round(100 * r, 1), round(t, 1))
    except (KeyError, FileNotFoundError):
        pass
    return out


def cells(v):
    def mk(x, nd):
        if x is None or x["point"] is None:
            return "-"
        return rf"\makecell{{{x['point']:.{nd}f}\\\tiny[{x['ci'][0]:.{nd}f},{x['ci'][1]:.{nd}f}]}}"
    f1 = v["mF1"]["point"]
    return [mk(v["mP"], 1), mk(v["mR"], 1), "-" if f1 is None else f"{f1:.1f}", mk(v["MAE"], 2)]


def bold(cell):
    if cell == "-":
        return cell
    if cell.startswith(r"\makecell{"):
        return re.sub(r"^\\makecell\{([-\d.]+)", r"\\makecell{\\textbf{\1}", cell)
    return rf"\textbf{{{cell}}}"


def main():
    t = TEX.read_text()
    i = t.index(r"in-house (internal German cohort")
    j = t.index(r"\end{tabular}", i)
    lines = t[i:j].split("\n")
    rows, report = {}, []
    for n, ln in enumerate(lines):
        c = ln.split(" & ")
        lab = re.sub(r"\s*\\emph\{pre-fix\}", "", c[0]).strip() if len(c) == 13 else ""
        if len(c) != 13 or ln.startswith("\\rowcolor") or lab not in LABEL:
            continue
        key = LABEL[lab]
        if key in ("inhouse_global", "inhouse_anat", "inhouse_lesion"):
            arm = f"{key[4:]}_{'ft' if c[1] == 'yes' else 'noft'}"
            pts = (num(c[4]), num(c[2]))
            ver = [k for k, v in version_points(arm).items() if v == pts]
            if len(ver) != 1:
                report.append(f"UNCHANGED {c[0]} {c[1]}: row matches {ver or 'neither version'} ({pts})")
                continue
            key = f"inhouse_{arm}_{ver[0]}"
        v = E2[key]
        c[9:13] = cells(v)
        c[12] = c[12] + (r" \\" if not c[12].endswith(r"\\") else "")
        rows[n] = (c, v)
        report.append(f"{c[0][:24]:24s} {c[1]:3s} <- {key}")
    # re-bold mP / mR / mF1 (highest) and MAE (lowest) over the system rows
    for col, f, best in ((9, "mP", max), (10, "mR", max), (11, "mF1", max)):       # MAE not ranked
        vals = {n: v[f]["point"] for n, (c, v) in rows.items() if v[f]["point"] is not None}
        if vals:
            b = best(vals.values())
            for n, (c, v) in rows.items():
                cell = c[col].replace(r" \\", "") if col == 12 else c[col]
                if vals.get(n) is not None and round(vals[n], 2 if f == "MAE" else 1) == round(b, 2 if f == "MAE" else 1):
                    cell = bold(cell)
                c[col] = cell + (r" \\" if col == 12 else "")
    for n, (c, v) in rows.items():
        lines[n] = " & ".join(c)
    new = t[:i] + "\n".join(lines) + t[j:]
    if OLD_NOTE in new:
        new = new.replace(OLD_NOTE, NEW_NOTE)
    new = re.sub(r"\\textbf\{Measurement against the radiologist report\}.*?story-check frames B1/C2\)\.", lambda m: NEW_NOTE, new, count=1)
    i2 = new.index(r"in-house (internal German cohort")
    j2 = new.index(r"\end{frame}", i2)
    new = new[:i2] + new[i2:j2].replace("(ceiling excluded; MAE lowest;", "(ceiling excluded; MAE not ranked;") + new[j2:]
    if new != t:
        TEX.write_text(new)
    print("\n".join(report))
    print("footnote:", "updated" if NEW_NOTE in new else "NOT FOUND")


if __name__ == "__main__":
    main()
