#!/usr/bin/env python3
"""Table rows for the refitted text route (dev-split probes), in the format of the mirror's tables.

Rows: t2_results_ct.tex (Template, Prompted writer, Trained writer), t3_results_ih.tex (Template --, Prompted writer no,
Trained writer no; and Trained writer yes once text_route/dev_split_probes/inhouse_finetune has scored symbolic_lora_trainprobe),
app_size_errors.tex (the same rows, CT-RATE and in-house blocks).

Cell = value with its gain over the system's own chance level, (score - chance) / (100 - chance) = results.json
net_norm, as the tables; dagger (gainnc) when the gain's CI includes 0. Every CI is patient-level (common.boot_weights,
B 1000, seed 20261007): the paper_metrics families were scored after 2026-12-02, when the scorers switched to patient
draws; CT-FineBench (both cohorts) and the CT-RATE writers' chunk-union findings and CRG come from patient_level.json
(patient_level_devprobe.py). Macro-F1 and CRG on CT-RATE: the template truncated, the two writers chunk-union (as t2).
Not written: bold marks (best in column) are left to whoever edits the table.

    python3 make_rows.py                         -> text_route/dev_split_probes/rows/{t2_rows.tex,t3_rows.tex,size_errors_rows.tex,values.csv}
    python3 make_rows.py --patch <dir>           also writes patched copies of the three tables to <dir>/tables/
"""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; EB = R / "runs/external_baselines"
PM = EB / "inhouse_rerun/paper_metrics"; SC = EB / "ci/scores"; CI = EB / "ci"
MIRROR = R / "texwerk_mirror/report_genertion"
CT = [("Template", "sym_raw_devprobe", False), ("Prompted writer", "sym_prompt_2b_devprobe", True),
      ("Trained writer", "sym_lora2b_clf_n22914_devprobe", True)]
IH = [("Template", "--", "symbolic_raw_devprobe", r"Template"), ("Prompted writer", "no", "symbolic_prompt_devprobe", r"Prompted writer"),
      ("Trained writer", "no", "symbolic_ctrate_noft_devprobe", r"\nm{Trained writer\\(no FT)}"),
      ("Trained writer", "yes", "symbolic_lora_trainprobe", r"\nm{Trained writer\\(FT)}")]


def jl(p):
    return json.loads(Path(p).read_text())


def f1(x):
    s = f"{x:.1f}"
    return "\\ensuremath{-}" + s[1:] if s.startswith("-") else s   # as the tables print negative gains


def cell(v, lo, hi, gain=None, gain_lo=None):
    if gain is None:
        return f"\\cival{{{f1(v)}}}{{{f1(lo)}}}{{{f1(hi)}}}"
    g = "gainnc" if (gain_lo is not None and gain_lo <= 0) or gain <= 0 else "gain"
    return f"\\cival{{\\{g}{{{f1(v)}}}{{{f1(gain)}}}}}{{{f1(lo)}}}{{{f1(hi)}}}"


def m100(x):
    return x * 100 if x is not None and abs(x) <= 1.0001 else x


def from_metric(d, ci_key, scale100=False):
    s = (lambda x: x * 100) if scale100 else (lambda x: x)
    ci = d[ci_key]; nn = d.get("net_norm_ci")
    return dict(v=s(d["score"]), lo=s(ci[0]), hi=s(ci[1]), gain=d["net_norm"] * 100 if scale100 else d["net_norm"],
                gain_lo=(nn[0] * 100 if scale100 else nn[0]) if nn else None, null=s(d["null"]))


def kappa(v, null):
    return 100 * (v - null) / (100 - null)


PL = jl(HERE / "patient_level.json") if (HERE / "patient_level.json").exists() else {}   # patient_level_devprobe.py


def system(ds, stem, chunk=False):
    """every CI patient-level: results.json families (scored after 2026-12-02 with common.boot_weights) and, from
    patient_level.json, CT-FineBench (both cohorts) and the CT-RATE writers' chunk-union labels"""
    sy = next(iter(jl(PM / f"{'ct' if ds == 'ct' else 'ih'}_{stem}/results.json")["systems"].values()))
    L, loc, sz = sy["labels"], sy["location"], sy["sizes"]
    out = {}
    if chunk:
        ch = PL["ct_chunk"][stem]                          # A2.run_system on per_scan_chunk (as the lead table)
        out["macro"] = from_metric(ch["macro_f1"], "score_ci", scale100=True)
        out["crg"] = from_metric(ch["crg"], "score_ci", scale100=ch["crg"]["score"] <= 1)
    else:
        out["macro"] = from_metric(L["macro_f1"], "score_ci", scale100=True)
        out["crg"] = from_metric(L["crg"], "score_ci", scale100=L["crg"]["score"] <= 1)
    if ds == "ct":
        e = PL["ct_ctfb"][stem]                            # tools.c3_entry: score, own null, gain, all patient-level
        out["ctfb"] = dict(v=e["score"], lo=e["score_ci"][0], hi=e["score_ci"][1], gain=e["net_norm"],
                           gain_lo=e["net_norm_ci"][0], null=e["null"])
    else:
        m = PL["ih_ctfb"][stem]["micro"]
        out["ctfb"] = dict(v=m["point"], lo=m["ci_lo"], hi=m["ci_hi"], gain=None, gain_lo=None, null=None)
    for k, n in (("side", "side"), ("lobe", "lobe"), ("seg", "seg")):
        out[k] = from_metric(loc[n], "score_ci")
    for k, n in (("P", "P2"), ("R", "R2"), ("F1", "F2")):
        out[k] = from_metric(sz["lesion"][n], "ci")
    out["bin"] = from_metric(sz["NOD"]["bin"], "ci")
    b = sy["breakdown"]["lesion"]; sh = b["shares"]
    out["_sizes"] = dict(n_ref=b["n_reference"], n_gen=b["n_generated"],
                         **{k: (sh[k]["v"], sh[k]["lo"], sh[k]["hi"]) for k in ("recovered", "stated_but_off", "not_stated",
                                                                               "confirmed", "contradicted", "no_reference")})
    return out


COLS = ["macro", "crg", "ctfb", "side", "lobe", "seg", "P", "R", "F1", "bin"]


def row(name, vals, ft=None):
    cells = [cell(vals[c]["v"], vals[c]["lo"], vals[c]["hi"], vals[c]["gain"], vals[c]["gain_lo"]) for c in COLS]
    return " & ".join([name] + ([ft] if ft else []) + cells) + " \\\\"


def size_row(label, s):
    def c(k):
        v, lo, hi = s[k]; return f"\\cival{{{f1(v)}}}{{{f1(lo)}}}{{{f1(hi)}}}"
    n = lambda x: f"{x:,}".replace(",", "{,}")
    return " & ".join([label, n(s["n_ref"]), c("recovered"), c("stated_but_off"), c("not_stated"), n(s["n_gen"]),
                       c("confirmed"), c("contradicted"), c("no_reference")]) + " \\\\"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--patch"); a = ap.parse_args()
    out = HERE / "rows"; out.mkdir(exist_ok=True)
    t2, t3, se_ct, se_ih, flat = [], [], [], [], []
    for name, stem, chunk in CT:
        v = system("ct", stem, chunk); t2.append((name, row(name, v))); se_ct.append((name, size_row(name, v["_sizes"])))
        flat += [("CT-RATE", name, stem, c, v[c]["v"], v[c]["lo"], v[c]["hi"], v[c]["gain"]) for c in COLS]
    for name, ft, stem, label in IH:
        if not (PM / f"ih_{stem}/results.json").exists():
            print(f"skip in-house {name} ({ft}): {stem} not scored yet"); continue
        v = system("ih", stem); t3.append(((name, ft), row(name, v, ft))); se_ih.append((label, size_row(label, v["_sizes"])))
        flat += [("in-house", f"{name} ({ft})", stem, c, v[c]["v"], v[c]["lo"], v[c]["hi"], v[c]["gain"]) for c in COLS]
    (out / "t2_rows.tex").write_text("\n".join(r for _, r in t2) + "\n")
    (out / "t3_rows.tex").write_text("\n".join(r for _, r in t3) + "\n")
    (out / "size_errors_rows.tex").write_text("% CT-RATE\n" + "\n".join(r for _, r in se_ct) + "\n% in-house\n" + "\n".join(r for _, r in se_ih) + "\n")
    with open(out / "values.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cohort", "system", "stem", "metric", "value", "ci_lo", "ci_hi", "gain_over_own_chance"])
        for r in flat:
            w.writerow([*r[:4], *(None if x is None else round(x, 2) for x in r[4:])])
    print(f"rows -> {out}")
    if a.patch:
        dst = Path(a.patch) / "tables"; dst.mkdir(parents=True, exist_ok=True)
        for p in (MIRROR / "tables").glob("*.tex"):
            shutil.copy(p, dst / p.name)
        # t2: replace the three text-route rows
        txt = (dst / "t2_results_ct.tex").read_text().splitlines()
        for name, r in t2:
            i = [k for k, l in enumerate(txt) if l.startswith(f"{name} & ")]; assert len(i) == 1, name; txt[i[0]] = r
        (dst / "t2_results_ct.tex").write_text("\n".join(txt) + "\n")
        txt = (dst / "t3_results_ih.tex").read_text().splitlines()
        for (name, ft), r in t3:
            i = [k for k, l in enumerate(txt) if re.match(rf"{re.escape(name)} & {re.escape(ft)} &", l)]; assert len(i) == 1, (name, ft); txt[i[0]] = r
        (dst / "t3_results_ih.tex").write_text("\n".join(txt) + "\n")
        txt = (dst / "app_size_errors.tex").read_text().splitlines()
        cut = next(k for k, l in enumerate(txt) if "1{,}247" in l)          # first in-house row
        for block, rows in ((range(0, cut), se_ct), (range(cut, len(txt)), se_ih)):
            for label, r in rows:
                i = [k for k in block if txt[k].startswith(label + " & ")]; assert len(i) == 1, label; txt[i[0]] = r
        (dst / "app_size_errors.tex").write_text("\n".join(txt) + "\n")
        print(f"patched tables -> {dst}")


if __name__ == "__main__":
    main()
