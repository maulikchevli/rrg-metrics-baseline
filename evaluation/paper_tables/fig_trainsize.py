"""Appendix figure: CT-RATE training pairs against macro-F1 and lobe F1, image-token route and text route.

macro-F1: A2 (per-study RadBERT labels, 95% CI); the image route's 736-12,000 rows have no per-study labels, so their
macro-F1 is the aggregate value of runs/eval_*_scaleN<n>_fullval_metrics.json (same 1,564 studies, no CI). The text
route's points all use truncated labels (the full-size point is therefore 52.7, not the chunk-union 52.6 of the main
table). lobe F1: A3 (95% CI). Dashed: the report of another patient. Writes figs/trainsize.{pdf,png},
figs/trainsize_values.csv and tables/app_fig_trainsize.tex.

    python3 fig_trainsize.py
"""
from __future__ import annotations

import csv
import json
import sys

import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mplconfig"))
import config as K  # noqa: E402
import data as D  # noqa: E402

sys.path.insert(0, str(K.REPO / "evaluation/main_figure"))
import figstyle as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

C = K.C
ROUTE = {"image": ("Image tokens, Lesion pool", "o"), "text": ("Text, Trained writer", "s")}


def points():
    out = []
    for route, ser in K.scale_series().items():
        for key, n in ser:
            a2 = D.m_frac(D.A2["ctrate"]["systems"].get(key, {}).get("macro_f1"))
            src = "A2"
            if a2 is None and key in D.SPREAD.get("scale", {}):
                a2, src = D.SPREAD["scale"][key]["macro"], "label_scale.py per-study labels (spread.py)"
            if a2 is None:
                d = json.loads(open(str(C.IMG_SCALE_METRICS).format(n)).read())
                a2, src = {"v": 100 * d["radbert_ct"]["macro_f1"], "lo": None, "hi": None}, "scaleN metrics (no CI)"
            lobe = D.m_pct(D.A3["ctrate"][key]["lobe"])
            out.append({"route": route, "key": key, "pairs": n, "macro": a2, "macro_src": src, "lobe": lobe})
    return out


def main():
    P = points()
    ctl = D.control("ctrate")
    S.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(S.COLUMN_WIDTH_IN, 1.95), constrained_layout=True)
    for ax, (m, title) in zip(axes, (("macro", "Macro-F1"), ("lobe", "Lobe F1"))):
        for route, (lab, mk) in ROUTE.items():
            pts = [p for p in P if p["route"] == route]
            col = S.GROUPS[route]["color"]
            xs, ys = [p["pairs"] for p in pts], [p[m]["v"] for p in pts]
            ax.plot(xs, ys, color=col, lw=1.0, marker=mk, ms=3.2, label=lab, zorder=3)
            for p in pts:
                if D.ok(p[m].get("lo")):
                    ax.plot([p["pairs"]] * 2, [p[m]["lo"], p[m]["hi"]], color=col, lw=0.8, zorder=2)
        ax.axhline(ctl[m]["v"], color=S.MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(700, ctl[m]["v"] + 0.8, "another patient", color=S.MUTED, fontsize=7, va="bottom", ha="left")
        ax.set_xscale("log")
        ax.set_xticks([736, 2884, 6000, 12000, 23985])
        ax.set_xticklabels(["736", "2.9k", "6k", "12k", "24k"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=7, color=S.INK, loc="left", pad=2)
        ax.grid(axis="y", color=S.GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("training pairs")
        lo = min([ctl[m]["v"]] + [p[m]["lo"] if D.ok(p[m].get("lo")) else p[m]["v"] for p in P])
        hi = max(p[m]["hi"] if D.ok(p[m].get("hi")) else p[m]["v"] for p in P)
        ax.set_ylim(5 * int(lo / 5) - 2, hi + 3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=2, frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.2)
    S.save(fig, "trainsize", outdir=K.HERE / "figs")
    with open(K.HERE / "figs/trainsize_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["route", "system key", "training pairs", "macro-F1", "lo", "hi", "macro-F1 source", "lobe F1", "lo", "hi"])
        for p in P:
            w.writerow([p["route"], p["key"], p["pairs"], *(f"{p['macro'][k]:.2f}" if D.ok(p["macro"][k]) else "" for k in
                                                          ("v", "lo", "hi")), p["macro_src"],
                        *(f"{p['lobe'][k]:.2f}" for k in ("v", "lo", "hi"))])
        w.writerow(["control", "another study's reference", "", f"{ctl['macro']['v']:.2f}", "", "", "A2",
                    f"{ctl['lobe']['v']:.2f}", "", ""])
    full = {route: ser[-1][1] for route, ser in K.scale_series().items()}
    cap = (r"Macro-F1 and lobe F1 against CT-RATE training pairs, same recipe: image-token route (Lesion pool) and text "
           rf"route (Trained writer; full sets {full['image']:,} and {full['text']:,} pairs). Bars: 95\% CI. Dashed: "
           r"report of another patient. Text-route labels are read from the first part of each report.")
    (K.HERE / "tables/app_fig_trainsize.tex").write_text("\n".join([
        r"\begin{figure}[t]", r"\centering", r"\includegraphics[width=\columnwidth]{figs/trainsize}",
        rf"\caption{{{cap}}}", r"\label{fig:app-trainsize}", r"\end{figure}", ""]))
    print("figure written:", ", ".join(f"{p['route']} {p['pairs']}: {p['macro']['v']:.1f} / {p['lobe']['v']:.1f}" for p in P))


def count_list(ns):
    s = [f"{n:,}" for n in ns]
    return ", ".join(s[:-1]) + " and " + s[-1]


if __name__ == "__main__":
    main()
