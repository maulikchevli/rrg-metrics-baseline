#!/usr/bin/env python
"""Figure 1 (first-page teaser, one ACL column, CT-RATE), drawn from combine_out/tables_paper.tex (checked against tables.tex).

(a) Macro-F1 per system: the system's symbol with its 95% CI and the value on top. The axis starts at 10.
(b) Side (filled) and lobe (open) F1 per system, same x order as (a).
(c) Finding-linked sizes (story check B1: nodule/mass, lymph node and opacity sizes tied to their finding, matched
    within 2 mm): precision vs. recall with 95% study-bootstrap CIs; NV-Reason-CT states no sizes (its cross at 0, 0).
Every system keeps one symbol in all panels; the key above (a) is the only place the names are written, under their
family (published in grey, our two routes in two colours). The control, another patient's report scored as the
prediction, is dashed in every panel (lines in (a) and (b), a crosshair through its point in (c)) and named once, in
the legend in (c).

figdata.py reads the values. Next to the figure this script writes <stem>_values.csv (every plotted value, its source
and its tables.tex cell), <stem>_check.txt (the comparison with tables.tex; a mismatch is reported, never fixed) and
<stem>_caption.txt (a caption draft filled from the data).

    python make_main_figure.py                  # -> main_figure.pdf / .png / _values.csv / _check.txt / _caption.txt
    python make_main_figure.py --labels         # (c) with name labels as well (leader lines where crowded)
    python make_main_figure.py --outdir dir --stem name --height-cm 9.5
"""
from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import figstyle as fs  # first: sets the Agg backend
import figdata

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox

# Vertical layout (inches): fixed bands; the three plot areas share the rest of the height.
DEFAULT_HEIGHT_CM = 9.5
TOP_PAD = 0.03  # above the key
GAP_KA = 0.15  # key -> (a): the letter of (a) and its top tick label
GAP_AB = 0.16  # between (a) and (b): the letter of (b)
GAP_BC = 0.16  # between (b) and (c): the letter of (c)
KEY_ROW = 8.2  # pt per key row
KEY_PAD = 3.0  # pt above and below the key rows
KEY_GAP = (7.0, 13.0)  # pt between the two columns of published systems / before our systems
SC_AXIS = 0.32  # tick labels + x-label under (c)
SHARES = (0.26, 0.26, 0.48)  # flexible height: (a), (b), (c); (a) as low as (b)
Y0_A = 10  # bottom of (a): every macro-F1 is above it
GRID_A = True  # grid lines in (a) as in (b)
# Horizontal margins (inches); the right one holds the labels of the dashed control lines in (a) and (b).
LEFT, RIGHT = 0.37, 0.25

GROUP_GAP = 0.5  # extra slots between families in (a) and (b)
MARKER = 3.9  # pt, (c)
MARKER_A = 3.6  # pt, (a)
KEY_MARKER = 3.7  # pt, key
# One symbol per system, shared by (b) and (c); size factors give the shapes about equal visual weight.
SYMBOLS = {
    "astra": ("*", 1.5), "nvreason_ct": ("X", 1.15), "adaragct_8b": ("P", 1.15), "radagent": ("v", 1.2),
    "reg2rg_authors": ("<", 1.2), "medgemma15_4b": ("h", 1.08), "medarc": ("p", 1.12), "clinfusion_8b": (">", 1.2),
    "ct_chat": ("d", 1.15), "medarc_lesion_v3": ("o", 1.0), "sym_raw_ofix": ("s", 0.88),
    "sym_prompt_2b_ofix": ("^", 1.2), "sym_lora2b_clf_n22914_ofix": ("D", 0.88),
    "ker_vljepa_3b": (MPath.unit_regular_star(4, innerCircle=0.4), 1.45),  # four-point star
}
LOC_MARKER = 3.4  # pt, (b)
# (b): the grains from coarse to fine as full, half and no fill, in the system's symbol and family colour;
# field, legend label, fill, label of its dashed control line. Segment F1 is left out for now; to bring it back add
# ("seg", "Segment", "none", "seg.") and make lobe "half".
LOC_LEVELS = [("side", "Side", "full", "side"), ("lobe", "Lobe", "none", "lobe")]
CONTROL_STYLE = dict(color=fs.MUTED, lw=0.7, ls=(0, (2.6, 1.7)))
FS = fs.FONT_SIZES["label"]  # 7 pt: ticks and axis labels
FS_KEY = fs.FONT_SIZES["key"]  # the key and the legends
FS_NOTE = fs.FONT_SIZES["note"]  # value labels, notes, names of the control lines
FS_LETTER = fs.FONT_SIZES["panel"]
HALO = [patheffects.withStroke(linewidth=1.8, foreground=fs.SURFACE)]


def collect(d: dict):
    """Systems by family (published ranked by macro-F1, ours in table order) and the control."""
    ordered = []
    for g in fs.GROUP_ORDER:
        members = [s for s in d["systems"] if s["family"] == g]
        if g == "published":
            members.sort(key=lambda s: s["macro_f1"][0], reverse=True)
        if members:
            ordered.append((g, members))
    return ordered, d["control"]


def style_axes(ax, xgrid: bool, ygrid: bool):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(fs.MUTED)
        ax.spines[side].set_linewidth(0.5)
    ax.tick_params(colors=fs.INK_2, labelsize=FS, length=2, width=0.5, pad=1.5)
    if xgrid:
        ax.xaxis.grid(True, color=fs.GRID, lw=0.45)
    if ygrid:
        ax.yaxis.grid(True, color=fs.GRID, lw=0.45)
    ax.set_axisbelow(True)


def method_axis(ordered):
    """x position of every system (families separated by a gap) and the shared x-limits of (a) and (b)."""
    xs, x = {}, 0.0
    for gi, (_, members) in enumerate(ordered):
        if gi:
            x += GROUP_GAP
        for s in members:
            xs[s["key"]] = x
            x += 1.0
    return xs, (-0.7, x - 0.4)  # left: room between the y-axis and the first value label


def method_ticks(ax, ordered, xs, xlim, names: bool):
    ax.set_xlim(*xlim)
    entries = [s for _, members in ordered for s in members]
    ax.set_xticks([xs[s["key"]] for s in entries])
    if names:
        ax.set_xticklabels([s["label"] for s in entries], rotation=NAME_ROTATION, ha="right", rotation_mode="anchor",
                           fontsize=FS, color=fs.INK)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0, pad=2.0)


def fit_ylabel(fig, ax, labels: list[str]):
    """The first y-label that fits the axes height."""
    renderer = fig.canvas.get_renderer()
    for text in labels:
        ax.set_ylabel(text, fontsize=FS, color=fs.INK_2, labelpad=2)
        if ax.yaxis.label.get_window_extent(renderer).height <= ax.get_window_extent(renderer).height:
            return
    # the last one stays even if it does not fit


def mark(ax, x, y, s, g, size, fill="full", **kw):
    """The system's symbol, filled ('full'), half-filled ('half') or open ('none') in the family colour; the empty
    part white, the outline in the family's ink colour (ours: a white ring around a full marker). A half is the left
    one (the lower one for the sideways triangles), so every shape is half filled; grey halves take the darker ink."""
    marker, scale = SYMBOLS[s["key"]]
    full = fill == "full"
    edge = fs.SURFACE if full and g != "published" else fs.GROUPS[g]["ink"]
    face = {"full": fs.GROUPS[g]["color"], "none": fs.SURFACE}.get(fill, fs.GROUPS[g]["ink"])
    style = ("bottom" if marker in ("<", ">") else "left") if fill == "half" else "full"
    return ax.plot([x], [y], marker=marker, ms=size * scale, ls="none", fillstyle=style, mfc=face, mfcalt=fs.SURFACE,
                   mec=edge, mew=(0.5 if g == "published" else 0.6) if full else 0.8, clip_on=False, **kw)[0]


def width(text: str, bold: bool = False, size: float = FS) -> float:
    """Advance width (pt) of a label."""
    prop = FontProperties(family=plt.rcParams["font.sans-serif"][0], weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=prop).get_extents().x1


def key_columns(ordered):
    """The key's columns: the published systems in x order over two columns, then our systems."""
    pub = [("published", s) for g, m in ordered if g == "published" for s in m]
    ours = [(g, s) for g, m in ordered if g != "published" for s in m]
    half = (len(pub) + 1) // 2
    return [pub[:half], pub[half:], ours]


def draw_key(fig, ordered, rect):
    """The key above (a): every system's symbol and name, the only place the names are written."""
    cols = key_columns(ordered)
    ax = fig.add_axes(rect)
    w_pt, h_pt = rect[2] * fig.get_figwidth() * 72, rect[3] * fig.get_figheight() * 72
    ax.set_xlim(0, w_pt)
    ax.set_ylim(h_pt, 0)
    ax.axis("off")
    widths = [max(KEY_MARKER + 3.0 + width(s["label"], size=FS_KEY) for _, s in col) for col in cols]
    gaps = [KEY_GAP[0], KEY_GAP[1]]
    x = (w_pt - sum(widths) - sum(gaps)) / 2
    pad = 4.0  # a light frame, so the key reads as one box
    ax.add_patch(FancyBboxPatch((x - pad, 0.6), sum(widths) + sum(gaps) + 2 * pad, h_pt - 1.2,
                                boxstyle="round,pad=0,rounding_size=2.5", facecolor="none", edgecolor=fs.GRID,
                                linewidth=0.6, zorder=1))
    for i, (col, w) in enumerate(zip(cols, widths)):
        for r, (g, s) in enumerate(col):
            y = KEY_PAD + (r + 0.5) * KEY_ROW
            mark(ax, x + KEY_MARKER / 2 + 0.3, y, s, g, KEY_MARKER, zorder=4)
            ax.text(x + KEY_MARKER + 3.0, y, s["label"], ha="left", va="center", fontsize=FS_KEY, color=fs.INK)
        x += w + (gaps[i] if i < len(gaps) else 0)
    return ax


def control_label(ax, y: float, text: str):
    """Name of a dashed control line, just right of the axes."""
    ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(2.5, 0), textcoords="offset points",
                ha="left", va="center", fontsize=FS_NOTE, color=fs.INK_2, annotation_clip=False)


def _overlap(a: Bbox, b: Bbox) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


# --------------------------------------------------------------------------- (a)
def _ink(text: str, size: float = FS_NOTE) -> Bbox:
    """Ink extent (points, baseline at y = 0) of a label: the glyphs only, without the font's line height."""
    return TextPath((0, 0), text, size=size, prop=FontProperties(family=plt.rcParams["font.sans-serif"][0])).get_extents()


def stack_labels(fig, ax, labels, obstacles, bars, near, pad_pt=0.7, gap_pt=(1.4, 0.6), levels=21,
                 shifts=(1, 2, 3, 3.5), beside_pt=4.5):
    """Position (display px: baseline, centre x, ink box) of each value label: right above its whisker, lifted where
    it would touch the label of a neighbouring system or an obstacle, or under its symbol, where it may move sideways.
    A label under a symbol, level with a symbol in `near` (the neighbours' symbols) and closer to it than 4.5 pt would
    read as that symbol's label. Dynamic programme over the labels from left to right (only neighbours can touch): a
    lift costs 6 plus its size in quarter label heights, the place under the symbol 5, a sideways point 1, a label
    beside another symbol 4, a collision 1e6."""
    k = fig.dpi / 72.0
    gx, gy = gap_pt[0] * k, gap_pt[1] * k
    both = [0.0] + [d * s for s in shifts for d in (1, -1)]
    cands, unit, low = [], [], []
    for i, lab in enumerate(labels):
        ink = _ink(lab["text"])
        x = ax.transData.transform((lab["x"], 0))[0]
        above = ax.transData.transform((0, lab["base"]))[1] + pad_pt * k - ink.y0 * k
        under = ax.transData.transform((0, lab["floor"]))[1] - pad_pt * k - ink.y1 * k
        step = 0.25 * ink.height * k
        opts = [(above + j * step, 0.0, 6 + j if j else 0, False) for j in range(levels)]
        opts += [(under, dx, 5 + abs(dx), True) for dx in both]
        cands.append([(y, x + dx * k, Bbox.from_extents(x + (dx - ink.width / 2) * k, y + ink.y0 * k,
                                                        x + (dx + ink.width / 2) * k, y + ink.y1 * k))
                      for y, dx, *_ in opts])
        unit.append([o[2] for o in opts])
        low.append([o[3] for o in opts])

    def hit(a: Bbox, b: Bbox) -> bool:
        return a.x0 < b.x1 + gx and b.x0 < a.x1 + gx and a.y0 < b.y1 + gy and b.y0 < a.y1 + gy

    def touches_bar(i, bb):
        g = 0.5 * k
        return any(bb.x0 < b.x1 + g and b.x0 < bb.x1 + g and bb.y0 < b.y1 + g and b.y0 < bb.y1 + g
                   for j, b in enumerate(bars) if j != i)

    def beside(i, bb):
        return any(bb.y0 < m.y1 and m.y0 < bb.y1 and max(m.x0 - bb.x1, bb.x0 - m.x1) < beside_pt * k for m in near[i])

    def blocked(i, bb):
        return any(hit(bb, o) for o in obstacles) or touches_bar(i, bb)

    unary = [[u + 4 * (lo and beside(i, c[2])) + 1e6 * blocked(i, c[2]) for u, c, lo in zip(unit[i], cands[i], low[i])]
             for i in range(len(cands))]
    cost, back = [unary[0]], [[0] * len(cands[0])]
    for i in range(1, len(cands)):
        row, brow = [], []
        for j, c in enumerate(cands[i]):
            prev = [cost[-1][p] + 1e6 * hit(cands[i - 1][p][2], c[2]) for p in range(len(cands[i - 1]))]
            p = min(range(len(prev)), key=prev.__getitem__)
            row.append(prev[p] + unary[i][j])
            brow.append(p)
        cost.append(row)
        back.append(brow)
    j = min(range(len(cost[-1])), key=cost[-1].__getitem__)
    choice = [j]
    for i in range(len(cands) - 1, 0, -1):
        j = back[i][j]
        choice.append(j)
    placed = [cands[i][c] for i, c in enumerate(reversed(choice))]
    if os.environ.get("FIG_DEBUG"):
        for i, c in enumerate(reversed(choice)):
            best = min(range(len(unary[i])), key=unary[i].__getitem__)
            print(f"{labels[i]['text']:>5s} chosen unary={unary[i][c]:.0f}  cheapest unary={unary[i][best]:.0f} "
                  f"(option {best} of {len(unary[i])}, chosen {c})")
    boxes = [bb for *_, bb in placed]
    clash = [(labels[i]["text"], labels[j]["text"]) for i in range(len(boxes)) for j in range(i + 1, len(boxes))
             if hit(boxes[i], boxes[j])] + [(labels[i]["text"], "obstacle") for i, bb in enumerate(boxes)
                                             if blocked(i, bb)]
    return placed, clash


def panel_a(fig, ax, ordered, xs, xlim, control):
    method_ticks(ax, ordered, xs, xlim, names=False)
    style_axes(ax, xgrid=False, ygrid=GRID_A)
    ax.set_ylabel("Macro-F1 (%)", fontsize=FS, color=fs.INK_2, labelpad=2)
    labels = []
    for g, members in ordered:
        for s in members:
            x, (v, lo, hi) = xs[s["key"]], s["macro_f1"]
            ax.plot([x, x], [lo, hi], color=fs.GROUPS[g]["ink"], lw=0.7, zorder=3, solid_capstyle="butt")
            mark(ax, x, v, s, g, MARKER_A, zorder=4)
            labels.append({"x": x, "v": v, "lo": lo, "hi": hi, "half": MARKER_A * SYMBOLS[s["key"]][1] / 2,
                           "text": f"{v:.1f}"})
    c = control["macro_f1"][0]
    ax.axhline(c, zorder=1, **CONTROL_STYLE)
    control_label(ax, c, f"{c:.1f}")

    k = fig.dpi / 72.0
    # The value labels and the axis top depend on each other: iterate to a fixed point.
    top = max([60.0] + [lab["hi"] + 10 for lab in labels])
    for it in range(8):
        ax.set_ylim(Y0_A, top)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for lab in labels:  # a label sits above the symbol or its CI, whichever reaches higher (under: the lower)
            y_v, off = ax.transData.transform((0, lab["v"]))[1], (lab["half"] + 0.3) * k
            y_hi, y_lo = (ax.transData.transform((0, lab[e]))[1] for e in ("hi", "lo"))
            lab["base"] = ax.transData.inverted().transform((0, max(y_hi, y_v + off)))[1]
            lab["floor"] = ax.transData.inverted().transform((0, min(y_lo, y_v - off)))[1]
        ext = ax.get_window_extent(r)
        yc = ax.transData.transform((0, c))[1]
        lines = [Bbox.from_extents(ext.x0, yc - 0.4 * k, ext.x1, yc + 0.4 * k),  # labels clear the control line
                 Bbox.from_extents(ext.x0 - 30 * k, ext.y0, ext.x0 + 0.5 * k, ext.y1 + 30 * k),  # the y-axis
                 Bbox.from_extents(ext.x0 - 30 * k, ext.y0 - 30 * k, ext.x1 + 30 * k, ext.y0 + 0.5 * k)]  # the x-axis
        bars, marks = [], []  # each symbol with its whisker; the symbol alone
        for lab in labels:
            px, py = ax.transData.transform((lab["x"], lab["v"]))
            h = lab["half"] * k
            y_lo, y_hi = (ax.transData.transform((0, lab[e]))[1] for e in ("floor", "base"))
            bars.append(Bbox.from_extents(px - h, y_lo, px + h, y_hi))
            marks.append(Bbox.from_extents(px - h, py - h, px + h, py + h))
        near = [[marks[n] for n in (i - 1, i + 1) if 0 <= n < len(marks)] for i in range(len(labels))]
        placed, clash = stack_labels(fig, ax, labels, lines, bars, near)
        highest = max(bb.y1 for *_, bb in placed) + 1.0 * k
        need = ax.transData.inverted().transform((0, highest))[1]
        if abs(need - top) < 0.2 or it == 7:
            break
        top = need
    if clash:
        print(f"warning: (a) value labels still touch: {clash}")
    for lab, (base, xc, _) in zip(labels, placed):
        x, y = ax.transData.inverted().transform((xc, base))
        ax.text(x, y, lab["text"], ha="center", va="baseline", fontsize=FS_NOTE, color=fs.INK_2, zorder=4,
                path_effects=HALO)
    ticks = list(range(Y0_A, int(top) + 1, 10))
    ax.set_yticks(ticks)
    ax.spines["left"].set_bounds(Y0_A, ticks[-1])
    for t, line in zip(ticks, ax.get_ygridlines()):  # the bottom one is the axis; the control line replaces its neighbour
        line.set_visible(GRID_A and t != Y0_A and abs(t - c) > 2)


# --------------------------------------------------------------------------- (b)
def panel_b(fig, ax, ordered, xs, xlim, control):
    """Side and lobe F1 per system: two markers joined by a thin line; the control's two values as dashed lines."""
    top = 20 * math.ceil(max(s["side"][0] for _, m in ordered for s in m) / 20)
    ax.set_ylim(-0.04 * top, top)  # keep markers at 0 off the axis line
    ax.set_yticks(range(0, top + 1, 20))
    method_ticks(ax, ordered, xs, xlim, names=False)
    style_axes(ax, xgrid=False, ygrid=True)
    ax.get_ygridlines()[0].set_visible(False)  # the 0 line would sit on markers at 0
    fit_ylabel(fig, ax, ["Location F1 (%)", "Loc. F1 (%)"])

    columns = []  # (x, lowest, highest) per system, for the legend placement
    for g, members in ordered:
        color = fs.GROUPS[g]["color"]
        for s in members:
            x, ys = xs[s["key"]], [s[m][0] for m, *_ in LOC_LEVELS]
            ax.plot([x, x], [min(ys), max(ys)], color=color, lw=0.9, alpha=0.5, zorder=2, solid_capstyle="butt")
            for m, _, fill, _ in LOC_LEVELS:
                mark(ax, x, s[m][0], s, g, LOC_MARKER, fill, zorder=4)
            columns.append((x, min(ys), max(ys)))
    lines = []
    for m, _, _, name in LOC_LEVELS:
        ax.axhline(control[m][0], zorder=1, **CONTROL_STYLE)
        control_label(ax, control[m][0], name)
        lines.append(control[m][0])

    handles = [Line2D([], [], marker="o", ms=LOC_MARKER, ls="none", fillstyle="left" if fill == "half" else "full",
                      mfc=fs.SURFACE if fill == "none" else fs.INK_2, mfcalt=fs.SURFACE, mec=fs.INK_2,
                      mew=0.5 if fill == "full" else 0.8, label=lab) for _, lab, fill, _ in LOC_LEVELS]
    fig.canvas.draw()
    obstacles = [Bbox.from_extents(*ax.transData.transform((x - 0.45, lo - 3.0)),
                                   *ax.transData.transform((x + 0.45, hi + 3.0))) for x, lo, hi in columns]
    obstacles += [Bbox.from_extents(*ax.transData.transform((xlim[0], y - 1.5)),
                                    *ax.transData.transform((xlim[1], y + 1.5))) for y in lines]
    spots = [("upper left", (f, 1.02)) for f in (0.22, 0.26, 0.30, 0.34, 0.18, 0.38)] + [("upper right", (1.0, 1.02))]
    place_legend(fig, ax, handles, obstacles, spots=spots, ncol=2, columnspacing=1.0, handletextpad=0.3)


# --------------------------------------------------------------------------- (c)
# Candidate label offsets (points from the marker centre) in order of preference.
_DIRS = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"),
         (0, -1, "center", "top"), (0.75, 0.75, "left", "bottom"), (-0.75, 0.75, "right", "bottom"),
         (0.75, -0.75, "left", "top"), (-0.75, -0.75, "right", "top")]
_DIRS += [(0.4, 0.92, "left", "bottom"), (-0.4, 0.92, "right", "bottom"),
          (0.4, -0.92, "left", "top"), (-0.4, -0.92, "right", "top"),
          (0.92, 0.4, "left", "bottom"), (-0.92, 0.4, "right", "bottom"),
          (0.92, -0.4, "left", "top"), (-0.92, -0.4, "right", "top")]
CANDIDATES = [(k * dx, k * dy, ha, va) for k in (4.6, 7.5, 11.0, 15.0, 20.0, 27.0, 35.0) for dx, dy, ha, va in _DIRS]
LEADER_FROM = 8.0  # draw a leader line when the label sits farther than this (points)


def _dist_to_box(px, py, b: Bbox) -> float:
    return math.hypot(max(b.x0 - px, 0.0, px - b.x1), max(b.y0 - py, 0.0, py - b.y1))


def _leader(px, py, b: Bbox):
    """The leader as matplotlib draws it: from the label centre towards the point, starting where that line leaves
    the label box (the text extent padded by 2 pt, matplotlib's arrow clip). Returns (start, point)."""
    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    dx, dy = px - cx, py - cy
    tx = b.width / 2 / abs(dx) if dx else math.inf
    ty = b.height / 2 / abs(dy) if dy else math.inf
    t = min(tx, ty, 1.0)
    return (cx + t * dx, cy + t * dy), (px, py)


def _crosses(seg, b: Bbox, n: int = 24) -> bool:
    (x0, y0), (x1, y1) = seg
    return any(b.x0 < x0 + (x1 - x0) * t / n < b.x1 and b.y0 < y0 + (y1 - y0) * t / n < b.y1 for t in range(1, n))


def _seg_box(seg, b: Bbox) -> bool:
    """Does the segment touch the box (Liang-Barsky clipping; exact for thin boxes such as whiskers)?"""
    (x0, y0), (x1, y1) = seg
    t0, t1 = 0.0, 1.0
    for p, q in ((x0 - x1, x0 - b.x0), (x1 - x0, b.x1 - x0), (y0 - y1, y0 - b.y0), (y1 - y0, b.y1 - y0)):
        if p == 0:
            if q < 0:
                return False
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
        if t0 > t1:
            return False
    return True


def _segments_cross(s, t) -> bool:
    """Proper intersection of two segments (two leader lines crossing)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    (p1, p2), (q1, q2) = s, t
    return orient(p1, p2, q1) * orient(p1, p2, q2) < 0 and orient(q1, q2, p1) * orient(q1, q2, p2) < 0


def place_labels(fig, ax, items, obstacles, soft=(), markers=(), reserved=(), hard=(), passes: int = 6):
    """Place one label per point.

    Every candidate offset gets a fixed cost (overlap with points, whiskers, lines and reserved boxes, leaving the
    axes, distance, and reading as another point's label) plus the overlap with the other labels' current boxes.
    Start from each label's cheapest spot, re-place labels one at a time against the others, then anneal.
    """
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    k = fig.dpi / 72.0
    radius = MARKER / 2 * k
    cands = []
    for it in items:
        own = ax.transData.transform((it["x"], it["y"]))
        owned = [ax.transData.transform(q) for q in it.get("points", [(it["x"], it["y"])])]
        others = [m for m in markers if min(math.dist(m, q) for q in owned) > 0.5]
        opts = []
        for rank, (dx, dy, ha, va) in enumerate(CANDIDATES):
            t = ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va=va, fontsize=FS, linespacing=1.0)
            t_bb = t.get_window_extent(renderer)
            bb = t_bb.padded(1.2)
            t.remove()
            outside = bb.width * bb.height - _overlap(bb, axbox)
            own_d = min(_dist_to_box(*q, bb) for q in owned)
            near = min((_dist_to_box(*m, bb) - radius for m in others), default=1e9)
            # A label level with another point and right beside it reads as that point's label.
            beside = any(bb.y0 <= m[1] <= bb.y1 and (-radius <= bb.x0 - m[0] <= 9 * k or -radius <= m[0] - bb.x1 <= 9 * k)
                         for m in others)
            seg = _leader(*own, t_bb.padded(2.0 * k)) if math.hypot(dx, dy) > LEADER_FROM else None
            # a leader along a vertical or horizontal reads as a whisker; a long one is hard to follow
            if seg is not None:
                (sx, sy), (ex, ey) = seg
                ang = abs(math.degrees(math.atan2(ey - sy, ex - sx))) % 90
                axial = min(ang, 90 - ang) < 18
                length = math.dist(seg[0], seg[1]) / k
            else:
                axial, length = False, 0.0
            through = seg is not None and any(_crosses(seg, Bbox.from_extents(m[0] - radius, m[1] - radius,
                                                                              m[0] + radius, m[1] + radius))
                                              for m in others)
            # a leader must not cross another point's whisker (its own whiskers contain its start)
            wcross = seg is not None and any(_seg_box(seg, w) for w in hard if not w.contains(*own))
            dots = sum(_overlap(bb, Bbox.from_extents(m[0] - radius, m[1] - radius, m[0] + radius, m[1] + radius))
                       for m in others)
            cost = (30 * sum(_overlap(bb, o) for o in obstacles) + 20 * sum(_overlap(bb, o) for o in soft)
                    + (300.0 if axial else 0.0) + 2.0 * length
                    + 150 * sum(_overlap(bb, o) for o in hard)  # CI whiskers: a label must not touch one
                    + 400 * dots
                    + 60 * sum(_overlap(bb, r) for r in reserved) + 60 * outside + 3.0 * rank
                    + 60 * max(0.0, own_d - near + 6.0) + (500.0 if beside else 0.0) + (600.0 if through else 0.0)
                    + (500.0 if wcross else 0.0))
            ext = bb if seg is None else Bbox.union([bb, Bbox.from_extents(*map(min, zip(*seg)), *map(max, zip(*seg)))])
            opts.append((cost, bb, (dx, dy, ha, va), seg, ext))
        cands.append(opts)

    def pair(a, b) -> float:
        """Cost of two labels together: box overlap, a leader through the other box, crossing leaders."""
        if _overlap(a[4], b[4]) <= 0:
            return 0.0
        cost = 60 * _overlap(a[1], b[1])
        if a[3] is not None and _crosses(a[3], b[1]):
            cost += 800.0
        if b[3] is not None and _crosses(b[3], a[1]):
            cost += 800.0
        if a[3] is not None and b[3] is not None and _segments_cross(a[3], b[3]):
            cost += 400.0
        return cost

    def dynamic(opt, i):
        return sum(pair(opt, cands[j][choice[j]]) for j in range(len(cands)) if j != i)

    def polish():
        for _ in range(passes):
            changed = False
            for i, opts in enumerate(cands):
                best = min(range(len(opts)), key=lambda j: opts[j][0] + dynamic(opts[j], i))
                changed |= best != choice[i]
                choice[i] = best
            if not changed:
                break

    def total() -> float:
        n = len(cands)
        return (sum(cands[i][choice[i]][0] for i in range(n))
                + sum(pair(cands[i][choice[i]], cands[j][choice[j]]) for i in range(n) for j in range(i + 1, n)))

    choice = [min(range(len(o)), key=lambda j: o[j][0]) for o in cands]
    polish()
    if len(cands) > 1:
        rng = random.Random(0)  # fixed seed: the same data give the same figure
        top = [sorted(range(len(o)), key=lambda j: o[j][0])[:40] for o in cands]
        best, best_cost, cost = list(choice), total(), total()
        steps = 3000 * len(cands)
        for step in range(steps):
            temp = 400.0 * (0.005 ** (step / steps))
            i = rng.randrange(len(cands))
            j = rng.choice(top[i])
            if j == choice[i]:
                continue
            delta = cands[i][j][0] - cands[i][choice[i]][0] + dynamic(cands[i][j], i) - dynamic(cands[i][choice[i]], i)
            if delta < 0 or rng.random() < math.exp(-delta / temp):
                choice[i] = j
                cost += delta
                if cost < best_cost - 1e-9:
                    best, best_cost = list(choice), cost
        choice[:] = best
        polish()

    if os.environ.get("FIG_DEBUG"):
        for i, (it, opts, c) in enumerate(zip(items, cands, choice)):
            print(f"{it['text']!r:>32s} -> {opts[c][2]}  static={opts[c][0]:.0f} dyn={dynamic(opts[c], i):.0f}")

    for it, opts, c in zip(items, cands, choice):
        dx, dy, ha, va = opts[c][2]
        leader = (dict(arrowprops=dict(arrowstyle="-", lw=0.4, color=fs.MUTED, shrinkA=0.5, shrinkB=2.8))
                  if math.hypot(dx, dy) > LEADER_FROM else {})
        ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS, color=fs.INK, zorder=7, annotation_clip=False, path_effects=HALO, linespacing=1.0,
                    **leader)


def _px_box(ax, x, y, half_w_pt, half_h_pt, fig):
    """Bbox in display pixels around a data point, half-sizes given in points."""
    px, py = ax.transData.transform((x, y))
    k = fig.dpi / 72.0
    return Bbox.from_extents(px - half_w_pt * k, py - half_h_pt * k, px + half_w_pt * k, py + half_h_pt * k)


LEGEND_STYLE = dict(frameon=False, fontsize=FS_KEY, handlelength=1.0, handleheight=0.8, handletextpad=0.45,
                    labelspacing=0.28, borderaxespad=0.0, borderpad=0.25)


def place_legend(fig, ax, handles, obstacles, spots, **extra) -> Bbox:
    """Put the legend in the emptiest of the candidate spots inside the axes."""
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    style = {**LEGEND_STYLE, **extra}
    best = None
    for rank, (loc, anchor) in enumerate(spots):
        leg = ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, **style)
        raw = leg.get_window_extent(renderer)
        bb = raw.padded(1.5)
        outside = raw.width * raw.height - _overlap(raw, axbox)
        hits = [_overlap(bb, o) for o in obstacles]
        cost = 10 * sum(h for h in hits if h > 25) + 60 * outside + 10.0 * rank  # ignore mere grazes of the padding
        if best is None or cost < best[0]:
            best = (cost, loc, anchor, bb)
    _, loc, anchor, bb = best
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, **style)
    return bb


def p_range(points, control):
    """The highest precision (c) shows and the systems whose CI it cuts off: every point and CI count, except a CI
    reaching beyond twice the highest point (a precision from a handful of stated sizes, e.g. [0, 100]); that whisker
    runs off the top of the panel."""
    top = max([s["size_p"][0] for s in points] + [control["size_p"][0]])
    cut = [s for s in points if s["size_p"][2] > 2 * top]
    return max([top, control["size_p"][2]] + [s["size_p"][2] for s in points if s not in cut]), cut


def panel_c(fig, ax, ordered, control, labels: bool = False, legend_handles=None):
    """Precision vs. recall of finding-linked sizes, one point per system in its symbol, the control on a dashed
    crosshair. Names only with labels=True (otherwise the symbols point to the names in the key above (a))."""
    points = [(g, s) for g, m in ordered for s in m if s["size_p"] is not None]
    none = [(g, s) for g, m in ordered for s in m if s["size_p"] is None]  # no size emitted: precision 0/0
    rc, pc = control["size_r"], control["size_p"]
    xmax = 10 * math.ceil(max([s["size_r"][2] for _, s in points] + [rc[2]]) / 10 - 1e-9)
    ymax = 5 * math.ceil((1.15 if labels else 1.0) * p_range([s for _, s in points], control)[0] / 5 - 1e-9)
    ax.set_xlim(-0.03 * xmax, xmax)  # keep points at 0 off the axis lines
    ax.set_ylim(-0.08 * ymax, ymax)  # and room for the label of the cross at (0, 0)
    ax.set_xticks(range(0, xmax + 1, 10))
    ax.set_yticks(range(0, ymax + 1, 10))
    style_axes(ax, xgrid=True, ygrid=True)
    for axis, lines, v, span in ((ax.xaxis, ax.get_xgridlines(), rc[0], xmax), (ax.yaxis, ax.get_ygridlines(), pc[0], ymax)):
        for tick, line in zip(axis.get_majorticklocs(), lines):
            if tick == 0 or abs(tick - v) < 0.02 * span:  # the 0 lines sit on points; the control line replaces one
                line.set_visible(False)
    ax.set_xlabel("Size recall (%)", fontsize=FS, color=fs.INK_2, labelpad=1.5)
    fit_ylabel(fig, ax, ["Size precision (%)", "Size prec. (%)"])

    fig.canvas.draw()
    k = fig.dpi / 72.0
    obstacles, whiskers, markers = [], [], []

    def whisk(x, y, xr, yr, color):
        ax.plot([xr[0], xr[1]], [y, y], color=color, lw=0.7, zorder=3, solid_capstyle="butt")
        ax.plot([x, x], [yr[0], yr[1]], color=color, lw=0.7, zorder=3, solid_capstyle="butt")
        whiskers.append(Bbox.union([_px_box(ax, xr[0], y, 0, 0.8, fig), _px_box(ax, xr[1], y, 0, 0.8, fig)]))
        whiskers.append(Bbox.union([_px_box(ax, x, yr[0], 0.8, 0, fig), _px_box(ax, x, yr[1], 0.8, 0, fig)]))

    # the control: dashed crosshair through its point, its CIs, an open circle
    ax.axvline(rc[0], zorder=1, **CONTROL_STYLE)
    ax.axhline(pc[0], zorder=1, **CONTROL_STYLE)
    whisk(rc[0], pc[0], rc[1:], pc[1:], fs.MUTED)
    ax.plot([rc[0]], [pc[0]], marker="o", ms=MARKER, ls="none", mfc=fs.SURFACE, mec=fs.INK_2, mew=0.9, zorder=5)
    lo, hi = ax.transData.transform((ax.get_xlim()[0], ax.get_ylim()[0])), ax.transData.transform((xmax, ymax))
    px, py = ax.transData.transform((rc[0], pc[0]))
    soft = [Bbox.from_extents(px - 0.6 * k, lo[1], px + 0.6 * k, hi[1]), Bbox.from_extents(lo[0], py - 0.6 * k, hi[0], py + 0.6 * k)]
    obstacles.append(_px_box(ax, rc[0], pc[0], MARKER / 2 + 0.6, MARKER / 2 + 0.6, fig))
    markers.append((px, py))

    order = sorted(points, key=lambda p: -p[1]["size_p"][0])  # of two coinciding points the lower on top
    pos = [ax.transData.transform((s["size_r"][0], s["size_p"][0])) for _, s in order]
    for i, (g, s) in enumerate(order):
        (x, *xr), (y, *yr) = s["size_r"], s["size_p"]
        whisk(x, y, xr, yr, fs.GROUPS[g]["ink"])
        # covered by a point drawn later (less than half a marker away): drawn larger, so it shows as a ring
        covered = any(math.dist(pos[i], q) < 0.5 * MARKER * k for q in pos[i + 1:])
        mark(ax, x, y, s, g, MARKER * (1.6 if covered else 1.0), zorder=5)
        obstacles.append(_px_box(ax, x, y, MARKER / 2 + 0.6, MARKER / 2 + 0.6, fig))
        markers.append(tuple(ax.transData.transform((x, y))))
    for g, s in none:  # its symbol (a cross) at (0, 0), with a note: no size means no precision, not 0 %
        mark(ax, 0, 0, s, g, MARKER, zorder=5)
        obstacles.append(_px_box(ax, 0, 0, MARKER / 2 + 0.6, MARKER / 2 + 0.6, fig))
        markers.append(tuple(ax.transData.transform((0, 0))))
    if legend_handles:  # in the emptiest upper-right spot
        spots = [("upper right", (1.0, 1.0)), ("upper right", (1.0, 0.95)), ("upper right", (1.0, 0.9)),
                 ("upper right", (0.97, 1.0)), ("center right", (1.0, 0.6))]
        place_legend(fig, ax, legend_handles, obstacles + whiskers, spots=spots, handlelength=1.8, labelspacing=0.3)
    if not labels:
        for _ in none:
            ax.annotate("states no sizes", (0, 0), xytext=(MARKER / 2 + 2.5, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=FS_NOTE, color=fs.INK, zorder=7, path_effects=HALO)
        return

    # One label per point; points less than about half a marker apart share one label, names top to bottom.
    merged: list[dict] = []
    for g, s in sorted(points, key=lambda p: -p[1]["size_p"][0]):
        x, y = s["size_r"][0], s["size_p"][0]
        pos = ax.transData.transform((x, y))
        home = next((m for m in merged if any(math.dist(pos, ax.transData.transform(q)) < 0.6 * MARKER * k
                                              for q in m["points"])), None)
        if home is None:
            merged.append({"text": s["short"], "x": x, "y": y, "points": [(x, y)]})
        else:
            home["text"] += "\n" + s["short"]
            home["points"].append((x, y))
            home["x"] = sum(q[0] for q in home["points"]) / len(home["points"])
            home["y"] = sum(q[1] for q in home["points"]) / len(home["points"])
    items = merged + [{"text": f"{s['short']} (states no sizes)", "x": 0.0, "y": 0.0} for _, s in none]

    def crowd(it):
        p = ax.transData.transform((it["x"], it["y"]))
        return sum(1 for o in items if o is not it and math.dist(p, ax.transData.transform((o["x"], o["y"]))) < 45)

    items.sort(key=crowd, reverse=True)
    place_labels(fig, ax, items, obstacles, soft, markers, hard=whiskers)


# --------------------------------------------------------------------------- figure
def build(d: dict, height_cm: float | None = None, labels: bool = False):
    fs.setup_style()
    ordered, control = collect(d)
    width_in = fs.COLUMN_WIDTH_IN
    height = (height_cm or DEFAULT_HEIGHT_CM) / 2.54
    key_h = (2 * KEY_PAD + max(len(c) for c in key_columns(ordered)) * KEY_ROW) / 72
    flex = height - (TOP_PAD + key_h + GAP_KA + GAP_AB + GAP_BC + SC_AXIS)
    h_a, h_b, h_c = (share * flex for share in SHARES)
    fig = plt.figure(figsize=(width_in, height))
    plot_w = (width_in - LEFT - RIGHT) / width_in
    c_bottom = SC_AXIS  # stacked from the bottom up: (c), (b), (a), key
    b_bottom = c_bottom + h_c + GAP_BC
    a_bottom = b_bottom + h_b + GAP_AB
    key_bottom = a_bottom + h_a + GAP_KA
    ax_a = fig.add_axes((LEFT / width_in, a_bottom / height, plot_w, h_a / height))
    ax_b = fig.add_axes((LEFT / width_in, b_bottom / height, plot_w, h_b / height))
    ax_c = fig.add_axes((LEFT / width_in, c_bottom / height, plot_w, h_c / height))
    xs, xlim = method_axis(ordered)

    panel_a(fig, ax_a, ordered, xs, xlim, control)
    panel_b(fig, ax_b, ordered, xs, xlim, control)
    draw_key(fig, ordered, (0, key_bottom / height, 1, key_h / height))
    # The families and the control (dashed in (a) and (b), open circle on a dashed crosshair in (c)), in (c).
    handles = [Patch(facecolor=fs.GROUPS[g]["color"], edgecolor="none", label=fs.GROUPS[g]["label"]) for g, _ in ordered]
    handles.append(Line2D([], [], marker="o", ms=MARKER, mfc=fs.SURFACE, mec=fs.INK_2, mew=0.9, label=control["label"],
                          **CONTROL_STYLE))
    panel_c(fig, ax_c, ordered, control, labels, legend_handles=handles)

    letter = dict(ha="left", va="bottom", fontsize=FS_LETTER, fontweight="bold", color=fs.INK)
    for ax, name in zip((ax_a, ax_b, ax_c), "abc"):
        top = ax.get_position().y1 * height
        fig.text(0.01 / width_in, (top + 0.03) / height, f"({name})", **letter)
    return fig


# --------------------------------------------------------------------------- caption
def caption(d: dict) -> str:
    """Caption draft, one sentence per panel, every number from the data (printed as in tables.tex)."""
    f = lambda v: f"{v:.1f}"  # noqa: E731
    p = lambda v: float(f(v))  # noqa: E731  (compare at the printed precision)
    sy, c = d["systems"], d["control"]
    pub = [s for s in sy if s["family"] == "published"]
    ours = [s for s in sy if s["family"] != "published"]

    def names(group):
        out = [s["label"] if s["family"] == "published" else "the " + s["label"][0].lower() + s["label"][1:]
               for s in group]
        if not out:
            return "no system"
        return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1]

    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
             10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen"}
    w = lambda n: words.get(n, str(n))  # noqa: E731
    below = [s for s in pub if p(s["macro_f1"][0]) < p(c["macro_f1"][0])]
    top_ours = max(p(s["macro_f1"][0]) for s in ours)
    best_ours = [s for s in ours if p(s["macro_f1"][0]) == top_ours]
    a = (f"(a) Macro-F1 over 18 findings (RadBERT labels; the 95% CIs are drawn but most are narrower than the "
         f"symbols, the appendix lists them all): "
         f"{w(len(below))} of the {w(len(pub))} "
         f"published systems score below another patient's report ({f(c['macro_f1'][0])}), {names(best_ours)} "
         f"reach{'es' if len(best_ours) == 1 else ''} {f(top_ours)}.")
    fills = {"full": "filled", "half": "half-filled", "none": "open"}
    grains = [(m, {"seg": "segment"}.get(m, m), fills[fill]) for m, _, fill, _ in LOC_LEVELS]
    below = {m: [s for s in sy if p(s[m][0]) < p(c[m][0])] for m, *_ in grains}
    best = {m: max(sy, key=lambda s: s[m][0]) for m, *_ in grains}
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    b = (f"(b) {join([f'{lab} ({fill})' for _, lab, fill in grains]).capitalize()} F1 of the finding locations "
         f"stated in the report: another patient's report reaches {join([f(c[m][0]) for m, *_ in grains])}, and "
         f"{join([w(len(below[m])) for m, *_ in grains])} of the {w(len(sy))} systems stay below it; the best reach "
         + join([f"{f(best[m][m][0])} ({names([best[m]])}, {lab})" for m, lab, _ in grains]) + ".")
    pts = [s for s in sy if s["size_p"] is not None]
    cut = p_range(pts, c)[1]  # CI off the top of the panel: not ranked, named on its own
    prec = sorted([s for s in pts if s not in cut], key=lambda s: -s["size_p"][0])[:2]
    rec = max(pts, key=lambda s: s["size_r"][0])
    nos = [s for s in sy if s["size_p"] is None]
    pr = lambda s: f"{f(s['size_p'][0])} precision at {f(s['size_r'][0])} recall"  # noqa: E731
    overlap = (len(prec) == 2 and abs(prec[0]["size_p"][0] - prec[1]["size_p"][0]) < 1
               and abs(prec[0]["size_r"][0] - prec[1]["size_r"][0]) < 1)
    cc = (f"(c) Sizes of nodules/masses, lymph nodes and opacities, counted only when attached to the same finding "
          f"and within 2 mm of a reference size (whiskers: 95% study-bootstrap CIs): another patient's report reaches "
          f"{f(c['size_p'][0])} precision at {f(c['size_r'][0])} recall, {names(prec[:1])} {pr(prec[0])} and "
          f"{names(prec[1:])} {pr(prec[1])}{' (the two points overlap; the first is drawn as the ring)' if overlap else ''}, "
          f"{names([rec])} recalls the most ({f(rec['size_r'][0])}) at "
          f"{f(rec['size_p'][0])} precision")
    cc += "".join(f", {names([s])}'s {f(s['size_p'][0])} precision has a 95% CI of {s['size_p'][1]:.0f} to "
                  f"{s['size_p'][2]:.0f} (its whisker runs off the top)" for s in cut)
    cc += f", and {names(nos)} states no sizes." if nos else "."
    lead = (f"Report generators on the CT-RATE validation set ({d['n_studies']:,} studies): published systems in grey, "
            f"our image-token route in orange, our text route in blue, each system with one symbol in all panels "
            f"(key above (a)). "
            f"Dashed lines and the open circle: another patient's report scored as if it were the generated report.")
    return "\n".join([lead, a, b, cc])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=figdata.TABLES, help="tables.tex to check the plotted values against")
    ap.add_argument("--outdir", type=Path, default=fs.HERE)
    ap.add_argument("--stem", default="main_figure")
    ap.add_argument("--labels", action="store_true", help="name every point in (c) as well")
    ap.add_argument("--height-cm", type=float, default=None,
                    help=f"total figure height in cm (width = ACL column); default {DEFAULT_HEIGHT_CM}")
    args = ap.parse_args()
    data = figdata.load()
    recs = figdata.check(figdata.records(data, loc_fields=tuple(m for m, *_ in LOC_LEVELS)), args.tables)
    args.outdir.mkdir(parents=True, exist_ok=True)
    figdata.write_csv(recs, args.outdir / f"{args.stem}_values.csv")
    report = figdata.summary(recs)
    (args.outdir / f"{args.stem}_check.txt").write_text(report + "\n")
    (args.outdir / f"{args.stem}_caption.txt").write_text(caption(data) + "\n")
    fig = build(data, height_cm=args.height_cm, labels=args.labels)
    for path in fs.save(fig, args.stem, args.outdir):
        print(path)
    print(report)


if __name__ == "__main__":
    main()
