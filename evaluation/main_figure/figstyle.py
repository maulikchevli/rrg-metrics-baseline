"""Shared style and saving for Figure 1 (data: figdata.py, read from the result files behind tables.tex).

Every figure script in this folder imports this module, so fonts, colours and
sizes stay identical across variants. Output is written twice from the same
matplotlib render: a vector PDF (fonts embedded, no Type 3) and a 600-dpi PNG.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

if not os.environ.get("MPLCONFIGDIR"):  # unset or empty: a writable cache
    os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("TMPDIR", "/tmp")) / "mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent

# ACL two-column geometry.
COLUMN_WIDTH_IN = 7.7 / 2.54  # \columnwidth = 7.7 cm
TEXT_WIDTH_IN = 16.0 / 2.54  # \textwidth = 16 cm

# Method families. Grey = published systems (context), orange = image-token route, blue = text route (the arm
# hues of the overview figure). The three are also three distinct lightness steps (OKLab L 0.77 / 0.67 / 0.50), so
# the figure reads in grayscale; CVD separation (Machado 2009, severity 1, OKLab dE x100): grey-orange 20.4 / 14.9,
# grey-blue 28.5 / 32.7, orange-blue 26.0 / 35.1 (protan / deutan). "ink": whiskers and crosses, darker for the grey.
GROUPS = {
    "published": {"label": "Published systems", "color": "#b3b3b3", "ink": "#8c8c8c"},
    "image": {"label": "Image-token route (ours)", "color": "#eb6834", "ink": "#eb6834"},
    "text": {"label": "Text route (ours)", "color": "#1f5fbf", "ink": "#1f5fbf"},
}
GROUP_ORDER = ["published", "image", "text"]

INK = "#1b1b1b"
INK_2 = "#4d4c49"
MUTED = "#8a8984"
GRID = "#e4e3de"
STRIPE = "#f3f3f0"
SURFACE = "#ffffff"

FONT_SIZES = {  # pt at final size
    "panel": 8.0,  # panel letters "(a)"
    "label": 7.0,  # ticks and axis labels
    "key": 6.5,  # the key of system names and the legends
    "note": 6.0,  # inside the panels: value labels, notes, names of the control lines
}

_FONT_DIR = Path("/usr/share/fonts/opentype/urw-base35")
_FONT_FILES = ["NimbusSans-Regular.otf", "NimbusSans-Bold.otf", "NimbusSans-Italic.otf", "NimbusSans-BoldItalic.otf"]


def setup_style() -> None:
    """Helvetica-metric sans (URW Nimbus Sans), thin recessive chrome."""
    for name in _FONT_FILES:
        path = _FONT_DIR / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": FONT_SIZES["label"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Nimbus Sans",
            "mathtext.it": "Nimbus Sans:italic",
            "mathtext.bf": "Nimbus Sans:bold",
            "pdf.fonttype": 42,  # embed real outlines; never Type 3
            "ps.fonttype": 42,
            "axes.linewidth": 0.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlesize": FONT_SIZES["panel"],
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": FONT_SIZES["label"],
            "ytick.labelsize": FONT_SIZES["label"],
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 0.0,
            "xtick.major.pad": 1.5,
            "lines.solid_capstyle": "butt",
            "savefig.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "axes.facecolor": "none",
        }
    )


def has_value(row: dict, metric: str) -> bool:
    return not math.isnan(row.get(metric, math.nan))


def save(fig, stem: str | Path, outdir: Path = HERE, dpi: int = 600) -> list[Path]:
    """Write <stem>.pdf (vector) and <stem>.png (raster) from the same figure."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, metadata={"Software": None} if ext == "png" else {"Creator": None})
        paths.append(path)
    return paths
