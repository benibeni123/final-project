"""
plot_style.py — one visual system for every Phase 2 figure (light/print, static matplotlib).

Colors = reference palette of the dataviz method, used unchanged:
  categorical slots 1-3 only (documented to pass all-pairs CVD/normal-vision checks; scatter-type
  charts therefore never use more than 3 hues), single-hue blue sequential ramp, neutral ink.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"           # categorical slots 1-3 (fixed order)
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                     "#256abf", "#184f95", "#0d366b"])
CELL_ORDER = [("squat", "correct"), ("squat", "incorrect"), ("bench", "correct"), ("bench", "incorrect")]
CELL_NAME = {("squat", "correct"): "Squat - correct", ("squat", "incorrect"): "Squat - incorrect",
             ("bench", "correct"): "Bench press - correct", ("bench", "incorrect"): "Bench press - incorrect"}


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
        "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 6,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save(fig, safe_io, path_no_ext):
    """PNG 300 dpi + PDF, through the phase2 write guard."""
    safe_io.save_fig(fig, f"{path_no_ext}.png", dpi=300)
    safe_io.save_fig(fig, f"{path_no_ext}.pdf")
    plt.close(fig)


def caption(fig, text):
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)
