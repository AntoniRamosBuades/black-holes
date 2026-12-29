"""Common style for the figures of the manual."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY = "#003d79", "#b8322a", "#7a828c"
GREEN, GOLD = "#2e7d5b", "#c78a1b"
FIGDIR = Path(__file__).resolve().parent.parent

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.serif": ["CMU Serif", "DejaVu Serif"],
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
    "axes.prop_cycle": plt.cycler(color=[BLUE, RED, GREEN, GOLD, GREY]),
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

def save(fig, name):
    """Write figures/<name>.pdf with no timestamp, so that rebuilds are reproducible."""
    fig.savefig(FIGDIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
