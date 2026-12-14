"""Thesis plotting helpers: style, figure sizes and saving.

All styling lives in thesis.mplstyle; this module only applies it, computes
figure sizes from the thesis text width and saves files.
"""

from pathlib import Path

import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
STYLE_FILE = _HERE / "thesis.mplstyle"

# Thesis figures (PDF, included in LaTeX without a width option, so never scaled).
FIG_DIR = _REPO / "results" / "figures"
# Quick-look PNGs.
PREVIEW_DIR = _REPO / "results" / "figure_previews"

# \textwidth of the thesis (scrreprt, 11pt, DIV=13, BCOR=12mm, A4),
# measured with \the\textwidth. 1 in = 72.27 TeX pt.
TEXTWIDTH_PT = 433.35742
TEXTWIDTH_IN = TEXTWIDTH_PT / 72.27

# Fractions of \textwidth. half/third leave a small gap so two or three
# figures fit side by side (subfigure{0.49\textwidth} / {0.32\textwidth}).
WIDTHS = {"full": 1.0, "half": 0.49, "third": 0.32}

GOLDEN = (1 + 5**0.5) / 2


def apply_style():
    """Apply ['science', thesis.mplstyle]. Call once at the top of a notebook."""
    import scienceplots  # noqa: F401  (registers the 'science' style, SciencePlots >= 2)

    plt.style.use(["science", str(STYLE_FILE)])


def width_in(width="full"):
    """Figure width in inches: 'full' | 'half' | 'third' or a fraction of \\textwidth."""
    frac = WIDTHS[width] if isinstance(width, str) else float(width)
    return frac * TEXTWIDTH_IN


def new_fig(width="full", aspect=GOLDEN, nrows=1, ncols=1, **kwargs):
    """Create a figure sized for the thesis; returns (fig, axes).

    width:  'full' | 'half' | 'third' or a fraction of \\textwidth (e.g. 0.6).
    aspect: width/height of ONE panel; the figure height follows from the grid.
    kwargs: passed to plt.subplots (sharex, sharey, gridspec_kw, ...).
    """
    w = width_in(width)
    h = (w / ncols) / aspect * nrows
    return plt.subplots(nrows, ncols, figsize=(w, h), **kwargs)


def save_fig(fig, name, preview=True):
    """Save fig as results/figures/<name>.pdf (+ PNG preview); returns the PDF path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(pdf, format="pdf")
    if preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW_DIR / f"{name}.png", format="png")
    return pdf
