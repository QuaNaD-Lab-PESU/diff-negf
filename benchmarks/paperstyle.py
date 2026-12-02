"""Shared figure style for the paper: Latin Modern Roman (the Computer Modern family used by the
manuscript) with Computer Modern mathtext, and vector PDF output next to every PNG.

Latin Modern ships with TeX Live; if it is not found, matplotlib's bundled STIX serif is used instead.
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib
from matplotlib import font_manager

_SEARCH = [
    "/usr/share/texmf/fonts/opentype/public/lm",
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/lm",
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm",
    "/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm",
]


def apply() -> None:
    for pattern in _SEARCH:
        for d in glob.glob(pattern):
            for name in ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic", "lmroman10-bolditalic"):
                p = Path(d) / f"{name}.otf"
                if p.exists():
                    font_manager.fontManager.addfont(str(p))
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 3,  # Latin Modern is CFF-based; Type 42 embedding of CFF is mislabelled by matplotlib
            "ps.fonttype": 3,
        }
    )


def save(fig, path) -> None:
    """Save ``path`` (PNG) and a vector PDF with the same stem."""
    path = Path(path)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
