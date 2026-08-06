"""Shared publication style for deterministic R102 audit figures."""

from __future__ import annotations

import matplotlib as mpl


COLORS = {
    "fno": "#0072B2",
    "cno": "#D55E00",
    "reaction_diffusion:fno:e1": "#0072B2",
    "reaction_diffusion:fno:e2": "#009E73",
    "reaction_diffusion:cno:e1": "#D55E00",
    "reaction_diffusion:cno:e2": "#7A4EAB",
    "bound": "#009E73",
    "reference": "#4D4D4D",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )
