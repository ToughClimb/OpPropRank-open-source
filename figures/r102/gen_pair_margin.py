#!/usr/bin/env python3
"""Plot operator-aligned pair bounds against proxy decision margins."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_style import COLORS, apply_style


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    apply_style()
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for cell_id in sorted({row["cell_id"] for row in rows}):
        selected = [row for row in rows if row["cell_id"] == cell_id]
        short_label = cell_id.replace("reaction_diffusion:", "").upper()
        marker = "o" if ":fno:" in cell_id else "s"
        ax.scatter(
            [float(row["proxy_abs_margin"]) for row in selected],
            [float(row["pair_gap_error_bound"]) for row in selected],
            s=9,
            alpha=0.55,
            color=COLORS[cell_id],
            marker=marker,
            label=short_label,
        )
    values = np.asarray(
        [
            float(row[key])
            for row in rows
            for key in ("proxy_abs_margin", "pair_gap_error_bound")
        ]
    )
    lower = float(np.min(values)) * 0.55
    upper = float(np.max(values)) * 1.8
    ax.plot([lower, upper], [lower, upper], color=COLORS["reference"], lw=0.9)
    ax.fill_between(
        [lower, upper],
        [lower, upper],
        [upper, upper],
        color="#BBBBBB",
        alpha=0.15,
        linewidth=0.0,
    )
    ax.text(
        0.97,
        0.93,
        "abstain",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#666666",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Proxy pair margin")
    ax.set_ylabel("Operator-aligned gap bound")
    ax.legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.3,
              columnspacing=0.7)
    ax.text(-0.20, 1.03, "a", transform=ax.transAxes, fontweight="bold",
            va="bottom")
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
