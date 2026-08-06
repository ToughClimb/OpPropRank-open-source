#!/usr/bin/env python3
"""Plot pair and top-1 coverage by frozen candidate cell."""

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
        rows = [
            row for row in csv.DictReader(stream) if row["group_type"] == "cell_id"
        ]
    apply_style()
    labels = [row["group_value"].removeprefix("reaction_diffusion:") for row in rows]
    x = np.arange(len(rows), dtype=np.float64)
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    ax.bar(
        x - width / 2,
        [100.0 * float(row["pair_coverage"]) for row in rows],
        width,
        color=COLORS["fno"],
        label="Pair (168 per cell)",
    )
    ax.bar(
        x + width / 2,
        [100.0 * float(row["strict_top1_coverage"]) for row in rows],
        width,
        facecolor="none",
        edgecolor=COLORS["cno"],
        linewidth=1.2,
        label="Strict top-1 (6 cases per cell)",
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 106.0)
    ax.set_ylabel("Certified coverage (%)")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        borderaxespad=0.0,
    )
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
