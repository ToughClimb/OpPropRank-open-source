#!/usr/bin/env python3
"""Plot exact-real energy enclosure against retrospective discrete error."""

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
    parser.add_argument("--pair-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with args.pair_input.open("r", encoding="utf-8", newline="") as stream:
        pair_rows = list(csv.DictReader(stream))
    apply_style()
    fig, (ax, margin_ax) = plt.subplots(1, 2, figsize=(6.8, 2.55))
    for cell_id in sorted({row["cell_id"] for row in rows}):
        selected = [row for row in rows if row["cell_id"] == cell_id]
        marker = "o" if ":fno:" in cell_id else "s"
        short_label = cell_id.replace("reaction_diffusion:", "").upper()
        ax.scatter(
            [float(row["state_energy_error"]) for row in selected],
            [float(row["state_energy_bound"]) for row in selected],
            s=24,
            marker=marker,
            facecolor="none",
            edgecolor=COLORS[cell_id],
            linewidth=1.0,
            label=short_label,
        )
        case_keys = {row["case_key"] for row in selected}
        maxima = {
            case_key: max(
                float(row["bound_to_margin_ratio"])
                for row in pair_rows
                if row["case_key"] == case_key
            )
            for case_key in case_keys
        }
        case_indices = [index + 1 for index, row in enumerate(rows) if row in selected]
        margin_ax.scatter(
            case_indices,
            [maxima[row["case_key"]] for row in selected],
            s=24,
            marker=marker,
            facecolor="none",
            edgecolor=COLORS[cell_id],
            linewidth=1.0,
        )
    values = np.asarray(
        [
            float(row[key])
            for row in rows
            for key in ("state_energy_error", "state_energy_bound")
        ]
    )
    lower = float(np.min(values)) * 0.75
    upper = float(np.max(values)) * 1.35
    ax.plot([lower, upper], [lower, upper], color=COLORS["reference"], lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel(r"Retrospective error $\|s-\hat u_h\|_{M_s}$")
    ax.set_ylabel(r"Computed bound $\|A_h(s)\|_{M_s^{-1}}$")
    ax.legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.3,
              columnspacing=0.7)
    margin_ax.axhline(1.0, color=COLORS["reference"], lw=0.9)
    margin_ax.axhspan(1.0, 2.0, color="#BBBBBB", alpha=0.15, linewidth=0.0)
    margin_ax.set_yscale("log")
    group_names = [
        cell_id.replace("reaction_diffusion:", "").upper()
        for cell_id in sorted({row["cell_id"] for row in rows})
    ]
    for boundary in (6.5, 12.5, 18.5):
        margin_ax.axvline(boundary, color="#D6D6D6", lw=0.6, zorder=0)
    margin_ax.set_xticks([3.5, 9.5, 15.5, 21.5], group_names, rotation=25,
                         ha="right")
    margin_ax.set_xlabel("Library (six reused inputs each)")
    margin_ax.set_ylabel("Largest pair bound / margin")
    margin_ax.set_xlim(0.25, len(rows) + 0.75)
    margin_ax.set_ylim(5e-6, 2.0)
    ax.text(-0.22, 1.03, "b", transform=ax.transAxes, fontweight="bold",
            va="bottom")
    margin_ax.text(-0.22, 1.03, "c", transform=margin_ax.transAxes,
                   fontweight="bold", va="bottom")
    fig.subplots_adjust(wspace=0.48)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
