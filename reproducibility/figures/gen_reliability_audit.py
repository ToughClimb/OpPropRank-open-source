#!/usr/bin/env python3
"""Render exact diagnostic-certificate coverage and abstention."""

from __future__ import annotations

import csv
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    LIGHT_GREY,
    MID_GREY,
    WHITE,
    svg_line,
    svg_rect,
    svg_text,
    write_svg_pdf,
)


SOURCE = (
    Path(__file__).resolve().parent.parent
    / "figure_data"
    / "EXACT_CERTIFICATE_POPULATIONS.csv"
)
OUTPUT = Path(__file__).with_name("reliability_audit")
WIDTH = 900
HEIGHT = 470


def load() -> list[dict[str, str]]:
    """Load the two independent FNO/CNO certificate populations."""
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if row["evidence_population"]
        in {"R064_EXACT_IDENTITY_AUDIT", "R081_PROSPECTIVE_CHECKPOINT_REINFERENCE"}
        and row["group"] in {"FNO", "CNO"}
    ]
    if len(selected) != 4:
        raise RuntimeError(f"Expected four certificate rows, found {len(selected)}")
    if any(
        int(row["pair_certified_errors"])
        or int(row["top1_certified_errors"])
        or int(row["tolerance_certified_errors"])
        for row in selected
    ):
        raise RuntimeError("A plotted covered set contains a certified diagnostic error")
    return selected


def unique(rows: list[dict[str, str]], population: str, architecture: str) -> dict[str, str]:
    """Return one certificate row."""
    selected = [
        row
        for row in rows
        if row["evidence_population"] == population and row["group"] == architecture
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one certificate row for {population}/{architecture}")
    return selected[0]


def render() -> None:
    """Write the editable SVG and vector PDF."""
    rows = load()
    bar_left, bar_right = 225.0, 835.0
    bar_width = bar_right - bar_left
    bar_height = 20.0
    body: list[str] = []
    populations = (
        ("R064_EXACT_IDENTITY_AUDIT", "Earlier audit", 92.0),
        ("R081_PROSPECTIVE_CHECKPOINT_REINFERENCE", "Prospective re-inference", 260.0),
    )
    for population, population_label, start_y in populations:
        body.append(svg_text(20, start_y - 22, population_label, size=19, anchor="start", weight="bold"))
        row_index = 0
        for architecture in ("FNO", "CNO"):
            row = unique(rows, population, architecture)
            for metric, field in (("Pair", "pair_certificate_coverage"), ("Top-1", "top1_certificate_coverage")):
                y = start_y + row_index * 31
                coverage = float(row[field])
                covered_width = bar_width * coverage
                body.extend(
                    [
                        svg_text(72, y + 16, architecture, size=15.5, anchor="start", weight="bold" if metric == "Pair" else "normal"),
                        svg_text(190, y + 16, metric, size=15.5, anchor="end"),
                        svg_rect(bar_left, y, bar_width, bar_height, fill=LIGHT_GREY),
                        svg_rect(bar_left, y, covered_width, bar_height, fill=BLUE),
                        svg_rect(bar_left, y, bar_width, bar_height, fill="none", stroke=MID_GREY, stroke_width=0.8),
                    ]
                )
                label = f"{100 * coverage:.1f}%"
                if coverage >= 0.5:
                    body.append(svg_text(bar_left + covered_width - 8, y + 16, label, size=15, anchor="end", color=WHITE, weight="bold"))
                else:
                    body.append(svg_text(bar_left + covered_width + 8, y + 16, label, size=15, anchor="start", color=DARK, weight="bold"))
                row_index += 1

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = bar_left + tick * bar_width
        body.append(svg_line(x, 65, x, 402, color=LIGHT_GREY, width=0.8))
        body.append(svg_text(x, 429, f"{100 * tick:.0f}", size=15))
    body.extend(
        [
            svg_line(bar_left, 402, bar_right, 402, color=DARK, width=1.2),
            svg_text((bar_left + bar_right) / 2, 458, "Decision coverage (%)", size=17),
            svg_rect(154, 14, 22, 14, fill=BLUE),
            svg_text(187, 28, "screened", size=15.5, anchor="start"),
            svg_rect(444, 14, 22, 14, fill=LIGHT_GREY, stroke=MID_GREY, stroke_width=0.8),
            svg_text(477, 28, "abstained", size=15.5, anchor="start"),
        ]
    )
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, body)


if __name__ == "__main__":
    render()
