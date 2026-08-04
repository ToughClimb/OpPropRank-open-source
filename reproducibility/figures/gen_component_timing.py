#!/usr/bin/env python3
"""Render measured physics-diagnostic component scaling."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    GREY,
    LIGHT_GREY,
    PURPLE,
    WHITE,
    svg_circle,
    svg_line,
    svg_polyline,
    svg_rect,
    svg_text,
    write_svg_pdf,
)


SOURCE = Path(__file__).resolve().parent.parent / "figure_data" / "R081_COST_AUDIT_SUMMARY.csv"
OUTPUT = Path(__file__).with_name("component_timing")
WIDTH = 760
HEIGHT = 470


def square(x: float, y: float, radius: float, color: str) -> str:
    """Return a square data marker."""
    return svg_rect(
        x - radius,
        y - radius,
        2 * radius,
        2 * radius,
        fill=color,
        stroke=WHITE,
        stroke_width=1.2,
    )


def load() -> list[dict[str, str]]:
    """Read the frozen component-timing summary."""
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def render() -> None:
    """Write the editable SVG and vector PDF."""
    rows = load()
    left, right = 92.0, 700.0
    top, bottom = 28.0, 330.0
    y_min, y_max = 0.04, 20.0
    body: list[str] = []

    def x_coord(candidate_count: int) -> float:
        return left + (math.log2(candidate_count) - 1) / 2 * (right - left)

    def y_coord(value: float) -> float:
        fraction = (math.log10(value) - math.log10(y_min)) / (
            math.log10(y_max) - math.log10(y_min)
        )
        return bottom - fraction * (bottom - top)

    for tick in (0.05, 0.1, 0.5, 1.0, 5.0, 20.0):
        y = y_coord(tick)
        body.append(svg_line(left, y, right, y, color=LIGHT_GREY, width=1))
        body.append(svg_text(left - 10, y + 6, f"{tick:g}", size=16, anchor="end"))
    for count in (2, 4, 8):
        body.append(svg_text(x_coord(count), bottom + 25, str(count), size=16))
    body.extend(
        [
            svg_line(left, top, left, bottom, color=DARK, width=1.3),
            svg_line(left, bottom, right, bottom, color=DARK, width=1.3),
            svg_text(left - 54, (top + bottom) / 2, "Wall time (s, log scale)", size=17, rotate=-90),
            svg_text((left + right) / 2, bottom + 53, "Candidates in library", size=17),
        ]
    )

    specifications = (
        ("burgers", "shared_physics_diagnostic", BLUE, None, "circle"),
        ("burgers", "candidate_specific_diagnostic", PURPLE, None, "circle"),
        ("reaction_diffusion", "shared_physics_diagnostic", BLUE, "6,4", "square"),
        ("reaction_diffusion", "candidate_specific_diagnostic", PURPLE, "6,4", "square"),
    )
    for pde, method, color, dash, marker in specifications:
        selected = sorted(
            (row for row in rows if row["pde"] == pde and row["method"] == method),
            key=lambda row: int(row["candidate_count"]),
        )
        if len(selected) != 3 or any(int(row["n_observations"]) != 60 for row in selected):
            raise RuntimeError(f"Incomplete timing curve for {pde}/{method}")
        points = [
            (x_coord(int(row["candidate_count"])), y_coord(float(row["wall_seconds_median"])))
            for row in selected
        ]
        body.append(svg_polyline(points, color=color, width=2.7, dash=dash))
        for row, (x, median_y) in zip(selected, points):
            p90_y = y_coord(float(row["wall_seconds_p90"]))
            body.extend(
                [
                    svg_line(x, p90_y, x, median_y, color=color, width=1.5),
                    svg_line(x - 5, p90_y, x + 5, p90_y, color=color, width=1.5),
                ]
            )
            body.append(
                svg_circle(x, median_y, 5.2, fill=color)
                if marker == "circle"
                else square(x, median_y, 4.8, color)
            )

    body.extend(
        [
            svg_line(105, 406, 137, 406, color=BLUE, width=2.7),
            svg_text(148, 412, "one shared solve", size=15.5, anchor="start"),
            svg_line(390, 406, 422, 406, color=PURPLE, width=2.7),
            svg_text(433, 412, "one solve per candidate", size=15.5, anchor="start"),
            svg_circle(218, 447, 5, fill=GREY),
            svg_text(233, 453, "Burgers", size=15.5, anchor="start"),
            square(402, 447, 4.7, GREY),
            svg_text(417, 453, "reaction–diffusion", size=15.5, anchor="start"),
        ]
    )
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, body)


if __name__ == "__main__":
    render()
