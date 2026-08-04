#!/usr/bin/env python3
"""Render the two audit-once deployment studies."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    GREY,
    LIGHT_GREY,
    ORANGE,
    PURPLE,
    svg_circle,
    svg_line,
    svg_polyline,
    svg_text,
    write_svg_pdf,
)


SOURCE = Path(__file__).resolve().parent.parent / "figure_data"
OUTPUT = Path(__file__).with_name("operational_profile")
WIDTH = 1000
HEIGHT = 505


def csv_rows(name: str) -> list[dict[str, str]]:
    """Read a compact frozen CSV table."""
    with (SOURCE / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def budget_panel() -> list[str]:
    """Render the registered small-panel normalized-regret curve."""
    rows = csv_rows("R084_SELECTOR_BUDGET_RESULTS.csv")
    left, right = 82.0, 465.0
    top, bottom = 82.0, 330.0
    budgets = (3, 6, 12, 24)
    body = [
        svg_text(24, 38, "(a)", size=23, anchor="start", weight="bold"),
        svg_text(71, 38, "Small-panel audit", size=20, anchor="start", weight="bold"),
        svg_text(71, 62, "64 routes; B=24 primary", size=15.5, anchor="start", color=GREY),
    ]

    def x_coord(value: int) -> float:
        return left + (math.log2(value) - math.log2(3)) / (
            math.log2(24) - math.log2(3)
        ) * (right - left)

    def y_coord(value: float) -> float:
        return bottom - value / 0.30 * (bottom - top)

    for tick in (0.0, 0.1, 0.2, 0.3):
        y = y_coord(tick)
        body.append(svg_line(left, y, right, y, color=LIGHT_GREY, width=1))
        body.append(svg_text(left - 10, y + 6, f"{tick:.1f}", size=16, anchor="end"))
    for budget in budgets:
        body.append(svg_text(x_coord(budget), bottom + 25, str(budget), size=16))
    body.extend(
        [
            svg_line(left, top, left, bottom, color=DARK, width=1.3),
            svg_line(left, bottom, right, bottom, color=DARK, width=1.3),
            svg_text(left - 49, (top + bottom) / 2, "Mean normalized regret", size=17, rotate=-90),
            svg_text((left + right) / 2, bottom + 53, "Unlabeled audit inputs B", size=17),
        ]
    )
    methods = (
        ("propagated_physics", "Propagated", BLUE, None),
        ("raw_residual", "Raw residual", ORANGE, None),
        ("candidate_specific_correction", "Candidate-specific", PURPLE, "5,4"),
    )
    for index, (method, label, color, dash) in enumerate(methods):
        selected = sorted(
            (
                row
                for row in rows
                if row["selector"] == method and int(row["audit_budget"]) in budgets
            ),
            key=lambda row: int(row["audit_budget"]),
        )
        if len(selected) != 4 or any(int(row["n_routes"]) != 64 for row in selected):
            raise RuntimeError(f"Incomplete R084 budget curve for {method}")
        points = [
            (x_coord(int(row["audit_budget"])), y_coord(float(row["mean_normalized_regret"])))
            for row in selected
        ]
        body.append(svg_polyline(points, color=color, width=2.7, dash=dash))
        for x, y in points:
            body.append(svg_circle(x, y, 5.2, fill=color))
        legend_y = 411 + 28 * index
        body.append(svg_line(102, legend_y, 134, legend_y, color=color, width=2.7, dash=dash))
        body.append(svg_text(145, legend_y + 6, label, size=15.5, anchor="start"))
    return body


def fresh_library_panel() -> list[str]:
    """Render R093 route success under the separately fixed audit budget."""
    rows = csv_rows("R093_C2_PRIMARY_BUDGET_RESULTS.csv")
    selected = {
        row["selector"]: row
        for row in rows
        if row["scope"] == "pooled"
        and row["audit_budget"] == "144"
        and row["selector"] in {"propagated_physics", "raw_residual"}
    }
    if set(selected) != {"propagated_physics", "raw_residual"}:
        raise RuntimeError("Missing pooled R093 B=144 rows")
    left, right = 610.0, 960.0
    top, bottom = 82.0, 330.0
    body = [
        svg_text(520, 38, "(b)", size=23, anchor="start", weight="bold"),
        svg_text(567, 38, "Fresh-library audit", size=20, anchor="start", weight="bold"),
        svg_text(567, 62, "128 routes; B=144", size=15.5, anchor="start", color=GREY),
    ]

    def y_coord(value: float) -> float:
        return bottom - value * (bottom - top)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_coord(tick)
        body.append(svg_line(left, y, right, y, color=LIGHT_GREY, width=1))
        body.append(svg_text(left - 10, y + 6, f"{100 * tick:.0f}", size=16, anchor="end"))
    body.extend(
        [
            svg_line(left, top, left, bottom, color=DARK, width=1.3),
            svg_line(left, bottom, right, bottom, color=DARK, width=1.3),
            svg_text(left - 50, (top + bottom) / 2, "Successful routes (%)", size=17, rotate=-90),
        ]
    )
    categories = (
        ("exact_oracle_best", "Exact"),
        ("tolerant_oracle_best", "Tolerant"),
        ("oracle_top2", "Top-2"),
    )
    centers = (675.0, 785.0, 895.0)
    for center, (field, label) in zip(centers, categories):
        prop_count = int(selected["propagated_physics"][field])
        raw_count = int(selected["raw_residual"][field])
        raw_y = y_coord(raw_count / 128)
        prop_y = y_coord(prop_count / 128)
        body.extend(
            [
                svg_line(center, raw_y, center, prop_y, color=GREY, width=2.2),
                svg_circle(center, raw_y, 6.2, fill=ORANGE),
                svg_circle(center, prop_y, 6.2, fill=BLUE),
                svg_text(center, bottom + 28, label, size=17),
                svg_text(center, prop_y + 20, f"{prop_count}/128", size=15.5, color=BLUE, weight="bold"),
                svg_text(center + 12, raw_y + 5, f"{raw_count}/128", size=15.5, anchor="start", color=ORANGE, weight="bold"),
            ]
        )
    body.extend(
        [
            svg_circle(662, 413, 5.5, fill=BLUE),
            svg_text(677, 419, "Propagated", size=15.5, anchor="start"),
            svg_circle(815, 413, 5.5, fill=ORANGE),
            svg_text(830, 419, "Raw residual", size=15.5, anchor="start"),
        ]
    )
    return body


def render() -> None:
    """Write the editable SVG and vector PDF."""
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, [*budget_panel(), *fresh_library_panel()])


if __name__ == "__main__":
    render()
