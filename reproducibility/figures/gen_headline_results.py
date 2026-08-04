#!/usr/bin/env python3
"""Render registered headline estimators with their distinct conventions."""

from __future__ import annotations

import csv
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    GREY,
    LIGHT_GREY,
    ORANGE,
    WHITE,
    svg_circle,
    svg_line,
    svg_rect,
    svg_text,
    write_svg_pdf,
)


DATA_DIR = Path(__file__).resolve().parent.parent / "figure_data"
SOURCE = DATA_DIR / "headline_metrics.csv"
OUTPUT = Path(__file__).with_name("headline_results")
WIDTH = 1180
HEIGHT = 535
POPULATIONS = (
    ("Prospective", "Two-PDE"),
    ("Fresh libraries", "Fresh libs."),
    ("Third PDE", "Sine–Gordon"),
    ("Public PDEBench", "PDEBench"),
)
METHODS = ("Propagated physics", "Raw residual")
COLORS = {"Propagated physics": BLUE, "Raw residual": ORANGE}


def load() -> list[dict[str, str]]:
    """Load the compact, checksum-traced headline table."""
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    if len(data) != 16:
        raise RuntimeError(f"Expected 16 headline rows, found {len(data)}")
    return data


def unique(data: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    """Return one row matching a population, metric, and method."""
    selected = [
        row
        for row in data
        if all(row.get(key) == value for key, value in criteria.items())
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one row for {criteria}, found {len(selected)}")
    return selected[0]


def diamond(x: float, y: float, radius: float) -> str:
    """Return a hollow diamond marker."""
    points = " ".join(
        f"{px:.2f},{py:.2f}"
        for px, py in ((x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y))
    )
    return f'<polygon points="{points}" fill="{WHITE}" stroke="{GREY}" stroke-width="2"/>'


def render_panel(
    data: list[dict[str, str]],
    *,
    left: float,
    metric: str,
    panel_label: str,
    title: str,
    show_auxiliary: bool,
) -> list[str]:
    """Render one paired point-and-interval accuracy panel."""
    top = 88.0
    bottom = 393.0
    panel_width = 460.0
    body: list[str] = [
        svg_text(left - 43, 61, panel_label, size=23, anchor="start", weight="bold"),
        svg_text(left + panel_width / 2, 60, title, size=19.5, weight="bold"),
    ]

    def y_coord(value: float) -> float:
        return bottom - value * (bottom - top)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_coord(tick)
        body.append(svg_line(left, y, left + panel_width, y, color=LIGHT_GREY, width=1))
        body.append(svg_text(left - 12, y + 6, f"{100 * tick:.0f}", size=17, anchor="end"))
    body.extend(
        [
            svg_line(left, top, left, bottom, color=DARK, width=1.4),
            svg_line(left, bottom, left + panel_width, bottom, color=DARK, width=1.4),
            svg_text(left - 54, (top + bottom) / 2, "Accuracy (%)", size=18, rotate=-90),
        ]
    )

    centers = tuple(
        left + panel_width * (index + 0.5) / len(POPULATIONS)
        for index in range(len(POPULATIONS))
    )
    for center, (population, display_population) in zip(centers, POPULATIONS):
        convention = unique(
            data,
            population=population,
            metric=metric,
            method="Propagated physics",
        )["convention"]
        for method, offset in (("Propagated physics", -15), ("Raw residual", 15)):
            row = unique(data, population=population, metric=metric, method=method)
            estimate = float(row["estimate"])
            low = float(row["ci_low"])
            high = float(row["ci_high"])
            x = center + offset
            y = y_coord(estimate)
            low_y = y_coord(low)
            high_y = y_coord(high)
            color = COLORS[method]
            body.extend(
                [
                    svg_line(x, high_y, x, low_y, color=color, width=2),
                    svg_line(x - 6, high_y, x + 6, high_y, color=color, width=2),
                    svg_line(x - 6, low_y, x + 6, low_y, color=color, width=2),
                    svg_circle(x, y, 7, fill=color),
                ]
            )
            label_y = y + 22 if estimate > 0.90 else y - 12
            body.append(svg_text(x, label_y, f"{100 * estimate:.1f}", size=17, color=color, weight="bold"))

        body.append(svg_text(center, bottom + 29, display_population, size=15.5, weight="bold"))
        if metric == "pairwise":
            convention_lines = {
                "Prospective": ("non-tie pairs",),
                "Fresh libraries": ("strict pairs",),
                "Third PDE": ("strict; unresolved", "= error"),
                "Public PDEBench": ("strict pairs", "fixed library"),
            }[population]
            for line_index, line in enumerate(convention_lines):
                body.append(
                    svg_text(
                        center,
                        bottom + 53 + 19 * line_index,
                        line,
                        size=14.5,
                        color=GREY,
                    )
                )

    if show_auxiliary:
        x = centers[0] - 15
        value = 49176 / 53760
        y = y_coord(value)
        body.append(diamond(x, y, 6.5))
        body.append(svg_text(x + 12, y + 21, "all-pair 91.5", size=15.5, anchor="start", color=GREY))
    return body


def render() -> None:
    """Write the editable SVG and vector PDF."""
    data = load()
    body = [
        svg_rect(318, 12, 22, 15, fill=BLUE),
        svg_text(350, 27, "Propagated physics", size=17, anchor="start"),
        svg_rect(540, 12, 22, 15, fill=ORANGE),
        svg_text(572, 27, "Raw residual", size=17, anchor="start"),
        diamond(735, 20, 6),
        svg_text(750, 27, "Prospective all-pair three-way", size=16, anchor="start", color=GREY),
    ]
    body.extend(
        render_panel(
            data,
        left=75,
            metric="pairwise",
            panel_label="(a)",
            title="Pairwise ranking",
            show_auxiliary=True,
        )
    )
    body.extend(
        render_panel(
            data,
        left=650,
            metric="exact_top1",
            panel_label="(b)",
            title="Exact best checkpoint",
            show_auxiliary=False,
        )
    )
    body.append(svg_text(590, 525, "Frozen evidence population", size=18))
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, body)


if __name__ == "__main__":
    render()
