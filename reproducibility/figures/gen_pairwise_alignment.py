#!/usr/bin/env python3
"""Render all registered R081 non-tie gap alignments as density maps."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    GREY,
    ORANGE,
    PURPLE,
    WHITE,
    interpolate_hex,
    svg_circle,
    svg_line,
    svg_polyline,
    svg_rect,
    svg_text,
    write_svg_pdf,
)


DATA_DIR = Path(__file__).resolve().parent.parent / "figure_data"
SOURCE = DATA_DIR / "r081_pair_alignment_bins.csv"
MANIFEST = DATA_DIR / "manifest.json"
MARGIN_SOURCE = DATA_DIR.parent / "analysis_data" / "prospective_margin_deciles.csv"
OUTPUT = Path(__file__).with_name("pairwise_alignment")
WIDTH = 1500
HEIGHT = 535
METHODS = ("Propagated physics", "Raw residual")


def load() -> tuple[int, dict[str, dict[tuple[int, int], int]], dict[str, int]]:
    """Load binned densities and independently stored recount checks."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    summary = manifest["checks"]["alignment"]
    n_bins = int(summary["n_bins"])
    correct = {key: int(value) for key, value in summary["correct"].items()}
    by_method: dict[str, dict[tuple[int, int], int]] = {method: {} for method in METHODS}
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            by_method[method][(int(row["x_bin"]), int(row["y_bin"]))] = int(row["count"])
    for method in METHODS:
        if sum(by_method[method].values()) != 49323:
            raise RuntimeError(f"Unexpected alignment denominator for {method}")
    return n_bins, by_method, correct


def load_margin_deciles() -> dict[str, list[tuple[int, float]]]:
    """Load the independently derived within-cell margin-decile recount."""
    by_method: dict[str, list[tuple[int, float]]] = {
        "propagated": [],
        "raw": [],
    }
    with MARGIN_SOURCE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            by_method[method].append(
                (
                    int(row["within_cell_truth_margin_decile"]),
                    100.0 * float(row["accuracy"]),
                )
            )
    for method, values in by_method.items():
        values.sort()
        if [decile for decile, _ in values] != list(range(1, 11)):
            raise RuntimeError(f"Incomplete margin deciles for {method}")
    return by_method


def render_panel(
    *,
    method: str,
    panel_label: str,
    left: float,
    n_bins: int,
    counts: dict[tuple[int, int], int],
    correct: int,
    global_max: int,
) -> list[str]:
    """Render one square density map."""
    top = 74.0
    size = 330.0
    bottom = top + size
    cell = size / n_bins
    body: list[str] = [
        svg_text(left - 70, 42, panel_label, size=28, anchor="start", weight="bold"),
        svg_text(left + size / 2, 42, method, size=26, weight="bold"),
    ]
    normalizer = math.log1p(global_max)
    for x_bin in range(n_bins):
        for y_bin in range(n_bins):
            count = counts.get((x_bin, y_bin), 0)
            if count == 0:
                continue
            x_sign = -1 if x_bin < n_bins / 2 else 1
            y_sign = -1 if y_bin < n_bins / 2 else 1
            high = BLUE if x_sign == y_sign else ORANGE
            fraction = math.log1p(count) / normalizer
            fill = interpolate_hex("#FCFCFC", high, 0.12 + 0.88 * fraction)
            x = left + x_bin * cell
            y = bottom - (y_bin + 1) * cell
            body.append(svg_rect(x, y, cell + 0.12, cell + 0.12, fill=fill))

    body.extend(
        [
            svg_rect(left, top, size, size, fill="none", stroke=DARK, stroke_width=1.4),
            svg_line(left + size / 2, top, left + size / 2, bottom, color=DARK, width=1.2),
            svg_line(left, top + size / 2, left + size, top + size / 2, color=DARK, width=1.2),
        ]
    )
    for tick, label in ((0.0, "−100"), (0.25, "−50"), (0.5, "0"), (0.75, "50"), (1.0, "100")):
        x = left + tick * size
        y = bottom - tick * size
        body.append(svg_line(x, bottom, x, bottom + 6, width=1))
        body.append(svg_text(x, bottom + 29, label, size=22))
        body.append(svg_line(left - 6, y, left, y, width=1))
        body.append(svg_text(left - 12, y + 7, label, size=22, anchor="end"))
    body.extend(
        [
            svg_text(left + size / 2, bottom + 61, "Reference gap percentile (%)", size=21),
            svg_text(left - 65, top + size / 2, "Diagnostic gap percentile (%)", size=21, rotate=-90),
            svg_text(
                left + size - 5,
                top + 20,
                f"{49323 - correct:,} sign reversals / 49,323",
                size=19,
                anchor="end",
                color=ORANGE,
                weight="bold",
            ),
        ]
    )
    return body


def render_margin_panel(values: dict[str, list[tuple[int, float]]]) -> list[str]:
    """Render non-tie sign accuracy across within-cell truth-margin deciles."""
    left, right = 1100.0, 1450.0
    top, bottom = 94.0, 404.0
    width = right - left
    height = bottom - top

    def x_position(decile: int) -> float:
        return left + (decile - 1) * width / 9

    def y_position(accuracy: float) -> float:
        return bottom - (accuracy - 50.0) * height / 50.0

    body: list[str] = [
        svg_text(1010, 42, "(c)", size=28, anchor="start", weight="bold"),
        svg_text(
            (left + right) / 2,
            42,
            "Accuracy across margin deciles",
            size=26,
            weight="bold",
        ),
    ]
    for accuracy in (50, 75, 100):
        y = y_position(float(accuracy))
        body.append(svg_line(left, y, right, y, color="#D8D8D8", width=1))
        body.append(svg_text(left - 15, y + 7, str(accuracy), size=22, anchor="end"))
    for decile in (1, 5, 10):
        x = x_position(decile)
        body.append(svg_line(x, bottom, x, bottom + 6, width=1))
        body.append(svg_text(x, bottom + 30, str(decile), size=22))
    body.extend(
        [
            svg_line(left, top, left, bottom, width=1.4),
            svg_line(left, bottom, right, bottom, width=1.4),
            svg_text((left + right) / 2, 469, "Within-cell absolute truth-margin decile", size=21),
            svg_text(1040, (top + bottom) / 2, "Sign accuracy (%)", size=21, rotate=-90),
        ]
    )
    styles = {
        "propagated": (PURPLE, "propagated physics"),
        "raw": (GREY, "raw residual"),
    }
    for method in ("propagated", "raw"):
        color, label = styles[method]
        points = [(x_position(decile), y_position(accuracy)) for decile, accuracy in values[method]]
        body.append(svg_polyline(points, color=color, width=4.0))
        body.extend(svg_circle(x, y, 5.5, fill=color, stroke=WHITE) for x, y in points)
        endpoint_x, endpoint_y = points[-1]
        body.append(
            svg_text(
                endpoint_x - 10,
                endpoint_y + (-9 if method == "propagated" else 7),
                label,
                size=20,
                anchor="end",
                color=color,
                weight="bold",
            )
        )
    return body


def render() -> None:
    """Write the editable SVG and vector PDF."""
    n_bins, by_method, correct = load()
    margin_values = load_margin_deciles()
    global_max = max(count for table in by_method.values() for count in table.values())
    body: list[str] = []
    body.extend(
        render_panel(
            method=METHODS[0],
            panel_label="(a)",
            left=125,
            n_bins=n_bins,
            counts=by_method[METHODS[0]],
            correct=correct[METHODS[0]],
            global_max=global_max,
        )
    )
    body.extend(
        render_panel(
            method=METHODS[1],
            panel_label="(b)",
            left=610,
            n_bins=n_bins,
            counts=by_method[METHODS[1]],
            correct=correct[METHODS[1]],
            global_max=global_max,
        )
    )
    body.extend(
        [
            svg_rect(190, 497, 28, 17, fill=BLUE),
            svg_text(230, 513, "same preferred candidate", size=21, anchor="start"),
            svg_rect(635, 497, 28, 17, fill=ORANGE),
            svg_text(675, 513, "reversed preference", size=21, anchor="start"),
        ]
    )
    body.extend(render_margin_panel(margin_values))
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, body)


if __name__ == "__main__":
    render()
