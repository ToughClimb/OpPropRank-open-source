#!/usr/bin/env python3
"""Render propagated-versus-raw pairwise accuracy in every reported cell."""

from __future__ import annotations

import csv
from pathlib import Path

from paper_plot_style import (
    BLUE,
    DARK,
    GREY,
    LIGHT_GREY,
    MID_GREY,
    ORANGE,
    svg_circle,
    svg_line,
    svg_text,
    write_svg_pdf,
)


SOURCE = Path(__file__).resolve().parent.parent / "figure_data"
OUTPUT = Path(__file__).with_name("cellwise_advantage")
WIDTH = 1100
HEIGHT = 750


def csv_rows(name: str) -> list[dict[str, str]]:
    """Read one compact frozen CSV table."""
    with (SOURCE / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def short_pde(value: str) -> str:
    """Return a compact PDE label."""
    return {"burgers": "B", "reaction_diffusion": "RD", "sine_gordon": "SG"}[value]


def short_index(value: str, prefix: str) -> str:
    """Return a compact one-based ensemble or replicate label."""
    number = value[1:]
    return f"{prefix} {number}"


def load() -> list[dict[str, object]]:
    """Assemble 8 + 16 + 8 comparable within-cell contrasts."""
    output: list[dict[str, object]] = []
    for row in csv_rows("R081_CELL_RESULTS.csv"):
        if row["cell_id"] == "pooled":
            continue
        output.append(
            {
                "population": "Prospective",
                "label": (
                    f"{short_pde(row['pde'])} · {row['architecture'].upper()} · "
                    f"{short_index(row['ensemble'], 'ens.')}"
                ),
                "sort": (row["pde"], row["architecture"], row["ensemble"]),
                "propagated": float(row["propagated_pair_accuracy"]),
                "raw": float(row["raw_pair_accuracy"]),
            }
        )

    r093 = csv_rows("R093_C1_CELL_RESULTS.csv")
    groups = sorted({row["group"] for row in r093 if row["scope"] == "cell"})
    for group in groups:
        prop = [
            row
            for row in r093
            if row["scope"] == "cell" and row["group"] == group and row["method"] == "propagated_physics"
        ]
        raw = [
            row
            for row in r093
            if row["scope"] == "cell" and row["group"] == group and row["method"] == "raw_residual"
        ]
        if len(prop) != 1 or len(raw) != 1:
            raise RuntimeError(f"Incomplete R093 contrast for {group}")
        row = prop[0]
        output.append(
            {
                "population": "Fresh libraries",
                "label": (
                    f"{short_pde(row['pde'])} · {row['architecture'].upper()} · "
                    f"{short_index(row['replicate'], 'rep.')}"
                ),
                "sort": (row["pde"], row["architecture"], row["replicate"]),
                "propagated": float(row["strict_pair_accuracy"]),
                "raw": float(raw[0]["strict_pair_accuracy"]),
            }
        )

    for row in csv_rows("R095_CELL_RESULTS.csv"):
        output.append(
            {
                "population": "Sine–Gordon",
                "label": (
                    f"SG · {row['architecture'].upper()} · "
                    f"{short_index(row['replicate'], 'rep.')}"
                ),
                "sort": (row["architecture"], row["replicate"]),
                "propagated": float(row["propagated_pair_accuracy"]),
                "raw": float(row["raw_pair_accuracy"]),
            }
        )

    counts = {
        population: sum(row["population"] == population for row in output)
        for population in ("Prospective", "Fresh libraries", "Sine–Gordon")
    }
    if counts != {"Prospective": 8, "Fresh libraries": 16, "Sine–Gordon": 8}:
        raise RuntimeError(f"Unexpected cell counts: {counts}")
    if not all(float(row["propagated"]) > float(row["raw"]) for row in output):
        raise RuntimeError("At least one plotted cell does not have a positive paired advantage")
    return output


def render_panel(
    *,
    data: list[dict[str, object]],
    population: str,
    convention: str,
    panel_label: str,
    left: float,
    top: float,
    width: float,
    row_area: float,
    label_width: float,
) -> list[str]:
    """Render one population's cell-level dumbbells."""
    selected = sorted(
        (row for row in data if row["population"] == population),
        key=lambda row: row["sort"],
    )
    label_right = left + label_width - 12
    plot_left = left + label_width
    plot_right = left + width - 12
    data_top = top + 61
    spacing = row_area / len(selected)
    body: list[str] = [
        svg_text(left, top, panel_label, size=22, anchor="start", weight="bold"),
        svg_text(left + 43, top, population, size=19, anchor="start", weight="bold"),
        svg_text(left + 43, top + 24, convention, size=16, anchor="start", color=GREY),
    ]

    def x_coord(value: float) -> float:
        return plot_left + (value - 0.25) / 0.75 * (plot_right - plot_left)

    for tick in (0.25, 0.5, 0.75, 1.0):
        x = x_coord(tick)
        body.append(svg_line(x, data_top - 9, x, data_top + row_area + 2, color=LIGHT_GREY, width=1))
        body.append(svg_text(x, data_top + row_area + 24, f"{100 * tick:.0f}", size=16))

    for index, row in enumerate(selected):
        y = data_top + (index + 0.5) * spacing
        raw_x = x_coord(float(row["raw"]))
        propagated_x = x_coord(float(row["propagated"]))
        body.extend(
            [
                svg_text(label_right, y + 5, str(row["label"]), size=15.5, anchor="end"),
                svg_line(raw_x, y, propagated_x, y, color=MID_GREY, width=2.2),
                svg_circle(raw_x, y, 5.2, fill=ORANGE),
                svg_circle(propagated_x, y, 5.2, fill=BLUE),
            ]
        )
    body.extend(
        [
            svg_line(plot_left, data_top + row_area + 2, plot_right, data_top + row_area + 2, color=DARK, width=1.3),
            svg_text((plot_left + plot_right) / 2, data_top + row_area + 49, "Pairwise accuracy (%)", size=17),
            svg_text(
                (plot_left + plot_right) / 2,
                data_top + row_area + 75,
                f"Δ > 0 in {len(selected)}/{len(selected)} cells",
                size=16,
                color=DARK,
                weight="bold",
            ),
        ]
    )
    return body


def render() -> None:
    """Write the editable SVG and vector PDF."""
    data = load()
    body = [
        svg_circle(410, 728, 5.5, fill=BLUE),
        svg_text(426, 734, "Propagated physics", size=16, anchor="start"),
        svg_circle(650, 728, 5.5, fill=ORANGE),
        svg_text(666, 734, "Raw residual", size=16, anchor="start"),
    ]
    body.extend(
        render_panel(
            data=data,
            population="Fresh libraries",
            convention="strict pairs · 16 cells",
            panel_label="(a)",
            left=20,
            top=30,
            width=520,
            row_area=500,
            label_width=155,
        )
    )
    body.extend(
        render_panel(
            data=data,
            population="Prospective",
            convention="reference non-ties · 8 cells",
            panel_label="(b)",
            left=570,
            top=30,
            width=510,
            row_area=205,
            label_width=140,
        )
    )
    body.extend(
        render_panel(
            data=data,
            population="Sine–Gordon",
            convention="conservative strict pairs · 8 cells",
            panel_label="(c)",
            left=570,
            top=385,
            width=510,
            row_area=175,
            label_width=140,
        )
    )
    write_svg_pdf(OUTPUT, WIDTH, HEIGHT, body)


if __name__ == "__main__":
    render()
