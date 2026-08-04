#!/usr/bin/env python3
"""Small standard-library SVG toolkit for the paper's data figures."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape


BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#7A5195"
SKY = "#56B4E9"
GREY = "#777777"
LIGHT_GREY = "#E6E6E6"
MID_GREY = "#B8B8B8"
DARK = "#222222"
WHITE = "#FFFFFF"
FONT = "DejaVu Serif,Times New Roman,serif"


def svg_text(
    x: float,
    y: float,
    value: str,
    *,
    size: float = 16,
    anchor: str = "middle",
    weight: str = "normal",
    color: str = DARK,
    rotate: float | None = None,
    italic: bool = False,
) -> str:
    """Return one escaped SVG text element."""
    transform = "" if rotate is None else f' transform="rotate({rotate:g} {x:g} {y:g})"'
    style = ' font-style="italic"' if italic else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size:g}" font-weight="{weight}" '
        f'fill="{color}"{style}{transform}>{escape(value)}</text>'
    )


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = DARK,
    width: float = 1.5,
    dash: str | None = None,
) -> str:
    """Return one SVG line element."""
    dash_attr = "" if dash is None else f' stroke-dasharray="{dash}"'
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width:g}"{dash_attr}/>'
    )


def svg_rect(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str = "none",
    stroke: str = "none",
    stroke_width: float = 1,
    radius: float = 0,
    opacity: float = 1,
) -> str:
    """Return one SVG rectangle element."""
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'rx="{radius:.2f}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{stroke_width:g}" opacity="{opacity:g}"/>'
    )


def svg_circle(
    x: float,
    y: float,
    radius: float,
    *,
    fill: str,
    stroke: str = WHITE,
    stroke_width: float = 1.5,
) -> str:
    """Return one SVG circle element."""
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{stroke_width:g}"/>'
    )


def svg_polyline(
    points: list[tuple[float, float]],
    *,
    color: str,
    width: float = 2.5,
    dash: str | None = None,
    fill: str = "none",
) -> str:
    """Return one SVG polyline element."""
    encoded = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dash_attr = "" if dash is None else f' stroke-dasharray="{dash}"'
    return (
        f'<polyline points="{encoded}" fill="{fill}" stroke="{color}" '
        f'stroke-width="{width:g}" stroke-linejoin="round" '
        f'stroke-linecap="round"{dash_attr}/>'
    )


def interpolate_hex(low: str, high: str, fraction: float) -> str:
    """Linearly interpolate between two hexadecimal colours."""
    fraction = min(1.0, max(0.0, fraction))
    a = tuple(int(low[index:index + 2], 16) for index in (1, 3, 5))
    b = tuple(int(high[index:index + 2], 16) for index in (1, 3, 5))
    rgb = tuple(round(x + fraction * (y - x)) for x, y in zip(a, b))
    return "#" + "".join(f"{channel:02X}" for channel in rgb)


def write_svg_pdf(
    output_stem: Path,
    width: int,
    height: int,
    body: list[str],
) -> tuple[Path, Path]:
    """Write an editable SVG and convert it to vector PDF."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")
    document = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        svg_rect(0, 0, width, height, fill=WHITE),
        *body,
        "</svg>",
    ]
    svg_path.write_text("\n".join(document) + "\n", encoding="utf-8")
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert is required to produce vector PDFs")
    subprocess.run(
        [converter, "-f", "pdf", str(svg_path), "-o", str(pdf_path)],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": os.environ.get("SOURCE_DATE_EPOCH", "0")},
    )
    if pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Empty PDF output: {pdf_path}")
    print(f"Wrote {svg_path}")
    print(f"Wrote {pdf_path}")
    return svg_path, pdf_path
