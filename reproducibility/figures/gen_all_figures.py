#!/usr/bin/env python3
"""Regenerate every manuscript figure from frozen evidence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


FIGURE_DIR = Path(__file__).resolve().parent
REPOSITORY = FIGURE_DIR.parents[1]
FIGURE_DATA = FIGURE_DIR.parent / "figure_data"
FIGURE_SCRIPTS = (
    "gen_headline_results.py",
    "gen_pairwise_alignment.py",
    "gen_cellwise_advantage.py",
    "gen_operational_profile.py",
    "gen_component_timing.py",
    "gen_reliability_audit.py",
)


def main() -> None:
    """Run each deterministic figure generator in dependency order."""
    for name in FIGURE_SCRIPTS:
        subprocess.run(
            [sys.executable, str(FIGURE_DIR / name)],
            check=True,
            cwd=FIGURE_DIR.parent,
        )
    for suffix in ("pdf", "svg"):
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "figures/r102/gen_pair_margin.py"),
                "--input",
                str(FIGURE_DATA / "R102_PAIR_VALIDATION.csv"),
                "--output",
                str(FIGURE_DIR / f"r102_pair_margin.{suffix}"),
            ],
            check=True,
            cwd=REPOSITORY,
        )
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "figures/r102/gen_state_containment.py"),
                "--input",
                str(FIGURE_DATA / "R102_CASE_VALIDATION.csv"),
                "--pair-input",
                str(FIGURE_DATA / "R102_PAIR_VALIDATION.csv"),
                "--output",
                str(FIGURE_DIR / f"r102_state_containment.{suffix}"),
            ],
            check=True,
            cwd=REPOSITORY,
        )


if __name__ == "__main__":
    main()
