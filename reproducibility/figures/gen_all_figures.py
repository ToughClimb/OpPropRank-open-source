#!/usr/bin/env python3
"""Regenerate every manuscript figure from frozen evidence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


FIGURE_DIR = Path(__file__).resolve().parent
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


if __name__ == "__main__":
    main()
