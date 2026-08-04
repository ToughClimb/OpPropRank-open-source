#!/usr/bin/env python3
"""Run the dev-only R060 reaction--diffusion numerical contract audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import yaml


_THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_THREAD_BOOTSTRAP_VARIABLE = "OPPROPRANK_R060_THREAD_BOOTSTRAPPED"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/reaction_diffusion_contract_audit.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Permit a dirty worktree for a non-evidentiary sanity prefix.",
    )
    return parser


def _configure_threads_before_numerical_import(config_path: Path) -> bool:
    """Apply the declared limit before importing NumPy/SciPy-backed code."""

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        value = raw["execution"]["thread_limit"]
    except (OSError, TypeError, KeyError, yaml.YAMLError):
        return False
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return False
    for name in _THREAD_LIMIT_VARIABLES:
        os.environ[name] = str(value)
    os.environ[_THREAD_BOOTSTRAP_VARIABLE] = "1"
    return True


def main() -> None:
    arguments = _parser().parse_args()
    resolved_config = arguments.config.resolve()
    if os.environ.get(_THREAD_BOOTSTRAP_VARIABLE) != "1":
        if _configure_threads_before_numerical_import(resolved_config):
            os.execv(
                sys.executable,
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                ],
            )
    from opproprank.reaction_diffusion_pipeline import (
        run_reaction_diffusion_contract_audit,
    )

    repository_root = Path(__file__).resolve().parents[1]
    summary = run_reaction_diffusion_contract_audit(
        config_path=resolved_config,
        output_directory=arguments.output_dir.resolve(),
        repository_root=repository_root,
        allow_dirty=arguments.allow_dirty,
    )
    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
