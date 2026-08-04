"""Truth-blind physics-diagnostic primitives used by the R085 audit.

This module deliberately has no dependency on truth-reveal or post-reveal
analysis code.  Keeping the numerical decoder here makes the executable
pre-truth boundary inspectable rather than relying on a convention about
which functions are called from a larger post-reveal module.
"""

from __future__ import annotations

import resource
import time
from typing import Any, Mapping

import numpy as np

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.fresh_pretruth_pipeline import (
    _burgers_estimate,
    _reaction_estimate,
    _reaction_field_weights,
)
from opproprank.reaction_diffusion import DirichletGrid2D


def timed_physics_solve(
    pde: str,
    candidates: np.ndarray,
    spec: Any,
    diagnostic_config: Mapping[str, Any],
    *,
    reference_policy: str = "arithmetic_mean",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the shared candidate-bundle decoder and solver telemetry."""

    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    if pde == "burgers":
        grid_config = diagnostic_config["grids"]["burgers"]
        solver = diagnostic_config["solvers"]["burgers_diagnostic"]
        grid = PeriodicFourierGrid(
            num_points=int(grid_config["common_space"]),
            physical_length=float(grid_config["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(grid_config["physical_start_time"]),
            physical_final_time=float(grid_config["physical_final_time"]),
            num_physical_steps=int(grid_config["physical_output_steps"]),
        )
        estimate, diagnostics = _burgers_estimate(
            np.asarray(candidates, dtype=np.float64),
            initial_state=spec.initial_state(grid.physical_points),
            viscosity=float(spec.viscosity),
            forcing=spec.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(time_grid.physical[-1]),
            ),
            grid=grid,
            time_grid=time_grid,
            maximum_internal_step=float(solver["maximum_internal_step"]),
            cfl_safety=float(solver["cfl_safety"]),
            method=str(solver["method"]),
            reference_policy=reference_policy,
        )
    elif pde == "reaction_diffusion":
        grid_config = diagnostic_config["grids"]["reaction_diffusion"]
        solver = diagnostic_config["solvers"]["reaction_diffusion_diagnostic"]
        grid = DirichletGrid2D(
            interior_points=int(grid_config["common_interior"]),
            physical_length=float(grid_config["physical_length"]),
        )
        estimate, diagnostics = _reaction_estimate(
            np.asarray(candidates, dtype=np.float64),
            coefficient=spec.coefficient(
                grid.physical_points, grid.physical_points
            ),
            forcing=spec.forcing(grid.physical_points, grid.physical_points),
            reaction_linear=float(spec.reaction_linear),
            reaction_cubic=float(spec.reaction_cubic),
            grid=grid,
            relative_tolerance=float(solver["linear_relative_tolerance"]),
            maximum_iterations=int(solver["maximum_linear_iterations"]),
            reference_policy=reference_policy,
        )
    else:
        raise ValueError(pde)
    return np.asarray(estimate, dtype=np.float64), {
        **diagnostics,
        "wall_seconds": time.perf_counter() - wall_started,
        "cpu_seconds": time.process_time() - cpu_started,
        "process_peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        ),
    }


def task_output(pde: str, candidate: np.ndarray) -> np.ndarray:
    """Project a full candidate state to the frozen deployment task."""

    return np.asarray(
        candidate[-1] if pde == "burgers" else candidate,
        dtype=np.float64,
    )


def task_weights(
    pde: str,
    diagnostic_config: Mapping[str, Any],
) -> np.ndarray:
    """Return the frozen physical-quadrature weights for the task."""

    if pde == "burgers":
        config = diagnostic_config["grids"]["burgers"]
        count = int(config["common_space"])
        return np.full(
            count,
            float(config["physical_length"]) / count,
            dtype=np.float64,
        )
    if pde != "reaction_diffusion":
        raise ValueError(pde)
    config = diagnostic_config["grids"]["reaction_diffusion"]
    grid = DirichletGrid2D(
        interior_points=int(config["common_interior"]),
        physical_length=float(config["physical_length"]),
    )
    return _reaction_field_weights(grid)


def task_scores(
    points: np.ndarray,
    reference: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute candidate squared Hilbert distances to one reference."""

    axes = tuple(range(1, points.ndim))
    return np.sum(
        weights[None, ...] * (points - reference[None, ...]) ** 2,
        axis=axes,
    )


__all__ = [
    "task_output",
    "task_scores",
    "task_weights",
    "timed_physics_solve",
]
