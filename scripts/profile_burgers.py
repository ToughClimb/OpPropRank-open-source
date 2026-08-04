#!/usr/bin/env python3
"""Profile one Burgers truth solve and one linearized correction.

The script prints a JSON record suitable for R003/R004 smoke tracking.  Launch
from the repository root with ``PYTHONPATH=src``.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import yaml

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    build_linearized_correction_system,
    burgers_defect,
    jacobian_finite_difference_relative_error,
    periodic_l2_norm,
    solve_burgers_truth,
    solve_built_linearized_correction,
)


def _rss_megabytes(process: psutil.Process | None = None) -> float:
    active_process = psutil.Process() if process is None else process
    return active_process.memory_info().rss / (1024.0**2)


def _profile_stage(
    function: Callable[[], Any],
    *,
    sample_interval_seconds: float,
) -> tuple[Any, dict[str, float | int]]:
    """Profile wall time and a stage-local sampled RSS high-water mark."""

    if sample_interval_seconds <= 0.0:
        raise ValueError("sample_interval_seconds must be positive")
    process = psutil.Process()
    rss_before = _rss_megabytes(process)
    sampled_peak = rss_before
    rss_sample_count = 1
    sampling_started = threading.Event()
    sampling_stopped = threading.Event()

    def sample_rss() -> None:
        nonlocal rss_sample_count, sampled_peak
        while not sampling_stopped.is_set():
            sampled_peak = max(sampled_peak, _rss_megabytes(process))
            rss_sample_count += 1
            sampling_started.set()
            sampling_stopped.wait(sample_interval_seconds)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    sampling_started.wait()
    start = time.perf_counter()
    try:
        result = function()
    finally:
        wall_seconds = time.perf_counter() - start
        sampling_stopped.set()
        sampler.join()
    rss_after = _rss_megabytes(process)
    rss_sample_count += 1
    sampled_peak = max(sampled_peak, rss_after)
    return result, {
        "wall_seconds": wall_seconds,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": rss_after - rss_before,
        "sampled_peak_rss_mb": sampled_peak,
        "sampled_peak_rss_increase_mb": max(0.0, sampled_peak - rss_before),
        "rss_sample_interval_seconds": sample_interval_seconds,
        "rss_sample_count": rss_sample_count,
    }


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("profile config must contain a mapping")
    return config


def run_profile(config: dict[str, Any]) -> dict[str, Any]:
    np.random.seed(int(config["seed"]))
    space = config["space"]
    physical_time = config["physical_time"]
    pde = config["pde"]
    truth_options = config["truth_solver"]
    candidate_options = config["candidate"]
    linear_options = config["linear_solver"]
    jvp_options = config["jvp_check"]
    profiling_options = config.get("profiling", {})
    sample_interval_seconds = float(
        profiling_options.get("rss_sample_interval_seconds", 1.0e-3)
    )

    grid = PeriodicFourierGrid(
        num_points=int(space["num_points"]),
        physical_length=float(space["physical_length"]),
    )
    time_grid = TimeGrid.uniform(
        physical_start_time=float(physical_time["start"]),
        physical_final_time=float(physical_time["final"]),
        num_physical_steps=int(physical_time["num_steps"]),
    )
    viscosity = float(pde["viscosity"])
    x = grid.physical_points
    initial_state = (
        float(pde["initial_mode_1_amplitude"]) * np.sin(x)
        + float(pde["initial_mode_2_amplitude"]) * np.cos(2.0 * x)
    )

    coarse_internal_step = float(truth_options["max_internal_physical_step"])
    refinement_factor = float(truth_options["refinement_factor"])
    if refinement_factor <= 1.0:
        raise ValueError("truth_solver.refinement_factor must exceed 1")
    refined_internal_step = coarse_internal_step / refinement_factor

    truth_coarse, truth_profile = _profile_stage(
        lambda: solve_burgers_truth(
            initial_state,
            viscosity=viscosity,
            time_grid=time_grid,
            grid=grid,
            max_internal_physical_step=coarse_internal_step,
            cfl_safety=float(truth_options["cfl_safety"]),
        ),
        sample_interval_seconds=sample_interval_seconds,
    )
    truth, truth_refinement_profile = _profile_stage(
        lambda: solve_burgers_truth(
            initial_state,
            viscosity=viscosity,
            time_grid=time_grid,
            grid=grid,
            max_internal_physical_step=refined_internal_step,
            cfl_safety=float(truth_options["cfl_safety"]),
        ),
        sample_interval_seconds=sample_interval_seconds,
    )
    truth_difference = truth - truth_coarse
    terminal_truth_difference_l2 = periodic_l2_norm(truth_difference[-1], grid)
    trajectory_difference_l2 = np.asarray(
        [periodic_l2_norm(field, grid) for field in truth_difference],
        dtype=np.float64,
    )
    trajectory_rms_truth_difference_l2 = float(
        np.sqrt(np.mean(trajectory_difference_l2**2))
    )
    richardson_denominator = refinement_factor**4 - 1.0

    normalized = time_grid.normalized[:, None]
    perturbation_amplitude = float(candidate_options["perturbation_amplitude"])
    perturbation = perturbation_amplitude * (
        (1.0 + 0.25 * normalized) * np.cos(3.0 * x)[None, :]
        + 0.2 * normalized * np.sin(2.0 * x)[None, :]
    )
    candidate = truth + perturbation
    candidate_defect = burgers_defect(
        candidate,
        initial_state=initial_state,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
    )

    tangent_system, tangent_build_profile = _profile_stage(
        lambda: build_linearized_correction_system(
            candidate,
            initial_state=initial_state,
            viscosity=viscosity,
            time_grid=time_grid,
            grid=grid,
        ),
        sample_interval_seconds=sample_interval_seconds,
    )
    correction, tangent_solve_profile = _profile_stage(
        lambda: solve_built_linearized_correction(
            tangent_system,
            relative_tolerance=float(linear_options["relative_tolerance"]),
            maximum_iterations=int(linear_options["maximum_iterations"]),
        ),
        sample_interval_seconds=sample_interval_seconds,
    )

    jvp_direction = (
        (0.7 - 0.2 * normalized) * np.sin(x)[None, :]
        + 0.1 * normalized * np.cos(4.0 * x)[None, :]
    )
    jvp_relative_error = jacobian_finite_difference_relative_error(
        candidate,
        jvp_direction,
        initial_state=initial_state,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
        finite_difference_step=float(jvp_options["finite_difference_step"]),
    )
    corrected_defect = burgers_defect(
        candidate + correction.trajectory,
        initial_state=initial_state,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
    )

    return {
        "contract": {
            "dtype": "float64",
            "space_discretization": "periodic Fourier with strict 2/3 dealiasing",
            "candidate_time_discretization": "physical-time backward Euler",
            "truth_time_discretization": "physical-time RK4",
            "primary_task_output": "terminal state u(T)",
            "primary_task_metric": "dx-weighted periodic L2",
            "memory_measurement": "stage-local sampled process RSS",
            "physical_time_range": [
                float(time_grid.physical[0]),
                float(time_grid.physical[-1]),
            ],
            "normalized_time_range": [
                float(time_grid.normalized[0]),
                float(time_grid.normalized[-1]),
            ],
            "num_space_points": grid.num_points,
            "num_output_physical_steps": time_grid.physical.size - 1,
        },
        "truth_solve": {
            **truth_profile,
            "max_internal_physical_step": coarse_internal_step,
            "trajectory_l2": float(np.linalg.norm(truth_coarse)),
            "terminal_periodic_l2": periodic_l2_norm(truth_coarse[-1], grid),
        },
        "truth_refinement_solve": {
            **truth_refinement_profile,
            "max_internal_physical_step": refined_internal_step,
            "trajectory_l2": float(np.linalg.norm(truth)),
            "terminal_periodic_l2": periodic_l2_norm(truth[-1], grid),
        },
        "truth_discretization": {
            "method": "same-output-grid coarse/refined internal-step difference",
            "refinement_factor": refinement_factor,
            "terminal_periodic_l2_difference": terminal_truth_difference_l2,
            "trajectory_rms_periodic_l2_difference": (
                trajectory_rms_truth_difference_l2
            ),
            "rk4_richardson_terminal_l2_estimate": (
                terminal_truth_difference_l2 / richardson_denominator
            ),
            "richardson_assumption": "fourth-order temporal asymptotic regime",
        },
        "tangent_build": {
            **tangent_build_profile,
            "num_diagonal_operators": len(tangent_system.diagonal_operators),
            "includes_full_defect": True,
            "includes_preconditioners": True,
        },
        "tangent_solve": {
            **tangent_solve_profile,
            "iterations_total": int(sum(correction.iterations_per_step)),
            "iterations_max_per_step": int(max(correction.iterations_per_step)),
            "inner_iteration_hard_limit_per_step": int(
                linear_options["maximum_iterations"]
            ),
            "relative_linear_residual": correction.relative_linear_residual,
            "includes_final_linear_residual_check": True,
        },
        "tangent_total_wall_seconds": (
            tangent_build_profile["wall_seconds"]
            + tangent_solve_profile["wall_seconds"]
        ),
        "checks": {
            "full_candidate_defect_l2": candidate_defect.euclidean_norm(),
            "initial_candidate_defect_l2": float(
                np.linalg.norm(candidate_defect.initial)
            ),
            "post_correction_defect_l2": corrected_defect.euclidean_norm(),
            "jvp_relative_error": jvp_relative_error,
        },
        "process_rss_at_end_mb": _rss_megabytes(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/burgers_smoke.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path; stdout is always emitted.",
    )
    arguments = parser.parse_args()

    result = run_profile(_load_config(arguments.config))
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
