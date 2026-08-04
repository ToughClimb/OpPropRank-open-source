#!/usr/bin/env python3
"""Run the development-only R092 solver, tangent, and model sanity gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.models import CNO1dConfig, FNO2dConfig, build_cno1d_trajectory, build_fno2d
from opproprank.multigrid import periodic_fourier_resample
from opproprank.sine_gordon import (
    SineGordonTrajectory,
    sine_gordon_defect,
    sine_gordon_energy,
    sine_gordon_jacobian_finite_difference_relative_error,
    solve_sine_gordon_linearized_correction,
    solve_sine_gordon_truth,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _phase_error(
    observed: SineGordonTrajectory,
    expected_u: np.ndarray,
    expected_v: np.ndarray,
    grid: PeriodicFourierGrid,
) -> float:
    return float(
        np.sqrt(
            grid.physical_spacing
            * (
                np.sum((observed.displacement[-1] - expected_u) ** 2)
                + np.sum((observed.velocity[-1] - expected_v) ** 2)
            )
        )
    )


def _temporal_ladder() -> dict[str, object]:
    grid = PeriodicFourierGrid(48)
    wave_speed = 0.9
    amplitude = 0.2
    mode = 3
    frequency = 1.7
    spatial = grid.physical_points

    def exact(time_value: float) -> tuple[np.ndarray, np.ndarray]:
        u = amplitude * np.cos(mode * spatial) * np.cos(frequency * time_value)
        v = -amplitude * frequency * np.cos(mode * spatial) * np.sin(
            frequency * time_value
        )
        return u, v

    def forcing(time_value: float, points: np.ndarray) -> np.ndarray:
        u = amplitude * np.cos(mode * points) * np.cos(frequency * time_value)
        return (-frequency**2 + wave_speed**2 * mode**2) * u + np.sin(u)

    u0, v0 = exact(0.0)
    exact_u, exact_v = exact(1.0)
    step_counts = (20, 40, 80, 160)
    errors = []
    runtimes = []
    for step_count in step_counts:
        time_grid = TimeGrid.uniform(
            physical_final_time=1.0,
            num_physical_steps=step_count,
        )
        started = time.perf_counter()
        trajectory = solve_sine_gordon_truth(
            u0,
            v0,
            wave_speed=wave_speed,
            time_grid=time_grid,
            grid=grid,
            forcing=forcing,
        )
        runtimes.append(time.perf_counter() - started)
        errors.append(_phase_error(trajectory, exact_u, exact_v, grid))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    return {
        "step_counts": list(step_counts),
        "errors": errors,
        "observed_orders": orders.tolist(),
        "runtimes_seconds": runtimes,
        "passed": bool(np.min(orders) > 1.9 and np.max(orders) < 2.1),
    }


def _energy_ladder() -> dict[str, object]:
    grid = PeriodicFourierGrid(48)
    wave_speed = 1.0
    initial_u = 0.35 * np.cos(2.0 * grid.physical_points)
    initial_v = 0.15 * np.sin(grid.physical_points)
    step_counts = (40, 80, 160, 320)
    relative_drifts = []
    for step_count in step_counts:
        time_grid = TimeGrid.uniform(
            physical_final_time=2.0,
            num_physical_steps=step_count,
        )
        trajectory = solve_sine_gordon_truth(
            initial_u,
            initial_v,
            wave_speed=wave_speed,
            time_grid=time_grid,
            grid=grid,
        )
        energies = np.asarray(
            [
                sine_gordon_energy(
                    u,
                    v,
                    wave_speed=wave_speed,
                    grid=grid,
                )
                for u, v in zip(
                    trajectory.displacement,
                    trajectory.velocity,
                    strict=True,
                )
            ]
        )
        relative_drifts.append(
            float(np.max(np.abs(energies - energies[0])) / energies[0])
        )
    orders = np.log2(
        np.asarray(relative_drifts[:-1]) / np.asarray(relative_drifts[1:])
    )
    return {
        "step_counts": list(step_counts),
        "maximum_relative_energy_drift": relative_drifts,
        "observed_orders": orders.tolist(),
        "passed": bool(np.min(orders) > 1.75 and relative_drifts[-1] < 1.0e-4),
    }


def _spatial_ladder() -> dict[str, object]:
    wave_speed = 1.0
    final_time = 0.5
    time_grid = TimeGrid.uniform(
        physical_final_time=final_time,
        num_physical_steps=640,
    )

    def initial_fields(grid: PeriodicFourierGrid) -> tuple[np.ndarray, np.ndarray]:
        x = grid.physical_points
        return 0.8 * np.cos(5.0 * x) + 0.3 * np.sin(7.0 * x), 0.1 * np.sin(3.0 * x)

    reference_grid = PeriodicFourierGrid(192)
    reference_u0, reference_v0 = initial_fields(reference_grid)
    reference = solve_sine_gordon_truth(
        reference_u0,
        reference_v0,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=reference_grid,
    )
    space_counts = (24, 48, 96)
    errors = []
    for count in space_counts:
        grid = PeriodicFourierGrid(count)
        u0, v0 = initial_fields(grid)
        observed = solve_sine_gordon_truth(
            u0,
            v0,
            wave_speed=wave_speed,
            time_grid=time_grid,
            grid=grid,
        )
        lifted_u = periodic_fourier_resample(
            observed.displacement[-1],
            reference_grid.num_points,
        )
        lifted_v = periodic_fourier_resample(
            observed.velocity[-1],
            reference_grid.num_points,
        )
        errors.append(
            float(
                np.sqrt(
                    reference_grid.physical_spacing
                    * (
                        np.sum((lifted_u - reference.displacement[-1]) ** 2)
                        + np.sum((lifted_v - reference.velocity[-1]) ** 2)
                    )
                )
            )
        )
    return {
        "space_counts": list(space_counts),
        "terminal_phase_errors_against_192": errors,
        "successive_error_ratios": (
            np.asarray(errors[:-1]) / np.asarray(errors[1:])
        ).tolist(),
        "passed": bool(errors[2] < errors[1] < errors[0]),
    }


def _tangent_and_correction() -> dict[str, object]:
    rng = np.random.default_rng(92020001)
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32)
    shape = (time_grid.physical.size, grid.num_points)
    reference = SineGordonTrajectory(
        0.2 * rng.standard_normal(shape),
        0.2 * rng.standard_normal(shape),
    )
    perturbation = SineGordonTrajectory(
        rng.standard_normal(shape),
        rng.standard_normal(shape),
    )
    finite_difference_steps = (1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5)
    errors = [
        sine_gordon_jacobian_finite_difference_relative_error(
            reference,
            perturbation,
            initial_displacement=np.zeros(grid.num_points),
            initial_velocity=np.zeros(grid.num_points),
            wave_speed=1.1,
            time_grid=time_grid,
            grid=grid,
            finite_difference_step=step,
        )
        for step in finite_difference_steps
    ]

    x = grid.physical_points
    initial_u = 0.25 * np.cos(2.0 * x)
    initial_v = 0.15 * np.sin(x)
    truth = solve_sine_gordon_truth(
        initial_u,
        initial_v,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    )
    candidate = truth.as_array()
    candidate[..., 0] += 0.04 * np.sin(x)[None, :] * time_grid.normalized[:, None]
    candidate[..., 1] -= 0.03 * np.cos(x)[None, :] * time_grid.normalized[:, None]
    before = sine_gordon_defect(
        candidate,
        initial_displacement=initial_u,
        initial_velocity=initial_v,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    ).euclidean_norm()
    correction = solve_sine_gordon_linearized_correction(
        candidate,
        initial_displacement=initial_u,
        initial_velocity=initial_v,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    )
    after = sine_gordon_defect(
        candidate + correction.trajectory.as_array(),
        initial_displacement=initial_u,
        initial_velocity=initial_v,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    ).euclidean_norm()
    return {
        "finite_difference_steps": list(finite_difference_steps),
        "jvp_relative_errors": errors,
        "minimum_jvp_relative_error": float(min(errors)),
        "linear_correction_residual_norm": correction.residual_norm,
        "nonlinear_defect_before": before,
        "nonlinear_defect_after": after,
        "nonlinear_defect_reduction_ratio": after / before,
        "passed": bool(
            min(errors) < 1.0e-9
            and correction.residual_norm < 1.0e-11
            and after / before < 0.05
        ),
    }


def _model_smoke() -> dict[str, object]:
    torch.manual_seed(92020002)
    features = torch.randn(2, 8, 16, 6, requires_grad=True)
    features_data = features.detach().clone()
    features_data[:, :, :, 0] = features_data[:, :1, :, 0]
    features_data[:, :, :, 1] = features_data[:, :1, :, 1]
    features = features_data.requires_grad_(True)
    configurations = {
        "fno": FNO2dConfig(
            input_channels=6,
            width=8,
            modes_time=3,
            modes_space=4,
            num_layers=2,
            projection_width=12,
            output_channels=2,
            initial_condition_channels=(0, 1),
        ),
        "cno": CNO1dConfig(
            input_channels=6,
            spatial_size=16,
            layer_count=2,
            residual_blocks=1,
            neck_blocks=1,
            channel_multiplier=4,
            output_channels=2,
            initial_condition_channels=(0, 1),
        ),
    }
    records = {}
    for architecture, config in configurations.items():
        model = build_fno2d(config) if architecture == "fno" else build_cno1d_trajectory(config)
        started = time.perf_counter()
        output = model(features)
        loss = output.square().mean()
        loss.backward()
        runtime = time.perf_counter() - started
        records[architecture] = {
            "output_shape": list(output.shape),
            "finite_output": bool(torch.isfinite(output).all().item()),
            "finite_input_gradient": bool(torch.isfinite(features.grad).all().item()),
            "initial_condition_exact": bool(
                torch.equal(output[:, 0], features[:, 0, :, :2])
            ),
            "forward_backward_seconds_cpu": runtime,
        }
        features.grad = None
    passed = all(
        record["finite_output"]
        and record["finite_input_gradient"]
        and record["initial_condition_exact"]
        and record["output_shape"] == [2, 8, 16, 2]
        for record in records.values()
    )
    return {"architectures": records, "passed": bool(passed)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/sine_gordon"),
    )
    arguments = parser.parse_args()

    started = time.perf_counter()
    result = {
        "schema": "r092-sine-gordon-development-sanity-v1",
        "development_only": True,
        "formal_ood_truth_accessed": False,
        "temporal_ladder": _temporal_ladder(),
        "energy_ladder": _energy_ladder(),
        "spatial_ladder": _spatial_ladder(),
        "tangent_and_correction": _tangent_and_correction(),
        "model_smoke": _model_smoke(),
    }
    result["all_gates_passed"] = bool(
        all(
            result[key]["passed"]
            for key in (
                "temporal_ladder",
                "energy_ladder",
                "spatial_ladder",
                "tangent_and_correction",
                "model_smoke",
            )
        )
    )
    result["runtime_seconds"] = time.perf_counter() - started
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_directory = arguments.artifacts_root / f"r092_sanity_{timestamp}"
    output_directory.mkdir(parents=True, exist_ok=False)
    output_path = output_directory / "result.json"
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "r092-sine-gordon-development-sanity-manifest-v1",
        "files": {
            "result.json": {
                "sha256": _sha256(output_path),
                "size_bytes": output_path.stat().st_size,
            }
        },
    }
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact_directory": str(output_directory.resolve()),
                "manifest_sha256": _sha256(manifest_path),
                "all_gates_passed": result["all_gates_passed"],
                "runtime_seconds": result["runtime_seconds"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
