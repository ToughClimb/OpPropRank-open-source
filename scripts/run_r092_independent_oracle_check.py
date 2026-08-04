#!/usr/bin/env python3
"""Independent DOP853/Fourier development cross-check for the R092 oracle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np
from scipy.integrate import solve_ivp

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.multigrid import periodic_fourier_resample
from opproprank.sine_gordon_data import (
    SineGordonInputDescriptor,
    generate_sine_gordon_inputs,
    materialize_sine_gordon_truth,
)


def _series(
    cosine: tuple[float, ...],
    sine: tuple[float, ...],
    points: np.ndarray,
) -> np.ndarray:
    modes = np.arange(1, len(cosine) + 1, dtype=np.float64)[:, None]
    return (
        np.asarray(cosine, dtype=np.float64) @ np.cos(modes * points[None, :])
        + np.asarray(sine, dtype=np.float64) @ np.sin(modes * points[None, :])
    )


def _solve_descriptor_dop853(
    descriptor: SineGordonInputDescriptor,
    *,
    space_points: int,
    final_time: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> dict[str, Any]:
    """Solve one Fourier semi-discrete system without calling R092 truth code."""

    points = 2.0 * np.pi * np.arange(space_points, dtype=np.float64) / space_points
    modes = 2.0 * np.pi * np.fft.fftfreq(space_points, d=2.0 * np.pi / space_points)
    squared_modes = modes**2
    initial_u = _series(
        descriptor.initial_displacement_cos,
        descriptor.initial_displacement_sin,
        points,
    )
    initial_v = _series(
        descriptor.initial_velocity_cos,
        descriptor.initial_velocity_sin,
        points,
    )
    forcing_space = _series(
        descriptor.forcing_cos,
        descriptor.forcing_sin,
        points,
    )

    def right_hand_side(time_value: float, state: np.ndarray) -> np.ndarray:
        displacement = state[:space_points]
        velocity = state[space_points:]
        second_derivative = np.fft.ifft(
            -squared_modes * np.fft.fft(displacement)
        ).real
        forcing = forcing_space * np.cos(
            descriptor.forcing_frequency * time_value + descriptor.forcing_phase
        )
        acceleration = (
            descriptor.wave_speed**2 * second_derivative
            - np.sin(displacement)
            + forcing
        )
        return np.concatenate((velocity, acceleration))

    solution = solve_ivp(
        right_hand_side,
        (0.0, final_time),
        np.concatenate((initial_u, initial_v)),
        method="DOP853",
        t_eval=np.asarray((final_time,), dtype=np.float64),
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )
    if not solution.success or solution.y.shape != (2 * space_points, 1):
        raise RuntimeError(
            f"DOP853 failed for {descriptor.sample_id}: {solution.message}"
        )
    terminal = np.stack(
        (solution.y[:space_points, -1], solution.y[space_points:, -1]),
        axis=-1,
    )
    if not np.all(np.isfinite(terminal)):
        raise FloatingPointError("DOP853 terminal phase is non-finite")
    return {
        "sample_id": descriptor.sample_id,
        "space_points": space_points,
        "terminal": terminal,
        "nfev": int(solution.nfev),
        "status": int(solution.status),
    }


def _worker(request: tuple[SineGordonInputDescriptor, float, float, float]) -> dict[str, Any]:
    descriptor, final_time, relative_tolerance, absolute_tolerance = request
    coarse = _solve_descriptor_dop853(
        descriptor,
        space_points=96,
        final_time=final_time,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )
    fine = _solve_descriptor_dop853(
        descriptor,
        space_points=192,
        final_time=final_time,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )
    return {"coarse": coarse, "fine": fine}


def _relative_error(observed: np.ndarray, reference: np.ndarray) -> float:
    numerator = float(np.sum((observed - reference) ** 2))
    denominator = float(np.sum(reference**2))
    return float(np.sqrt(numerator / max(denominator, np.finfo(float).tiny)))


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _summaries(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for stratum in ("id", "frequency", "parameter", "combined", "pooled"):
        values = np.asarray(
            [
                float(row[field])
                for row in rows
                if stratum == "pooled" or row["stratum"] == stratum
            ],
            dtype=np.float64,
        )
        output[stratum] = {
            "count": int(values.size),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
            "maximum": float(np.max(values)),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-seed", type=int, default=92026001)
    parser.add_argument("--samples-per-stratum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--final-time", type=float, default=2.0)
    parser.add_argument("--rtol", type=float, default=1.0e-11)
    parser.add_argument("--atol", type=float, default=1.0e-13)
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/sine_gordon"),
    )
    arguments = parser.parse_args()
    if arguments.samples_per_stratum < 1 or arguments.workers < 1:
        raise ValueError("sample and worker counts must be positive")
    descriptors = generate_sine_gordon_inputs(
        root_seed=arguments.root_seed,
        split="instance",
        stratum_counts={
            stratum: arguments.samples_per_stratum
            for stratum in ("id", "frequency", "parameter", "combined")
        },
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_directory = (
        arguments.artifacts_root / f"r092_independent_oracle_{timestamp}"
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    requests = [
        (descriptor, arguments.final_time, arguments.rtol, arguments.atol)
        for descriptor in descriptors
    ]
    with ProcessPoolExecutor(
        max_workers=arguments.workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        dop_results = list(executor.map(_worker, requests))

    verlet_grid = PeriodicFourierGrid(96)
    verlet_time = TimeGrid.uniform(
        physical_final_time=arguments.final_time,
        num_physical_steps=1536,
    )
    verlet = materialize_sine_gordon_truth(
        descriptors,
        grid=verlet_grid,
        time_grid=verlet_time,
    ).trajectory[:, -1]
    rows: list[dict[str, Any]] = []
    for index, (descriptor, result) in enumerate(
        zip(descriptors, dop_results, strict=True)
    ):
        dop96 = np.asarray(result["coarse"]["terminal"], dtype=np.float64)
        dop192 = np.asarray(result["fine"]["terminal"], dtype=np.float64)
        dop96_lift = np.moveaxis(
            periodic_fourier_resample(np.moveaxis(dop96, -1, 0), 192),
            0,
            -1,
        )
        rows.append(
            {
                "sample_id": descriptor.sample_id,
                "semantic_sha256": descriptor.semantic_sha256,
                "stratum": descriptor.stratum,
                "verlet96_steps1536_vs_dop85396_relative_error": _relative_error(
                    verlet[index], dop96
                ),
                "dop853_96_vs_192_relative_error": _relative_error(
                    dop96_lift, dop192
                ),
                "dop85396_nfev": result["coarse"]["nfev"],
                "dop853192_nfev": result["fine"]["nfev"],
                "verlet_terminal_sha256": _array_sha256(verlet[index]),
                "dop85396_terminal_sha256": _array_sha256(dop96),
                "dop853192_terminal_sha256": _array_sha256(dop192),
            }
        )
    temporal_summary = _summaries(
        rows,
        "verlet96_steps1536_vs_dop85396_relative_error",
    )
    spatial_summary = _summaries(rows, "dop853_96_vs_192_relative_error")
    gates = {
        "zero_solver_failures": len(rows) == len(descriptors),
        "each_stratum_temporal_p90_below_1e_3": all(
            temporal_summary[stratum]["p90"] < 1.0e-3
            for stratum in ("id", "frequency", "parameter", "combined")
        ),
        "pooled_temporal_max_below_3e_3": temporal_summary["pooled"][
            "maximum"
        ]
        < 3.0e-3,
        "each_stratum_spatial_p90_below_1e_8": all(
            spatial_summary[stratum]["p90"] < 1.0e-8
            for stratum in ("id", "frequency", "parameter", "combined")
        ),
        "pooled_spatial_max_below_1e_7": spatial_summary["pooled"]["maximum"]
        < 1.0e-7,
    }
    csv_path = output_directory / "per_sample.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result_payload = {
        "schema": "r092-sine-gordon-independent-oracle-development-v1",
        "development_only": True,
        "formal_ood_inputs_used": False,
        "formal_ood_truth_accessed": False,
        "solver": {
            "method": "scipy_solve_ivp_DOP853_independent_rhs_v1",
            "rtol": arguments.rtol,
            "atol": arguments.atol,
            "space_levels": [96, 192],
            "verlet_comparator": {"space_points": 96, "physical_steps": 1536},
        },
        "root_seed": arguments.root_seed,
        "sample_count": len(rows),
        "samples_per_stratum": arguments.samples_per_stratum,
        "workers": arguments.workers,
        "temporal_summary": temporal_summary,
        "spatial_summary": spatial_summary,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "runtime_seconds": time.perf_counter() - began,
        "source_sha256": _file_sha256(Path(__file__)),
        "per_sample_csv_sha256": _file_sha256(csv_path),
    }
    result_path = output_directory / "result.json"
    result_path.write_text(
        json.dumps(result_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "r092-independent-oracle-manifest-v1",
                "files": {
                    "per_sample.csv": _file_sha256(csv_path),
                    "result.json": _file_sha256(result_path),
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact_directory": str(output_directory.resolve()),
                "manifest_sha256": _file_sha256(manifest_path),
                "all_gates_passed": result_payload["all_gates_passed"],
                "runtime_seconds": result_payload["runtime_seconds"],
                "temporal_p90": temporal_summary["pooled"]["p90"],
                "spatial_p90": spatial_summary["pooled"]["p90"],
            },
            sort_keys=True,
        )
    )
    if not result_payload["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
