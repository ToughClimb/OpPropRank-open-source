#!/usr/bin/env python3
"""Development-only joint space/time oracle ladder for R092 sine--Gordon."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.multigrid import periodic_fourier_resample
from opproprank.sine_gordon_data import (
    generate_sine_gordon_inputs,
    materialize_sine_gordon_terminal_truth,
)


def _terminal_phase_on_common_space(
    terminal_phase: np.ndarray,
    common_points: int,
) -> np.ndarray:
    terminal_phase_first = np.moveaxis(terminal_phase, -1, 1)
    lifted = periodic_fourier_resample(terminal_phase_first, common_points)
    return np.moveaxis(lifted, 1, -1)


def _terminal_on_common_space(trajectory: np.ndarray, common_points: int) -> np.ndarray:
    return _terminal_phase_on_common_space(trajectory[:, -1], common_points)


def _relative_errors(observed: np.ndarray, reference: np.ndarray) -> np.ndarray:
    difference = observed - reference
    numerator = np.sum(difference**2, axis=(1, 2))
    denominator = np.sum(reference**2, axis=(1, 2))
    return np.sqrt(numerator / np.maximum(denominator, np.finfo(float).tiny))


def _error_summary(errors: np.ndarray) -> dict[str, float]:
    return {
        "relative_terminal_phase_error_median": float(np.median(errors)),
        "relative_terminal_phase_error_p90": float(np.quantile(errors, 0.9)),
        "relative_terminal_phase_error_max": float(np.max(errors)),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _repository_provenance(repository_root: Path) -> dict[str, object]:
    commit = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--short"),
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    source_paths = (
        "scripts/run_r092_oracle_pilot.py",
        "src/opproprank/burgers.py",
        "src/opproprank/multigrid.py",
        "src/opproprank/sine_gordon.py",
        "src/opproprank/sine_gordon_data.py",
    )
    return {
        "git_commit": commit,
        "worktree_clean": not status,
        "git_status_short": status,
        "source_sha256": {
            relative: _sha256(repository_root / relative)
            for relative in source_paths
        },
    }


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _stratum_summary(
    descriptors: tuple,
    values: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    output: dict[str, dict[str, float | int]] = {}
    for stratum in ("id", "frequency", "parameter", "combined", "pooled"):
        selected = np.asarray(
            [
                values[index]
                for index, descriptor in enumerate(descriptors)
                if stratum == "pooled" or descriptor.stratum == stratum
            ],
            dtype=np.float64,
        )
        output[stratum] = {
            "count": int(selected.size),
            "median": float(np.median(selected)),
            "p90": float(np.quantile(selected, 0.9)),
            "maximum": float(np.max(selected)),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-seed", type=int, default=92025001)
    parser.add_argument("--samples-per-stratum", type=int, default=16)
    parser.add_argument("--final-time", type=float, default=2.0)
    parser.add_argument("--solver-batch-size", type=int, default=16)
    parser.add_argument(
        "--finest-temporal-steps",
        type=int,
        default=3072,
        help="Finest step count; the temporal ladder uses five nested halvings.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/sine_gordon"),
    )
    arguments = parser.parse_args()
    if arguments.samples_per_stratum < 1:
        raise ValueError("samples-per-stratum must be positive")
    if arguments.solver_batch_size < 1:
        raise ValueError("solver-batch-size must be positive")
    if arguments.finest_temporal_steps < 16 or arguments.finest_temporal_steps % 16:
        raise ValueError("finest-temporal-steps must be a positive multiple of 16")
    temporal_space_points = 96
    cfl_safety = 0.8
    temporal_steps = tuple(
        arguments.finest_temporal_steps // divisor
        for divisor in (16, 8, 4, 2, 1)
    )
    spatial_points = (48, 96, 192, 384)
    spatial_steps = arguments.finest_temporal_steps
    common_space_points = spatial_points[-1]
    descriptors = generate_sine_gordon_inputs(
        root_seed=arguments.root_seed,
        split="instance",
        stratum_counts={
            stratum: arguments.samples_per_stratum
            for stratum in ("id", "frequency", "parameter", "combined")
        },
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_directory = arguments.artifacts_root / (
        f"r092_oracle_pilot_seed{arguments.root_seed}_"
        f"steps{arguments.finest_temporal_steps}_{timestamp}"
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    terminal_states: dict[tuple[int, int], np.ndarray] = {}
    runtimes: dict[tuple[int, int], float] = {}

    def solve_level(space_points: int, physical_steps: int) -> np.ndarray:
        key = (space_points, physical_steps)
        if key in terminal_states:
            return terminal_states[key]
        grid = PeriodicFourierGrid(space_points)
        time_grid = TimeGrid.uniform(
            physical_final_time=arguments.final_time,
            num_physical_steps=physical_steps,
        )
        level_started = time.perf_counter()
        terminal = materialize_sine_gordon_terminal_truth(
            descriptors,
            grid=grid,
            time_grid=time_grid,
            batch_size=arguments.solver_batch_size,
            cfl_safety=cfl_safety,
        )
        terminal_states[key] = _terminal_phase_on_common_space(
            terminal,
            common_space_points,
        )
        runtimes[key] = time.perf_counter() - level_started
        return terminal_states[key]

    temporal_states = {
        steps: solve_level(temporal_space_points, steps)
        for steps in temporal_steps
    }
    temporal_reference = temporal_states[temporal_steps[-1]]
    temporal_levels = []
    for steps in temporal_steps[:-1]:
        errors = _relative_errors(temporal_states[steps], temporal_reference)
        temporal_levels.append(
            {
                "space_points": temporal_space_points,
                "physical_steps": steps,
                "sample_count": len(descriptors),
                "runtime_seconds": runtimes[(temporal_space_points, steps)],
                **_error_summary(errors),
            }
        )
    adjacent_temporal_medians = [
        float(
            np.median(
                _relative_errors(
                    temporal_states[temporal_steps[index]],
                    temporal_states[temporal_steps[index + 1]],
                )
            )
        )
        for index in range(len(temporal_steps) - 1)
    ]
    temporal_observed_orders = [
        float(
            np.log2(
                adjacent_temporal_medians[index]
                / adjacent_temporal_medians[index + 1]
            )
        )
        for index in range(len(adjacent_temporal_medians) - 1)
    ]

    spatial_states = {
        points: solve_level(points, spatial_steps) for points in spatial_points
    }
    spatial_reference = spatial_states[spatial_points[-1]]
    spatial_levels = []
    for points in spatial_points[:-1]:
        errors = _relative_errors(spatial_states[points], spatial_reference)
        spatial_levels.append(
            {
                "space_points": points,
                "physical_steps": spatial_steps,
                "sample_count": len(descriptors),
                "runtime_seconds": runtimes[(points, spatial_steps)],
                **_error_summary(errors),
            }
        )
    temporal_fine_error = _relative_errors(
        temporal_states[temporal_steps[-2]],
        temporal_states[temporal_steps[-1]],
    )
    spatial_96_to_192_error = _relative_errors(
        spatial_states[96], spatial_states[192]
    )
    spatial_48_to_96_error = _relative_errors(
        spatial_states[48], spatial_states[96]
    )
    temporal_fine_by_stratum = _stratum_summary(descriptors, temporal_fine_error)
    spatial_96_to_192_by_stratum = _stratum_summary(
        descriptors, spatial_96_to_192_error
    )
    spatial_48_to_96_by_stratum = _stratum_summary(
        descriptors, spatial_48_to_96_error
    )
    adjacent_temporal_errors = [
        _relative_errors(
            temporal_states[temporal_steps[index]],
            temporal_states[temporal_steps[index + 1]],
        )
        for index in range(len(temporal_steps) - 1)
    ]
    per_stratum_orders: dict[str, list[float]] = {}
    for stratum in ("id", "frequency", "parameter", "combined", "pooled"):
        medians = [
            float(summary[stratum]["median"])
            for summary in (
                _stratum_summary(descriptors, errors)
                for errors in adjacent_temporal_errors
            )
        ]
        per_stratum_orders[stratum] = [
            float(np.log2(medians[index] / medians[index + 1]))
            for index in range(len(medians) - 1)
        ]
    gates = {
        "each_stratum_last_two_temporal_orders_between_1_7_and_2_3": all(
            1.7 <= order <= 2.3
            for stratum in ("id", "frequency", "parameter", "combined")
            for order in per_stratum_orders[stratum][-2:]
        ),
        "each_stratum_finest_temporal_pair_p90_below_1e_3": all(
            temporal_fine_by_stratum[stratum]["p90"] <= 1.0e-3
            for stratum in ("id", "frequency", "parameter", "combined")
        ),
        "pooled_finest_temporal_pair_max_below_5e_3": temporal_fine_by_stratum[
            "pooled"
        ]["maximum"]
        <= 5.0e-3,
        "each_stratum_space_96_to_192_p90_below_1e_8": all(
            spatial_96_to_192_by_stratum[stratum]["p90"] <= 1.0e-8
            for stratum in ("id", "frequency", "parameter", "combined")
        ),
        "pooled_space_96_to_192_max_below_1e_7": spatial_96_to_192_by_stratum[
            "pooled"
        ]["maximum"]
        <= 1.0e-7,
        "each_stratum_space_48_to_96_p90_below_2e_5": all(
            spatial_48_to_96_by_stratum[stratum]["p90"] <= 2.0e-5
            for stratum in ("id", "frequency", "parameter", "combined")
        ),
        "pooled_space_48_to_96_max_below_1e_4": spatial_48_to_96_by_stratum[
            "pooled"
        ]["maximum"]
        <= 1.0e-4,
        "all_finite": bool(
            all(
                np.all(np.isfinite(values)) for values in terminal_states.values()
            )
        ),
    }
    repository_root = Path(__file__).resolve().parents[1]
    resolved_configuration = {
        "root_seed": arguments.root_seed,
        "samples_per_stratum": arguments.samples_per_stratum,
        "final_time": arguments.final_time,
        "finest_temporal_steps": arguments.finest_temporal_steps,
        "solver_batch_size": arguments.solver_batch_size,
        "temporal_space_points": temporal_space_points,
        "temporal_steps": list(temporal_steps),
        "spatial_points": list(spatial_points),
        "spatial_steps": spatial_steps,
        "common_space_points": common_space_points,
        "physical_length": PeriodicFourierGrid(temporal_space_points).physical_length,
        "cfl_safety": cfl_safety,
    }
    result = {
        "schema": "r092-sine-gordon-development-oracle-pilot-v5",
        "development_only": True,
        "formal_ood_inputs_used": False,
        "formal_ood_truth_accessed": False,
        "root_seed": arguments.root_seed,
        "sample_count": len(descriptors),
        "samples_per_stratum": arguments.samples_per_stratum,
        "solver_batch_size": arguments.solver_batch_size,
        "invocation": {
            "argv": list(sys.argv),
            "resolved_configuration": resolved_configuration,
            "resolved_configuration_sha256": _canonical_sha256(
                resolved_configuration
            ),
        },
        "repository_provenance": _repository_provenance(repository_root),
        "temporal_ladder": {
            "space_points": temporal_space_points,
            "physical_steps": list(temporal_steps),
            "levels_against_finest": temporal_levels,
            "adjacent_difference_medians": adjacent_temporal_medians,
            "observed_orders": temporal_observed_orders,
            "observed_orders_by_stratum": per_stratum_orders,
            "finest_pair": list(temporal_steps[-2:]),
            "fine_pair": _error_summary(temporal_fine_error),
            "fine_pair_by_stratum": temporal_fine_by_stratum,
        },
        "spatial_ladder": {
            "physical_steps": spatial_steps,
            "space_points": list(spatial_points),
            "levels_against_finest_space": spatial_levels,
            "space_96_to_192": _error_summary(spatial_96_to_192_error),
            "space_96_to_192_by_stratum": spatial_96_to_192_by_stratum,
            "space_48_to_96": _error_summary(spatial_48_to_96_error),
            "space_48_to_96_by_stratum": spatial_48_to_96_by_stratum,
        },
        "common_space_points": common_space_points,
        "level_runtimes_seconds": {
            f"space_{space}_steps_{steps}": runtime
            for (space, steps), runtime in sorted(runtimes.items())
        },
        "runtime_seconds": time.perf_counter() - began,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    rows = []
    for index, descriptor in enumerate(descriptors):
        row: dict[str, object] = {
            "sample_id": descriptor.sample_id,
            "semantic_sha256": descriptor.semantic_sha256,
            "stratum": descriptor.stratum,
        }
        for steps in temporal_steps:
            row[f"temporal_terminal_steps_{steps}_sha256"] = _array_sha256(
                temporal_states[steps][index]
            )
            if steps != temporal_steps[-1]:
                row[
                    f"temporal_steps_{steps}_vs_{temporal_steps[-1]}_relative_error"
                ] = float(
                    _relative_errors(
                        temporal_states[steps][index : index + 1],
                        temporal_reference[index : index + 1],
                    )[0]
                )
        for adjacent_index in range(len(temporal_steps) - 1):
            low = temporal_steps[adjacent_index]
            high = temporal_steps[adjacent_index + 1]
            row[f"temporal_{low}_to_{high}_relative_error"] = float(
                adjacent_temporal_errors[adjacent_index][index]
            )
        for points in spatial_points:
            row[f"spatial_terminal_points_{points}_sha256"] = _array_sha256(
                spatial_states[points][index]
            )
        row["spatial_48_to_96_relative_error"] = float(
            spatial_48_to_96_error[index]
        )
        row["spatial_96_to_192_relative_error"] = float(
            spatial_96_to_192_error[index]
        )
        rows.append(row)
    csv_path = output_directory / "per_sample.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result["per_sample_csv_sha256"] = _sha256(csv_path)
    result_path = output_directory / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "r092-sine-gordon-development-oracle-pilot-manifest-v5",
        "files": {
            "per_sample.csv": _sha256(csv_path),
            "result.json": _sha256(result_path),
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
                "temporal_observed_orders": temporal_observed_orders,
                "runtime_seconds": result["runtime_seconds"],
            },
            sort_keys=True,
        )
    )
    if not result["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
