#!/usr/bin/env python3
"""Development-only R092 training/throughput pilot with ID data only."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon_data import (
    generate_sine_gordon_inputs,
    materialize_sine_gordon_truth,
)
from opproprank.sine_gordon_training import (
    SineGordonTrainingConfig,
    sine_gordon_capacity_contract,
    train_sine_gordon_seed,
)


def _primary_run_safety(result: Mapping[str, Any]) -> dict[str, bool]:
    history = list(result.get("history", []))
    checkpoints = list(result.get("checkpoints", []))
    losses_finite = bool(history) and all(
        math.isfinite(float(row["train_mse"])) for row in history
    )
    checkpoints_present = bool(checkpoints)
    checkpoint_metrics_finite = checkpoints_present and all(
        bool(row["id_metrics"]["finite"]) for row in checkpoints
    )
    exact_initial_condition = checkpoints_present and all(
        bool(row["id_metrics"]["exact_initial_condition"])
        for row in checkpoints
    )
    state_hashes_present = checkpoints_present and all(
        bool(row.get("state_dict_sha256")) for row in checkpoints
    )
    return {
        "losses_finite": losses_finite,
        "checkpoints_present": checkpoints_present,
        "checkpoint_metrics_finite": checkpoint_metrics_finite,
        "exact_initial_condition": exact_initial_condition,
        "state_hashes_present": state_hashes_present,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("fno", "cno"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--id-samples", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--evaluation-batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--deterministic-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run the required same-seed replay. Disable only for preliminary "
            "throughput sweeps; the selected configuration must be replayed."
        ),
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/sine_gordon"),
    )
    arguments = parser.parse_args()
    if arguments.train_samples < 1 or arguments.id_samples < 1:
        raise ValueError("sample counts must be positive")

    grid = PeriodicFourierGrid(48)
    time_grid = TimeGrid.uniform(physical_final_time=2.0, num_physical_steps=48)
    train_descriptors = generate_sine_gordon_inputs(
        root_seed=arguments.seed + 10_000,
        split="train",
        stratum_counts={"id": arguments.train_samples},
    )
    id_descriptors = generate_sine_gordon_inputs(
        root_seed=arguments.seed + 20_000,
        split="id_validation",
        stratum_counts={"id": arguments.id_samples},
    )
    train_arrays = materialize_sine_gordon_truth(
        train_descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    id_arrays = materialize_sine_gordon_truth(
        id_descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_directory = (
        arguments.artifacts_root
        / f"r092_training_pilot_{arguments.architecture}_{arguments.seed}_{timestamp}"
    )
    artifact_directory.mkdir(parents=True, exist_ok=False)
    result = train_sine_gordon_seed(
        train_arrays,
        id_arrays,
        grid=grid,
        time_grid=time_grid,
        config=SineGordonTrainingConfig(
            architecture=arguments.architecture,
            seed=arguments.seed,
            epochs=arguments.epochs,
            checkpoint_epochs=(arguments.epochs,),
            batch_size=arguments.batch_size,
            evaluation_batch_size=arguments.evaluation_batch_size,
        ),
        artifact_directory=artifact_directory / "primary",
        device=arguments.device,
    )
    primary_safety = _primary_run_safety(result)
    primary_run_passed = all(primary_safety.values())
    primary_losses = [row["train_mse"] for row in result["history"]]
    if arguments.deterministic_replay:
        replay = train_sine_gordon_seed(
            train_arrays,
            id_arrays,
            grid=grid,
            time_grid=time_grid,
            config=SineGordonTrainingConfig(
                architecture=arguments.architecture,
                seed=arguments.seed,
                epochs=arguments.epochs,
                checkpoint_epochs=(arguments.epochs,),
                batch_size=arguments.batch_size,
                evaluation_batch_size=arguments.evaluation_batch_size,
            ),
            artifact_directory=artifact_directory / "deterministic_replay",
            device=arguments.device,
        )
        replay_losses = [row["train_mse"] for row in replay["history"]]
        replay_passed: bool | None = bool(
            primary_losses == replay_losses
            and [row["state_dict_sha256"] for row in result["checkpoints"]]
            == [row["state_dict_sha256"] for row in replay["checkpoints"]]
            and all(math.isfinite(value) for value in primary_losses)
        )
        replay_evidence = {
            "performed": True,
            "passed": replay_passed,
            "primary_train_mse": primary_losses,
            "replay_train_mse": replay_losses,
            "primary_state_dict_sha256": [
                row["state_dict_sha256"] for row in result["checkpoints"]
            ],
            "replay_state_dict_sha256": [
                row["state_dict_sha256"] for row in replay["checkpoints"]
            ],
        }
    else:
        replay_passed = None
        replay_evidence = {
            "performed": False,
            "passed": None,
            "reason": "preliminary_throughput_sweep_only",
            "primary_train_mse": primary_losses,
            "primary_state_dict_sha256": [
                row["state_dict_sha256"] for row in result["checkpoints"]
            ],
        }
    formal_gate_eligible = bool(
        primary_run_passed
        and replay_evidence["performed"]
        and replay_evidence["passed"]
    )
    replay_evidence["primary_run_safety"] = primary_safety
    replay_evidence["primary_run_passed"] = primary_run_passed
    replay_evidence["formal_gate_eligible"] = formal_gate_eligible
    (artifact_directory / "deterministic_replay.json").write_text(
        json.dumps(replay_evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact_directory": str(artifact_directory.resolve()),
                "architecture": arguments.architecture,
                "runtime_seconds": result["runtime_seconds"],
                "steps": arguments.epochs
                * (
                    (arguments.train_samples + arguments.batch_size - 1)
                    // arguments.batch_size
                ),
                "batch_size": arguments.batch_size,
                "evaluation_batch_size": arguments.evaluation_batch_size,
                "samples_per_second": (
                    arguments.epochs * arguments.train_samples / result["runtime_seconds"]
                ),
                "id_relative_phase_l2": result["checkpoints"][-1]["id_metrics"][
                    "relative_phase_l2"
                ],
                "peak_cuda_memory_bytes": result["peak_cuda_memory_bytes"],
                "peak_cuda_memory_reserved_bytes": result[
                    "peak_cuda_memory_reserved_bytes"
                ],
                "deterministic_replay": replay_evidence,
                "capacity_contract": sine_gordon_capacity_contract(spatial_size=48),
                "development_only": True,
                "fresh_ood_truth_accessed": False,
            },
            sort_keys=True,
        )
    )
    if not primary_run_passed:
        raise SystemExit(1)
    if arguments.deterministic_replay and not replay_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
