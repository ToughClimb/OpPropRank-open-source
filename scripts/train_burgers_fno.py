#!/usr/bin/env python3
"""Run the exploratory R010 Burgers FNO smoke pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

import torch
import yaml

import opproprank.burgers as burgers_module
import opproprank.data as data_module
import opproprank.models as models_module
import opproprank.training as training_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.models import FNO2dConfig
from opproprank.training import (
    BurgersTrajectoryDataset,
    FNOTrainingConfig,
    canonical_sha256,
    file_sha256,
    materialize_burgers_truth_cache,
    source_bundle_sha256,
    train_fno_smoke,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("smoke config must contain a mapping")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_paths() -> tuple[Path, ...]:
    paths = (
        Path(burgers_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
    )
    if any(path.suffix != ".py" for path in paths):
        raise RuntimeError("source hashing requires worktree Python source files")
    return paths


def _experiment_source_paths() -> tuple[Path, ...]:
    return (
        Path(burgers_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(models_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
        Path(__file__).resolve(),
    )


def _git_state(project_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "commit": commit,
        "short_commit": commit[:12],
        "worktree_dirty": bool(status.strip()),
    }


def _resolve_project_path(project_root: Path, configured: str) -> Path:
    value = Path(configured).expanduser()
    return value if value.is_absolute() else (project_root / value).resolve()


def validate_r010_config(config: Mapping[str, Any]) -> None:
    """Keep the original R010 smoke contract at exactly four checkpoints."""

    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("R010 config must contain a training mapping")
    checkpoint_epochs = tuple(
        int(value) for value in training.get("checkpoint_epochs", ())
    )
    if checkpoint_epochs != (4, 8, 12, 16):
        raise ValueError(
            "R010 requires checkpoint_epochs exactly [4, 8, 12, 16]"
        )


def run(config_path: Path) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    config = _load_yaml(config_path)
    if not bool(config["run"].get("exploratory_only", False)):
        raise ValueError("R010 must remain explicitly exploratory")
    validate_r010_config(config)
    seed = int(config["run"]["seed"])
    source_bundle_hash, experiment_source_hashes = source_bundle_sha256(
        _experiment_source_paths()
    )
    config_file_hash = file_sha256(config_path)
    git_state = _git_state(project_root)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifacts_root = _resolve_project_path(
        project_root,
        str(config["execution"]["artifacts_root"]),
    )
    artifact_directory = artifacts_root / (
        f"{config['run']['name']}_{timestamp}_"
        f"{git_state['short_commit']}_{source_bundle_hash[:12]}"
    )
    artifact_directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    resolved_record = {
        "schema": "r010-fno-resolved-config-v1",
        "config_path": str(config_path.resolve()),
        "config_sha256": canonical_sha256(config),
        "config_file_sha256": config_file_hash,
        "experiment_code_sha256": source_bundle_hash,
        "experiment_source_sha256": experiment_source_hashes,
        "git": git_state,
        "config": config,
        "artifact_directory": str(artifact_directory.resolve()),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(artifact_directory / "resolved_config.json", resolved_record)

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if bool(config["execution"]["require_cuda"]) and device.type != "cuda":
            raise RuntimeError("CUDA is required by the R010 smoke config")

        grid_config = config["grid"]
        grid = PeriodicFourierGrid(
            num_points=int(grid_config["num_space_points"]),
            physical_length=float(grid_config["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(grid_config["physical_start_time"]),
            physical_final_time=float(grid_config["physical_final_time"]),
            num_physical_steps=int(grid_config["num_physical_steps"]),
        )
        truth_config = config["truth_solver"]
        if truth_config["method"] != "RK4" or truth_config["dtype"] != "float64":
            raise ValueError("truth solver contract must be float64 RK4")
        protocol_config_path = _resolve_project_path(
            project_root,
            str(config["data"]["protocol_config"]),
        )
        cache_root = _resolve_project_path(
            project_root,
            str(config["data"]["cache_root"]),
        )
        cache_arguments = {
            "protocol_config_path": protocol_config_path,
            "grid": grid,
            "time_grid": time_grid,
            "cache_directory": cache_root,
            "max_internal_physical_step": float(
                truth_config["max_internal_physical_step"]
            ),
            "cfl_safety": float(truth_config["cfl_safety"]),
            "code_paths": _source_paths(),
        }
        train_arrays = materialize_burgers_truth_cache(
            split="train",
            count=int(config["data"]["train_count"]),
            **cache_arguments,
        )
        id_arrays = materialize_burgers_truth_cache(
            split="id_validation",
            count=int(config["data"]["id_validation_count"]),
            **cache_arguments,
        )
        train_dataset = BurgersTrajectoryDataset(
            train_arrays,
            grid=grid,
            time_grid=time_grid,
        )
        id_dataset = BurgersTrajectoryDataset(
            id_arrays,
            grid=grid,
            time_grid=time_grid,
        )
        provenance = {
            "run_config_sha256": resolved_record["config_sha256"],
            "run_config_file_sha256": config_file_hash,
            "experiment_code_sha256": source_bundle_hash,
            "experiment_source_sha256": experiment_source_hashes,
            "git": git_state,
            "data_protocol_config_sha256": train_arrays.metadata[
                "protocol_config_sha256"
            ],
            "truth_runtime_config_sha256": {
                "train": train_arrays.metadata["runtime_config_sha256"],
                "id_validation": id_arrays.metadata["runtime_config_sha256"],
            },
            "truth_code_sha256": train_arrays.metadata["code_sha256"],
            "input_set_sha256": {
                "train": train_arrays.metadata["input_set_sha256"],
                "id_validation": id_arrays.metadata["input_set_sha256"],
            },
            "cache": {
                "train": {
                    "path": str(train_arrays.cache_path.resolve()),
                    "hit": train_arrays.cache_hit,
                },
                "id_validation": {
                    "path": str(id_arrays.cache_path.resolve()),
                    "hit": id_arrays.cache_hit,
                },
            },
            "allowed_splits": ["train", "id_validation"],
            "ood_truth_accessed": False,
        }
        summary = train_fno_smoke(
            train_dataset=train_dataset,
            id_validation_dataset=id_dataset,
            model_config=FNO2dConfig.from_mapping(config["model"]),
            training_config=FNOTrainingConfig.from_mapping(config["training"]),
            seed=seed,
            device=device,
            artifact_directory=artifact_directory,
            provenance=provenance,
        )
        result = {
            "status": "completed",
            "artifact_directory": str(artifact_directory.resolve()),
            "metrics_path": summary["metrics_path"],
            "training_wall_seconds": summary["training_wall_seconds"],
            "checkpoint_count": summary["checkpoint_count"],
            "all_checkpoints_eligible": summary["all_checkpoints_eligible"],
            "peak_cuda_memory_mb": summary["peak_cuda_memory_mb"],
            "prediction_bundle": summary["prediction_bundle"],
            "checkpoints": summary["checkpoints"],
            "total_pipeline_wall_seconds": time.perf_counter() - started,
        }
        _write_json(artifact_directory / "run_result.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return result
    except BaseException as error:
        failure = {
            "status": "failed",
            "artifact_directory": str(artifact_directory.resolve()),
            "elapsed_seconds": time.perf_counter() - started,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        _write_json(artifact_directory / "failure.json", failure)
        print(json.dumps(failure, indent=2, sort_keys=True), file=sys.stderr)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/burgers_fno_smoke.yaml"),
    )
    arguments = parser.parse_args()
    run(arguments.config.resolve())


if __name__ == "__main__":
    main()
