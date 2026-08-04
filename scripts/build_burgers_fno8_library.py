#!/usr/bin/env python3
"""Build the frozen natural FNO8 library and truth-free pilot OOD bundle."""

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
import opproprank.library as library_module
import opproprank.models as models_module
import opproprank.training as training_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.library import (
    produce_truth_free_ood_predictions,
    train_fno_candidate_library,
    validate_frozen_burgers_protocol,
    validate_fno8_pilot_config,
)
from opproprank.models import FNO2dConfig
from opproprank.training import (
    BurgersTrajectoryDataset,
    FNOTrainingConfig,
    canonical_sha256,
    file_sha256,
    materialize_burgers_truth_cache,
    source_bundle_sha256,
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = library_module._read_regular_file_bytes(
        path,
        name="FNO8 config",
    )
    value = yaml.load(data.decode("utf-8"), Loader=_UniqueKeySafeLoader)
    if not isinstance(value, dict):
        raise ValueError("FNO8 config must contain a mapping")
    return value


def _atomic_json_write(path: Path, value: Mapping[str, Any]) -> None:
    library_module._exclusive_json_write(path, value)


def _resolve_project_path(project_root: Path, configured: str) -> Path:
    value = Path(configured).expanduser()
    return value if value.is_absolute() else (project_root / value).absolute()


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


def _truth_cache_source_paths() -> tuple[Path, ...]:
    """Match R010 so its hardened v2 train/ID caches remain reusable."""

    return (
        Path(burgers_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
    )


def _experiment_source_paths() -> tuple[Path, ...]:
    return (
        Path(burgers_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(library_module.__file__).resolve(),
        Path(models_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
        Path(__file__).resolve(),
    )


def run(config_path: Path) -> dict[str, Any]:
    """Execute the production contract after explicit CLI invocation."""

    project_root = Path(__file__).resolve().parents[1]
    config_path = config_path.absolute()
    config = _load_yaml(config_path)
    validate_fno8_pilot_config(config)
    protocol_config_path = _resolve_project_path(
        project_root,
        str(config["data"]["protocol_config"]),
    )
    validate_frozen_burgers_protocol(protocol_config_path)

    source_hash, source_hashes = source_bundle_sha256(
        _experiment_source_paths()
    )
    config_sha256 = canonical_sha256(config)
    config_file_sha256 = file_sha256(config_path)
    git_state = _git_state(project_root)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifacts_root = _resolve_project_path(
        project_root,
        str(config["execution"]["artifacts_root"]),
    )
    artifacts_root = library_module._ensure_real_directory(
        artifacts_root,
        create=True,
    )
    artifact_directory = artifacts_root / (
        f"{config['run']['name']}_{timestamp}_"
        f"{git_state['short_commit']}_{source_hash[:12]}"
    )
    artifact_directory.mkdir(parents=True, exist_ok=False)
    library_module._reject_symlink_components(artifact_directory)
    started = time.perf_counter()
    stage = "initialization"
    resolved_record = {
        "schema": "burgers-fno8-resolved-config-v1",
        "config_path": str(config_path),
        "config_sha256": config_sha256,
        "config_file_sha256": config_file_sha256,
        "experiment_code_sha256": source_hash,
        "experiment_source_sha256": source_hashes,
        "git": git_state,
        "config": config,
        "artifact_directory": str(artifact_directory.resolve()),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "ood_truth_accessed": False,
    }
    _atomic_json_write(
        artifact_directory / "resolved_config.json",
        resolved_record,
    )

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if bool(config["execution"]["require_cuda"]) and device.type != "cuda":
            raise RuntimeError("CUDA is required by the FNO8 production config")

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
        cache_root = _resolve_project_path(
            project_root,
            str(config["data"]["cache_root"]),
        )
        cache_root = library_module._ensure_real_directory(
            cache_root,
            create=True,
        )
        truth_config = config["truth_solver"]
        cache_arguments = {
            "protocol_config_path": protocol_config_path,
            "grid": grid,
            "time_grid": time_grid,
            "cache_directory": cache_root,
            "max_internal_physical_step": float(
                truth_config["max_internal_physical_step"]
            ),
            "cfl_safety": float(truth_config["cfl_safety"]),
            "code_paths": _truth_cache_source_paths(),
        }
        stage = "train_id_cache"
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
            "config_sha256": config_sha256,
            "config_file_sha256": config_file_sha256,
            "experiment_code_sha256": source_hash,
            "experiment_source_sha256": source_hashes,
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
            "allowed_supervised_splits": ["train", "id_validation"],
            "ood_truth_accessed": False,
        }

        stage = "candidate_training_and_id_gate"
        manifest_path = train_fno_candidate_library(
            train_dataset=train_dataset,
            id_validation_dataset=id_dataset,
            model_config=FNO2dConfig.from_mapping(config["model"]),
            training_config=FNOTrainingConfig.from_mapping(config["training"]),
            seeds=tuple(int(seed) for seed in config["run"]["seeds"]),
            device=device,
            artifact_directory=artifact_directory,
            provenance=provenance,
        )

        # OOD descriptors are intentionally not materialized before the full
        # eight-candidate ID gate above has passed and the manifest is frozen.
        stage = "truth_free_ood_prediction"
        bundle_path = artifact_directory / str(
            config["ood"]["prediction_bundle_name"]
        )
        if bundle_path.parent.resolve(strict=True) != artifact_directory:
            raise RuntimeError("OOD bundle path escaped the artifact directory")
        bundle_result = produce_truth_free_ood_predictions(
            candidate_manifest_path=manifest_path,
            protocol_config_path=protocol_config_path,
            grid=grid,
            time_grid=time_grid,
            split_counts={
                str(split): int(count)
                for split, count in config["ood"]["split_counts"].items()
            },
            batch_size=int(config["ood"]["inference_batch_size"]),
            device=device,
            output_path=bundle_path,
            provenance=provenance,
        )
        if bundle_result["candidate_trajectories_shape"] != [90, 8, 21, 48]:
            raise RuntimeError(
                "production OOD bundle must have shape (90, 8, 21, 48)"
            )

        result = {
            "schema": "burgers-fno8-pipeline-result-v1",
            "status": "completed",
            "artifact_directory": str(artifact_directory.resolve()),
            "candidate_library_manifest": {
                "path": str(manifest_path.resolve()),
                "sha256": file_sha256(manifest_path),
            },
            "ood_prediction_bundle": bundle_result,
            "seeds": list(config["run"]["seeds"]),
            "checkpoint_epochs": list(
                config["training"]["checkpoint_epochs"]
            ),
            "total_pipeline_wall_seconds": time.perf_counter() - started,
            "ood_truth_accessed": False,
        }
        _atomic_json_write(artifact_directory / "run_result.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return result
    except BaseException as error:
        failure = {
            "schema": "burgers-fno8-pipeline-failure-v1",
            "status": "failed",
            "stage": stage,
            "artifact_directory": str(artifact_directory.resolve()),
            "elapsed_seconds": time.perf_counter() - started,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "replacement_attempted": False,
            "ood_truth_accessed": False,
        }
        _atomic_json_write(artifact_directory / "failure.json", failure)
        print(json.dumps(failure, indent=2, sort_keys=True), file=sys.stderr)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/burgers_fno8_pilot.yaml"),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate the frozen production contract without training",
    )
    arguments = parser.parse_args()
    config_path = arguments.config.absolute()
    if arguments.validate_only:
        config = _load_yaml(config_path)
        validate_fno8_pilot_config(config)
        project_root = Path(__file__).resolve().parents[1]
        protocol_config_path = _resolve_project_path(
            project_root,
            str(config["data"]["protocol_config"]),
        )
        protocol_config_sha256 = validate_frozen_burgers_protocol(
            protocol_config_path
        )
        print(
            json.dumps(
                {
                    "status": "valid",
                    "config_path": str(config_path),
                    "config_file_sha256": file_sha256(config_path),
                    "protocol_config_sha256": protocol_config_sha256,
                    "candidate_count": 8,
                    "expected_ood_shape": [90, 8, 21, 48],
                    "ood_truth_accessed": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    run(config_path)


if __name__ == "__main__":
    main()
