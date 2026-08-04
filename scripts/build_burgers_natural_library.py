#!/usr/bin/env python3
"""Build one ID-gated natural FNO/CNO library and truth-free OOD bundle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any, Mapping

import torch
import yaml

import opproprank.burgers as burgers_module
import opproprank.candidate_production as production_module
import opproprank.data as data_module
import opproprank.models as models_module
import opproprank.training as training_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.candidate_production import (
    ALLOWED_OOD_SPLITS,
    SUPPORTED_MODEL_FAMILIES,
    produce_truth_free_predictions,
    train_natural_candidate_library,
)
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
    data = production_module.library_module._read_regular_file_bytes(
        path,
        name="natural candidate config",
    )
    value = yaml.load(data.decode("utf-8"), Loader=_UniqueKeySafeLoader)
    if not isinstance(value, dict):
        raise ValueError("natural candidate config must contain a mapping")
    return value


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: set[str],
    name: str,
) -> None:
    if set(value) != expected:
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(expected - set(value))}, "
            f"extra={sorted(set(value) - expected)}"
        )


def validate_config(config: Mapping[str, Any]) -> None:
    """Reject structural drift before any cache or artifact is opened."""

    _require_exact_keys(
        config,
        {
            "schema",
            "run",
            "capacity",
            "data",
            "grid",
            "truth_solver",
            "model",
            "training",
            "ood",
            "execution",
        },
        "config",
    )
    if config["schema"] != "burgers-natural-candidate-production-config-v1":
        raise ValueError("config schema mismatch")
    run = config["run"]
    capacity = config["capacity"]
    data = config["data"]
    grid = config["grid"]
    truth_solver = config["truth_solver"]
    training = config["training"]
    ood = config["ood"]
    execution = config["execution"]
    for value, expected, name in (
        (
            run,
            {"name", "model_family", "seeds", "scope"},
            "run",
        ),
        (
            capacity,
            {
                "primary_metric",
                "max_relative_reference_gap",
                "candidate_expected",
                "reference",
            },
            "capacity",
        ),
        (
            data,
            {
                "protocol_config",
                "train_count",
                "id_validation_count",
                "cache_root",
            },
            "data",
        ),
        (
            grid,
            {
                "num_space_points",
                "physical_length",
                "physical_start_time",
                "physical_final_time",
                "num_physical_steps",
            },
            "grid",
        ),
        (
            truth_solver,
            {
                "method",
                "dtype",
                "max_internal_physical_step",
                "cfl_safety",
            },
            "truth_solver",
        ),
        (
            training,
            {
                "epochs",
                "batch_size",
                "learning_rate",
                "weight_decay",
                "checkpoint_epochs",
                "catastrophe_threshold",
            },
            "training",
        ),
        (
            ood,
            {
                "split_order",
                "split_counts",
                "inference_batch_size",
                "prediction_bundle_name",
            },
            "ood",
        ),
        (
            execution,
            {"require_cuda", "require_clean_git", "artifacts_root"},
            "execution",
        ),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(f"{name} must be a mapping")
        _require_exact_keys(value, expected, name)
    family = str(run["model_family"])
    if family not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError("unsupported model family")
    model_config = production_module._model_config_from_mapping(
        family,
        config["model"],
    )
    production_module.library_module._compare_exact(
        config["model"],
        model_config.to_dict(),
        "model",
    )
    if capacity["primary_metric"] != "real_scalar_dof":
        raise ValueError("capacity.primary_metric must be real_scalar_dof")
    candidate_expected = capacity["candidate_expected"]
    reference = capacity["reference"]
    if not isinstance(candidate_expected, Mapping):
        raise ValueError("capacity.candidate_expected must be a mapping")
    if not isinstance(reference, Mapping):
        raise ValueError("capacity.reference must be a mapping")
    _require_exact_keys(
        candidate_expected,
        {"torch_numel", "real_scalar_dof", "parameter_bytes"},
        "capacity.candidate_expected",
    )
    _require_exact_keys(
        reference,
        {
            "model_family",
            "model_config",
            "torch_numel",
            "real_scalar_dof",
            "parameter_bytes",
            "candidate_library_manifest_path",
            "candidate_library_manifest_sha256",
        },
        "capacity.reference",
    )
    observed_candidate_capacity = (
        models_module.trainable_parameter_capacity(
            production_module._build_model(family, model_config)
        )
    )
    production_module.library_module._compare_exact(
        candidate_expected,
        observed_candidate_capacity,
        "capacity.candidate_expected",
    )
    if reference["model_family"] != "fno2d":
        raise ValueError("capacity reference must be the frozen FNO2d pool")
    reference_config = production_module._model_config_from_mapping(
        "fno2d",
        reference["model_config"],
    )
    production_module.library_module._compare_exact(
        reference["model_config"],
        reference_config.to_dict(),
        "capacity.reference.model_config",
    )
    observed_reference_capacity = models_module.trainable_parameter_capacity(
        production_module._build_model("fno2d", reference_config)
    )
    production_module.library_module._compare_exact(
        {
            key: reference[key]
            for key in (
                "torch_numel",
                "real_scalar_dof",
                "parameter_bytes",
            )
        },
        observed_reference_capacity,
        "capacity.reference",
    )
    max_relative_gap = capacity["max_relative_reference_gap"]
    if (
        isinstance(max_relative_gap, bool)
        or not isinstance(max_relative_gap, (int, float))
        or not math.isfinite(max_relative_gap)
        or not 0.0 <= max_relative_gap < 1.0
    ):
        raise ValueError("capacity gap tolerance must be in [0, 1)")
    relative_gap = abs(
        candidate_expected["real_scalar_dof"]
        - reference["real_scalar_dof"]
    ) / reference["real_scalar_dof"]
    if relative_gap > max_relative_gap:
        raise ValueError("candidate/reference real-scalar capacity gap is too large")
    for name in (
        "candidate_library_manifest_path",
        "candidate_library_manifest_sha256",
    ):
        if type(reference[name]) is not str or not reference[name]:
            raise ValueError(f"capacity.reference.{name} must be nonempty")
    production_module.library_module._require_sha256(
        reference["candidate_library_manifest_sha256"],
        "capacity reference manifest SHA-256",
    )
    training_config = FNOTrainingConfig.from_mapping(training)
    production_module.library_module._compare_exact(
        training,
        training_config.to_dict(),
        "training",
    )
    seeds = run["seeds"]
    if (
        type(seeds) is not list
        or len(seeds) != 4
        or any(type(seed) is not int or seed < 1 for seed in seeds)
        or len(set(seeds)) != 4
    ):
        raise ValueError("run.seeds must contain four unique positive integers")
    if type(run["scope"]) is not str or not run["scope"]:
        raise ValueError("run.scope must be a nonempty string")
    for key in ("train_count", "id_validation_count"):
        if type(data[key]) is not int or data[key] < 1:
            raise ValueError(f"data.{key} must be a positive integer")
    for key in ("protocol_config", "cache_root"):
        if type(data[key]) is not str or not data[key]:
            raise ValueError(f"data.{key} must be a nonempty path string")
    for key in ("num_space_points", "num_physical_steps"):
        if type(grid[key]) is not int or grid[key] < 1:
            raise ValueError(f"grid.{key} must be a positive integer")
    for key in (
        "physical_length",
        "physical_start_time",
        "physical_final_time",
    ):
        if (
            isinstance(grid[key], bool)
            or not isinstance(grid[key], (int, float))
            or not math.isfinite(grid[key])
        ):
            raise ValueError(f"grid.{key} must be finite")
    if (
        grid["physical_length"] <= 0.0
        or grid["physical_final_time"] <= grid["physical_start_time"]
    ):
        raise ValueError("grid physical interval/length contract mismatch")
    if (
        family == "cno1d"
        and model_config.spatial_size != grid["num_space_points"]
    ):
        raise ValueError("CNO spatial size must match the physical grid")
    for key in ("max_internal_physical_step", "cfl_safety"):
        if (
            isinstance(truth_solver[key], bool)
            or not isinstance(truth_solver[key], (int, float))
            or not math.isfinite(truth_solver[key])
            or truth_solver[key] <= 0.0
        ):
            raise ValueError(f"truth_solver.{key} must be finite and positive")
    split_order = ood["split_order"]
    split_counts = ood["split_counts"]
    if (
        type(split_order) is not list
        or not split_order
        or len(set(split_order)) != len(split_order)
        or any(split not in ALLOWED_OOD_SPLITS for split in split_order)
        or not isinstance(split_counts, Mapping)
        or set(split_counts) != set(split_order)
        or any(
            type(split_counts[split]) is not int or split_counts[split] < 1
            for split in split_order
        )
    ):
        raise ValueError("OOD split order/count contract mismatch")
    for name in ("run.name", "ood.prediction_bundle_name"):
        section, key = name.split(".")
        value = config[section][key]
        if (
            type(value) is not str
            or not value
            or Path(value).name != value
            or value in {".", ".."}
        ):
            raise ValueError(f"{name} must be basename-only")
    if (
        type(ood["inference_batch_size"]) is not int
        or ood["inference_batch_size"] < 1
    ):
        raise ValueError("ood.inference_batch_size must be a positive integer")
    if truth_solver["method"] != "RK4" or truth_solver["dtype"] != "float64":
        raise ValueError("truth cache solver contract must be RK4 float64")
    if type(execution["require_cuda"]) is not bool:
        raise ValueError("execution.require_cuda must be boolean")
    if type(execution["require_clean_git"]) is not bool:
        raise ValueError("execution.require_clean_git must be boolean")
    if (
        type(execution["artifacts_root"]) is not str
        or not execution["artifacts_root"]
    ):
        raise ValueError("execution.artifacts_root must be a nonempty path string")


def _resolve_project_path(project_root: Path, configured: str) -> Path:
    value = Path(configured).expanduser()
    return value if value.is_absolute() else (project_root / value).absolute()


def _validate_capacity_reference(
    project_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    capacity = config["capacity"]
    reference = capacity["reference"]
    manifest_path = _resolve_project_path(
        project_root,
        reference["candidate_library_manifest_path"],
    )
    manifest, observed_sha256 = (
        production_module.library_module._read_json_mapping(
            manifest_path,
            name="capacity reference candidate manifest",
        )
    )
    if observed_sha256 != reference["candidate_library_manifest_sha256"]:
        raise RuntimeError("capacity reference manifest SHA-256 mismatch")
    if (
        manifest.get("schema") != "burgers-fno8-candidate-library-v2"
        or manifest.get("status") != "frozen"
        or manifest.get("candidate_count") != 8
        or manifest.get("ood_inputs_materialized") is not False
        or manifest.get("ood_truth_accessed") is not False
    ):
        raise ValueError("capacity reference is not the frozen FNO8 library")
    production_module.library_module._compare_exact(
        manifest.get("model_config"),
        reference["model_config"],
        "capacity reference manifest model_config",
    )
    production_module.library_module._compare_exact(
        manifest.get("seeds"),
        config["run"]["seeds"],
        "capacity reference manifest seeds",
    )
    production_module.library_module._compare_exact(
        manifest.get("checkpoint_epochs"),
        config["training"]["checkpoint_epochs"],
        "capacity reference manifest checkpoint epochs",
    )
    production_module.library_module._compare_exact(
        manifest.get("training_config"),
        config["training"],
        "capacity reference manifest training config",
    )
    manifest_provenance = production_module.library_module._require_mapping(
        manifest.get("provenance"),
        "capacity reference manifest provenance",
    )
    reference_input_hashes = (
        production_module.library_module._require_mapping(
            manifest_provenance.get("input_set_sha256"),
            "capacity reference train/ID hashes",
        )
    )
    production_module.library_module._require_exact_keys(
        reference_input_hashes,
        {"train", "id_validation"},
        "capacity reference train/ID hashes",
    )
    for split, digest in reference_input_hashes.items():
        production_module.library_module._require_sha256(
            digest,
            f"capacity reference {split} hash",
        )
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": observed_sha256,
        "manifest_schema": manifest["schema"],
        "model_family": reference["model_family"],
        "model_config": reference["model_config"],
        "torch_numel": reference["torch_numel"],
        "real_scalar_dof": reference["real_scalar_dof"],
        "parameter_bytes": reference["parameter_bytes"],
        "training_input_set_sha256": dict(reference_input_hashes),
    }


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
    """Keep the existing v2 train/ID caches reusable."""

    return (
        Path(burgers_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
    )


def _experiment_source_paths() -> tuple[Path, ...]:
    return (
        Path(burgers_module.__file__).resolve(),
        Path(production_module.__file__).resolve(),
        Path(production_module.library_module.__file__).resolve(),
        Path(data_module.__file__).resolve(),
        Path(models_module.__file__).resolve(),
        Path(training_module.__file__).resolve(),
        Path(__file__).resolve(),
    )


def run(config_path: Path) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    config_path = config_path.absolute()
    config = _load_yaml(config_path)
    validate_config(config)
    protocol_config_path = _resolve_project_path(
        project_root,
        str(config["data"]["protocol_config"]),
    )
    production_module.library_module.validate_frozen_burgers_protocol(
        protocol_config_path
    )
    capacity_reference = _validate_capacity_reference(
        project_root,
        config,
    )

    source_hash, source_hashes = source_bundle_sha256(
        _experiment_source_paths()
    )
    config_sha256 = canonical_sha256(config)
    config_file_sha256 = file_sha256(config_path)
    git_state = _git_state(project_root)
    if config["execution"]["require_clean_git"] and git_state["worktree_dirty"]:
        raise RuntimeError("production candidate run requires a clean worktree")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifacts_root = _resolve_project_path(
        project_root,
        str(config["execution"]["artifacts_root"]),
    )
    artifacts_root = production_module.library_module._ensure_real_directory(
        artifacts_root,
        create=True,
    )
    artifact_directory = artifacts_root / (
        f"{config['run']['name']}_{timestamp}_"
        f"{git_state['short_commit']}_{source_hash[:12]}"
    )
    artifact_directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    stage = "initialization"
    resolved_record = {
        "schema": "burgers-natural-candidate-resolved-config-v1",
        "config_path": str(config_path),
        "config_sha256": config_sha256,
        "config_file_sha256": config_file_sha256,
        "experiment_code_sha256": source_hash,
        "experiment_source_sha256": source_hashes,
        "git": git_state,
        "config": config,
        "validated_capacity_reference": capacity_reference,
        "artifact_directory": str(artifact_directory.resolve()),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "ood_truth_accessed": False,
    }
    production_module.library_module._exclusive_json_write(
        artifact_directory / "resolved_config.json",
        resolved_record,
    )

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if config["execution"]["require_cuda"] and device.type != "cuda":
            raise RuntimeError("CUDA is required by this candidate config")
        grid = PeriodicFourierGrid(
            num_points=int(config["grid"]["num_space_points"]),
            physical_length=float(config["grid"]["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(config["grid"]["physical_start_time"]),
            physical_final_time=float(config["grid"]["physical_final_time"]),
            num_physical_steps=int(config["grid"]["num_physical_steps"]),
        )
        cache_root = _resolve_project_path(
            project_root,
            str(config["data"]["cache_root"]),
        )
        cache_root = production_module.library_module._ensure_real_directory(
            cache_root,
            create=True,
        )
        cache_arguments = {
            "protocol_config_path": protocol_config_path,
            "grid": grid,
            "time_grid": time_grid,
            "cache_directory": cache_root,
            "max_internal_physical_step": float(
                config["truth_solver"]["max_internal_physical_step"]
            ),
            "cfl_safety": float(config["truth_solver"]["cfl_safety"]),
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
        if provenance["input_set_sha256"] != capacity_reference[
            "training_input_set_sha256"
        ]:
            raise RuntimeError(
                "CNO train/ID inputs differ from frozen FNO capacity reference"
            )

        family = str(config["run"]["model_family"])
        stage = "candidate_training_and_id_gate"
        manifest_path = train_natural_candidate_library(
            train_dataset=train_dataset,
            id_validation_dataset=id_dataset,
            model_family=family,
            model_config=production_module._model_config_from_mapping(
                family,
                config["model"],
            ),
            training_config=FNOTrainingConfig.from_mapping(
                config["training"]
            ),
            seeds=tuple(config["run"]["seeds"]),
            device=device,
            artifact_directory=artifact_directory,
            provenance=provenance,
        )
        manifest, _ = production_module.library_module._read_json_mapping(
            manifest_path,
            name="candidate manifest",
        )
        observed_capacities = {
            canonical_sha256(run["parameter_capacity"])
            for run in manifest["training_runs"]
        }
        expected_capacity = config["capacity"]["candidate_expected"]
        if observed_capacities != {canonical_sha256(expected_capacity)}:
            raise RuntimeError(
                "trained model capacities violate frozen config"
            )

        stage = "truth_free_ood_prediction"
        output_path = artifact_directory / str(
            config["ood"]["prediction_bundle_name"]
        )
        bundle_result = produce_truth_free_predictions(
            candidate_manifest_path=manifest_path,
            protocol_config_path=protocol_config_path,
            grid=grid,
            time_grid=time_grid,
            split_order=tuple(config["ood"]["split_order"]),
            split_counts=config["ood"]["split_counts"],
            batch_size=int(config["ood"]["inference_batch_size"]),
            device=device,
            output_path=output_path,
            provenance=provenance,
        )
        result = {
            "schema": "burgers-natural-candidate-pipeline-result-v1",
            "status": "completed",
            "scope": config["run"]["scope"],
            "model_family": family,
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
            "capacity": {
                "definition": config["capacity"]["primary_metric"],
                "candidate": expected_capacity,
                "reference": capacity_reference,
                "relative_real_scalar_dof_gap": abs(
                    expected_capacity["real_scalar_dof"]
                    - capacity_reference["real_scalar_dof"]
                )
                / capacity_reference["real_scalar_dof"],
            },
            "elapsed_seconds": time.perf_counter() - started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "ood_truth_accessed": False,
        }
        production_module.library_module._exclusive_json_write(
            artifact_directory / "pipeline_result.json",
            result,
        )
        return result
    except BaseException as error:
        failure = {
            "schema": "burgers-natural-candidate-pipeline-failure-v1",
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "ood_truth_accessed": False,
        }
        production_module.library_module._exclusive_json_write(
            artifact_directory / "pipeline_failure.json",
            failure,
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/burgers_cno8_pilot.yaml"),
    )
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
