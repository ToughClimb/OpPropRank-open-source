"""Architecture-aware, truth-free Burgers candidate production.

This module is deliberately separate from the frozen FNO8 pilot producer.
It provides a common manifest/checkpoint/bundle contract for later
cross-architecture experiments without changing the meaning of historical
pilot artifacts.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.utils.data import DataLoader

import opproprank.library as library_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.models import (
    CNO1dConfig,
    FNO2dConfig,
    build_cno1d_trajectory,
    build_fno2d,
    count_trainable_parameters,
    trainable_parameter_capacity,
)
from opproprank.training import (
    BurgersTrajectoryDataset,
    FNOTrainingConfig,
    assess_id_eligibility,
    canonical_sha256,
    evaluate_trajectory_model,
    file_sha256,
    set_global_determinism,
)


Float32Array = NDArray[np.float32]
ModelConfig = FNO2dConfig | CNO1dConfig

CANDIDATE_LIBRARY_SCHEMA = "burgers-natural-candidate-library-v1"
CHECKPOINT_SCHEMA = "burgers-natural-trajectory-checkpoint-v1"
TRUTH_FREE_PREDICTION_SCHEMA = "burgers-natural-ood-prediction-bundle-v1"
SUPPORTED_MODEL_FAMILIES = ("fno2d", "cno1d")
PILOT_OOD_SPLITS = (
    "pilot_ood_hf",
    "pilot_ood_nu",
    "pilot_ood_mix",
)
CONFIRM_OOD_SPLITS = (
    "confirm_ood_hf",
    "confirm_ood_nu",
    "confirm_ood_mix",
)
ALLOWED_OOD_SPLITS = frozenset((*PILOT_OOD_SPLITS, *CONFIRM_OOD_SPLITS))

_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "status",
        "model_family",
        "candidate_count",
        "candidate_axis_order",
        "seeds",
        "checkpoint_epochs",
        "model_config",
        "training_config",
        "train_sample_count",
        "id_validation_sample_count",
        "output_shape",
        "grid_contract",
        "eligibility_contract",
        "candidates",
        "training_runs",
        "provenance",
        "ood_inputs_materialized",
        "ood_truth_accessed",
    }
)
_CANDIDATE_KEYS = frozenset(
    {
        "candidate_id",
        "model_family",
        "training_run_index",
        "seed",
        "epoch",
        "checkpoint_path",
        "checkpoint_sha256",
        "checkpoint_provenance_sha256",
        "id_validation",
        "id_eligibility",
    }
)
_CHECKPOINT_KEYS = frozenset(
    {
        "schema",
        "model_family",
        "epoch",
        "seed",
        "model_config",
        "model_state_dict",
        "provenance",
        "id_validation_metrics",
        "id_eligibility",
    }
)
_TRAINING_RUN_KEYS = frozenset(
    {
        "training_run_index",
        "seed",
        "artifact_directory",
        "checkpoint_count",
        "all_checkpoints_eligible",
        "provenance",
        "metrics_path",
        "training_wall_seconds",
        "trainable_parameters",
        "parameter_capacity",
        "peak_cuda_memory_bytes",
    }
)
_BUNDLE_METADATA_KEYS = frozenset(
    {
        "schema",
        "pool_kind",
        "model_families",
        "sample_count",
        "sample_split_order",
        "sample_split_counts",
        "candidate_count",
        "candidate_ids",
        "candidate_seeds",
        "candidate_checkpoint_epochs",
        "candidate_checkpoint_sha256",
        "candidate_id_eligibility",
        "candidate_id_validation",
        "trajectory_shape",
        "axis_order",
        "input_channel_order",
        "grid_contract",
        "config_sha256",
        "config_file_sha256",
        "code_sha256",
        "code_source_sha256",
        "data_protocol_config_sha256",
        "input_set_sha256",
        "training_input_set_sha256",
        "candidate_library_manifest_sha256",
        "eligibility_scope",
        "eligibility_inputs",
        "ood_candidate_filtering",
        "candidate_replacement",
        "ood_truth_accessed",
        "inference",
        "payload_sha256",
    }
)
_INPUT_DESCRIPTOR_KEYS = frozenset(
    {
        "sample_id",
        "split",
        "viscosity",
        "initial_sine",
        "initial_cosine",
        "forcing_sine",
        "forcing_cosine",
        "forcing_temporal_modulation",
        "forcing_temporal_cycles",
        "forcing_temporal_phase",
    }
)


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: frozenset[str] | set[str],
    name: str,
) -> None:
    observed = set(value)
    if observed != set(expected):
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(set(expected) - observed)}, "
            f"extra={sorted(observed - set(expected))}"
        )


def _model_config_from_mapping(
    model_family: str,
    values: Mapping[str, Any],
) -> ModelConfig:
    if model_family == "fno2d":
        return FNO2dConfig.from_mapping(values)
    if model_family == "cno1d":
        return CNO1dConfig.from_mapping(values)
    raise ValueError(
        f"model_family must be one of {list(SUPPORTED_MODEL_FAMILIES)}"
    )


def _build_model(model_family: str, model_config: ModelConfig) -> nn.Module:
    if model_family == "fno2d" and isinstance(model_config, FNO2dConfig):
        return build_fno2d(model_config)
    if model_family == "cno1d" and isinstance(model_config, CNO1dConfig):
        return build_cno1d_trajectory(model_config)
    raise TypeError("model family and config type do not agree")


def _candidate_id(model_family: str, seed: int, epoch: int) -> str:
    prefix = {"fno2d": "fno", "cno1d": "cno"}.get(model_family)
    if prefix is None:
        raise ValueError(f"unsupported model family {model_family!r}")
    return f"{prefix}-seed-{seed}-epoch-{epoch:04d}"


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _serialize_checkpoint(payload: Mapping[str, Any]) -> bytes:
    stream = io.BytesIO()
    torch.save(dict(payload), stream)
    return stream.getvalue()


def _dataset_split(dataset: BurgersTrajectoryDataset) -> str:
    split = dataset.cache_metadata.get("split")
    if type(split) is not str:
        raise ValueError("dataset cache metadata must contain a split string")
    return split


def _validate_training_inputs(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_family: str,
    model_config: ModelConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    provenance: Mapping[str, Any],
) -> tuple[int, ...]:
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError("unsupported model family")
    if model_config.to_dict() != _model_config_from_mapping(
        model_family,
        model_config.to_dict(),
    ).to_dict():
        raise ValueError("model config does not round-trip exactly")
    resolved_seeds = tuple(int(seed) for seed in seeds)
    if (
        len(resolved_seeds) != 4
        or len(set(resolved_seeds)) != 4
        or any(seed < 1 for seed in resolved_seeds)
    ):
        raise ValueError("candidate library requires four unique positive seeds")
    if len(training_config.checkpoint_epochs) != 2:
        raise ValueError("candidate library requires exactly mid/final checkpoints")
    if training_config.checkpoint_epochs[-1] != training_config.epochs:
        raise ValueError("final checkpoint must equal the training epoch count")
    if _dataset_split(train_dataset) != "train":
        raise ValueError("training dataset must be the train split")
    if _dataset_split(id_validation_dataset) != "id_validation":
        raise ValueError("ID dataset must be the id_validation split")
    if train_dataset.features.ndim != 4 or train_dataset.targets.ndim != 3:
        raise ValueError("training tensors violate trajectory shape contract")
    if (
        id_validation_dataset.features.ndim != 4
        or id_validation_dataset.targets.ndim != 3
    ):
        raise ValueError("ID tensors violate trajectory shape contract")
    if train_dataset.features.shape[:-1] != train_dataset.targets.shape:
        raise ValueError("training feature/target grids differ")
    if id_validation_dataset.features.shape[:-1] != id_validation_dataset.targets.shape:
        raise ValueError("ID feature/target grids differ")
    if train_dataset.features.shape[-1] != 5:
        raise ValueError("training features must contain five physical channels")
    if id_validation_dataset.features.shape[-1] != 5:
        raise ValueError("ID features must contain five physical channels")
    if (
        not np.array_equal(
            train_dataset.physical_times,
            id_validation_dataset.physical_times,
        )
        or train_dataset.physical_length
        != id_validation_dataset.physical_length
        or not np.all(np.isfinite(train_dataset.physical_times))
        or np.any(np.diff(train_dataset.physical_times) <= 0.0)
        or not np.isfinite(train_dataset.physical_length)
        or train_dataset.physical_length <= 0.0
    ):
        raise ValueError("train and ID datasets must share one finite grid")
    if isinstance(model_config, CNO1dConfig):
        observed_space = int(train_dataset.targets.shape[-1])
        if (
            model_config.spatial_size != observed_space
            or int(id_validation_dataset.targets.shape[-1]) != observed_space
        ):
            raise ValueError("CNO spatial size differs from dataset grid")
    if provenance.get("ood_truth_accessed") is not False:
        raise ValueError("provenance must attest zero OOD truth access")
    if provenance.get("allowed_supervised_splits") != [
        "train",
        "id_validation",
    ]:
        raise ValueError("supervised split allowlist mismatch")
    return resolved_seeds


def _run_provenance(
    provenance: Mapping[str, Any],
    *,
    model_family: str,
    seeds: tuple[int, ...],
    checkpoint_epochs: tuple[int, ...],
    run_index: int,
) -> dict[str, Any]:
    return {
        **dict(provenance),
        "candidate_library_schema": CANDIDATE_LIBRARY_SCHEMA,
        "model_family": model_family,
        "library_seed_order": list(seeds),
        "training_run_index": run_index,
        "candidate_checkpoint_epochs": list(checkpoint_epochs),
        "eligibility_data_splits": ["train", "id_validation"],
        "ood_truth_accessed": False,
    }


def _train_one_run(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_family: str,
    model_config: ModelConfig,
    training_config: FNOTrainingConfig,
    seed: int,
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    deterministic = set_global_determinism(seed)
    checkpoints_directory = artifact_directory / "checkpoints"
    checkpoints_directory.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    id_loader = DataLoader(
        id_validation_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = _build_model(model_family, model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=training_config.epochs,
    )
    loss_function = nn.MSELoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    epochs: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    training_started = time.perf_counter()
    expected_output_shape = tuple(
        int(value) for value in id_validation_dataset.targets.shape[-2:]
    )
    for epoch in range(1, training_config.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        squared_error = 0.0
        element_count = 0
        for features, targets in train_loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features)
            if predictions.shape != targets.shape:
                raise RuntimeError("model output shape changed during training")
            loss = loss_function(predictions, targets)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    f"non-finite training loss at epoch {epoch}"
                )
            loss.backward()
            optimizer.step()
            squared_error += float(
                torch.sum((predictions.detach() - targets).square()).item()
            )
            element_count += predictions.numel()
        scheduler.step()
        id_metrics = evaluate_trajectory_model(
            model,
            id_loader,
            device=device,
        )
        eligibility = assess_id_eligibility(
            id_metrics,
            expected_output_shape=expected_output_shape,
            catastrophe_threshold=training_config.catastrophe_threshold,
        )
        epoch_record = {
            "epoch": epoch,
            "train_mse": squared_error / element_count,
            "id_validation": id_metrics.to_dict(),
            "id_eligibility": eligibility.to_dict(),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "wall_seconds": time.perf_counter() - epoch_started,
        }
        epochs.append(epoch_record)
        if epoch not in training_config.checkpoint_epochs:
            continue

        checkpoint_path = checkpoints_directory / f"epoch_{epoch:04d}.pt"
        checkpoint_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "model_family": model_family,
            "epoch": epoch,
            "seed": seed,
            "model_config": model_config.to_dict(),
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "provenance": dict(provenance),
            "id_validation_metrics": id_metrics.to_dict(),
            "id_eligibility": eligibility.to_dict(),
        }
        library_module._publish_new_bytes(
            checkpoint_path,
            _serialize_checkpoint(checkpoint_payload),
        )
        checkpoints.append(
            {
                "epoch": epoch,
                "path": str(checkpoint_path.resolve()),
                "sha256": file_sha256(checkpoint_path),
                "id_validation": id_metrics.to_dict(),
                "id_eligibility": eligibility.to_dict(),
            }
        )

    _synchronize(device)
    training_wall_seconds = time.perf_counter() - training_started
    summary = {
        "schema": "burgers-natural-training-run-v1",
        "status": "completed",
        "model_family": model_family,
        "seed": seed,
        "data_splits_used": ["train", "id_validation"],
        "ood_truth_accessed": False,
        "determinism": deterministic,
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "trainable_parameters": count_trainable_parameters(model),
        "parameter_capacity": trainable_parameter_capacity(model),
        "epochs": epochs,
        "checkpoints": checkpoints,
        "checkpoint_count": len(checkpoints),
        "all_checkpoints_eligible": all(
            checkpoint["id_eligibility"]["eligible"]
            for checkpoint in checkpoints
        ),
        "training_wall_seconds": training_wall_seconds,
        "peak_cuda_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
        "provenance": dict(provenance),
    }
    metrics_path = artifact_directory / "metrics.json"
    library_module._exclusive_json_write(metrics_path, summary)
    return {
        **summary,
        "metrics_path": str(metrics_path.resolve()),
    }


def _load_checkpoint(
    *,
    record: Mapping[str, Any],
    model_family: str,
    model_config: ModelConfig,
    run_provenance: Mapping[str, Any],
    expected_id_count: int,
    expected_output_shape: tuple[int, int],
    catastrophe_threshold: float,
) -> nn.Module:
    _require_exact_keys(record, _CANDIDATE_KEYS, "candidate record")
    candidate_id = str(record["candidate_id"])
    checkpoint_path = Path(str(record["checkpoint_path"]))
    expected_sha256 = str(record["checkpoint_sha256"])
    checkpoint, observed_sha256 = library_module._load_checkpoint_bytes(
        checkpoint_path,
        candidate_id=candidate_id,
        expected_sha256=expected_sha256,
    )
    if observed_sha256 != expected_sha256:
        raise RuntimeError("checkpoint digest changed during read")
    _require_exact_keys(checkpoint, _CHECKPOINT_KEYS, "checkpoint")
    if (
        checkpoint["schema"] != CHECKPOINT_SCHEMA
        or checkpoint["model_family"] != model_family
        or checkpoint["seed"] != record["seed"]
        or checkpoint["epoch"] != record["epoch"]
        or checkpoint["model_config"] != model_config.to_dict()
        or canonical_sha256(checkpoint["provenance"])
        != canonical_sha256(dict(run_provenance))
    ):
        raise RuntimeError(f"{candidate_id} checkpoint contract mismatch")
    metrics = library_module._validate_id_metrics(
        record["id_validation"],
        candidate_id=candidate_id,
        expected_sample_count=expected_id_count,
        expected_output_shape=expected_output_shape,
    )
    eligibility = library_module._validate_eligibility(
        record["id_eligibility"],
        candidate_id=candidate_id,
        id_metrics=metrics,
        expected_output_shape=expected_output_shape,
        catastrophe_threshold=catastrophe_threshold,
    )
    checkpoint_metrics = library_module._validate_id_metrics(
        checkpoint["id_validation_metrics"],
        candidate_id=candidate_id,
        expected_sample_count=expected_id_count,
        expected_output_shape=expected_output_shape,
    )
    checkpoint_eligibility = library_module._validate_eligibility(
        checkpoint["id_eligibility"],
        candidate_id=candidate_id,
        id_metrics=checkpoint_metrics,
        expected_output_shape=expected_output_shape,
        catastrophe_threshold=catastrophe_threshold,
    )
    if (
        checkpoint_metrics != metrics
        or checkpoint_eligibility != eligibility
        or not eligibility["eligible"]
    ):
        raise RuntimeError(f"{candidate_id} checkpoint ID evidence mismatch")
    if canonical_sha256(dict(run_provenance)) != record[
        "checkpoint_provenance_sha256"
    ]:
        raise RuntimeError(f"{candidate_id} run provenance digest mismatch")
    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, Mapping):
        raise RuntimeError(f"{candidate_id} state_dict must be a mapping")
    model = _build_model(model_family, model_config)
    model.load_state_dict(state_dict, strict=True)
    return model


def train_natural_candidate_library(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_family: str,
    model_config: ModelConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> Path:
    """Train four natural runs and freeze exactly two ID-gated checkpoints each."""

    resolved_seeds = _validate_training_inputs(
        train_dataset=train_dataset,
        id_validation_dataset=id_validation_dataset,
        model_family=model_family,
        model_config=model_config,
        training_config=training_config,
        seeds=seeds,
        provenance=provenance,
    )
    artifact_directory = library_module._ensure_real_directory(
        artifact_directory,
        create=True,
    )
    manifest_path = artifact_directory / "candidate_library_manifest.json"
    failure_path = artifact_directory / "candidate_library_failure.json"
    runs_directory = artifact_directory / "runs"
    for reserved in (manifest_path, failure_path, runs_directory):
        if library_module._path_lexists(reserved):
            raise FileExistsError(reserved)
    runs_directory.mkdir(exist_ok=False)

    candidates: list[dict[str, Any]] = []
    completed_runs: list[dict[str, Any]] = []
    active_seed: int | None = None
    try:
        for run_index, seed in enumerate(resolved_seeds):
            active_seed = seed
            run_directory = runs_directory / f"seed_{seed}"
            run_directory.mkdir(exist_ok=False)
            run_provenance = _run_provenance(
                provenance,
                model_family=model_family,
                seeds=resolved_seeds,
                checkpoint_epochs=training_config.checkpoint_epochs,
                run_index=run_index,
            )
            summary = _train_one_run(
                train_dataset=train_dataset,
                id_validation_dataset=id_validation_dataset,
                model_family=model_family,
                model_config=model_config,
                training_config=training_config,
                seed=seed,
                device=device,
                artifact_directory=run_directory,
                provenance=run_provenance,
            )
            if (
                summary["status"] != "completed"
                or summary["seed"] != seed
                or summary["checkpoint_count"] != 2
            ):
                raise RuntimeError(f"seed {seed} training summary mismatch")
            run_candidates: list[dict[str, Any]] = []
            for checkpoint, epoch in zip(
                summary["checkpoints"],
                training_config.checkpoint_epochs,
                strict=True,
            ):
                candidate_id = _candidate_id(model_family, seed, epoch)
                record = {
                    "candidate_id": candidate_id,
                    "model_family": model_family,
                    "training_run_index": run_index,
                    "seed": seed,
                    "epoch": epoch,
                    "checkpoint_path": checkpoint["path"],
                    "checkpoint_sha256": checkpoint["sha256"],
                    "checkpoint_provenance_sha256": canonical_sha256(
                        run_provenance
                    ),
                    "id_validation": checkpoint["id_validation"],
                    "id_eligibility": checkpoint["id_eligibility"],
                }
                if record["id_eligibility"].get("eligible") is not True:
                    raise library_module.CandidateEligibilityError(
                        f"seed {seed} has an ineligible checkpoint; "
                        "no replacement"
                    )
                _load_checkpoint(
                    record=record,
                    model_family=model_family,
                    model_config=model_config,
                    run_provenance=run_provenance,
                    expected_id_count=len(id_validation_dataset),
                    expected_output_shape=tuple(
                        int(value)
                        for value in id_validation_dataset.targets.shape[-2:]
                    ),
                    catastrophe_threshold=training_config.catastrophe_threshold,
                )
                run_candidates.append(record)
            candidates.extend(run_candidates)
            completed_runs.append(
                {
                    "training_run_index": run_index,
                    "seed": seed,
                    "artifact_directory": str(run_directory.resolve()),
                    "checkpoint_count": 2,
                    "all_checkpoints_eligible": True,
                    "provenance": run_provenance,
                    "metrics_path": summary["metrics_path"],
                    "training_wall_seconds": summary[
                        "training_wall_seconds"
                    ],
                    "trainable_parameters": summary[
                        "trainable_parameters"
                    ],
                    "parameter_capacity": summary["parameter_capacity"],
                    "peak_cuda_memory_bytes": summary[
                        "peak_cuda_memory_bytes"
                    ],
                }
            )
        if len(candidates) != 8 or len(
            {record["candidate_id"] for record in candidates}
        ) != 8:
            raise RuntimeError("candidate library did not produce eight IDs")
        manifest = {
            "schema": CANDIDATE_LIBRARY_SCHEMA,
            "status": "frozen",
            "model_family": model_family,
            "candidate_count": 8,
            "candidate_axis_order": [
                "training seed order",
                "mid/final checkpoint order",
            ],
            "seeds": list(resolved_seeds),
            "checkpoint_epochs": list(training_config.checkpoint_epochs),
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "train_sample_count": len(train_dataset),
            "id_validation_sample_count": len(id_validation_dataset),
            "output_shape": [
                int(value)
                for value in id_validation_dataset.targets.shape[-2:]
            ],
            "grid_contract": {
                "physical_times": id_validation_dataset.physical_times.tolist(),
                "physical_length": id_validation_dataset.physical_length,
                "periodic_endpoint_included": False,
            },
            "eligibility_contract": {
                "data_splits": ["train", "id_validation"],
                "checks": sorted(library_module.ID_GATE_CHECKS),
                "all_candidates_must_pass": True,
                "replacement_allowed": False,
            },
            "candidates": candidates,
            "training_runs": completed_runs,
            "provenance": dict(provenance),
            "ood_inputs_materialized": False,
            "ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(manifest_path, manifest)
        return manifest_path
    except BaseException as error:
        failure = {
            "schema": "burgers-natural-candidate-library-failure-v1",
            "status": "failed",
            "model_family": model_family,
            "active_seed": active_seed,
            "completed_training_runs": completed_runs,
            "observed_candidates": candidates,
            "error_type": type(error).__name__,
            "error": str(error),
            "ood_inputs_materialized": False,
            "ood_truth_accessed": False,
            "replacement_attempted": False,
        }
        library_module._exclusive_json_write(failure_path, failure)
        raise


def _load_and_validate_manifest(
    path: Path,
) -> tuple[
    dict[str, Any],
    str,
    ModelConfig,
    FNOTrainingConfig,
    tuple[tuple[dict[str, Any], nn.Module], ...],
]:
    manifest, manifest_sha256 = library_module._read_json_mapping(
        path,
        name="candidate manifest",
    )
    _require_exact_keys(manifest, _MANIFEST_KEYS, "candidate manifest")
    if (
        manifest["schema"] != CANDIDATE_LIBRARY_SCHEMA
        or manifest["status"] != "frozen"
        or manifest["ood_inputs_materialized"] is not False
        or manifest["ood_truth_accessed"] is not False
    ):
        raise ValueError("candidate manifest is not a frozen truth-free artifact")
    manifest_parent = path.parent.resolve(strict=True)
    manifest_provenance = library_module._require_mapping(
        manifest["provenance"],
        "manifest provenance",
    )
    if (
        manifest_provenance.get("ood_truth_accessed") is not False
        or manifest_provenance.get("allowed_supervised_splits")
        != ["train", "id_validation"]
    ):
        raise ValueError("manifest provenance violates truth-free split contract")
    model_family = str(manifest["model_family"])
    model_config = _model_config_from_mapping(
        model_family,
        manifest["model_config"],
    )
    library_module._compare_exact(
        manifest["model_config"],
        model_config.to_dict(),
        "manifest.model_config",
    )
    training_config = FNOTrainingConfig.from_mapping(
        manifest["training_config"]
    )
    library_module._compare_exact(
        manifest["training_config"],
        training_config.to_dict(),
        "manifest.training_config",
    )
    seeds = tuple(manifest["seeds"])
    epochs = tuple(manifest["checkpoint_epochs"])
    if (
        len(seeds) != 4
        or len(set(seeds)) != 4
        or any(type(seed) is not int or seed < 1 for seed in seeds)
        or len(epochs) != 2
        or any(type(epoch) is not int or epoch < 1 for epoch in epochs)
        or manifest["candidate_count"] != 8
    ):
        raise ValueError("manifest candidate coordinate contract mismatch")
    if epochs != training_config.checkpoint_epochs:
        raise ValueError("manifest epochs differ from training config")
    if manifest["candidate_axis_order"] != [
        "training seed order",
        "mid/final checkpoint order",
    ]:
        raise ValueError("manifest candidate order contract mismatch")
    candidates = manifest["candidates"]
    runs = manifest["training_runs"]
    if not isinstance(candidates, list) or len(candidates) != 8:
        raise ValueError("manifest must contain eight candidates")
    if not isinstance(runs, list) or len(runs) != 4:
        raise ValueError("manifest must contain four training runs")
    for run_index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise ValueError("manifest training run must be a mapping")
        _require_exact_keys(
            run,
            _TRAINING_RUN_KEYS,
            f"training run {run_index}",
        )
        seed = seeds[run_index]
        if (
            run["training_run_index"] != run_index
            or run["seed"] != seed
            or run["checkpoint_count"] != 2
            or run["all_checkpoints_eligible"] is not True
            or type(run["trainable_parameters"]) is not int
            or run["trainable_parameters"] < 1
            or type(run["peak_cuda_memory_bytes"]) is not int
            or run["peak_cuda_memory_bytes"] < 0
        ):
            raise ValueError("manifest training-run contract mismatch")
        library_module._compare_exact(
            run["parameter_capacity"],
            {
                "torch_numel": run["trainable_parameters"],
                "real_scalar_dof": run["parameter_capacity"][
                    "real_scalar_dof"
                ],
                "parameter_bytes": run["parameter_capacity"][
                    "parameter_bytes"
                ],
            },
            f"training run {run_index} parameter capacity",
        )
        for name in ("real_scalar_dof", "parameter_bytes"):
            if (
                type(run["parameter_capacity"][name]) is not int
                or run["parameter_capacity"][name] < 1
            ):
                raise ValueError("manifest parameter capacity is invalid")
        seconds = library_module._require_real_number(
            run["training_wall_seconds"],
            f"training run {run_index} wall seconds",
        )
        if seconds < 0.0:
            raise ValueError("training wall seconds must be nonnegative")
        expected_run_directory = (
            manifest_parent / "runs" / f"seed_{seed}"
        ).resolve(strict=True)
        artifact_value = run["artifact_directory"]
        if (
            type(artifact_value) is not str
            or not Path(artifact_value).is_absolute()
        ):
            raise ValueError("training run artifact path must be absolute")
        library_module._reject_symlink_components(Path(artifact_value))
        if Path(artifact_value).resolve(strict=True) != expected_run_directory:
            raise RuntimeError("training run artifact path violates layout")
        metrics_value = run["metrics_path"]
        if (
            type(metrics_value) is not str
            or not Path(metrics_value).is_absolute()
            or Path(metrics_value).resolve(strict=True)
            != (expected_run_directory / "metrics.json").resolve(strict=True)
        ):
            raise RuntimeError("training run metrics path violates layout")
        expected_run_provenance = _run_provenance(
            manifest_provenance,
            model_family=model_family,
            seeds=seeds,
            checkpoint_epochs=epochs,
            run_index=run_index,
        )
        library_module._compare_exact(
            run["provenance"],
            expected_run_provenance,
            f"training run {run_index} provenance",
        )
    if len({run["trainable_parameters"] for run in runs}) != 1:
        raise ValueError("manifest model parameter counts differ across seeds")
    if len(
        {
            canonical_sha256(run["parameter_capacity"])
            for run in runs
        }
    ) != 1:
        raise ValueError("manifest model capacity differs across seeds")
    expected_coordinates = [
        (run_index, seed, epoch, _candidate_id(model_family, seed, epoch))
        for run_index, seed in enumerate(seeds)
        for epoch in epochs
    ]
    for record in candidates:
        if not isinstance(record, Mapping):
            raise ValueError("candidate record must be a mapping")
        _require_exact_keys(record, _CANDIDATE_KEYS, "candidate record")
    observed_coordinates = [
        (
            record["training_run_index"],
            record["seed"],
            record["epoch"],
            record["candidate_id"],
        )
        for record in candidates
    ]
    if observed_coordinates != expected_coordinates:
        raise ValueError("manifest candidates violate frozen coordinate order")
    expected_id_count = library_module._strict_positive_integer(
        manifest["id_validation_sample_count"],
        "manifest ID sample count",
    )
    library_module._strict_positive_integer(
        manifest["train_sample_count"],
        "manifest train sample count",
    )
    if type(manifest["output_shape"]) is not list or len(
        manifest["output_shape"]
    ) != 2:
        raise ValueError("manifest output shape must have length two")
    expected_output_shape = tuple(
        library_module._strict_positive_integer(
            value,
            f"manifest output shape {index}",
        )
        for index, value in enumerate(manifest["output_shape"])
    )
    expected_eligibility_contract = {
        "data_splits": ["train", "id_validation"],
        "checks": sorted(library_module.ID_GATE_CHECKS),
        "all_candidates_must_pass": True,
        "replacement_allowed": False,
    }
    library_module._compare_exact(
        manifest["eligibility_contract"],
        expected_eligibility_contract,
        "manifest eligibility contract",
    )
    grid_contract = library_module._require_mapping(
        manifest["grid_contract"],
        "manifest grid contract",
    )
    library_module._require_exact_keys(
        grid_contract,
        {
            "physical_times",
            "physical_length",
            "periodic_endpoint_included",
        },
        "manifest grid contract",
    )
    physical_times = np.asarray(grid_contract["physical_times"])
    if (
        physical_times.dtype != np.float64
        or physical_times.shape != (expected_output_shape[0],)
        or not np.all(np.isfinite(physical_times))
        or np.any(np.diff(physical_times) <= 0.0)
        or type(grid_contract["physical_length"]) is not float
        or not np.isfinite(grid_contract["physical_length"])
        or grid_contract["physical_length"] <= 0.0
        or grid_contract["periodic_endpoint_included"] is not False
    ):
        raise ValueError("manifest grid contract is invalid")
    loaded: list[tuple[dict[str, Any], nn.Module]] = []
    for record in candidates:
        if record["model_family"] != model_family:
            raise ValueError("candidate model family differs from manifest")
        run_index = record["training_run_index"]
        run = runs[run_index]
        run_provenance = run["provenance"]
        checkpoint_value = record["checkpoint_path"]
        if (
            type(checkpoint_value) is not str
            or not Path(checkpoint_value).is_absolute()
        ):
            raise ValueError("candidate checkpoint path must be absolute")
        checkpoint_path = Path(checkpoint_value)
        library_module._reject_symlink_components(checkpoint_path)
        expected_checkpoint_path = (
            Path(run["artifact_directory"])
            / "checkpoints"
            / f"epoch_{record['epoch']:04d}.pt"
        ).resolve(strict=True)
        if checkpoint_path.resolve(strict=True) != expected_checkpoint_path:
            raise RuntimeError("candidate checkpoint path violates run layout")
        model = _load_checkpoint(
            record=record,
            model_family=model_family,
            model_config=model_config,
            run_provenance=run_provenance,
            expected_id_count=expected_id_count,
            expected_output_shape=expected_output_shape,
            catastrophe_threshold=training_config.catastrophe_threshold,
        )
        loaded.append((dict(record), model))
    return (
        manifest,
        manifest_sha256,
        model_config,
        training_config,
        tuple(loaded),
    )


def materialize_truth_free_ood_inputs(
    *,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_order: Sequence[str],
    split_counts: Mapping[str, int],
) -> library_module.OODInputArrays:
    """Materialize only descriptors and model inputs for frozen OOD splits."""

    resolved_order = tuple(str(split) for split in split_order)
    if (
        not resolved_order
        or len(set(resolved_order)) != len(resolved_order)
        or any(split not in ALLOWED_OOD_SPLITS for split in resolved_order)
    ):
        raise ValueError("split_order must contain unique frozen OOD splits")
    resolved_counts = {
        str(split): int(count) for split, count in split_counts.items()
    }
    if set(resolved_counts) != set(resolved_order) or any(
        count < 1 for count in resolved_counts.values()
    ):
        raise ValueError("split counts must be positive and match split_order")
    if not np.isclose(time_grid.physical[0], 0.0):
        raise ValueError("Burgers forcing protocol requires time to start at zero")
    protocol = library_module._load_frozen_burgers_protocol_snapshot(
        protocol_config_path
    )
    selected = []
    split_labels: list[str] = []
    for split in resolved_order:
        available = protocol.split(split)
        count = resolved_counts[split]
        if count > len(available):
            raise ValueError(f"split {split} contains fewer than {count} inputs")
        selected.extend(available[:count])
        split_labels.extend([split] * count)

    initial_states = np.stack(
        [sample.initial_state(grid.physical_points) for sample in selected]
    )
    viscosities = np.asarray(
        [sample.viscosity for sample in selected],
        dtype=np.float64,
    )
    forcing_trajectories = np.stack(
        [
            sample.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(time_grid.physical[-1]),
            )
            for sample in selected
        ]
    )
    features = library_module._make_fno_features(
        initial_states=initial_states,
        viscosities=viscosities,
        forcing_trajectories=forcing_trajectories,
        grid=grid,
        time_grid=time_grid,
    )
    descriptors = tuple(
        json.loads(json.dumps(sample.to_dict(), sort_keys=True))
        for sample in selected
    )
    descriptor_hashes = [
        canonical_sha256(descriptor) for descriptor in descriptors
    ]
    runtime_contract = {
        "protocol_config_sha256": protocol.config_sha256,
        "sample_descriptor_sha256": descriptor_hashes,
        "sample_split_labels": split_labels,
        "physical_times": time_grid.physical.tolist(),
        "num_space_points": grid.num_points,
        "physical_length": grid.physical_length,
    }
    metadata = {
        "schema": "burgers-truth-free-ood-model-inputs-v1",
        "protocol_version": protocol.protocol_version,
        "protocol_config_sha256": protocol.config_sha256,
        "split_order": list(resolved_order),
        "split_counts": {
            split: resolved_counts[split] for split in resolved_order
        },
        "sample_count": len(selected),
        "input_descriptor_sha256": descriptor_hashes,
        "input_set_sha256": canonical_sha256(runtime_contract),
        "runtime_contract": runtime_contract,
        "descriptor_materialized_fields": [
            "initial_states",
            "viscosities",
            "forcing_trajectories",
        ],
        "derived_model_feature_fields": [
            "x_normalized",
            "t_normalized",
        ],
        "ood_truth_accessed": False,
    }
    return library_module.OODInputArrays(
        sample_ids=tuple(sample.sample_id for sample in selected),
        sample_split_labels=tuple(split_labels),
        initial_states=np.asarray(initial_states, dtype=np.float32),
        viscosities=np.asarray(viscosities, dtype=np.float32),
        forcing_trajectories=np.asarray(
            forcing_trajectories,
            dtype=np.float32,
        ),
        features=features,
        input_descriptors=descriptors,
        metadata=metadata,
    )


def produce_truth_free_predictions(
    *,
    candidate_manifest_path: Path,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_order: Sequence[str],
    split_counts: Mapping[str, int],
    batch_size: int,
    device: torch.device,
    output_path: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate all checkpoints, then materialize OOD inputs and predict."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if output_path.parent.resolve(
        strict=True
    ) != candidate_manifest_path.parent.resolve(strict=True):
        raise ValueError("prediction bundle must be beside its candidate manifest")
    (
        manifest,
        manifest_sha256,
        _model_config,
        _training_config,
        loaded_candidates,
    ) = _load_and_validate_manifest(candidate_manifest_path)
    expected_output_shape = tuple(manifest["output_shape"])
    grid_contract = manifest["grid_contract"]
    if (
        expected_output_shape
        != (time_grid.physical.size, grid.num_points)
        or not np.array_equal(
            np.asarray(grid_contract["physical_times"], dtype=np.float64),
            time_grid.physical,
        )
        or grid_contract["physical_length"] != grid.physical_length
    ):
        raise ValueError("prediction grid differs from ID-gated training grid")
    manifest_provenance = manifest["provenance"]
    for key in ("config_sha256", "config_file_sha256", "experiment_code_sha256"):
        if provenance.get(key) != manifest_provenance.get(key):
            raise RuntimeError(f"{key} changed between training and OOD prediction")

    # This call is intentionally after all checkpoint validation above.
    inputs = materialize_truth_free_ood_inputs(
        protocol_config_path=protocol_config_path,
        grid=grid,
        time_grid=time_grid,
        split_order=split_order,
        split_counts=split_counts,
    )
    predictions: list[Float32Array] = []
    inference_records: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for record, cpu_model in loaded_candidates:
        model = cpu_model.to(device)
        values, seconds = library_module._predict_candidate(
            model,
            inputs.features,
            batch_size=batch_size,
            device=device,
        )
        predictions.append(values)
        records.append(record)
        inference_records.append(
            {
                "candidate_id": record["candidate_id"],
                "seconds": seconds,
                "seconds_per_sample": seconds / len(inputs.sample_ids),
            }
        )
        del model
    candidate_trajectories = np.stack(predictions, axis=1)
    candidate_count = len(records)
    expected_shape = (
        len(inputs.sample_ids),
        candidate_count,
        time_grid.physical.size,
        grid.num_points,
    )
    if candidate_trajectories.shape != expected_shape:
        raise RuntimeError("candidate predictions violate trajectory shape contract")
    model_family = str(manifest["model_family"])
    x_normalized = np.asarray(
        grid.physical_points / grid.physical_length,
        dtype=np.float64,
    )
    metadata = {
        "schema": TRUTH_FREE_PREDICTION_SCHEMA,
        "pool_kind": "single_family",
        "model_families": [model_family] * candidate_count,
        "sample_count": len(inputs.sample_ids),
        "sample_split_order": list(split_order),
        "sample_split_counts": {
            str(split): int(split_counts[split]) for split in split_order
        },
        "candidate_count": candidate_count,
        "candidate_ids": [record["candidate_id"] for record in records],
        "candidate_seeds": [record["seed"] for record in records],
        "candidate_checkpoint_epochs": [
            record["epoch"] for record in records
        ],
        "candidate_checkpoint_sha256": [
            record["checkpoint_sha256"] for record in records
        ],
        "candidate_id_eligibility": [
            record["id_eligibility"] for record in records
        ],
        "candidate_id_validation": [
            record["id_validation"] for record in records
        ],
        "trajectory_shape": [
            time_grid.physical.size,
            grid.num_points,
        ],
        "axis_order": ["sample", "candidate", "time", "space"],
        "input_channel_order": [
            "initial_state",
            "viscosity",
            "forcing",
            "x_normalized",
            "t_normalized",
        ],
        "grid_contract": {
            "num_space_points": grid.num_points,
            "physical_length": grid.physical_length,
            "physical_times": time_grid.physical.tolist(),
            "periodic_endpoint_included": False,
            "x_normalized_sha256": library_module._array_payload_record(
                "x_normalized",
                x_normalized,
            )["sha256"],
            "t_normalized_sha256": library_module._array_payload_record(
                "t_normalized",
                np.asarray(time_grid.normalized, dtype=np.float64),
            )["sha256"],
        },
        "config_sha256": str(provenance["config_sha256"]),
        "config_file_sha256": str(provenance["config_file_sha256"]),
        "code_sha256": str(provenance["experiment_code_sha256"]),
        "code_source_sha256": dict(
            provenance.get("experiment_source_sha256", {})
        ),
        "data_protocol_config_sha256": inputs.metadata[
            "protocol_config_sha256"
        ],
        "input_set_sha256": inputs.metadata["input_set_sha256"],
        "training_input_set_sha256": dict(
            manifest_provenance["input_set_sha256"]
        ),
        "candidate_library_manifest_sha256": manifest_sha256,
        "eligibility_scope": ["train", "id_validation"],
        "eligibility_inputs": sorted(library_module.ID_GATE_CHECKS),
        "ood_candidate_filtering": False,
        "candidate_replacement": False,
        "ood_truth_accessed": False,
        "inference": inference_records,
    }
    library_module._write_truth_free_ood_bundle(
        output_path,
        inputs=inputs,
        candidate_records=records,
        candidate_trajectories=candidate_trajectories,
        grid=grid,
        time_grid=time_grid,
        metadata=metadata,
    )
    loaded = load_truth_free_prediction_bundle(output_path)
    return {
        "status": "completed",
        "bundle_path": str(output_path.resolve()),
        "bundle_sha256": file_sha256(output_path),
        "candidate_trajectories_shape": list(
            loaded["candidate_trajectories"].shape
        ),
        "candidate_count": candidate_count,
        "sample_count": len(inputs.sample_ids),
        "sample_split_counts": dict(metadata["sample_split_counts"]),
        "candidate_library_manifest_sha256": manifest_sha256,
        "input_set_sha256": inputs.metadata["input_set_sha256"],
        "ood_truth_accessed": False,
    }


def load_truth_free_prediction_bundle(path: Path) -> dict[str, Any]:
    """Strictly load a natural FNO/CNO prediction bundle with no truth arrays."""

    bundle_bytes = library_module._read_regular_file_bytes(
        path,
        name="natural truth-free prediction bundle",
    )
    with np.load(io.BytesIO(bundle_bytes), allow_pickle=False) as archive:
        expected_keys = {
            "metadata_json",
            *library_module.OOD_BUNDLE_PAYLOAD_NAMES,
        }
        if set(archive.files) != expected_keys:
            raise ValueError("prediction bundle payload keys mismatch")
        if any("truth" in name.lower() for name in archive.files):
            raise ValueError("truth arrays are forbidden in prediction bundle")
        metadata_array = np.asarray(archive["metadata_json"])
        if metadata_array.shape != () or metadata_array.dtype.kind != "U":
            raise ValueError("metadata_json must be a Unicode scalar")
        metadata = library_module._strict_json_loads(
            str(metadata_array.item()),
            name="prediction bundle metadata",
        )
        payloads = {
            name: np.asarray(archive[name]).copy(order="K")
            for name in library_module.OOD_BUNDLE_PAYLOAD_NAMES
        }
    if not isinstance(metadata, dict):
        raise ValueError("prediction metadata must be a mapping")
    _require_exact_keys(metadata, _BUNDLE_METADATA_KEYS, "prediction metadata")
    if metadata["schema"] != TRUTH_FREE_PREDICTION_SCHEMA:
        raise ValueError("prediction bundle schema mismatch")
    if metadata["pool_kind"] != "single_family":
        raise ValueError("prediction bundle must contain one model family")
    sidecar, _ = library_module._read_json_mapping(
        path.with_suffix(".json"),
        name="prediction bundle sidecar",
    )
    if sidecar != metadata:
        raise RuntimeError("prediction sidecar differs from embedded metadata")
    if metadata["payload_sha256"] != library_module._payload_records(payloads):
        raise RuntimeError("prediction payload digest mismatch")
    if any(
        metadata[name] is not False
        for name in (
            "ood_candidate_filtering",
            "candidate_replacement",
            "ood_truth_accessed",
        )
    ):
        raise ValueError("prediction bundle must attest truth-free production")

    sample_count = library_module._strict_positive_integer(
        metadata["sample_count"],
        "metadata.sample_count",
    )
    candidate_count = library_module._strict_positive_integer(
        metadata["candidate_count"],
        "metadata.candidate_count",
    )
    if (
        type(metadata["trajectory_shape"]) is not list
        or len(metadata["trajectory_shape"]) != 2
    ):
        raise ValueError("metadata.trajectory_shape must have length two")
    time_count, space_count = (
        library_module._strict_positive_integer(
            value,
            f"metadata.trajectory_shape[{index}]",
        )
        for index, value in enumerate(metadata["trajectory_shape"])
    )
    if min(sample_count, candidate_count, time_count, space_count) < 1:
        raise ValueError("prediction bundle dimensions must be positive")
    expected_shapes = {
        "sample_ids": (sample_count,),
        "sample_split_labels": (sample_count,),
        "candidate_ids": (candidate_count,),
        "candidate_trajectories": (
            sample_count,
            candidate_count,
            time_count,
            space_count,
        ),
        "physical_times": (time_count,),
        "physical_length": (),
        "initial_states": (sample_count, space_count),
        "viscosities": (sample_count,),
        "forcing_trajectories": (sample_count, time_count, space_count),
        "input_descriptors_json": (sample_count,),
        "candidate_checkpoint_sha256": (candidate_count,),
        "candidate_seed": (candidate_count,),
        "candidate_checkpoint_epoch": (candidate_count,),
        "candidate_id_eligible": (candidate_count,),
    }
    for name, shape in expected_shapes.items():
        if payloads[name].shape != shape:
            raise ValueError(
                f"{name} has shape {payloads[name].shape}, expected {shape}"
            )
    for name in (
        "sample_ids",
        "sample_split_labels",
        "candidate_ids",
        "input_descriptors_json",
        "candidate_checkpoint_sha256",
    ):
        if payloads[name].dtype.kind != "U":
            raise ValueError(f"{name} must use a Unicode dtype")
    for name in (
        "candidate_trajectories",
        "initial_states",
        "viscosities",
        "forcing_trajectories",
    ):
        if payloads[name].dtype != np.float32 or not np.all(
            np.isfinite(payloads[name])
        ):
            raise ValueError(f"{name} must be finite float32")
    if (
        payloads["physical_times"].dtype != np.float64
        or payloads["physical_length"].dtype != np.float64
        or payloads["candidate_seed"].dtype != np.int64
        or payloads["candidate_checkpoint_epoch"].dtype != np.int64
        or payloads["candidate_id_eligible"].dtype != np.bool_
    ):
        raise ValueError("prediction bundle numeric dtype contract mismatch")
    if (
        not np.all(np.isfinite(payloads["physical_times"]))
        or not np.isfinite(payloads["physical_length"]).item()
        or float(payloads["physical_length"].item()) <= 0.0
        or np.any(np.diff(payloads["physical_times"]) <= 0.0)
    ):
        raise ValueError("prediction grid values must be finite and increasing")
    if not bool(np.all(payloads["candidate_id_eligible"])):
        raise library_module.CandidateEligibilityError(
            "prediction bundle contains an ineligible candidate"
        )
    sample_ids = payloads["sample_ids"].tolist()
    candidate_ids = payloads["candidate_ids"].tolist()
    if (
        len(set(sample_ids)) != sample_count
        or len(set(candidate_ids)) != candidate_count
    ):
        raise ValueError("sample and candidate IDs must be unique")
    split_order = metadata["sample_split_order"]
    split_counts = metadata["sample_split_counts"]
    if (
        not isinstance(split_order, list)
        or not split_order
        or len(set(split_order)) != len(split_order)
        or any(split not in ALLOWED_OOD_SPLITS for split in split_order)
        or not isinstance(split_counts, Mapping)
        or set(split_counts) != set(split_order)
        or any(
            type(split_counts[split]) is not int
            or split_counts[split] < 1
            for split in split_order
        )
        or sum(split_counts.values()) != sample_count
    ):
        raise ValueError("prediction split metadata contract mismatch")
    expected_split_labels = [
        split for split in split_order for _ in range(split_counts[split])
    ]
    if payloads["sample_split_labels"].tolist() != expected_split_labels:
        raise ValueError("prediction sample split order mismatch")
    for metadata_name, payload_name in (
        ("candidate_ids", "candidate_ids"),
        ("candidate_seeds", "candidate_seed"),
        ("candidate_checkpoint_epochs", "candidate_checkpoint_epoch"),
        ("candidate_checkpoint_sha256", "candidate_checkpoint_sha256"),
    ):
        if metadata[metadata_name] != payloads[payload_name].tolist():
            raise RuntimeError(f"{metadata_name} metadata/payload mismatch")
    if (
        len(metadata["model_families"]) != candidate_count
        or len(set(metadata["model_families"])) != 1
        or any(
            family not in SUPPORTED_MODEL_FAMILIES
            for family in metadata["model_families"]
        )
    ):
        raise ValueError("prediction model-family contract mismatch")
    family = metadata["model_families"][0]
    candidate_prefix = {"fno2d": "fno-", "cno1d": "cno-"}[family]
    if any(
        not candidate_id.startswith(candidate_prefix)
        for candidate_id in candidate_ids
    ):
        raise ValueError("candidate IDs disagree with the model family")
    if metadata["axis_order"] != ["sample", "candidate", "time", "space"]:
        raise ValueError("prediction axis order mismatch")
    if metadata["input_channel_order"] != [
        "initial_state",
        "viscosity",
        "forcing",
        "x_normalized",
        "t_normalized",
    ]:
        raise ValueError("prediction channel order mismatch")
    if (
        type(metadata["candidate_id_validation"]) is not list
        or len(metadata["candidate_id_validation"]) != candidate_count
    ):
        raise ValueError("candidate ID metrics count mismatch")
    if (
        type(metadata["candidate_id_eligibility"]) is not list
        or len(metadata["candidate_id_eligibility"]) != candidate_count
    ):
        raise ValueError("candidate eligibility count mismatch")
    if (
        type(metadata["inference"]) is not list
        or len(metadata["inference"]) != candidate_count
    ):
        raise ValueError("candidate inference record count mismatch")
    first_metrics = library_module._require_mapping(
        metadata["candidate_id_validation"][0],
        "first candidate ID metrics",
    )
    expected_id_count = library_module._strict_positive_integer(
        first_metrics.get("sample_count"),
        "candidate ID sample count",
    )
    for index, candidate_id in enumerate(candidate_ids):
        metrics = library_module._validate_id_metrics(
            metadata["candidate_id_validation"][index],
            candidate_id=candidate_id,
            expected_sample_count=expected_id_count,
            expected_output_shape=(time_count, space_count),
        )
        eligibility_value = library_module._require_mapping(
            metadata["candidate_id_eligibility"][index],
            f"{candidate_id} eligibility",
        )
        threshold = library_module._require_real_number(
            eligibility_value.get("catastrophe_threshold"),
            f"{candidate_id} catastrophe threshold",
        )
        if threshold <= 0.0:
            raise ValueError("candidate catastrophe threshold must be positive")
        eligibility = library_module._validate_eligibility(
            eligibility_value,
            candidate_id=candidate_id,
            id_metrics=metrics,
            expected_output_shape=(time_count, space_count),
            catastrophe_threshold=threshold,
        )
        if (
            eligibility["eligible"] is not True
            or not bool(payloads["candidate_id_eligible"][index])
        ):
            raise library_module.CandidateEligibilityError(
                f"{candidate_id} is not ID eligible"
            )
        inference = library_module._require_mapping(
            metadata["inference"][index],
            f"{candidate_id} inference record",
        )
        if inference.get("candidate_id") != candidate_id:
            raise ValueError("candidate inference order mismatch")
        seconds = library_module._require_real_number(
            inference.get("seconds"),
            f"{candidate_id} inference seconds",
        )
        seconds_per_sample = library_module._require_real_number(
            inference.get("seconds_per_sample"),
            f"{candidate_id} inference seconds per sample",
        )
        if seconds < 0.0 or seconds_per_sample < 0.0:
            raise ValueError("candidate inference timing must be nonnegative")
    grid_contract = metadata["grid_contract"]
    if (
        not isinstance(grid_contract, Mapping)
        or grid_contract.get("num_space_points") != space_count
        or grid_contract.get("physical_times")
        != payloads["physical_times"].tolist()
        or grid_contract.get("physical_length")
        != float(payloads["physical_length"].item())
        or grid_contract.get("periodic_endpoint_included") is not False
    ):
        raise ValueError("prediction grid metadata/payload mismatch")

    descriptors = tuple(
        library_module._strict_json_loads(
            value,
            name=f"input descriptor {index}",
        )
        for index, value in enumerate(
            payloads["input_descriptors_json"].tolist()
        )
    )
    if any(
        not isinstance(descriptor, Mapping)
        or set(descriptor) != _INPUT_DESCRIPTOR_KEYS
        or descriptor.get("sample_id") != sample_ids[index]
        or descriptor.get("split") != payloads["sample_split_labels"][index]
        for index, descriptor in enumerate(descriptors)
    ):
        raise ValueError("prediction descriptors disagree with sample coordinates")
    descriptor_hashes = [canonical_sha256(value) for value in descriptors]
    runtime_contract = {
        "protocol_config_sha256": metadata[
            "data_protocol_config_sha256"
        ],
        "sample_descriptor_sha256": descriptor_hashes,
        "sample_split_labels": payloads["sample_split_labels"].tolist(),
        "physical_times": payloads["physical_times"].tolist(),
        "num_space_points": space_count,
        "physical_length": float(payloads["physical_length"].item()),
    }
    if canonical_sha256(runtime_contract) != metadata["input_set_sha256"]:
        raise RuntimeError("prediction input-set digest mismatch")
    return {
        **payloads,
        "metadata": metadata,
        "input_descriptors": descriptors,
        "physical_length": float(payloads["physical_length"].item()),
    }


__all__ = [
    "ALLOWED_OOD_SPLITS",
    "CANDIDATE_LIBRARY_SCHEMA",
    "CHECKPOINT_SCHEMA",
    "CONFIRM_OOD_SPLITS",
    "PILOT_OOD_SPLITS",
    "SUPPORTED_MODEL_FAMILIES",
    "TRUTH_FREE_PREDICTION_SCHEMA",
    "load_truth_free_prediction_bundle",
    "materialize_truth_free_ood_inputs",
    "produce_truth_free_predictions",
    "train_natural_candidate_library",
]
