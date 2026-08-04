"""Protocol-bound, ID-only candidate production for fresh validation.

The module trains one eight-candidate cell at a time.  It never accepts OOD
datasets and publishes no candidate-library manifest unless all four seeds
and both frozen checkpoints per seed pass the ID-only eligibility gate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any, Mapping, Protocol

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

import opproprank.library as library_module
from opproprank.fresh_protocol import load_fresh_validation_protocol
from opproprank.models import (
    CNO1dConfig,
    FNO2dConfig,
    build_cno1d_trajectory,
    build_fno2d,
    trainable_parameter_capacity,
)
from opproprank.stationary_models import (
    StationaryCNO2dConfig,
    StationaryFNO2dConfig,
    build_stationary_cno2d,
    build_stationary_fno2d,
)
from opproprank.training import (
    canonical_sha256,
    file_sha256,
    set_global_determinism,
)


CANDIDATE_LIBRARY_SCHEMA = "fresh-validation-candidate-library-v1"
TRAINING_RUN_SCHEMA = "fresh-validation-training-run-v1"
CHECKPOINT_SCHEMA = "fresh-validation-checkpoint-v1"
SUPPORTED_PDES = ("burgers", "reaction_diffusion")
SUPPORTED_ARCHITECTURES = ("fno", "cno")
SUPPORTED_ENSEMBLES = ("e1", "e2")


class SupervisedFieldDataset(Protocol):
    features: Tensor
    targets: Tensor
    sample_ids: tuple[str, ...]
    cache_metadata: Mapping[str, Any]

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]: ...


FreshModelConfig = (
    FNO2dConfig
    | CNO1dConfig
    | StationaryFNO2dConfig
    | StationaryCNO2dConfig
)


@dataclass(frozen=True)
class FreshTrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    checkpoint_epochs: tuple[int, ...]
    scheduler: str
    maximum_id_relative_l2: float

    def __post_init__(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for value, name, allow_zero in (
            (self.learning_rate, "learning_rate", False),
            (self.weight_decay, "weight_decay", True),
            (
                self.maximum_id_relative_l2,
                "maximum_id_relative_l2",
                False,
            ),
        ):
            if not np.isfinite(value) or (
                value < 0.0 if allow_zero else value <= 0.0
            ):
                raise ValueError(f"{name} is invalid")
        if self.scheduler != "none":
            raise ValueError("fresh protocol requires scheduler='none'")
        if (
            len(self.checkpoint_epochs) != 2
            or tuple(sorted(set(self.checkpoint_epochs)))
            != self.checkpoint_epochs
            or self.checkpoint_epochs[-1] != self.epochs
            or self.checkpoint_epochs[0] < 1
        ):
            raise ValueError("checkpoint epochs must be frozen mid/final epochs")

    @classmethod
    def from_protocol(
        cls,
        protocol: Mapping[str, Any],
        *,
        pde: str,
        architecture: str,
    ) -> "FreshTrainingConfig":
        if pde not in SUPPORTED_PDES:
            raise ValueError("unsupported PDE")
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError("unsupported architecture")
        candidates = protocol["candidates"]
        optimizer = candidates["optimizer"]
        eligibility = candidates["eligibility"]
        learning_rate = float(optimizer["learning_rate"])
        pde_overrides = optimizer["learning_rate_overrides"].get(pde, {})
        if architecture in pde_overrides:
            learning_rate = float(pde_overrides[architecture])
        return cls(
            epochs=int(candidates["epochs"]),
            batch_size=int(candidates["batch_size"]),
            learning_rate=learning_rate,
            weight_decay=float(optimizer["weight_decay"]),
            checkpoint_epochs=tuple(
                int(value) for value in candidates["checkpoint_epochs"]
            ),
            scheduler=str(optimizer["scheduler"]),
            maximum_id_relative_l2=float(
                eligibility["maximum_id_relative_l2"]
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["checkpoint_epochs"] = list(self.checkpoint_epochs)
        return value


@dataclass(frozen=True)
class FreshEvaluationMetrics:
    sample_count: int
    output_shape: tuple[int, int] | None
    finite: bool
    mse: float
    relative_l2: float
    hard_constraint_max_abs: float
    inference_seconds: float
    inference_seconds_per_sample: float

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["output_shape"] = (
            list(self.output_shape)
            if self.output_shape is not None
            else None
        )
        return value


@dataclass(frozen=True)
class FreshEligibility:
    eligible: bool
    checks: Mapping[str, bool]
    maximum_id_relative_l2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "checks": dict(self.checks),
            "maximum_id_relative_l2": self.maximum_id_relative_l2,
        }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _append_json_line(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _serialize_checkpoint(payload: Mapping[str, Any]) -> bytes:
    stream = io.BytesIO()
    torch.save(dict(payload), stream)
    return stream.getvalue()


def _model_config(
    protocol: Mapping[str, Any],
    *,
    pde: str,
    architecture: str,
) -> FreshModelConfig:
    raw = protocol["candidates"]["model_contracts"][pde][architecture]
    if pde == "burgers" and architecture == "fno":
        return FNO2dConfig(
            input_channels=raw["input_channels"],
            width=raw["width"],
            modes_time=raw["modes_time"],
            modes_space=raw["modes_space"],
            num_layers=raw["num_layers"],
            projection_width=raw["projection_width"],
            enforce_initial_condition=raw["enforce_initial_condition"],
        )
    if pde == "burgers" and architecture == "cno":
        return CNO1dConfig(
            input_channels=raw["input_channels"],
            spatial_size=raw["native_spatial_size"],
            layer_count=raw["layer_count"],
            residual_blocks=raw["residual_blocks"],
            neck_blocks=raw["neck_blocks"],
            channel_multiplier=raw["channel_multiplier"],
            padding_mode=raw["padding_mode"],
            use_batch_norm=raw["use_batch_norm"],
            enforce_initial_condition=raw["enforce_initial_condition"],
        )
    if pde == "reaction_diffusion" and architecture == "fno":
        return StationaryFNO2dConfig(
            input_channels=raw["input_channels"],
            width=raw["width"],
            modes_x=raw["modes_x"],
            modes_y=raw["modes_y"],
            num_layers=raw["num_layers"],
            projection_width=raw["projection_width"],
            enforce_zero_boundary=raw["enforce_zero_boundary"],
        )
    if pde == "reaction_diffusion" and architecture == "cno":
        return StationaryCNO2dConfig(
            input_channels=raw["input_channels"],
            native_interior_size=raw["native_interior_size"],
            layer_count=raw["layer_count"],
            residual_blocks=raw["residual_blocks"],
            neck_blocks=raw["neck_blocks"],
            channel_multiplier=raw["channel_multiplier"],
            padding_mode=raw["padding_mode"],
            use_batch_norm=raw["use_batch_norm"],
            enforce_zero_boundary=raw["enforce_zero_boundary"],
        )
    raise ValueError("unsupported PDE/architecture cell")


def _build_model(
    *,
    pde: str,
    architecture: str,
    config: FreshModelConfig,
) -> nn.Module:
    if (
        pde == "burgers"
        and architecture == "fno"
        and isinstance(config, FNO2dConfig)
    ):
        return build_fno2d(config)
    if (
        pde == "burgers"
        and architecture == "cno"
        and isinstance(config, CNO1dConfig)
    ):
        return build_cno1d_trajectory(config)
    if (
        pde == "reaction_diffusion"
        and architecture == "fno"
        and isinstance(config, StationaryFNO2dConfig)
    ):
        return build_stationary_fno2d(config)
    if (
        pde == "reaction_diffusion"
        and architecture == "cno"
        and isinstance(config, StationaryCNO2dConfig)
    ):
        return build_stationary_cno2d(config)
    raise TypeError("model config does not match its cell")


def build_fresh_model(
    protocol: Mapping[str, Any],
    *,
    pde: str,
    architecture: str,
) -> nn.Module:
    """Build one frozen architecture from a validated protocol mapping."""

    return _build_model(
        pde=pde,
        architecture=architecture,
        config=_model_config(protocol, pde=pde, architecture=architecture),
    )


def _cell(
    protocol: Mapping[str, Any],
    *,
    pde: str,
    architecture: str,
    ensemble: str,
) -> Mapping[str, Any]:
    matches = [
        value
        for value in protocol["candidates"]["cells"]
        if value["pde"] == pde
        and value["architecture"] == architecture
        and value["ensemble"] == ensemble
    ]
    if len(matches) != 1:
        raise ValueError("protocol must contain exactly one requested cell")
    return matches[0]


def _validate_dataset(
    dataset: SupervisedFieldDataset,
    *,
    split: str,
    pde: str,
    expected_count: int,
    expected_record: Mapping[str, Any] | None = None,
) -> None:
    observed_split = dataset.cache_metadata.get("split")
    if observed_split != split:
        raise ValueError(f"dataset must be the {split} split")
    if len(dataset) != expected_count:
        raise ValueError(f"{split} sample count differs from protocol")
    if dataset.features.ndim != 4 or dataset.targets.ndim != 3:
        raise ValueError("fresh candidate tensors have invalid rank")
    if dataset.features.shape[:-1] != dataset.targets.shape:
        raise ValueError("feature and target grids differ")
    expected_channels = 5 if pde == "burgers" else 6
    if dataset.features.shape[-1] != expected_channels:
        raise ValueError("feature channel count differs from protocol")
    if not bool(torch.isfinite(dataset.features).all().item()):
        raise ValueError("dataset features are non-finite")
    if not bool(torch.isfinite(dataset.targets).all().item()):
        raise ValueError("dataset targets are non-finite")
    if (
        len(dataset.sample_ids) != expected_count
        or len(set(dataset.sample_ids)) != expected_count
    ):
        raise ValueError(f"{split} sample IDs are not unique and complete")
    descriptors = dataset.cache_metadata.get("input_descriptors")
    if (
        not isinstance(descriptors, list)
        or len(descriptors) != expected_count
        or [value.get("sample_id") for value in descriptors]
        != list(dataset.sample_ids)
        or any(value.get("split") != split for value in descriptors)
    ):
        raise ValueError(f"{split} descriptor provenance mismatch")
    if expected_record is not None:
        observed_input_set = (
            dataset.cache_metadata.get("input_set_sha256")
            if pde == "burgers"
            else dataset.cache_metadata.get("identity", {}).get(
                "input_set_sha256"
            )
        )
        if (
            expected_record.get("count") != expected_count
            or expected_record.get("sample_ids") != list(dataset.sample_ids)
            or expected_record.get("input_set_sha256") != observed_input_set
            or dataset.cache_metadata.get("generation_authorization")
            != expected_record.get("generation_authorization")
        ):
            raise ValueError(f"{split} cache authorization mismatch")


def _hard_constraint_error(
    predictions: Tensor,
    features: Tensor,
    *,
    pde: str,
) -> Tensor:
    if pde == "burgers":
        return torch.amax(
            torch.abs(predictions[:, 0, :] - features[:, 0, :, 0])
        )
    boundary = torch.cat(
        (
            predictions[:, 0, :].reshape(-1),
            predictions[:, -1, :].reshape(-1),
            predictions[:, :, 0].reshape(-1),
            predictions[:, :, -1].reshape(-1),
        )
    )
    return torch.amax(torch.abs(boundary))


def evaluate_fresh_model(
    model: nn.Module,
    dataset: Dataset[tuple[Tensor, Tensor]],
    *,
    pde: str,
    batch_size: int,
    device: torch.device,
) -> FreshEvaluationMetrics:
    """Evaluate ID error and the architecture's exact hard constraint."""

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    squared_error = 0.0
    squared_truth = 0.0
    element_count = 0
    sample_count = 0
    finite = True
    output_shape: tuple[int, int] | None = None
    hard_constraint_max_abs = 0.0
    inference_seconds = 0.0
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            _synchronize(device)
            started = time.perf_counter()
            predictions = model(features)
            _synchronize(device)
            inference_seconds += time.perf_counter() - started
            observed_shape = (
                tuple(int(value) for value in predictions.shape[-2:])
                if predictions.ndim == 3
                else None
            )
            if output_shape is None:
                output_shape = observed_shape
            elif output_shape != observed_shape:
                output_shape = None
            if predictions.shape != targets.shape:
                finite = False
                continue
            batch_finite = bool(torch.isfinite(predictions).all().item())
            finite = finite and batch_finite
            if not batch_finite:
                continue
            error = predictions - targets
            squared_error += float(torch.sum(error.square()).item())
            squared_truth += float(torch.sum(targets.square()).item())
            element_count += int(error.numel())
            sample_count += int(predictions.shape[0])
            hard_constraint_max_abs = max(
                hard_constraint_max_abs,
                float(
                    _hard_constraint_error(
                        predictions,
                        features,
                        pde=pde,
                    ).item()
                ),
            )
    if not finite or element_count == 0:
        mse = relative_l2 = float("inf")
        hard_constraint_max_abs = float("inf")
    else:
        mse = squared_error / element_count
        relative_l2 = np.sqrt(
            squared_error / max(squared_truth, np.finfo(float).tiny)
        )
    return FreshEvaluationMetrics(
        sample_count=sample_count,
        output_shape=output_shape,
        finite=finite,
        mse=float(mse),
        relative_l2=float(relative_l2),
        hard_constraint_max_abs=float(hard_constraint_max_abs),
        inference_seconds=float(inference_seconds),
        inference_seconds_per_sample=float(
            inference_seconds / max(sample_count, 1)
        ),
    )


def assess_fresh_eligibility(
    metrics: FreshEvaluationMetrics,
    *,
    expected_count: int,
    expected_output_shape: tuple[int, int],
    maximum_id_relative_l2: float,
) -> FreshEligibility:
    checks = {
        "finite": bool(metrics.finite),
        "sample_count": metrics.sample_count == expected_count,
        "grid_shape": metrics.output_shape == expected_output_shape,
        "maximum_id_relative_l2": bool(
            np.isfinite(metrics.relative_l2)
            and metrics.relative_l2 <= maximum_id_relative_l2
        ),
        "hard_constraint_exact": metrics.hard_constraint_max_abs == 0.0,
    }
    return FreshEligibility(
        eligible=all(checks.values()),
        checks=checks,
        maximum_id_relative_l2=maximum_id_relative_l2,
    )


def _candidate_id(
    *,
    pde: str,
    architecture: str,
    ensemble: str,
    seed: int,
    epoch: int,
) -> str:
    return (
        f"{pde}-{architecture}-{ensemble}-seed-{seed}-epoch-{epoch:04d}"
    )


def _train_one_run(
    *,
    train_dataset: SupervisedFieldDataset,
    id_dataset: SupervisedFieldDataset,
    pde: str,
    architecture: str,
    ensemble: str,
    seed: int,
    model_config: FreshModelConfig,
    training_config: FreshTrainingConfig,
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    artifact_directory.mkdir(parents=True, exist_ok=False)
    checkpoints_directory = artifact_directory / "checkpoints"
    checkpoints_directory.mkdir(exist_ok=False)
    epoch_ledger_path = artifact_directory / "epoch_metrics.jsonl"
    failure_path = artifact_directory / "failure.json"
    active_epoch = 0
    started = time.perf_counter()
    try:
        deterministic = set_global_determinism(seed)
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
        model = _build_model(
            pde=pde,
            architecture=architecture,
            config=model_config,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        loss_function = nn.MSELoss()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        checkpoints: list[dict[str, Any]] = []
        epoch_records: list[dict[str, Any]] = []
        expected_shape = tuple(int(value) for value in id_dataset.targets.shape[-2:])
        for epoch in range(1, training_config.epochs + 1):
            active_epoch = epoch
            epoch_started = time.perf_counter()
            model.train()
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
                    torch.sum(
                        (predictions.detach() - targets).square()
                    ).item()
                )
                element_count += int(predictions.numel())
            train_mse = squared_error / element_count
            if not np.isfinite(train_mse):
                raise FloatingPointError("non-finite epoch training MSE")
            checkpoint = epoch in training_config.checkpoint_epochs
            id_metrics = (
                evaluate_fresh_model(
                    model,
                    id_dataset,
                    pde=pde,
                    batch_size=training_config.batch_size,
                    device=device,
                )
                if checkpoint
                else None
            )
            eligibility = (
                assess_fresh_eligibility(
                    id_metrics,
                    expected_count=len(id_dataset),
                    expected_output_shape=expected_shape,
                    maximum_id_relative_l2=(
                        training_config.maximum_id_relative_l2
                    ),
                )
                if id_metrics is not None
                else None
            )
            record = {
                "epoch": epoch,
                "train_mse": train_mse,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "checkpoint": checkpoint,
                "id_validation": (
                    id_metrics.to_dict() if id_metrics is not None else None
                ),
                "id_eligibility": (
                    eligibility.to_dict()
                    if eligibility is not None
                    else None
                ),
                "wall_seconds": time.perf_counter() - epoch_started,
            }
            _append_json_line(epoch_ledger_path, record)
            epoch_records.append(record)
            if not checkpoint:
                continue
            if eligibility is None or eligibility.eligible is not True:
                raise library_module.CandidateEligibilityError(
                    f"ID gate failed at seed {seed}, epoch {epoch}"
                )
            checkpoint_path = checkpoints_directory / f"epoch_{epoch:04d}.pt"
            payload = {
                "schema": CHECKPOINT_SCHEMA,
                "pde": pde,
                "architecture": architecture,
                "ensemble": ensemble,
                "seed": seed,
                "epoch": epoch,
                "model_config": model_config.to_dict(),
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "id_validation": id_metrics.to_dict(),
                "id_eligibility": eligibility.to_dict(),
                "provenance": dict(provenance),
            }
            library_module._publish_new_bytes(
                checkpoint_path,
                _serialize_checkpoint(payload),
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
        summary = {
            "schema": TRAINING_RUN_SCHEMA,
            "status": "completed",
            "pde": pde,
            "architecture": architecture,
            "ensemble": ensemble,
            "seed": seed,
            "data_splits_used": ["train", "id_validation"],
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
            "determinism": deterministic,
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "parameter_capacity": trainable_parameter_capacity(model),
            "epochs": epoch_records,
            "checkpoints": checkpoints,
            "checkpoint_count": len(checkpoints),
            "all_checkpoints_eligible": (
                len(checkpoints) == 2
                and all(
                    value["id_eligibility"]["eligible"]
                    for value in checkpoints
                )
            ),
            "training_wall_seconds": time.perf_counter() - started,
            "peak_cuda_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "provenance": dict(provenance),
        }
        if summary["all_checkpoints_eligible"] is not True:
            raise RuntimeError("training run did not produce two eligible checkpoints")
        metrics_path = artifact_directory / "metrics.json"
        library_module._exclusive_json_write(metrics_path, summary)
        return {
            **summary,
            "metrics_path": str(metrics_path.resolve()),
        }
    except BaseException as error:
        failure = {
            "schema": "fresh-validation-training-run-failure-v1",
            "status": "failed",
            "pde": pde,
            "architecture": architecture,
            "ensemble": ensemble,
            "seed": seed,
            "active_epoch": active_epoch,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "replacement_attempted": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(failure_path, failure)
        raise


def load_fresh_checkpoint(
    checkpoint_path: Path,
    *,
    expected_sha256: str,
    expected_pde: str,
    expected_architecture: str,
    expected_ensemble: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Hash-check and strictly load one fresh candidate checkpoint."""

    payload, observed_sha256 = library_module._load_checkpoint_bytes(
        checkpoint_path,
        candidate_id=checkpoint_path.stem,
        expected_sha256=expected_sha256,
    )
    if observed_sha256 != expected_sha256:
        raise RuntimeError("checkpoint digest changed during read")
    required = {
        "schema",
        "pde",
        "architecture",
        "ensemble",
        "seed",
        "epoch",
        "model_config",
        "model_state_dict",
        "id_validation",
        "id_eligibility",
        "provenance",
    }
    if set(payload) != required:
        raise RuntimeError("fresh checkpoint keys mismatch")
    if (
        payload["schema"] != CHECKPOINT_SCHEMA
        or payload["pde"] != expected_pde
        or payload["architecture"] != expected_architecture
        or (
            expected_ensemble is not None
            and payload["ensemble"] != expected_ensemble
        )
        or payload["id_eligibility"].get("eligible") is not True
    ):
        raise RuntimeError("fresh checkpoint contract mismatch")
    raw_config = payload["model_config"]
    if expected_pde == "burgers" and expected_architecture == "fno":
        config: FreshModelConfig = FNO2dConfig.from_mapping(raw_config)
    elif expected_pde == "burgers" and expected_architecture == "cno":
        config = CNO1dConfig.from_mapping(raw_config)
    elif expected_pde == "reaction_diffusion" and expected_architecture == "fno":
        config = StationaryFNO2dConfig.from_mapping(raw_config)
    elif expected_pde == "reaction_diffusion" and expected_architecture == "cno":
        config = StationaryCNO2dConfig.from_mapping(raw_config)
    else:
        raise ValueError("unsupported checkpoint PDE/architecture")
    if config.to_dict() != raw_config:
        raise RuntimeError("checkpoint model config does not round-trip")
    model = _build_model(
        pde=expected_pde,
        architecture=expected_architecture,
        config=config,
    )
    state_dict = payload["model_state_dict"]
    if not isinstance(state_dict, Mapping):
        raise RuntimeError("checkpoint state_dict must be a mapping")
    model.load_state_dict(state_dict, strict=True)
    return model, dict(payload)


def train_fresh_candidate_cell(
    *,
    protocol_config_path: Path,
    train_dataset: SupervisedFieldDataset,
    id_dataset: SupervisedFieldDataset,
    pde: str,
    architecture: str,
    ensemble: str,
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> Path:
    """Train and freeze exactly eight candidates for one protocol cell."""

    protocol = load_fresh_validation_protocol(protocol_config_path)
    if pde not in SUPPORTED_PDES:
        raise ValueError("unsupported PDE")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError("unsupported architecture")
    if ensemble not in SUPPORTED_ENSEMBLES:
        raise ValueError("unsupported ensemble")
    if provenance.get("fresh_ood_truth_accessed") is not False:
        raise ValueError("provenance must attest zero fresh OOD truth access")
    if provenance.get("fresh_ood_inputs_used_for_training") is not False:
        raise ValueError("provenance must attest zero fresh OOD input use")
    if provenance.get("allowed_supervised_splits") != [
        "train",
        "id_validation",
    ]:
        raise ValueError("supervised split allowlist mismatch")
    expected_train = int(protocol["candidates"]["train_sample_count"])
    expected_id = int(protocol["candidates"]["id_validation_sample_count"])
    supervised_data = provenance.get("supervised_data")
    if (
        not isinstance(supervised_data, Mapping)
        or supervised_data.get("fresh_ood_inputs_used_for_training") is not False
        or supervised_data.get("fresh_ood_truth_accessed") is not False
    ):
        raise ValueError("authenticated supervised-data provenance is missing")
    try:
        expected_records = supervised_data["pdes"][pde]
    except (KeyError, TypeError) as error:
        raise ValueError("supervised-data PDE record is missing") from error
    _validate_dataset(
        train_dataset,
        split="train",
        pde=pde,
        expected_count=expected_train,
        expected_record=expected_records["train"],
    )
    _validate_dataset(
        id_dataset,
        split="id_validation",
        pde=pde,
        expected_count=expected_id,
        expected_record=expected_records["id_validation"],
    )
    if set(train_dataset.sample_ids) & set(id_dataset.sample_ids):
        raise ValueError("train and ID sample IDs overlap")
    if train_dataset.targets.shape[1:] != id_dataset.targets.shape[1:]:
        raise ValueError("train and ID grids differ")
    cell = _cell(
        protocol,
        pde=pde,
        architecture=architecture,
        ensemble=ensemble,
    )
    seeds = tuple(int(value) for value in cell["seeds"])
    if len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError("cell must contain four unique seeds")
    model_config = _model_config(
        protocol,
        pde=pde,
        architecture=architecture,
    )
    training_config = FreshTrainingConfig.from_protocol(
        protocol,
        pde=pde,
        architecture=architecture,
    )
    artifact_directory = library_module._ensure_real_directory(
        artifact_directory,
        create=True,
    )
    manifest_path = artifact_directory / "candidate_library_manifest.json"
    failure_path = artifact_directory / "candidate_library_failure.json"
    runs_directory = artifact_directory / "runs"
    for path in (manifest_path, failure_path, runs_directory):
        if library_module._path_lexists(path):
            raise FileExistsError(path)
    runs_directory.mkdir(exist_ok=False)
    completed_runs: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    active_seed: int | None = None
    try:
        for run_index, seed in enumerate(seeds):
            active_seed = seed
            run_provenance = {
                **dict(provenance),
                "candidate_library_schema": CANDIDATE_LIBRARY_SCHEMA,
                "pde": pde,
                "architecture": architecture,
                "ensemble": ensemble,
                "training_run_index": run_index,
                "library_seed_order": list(seeds),
                "candidate_checkpoint_epochs": list(
                    training_config.checkpoint_epochs
                ),
                "fresh_ood_inputs_used_for_training": False,
                "fresh_ood_truth_accessed": False,
            }
            run_directory = runs_directory / f"seed_{seed}"
            summary = _train_one_run(
                train_dataset=train_dataset,
                id_dataset=id_dataset,
                pde=pde,
                architecture=architecture,
                ensemble=ensemble,
                seed=seed,
                model_config=model_config,
                training_config=training_config,
                device=device,
                artifact_directory=run_directory,
                provenance=run_provenance,
            )
            if (
                summary["status"] != "completed"
                or summary["checkpoint_count"] != 2
                or summary["all_checkpoints_eligible"] is not True
            ):
                raise RuntimeError("completed run violates checkpoint contract")
            for checkpoint in summary["checkpoints"]:
                epoch = int(checkpoint["epoch"])
                checkpoint_path = Path(checkpoint["path"])
                loaded, payload = load_fresh_checkpoint(
                    checkpoint_path,
                    expected_sha256=checkpoint["sha256"],
                    expected_pde=pde,
                    expected_architecture=architecture,
                    expected_ensemble=ensemble,
                )
                if (
                    payload["seed"] != seed
                    or payload["epoch"] != epoch
                    or payload["provenance"] != run_provenance
                    or trainable_parameter_capacity(loaded)
                    != summary["parameter_capacity"]
                ):
                    raise RuntimeError("checkpoint replay evidence mismatch")
                candidates.append(
                    {
                        "candidate_id": _candidate_id(
                            pde=pde,
                            architecture=architecture,
                            ensemble=ensemble,
                            seed=seed,
                            epoch=epoch,
                        ),
                        "training_run_index": run_index,
                        "seed": seed,
                        "epoch": epoch,
                        "checkpoint_path": str(checkpoint_path.resolve()),
                        "checkpoint_sha256": checkpoint["sha256"],
                        "checkpoint_provenance_sha256": canonical_sha256(
                            run_provenance
                        ),
                        "id_validation": checkpoint["id_validation"],
                        "id_eligibility": checkpoint["id_eligibility"],
                    }
                )
            completed_runs.append(
                {
                    "training_run_index": run_index,
                    "seed": seed,
                    "artifact_directory": str(run_directory.resolve()),
                    "metrics_path": summary["metrics_path"],
                    "metrics_sha256": file_sha256(
                        Path(summary["metrics_path"])
                    ),
                    "checkpoint_count": summary["checkpoint_count"],
                    "all_checkpoints_eligible": True,
                    "training_wall_seconds": summary[
                        "training_wall_seconds"
                    ],
                    "peak_cuda_memory_bytes": summary[
                        "peak_cuda_memory_bytes"
                    ],
                    "parameter_capacity": summary["parameter_capacity"],
                    "provenance": run_provenance,
                }
            )
        if len(candidates) != 8 or len(
            {value["candidate_id"] for value in candidates}
        ) != 8:
            raise RuntimeError("cell did not produce exactly eight candidates")
        expected_capacity = trainable_parameter_capacity(
            _build_model(
                pde=pde,
                architecture=architecture,
                config=model_config,
            )
        )
        if any(
            value["parameter_capacity"] != expected_capacity
            for value in completed_runs
        ):
            raise RuntimeError("training-run capacity changed")
        manifest = {
            "schema": CANDIDATE_LIBRARY_SCHEMA,
            "status": "frozen",
            "cell_id": f"{pde}:{architecture}:{ensemble}",
            "pde": pde,
            "architecture": architecture,
            "ensemble": ensemble,
            "candidate_count": 8,
            "candidate_axis_order": [
                "frozen seed order",
                "mid/final checkpoint order",
            ],
            "seeds": list(seeds),
            "checkpoint_epochs": list(training_config.checkpoint_epochs),
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "parameter_capacity": expected_capacity,
            "train_sample_count": len(train_dataset),
            "id_validation_sample_count": len(id_dataset),
            "output_shape": list(id_dataset.targets.shape[-2:]),
            "eligibility_contract": {
                "data_splits": ["train", "id_validation"],
                "maximum_id_relative_l2": (
                    training_config.maximum_id_relative_l2
                ),
                "hard_constraint_exact": True,
                "all_candidates_must_pass": True,
                "replacement_allowed": False,
            },
            "candidates": candidates,
            "training_runs": completed_runs,
            "provenance": dict(provenance),
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(manifest_path, manifest)
        return manifest_path
    except BaseException as error:
        failure = {
            "schema": "fresh-validation-candidate-library-failure-v1",
            "status": "failed",
            "cell_id": f"{pde}:{architecture}:{ensemble}",
            "active_seed": active_seed,
            "completed_training_runs": completed_runs,
            "observed_candidates": candidates,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "replacement_attempted": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(failure_path, failure)
        raise


__all__ = [
    "CANDIDATE_LIBRARY_SCHEMA",
    "CHECKPOINT_SCHEMA",
    "FreshEligibility",
    "FreshEvaluationMetrics",
    "FreshTrainingConfig",
    "assess_fresh_eligibility",
    "build_fresh_model",
    "evaluate_fresh_model",
    "load_fresh_checkpoint",
    "train_fresh_candidate_cell",
]
