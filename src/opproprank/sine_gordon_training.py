"""Deterministic, GPU-resident training for sine--Gordon FNO/CNO candidates."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.models import (
    CNO1dConfig,
    FNO2dConfig,
    build_cno1d_trajectory,
    build_fno2d,
    retarget_cno1d_trajectory,
    trainable_parameter_capacity,
)
from opproprank.sine_gordon_data import (
    SineGordonInputArrays,
    SineGordonTruthArrays,
    make_sine_gordon_features,
    materialize_sine_gordon_inputs,
)
from opproprank.sine_gordon import solve_sine_gordon_truth_batched
from opproprank.training import set_global_determinism


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_dict_sha256(state_dict: Mapping[str, Tensor]) -> str:
    """Hash tensor names, dtypes, shapes, and canonical contiguous bytes."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        metadata = json.dumps(
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _validate_training_data_boundary(
    train_arrays: SineGordonTruthArrays,
    id_arrays: SineGordonTruthArrays,
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> dict[str, Any]:
    """Fail closed unless supervised training uses disjoint ID-only splits."""

    contracts = (
        ("train", train_arrays, "train"),
        ("id_validation", id_arrays, "id_validation"),
    )
    for label, arrays, expected_split in contracts:
        descriptor_ids = tuple(record.sample_id for record in arrays.descriptors)
        descriptor_hashes = tuple(
            record.semantic_sha256 for record in arrays.descriptors
        )
        if descriptor_ids != arrays.sample_ids:
            raise ValueError(f"{label} descriptor/sample IDs are inconsistent")
        if descriptor_hashes != arrays.semantic_sha256:
            raise ValueError(f"{label} descriptor semantic hashes are inconsistent")
        if any(record.split != expected_split for record in arrays.descriptors):
            raise ValueError(
                f"{label} data must contain only split={expected_split!r}"
            )
        if any(record.stratum != "id" for record in arrays.descriptors):
            raise ValueError(f"{label} data must contain only the ID stratum")
        if len(set(arrays.sample_ids)) != len(arrays.sample_ids):
            raise ValueError(f"{label} sample IDs must be unique")
        if len(set(arrays.semantic_sha256)) != len(arrays.semantic_sha256):
            raise ValueError(f"{label} semantic inputs must be unique")
    sample_overlap = set(train_arrays.sample_ids) & set(id_arrays.sample_ids)
    semantic_overlap = set(train_arrays.semantic_sha256) & set(
        id_arrays.semantic_sha256
    )
    if sample_overlap or semantic_overlap:
        raise ValueError("training and ID-validation inputs must be disjoint")
    payload_hashes: dict[str, dict[str, str]] = {}
    for label, arrays, _ in contracts:
        expected = materialize_sine_gordon_inputs(
            arrays.descriptors,
            grid=grid,
            time_grid=time_grid,
        )
        observed_inputs = {
            "initial_displacement": arrays.initial_displacement,
            "initial_velocity": arrays.initial_velocity,
            "wave_speed": arrays.wave_speed,
            "forcing": arrays.forcing,
        }
        expected_inputs = {
            "initial_displacement": expected.initial_displacement,
            "initial_velocity": expected.initial_velocity,
            "wave_speed": expected.wave_speed,
            "forcing": expected.forcing,
        }
        for field in expected_inputs:
            if not np.array_equal(observed_inputs[field], expected_inputs[field]):
                raise ValueError(
                    f"{label} numerical field {field!r} is not bound to its descriptors"
                )
        expected_truth = solve_sine_gordon_truth_batched(
            expected.initial_displacement,
            expected.initial_velocity,
            wave_speeds=expected.wave_speed,
            forcing_trajectories=expected.forcing,
            time_grid=time_grid,
            grid=grid,
        )
        if not np.array_equal(arrays.trajectory, expected_truth):
            raise ValueError(
                f"{label} trajectory is not the solver truth bound to its descriptors"
            )
        payload_hashes[label] = {
            "input_sha256": _array_group_sha256(expected_inputs),
            "truth_sha256": _array_group_sha256({"trajectory": expected_truth}),
        }
    return {
        "passed": True,
        "train_split": "train",
        "id_validation_split": "id_validation",
        "allowed_strata": ["id"],
        "sample_id_overlap_count": 0,
        "semantic_hash_overlap_count": 0,
        "descriptor_input_truth_binding": "exact",
        "payload_sha256": payload_hashes,
    }


def _array_group_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name])
        metadata = json.dumps(
            {
                "name": name,
                "dtype": values.dtype.str,
                "shape": list(values.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class SineGordonTrainingConfig:
    architecture: str
    seed: int
    epochs: int = 40
    checkpoint_epochs: tuple[int, ...] = (20, 40)
    batch_size: int = 32
    learning_rate: float = 2.0e-3
    weight_decay: float = 1.0e-4
    evaluation_batch_size: int = 64

    def __post_init__(self) -> None:
        if self.architecture not in {"fno", "cno"}:
            raise ValueError("architecture must be 'fno' or 'cno'")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.epochs < 1 or self.batch_size < 1 or self.evaluation_batch_size < 1:
            raise ValueError("epoch and batch counts must be positive")
        if not self.checkpoint_epochs:
            raise ValueError("checkpoint_epochs must be nonempty")
        if any(epoch < 1 or epoch > self.epochs for epoch in self.checkpoint_epochs):
            raise ValueError("checkpoint epochs must lie within the training run")
        if tuple(sorted(set(self.checkpoint_epochs))) != self.checkpoint_epochs:
            raise ValueError("checkpoint_epochs must be strictly increasing")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("optimizer parameters are invalid")


@dataclass(frozen=True)
class SineGordonEvaluationMetrics:
    sample_count: int
    finite: bool
    mse: float
    relative_phase_l2: float
    terminal_relative_phase_l2: float
    exact_initial_condition: bool
    inference_seconds: float


def build_sine_gordon_model(
    architecture: str,
    *,
    spatial_size: int,
    fno_overrides: Mapping[str, Any] | None = None,
    cno_overrides: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Build the capacity-matched two-component trajectory model."""

    if architecture == "fno":
        values: dict[str, Any] = {
            "input_channels": 6,
            "width": 24,
            "modes_time": 6,
            "modes_space": 12,
            "num_layers": 4,
            "projection_width": 48,
            "output_channels": 2,
            "initial_condition_channels": (0, 1),
            "enforce_initial_condition": True,
        }
        values.update(dict(fno_overrides or {}))
        return build_fno2d(FNO2dConfig(**values))
    if architecture == "cno":
        values = {
            "input_channels": 6,
            "spatial_size": spatial_size,
            "layer_count": 3,
            "residual_blocks": 2,
            "neck_blocks": 3,
            "channel_multiplier": 37,
            "output_channels": 2,
            "initial_condition_channels": (0, 1),
            "padding_mode": "circular",
            "use_batch_norm": False,
            "enforce_initial_condition": True,
        }
        values.update(dict(cno_overrides or {}))
        return build_cno1d_trajectory(CNO1dConfig(**values))
    raise ValueError("architecture must be 'fno' or 'cno'")


def sine_gordon_capacity_contract(*, spatial_size: int = 48) -> dict[str, Any]:
    fno = build_sine_gordon_model("fno", spatial_size=spatial_size)
    cno = build_sine_gordon_model("cno", spatial_size=spatial_size)
    fno_capacity = trainable_parameter_capacity(fno)
    cno_capacity = trainable_parameter_capacity(cno)
    relative_gap = abs(
        cno_capacity["real_scalar_dof"] - fno_capacity["real_scalar_dof"]
    ) / fno_capacity["real_scalar_dof"]
    return {
        "fno": fno_capacity,
        "cno": cno_capacity,
        "relative_real_scalar_dof_gap": relative_gap,
        "maximum_allowed_relative_gap": 0.02,
        "passed": bool(relative_gap <= 0.02),
    }


def _evaluate(
    model: nn.Module,
    features: Tensor,
    targets: Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> SineGordonEvaluationMetrics:
    model.eval()
    squared_error = 0.0
    squared_truth = 0.0
    terminal_squared_error = 0.0
    terminal_squared_truth = 0.0
    finite = True
    exact_initial = True
    elapsed = 0.0
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch_features = features[start : start + batch_size]
            batch_targets = targets[start : start + batch_size]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            began = time.perf_counter()
            predictions = model(batch_features)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - began
            batch_finite = bool(torch.isfinite(predictions).all().item())
            finite = finite and batch_finite
            if not batch_finite or predictions.shape != batch_targets.shape:
                continue
            exact_initial = exact_initial and bool(
                torch.equal(predictions[:, 0], batch_targets[:, 0])
            )
            error = predictions - batch_targets
            squared_error += float(torch.sum(error.double().square()).item())
            squared_truth += float(torch.sum(batch_targets.double().square()).item())
            terminal_squared_error += float(
                torch.sum(error[:, -1].double().square()).item()
            )
            terminal_squared_truth += float(
                torch.sum(batch_targets[:, -1].double().square()).item()
            )
    tiny = np.finfo(float).tiny
    element_count = int(targets.numel())
    if not finite or squared_truth <= tiny:
        mse = relative = terminal_relative = float("inf")
    else:
        mse = squared_error / element_count
        relative = float(np.sqrt(squared_error / squared_truth))
        terminal_relative = float(
            np.sqrt(terminal_squared_error / max(terminal_squared_truth, tiny))
        )
    return SineGordonEvaluationMetrics(
        sample_count=int(features.shape[0]),
        finite=finite,
        mse=float(mse),
        relative_phase_l2=relative,
        terminal_relative_phase_l2=terminal_relative,
        exact_initial_condition=exact_initial,
        inference_seconds=elapsed,
    )


def train_sine_gordon_seed(
    train_arrays: SineGordonTruthArrays,
    id_arrays: SineGordonTruthArrays,
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    config: SineGordonTrainingConfig,
    artifact_directory: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train one seed once and persist both frozen epoch checkpoints."""

    data_boundary = _validate_training_data_boundary(
        train_arrays,
        id_arrays,
        grid=grid,
        time_grid=time_grid,
    )
    artifact_directory = Path(artifact_directory)
    artifact_directory.mkdir(parents=True, exist_ok=False)
    determinism = set_global_determinism(config.seed)
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if resolved_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(resolved_device)
    model = build_sine_gordon_model(
        config.architecture,
        spatial_size=grid.num_points,
    ).to(resolved_device)
    train_features = torch.from_numpy(
        make_sine_gordon_features(train_arrays, grid=grid, time_grid=time_grid)
    ).to(resolved_device)
    train_targets = torch.from_numpy(
        np.asarray(train_arrays.trajectory, dtype=np.float32)
    ).to(resolved_device)
    id_features = torch.from_numpy(
        make_sine_gordon_features(id_arrays, grid=grid, time_grid=time_grid)
    ).to(resolved_device)
    id_targets = torch.from_numpy(
        np.asarray(id_arrays.trajectory, dtype=np.float32)
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict[str, float | int]] = []
    checkpoints: list[dict[str, Any]] = []
    training_started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(config.seed * 1_000_003 + epoch)
        permutation = torch.randperm(
            train_features.shape[0],
            generator=generator,
        ).to(resolved_device)
        squared_loss_device = torch.zeros((), device=resolved_device)
        element_count = 0
        epoch_started = time.perf_counter()
        for start in range(0, permutation.numel(), config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch_features = train_features.index_select(0, indices)
            batch_targets = train_targets.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_features)
            loss = torch.mean((predictions - batch_targets).square())
            loss.backward()
            optimizer.step()
            batch_elements = int(batch_targets.numel())
            squared_loss_device += loss.detach() * batch_elements
            element_count += batch_elements
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)
        squared_loss = float(squared_loss_device.item())
        if not np.isfinite(squared_loss):
            raise FloatingPointError(
                f"non-finite sine-Gordon training loss at epoch {epoch}"
            )
        history.append(
            {
                "epoch": epoch,
                "train_mse": squared_loss / element_count,
                "epoch_seconds": time.perf_counter() - epoch_started,
            }
        )
        if epoch in config.checkpoint_epochs:
            metrics = _evaluate(
                model,
                id_features,
                id_targets,
                batch_size=config.evaluation_batch_size,
                device=resolved_device,
            )
            if not metrics.finite or not metrics.exact_initial_condition:
                raise FloatingPointError(
                    "sine-Gordon checkpoint failed finite/exact-constraint checks "
                    f"at epoch {epoch}"
                )
            checkpoint_path = artifact_directory / f"epoch_{epoch:03d}.pt"
            frozen_state = {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }
            if not all(
                bool(torch.isfinite(value).all().item())
                for value in frozen_state.values()
            ):
                raise FloatingPointError(
                    f"non-finite sine-Gordon model state at epoch {epoch}"
                )
            state_sha256 = _state_dict_sha256(frozen_state)
            torch.save(
                {
                    "schema": "r092-sine-gordon-checkpoint-v1",
                    "architecture": config.architecture,
                    "model_config": model.config.to_dict(),
                    "training_config": asdict(config),
                    "epoch": epoch,
                    "state_dict": frozen_state,
                    "state_dict_sha256": state_sha256,
                    "id_metrics": asdict(metrics),
                },
                checkpoint_path,
            )
            checkpoints.append(
                {
                    "epoch": epoch,
                    "path": str(checkpoint_path.resolve()),
                    "sha256": _file_sha256(checkpoint_path),
                    "state_dict_sha256": state_sha256,
                    "size_bytes": checkpoint_path.stat().st_size,
                    "id_metrics": asdict(metrics),
                }
            )

    peak_cuda_memory_bytes = (
        int(torch.cuda.max_memory_allocated(resolved_device))
        if resolved_device.type == "cuda"
        else 0
    )
    peak_cuda_memory_reserved_bytes = (
        int(torch.cuda.max_memory_reserved(resolved_device))
        if resolved_device.type == "cuda"
        else 0
    )
    result = {
        "schema": "r092-sine-gordon-seed-training-result-v1",
        "training_config": asdict(config),
        "model_config": model.config.to_dict(),
        "capacity": trainable_parameter_capacity(model),
        "determinism": determinism,
        "train_sample_count": len(train_arrays.sample_ids),
        "id_sample_count": len(id_arrays.sample_ids),
        "history": history,
        "checkpoints": checkpoints,
        "runtime_seconds": time.perf_counter() - training_started,
        "gpu_resident_training_arrays": resolved_device.type == "cuda",
        "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
        "peak_cuda_memory_reserved_bytes": peak_cuda_memory_reserved_bytes,
        "training_data_boundary": data_boundary,
        "fresh_ood_inputs_used": False,
        "fresh_ood_truth_accessed": False,
    }
    result_path = artifact_directory / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result["result_path"] = str(result_path.resolve())
    result["result_sha256"] = _file_sha256(result_path)
    return result


def load_sine_gordon_checkpoint(
    checkpoint_path: Path,
    *,
    device: str | torch.device,
    spatial_size: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load one authenticated-format checkpoint for inference."""

    payload = torch.load(
        Path(checkpoint_path),
        map_location="cpu",
        weights_only=True,
    )
    if payload.get("schema") != "r092-sine-gordon-checkpoint-v1":
        raise ValueError("unsupported sine-Gordon checkpoint schema")
    architecture = str(payload["architecture"])
    model_config = dict(payload["model_config"])
    if architecture == "fno":
        model = build_fno2d(model_config)
    elif architecture == "cno":
        model = build_cno1d_trajectory(model_config)
        if spatial_size is not None and spatial_size != model.config.spatial_size:
            model = retarget_cno1d_trajectory(model, spatial_size=spatial_size)
    else:
        raise ValueError("checkpoint architecture is unsupported")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(torch.device(device)).eval()
    return model, payload


def predict_sine_gordon_checkpoints(
    checkpoint_paths: tuple[Path, ...] | list[Path],
    arrays: SineGordonInputArrays,
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    device: str = "cuda",
    batch_size: int = 16,
) -> np.ndarray:
    """Load each checkpoint once and return all candidate trajectories."""

    paths = tuple(Path(path) for path in checkpoint_paths)
    if not paths:
        raise ValueError("checkpoint_paths must be nonempty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(arrays, SineGordonTruthArrays):
        raise TypeError(
            "truth-bearing arrays are forbidden in pre-reveal checkpoint inference; "
            "materialize or pass SineGordonInputArrays explicitly"
        )
    resolved_device = torch.device(device)
    features = torch.from_numpy(
        make_sine_gordon_features(arrays, grid=grid, time_grid=time_grid)
    ).to(resolved_device)
    predictions = np.empty(
        (
            len(arrays.sample_ids),
            len(paths),
            time_grid.physical.size,
            grid.num_points,
            2,
        ),
        dtype=np.float32,
    )
    with torch.no_grad():
        for candidate_index, checkpoint_path in enumerate(paths):
            model, _ = load_sine_gordon_checkpoint(
                checkpoint_path,
                device=resolved_device,
                spatial_size=grid.num_points,
            )
            for start in range(0, len(arrays.sample_ids), batch_size):
                batch = features[start : start + batch_size]
                output = model(batch)
                predictions[
                    start : start + output.shape[0],
                    candidate_index,
                ] = output.detach().cpu().numpy()
            del model
            if resolved_device.type == "cuda":
                torch.cuda.empty_cache()
    return predictions


__all__ = [
    "SineGordonEvaluationMetrics",
    "SineGordonTrainingConfig",
    "build_sine_gordon_model",
    "sine_gordon_capacity_contract",
    "load_sine_gordon_checkpoint",
    "predict_sine_gordon_checkpoints",
    "train_sine_gordon_seed",
]
