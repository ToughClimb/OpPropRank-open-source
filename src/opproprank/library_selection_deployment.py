"""Selected-checkpoint-only inference for the R084 deployment phase.

This module intentionally contains no residual, tangent, correction, or truth
solver.  It can materialize frozen PDE input descriptors, load an explicitly
allow-listed subset of the R062 checkpoints, and run ordinary neural-operator
inference.  The R084 pre-reveal deployment command imports this module only;
the absence of a physics decoder here is part of the executable phase
separation rather than a narrative convention.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn

from .data import BurgersInputSpec
from .models import (
    CNO1dConfig,
    CNO1dTrajectory,
    FNO2dConfig,
    build_cno1d_trajectory,
    build_fno2d,
    retarget_cno1d_trajectory,
)
from .reaction_diffusion_data import ReactionDiffusionInputSpec
from .stationary_models import (
    StationaryCNO2d,
    StationaryCNO2dConfig,
    StationaryFNO2dConfig,
    build_stationary_cno2d,
    build_stationary_fno2d,
    retarget_stationary_cno2d,
)


Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]
CHECKPOINT_SCHEMA = "fresh-validation-checkpoint-v1"


def configure_deterministic_inference() -> None:
    """Apply the shared CUDA inference contract used by every R084 phase.

    Torch's TF32 and deterministic-kernel controls are process-global.  Every
    process that replays frozen checkpoint outputs must therefore initialize
    them explicitly rather than relying on an earlier phase's state.
    """

    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def burgers_spec(value: Mapping[str, Any]) -> BurgersInputSpec:
    return BurgersInputSpec(
        sample_id=str(value["sample_id"]),
        split=str(value["split"]),
        viscosity=float(value["viscosity"]),
        initial_sine=tuple(float(item) for item in value["initial_sine"]),
        initial_cosine=tuple(float(item) for item in value["initial_cosine"]),
        forcing_sine=tuple(float(item) for item in value["forcing_sine"]),
        forcing_cosine=tuple(float(item) for item in value["forcing_cosine"]),
        forcing_temporal_modulation=float(value["forcing_temporal_modulation"]),
        forcing_temporal_cycles=int(value["forcing_temporal_cycles"]),
        forcing_temporal_phase=float(value["forcing_temporal_phase"]),
    )


def reaction_diffusion_spec(
    value: Mapping[str, Any],
) -> ReactionDiffusionInputSpec:
    return ReactionDiffusionInputSpec(
        sample_id=str(value["sample_id"]),
        split=str(value["split"]),
        physical_length=float(value["physical_length"]),
        coefficient_floor=float(value["coefficient_floor"]),
        coefficient_log_baseline=float(value["coefficient_log_baseline"]),
        coefficient_modes=tuple(
            (int(item[0]), int(item[1]))
            for item in value["coefficient_modes"]
        ),
        coefficient_cosine=tuple(
            float(item) for item in value["coefficient_cosine"]
        ),
        coefficient_sine=tuple(
            float(item) for item in value["coefficient_sine"]
        ),
        forcing_modes=tuple(
            (int(item[0]), int(item[1]))
            for item in value["forcing_modes"]
        ),
        forcing_coefficients=tuple(
            float(item) for item in value["forcing_coefficients"]
        ),
        reaction_linear=float(value["reaction_linear"]),
        reaction_cubic=float(value["reaction_cubic"]),
    )


def specs_from_manifest(
    manifest: Mapping[str, Any],
    *,
    population: str,
) -> dict[str, tuple[Any, ...]]:
    populations = manifest.get("populations")
    if not isinstance(populations, Mapping) or population not in populations:
        raise ValueError(f"input manifest has no population {population!r}")
    record = populations[population]
    result = {
        "burgers": tuple(
            burgers_spec(item["descriptor"])
            for item in record["pdes"]["burgers"]
        ),
        "reaction_diffusion": tuple(
            reaction_diffusion_spec(item["descriptor"])
            for item in record["pdes"]["reaction_diffusion"]
        ),
    }
    for pde, specs in result.items():
        declared = record["pdes"][pde]
        if [spec.sample_id for spec in specs] != [
            str(item["sample_id"]) for item in declared
        ]:
            raise RuntimeError("input descriptor order changed")
        for spec, item in zip(specs, declared, strict=True):
            if canonical_sha256(spec.to_dict()) != canonical_sha256(
                item["descriptor"]
            ):
                raise RuntimeError("input descriptor reconstruction changed")
    return result


def burgers_features(
    samples: Sequence[BurgersInputSpec],
    *,
    spatial_points: int,
    physical_length: float,
    physical_start_time: float,
    physical_final_time: float,
    physical_output_steps: int,
) -> Float32Array:
    physical_points = np.linspace(
        0.0, physical_length, spatial_points, endpoint=False, dtype=np.float64
    )
    physical_times = np.linspace(
        physical_start_time,
        physical_final_time,
        physical_output_steps + 1,
        dtype=np.float64,
    )
    normalized_times = (physical_times - physical_start_time) / (
        physical_final_time - physical_start_time
    )
    initial = np.stack(
        [sample.initial_state(physical_points) for sample in samples]
    )
    viscosity = np.asarray(
        [sample.viscosity for sample in samples], dtype=np.float64
    )
    forcing = np.stack(
        [
            sample.forcing(
                physical_times,
                physical_points,
                physical_final_time=physical_final_time,
            )
            for sample in samples
        ]
    )
    count = len(samples)
    time_count = physical_times.size
    u0 = np.broadcast_to(
        initial[:, None, :, None],
        (count, time_count, spatial_points, 1),
    )
    nu = np.broadcast_to(
        viscosity[:, None, None, None],
        (count, time_count, spatial_points, 1),
    )
    x = np.broadcast_to(
        (physical_points / physical_length)[None, None, :, None],
        (count, time_count, spatial_points, 1),
    )
    t = np.broadcast_to(
        normalized_times[None, :, None, None],
        (count, time_count, spatial_points, 1),
    )
    return np.asarray(
        np.concatenate((u0, nu, forcing[..., None], x, t), axis=-1),
        dtype=np.float32,
    )


def reaction_diffusion_features(
    samples: Sequence[ReactionDiffusionInputSpec],
    *,
    interior_points: int,
    physical_length: float,
) -> Float32Array:
    physical_points = np.linspace(
        0.0,
        physical_length,
        interior_points + 2,
        endpoint=True,
        dtype=np.float64,
    )
    coefficient = np.stack(
        [
            sample.coefficient(physical_points, physical_points)
            for sample in samples
        ]
    )
    forcing = np.stack(
        [
            sample.forcing(physical_points, physical_points)
            for sample in samples
        ]
    )
    linear = np.asarray(
        [sample.reaction_linear for sample in samples], dtype=np.float64
    )
    cubic = np.asarray(
        [sample.reaction_cubic for sample in samples], dtype=np.float64
    )
    count = len(samples)
    size = interior_points + 2
    coordinates = physical_points / physical_length
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    return np.asarray(
        np.concatenate(
            (
                coefficient[..., None],
                forcing[..., None],
                np.broadcast_to(x[None, ..., None], (count, size, size, 1)),
                np.broadcast_to(y[None, ..., None], (count, size, size, 1)),
                np.broadcast_to(
                    linear[:, None, None, None], (count, size, size, 1)
                ),
                np.broadcast_to(
                    cubic[:, None, None, None], (count, size, size, 1)
                ),
            ),
            axis=-1,
        ),
        dtype=np.float32,
    )


def common_features(
    pde: str,
    samples: Sequence[Any],
    diagnostic_config: Mapping[str, Any],
) -> Float32Array:
    if pde == "burgers":
        config = diagnostic_config["grids"]["burgers"]
        return burgers_features(
            samples,
            spatial_points=int(config["common_space"]),
            physical_length=float(config["physical_length"]),
            physical_start_time=float(config["physical_start_time"]),
            physical_final_time=float(config["physical_final_time"]),
            physical_output_steps=int(config["physical_output_steps"]),
        )
    if pde == "reaction_diffusion":
        config = diagnostic_config["grids"]["reaction_diffusion"]
        return reaction_diffusion_features(
            samples,
            interior_points=int(config["common_interior"]),
            physical_length=float(config["physical_length"]),
        )
    raise ValueError(pde)


def _load_deployment_checkpoint(
    checkpoint_path: Path,
    *,
    expected_sha256: str,
    expected_pde: str,
    expected_architecture: str,
    expected_ensemble: str,
) -> tuple[nn.Module, dict[str, Any]]:
    """Strictly load a state dict without importing training/physics modules."""

    payload_bytes = checkpoint_path.read_bytes()
    observed = hashlib.sha256(payload_bytes).hexdigest()
    if observed != expected_sha256:
        raise RuntimeError("deployment checkpoint digest changed during read")
    payload = torch.load(
        io.BytesIO(payload_bytes),
        map_location="cpu",
        weights_only=True,
    )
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
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise RuntimeError("deployment checkpoint keys changed")
    if (
        payload["schema"] != CHECKPOINT_SCHEMA
        or payload["pde"] != expected_pde
        or payload["architecture"] != expected_architecture
        or payload["ensemble"] != expected_ensemble
        or payload["id_eligibility"].get("eligible") is not True
    ):
        raise RuntimeError("deployment checkpoint contract changed")
    raw_config = payload["model_config"]
    if not isinstance(raw_config, Mapping):
        raise RuntimeError("deployment model config changed")
    if expected_pde == "burgers" and expected_architecture == "fno":
        config = FNO2dConfig.from_mapping(raw_config)
        model = build_fno2d(config)
    elif expected_pde == "burgers" and expected_architecture == "cno":
        config = CNO1dConfig.from_mapping(raw_config)
        model = build_cno1d_trajectory(config)
    elif expected_pde == "reaction_diffusion" and expected_architecture == "fno":
        config = StationaryFNO2dConfig.from_mapping(raw_config)
        model = build_stationary_fno2d(config)
    elif expected_pde == "reaction_diffusion" and expected_architecture == "cno":
        config = StationaryCNO2dConfig.from_mapping(raw_config)
        model = build_stationary_cno2d(config)
    else:
        raise ValueError("unsupported deployment checkpoint cell")
    if config.to_dict() != dict(raw_config):
        raise RuntimeError("deployment model config does not round-trip")
    state_dict = payload["model_state_dict"]
    if not isinstance(state_dict, Mapping):
        raise RuntimeError("deployment checkpoint state dict changed")
    model.load_state_dict(state_dict, strict=True)
    return model, dict(payload)


def _retarget(
    model: nn.Module,
    *,
    pde: str,
    architecture: str,
    grid: int,
) -> nn.Module:
    if architecture == "fno":
        return model
    if pde == "burgers":
        if not isinstance(model, CNO1dTrajectory):
            raise TypeError("Burgers CNO checkpoint type changed")
        return retarget_cno1d_trajectory(model, spatial_size=grid)
    if not isinstance(model, StationaryCNO2d):
        raise TypeError("reaction-diffusion CNO checkpoint type changed")
    return retarget_stationary_cno2d(model, interior_size=grid)


def _predict(
    model: nn.Module,
    features: Float32Array,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[Float32Array, dict[str, Any]]:
    model.eval()
    outputs: list[Float32Array] = []
    replay_max = 0.0
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(features[start : start + batch_size])
            ).to(device, non_blocking=True)
            prediction = model(batch)
            if not bool(torch.isfinite(prediction).all().item()):
                raise FloatingPointError("deployment inference is non-finite")
            if start == 0:
                replay = model(batch)
                replay_max = float(
                    torch.max(torch.abs(replay - prediction)).detach().cpu()
                )
            outputs.append(
                prediction.detach().cpu().numpy().astype(np.float32, copy=False)
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return np.concatenate(outputs, axis=0), {
        "inference_seconds": elapsed,
        "seconds_per_sample": elapsed / features.shape[0],
        "first_batch_replay_max_abs": replay_max,
        "batch_size": batch_size,
        "device": str(device),
    }


def candidate_manifest(
    candidate_artifact_directory: Path,
    *,
    pde: str,
    architecture: str,
    ensemble: str,
) -> dict[str, Any]:
    path = (
        candidate_artifact_directory
        / "cells"
        / f"{pde}_{architecture}_{ensemble}"
        / "candidate_library_manifest.json"
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("status") != "frozen"
        or value.get("candidate_count") != 8
        or value.get("cell_id") != f"{pde}:{architecture}:{ensemble}"
    ):
        raise RuntimeError("candidate manifest contract changed")
    return value


def infer_allowlisted_candidates(
    *,
    candidate_artifact_directory: Path,
    pde: str,
    architecture: str,
    ensemble: str,
    allowlisted_candidate_ids: Sequence[str],
    features: Float32Array,
    grid: int,
    device: torch.device,
) -> tuple[tuple[str, ...], Float32Array, list[dict[str, Any]]]:
    """Run exactly the declared candidate IDs, preserving manifest order."""

    requested = set(str(value) for value in allowlisted_candidate_ids)
    if not requested:
        raise ValueError("candidate allowlist is empty")
    manifest = candidate_manifest(
        candidate_artifact_directory,
        pde=pde,
        architecture=architecture,
        ensemble=ensemble,
    )
    available = {
        str(record["candidate_id"]): record for record in manifest["candidates"]
    }
    unknown = requested - set(available)
    if unknown:
        raise ValueError(f"unknown allowlisted candidates: {sorted(unknown)}")
    ordered = tuple(
        str(record["candidate_id"])
        for record in manifest["candidates"]
        if str(record["candidate_id"]) in requested
    )
    outputs: list[Float32Array] = []
    telemetry: list[dict[str, Any]] = []
    batch_sizes = {
        ("burgers", "fno"): 48,
        ("burgers", "cno"): 24,
        ("reaction_diffusion", "fno"): 16,
        ("reaction_diffusion", "cno"): 8,
    }
    for candidate_id in ordered:
        candidate_started = time.perf_counter()
        record = available[candidate_id]
        checkpoint = Path(str(record["checkpoint_path"])).resolve(strict=True)
        root = candidate_artifact_directory.resolve(strict=True)
        if root not in checkpoint.parents:
            raise RuntimeError("checkpoint escapes frozen candidate artifact")
        model, payload = _load_deployment_checkpoint(
            checkpoint,
            expected_sha256=str(record["checkpoint_sha256"]),
            expected_pde=pde,
            expected_architecture=architecture,
            expected_ensemble=ensemble,
        )
        if (
            int(payload["seed"]) != int(record["seed"])
            or int(payload["epoch"]) != int(record["epoch"])
        ):
            raise RuntimeError("checkpoint identity changed")
        active = _retarget(
            model,
            pde=pde,
            architecture=architecture,
            grid=grid,
        ).to(device)
        values, record_telemetry = _predict(
            active,
            features,
            batch_size=batch_sizes[(pde, architecture)],
            device=device,
        )
        if values.shape != features.shape[:-1]:
            raise RuntimeError("deployment output shape changed")
        if pde == "burgers":
            hard_error = float(np.max(np.abs(values[:, 0] - features[:, 0, :, 0])))
            task_values = values[:, -1]
        else:
            boundary = np.concatenate(
                (
                    values[:, 0, :].reshape(-1),
                    values[:, -1, :].reshape(-1),
                    values[:, :, 0].reshape(-1),
                    values[:, :, -1].reshape(-1),
                )
            )
            hard_error = float(np.max(np.abs(boundary)))
            task_values = values
        if hard_error != 0.0:
            raise RuntimeError("selected checkpoint violated hard constraint")
        if float(record_telemetry["first_batch_replay_max_abs"]) > 1.0e-8:
            raise RuntimeError("selected checkpoint deterministic replay failed")
        outputs.append(np.asarray(task_values, dtype=np.float32))
        candidate_total = time.perf_counter() - candidate_started
        telemetry.append(
            {
                "candidate_id": candidate_id,
                "checkpoint_sha256": str(record["checkpoint_sha256"]),
                "hard_constraint_max_abs": hard_error,
                **record_telemetry,
                "candidate_total_wall_seconds": candidate_total,
                "candidate_total_seconds_per_sample": candidate_total
                / features.shape[0],
            }
        )
        if active is not model:
            del active
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return ordered, np.stack(outputs, axis=1), telemetry


__all__ = [
    "burgers_spec",
    "candidate_manifest",
    "canonical_sha256",
    "common_features",
    "file_sha256",
    "infer_allowlisted_candidates",
    "reaction_diffusion_spec",
    "specs_from_manifest",
]
