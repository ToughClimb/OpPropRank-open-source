"""Natural FNO8 candidate libraries and truth-free Burgers OOD prediction.

The supervised half of this module consumes only train and ID-validation
datasets.  The OOD half materializes descriptors, initial states, viscosities,
and forcing fields directly from the frozen input protocol; it neither imports
nor calls a truth solver.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import stat
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.data import (
    BurgersInputSpec,
    BurgersProtocolManifest,
    load_burgers_protocol_bytes,
)
from opproprank.models import FNO2dConfig, build_fno2d
from opproprank.training import (
    BurgersTrajectoryDataset,
    FNOTrainingConfig,
    canonical_sha256,
    train_fno_smoke,
)


FNO8_SEEDS = (20260730, 20260731, 20260732, 20260733)
FNO8_CHECKPOINT_EPOCHS = (8, 16)
BURGERS_FROZEN_PROTOCOL_CONFIG_SHA256 = (
    "dea241254c2cba16dc247233d6d469ee7a61ec10b00251d4df172f7087899f2e"
)
BURGERS_FROZEN_PILOT_OOD_INPUT_SET_SHA256 = (
    "1ac68ff48cc132cbacf7124f046d91ce884b3eed865307540787eae514e678bc"
)
PILOT_OOD_SPLITS = (
    "pilot_ood_hf",
    "pilot_ood_nu",
    "pilot_ood_mix",
)
CANDIDATE_LIBRARY_SCHEMA = "burgers-fno8-candidate-library-v2"
TRUTH_FREE_OOD_BUNDLE_SCHEMA = "burgers-fno8-ood-prediction-bundle-v3"
_TEST_CANDIDATE_LIBRARY_SCHEMA = "burgers-fno8-test-candidate-library-v1"
_TEST_TRUTH_FREE_OOD_BUNDLE_SCHEMA = (
    "burgers-fno8-test-ood-prediction-bundle-v1"
)
_CHECKPOINT_SCHEMA = "r010-fno-checkpoint-v1"
ID_GATE_CHECKS = frozenset(
    {
        "finite",
        "grid_shape",
        "below_catastrophe_threshold",
    }
)
OOD_BUNDLE_PAYLOAD_NAMES = (
    "sample_ids",
    "sample_split_labels",
    "candidate_ids",
    "candidate_trajectories",
    "physical_times",
    "physical_length",
    "initial_states",
    "viscosities",
    "forcing_trajectories",
    "input_descriptors_json",
    "candidate_checkpoint_sha256",
    "candidate_seed",
    "candidate_checkpoint_epoch",
    "candidate_id_eligible",
)

Float32Array = NDArray[np.float32]
Trainer = Callable[..., Mapping[str, Any]]

_PRODUCTION_MODEL_CONFIG = {
    "input_channels": 5,
    "width": 24,
    "modes_time": 6,
    "modes_space": 12,
    "num_layers": 4,
    "projection_width": 48,
    "enforce_initial_condition": True,
}
_PRODUCTION_TRAINING_CONFIG = {
    "epochs": 16,
    "batch_size": 16,
    "learning_rate": 0.002,
    "weight_decay": 0.0001,
    "checkpoint_epochs": [8, 16],
    "catastrophe_threshold": 2.0,
}
_PUBLIC_ARTIFACT_ROOT = Path(
    os.environ.get("OPPROPRANK_ARTIFACT_ROOT", "artifacts")
).expanduser()
_PRODUCTION_FNO8_CONFIG = {
    "schema": "burgers-fno8-pilot-config-v2",
    "run": {
        "name": "r020_burgers_fno8_library",
        "seeds": list(FNO8_SEEDS),
        "scope": "pretruth_pilot_candidate_production",
    },
    "data": {
        "protocol_config": "configs/burgers_data.yaml",
        "train_count": 128,
        "id_validation_count": 32,
        "cache_root": str(_PUBLIC_ARTIFACT_ROOT / "burgers_truth_cache"),
    },
    "grid": {
        "num_space_points": 48,
        "physical_length": 6.283185307179586,
        "physical_start_time": 0.0,
        "physical_final_time": 0.2,
        "num_physical_steps": 20,
    },
    "truth_solver": {
        "method": "RK4",
        "dtype": "float64",
        "max_internal_physical_step": 0.004,
        "cfl_safety": 0.25,
    },
    "model": _PRODUCTION_MODEL_CONFIG,
    "training": _PRODUCTION_TRAINING_CONFIG,
    "ood": {
        "split_counts": {split: 30 for split in PILOT_OOD_SPLITS},
        "inference_batch_size": 16,
        "prediction_bundle_name": "pilot_ood_fno8_predictions.npz",
    },
    "execution": {
        "require_cuda": True,
        "artifacts_root": str(_PUBLIC_ARTIFACT_ROOT / "r020_fno8_library"),
    },
}
_EVALUATION_METRIC_KEYS = frozenset(
    {
        "sample_count",
        "output_shape",
        "finite",
        "mse",
        "relative_l2",
        "terminal_relative_l2",
        "inference_seconds",
        "inference_seconds_per_sample",
    }
)
_DESCRIPTOR_KEYS = frozenset(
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


class CandidateEligibilityError(RuntimeError):
    """Raised when the preregistered ID-only gate rejects one candidate."""


def _path_lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _reject_parent_references(path: Path) -> None:
    if ".." in path.parts:
        raise ValueError(f"parent-directory references are forbidden: {path}")


def _reject_symlink_components(path: Path) -> None:
    _reject_parent_references(path)
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise RuntimeError(f"symlink path component is forbidden: {component}")


def _ensure_real_directory(path: Path, *, create: bool) -> Path:
    _reject_symlink_components(path)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    _reject_symlink_components(path)
    return path.resolve(strict=True)


def _publish_new_bytes(path: Path, data: bytes) -> None:
    """Publish one complete file without following links or overwriting."""

    parent = _ensure_real_directory(path.parent, create=True)
    destination = parent / path.name
    _require_basename(path.name, "published filename")
    if _path_lexists(destination):
        raise FileExistsError(destination)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        directory_flags |= os.O_NOFOLLOW
    directory_descriptor = os.open(parent, directory_flags)
    parent_info = os.stat(parent, follow_symlinks=False)
    opened_info = os.fstat(directory_descriptor)
    if (parent_info.st_dev, parent_info.st_ino) != (
        opened_info.st_dev,
        opened_info.st_ino,
    ):
        os.close(directory_descriptor)
        raise RuntimeError("publication directory changed during validation")
    temporary_name = f".{path.name}.{secrets.token_hex(16)}.tmp"
    temporary_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        temporary_flags |= os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        descriptor = os.open(
            temporary_name,
            temporary_flags,
            0o600,
            dir_fd=directory_descriptor,
        )
        stream = os.fdopen(descriptor, "wb")
        descriptor = None
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(
                temporary_name,
                path.name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            raise FileExistsError(destination) from None
        os.fsync(directory_descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary_name, dir_fd=directory_descriptor)
        except FileNotFoundError:
            pass
        os.close(directory_descriptor)


def _exclusive_json_write(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _publish_new_bytes(path, encoded)


def _json_pairs_no_duplicates(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _strict_json_loads(data: str | bytes, *, name: str) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=_json_pairs_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{name} is not strict JSON: {error}") from error


def _read_regular_file_bytes(path: Path, *, name: str) -> bytes:
    _reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise RuntimeError(f"{name} cannot be opened safely: {path}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"{name} must be a regular file: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _read_json_mapping(path: Path, *, name: str) -> tuple[dict[str, Any], str]:
    data = _read_regular_file_bytes(path, name=name)
    value = _strict_json_loads(data, name=name)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a mapping")
    return value, hashlib.sha256(data).hexdigest()


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: set[str] | frozenset[str],
    name: str,
) -> None:
    observed = set(value)
    if observed != set(expected):
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(set(expected) - observed)}, "
            f"extra={sorted(observed - set(expected))}"
        )


def _require_basename(value: Any, name: str) -> str:
    if type(value) is not str or not value or value in {".", ".."}:
        raise ValueError(f"{name} must be a nonempty basename")
    if Path(value).is_absolute() or Path(value).name != value:
        raise ValueError(f"{name} must be basename-only")
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"{name} must be basename-only")
    return value


def _compare_exact(actual: Any, expected: Any, name: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise ValueError(f"{name} must be a mapping")
        _require_exact_keys(actual, set(expected), name)
        for key, expected_value in expected.items():
            _compare_exact(actual[key], expected_value, f"{name}.{key}")
        return
    if isinstance(expected, list):
        if type(actual) is not list or len(actual) != len(expected):
            raise ValueError(f"{name} must be exactly {expected!r}")
        for index, (actual_value, expected_value) in enumerate(
            zip(actual, expected, strict=True)
        ):
            _compare_exact(
                actual_value,
                expected_value,
                f"{name}[{index}]",
            )
        return
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{name} must be exactly {expected!r}")


def _strict_positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be positive")
    return parsed


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _require_sha256(value: Any, name: str) -> str:
    rendered = str(value)
    if len(rendered) != 64 or any(
        character not in "0123456789abcdef" for character in rendered
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return rendered


def _array_payload_record(name: str, values: NDArray[Any]) -> dict[str, Any]:
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError(f"{name} payload must not use object dtype")
    contiguous = np.ascontiguousarray(array)
    contract = {
        "name": name,
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "order": "C",
    }
    encoded_contract = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(encoded_contract).to_bytes(8, byteorder="big"))
    digest.update(encoded_contract)
    digest.update(contiguous.tobytes(order="C"))
    return {
        "dtype": contract["dtype"],
        "shape": contract["shape"],
        "sha256": digest.hexdigest(),
    }


def _payload_records(
    payloads: Mapping[str, NDArray[Any]],
) -> dict[str, dict[str, Any]]:
    if set(payloads) != set(OOD_BUNDLE_PAYLOAD_NAMES):
        raise ValueError(
            "truth-free bundle payload names must be exactly "
            f"{list(OOD_BUNDLE_PAYLOAD_NAMES)}"
        )
    return {
        name: _array_payload_record(name, payloads[name])
        for name in OOD_BUNDLE_PAYLOAD_NAMES
    }


def validate_fno8_pilot_config(config: Mapping[str, Any]) -> None:
    """Reject any drift from the preregistered FNO8 pilot contract."""

    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    run = _require_mapping(config.get("run"), "run")
    ood = _require_mapping(config.get("ood"), "ood")
    _require_basename(run.get("name"), "run.name")
    _require_basename(
        ood.get("prediction_bundle_name"),
        "ood.prediction_bundle_name",
    )
    _compare_exact(config, _PRODUCTION_FNO8_CONFIG, "config")
    artifacts_root = Path(config["execution"]["artifacts_root"])
    if not artifacts_root.is_absolute():
        raise ValueError("execution.artifacts_root must be absolute")
    cache_root = Path(config["data"]["cache_root"])
    if not cache_root.is_absolute():
        raise ValueError("data.cache_root must be absolute")


def _validate_frozen_burgers_protocol_snapshot(
    protocol: BurgersProtocolManifest,
) -> BurgersProtocolManifest:
    """Validate the same parsed snapshot that downstream code will consume."""

    if protocol.config_sha256 != BURGERS_FROZEN_PROTOCOL_CONFIG_SHA256:
        raise RuntimeError(
            "Burgers input protocol config drifted from the frozen SHA-256"
        )
    expected_counts = {
        "train": 2048,
        "id_validation": 256,
        **{split: 30 for split in PILOT_OOD_SPLITS},
    }
    for split, expected_count in expected_counts.items():
        if len(protocol.split(split)) != expected_count:
            raise RuntimeError(
                f"frozen protocol split {split} must contain "
                f"{expected_count} descriptors"
            )
    return protocol


def _load_frozen_burgers_protocol_snapshot(
    protocol_config_path: Path,
) -> BurgersProtocolManifest:
    """Read, parse, and validate one immutable protocol byte snapshot."""

    snapshot = _read_regular_file_bytes(
        protocol_config_path,
        name="Burgers input protocol config",
    )
    protocol = load_burgers_protocol_bytes(snapshot)
    return _validate_frozen_burgers_protocol_snapshot(protocol)


def validate_frozen_burgers_protocol(protocol_config_path: Path) -> str:
    """Verify one strict descriptor-generator snapshot as the frozen protocol."""

    protocol = _load_frozen_burgers_protocol_snapshot(protocol_config_path)
    return protocol.config_sha256


def _make_fno_features(
    *,
    initial_states: NDArray[np.float64],
    viscosities: NDArray[np.float64],
    forcing_trajectories: NDArray[np.float64],
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> Float32Array:
    sample_count = initial_states.shape[0]
    num_time = time_grid.physical.size
    num_space = grid.num_points
    if initial_states.shape != (sample_count, num_space):
        raise ValueError("initial_states do not match the requested space grid")
    if viscosities.shape != (sample_count,):
        raise ValueError("viscosities must contain one value per sample")
    if forcing_trajectories.shape != (sample_count, num_time, num_space):
        raise ValueError("forcing_trajectories do not match the requested grid")
    u0 = np.broadcast_to(
        initial_states[:, None, :, None],
        (sample_count, num_time, num_space, 1),
    )
    viscosity = np.broadcast_to(
        viscosities[:, None, None, None],
        (sample_count, num_time, num_space, 1),
    )
    forcing = forcing_trajectories[..., None]
    x_normalized = np.broadcast_to(
        (grid.physical_points / grid.physical_length)[None, None, :, None],
        (sample_count, num_time, num_space, 1),
    )
    t_normalized = np.broadcast_to(
        time_grid.normalized[None, :, None, None],
        (sample_count, num_time, num_space, 1),
    )
    features = np.asarray(
        np.concatenate(
            (u0, viscosity, forcing, x_normalized, t_normalized),
            axis=-1,
        ),
        dtype=np.float32,
    )
    if not np.all(np.isfinite(features)):
        raise ValueError("OOD model inputs must be finite")
    return features


@dataclass(frozen=True)
class OODInputArrays:
    """Truth-free model inputs materialized from frozen OOD descriptors."""

    sample_ids: tuple[str, ...]
    sample_split_labels: tuple[str, ...]
    initial_states: Float32Array
    viscosities: Float32Array
    forcing_trajectories: Float32Array
    features: Float32Array
    input_descriptors: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        sample_count = len(self.sample_ids)
        if sample_count < 1 or len(set(self.sample_ids)) != sample_count:
            raise ValueError("OOD sample IDs must be nonempty and unique")
        if len(self.sample_split_labels) != sample_count:
            raise ValueError("OOD split labels must match sample IDs")
        if len(self.input_descriptors) != sample_count:
            raise ValueError("OOD descriptors must match sample IDs")
        if self.initial_states.ndim != 2:
            raise ValueError("initial_states must have shape (sample, space)")
        _, space_count = self.initial_states.shape
        if self.viscosities.shape != (sample_count,):
            raise ValueError("viscosities must have shape (sample,)")
        if (
            self.forcing_trajectories.ndim != 3
            or self.forcing_trajectories.shape[0] != sample_count
            or self.forcing_trajectories.shape[2] != space_count
        ):
            raise ValueError(
                "forcing_trajectories must have shape (sample, time, space)"
            )
        expected_features = (*self.forcing_trajectories.shape, 5)
        if self.features.shape != expected_features:
            raise ValueError(
                "features must have shape (sample, time, space, 5)"
            )
        for name, values in (
            ("initial_states", self.initial_states),
            ("viscosities", self.viscosities),
            ("forcing_trajectories", self.forcing_trajectories),
            ("features", self.features),
        ):
            if values.dtype != np.float32 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite float32")
        if self.metadata.get("ood_truth_accessed") is not False:
            raise ValueError("OOD input metadata must attest no truth access")


def materialize_pilot_ood_inputs(
    *,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_counts: Mapping[str, int] | None = None,
) -> OODInputArrays:
    """Materialize OOD descriptors and FNO inputs without a truth trajectory."""

    resolved_counts = (
        {split: 30 for split in PILOT_OOD_SPLITS}
        if split_counts is None
        else {
            str(split): _strict_positive_integer(count, f"split count {split}")
            for split, count in split_counts.items()
        }
    )
    if set(resolved_counts) != set(PILOT_OOD_SPLITS):
        raise ValueError(
            f"OOD inputs must use exactly the pilot splits {list(PILOT_OOD_SPLITS)}"
        )
    if not np.isclose(time_grid.physical[0], 0.0):
        raise ValueError("the Burgers forcing protocol requires time to start at 0")

    # The manifest used below is parsed from the exact byte snapshot whose
    # digest and split counts were validated.  Never reopen this path between
    # validation and descriptor materialization.
    protocol = _load_frozen_burgers_protocol_snapshot(protocol_config_path)
    selected = []
    split_labels: list[str] = []
    for split in PILOT_OOD_SPLITS:
        available = protocol.split(split)
        count = resolved_counts[split]
        if count > len(available):
            raise ValueError(
                f"requested {count} OOD inputs but split {split} has "
                f"{len(available)}"
            )
        selected.extend(available[:count])
        split_labels.extend([split] * count)

    initial_states = np.stack(
        [sample.initial_state(grid.physical_points) for sample in selected],
        axis=0,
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
        ],
        axis=0,
    )
    features = _make_fno_features(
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
    descriptor_hashes = tuple(
        canonical_sha256(descriptor) for descriptor in descriptors
    )
    runtime_contract = {
        "protocol_config_sha256": protocol.config_sha256,
        "sample_descriptor_sha256": list(descriptor_hashes),
        "sample_split_labels": split_labels,
        "physical_times": time_grid.physical.tolist(),
        "num_space_points": grid.num_points,
        "physical_length": grid.physical_length,
    }
    metadata = {
        "schema": "burgers-pilot-ood-model-inputs-v1",
        "protocol_version": protocol.protocol_version,
        "protocol_config_sha256": protocol.config_sha256,
        "split_counts": {
            split: resolved_counts[split] for split in PILOT_OOD_SPLITS
        },
        "sample_count": len(selected),
        "input_descriptor_sha256": list(descriptor_hashes),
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
    return OODInputArrays(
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


def _candidate_id(seed: int, epoch: int) -> str:
    return f"fno-seed-{seed}-epoch-{epoch:04d}"


def _require_real_number(value: Any, name: str) -> float:
    if type(value) not in {int, float}:
        raise RuntimeError(f"{name} must be a real JSON number")
    parsed = float(value)
    if not np.isfinite(parsed):
        raise RuntimeError(f"{name} must be finite")
    return parsed


def _validate_id_metrics(
    value: Any,
    *,
    candidate_id: str,
    expected_sample_count: int,
    expected_output_shape: tuple[int, int],
) -> dict[str, Any]:
    metrics = dict(
        _require_mapping(value, f"{candidate_id} ID validation metrics")
    )
    _require_exact_keys(
        metrics,
        _EVALUATION_METRIC_KEYS,
        f"{candidate_id} ID validation metrics",
    )
    if type(metrics["sample_count"]) is not int:
        raise RuntimeError(f"{candidate_id} sample_count must be an integer")
    if metrics["sample_count"] != expected_sample_count:
        raise RuntimeError(f"{candidate_id} ID sample_count mismatch")
    raw_shape = metrics["output_shape"]
    if type(raw_shape) not in {list, tuple}:
        raise RuntimeError(f"{candidate_id} output_shape must be a sequence")
    if any(type(value) is not int for value in raw_shape):
        raise RuntimeError(f"{candidate_id} output_shape must contain integers")
    output_shape = tuple(raw_shape)
    if type(metrics["finite"]) is not bool:
        raise RuntimeError(f"{candidate_id} metrics finite flag must be boolean")
    normalized = {
        "sample_count": metrics["sample_count"],
        "output_shape": list(output_shape),
        "finite": metrics["finite"],
    }
    for name in (
        "mse",
        "relative_l2",
        "terminal_relative_l2",
        "inference_seconds",
        "inference_seconds_per_sample",
    ):
        normalized[name] = _require_real_number(
            metrics[name],
            f"{candidate_id} {name}",
        )
        if normalized[name] < 0.0:
            raise RuntimeError(f"{candidate_id} {name} must be nonnegative")
    if metrics["finite"] and output_shape != expected_output_shape:
        raise RuntimeError(
            f"{candidate_id} finite metrics have an unexpected output shape"
        )
    return normalized


def _validate_eligibility(
    value: Any,
    *,
    candidate_id: str,
    id_metrics: Mapping[str, Any],
    expected_output_shape: tuple[int, int],
    catastrophe_threshold: float,
) -> dict[str, Any]:
    eligibility = dict(_require_mapping(value, "id_eligibility"))
    _require_exact_keys(
        eligibility,
        {"eligible", "checks", "catastrophe_threshold"},
        f"{candidate_id} eligibility",
    )
    checks = dict(_require_mapping(eligibility.get("checks"), "eligibility checks"))
    if set(checks) != ID_GATE_CHECKS:
        raise RuntimeError(
            f"{candidate_id} eligibility must use exactly the preregistered "
            f"checks {sorted(ID_GATE_CHECKS)}"
        )
    if any(type(checks[name]) is not bool for name in checks):
        raise RuntimeError(f"{candidate_id} eligibility checks must be booleans")
    normalized_checks = {name: checks[name] for name in sorted(checks)}
    eligible = eligibility.get("eligible")
    if type(eligible) is not bool:
        raise RuntimeError(f"{candidate_id} eligibility flag must be boolean")
    threshold = eligibility.get("catastrophe_threshold")
    if type(threshold) is not float or threshold != catastrophe_threshold:
        raise RuntimeError(
            f"{candidate_id} catastrophe threshold must be exactly "
            f"{catastrophe_threshold}"
        )
    expected_checks = {
        "finite": id_metrics["finite"] is True,
        "grid_shape": tuple(id_metrics["output_shape"]) == expected_output_shape,
        "below_catastrophe_threshold": bool(
            np.isfinite(id_metrics["relative_l2"])
            and id_metrics["relative_l2"] <= catastrophe_threshold
        ),
    }
    if normalized_checks != {
        name: expected_checks[name] for name in sorted(expected_checks)
    }:
        raise RuntimeError(
            f"{candidate_id} eligibility checks disagree with ID metrics"
        )
    if eligible != all(expected_checks.values()):
        raise RuntimeError(f"{candidate_id} eligibility aggregate is inconsistent")
    return {
        "eligible": eligible,
        "checks": normalized_checks,
        "catastrophe_threshold": threshold,
    }


def _expected_run_provenance(
    provenance: Mapping[str, Any],
    *,
    schema: str,
    seeds: tuple[int, ...],
    checkpoint_epochs: tuple[int, ...],
    run_index: int,
) -> dict[str, Any]:
    return {
        **dict(provenance),
        "library_schema": schema,
        "library_seed_order": list(seeds),
        "training_run_index": run_index,
        "candidate_checkpoint_epochs": list(checkpoint_epochs),
        "eligibility_data_splits": ["train", "id_validation"],
        "ood_truth_accessed": False,
    }


def _load_checkpoint_bytes(
    checkpoint_path: Path,
    *,
    candidate_id: str,
    expected_sha256: str,
) -> tuple[Mapping[str, Any], str]:
    data = _read_regular_file_bytes(
        checkpoint_path,
        name=f"{candidate_id} checkpoint",
    )
    observed_sha256 = hashlib.sha256(data).hexdigest()
    if observed_sha256 != expected_sha256:
        raise RuntimeError(f"{candidate_id} checkpoint SHA-256 mismatch")
    try:
        checkpoint = torch.load(
            io.BytesIO(data),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as error:
        raise RuntimeError(
            f"{candidate_id} checkpoint cannot be loaded safely"
        ) from error
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError(f"{candidate_id} checkpoint must contain a mapping")
    return checkpoint, observed_sha256


def _validate_checkpoint_payload(
    checkpoint: Mapping[str, Any],
    *,
    candidate_id: str,
    seed: int,
    epoch: int,
    expected_model_config: Mapping[str, Any],
    expected_run_provenance: Mapping[str, Any],
    expected_sample_count: int,
    expected_output_shape: tuple[int, int],
    catastrophe_threshold: float,
    summary_metrics: Mapping[str, Any],
    summary_eligibility: Mapping[str, Any],
) -> None:
    _require_exact_keys(
        checkpoint,
        {
            "schema",
            "epoch",
            "seed",
            "model_config",
            "model_state_dict",
            "provenance",
            "id_validation_metrics",
            "id_eligibility",
        },
        f"{candidate_id} checkpoint",
    )
    if checkpoint["schema"] != _CHECKPOINT_SCHEMA:
        raise RuntimeError(f"{candidate_id} checkpoint schema mismatch")
    if type(checkpoint["seed"]) is not int or checkpoint["seed"] != seed:
        raise RuntimeError(f"{candidate_id} checkpoint seed mismatch")
    if type(checkpoint["epoch"]) is not int or checkpoint["epoch"] != epoch:
        raise RuntimeError(f"{candidate_id} checkpoint epoch mismatch")
    checkpoint_model_config = dict(
        _require_mapping(checkpoint["model_config"], "model_config")
    )
    try:
        _compare_exact(
            checkpoint_model_config,
            dict(expected_model_config),
            f"{candidate_id} checkpoint model_config",
        )
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    checkpoint_provenance = dict(
        _require_mapping(
            checkpoint["provenance"],
            f"{candidate_id} checkpoint provenance",
        )
    )
    if canonical_sha256(checkpoint_provenance) != canonical_sha256(
        dict(expected_run_provenance)
    ):
        raise RuntimeError(f"{candidate_id} checkpoint provenance mismatch")
    checkpoint_metrics = _validate_id_metrics(
        checkpoint["id_validation_metrics"],
        candidate_id=candidate_id,
        expected_sample_count=expected_sample_count,
        expected_output_shape=expected_output_shape,
    )
    checkpoint_eligibility = _validate_eligibility(
        checkpoint["id_eligibility"],
        candidate_id=candidate_id,
        id_metrics=checkpoint_metrics,
        expected_output_shape=expected_output_shape,
        catastrophe_threshold=catastrophe_threshold,
    )
    if checkpoint_metrics != dict(summary_metrics):
        raise RuntimeError(f"{candidate_id} checkpoint ID metrics mismatch")
    if checkpoint_eligibility != dict(summary_eligibility):
        raise RuntimeError(f"{candidate_id} checkpoint eligibility mismatch")
    _require_mapping(
        checkpoint["model_state_dict"],
        f"{candidate_id} model_state_dict",
    )


def _candidate_record(
    checkpoint: Mapping[str, Any],
    *,
    seed: int,
    epoch: int,
    training_run_index: int,
    run_directory: Path,
    model_config: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
    expected_sample_count: int,
    expected_output_shape: tuple[int, int],
    catastrophe_threshold: float,
) -> dict[str, Any]:
    candidate_id = _candidate_id(seed, epoch)
    if type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] != epoch:
        raise RuntimeError(f"{candidate_id} checkpoint epoch mismatch")
    raw_path = checkpoint.get("path")
    if type(raw_path) is not str or not Path(raw_path).is_absolute():
        raise RuntimeError(f"{candidate_id} checkpoint path must be absolute")
    checkpoint_path = Path(raw_path)
    _reject_symlink_components(checkpoint_path)
    resolved_path = checkpoint_path.resolve(strict=True)
    try:
        resolved_path.relative_to(run_directory.resolve(strict=True))
    except ValueError as error:
        raise RuntimeError(
            f"{candidate_id} checkpoint escapes its run directory"
        ) from error
    recorded_sha256 = _require_sha256(
        checkpoint.get("sha256"),
        f"{candidate_id} checkpoint SHA-256",
    )
    id_validation = _validate_id_metrics(
        checkpoint.get("id_validation"),
        candidate_id=candidate_id,
        expected_sample_count=expected_sample_count,
        expected_output_shape=expected_output_shape,
    )
    eligibility = _validate_eligibility(
        checkpoint.get("id_eligibility"),
        candidate_id=candidate_id,
        id_metrics=id_validation,
        expected_output_shape=expected_output_shape,
        catastrophe_threshold=catastrophe_threshold,
    )
    checkpoint_payload, observed_sha256 = _load_checkpoint_bytes(
        resolved_path,
        candidate_id=candidate_id,
        expected_sha256=recorded_sha256,
    )
    _validate_checkpoint_payload(
        checkpoint_payload,
        candidate_id=candidate_id,
        seed=seed,
        epoch=epoch,
        expected_model_config=model_config,
        expected_run_provenance=run_provenance,
        expected_sample_count=expected_sample_count,
        expected_output_shape=expected_output_shape,
        catastrophe_threshold=catastrophe_threshold,
        summary_metrics=id_validation,
        summary_eligibility=eligibility,
    )
    return {
        "candidate_id": candidate_id,
        "training_run_index": training_run_index,
        "seed": seed,
        "epoch": epoch,
        "checkpoint_path": str(resolved_path),
        "checkpoint_sha256": observed_sha256,
        "checkpoint_provenance_sha256": canonical_sha256(
            dict(run_provenance)
        ),
        "id_validation": id_validation,
        "id_eligibility": eligibility,
    }


def _validate_production_library_inputs(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_config: FNO2dConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    provenance: Mapping[str, Any],
) -> None:
    _compare_exact(
        model_config.to_dict(),
        _PRODUCTION_MODEL_CONFIG,
        "model_config",
    )
    _compare_exact(
        training_config.to_dict(),
        _PRODUCTION_TRAINING_CONFIG,
        "training_config",
    )
    if tuple(seeds) != FNO8_SEEDS:
        raise ValueError(f"seeds must be exactly {list(FNO8_SEEDS)}")
    if tuple(train_dataset.features.shape) != (128, 21, 48, 5):
        raise ValueError("production train dataset must have shape (128,21,48,5)")
    if tuple(train_dataset.targets.shape) != (128, 21, 48):
        raise ValueError("production train targets must have shape (128,21,48)")
    if tuple(id_validation_dataset.features.shape) != (32, 21, 48, 5):
        raise ValueError(
            "production ID dataset must have shape (32,21,48,5)"
        )
    if tuple(id_validation_dataset.targets.shape) != (32, 21, 48):
        raise ValueError("production ID targets must have shape (32,21,48)")
    if provenance.get("ood_truth_accessed") is not False:
        raise ValueError("production provenance must attest no OOD truth access")
    for key in (
        "config_sha256",
        "config_file_sha256",
        "experiment_code_sha256",
        "data_protocol_config_sha256",
        "truth_code_sha256",
    ):
        _require_sha256(provenance.get(key), f"provenance.{key}")
    if provenance.get("allowed_supervised_splits") != [
        "train",
        "id_validation",
    ]:
        raise ValueError("production supervised split contract mismatch")
    input_hashes = _require_mapping(
        provenance.get("input_set_sha256"),
        "provenance.input_set_sha256",
    )
    _require_exact_keys(
        input_hashes,
        {"train", "id_validation"},
        "provenance.input_set_sha256",
    )
    for split, value in input_hashes.items():
        _require_sha256(value, f"provenance input hash {split}")


def _train_fno_candidate_library_core(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_config: FNO2dConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
    trainer: Trainer,
    schema: str,
) -> Path:
    resolved_seeds = tuple(
        _strict_positive_integer(seed, "candidate seed") for seed in seeds
    )
    if len(resolved_seeds) != 4 or len(set(resolved_seeds)) != 4:
        raise ValueError("the natural FNO8 library requires four unique seeds")
    if len(training_config.checkpoint_epochs) != 2:
        raise ValueError(
            "the natural FNO8 library requires exactly mid/final checkpoints"
        )
    if training_config.epochs != training_config.checkpoint_epochs[-1]:
        raise ValueError("the final checkpoint must equal the training epoch count")
    artifact_directory = _ensure_real_directory(
        artifact_directory,
        create=True,
    )
    manifest_path = artifact_directory / "candidate_library_manifest.json"
    failure_path = artifact_directory / "candidate_library_failure.json"
    runs_directory = artifact_directory / "runs"
    for reserved in (manifest_path, failure_path, runs_directory):
        if _path_lexists(reserved):
            raise FileExistsError(reserved)
    runs_directory.mkdir(exist_ok=False)

    candidates: list[dict[str, Any]] = []
    completed_run_records: list[dict[str, Any]] = []
    active_seed: int | None = None
    try:
        for run_index, seed in enumerate(resolved_seeds):
            active_seed = seed
            run_directory = runs_directory / f"seed_{seed}"
            if _path_lexists(run_directory):
                raise FileExistsError(run_directory)
            run_directory.mkdir(exist_ok=False)
            run_provenance = _expected_run_provenance(
                provenance,
                schema=schema,
                seeds=resolved_seeds,
                checkpoint_epochs=training_config.checkpoint_epochs,
                run_index=run_index,
            )
            summary = dict(
                trainer(
                    train_dataset=train_dataset,
                    id_validation_dataset=id_validation_dataset,
                    model_config=model_config,
                    training_config=training_config,
                    seed=seed,
                    device=device,
                    artifact_directory=run_directory,
                    provenance=run_provenance,
                )
            )
            if summary.get("status") != "completed":
                raise RuntimeError(f"seed {seed} training did not complete")
            if type(summary.get("seed")) is not int or summary["seed"] != seed:
                raise RuntimeError(f"seed {seed} training summary seed mismatch")
            checkpoints_raw = summary.get("checkpoints")
            if not isinstance(checkpoints_raw, list):
                raise RuntimeError(f"seed {seed} summary has no checkpoint list")
            if (
                len(checkpoints_raw) != 2
                or type(summary.get("checkpoint_count")) is not int
                or summary["checkpoint_count"] != 2
            ):
                raise RuntimeError(
                    f"seed {seed} must produce exactly two checkpoints"
                )
            run_candidates = [
                _candidate_record(
                    _require_mapping(checkpoint, "checkpoint"),
                    seed=seed,
                    epoch=epoch,
                    training_run_index=run_index,
                    run_directory=run_directory,
                    model_config=model_config.to_dict(),
                    run_provenance=run_provenance,
                    expected_sample_count=len(id_validation_dataset),
                    expected_output_shape=tuple(
                        int(value)
                        for value in id_validation_dataset.targets.shape[-2:]
                    ),
                    catastrophe_threshold=training_config.catastrophe_threshold,
                )
                for checkpoint, epoch in zip(
                    checkpoints_raw,
                    training_config.checkpoint_epochs,
                    strict=True,
                )
            ]
            ineligible = [
                record
                for record in run_candidates
                if not record["id_eligibility"]["eligible"]
            ]
            if type(summary.get("all_checkpoints_eligible")) is not bool:
                raise RuntimeError(
                    f"seed {seed} eligibility summary must be boolean"
                )
            if summary["all_checkpoints_eligible"] != (not ineligible):
                raise RuntimeError(
                    f"seed {seed} eligibility summary is inconsistent"
                )
            candidates.extend(run_candidates)
            completed_run_records.append(
                {
                    "training_run_index": run_index,
                    "seed": seed,
                    "artifact_directory": str(run_directory),
                    "checkpoint_count": len(run_candidates),
                    "all_checkpoints_eligible": not ineligible,
                    "provenance": run_provenance,
                    "metrics_path": summary.get("metrics_path"),
                    "training_wall_seconds": _require_real_number(
                        summary.get("training_wall_seconds"),
                        f"seed {seed} training_wall_seconds",
                    ),
                }
            )
            if ineligible:
                rejected = ", ".join(
                    record["candidate_id"] for record in ineligible
                )
                raise CandidateEligibilityError(
                    f"ID eligibility rejected {rejected}; the entire FNO8 "
                    "library is aborted without replacement"
                )

        if len(candidates) != 8 or len(
            {record["candidate_id"] for record in candidates}
        ) != 8:
            raise RuntimeError("candidate library did not produce exactly 8 IDs")
        manifest = {
            "schema": schema,
            "status": "frozen",
            "candidate_count": 8,
            "candidate_axis_order": [
                "training seed order",
                "mid/final checkpoint order",
            ],
            "seeds": list(resolved_seeds),
            "checkpoint_epochs": list(training_config.checkpoint_epochs),
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "eligibility_contract": {
                "data_splits": ["train", "id_validation"],
                "checks": sorted(ID_GATE_CHECKS),
                "all_candidates_must_pass": True,
                "replacement_allowed": False,
            },
            "candidates": candidates,
            "training_runs": completed_run_records,
            "provenance": dict(provenance),
            "ood_inputs_materialized": False,
            "ood_truth_accessed": False,
        }
        _exclusive_json_write(manifest_path, manifest)
        return manifest_path
    except BaseException as error:
        failure = {
            "schema": "burgers-fno8-candidate-library-failure-v1",
            "status": "failed",
            "active_seed": active_seed,
            "completed_training_runs": completed_run_records,
            "observed_candidates": candidates,
            "error_type": type(error).__name__,
            "error": str(error),
            "ood_inputs_materialized": False,
            "ood_truth_accessed": False,
            "replacement_attempted": False,
        }
        _exclusive_json_write(failure_path, failure)
        raise


def train_fno_candidate_library(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_config: FNO2dConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
    trainer: Trainer = train_fno_smoke,
) -> Path:
    """Build the exact preregistered production FNO8 candidate library."""

    _validate_production_library_inputs(
        train_dataset=train_dataset,
        id_validation_dataset=id_validation_dataset,
        model_config=model_config,
        training_config=training_config,
        seeds=seeds,
        provenance=provenance,
    )
    return _train_fno_candidate_library_core(
        train_dataset=train_dataset,
        id_validation_dataset=id_validation_dataset,
        model_config=model_config,
        training_config=training_config,
        seeds=seeds,
        device=device,
        artifact_directory=artifact_directory,
        provenance=provenance,
        trainer=trainer,
        schema=CANDIDATE_LIBRARY_SCHEMA,
    )


def _train_fno_candidate_library_test_only(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_config: FNO2dConfig,
    training_config: FNOTrainingConfig,
    seeds: Sequence[int],
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
    trainer: Trainer = train_fno_smoke,
) -> Path:
    """Exercise the producer on tiny fixtures under a non-production schema."""

    if provenance.get("ood_truth_accessed") is not False:
        raise ValueError("test provenance must attest no OOD truth access")
    return _train_fno_candidate_library_core(
        train_dataset=train_dataset,
        id_validation_dataset=id_validation_dataset,
        model_config=model_config,
        training_config=training_config,
        seeds=seeds,
        device=device,
        artifact_directory=artifact_directory,
        provenance=provenance,
        trainer=trainer,
        schema=_TEST_CANDIDATE_LIBRARY_SCHEMA,
    )


def _validate_manifest_for_prediction(
    manifest: Mapping[str, Any],
    *,
    schema: str,
    expected_seeds: tuple[int, ...],
    expected_checkpoint_epochs: tuple[int, ...],
    expected_model_config: Mapping[str, Any],
    expected_training_config: Mapping[str, Any],
    expected_sample_count: int,
    expected_output_shape: tuple[int, int],
) -> tuple[tuple[dict[str, Any], Mapping[str, Any]], ...]:
    _require_exact_keys(
        manifest,
        {
            "schema",
            "status",
            "candidate_count",
            "candidate_axis_order",
            "seeds",
            "checkpoint_epochs",
            "model_config",
            "training_config",
            "eligibility_contract",
            "candidates",
            "training_runs",
            "provenance",
            "ood_inputs_materialized",
            "ood_truth_accessed",
        },
        "candidate manifest",
    )
    if manifest.get("schema") != schema:
        raise ValueError("candidate library schema mismatch")
    if manifest.get("status") != "frozen":
        raise ValueError("candidate library status must be frozen")
    if manifest.get("ood_inputs_materialized") is not False:
        raise ValueError("candidate library materialized OOD inputs too early")
    if manifest.get("ood_truth_accessed") is not False:
        raise ValueError("candidate library does not attest zero OOD truth access")
    manifest_provenance = _require_mapping(
        manifest.get("provenance"),
        "manifest provenance",
    )
    if manifest_provenance.get("ood_truth_accessed") is not False:
        raise ValueError("manifest provenance must attest zero OOD truth access")
    for key in (
        "config_sha256",
        "config_file_sha256",
        "experiment_code_sha256",
    ):
        _require_sha256(manifest_provenance.get(key), f"manifest {key}")
    training_input_hashes = _require_mapping(
        manifest_provenance.get("input_set_sha256"),
        "manifest training input hashes",
    )
    _require_exact_keys(
        training_input_hashes,
        {"train", "id_validation"},
        "manifest training input hashes",
    )
    for split, digest in training_input_hashes.items():
        _require_sha256(digest, f"manifest {split} input digest")
    if type(manifest.get("candidate_count")) is not int or manifest[
        "candidate_count"
    ] != 8:
        raise ValueError("candidate library must contain exactly 8 candidates")
    if manifest.get("candidate_axis_order") != [
        "training seed order",
        "mid/final checkpoint order",
    ]:
        raise ValueError("candidate axis order mismatch")
    _compare_exact(
        manifest.get("model_config"),
        dict(expected_model_config),
        "candidate manifest model_config",
    )
    _compare_exact(
        manifest.get("training_config"),
        dict(expected_training_config),
        "candidate manifest training_config",
    )
    expected_contract = {
        "data_splits": ["train", "id_validation"],
        "checks": sorted(ID_GATE_CHECKS),
        "all_candidates_must_pass": True,
        "replacement_allowed": False,
    }
    _compare_exact(
        manifest.get("eligibility_contract"),
        expected_contract,
        "candidate manifest eligibility_contract",
    )
    raw_candidates = manifest.get("candidates")
    if not isinstance(raw_candidates, list) or len(raw_candidates) != 8:
        raise ValueError("candidate manifest must list exactly 8 candidates")
    records = tuple(
        dict(_require_mapping(value, "candidate"))
        for value in raw_candidates
    )
    for record in records:
        if type(record.get("candidate_id")) is not str:
            raise ValueError("candidate_id must be a string")
        for name in ("training_run_index", "seed", "epoch"):
            if type(record.get(name)) is not int:
                raise ValueError(f"candidate {name} must be an integer")
    candidate_ids = [record["candidate_id"] for record in records]
    if len(set(candidate_ids)) != 8 or any(not value for value in candidate_ids):
        raise ValueError("candidate IDs must be nonempty and unique")
    seeds = tuple(
        _strict_positive_integer(value, "manifest seed")
        for value in manifest.get("seeds", ())
    )
    checkpoint_epochs = tuple(
        _strict_positive_integer(value, "manifest checkpoint epoch")
        for value in manifest.get("checkpoint_epochs", ())
    )
    if seeds != expected_seeds:
        raise ValueError(f"candidate manifest seeds must be {list(expected_seeds)}")
    if checkpoint_epochs != expected_checkpoint_epochs:
        raise ValueError(
            "candidate manifest checkpoint epochs must be "
            f"{list(expected_checkpoint_epochs)}"
        )
    expected_coordinates = [
        (run_index, seed, epoch, _candidate_id(seed, epoch))
        for run_index, seed in enumerate(seeds)
        for epoch in checkpoint_epochs
    ]
    observed_coordinates = [
        (
            int(record.get("training_run_index", -1)),
            int(record.get("seed", -1)),
            int(record.get("epoch", -1)),
            str(record.get("candidate_id")),
        )
        for record in records
    ]
    if observed_coordinates != expected_coordinates:
        raise ValueError(
            "candidate records must follow the frozen seed then mid/final order"
        )
    raw_runs = manifest.get("training_runs")
    if not isinstance(raw_runs, list) or len(raw_runs) != 4:
        raise ValueError("candidate manifest must contain exactly four runs")
    runs = tuple(dict(_require_mapping(value, "training run")) for value in raw_runs)
    for run_index, (run, seed) in enumerate(
        zip(runs, expected_seeds, strict=True)
    ):
        _require_exact_keys(
            run,
            {
                "training_run_index",
                "seed",
                "artifact_directory",
                "checkpoint_count",
                "all_checkpoints_eligible",
                "provenance",
                "metrics_path",
                "training_wall_seconds",
            },
            f"training run {run_index}",
        )
        if (
            type(run["training_run_index"]) is not int
            or run["training_run_index"] != run_index
            or type(run["seed"]) is not int
            or run["seed"] != seed
            or type(run["checkpoint_count"]) is not int
            or run["checkpoint_count"] != 2
            or run["all_checkpoints_eligible"] is not True
        ):
            raise ValueError(f"training run {run_index} contract mismatch")
        artifact_value = run["artifact_directory"]
        if type(artifact_value) is not str or not Path(artifact_value).is_absolute():
            raise ValueError(
                f"training run {run_index} artifact_directory must be absolute"
            )
        _reject_symlink_components(Path(artifact_value))
        run_directory = Path(artifact_value).resolve(strict=True)
        if not run_directory.is_dir():
            raise NotADirectoryError(run_directory)
        expected_run_provenance = _expected_run_provenance(
            manifest_provenance,
            schema=schema,
            seeds=expected_seeds,
            checkpoint_epochs=expected_checkpoint_epochs,
            run_index=run_index,
        )
        _compare_exact(
            run["provenance"],
            expected_run_provenance,
            f"training run {run_index} provenance",
        )
        seconds = _require_real_number(
            run["training_wall_seconds"],
            f"training run {run_index} seconds",
        )
        if seconds < 0.0:
            raise ValueError("training wall seconds must be nonnegative")
    loaded: list[tuple[dict[str, Any], Mapping[str, Any]]] = []
    for record in records:
        _require_exact_keys(
            record,
            {
                "candidate_id",
                "training_run_index",
                "seed",
                "epoch",
                "checkpoint_path",
                "checkpoint_sha256",
                "checkpoint_provenance_sha256",
                "id_validation",
                "id_eligibility",
            },
            "candidate record",
        )
        candidate_id = str(record["candidate_id"])
        metrics = _validate_id_metrics(
            record.get("id_validation"),
            candidate_id=candidate_id,
            expected_sample_count=expected_sample_count,
            expected_output_shape=expected_output_shape,
        )
        eligibility = _validate_eligibility(
            record.get("id_eligibility"),
            candidate_id=candidate_id,
            id_metrics=metrics,
            expected_output_shape=expected_output_shape,
            catastrophe_threshold=float(
                expected_training_config["catastrophe_threshold"]
            ),
        )
        if not eligibility["eligible"]:
            raise CandidateEligibilityError(
                f"{candidate_id} failed ID eligibility; OOD production is forbidden"
            )
        checkpoint_path_value = record.get("checkpoint_path")
        if (
            type(checkpoint_path_value) is not str
            or not Path(checkpoint_path_value).is_absolute()
        ):
            raise ValueError(f"{candidate_id} checkpoint path must be absolute")
        checkpoint_path = Path(checkpoint_path_value)
        expected_sha256 = _require_sha256(
            record.get("checkpoint_sha256"),
            f"{candidate_id} checkpoint SHA-256",
        )
        run_index = record["training_run_index"]
        run_directory = Path(runs[run_index]["artifact_directory"]).resolve(
            strict=True
        )
        try:
            checkpoint_path.resolve(strict=True).relative_to(run_directory)
        except ValueError as error:
            raise RuntimeError(
                f"{candidate_id} checkpoint escapes its run directory"
            ) from error
        expected_run_provenance = _require_mapping(
            runs[run_index]["provenance"],
            f"{candidate_id} run provenance",
        )
        provenance_sha256 = _require_sha256(
            record.get("checkpoint_provenance_sha256"),
            f"{candidate_id} checkpoint provenance SHA-256",
        )
        if canonical_sha256(dict(expected_run_provenance)) != provenance_sha256:
            raise RuntimeError(f"{candidate_id} provenance digest mismatch")
        checkpoint, _ = _load_checkpoint_bytes(
            checkpoint_path,
            candidate_id=candidate_id,
            expected_sha256=expected_sha256,
        )
        _validate_checkpoint_payload(
            checkpoint,
            candidate_id=candidate_id,
            seed=record["seed"],
            epoch=record["epoch"],
            expected_model_config=expected_model_config,
            expected_run_provenance=expected_run_provenance,
            expected_sample_count=expected_sample_count,
            expected_output_shape=expected_output_shape,
            catastrophe_threshold=float(
                expected_training_config["catastrophe_threshold"]
            ),
            summary_metrics=metrics,
            summary_eligibility=eligibility,
        )
        record["id_validation"] = metrics
        record["id_eligibility"] = eligibility
        loaded.append((record, checkpoint))
    return tuple(loaded)


def _load_candidate_model(
    record: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    *,
    device: torch.device,
    expected_model_config: Mapping[str, Any],
) -> torch.nn.Module:
    candidate_id = str(record["candidate_id"])
    checkpoint_model_config = dict(
        _require_mapping(checkpoint.get("model_config"), "model_config")
    )
    _compare_exact(
        checkpoint_model_config,
        dict(expected_model_config),
        f"{candidate_id} checkpoint model config",
    )
    model_config = FNO2dConfig.from_mapping(checkpoint_model_config)
    state_dict = _require_mapping(
        checkpoint.get("model_state_dict"),
        "model_state_dict",
    )
    model = build_fno2d(model_config)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)


def _predict_candidate(
    model: torch.nn.Module,
    features: Float32Array,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[Float32Array, float]:
    model.eval()
    outputs: list[Float32Array] = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(
                device
            )
            predictions = model(batch)
            expected_shape = (
                batch.shape[0],
                features.shape[1],
                features.shape[2],
            )
            if tuple(predictions.shape) != expected_shape:
                raise RuntimeError(
                    "candidate OOD prediction grid mismatch: expected "
                    f"{expected_shape}, observed {tuple(predictions.shape)}"
                )
            if not bool(torch.isfinite(predictions).all().item()):
                raise FloatingPointError(
                    "candidate produced non-finite OOD output; the bundle is "
                    "aborted without filtering or replacement"
                )
            outputs.append(
                predictions.detach().cpu().numpy().astype(
                    np.float32,
                    copy=False,
                )
            )
    return np.concatenate(outputs, axis=0), time.perf_counter() - started


def _write_truth_free_ood_bundle(
    path: Path,
    *,
    inputs: OODInputArrays,
    candidate_records: Sequence[Mapping[str, Any]],
    candidate_trajectories: Float32Array,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    metadata: Mapping[str, Any],
) -> None:
    """Publish a no-overwrite NPZ and its mandatory matching sidecar.

    The hard-link publication primitive makes each individual file visible
    only when complete.  A reader racing the short NPZ-before-sidecar window
    fails closed because the loader requires and compares the sidecar.
    """

    descriptors_json = np.asarray(
        [
            json.dumps(
                descriptor,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            for descriptor in inputs.input_descriptors
        ],
        dtype=np.str_,
    )
    payloads: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(inputs.sample_ids, dtype=np.str_),
        "sample_split_labels": np.asarray(
            inputs.sample_split_labels,
            dtype=np.str_,
        ),
        "candidate_ids": np.asarray(
            [record["candidate_id"] for record in candidate_records],
            dtype=np.str_,
        ),
        "candidate_trajectories": np.asarray(
            candidate_trajectories,
            dtype=np.float32,
        ),
        "physical_times": np.asarray(time_grid.physical, dtype=np.float64),
        "physical_length": np.asarray(
            grid.physical_length,
            dtype=np.float64,
        ),
        "initial_states": inputs.initial_states,
        "viscosities": inputs.viscosities,
        "forcing_trajectories": inputs.forcing_trajectories,
        "input_descriptors_json": descriptors_json,
        "candidate_checkpoint_sha256": np.asarray(
            [record["checkpoint_sha256"] for record in candidate_records],
            dtype=np.str_,
        ),
        "candidate_seed": np.asarray(
            [record["seed"] for record in candidate_records],
            dtype=np.int64,
        ),
        "candidate_checkpoint_epoch": np.asarray(
            [record["epoch"] for record in candidate_records],
            dtype=np.int64,
        ),
        "candidate_id_eligible": np.asarray(
            [
                record["id_eligibility"]["eligible"]
                for record in candidate_records
            ],
            dtype=np.bool_,
        ),
    }
    payload_records = _payload_records(payloads)
    resolved_metadata = {
        **dict(metadata),
        "payload_sha256": payload_records,
    }
    if resolved_metadata.get("ood_truth_accessed") is not False:
        raise ValueError("truth-free bundle metadata must attest no truth access")
    if any("truth" in key.lower() for key in payloads):
        raise RuntimeError("truth-like array keys are forbidden in the OOD bundle")
    sidecar_path = path.with_suffix(".json")
    if _path_lexists(path) or _path_lexists(sidecar_path):
        raise FileExistsError(
            path if _path_lexists(path) else sidecar_path
        )
    bundle_stream = io.BytesIO()
    np.savez_compressed(
        bundle_stream,
        metadata_json=np.asarray(
            json.dumps(
                resolved_metadata,
                sort_keys=True,
                allow_nan=False,
            )
        ),
        **payloads,
    )
    bundle_bytes = bundle_stream.getvalue()
    sidecar_bytes = (
        json.dumps(
            resolved_metadata,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _publish_new_bytes(path, bundle_bytes)
    try:
        _publish_new_bytes(sidecar_path, sidecar_bytes)
    except BaseException:
        if (
            _path_lexists(path)
            and hashlib.sha256(
                _read_regular_file_bytes(path, name="partial OOD bundle")
            ).digest()
            == hashlib.sha256(bundle_bytes).digest()
        ):
            path.unlink()
        raise


def _validate_prediction_grid(
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_counts: Mapping[str, int] | None,
    batch_size: int,
    output_path: Path,
    production: bool,
) -> tuple[dict[str, int], int]:
    batch_size = _strict_positive_integer(batch_size, "batch_size")
    _require_basename(output_path.name, "output_path.name")
    _reject_symlink_components(output_path.parent)
    sidecar_path = output_path.with_suffix(".json")
    if _path_lexists(output_path) or _path_lexists(sidecar_path):
        raise FileExistsError(
            output_path if _path_lexists(output_path) else sidecar_path
        )
    resolved_counts = (
        {split: 30 for split in PILOT_OOD_SPLITS}
        if split_counts is None
        else dict(split_counts)
    )
    if production:
        expected_times = np.linspace(0.0, 0.2, 21, dtype=np.float64)
        if (
            grid.num_points != 48
            or type(grid.physical_length) is not float
            or grid.physical_length != 6.283185307179586
            or not np.array_equal(time_grid.physical, expected_times)
            or resolved_counts != {split: 30 for split in PILOT_OOD_SPLITS}
            or batch_size != 16
        ):
            raise ValueError("production OOD grid/count/batch contract mismatch")
        if output_path.name != "pilot_ood_fno8_predictions.npz":
            raise ValueError("production OOD output name mismatch")
    else:
        resolved_counts = {
            str(split): _strict_positive_integer(count, f"split count {split}")
            for split, count in resolved_counts.items()
        }
        if set(resolved_counts) != set(PILOT_OOD_SPLITS):
            raise ValueError("test OOD split contract mismatch")
    return resolved_counts, batch_size


def _produce_truth_free_ood_predictions_core(
    *,
    candidate_manifest_path: Path,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_counts: Mapping[str, int] | None,
    batch_size: int,
    device: torch.device,
    output_path: Path,
    provenance: Mapping[str, Any],
    production: bool,
) -> dict[str, Any]:
    resolved_counts, batch_size = _validate_prediction_grid(
        grid=grid,
        time_grid=time_grid,
        split_counts=split_counts,
        batch_size=batch_size,
        output_path=output_path,
        production=production,
    )
    manifest_parent = _ensure_real_directory(
        candidate_manifest_path.parent,
        create=False,
    )
    output_parent = _ensure_real_directory(output_path.parent, create=False)
    if output_parent != manifest_parent:
        raise ValueError(
            "OOD bundle must be published beside the candidate manifest"
        )
    manifest, manifest_sha256 = _read_json_mapping(
        candidate_manifest_path,
        name="candidate manifest",
    )
    if production:
        schema = CANDIDATE_LIBRARY_SCHEMA
        bundle_schema = TRUTH_FREE_OOD_BUNDLE_SCHEMA
        expected_seeds = FNO8_SEEDS
        expected_epochs = FNO8_CHECKPOINT_EPOCHS
        expected_model = _PRODUCTION_MODEL_CONFIG
        expected_training = _PRODUCTION_TRAINING_CONFIG
        expected_id_count = 32
        expected_output_shape = (21, 48)
    else:
        schema = _TEST_CANDIDATE_LIBRARY_SCHEMA
        bundle_schema = _TEST_TRUTH_FREE_OOD_BUNDLE_SCHEMA
        expected_seeds = tuple(manifest.get("seeds", ()))
        expected_epochs = tuple(manifest.get("checkpoint_epochs", ()))
        expected_model = dict(
            _require_mapping(manifest.get("model_config"), "model_config")
        )
        expected_training = dict(
            _require_mapping(manifest.get("training_config"), "training_config")
        )
        raw_candidates = manifest.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("test manifest has no candidates")
        first_metrics = _require_mapping(
            _require_mapping(raw_candidates[0], "candidate").get(
                "id_validation"
            ),
            "ID metrics",
        )
        expected_id_count = _strict_positive_integer(
            first_metrics.get("sample_count"),
            "ID sample count",
        )
        raw_shape = first_metrics.get("output_shape")
        if type(raw_shape) is not list or len(raw_shape) != 2:
            raise ValueError("test ID shape contract is invalid")
        expected_output_shape = tuple(
            _strict_positive_integer(value, "ID output shape")
            for value in raw_shape
        )
    loaded_candidates = _validate_manifest_for_prediction(
        manifest,
        schema=schema,
        expected_seeds=expected_seeds,
        expected_checkpoint_epochs=expected_epochs,
        expected_model_config=expected_model,
        expected_training_config=expected_training,
        expected_sample_count=expected_id_count,
        expected_output_shape=expected_output_shape,
    )
    candidate_records = tuple(value[0] for value in loaded_candidates)

    manifest_provenance = _require_mapping(
        manifest.get("provenance"),
        "manifest provenance",
    )
    for key in (
        "config_sha256",
        "config_file_sha256",
        "experiment_code_sha256",
    ):
        supplied = _require_sha256(provenance.get(key), key)
        if manifest_provenance.get(key) != supplied:
            raise RuntimeError(f"{key} differs between training and OOD production")
    if production:
        _validate_source_hashes(
            provenance.get("experiment_source_sha256"),
            production=True,
        )

    # Read, hash, deserialize, cross-check, and strict-load every checkpoint
    # on CPU before any OOD descriptor is materialized.
    validated_models = tuple(
        _load_candidate_model(
            record,
            checkpoint,
            device=torch.device("cpu"),
            expected_model_config=expected_model,
        )
        for record, checkpoint in loaded_candidates
    )
    inputs = materialize_pilot_ood_inputs(
        protocol_config_path=protocol_config_path,
        grid=grid,
        time_grid=time_grid,
        split_counts=resolved_counts,
    )
    predictions: list[Float32Array] = []
    inference_records: list[dict[str, Any]] = []
    for (record, _), cpu_model in zip(
        loaded_candidates,
        validated_models,
        strict=True,
    ):
        model = cpu_model.to(device)
        candidate_predictions, inference_seconds = _predict_candidate(
            model,
            inputs.features,
            batch_size=batch_size,
            device=device,
        )
        predictions.append(candidate_predictions)
        inference_records.append(
            {
                "candidate_id": record["candidate_id"],
                "seconds": inference_seconds,
                "seconds_per_sample": (
                    inference_seconds / len(inputs.sample_ids)
                ),
            }
        )
        del model
    candidate_trajectories = np.stack(predictions, axis=1)
    expected_shape = (
        len(inputs.sample_ids),
        8,
        time_grid.physical.size,
        grid.num_points,
    )
    if candidate_trajectories.shape != expected_shape:
        raise RuntimeError(
            f"FNO8 OOD predictions have shape {candidate_trajectories.shape}, "
            f"expected {expected_shape}"
        )

    x_normalized = np.asarray(
        grid.physical_points / grid.physical_length,
        dtype=np.float64,
    )
    metadata = {
        "schema": bundle_schema,
        "sample_count": len(inputs.sample_ids),
        "sample_split_counts": dict(inputs.metadata["split_counts"]),
        "candidate_count": 8,
        "candidate_ids": [
            str(record["candidate_id"]) for record in candidate_records
        ],
        "candidate_seeds": [
            int(record["seed"]) for record in candidate_records
        ],
        "candidate_checkpoint_epochs": [
            int(record["epoch"]) for record in candidate_records
        ],
        "candidate_checkpoint_sha256": [
            str(record["checkpoint_sha256"]) for record in candidate_records
        ],
        "candidate_id_eligibility": [
            dict(record["id_eligibility"]) for record in candidate_records
        ],
        "candidate_id_validation": [
            dict(record["id_validation"]) for record in candidate_records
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
            "x_normalized_sha256": _array_payload_record(
                "x_normalized",
                x_normalized,
            )["sha256"],
            "t_normalized_sha256": _array_payload_record(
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
            manifest_provenance.get("input_set_sha256", {})
        ),
        "candidate_library_manifest_sha256": manifest_sha256,
        "eligibility_scope": ["train", "id_validation"],
        "eligibility_inputs": sorted(ID_GATE_CHECKS),
        "ood_candidate_filtering": False,
        "candidate_replacement": False,
        "ood_truth_accessed": False,
        "inference": inference_records,
    }
    _write_truth_free_ood_bundle(
        output_path,
        inputs=inputs,
        candidate_records=candidate_records,
        candidate_trajectories=candidate_trajectories,
        grid=grid,
        time_grid=time_grid,
        metadata=metadata,
    )
    _load_truth_free_ood_bundle_core(output_path, production=production)
    return {
        "status": "completed",
        "bundle_path": str(output_path.resolve()),
        "bundle_sha256": hashlib.sha256(
            _read_regular_file_bytes(output_path, name="OOD bundle")
        ).hexdigest(),
        "candidate_trajectories_shape": list(candidate_trajectories.shape),
        "candidate_count": 8,
        "sample_count": len(inputs.sample_ids),
        "sample_split_counts": dict(inputs.metadata["split_counts"]),
        "candidate_library_manifest_sha256": manifest_sha256,
        "input_set_sha256": inputs.metadata["input_set_sha256"],
        "ood_truth_accessed": False,
    }


def produce_truth_free_ood_predictions(
    *,
    candidate_manifest_path: Path,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_counts: Mapping[str, int] | None,
    batch_size: int,
    device: torch.device,
    output_path: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the exact production FNO8 manifest on frozen truth-free inputs."""

    return _produce_truth_free_ood_predictions_core(
        candidate_manifest_path=candidate_manifest_path,
        protocol_config_path=protocol_config_path,
        grid=grid,
        time_grid=time_grid,
        split_counts=split_counts,
        batch_size=batch_size,
        device=device,
        output_path=output_path,
        provenance=provenance,
        production=True,
    )


def _produce_truth_free_ood_predictions_test_only(
    *,
    candidate_manifest_path: Path,
    protocol_config_path: Path,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    split_counts: Mapping[str, int] | None,
    batch_size: int,
    device: torch.device,
    output_path: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    return _produce_truth_free_ood_predictions_core(
        candidate_manifest_path=candidate_manifest_path,
        protocol_config_path=protocol_config_path,
        grid=grid,
        time_grid=time_grid,
        split_counts=split_counts,
        batch_size=batch_size,
        device=device,
        output_path=output_path,
        provenance=provenance,
        production=False,
    )


def _require_unicode_array(
    values: NDArray[Any],
    *,
    shape: tuple[int, ...],
    name: str,
) -> None:
    if values.dtype.kind != "U" or values.shape != shape:
        raise ValueError(f"{name} must be a Unicode array with shape {shape}")
    if not values.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


def _require_array_contract(
    values: NDArray[Any],
    *,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
    name: str,
) -> None:
    if values.dtype != dtype or values.shape != shape:
        raise ValueError(
            f"{name} must have dtype {dtype} and shape {shape}; "
            f"observed dtype={values.dtype}, shape={values.shape}"
        )
    if not values.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


def _validate_source_hashes(
    value: Any,
    *,
    production: bool,
) -> dict[str, str]:
    hashes = dict(_require_mapping(value, "code_source_sha256"))
    if production:
        _require_exact_keys(
            hashes,
            {
                "build_burgers_fno8_library.py",
                "burgers.py",
                "data.py",
                "library.py",
                "models.py",
                "training.py",
            },
            "code_source_sha256",
        )
    for name, digest in hashes.items():
        _require_basename(name, "source filename")
        _require_sha256(digest, f"source digest {name}")
    return hashes


def _validate_descriptor(
    value: Any,
    *,
    index: int,
    sample_id: str,
    split: str,
    viscosity: np.float32,
    initial_state: Float32Array,
    forcing: Float32Array,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> dict[str, Any]:
    descriptor = dict(
        _require_mapping(value, f"input descriptor {index}")
    )
    _require_exact_keys(
        descriptor,
        _DESCRIPTOR_KEYS,
        f"input descriptor {index}",
    )
    if (
        type(descriptor["sample_id"]) is not str
        or descriptor["sample_id"] != sample_id
        or type(descriptor["split"]) is not str
        or descriptor["split"] != split
    ):
        raise RuntimeError(f"input descriptor {index} identity mismatch")
    if type(descriptor["viscosity"]) is not float:
        raise ValueError(f"input descriptor {index} viscosity must be float")
    if (
        not np.isfinite(descriptor["viscosity"])
        or descriptor["viscosity"] <= 0.0
        or np.float32(descriptor["viscosity"]) != viscosity
    ):
        raise RuntimeError(f"input descriptor {index} viscosity mismatch")
    for name in (
        "initial_sine",
        "initial_cosine",
        "forcing_sine",
        "forcing_cosine",
    ):
        coefficients = descriptor[name]
        if (
            type(coefficients) is not list
            or not coefficients
            or any(type(item) is not float for item in coefficients)
            or not np.all(np.isfinite(coefficients))
        ):
            raise ValueError(
                f"input descriptor {index} {name} must be finite floats"
            )
    for name in (
        "forcing_temporal_modulation",
        "forcing_temporal_phase",
    ):
        if type(descriptor[name]) is not float or not np.isfinite(
            descriptor[name]
        ):
            raise ValueError(
                f"input descriptor {index} {name} must be finite float"
            )
    if type(descriptor["forcing_temporal_cycles"]) is not int:
        raise ValueError(
            f"input descriptor {index} temporal cycles must be integer"
        )
    spec = BurgersInputSpec(
        sample_id=descriptor["sample_id"],
        split=descriptor["split"],
        viscosity=descriptor["viscosity"],
        initial_sine=tuple(descriptor["initial_sine"]),
        initial_cosine=tuple(descriptor["initial_cosine"]),
        forcing_sine=tuple(descriptor["forcing_sine"]),
        forcing_cosine=tuple(descriptor["forcing_cosine"]),
        forcing_temporal_modulation=descriptor[
            "forcing_temporal_modulation"
        ],
        forcing_temporal_cycles=descriptor["forcing_temporal_cycles"],
        forcing_temporal_phase=descriptor["forcing_temporal_phase"],
    )
    expected_initial = np.asarray(
        spec.initial_state(grid.physical_points),
        dtype=np.float32,
    )
    expected_forcing = np.asarray(
        spec.forcing(
            time_grid.physical,
            grid.physical_points,
            physical_final_time=float(time_grid.physical[-1]),
        ),
        dtype=np.float32,
    )
    if not np.array_equal(initial_state, expected_initial):
        raise RuntimeError(f"input descriptor {index} initial-state mismatch")
    if not np.array_equal(forcing, expected_forcing):
        raise RuntimeError(f"input descriptor {index} forcing mismatch")
    return descriptor


_BUNDLE_METADATA_KEYS = frozenset(
    {
        "schema",
        "sample_count",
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


def production_truth_free_ood_bundle_contract() -> dict[str, Any]:
    """Return the exact v3 production contract for integration and tests.

    The returned value contains fresh mutable containers, so consumers can
    build production-like fixtures without copying private allowlists or
    mutating the producer's contract.
    """

    return {
        "schema": TRUTH_FREE_OOD_BUNDLE_SCHEMA,
        "payload_names": list(OOD_BUNDLE_PAYLOAD_NAMES),
        "metadata_keys": sorted(_BUNDLE_METADATA_KEYS),
        "sample_count": 90,
        "sample_split_counts": {
            split: 30 for split in PILOT_OOD_SPLITS
        },
        "candidate_count": 8,
        "candidate_seeds": [
            seed for seed in FNO8_SEEDS for _ in FNO8_CHECKPOINT_EPOCHS
        ],
        "candidate_checkpoint_epochs": (
            list(FNO8_CHECKPOINT_EPOCHS) * len(FNO8_SEEDS)
        ),
        "trajectory_shape": [21, 48],
        "physical_times": np.linspace(0.0, 0.2, 21).tolist(),
        "physical_length": 6.283185307179586,
        "id_validation_sample_count": 32,
        "id_validation_output_shape": [21, 48],
        "catastrophe_threshold": 2.0,
    }


def _load_truth_free_ood_bundle_core(
    path: Path,
    *,
    production: bool,
) -> dict[str, Any]:
    bundle_bytes = _read_regular_file_bytes(path, name="truth-free OOD bundle")
    try:
        with np.load(io.BytesIO(bundle_bytes), allow_pickle=False) as archive:
            expected_keys = {"metadata_json", *OOD_BUNDLE_PAYLOAD_NAMES}
            observed_keys = set(archive.files)
            truth_keys = sorted(
                key for key in observed_keys if "truth" in key.lower()
            )
            if truth_keys:
                raise ValueError(
                    "truth-free OOD bundle contains forbidden keys "
                    f"{truth_keys}"
                )
            if observed_keys != expected_keys:
                raise ValueError(
                    "truth-free OOD bundle key mismatch; "
                    f"missing={sorted(expected_keys - observed_keys)}, "
                    f"extra={sorted(observed_keys - expected_keys)}"
                )
            metadata_array = np.asarray(archive["metadata_json"])
            if (
                metadata_array.shape != ()
                or metadata_array.dtype.kind != "U"
                or metadata_array.dtype.hasobject
            ):
                raise ValueError("metadata_json must be a Unicode scalar")
            metadata_value = _strict_json_loads(
                str(metadata_array.item()),
                name="embedded bundle metadata",
            )
            payloads = {
                name: np.asarray(archive[name]).copy(order="K")
                for name in OOD_BUNDLE_PAYLOAD_NAMES
            }
    except (OSError, ValueError, TypeError) as error:
        if isinstance(error, ValueError) and (
            "truth-free OOD bundle" in str(error)
            or "metadata" in str(error)
        ):
            raise
        raise ValueError(f"invalid truth-free OOD NPZ: {error}") from error
    if not isinstance(metadata_value, dict):
        raise ValueError("truth-free OOD bundle metadata must be a mapping")
    metadata = metadata_value
    _require_exact_keys(metadata, _BUNDLE_METADATA_KEYS, "bundle metadata")
    expected_schema = (
        TRUTH_FREE_OOD_BUNDLE_SCHEMA
        if production
        else _TEST_TRUTH_FREE_OOD_BUNDLE_SCHEMA
    )
    if metadata["schema"] != expected_schema:
        raise ValueError("truth-free OOD bundle schema mismatch")
    for name in (
        "ood_candidate_filtering",
        "candidate_replacement",
        "ood_truth_accessed",
    ):
        if metadata[name] is not False:
            raise ValueError(f"bundle metadata {name} must be JSON false")

    sidecar_path = path.with_suffix(".json")
    sidecar, _ = _read_json_mapping(
        sidecar_path,
        name="truth-free OOD bundle sidecar",
    )
    if sidecar != metadata:
        raise RuntimeError("truth-free OOD bundle metadata sidecar mismatch")
    if metadata["payload_sha256"] != _payload_records(payloads):
        raise RuntimeError("truth-free OOD bundle payload SHA-256 mismatch")
    for name in (
        "candidate_ids",
        "candidate_seeds",
        "candidate_checkpoint_epochs",
        "candidate_checkpoint_sha256",
        "candidate_id_eligibility",
        "candidate_id_validation",
        "inference",
    ):
        if type(metadata[name]) is not list or len(metadata[name]) != 8:
            raise ValueError(f"{name} metadata must contain exactly 8 entries")

    if production:
        contract = production_truth_free_ood_bundle_contract()
        sample_count = contract["sample_count"]
        candidate_count = contract["candidate_count"]
        time_count, space_count = contract["trajectory_shape"]
        split_counts = contract["sample_split_counts"]
        expected_seeds = contract["candidate_seeds"]
        expected_epochs = contract["candidate_checkpoint_epochs"]
        expected_times = np.asarray(
            contract["physical_times"],
            dtype=np.float64,
        )
        expected_length = contract["physical_length"]
        threshold = contract["catastrophe_threshold"]
        expected_id_count = contract["id_validation_sample_count"]
        expected_id_shape = tuple(contract["id_validation_output_shape"])
    else:
        if type(metadata["sample_count"]) is not int:
            raise ValueError("sample_count metadata must be integer")
        if type(metadata["candidate_count"]) is not int:
            raise ValueError("candidate_count metadata must be integer")
        raw_shape = metadata["trajectory_shape"]
        if (
            type(raw_shape) is not list
            or len(raw_shape) != 2
            or any(type(value) is not int for value in raw_shape)
        ):
            raise ValueError("trajectory_shape metadata must be two integers")
        sample_count = metadata["sample_count"]
        candidate_count = metadata["candidate_count"]
        time_count, space_count = raw_shape
        split_counts = dict(
            _require_mapping(
                metadata["sample_split_counts"],
                "sample_split_counts",
            )
        )
        _require_exact_keys(
            split_counts,
            set(PILOT_OOD_SPLITS),
            "sample_split_counts",
        )
        if any(
            type(split_counts[split]) is not int
            or split_counts[split] < 1
            for split in PILOT_OOD_SPLITS
        ):
            raise ValueError("sample split counts must be positive integers")
        expected_seeds = metadata["candidate_seeds"]
        expected_epochs = metadata["candidate_checkpoint_epochs"]
        grid_contract = _require_mapping(
            metadata["grid_contract"],
            "grid_contract",
        )
        expected_times = np.asarray(
            grid_contract.get("physical_times"),
            dtype=np.float64,
        )
        expected_length = float(grid_contract.get("physical_length"))
        first_eligibility = _require_mapping(
            metadata["candidate_id_eligibility"][0],
            "candidate eligibility",
        )
        threshold_value = first_eligibility.get("catastrophe_threshold")
        if type(threshold_value) is not float:
            raise ValueError("test catastrophe threshold must be float")
        threshold = threshold_value
        first_metrics = _require_mapping(
            metadata["candidate_id_validation"][0],
            "candidate ID metrics",
        )
        expected_id_count = int(first_metrics.get("sample_count"))
        expected_id_shape = tuple(first_metrics.get("output_shape"))

    if (
        type(metadata["sample_count"]) is not int
        or metadata["sample_count"] != sample_count
        or type(metadata["candidate_count"]) is not int
        or metadata["candidate_count"] != 8
        or candidate_count != 8
    ):
        raise ValueError("bundle sample/candidate count contract mismatch")
    _compare_exact(
        metadata["sample_split_counts"],
        split_counts,
        "sample_split_counts",
    )
    if sum(split_counts.values()) != sample_count:
        raise ValueError("sample split counts do not sum to sample_count")
    if metadata["trajectory_shape"] != [time_count, space_count]:
        raise ValueError("trajectory_shape metadata mismatch")
    if metadata["axis_order"] != ["sample", "candidate", "time", "space"]:
        raise ValueError("bundle axis order mismatch")
    if metadata["input_channel_order"] != [
        "initial_state",
        "viscosity",
        "forcing",
        "x_normalized",
        "t_normalized",
    ]:
        raise ValueError("bundle input-channel order mismatch")
    if metadata["eligibility_scope"] != ["train", "id_validation"]:
        raise ValueError("bundle eligibility scope mismatch")
    if metadata["eligibility_inputs"] != sorted(ID_GATE_CHECKS):
        raise ValueError("bundle eligibility inputs mismatch")

    _require_unicode_array(
        payloads["sample_ids"],
        shape=(sample_count,),
        name="sample_ids",
    )
    _require_unicode_array(
        payloads["sample_split_labels"],
        shape=(sample_count,),
        name="sample_split_labels",
    )
    _require_unicode_array(
        payloads["candidate_ids"],
        shape=(8,),
        name="candidate_ids",
    )
    _require_unicode_array(
        payloads["input_descriptors_json"],
        shape=(sample_count,),
        name="input_descriptors_json",
    )
    _require_unicode_array(
        payloads["candidate_checkpoint_sha256"],
        shape=(8,),
        name="candidate_checkpoint_sha256",
    )
    for name, shape in (
        ("candidate_trajectories", (sample_count, 8, time_count, space_count)),
        ("initial_states", (sample_count, space_count)),
        ("viscosities", (sample_count,)),
        ("forcing_trajectories", (sample_count, time_count, space_count)),
    ):
        _require_array_contract(
            payloads[name],
            dtype=np.dtype(np.float32),
            shape=shape,
            name=name,
        )
        if not np.all(np.isfinite(payloads[name])):
            raise ValueError(f"{name} must be finite")
    _require_array_contract(
        payloads["physical_times"],
        dtype=np.dtype(np.float64),
        shape=(time_count,),
        name="physical_times",
    )
    _require_array_contract(
        payloads["physical_length"],
        dtype=np.dtype(np.float64),
        shape=(),
        name="physical_length",
    )
    _require_array_contract(
        payloads["candidate_seed"],
        dtype=np.dtype(np.int64),
        shape=(8,),
        name="candidate_seed",
    )
    _require_array_contract(
        payloads["candidate_checkpoint_epoch"],
        dtype=np.dtype(np.int64),
        shape=(8,),
        name="candidate_checkpoint_epoch",
    )
    _require_array_contract(
        payloads["candidate_id_eligible"],
        dtype=np.dtype(np.bool_),
        shape=(8,),
        name="candidate_id_eligible",
    )
    if (
        not np.all(np.isfinite(payloads["physical_times"]))
        or not np.array_equal(payloads["physical_times"], expected_times)
        or np.any(np.diff(payloads["physical_times"]) <= 0.0)
    ):
        raise ValueError("physical_times violate the exact time contract")
    physical_length = float(payloads["physical_length"].item())
    if (
        not np.isfinite(physical_length)
        or physical_length <= 0.0
        or physical_length != expected_length
    ):
        raise ValueError("physical_length violates the exact grid contract")
    if np.any(payloads["viscosities"] <= 0.0):
        raise ValueError("viscosities must be strictly positive")
    if not bool(np.all(payloads["candidate_id_eligible"])):
        raise CandidateEligibilityError("bundle contains an ineligible candidate")

    sample_ids = payloads["sample_ids"].tolist()
    if (
        any(type(value) is not str or not value for value in sample_ids)
        or len(set(sample_ids)) != sample_count
    ):
        raise ValueError("sample IDs must be nonempty and unique")
    candidate_ids = payloads["candidate_ids"].tolist()
    expected_candidate_ids = [
        _candidate_id(seed, epoch)
        for seed, epoch in zip(expected_seeds, expected_epochs, strict=True)
    ]
    if candidate_ids != expected_candidate_ids or len(set(candidate_ids)) != 8:
        raise ValueError("candidate IDs violate the frozen order")
    if payloads["candidate_seed"].tolist() != expected_seeds:
        raise ValueError("candidate seed payload violates the frozen order")
    if payloads["candidate_checkpoint_epoch"].tolist() != expected_epochs:
        raise ValueError("candidate epoch payload violates the frozen order")
    checkpoint_hashes = payloads["candidate_checkpoint_sha256"].tolist()
    for index, digest in enumerate(checkpoint_hashes):
        _require_sha256(digest, f"candidate checkpoint digest {index}")

    expected_split_labels = tuple(
        split
        for split in PILOT_OOD_SPLITS
        for _ in range(split_counts[split])
    )
    split_labels = tuple(payloads["sample_split_labels"].tolist())
    if split_labels != expected_split_labels:
        raise RuntimeError("sample split labels violate the frozen order")

    if type(metadata["candidate_ids"]) is not list:
        raise ValueError("candidate_ids metadata must be a list")
    for metadata_name, observed in (
        ("candidate_ids", candidate_ids),
        ("candidate_seeds", expected_seeds),
        ("candidate_checkpoint_epochs", expected_epochs),
        ("candidate_checkpoint_sha256", checkpoint_hashes),
    ):
        if metadata[metadata_name] != observed:
            raise RuntimeError(f"{metadata_name} metadata mismatch")
    eligibility_values = metadata["candidate_id_eligibility"]
    metrics_values = metadata["candidate_id_validation"]
    if (
        type(eligibility_values) is not list
        or type(metrics_values) is not list
        or len(eligibility_values) != 8
        or len(metrics_values) != 8
    ):
        raise ValueError("candidate ID evidence metadata must contain 8 entries")
    for index, candidate_id in enumerate(candidate_ids):
        metrics = _validate_id_metrics(
            metrics_values[index],
            candidate_id=candidate_id,
            expected_sample_count=expected_id_count,
            expected_output_shape=expected_id_shape,
        )
        eligibility = _validate_eligibility(
            eligibility_values[index],
            candidate_id=candidate_id,
            id_metrics=metrics,
            expected_output_shape=expected_id_shape,
            catastrophe_threshold=threshold,
        )
        if not eligibility["eligible"]:
            raise CandidateEligibilityError(
                f"{candidate_id} is ineligible in bundle metadata"
            )

    grid_contract = dict(
        _require_mapping(metadata["grid_contract"], "grid_contract")
    )
    _require_exact_keys(
        grid_contract,
        {
            "num_space_points",
            "physical_length",
            "physical_times",
            "periodic_endpoint_included",
            "x_normalized_sha256",
            "t_normalized_sha256",
        },
        "grid_contract",
    )
    expected_grid_contract = {
        "num_space_points": space_count,
        "physical_length": physical_length,
        "physical_times": expected_times.tolist(),
        "periodic_endpoint_included": False,
        "x_normalized_sha256": _array_payload_record(
            "x_normalized",
            PeriodicFourierGrid(
                num_points=space_count,
                physical_length=physical_length,
            ).physical_points
            / physical_length,
        )["sha256"],
        "t_normalized_sha256": _array_payload_record(
            "t_normalized",
            TimeGrid.from_physical(expected_times).normalized,
        )["sha256"],
    }
    _compare_exact(grid_contract, expected_grid_contract, "grid_contract")

    for name in (
        "config_sha256",
        "config_file_sha256",
        "code_sha256",
        "data_protocol_config_sha256",
        "input_set_sha256",
        "candidate_library_manifest_sha256",
    ):
        _require_sha256(metadata[name], name)
    if (
        production
        and metadata["data_protocol_config_sha256"]
        != BURGERS_FROZEN_PROTOCOL_CONFIG_SHA256
    ):
        raise ValueError("bundle protocol digest is not the frozen digest")
    _validate_source_hashes(metadata["code_source_sha256"], production=production)
    training_hashes = dict(
        _require_mapping(
            metadata["training_input_set_sha256"],
            "training_input_set_sha256",
        )
    )
    _require_exact_keys(
        training_hashes,
        {"train", "id_validation"},
        "training_input_set_sha256",
    )
    for split, digest in training_hashes.items():
        _require_sha256(digest, f"training input digest {split}")

    inference = metadata["inference"]
    if type(inference) is not list or len(inference) != 8:
        raise ValueError("inference metadata must contain 8 entries")
    for index, record in enumerate(inference):
        record = _require_mapping(record, f"inference record {index}")
        _require_exact_keys(
            record,
            {"candidate_id", "seconds", "seconds_per_sample"},
            f"inference record {index}",
        )
        if record["candidate_id"] != candidate_ids[index]:
            raise RuntimeError("inference candidate order mismatch")
        for name in ("seconds", "seconds_per_sample"):
            if _require_real_number(
                record[name],
                f"inference record {index} {name}",
            ) < 0.0:
                raise ValueError("inference timings must be nonnegative")

    grid = PeriodicFourierGrid(
        num_points=space_count,
        physical_length=physical_length,
    )
    time_grid = TimeGrid.from_physical(expected_times)
    descriptors: list[dict[str, Any]] = []
    for index, descriptor_json in enumerate(
        payloads["input_descriptors_json"].tolist()
    ):
        descriptor = _strict_json_loads(
            descriptor_json,
            name=f"input descriptor {index}",
        )
        descriptors.append(
            _validate_descriptor(
                descriptor,
                index=index,
                sample_id=sample_ids[index],
                split=split_labels[index],
                viscosity=payloads["viscosities"][index],
                initial_state=payloads["initial_states"][index],
                forcing=payloads["forcing_trajectories"][index],
                grid=grid,
                time_grid=time_grid,
            )
        )
    runtime_contract = {
        "protocol_config_sha256": metadata[
            "data_protocol_config_sha256"
        ],
        "sample_descriptor_sha256": [
            canonical_sha256(descriptor) for descriptor in descriptors
        ],
        "sample_split_labels": list(split_labels),
        "physical_times": expected_times.tolist(),
        "num_space_points": space_count,
        "physical_length": physical_length,
    }
    observed_input_set_sha256 = canonical_sha256(runtime_contract)
    if metadata["input_set_sha256"] != observed_input_set_sha256:
        raise RuntimeError("bundle input-set digest does not match its payload")
    if (
        production
        and observed_input_set_sha256
        != BURGERS_FROZEN_PILOT_OOD_INPUT_SET_SHA256
    ):
        raise RuntimeError("bundle inputs are not the frozen pilot OOD set")
    return {
        **payloads,
        "metadata": metadata,
        "input_descriptors": tuple(descriptors),
        "physical_length": physical_length,
    }


def load_truth_free_ood_bundle(path: Path) -> dict[str, Any]:
    """Load the exact production FNO8 truth-free prediction contract."""

    return _load_truth_free_ood_bundle_core(path, production=True)


def _load_truth_free_ood_bundle_test_only(path: Path) -> dict[str, Any]:
    return _load_truth_free_ood_bundle_core(path, production=False)


__all__ = [
    "BURGERS_FROZEN_PROTOCOL_CONFIG_SHA256",
    "CANDIDATE_LIBRARY_SCHEMA",
    "CandidateEligibilityError",
    "FNO8_CHECKPOINT_EPOCHS",
    "FNO8_SEEDS",
    "OODInputArrays",
    "PILOT_OOD_SPLITS",
    "TRUTH_FREE_OOD_BUNDLE_SCHEMA",
    "load_truth_free_ood_bundle",
    "materialize_pilot_ood_inputs",
    "production_truth_free_ood_bundle_contract",
    "produce_truth_free_ood_predictions",
    "train_fno_candidate_library",
    "validate_frozen_burgers_protocol",
    "validate_fno8_pilot_config",
]
