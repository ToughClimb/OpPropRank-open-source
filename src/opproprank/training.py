"""Leakage-safe data caching and deterministic FNO smoke training."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import io
from itertools import repeat
import json
import multiprocessing
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    solve_burgers_truth,
)
from opproprank.data import BurgersInputSpec, load_burgers_protocol
from opproprank.models import FNO2dConfig, build_fno2d, count_trainable_parameters
from opproprank.secure_artifacts import (
    cache_completion_path,
    cache_lock,
    ensure_real_directory,
    orphan_cache_temporaries,
    path_lexists,
    publish_cache_bundle,
    publish_cache_completion_marker,
    quarantine_cache_entries,
    reconcile_cache_quarantine,
    read_json_mapping,
    reject_symlink_components,
    strict_json_loads,
    verify_cache_completion,
)


FloatArray = NDArray[np.float64]
ALLOWED_SUPERVISED_SPLITS = frozenset({"train", "id_validation"})
TRUTH_CACHE_SCHEMA = "burgers-truth-cache-v2"
TRUTH_CACHE_PAYLOAD_NAMES = (
    "sample_ids",
    "initial_state",
    "viscosity",
    "forcing",
    "trajectory",
)
CONVERSION_MANIFEST_SCHEMA = "r010-prediction-bundle-conversion-manifest-v1"


class PredictionTruthLeakageError(RuntimeError):
    """Raised when an evaluation bundle is opened for truth-free selection."""


class BurgersSupervisedSolveError(RuntimeError):
    """Fail-closed Burgers supervised solve error with task diagnostics."""

    def __init__(
        self,
        message: str,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def canonical_sha256(value: Any) -> str:
    """Hash a JSON-serializable value under a canonical encoding."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_payload_record(name: str, values: NDArray[Any]) -> dict[str, Any]:
    """Describe and hash one array payload without normalizing its representation."""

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
    if set(payloads) != set(TRUTH_CACHE_PAYLOAD_NAMES):
        raise ValueError(
            "truth cache payload names must be exactly "
            f"{list(TRUTH_CACHE_PAYLOAD_NAMES)}"
        )
    return {
        name: _array_payload_record(name, payloads[name])
        for name in TRUTH_CACHE_PAYLOAD_NAMES
    }


def source_bundle_sha256(paths: Iterable[Path]) -> tuple[str, dict[str, str]]:
    """Hash source contents without making the hash depend on worktree location."""

    resolved = tuple(sorted((Path(path) for path in paths), key=lambda item: item.name))
    if not resolved:
        raise ValueError("at least one source path is required")
    hashes: dict[str, str] = {}
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.name in hashes:
            raise ValueError(f"source bundle contains duplicate filename {path.name}")
        hashes[path.name] = file_sha256(path)
    return canonical_sha256(hashes), hashes


def _sample_sha256(sample: BurgersInputSpec) -> str:
    return canonical_sha256(sample.to_dict())


@dataclass(frozen=True)
class BurgersTruthArrays:
    """Materialized descriptors, forcing, and RK4 truth for one allowed split."""

    split: str
    sample_ids: tuple[str, ...]
    initial_state: FloatArray
    viscosity: FloatArray
    forcing: FloatArray
    trajectory: FloatArray
    cache_path: Path
    cache_hit: bool
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.split not in ALLOWED_SUPERVISED_SPLITS:
            raise ValueError(f"supervised cache may not contain split {self.split}")
        count = len(self.sample_ids)
        if self.initial_state.ndim != 2:
            raise ValueError("initial_state must have shape (sample, space)")
        if self.viscosity.shape != (count,):
            raise ValueError("viscosity must have shape (sample,)")
        if self.forcing.ndim != 3 or self.trajectory.ndim != 3:
            raise ValueError("forcing and trajectory must have shape (sample, time, space)")
        if self.initial_state.shape[0] != count:
            raise ValueError("sample ID and initial-state counts differ")
        if self.forcing.shape != self.trajectory.shape:
            raise ValueError("forcing and trajectory shapes differ")
        if self.forcing.shape[0] != count:
            raise ValueError("sample ID and trajectory counts differ")
        if self.initial_state.shape[1] != self.trajectory.shape[2]:
            raise ValueError("initial-state and trajectory space grids differ")
        for name, values in (
            ("initial_state", self.initial_state),
            ("viscosity", self.viscosity),
            ("forcing", self.forcing),
            ("trajectory", self.trajectory),
        ):
            if values.dtype != np.float64 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite float64")


def _cache_runtime_contract(
    *,
    split: str,
    count: int,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    max_internal_physical_step: float,
    cfl_safety: float,
) -> dict[str, Any]:
    return {
        "split": split,
        "count": count,
        "space": {
            "num_points": grid.num_points,
            "physical_length": grid.physical_length,
        },
        "physical_time": time_grid.physical.tolist(),
        "normalized_time": time_grid.normalized.tolist(),
        "truth_solver": {
            "name": "solve_burgers_truth",
            "method": "RK4",
            "max_internal_physical_step": max_internal_physical_step,
            "cfl_safety": cfl_safety,
            "dtype": "float64",
        },
    }


def _forcing_callable(
    sample: BurgersInputSpec,
    *,
    physical_final_time: float,
):
    def evaluate(physical_time: float, spatial_points: FloatArray) -> FloatArray:
        return sample.forcing(
            np.asarray([physical_time], dtype=np.float64),
            spatial_points,
            physical_final_time=physical_final_time,
        )[0]

    return evaluate


def _atomic_json_write(path: Path, value: Mapping[str, Any]) -> None:
    """Legacy mutable-status writer used outside immutable cache publication."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _solve_burgers_supervised_sample(
    sample: BurgersInputSpec,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    max_internal_physical_step: float,
    cfl_safety: float,
) -> dict[str, Any]:
    """Materialize one supervised sample in a process-safe worker."""

    started = time.perf_counter()
    try:
        initial_state = sample.initial_state(grid.physical_points)
        forcing = sample.forcing(
            time_grid.physical,
            grid.physical_points,
            physical_final_time=float(time_grid.physical[-1]),
        )
        trajectory = solve_burgers_truth(
            initial_state,
            viscosity=sample.viscosity,
            time_grid=time_grid,
            grid=grid,
            forcing=_forcing_callable(
                sample,
                physical_final_time=float(time_grid.physical[-1]),
            ),
            max_internal_physical_step=max_internal_physical_step,
            cfl_safety=cfl_safety,
        )
    except BaseException as error:
        return {
            "status": "failed",
            "sample_id": sample.sample_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "diagnostics": getattr(error, "diagnostics", {}),
            "wall_seconds": time.perf_counter() - started,
        }
    return {
        "status": "completed",
        "sample_id": sample.sample_id,
        "initial_state": initial_state,
        "viscosity": sample.viscosity,
        "forcing": forcing,
        "trajectory": trajectory,
        "wall_seconds": time.perf_counter() - started,
    }


def _load_burgers_truth_cache(
    *,
    cache_path: Path,
    metadata_path: Path,
    cache_key: str,
    expected_base_metadata: Mapping[str, Any],
    selected: Sequence[BurgersInputSpec],
    split: str,
    count: int,
    require_completion: bool,
) -> BurgersTruthArrays:
    reject_symlink_components(cache_path)
    reject_symlink_components(metadata_path)
    with np.load(cache_path, allow_pickle=False) as archive:
        expected_names = set(TRUTH_CACHE_PAYLOAD_NAMES) | {"metadata_json"}
        if set(archive.files) != expected_names:
            raise RuntimeError(
                f"truth cache payload set mismatch: {cache_path}"
            )
        stored_metadata = strict_json_loads(
            str(archive["metadata_json"].item()),
            name="Burgers embedded cache metadata",
        )
        if not isinstance(stored_metadata, dict):
            raise RuntimeError(
                f"truth cache metadata is not a mapping: {cache_path}"
            )
        stored_base_metadata = dict(stored_metadata)
        stored_payload_records = stored_base_metadata.pop(
            "payload_sha256",
            None,
        )
        generation_execution = stored_base_metadata.pop(
            "generation_execution",
            None,
        )
        solver_telemetry = stored_base_metadata.pop(
            "solver_telemetry",
            None,
        )
        if (
            not isinstance(generation_execution, dict)
            or type(generation_execution.get("workers")) is not int
            or generation_execution["workers"] < 1
            or not np.isfinite(
                generation_execution.get("wall_seconds", np.nan)
            )
            or generation_execution["wall_seconds"] < 0.0
        ):
            raise RuntimeError(
                f"truth cache generation telemetry is invalid: {cache_path}"
            )
        if stored_base_metadata != dict(expected_base_metadata):
            raise RuntimeError(f"truth cache metadata mismatch: {cache_path}")
        if (
            not isinstance(solver_telemetry, list)
            or len(solver_telemetry) != count
            or [record.get("sample_id") for record in solver_telemetry]
            != [sample.sample_id for sample in selected]
            or any(
                record.get("status") != "completed"
                or not np.isfinite(record.get("wall_seconds", np.nan))
                or record["wall_seconds"] < 0.0
                for record in solver_telemetry
            )
        ):
            raise RuntimeError(
                f"truth cache solver telemetry is invalid: {cache_path}"
            )
        raw_payloads = {
            name: np.asarray(archive[name]).copy()
            for name in TRUTH_CACHE_PAYLOAD_NAMES
        }
    sidecar_metadata, _ = read_json_mapping(
        metadata_path,
        name="Burgers truth-cache sidecar",
    )
    if sidecar_metadata != stored_metadata:
        raise RuntimeError(
            f"truth cache metadata sidecar mismatch: {metadata_path}"
        )
    if not isinstance(stored_payload_records, dict):
        raise RuntimeError(
            f"truth cache payload SHA-256 metadata is missing: {cache_path}"
        )
    recomputed_payload_records = _payload_records(raw_payloads)
    for name in TRUTH_CACHE_PAYLOAD_NAMES:
        if stored_payload_records.get(name) != recomputed_payload_records[name]:
            raise RuntimeError(
                f"truth cache payload {name} SHA-256 mismatch: {cache_path}"
            )
    loaded_sample_ids = tuple(
        str(value) for value in raw_payloads["sample_ids"].tolist()
    )
    expected_sample_ids = tuple(sample.sample_id for sample in selected)
    if loaded_sample_ids != expected_sample_ids:
        raise RuntimeError(f"truth cache sample_ids mismatch: {cache_path}")
    result = BurgersTruthArrays(
        split=split,
        sample_ids=loaded_sample_ids,
        initial_state=raw_payloads["initial_state"],
        viscosity=raw_payloads["viscosity"],
        forcing=raw_payloads["forcing"],
        trajectory=raw_payloads["trajectory"],
        cache_path=cache_path,
        cache_hit=True,
        metadata=stored_metadata,
    )
    if require_completion:
        verify_cache_completion(
            cache_path=cache_path,
            metadata_path=metadata_path,
            cache_key_sha256=cache_key,
        )
    return result


def _materialize_burgers_truth_cache_locked(
    *,
    protocol_config_path: Path,
    split: str,
    count: int,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    cache_directory: Path,
    max_internal_physical_step: float,
    cfl_safety: float,
    code_paths: Sequence[Path],
    workers: int = 1,
    generation_authorization: Mapping[str, Any] | None = None,
) -> BurgersTruthArrays:
    """Generate or load a hash-bound train/ID truth cache.

    OOD split names are rejected before the protocol manifest is accessed.
    """

    if split not in ALLOWED_SUPERVISED_SPLITS:
        raise ValueError(
            f"R010 may read only {sorted(ALLOWED_SUPERVISED_SPLITS)}; got {split!r}"
        )
    if count < 1:
        raise ValueError("count must be positive")
    if not np.isclose(time_grid.physical[0], 0.0):
        raise ValueError("Burgers input forcing protocol requires physical time to start at 0")
    if max_internal_physical_step <= 0.0:
        raise ValueError("max_internal_physical_step must be positive")
    if not 0.0 < cfl_safety <= 1.0:
        raise ValueError("cfl_safety must lie in (0, 1]")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")

    protocol = load_burgers_protocol(protocol_config_path)
    available = protocol.split(split)
    if count > len(available):
        raise ValueError(f"requested {count} samples but split {split} has {len(available)}")
    selected = available[:count]
    input_hashes = [_sample_sha256(sample) for sample in selected]
    input_set_sha256 = canonical_sha256(input_hashes)
    code_sha256, source_hashes = source_bundle_sha256(code_paths)
    runtime_contract = _cache_runtime_contract(
        split=split,
        count=count,
        grid=grid,
        time_grid=time_grid,
        max_internal_physical_step=max_internal_physical_step,
        cfl_safety=cfl_safety,
    )
    runtime_config_sha256 = canonical_sha256(runtime_contract)
    cache_identity = {
        "schema": TRUTH_CACHE_SCHEMA,
        "protocol_config_sha256": protocol.config_sha256,
        "runtime_config_sha256": runtime_config_sha256,
        "code_sha256": code_sha256,
        "input_set_sha256": input_set_sha256,
        "generation_authorization_sha256": (
            canonical_sha256(generation_authorization)
            if generation_authorization is not None
            else None
        ),
    }
    cache_key = canonical_sha256(cache_identity)
    cache_directory = ensure_real_directory(cache_directory, create=True)
    cache_path = cache_directory / f"{split}_{count}_v2_{cache_key[:16]}.npz"
    metadata_path = cache_path.with_suffix(".json")
    completion_path = cache_completion_path(cache_path)
    expected_base_metadata = {
        **cache_identity,
        "cache_key_sha256": cache_key,
        "protocol_version": protocol.protocol_version,
        "split": split,
        "count": count,
        "sample_ids": [sample.sample_id for sample in selected],
        "input_descriptors": [
            json.loads(json.dumps(sample.to_dict(), sort_keys=True))
            for sample in selected
        ],
        "input_sha256": input_hashes,
        "source_sha256": source_hashes,
        "runtime_contract": runtime_contract,
        "generation_authorization": (
            dict(generation_authorization)
            if generation_authorization is not None
            else None
        ),
    }

    startup_reconciliations = reconcile_cache_quarantine(
        cache_directory=cache_directory,
        cache_key_sha256=cache_key,
    )
    orphan_temporaries = orphan_cache_temporaries(
        cache_path=cache_path,
        metadata_path=metadata_path,
    )
    member_exists = tuple(
        path_lexists(path)
        for path in (cache_path, metadata_path, completion_path)
    )
    cache_recovery: dict[str, Any] | None = (
        {
            **startup_reconciliations[-1],
            "startup_reconciliations": list(startup_reconciliations),
        }
        if startup_reconciliations
        else None
    )
    if all(member_exists):
        quarantine_cache_entries(
            cache_directory=cache_directory,
            cache_key_sha256=cache_key,
            entries=orphan_temporaries,
            reason="orphan_publication_temporaries_with_complete_bundle",
        )
        return _load_burgers_truth_cache(
            cache_path=cache_path,
            metadata_path=metadata_path,
            cache_key=cache_key,
            expected_base_metadata=expected_base_metadata,
            selected=selected,
            split=split,
            count=count,
            require_completion=True,
        )
    if member_exists == (True, True, False):
        try:
            recovered = _load_burgers_truth_cache(
                cache_path=cache_path,
                metadata_path=metadata_path,
                cache_key=cache_key,
                expected_base_metadata=expected_base_metadata,
                selected=selected,
                split=split,
                count=count,
                require_completion=False,
            )
        except Exception:
            new_recovery = quarantine_cache_entries(
                cache_directory=cache_directory,
                cache_key_sha256=cache_key,
                entries=(
                    cache_path,
                    metadata_path,
                    *orphan_temporaries,
                ),
                reason="invalid_incomplete_pair",
            )
            if new_recovery is not None and startup_reconciliations:
                new_recovery["startup_reconciliations"] = list(
                    startup_reconciliations
                )
            cache_recovery = new_recovery
        else:
            quarantine_cache_entries(
                cache_directory=cache_directory,
                cache_key_sha256=cache_key,
                entries=orphan_temporaries,
                reason="orphan_publication_temporaries_during_pair_recovery",
            )
            publish_cache_completion_marker(
                cache_path=cache_path,
                metadata_path=metadata_path,
                cache_key_sha256=cache_key,
                publication_mode="validated_pair_recovery",
            )
            return recovered
    elif any(member_exists) or orphan_temporaries:
        new_recovery = quarantine_cache_entries(
            cache_directory=cache_directory,
            cache_key_sha256=cache_key,
            entries=tuple(
                path
                for path, exists in zip(
                    (cache_path, metadata_path, completion_path),
                    member_exists,
                    strict=True,
                )
                if exists
            )
            + orphan_temporaries,
            reason="incomplete_cache_transaction",
        )
        if new_recovery is not None and startup_reconciliations:
            new_recovery["startup_reconciliations"] = list(
                startup_reconciliations
            )
        cache_recovery = new_recovery

    num_time = time_grid.physical.size
    num_space = grid.num_points
    initial_states = np.empty((count, num_space), dtype=np.float64)
    viscosities = np.empty(count, dtype=np.float64)
    forcing_values = np.empty((count, num_time, num_space), dtype=np.float64)
    trajectories = np.empty_like(forcing_values)
    generation_started = time.perf_counter()
    if workers == 1:
        solved = (
            _solve_burgers_supervised_sample(
                sample,
                grid,
                time_grid,
                max_internal_physical_step,
                cfl_safety,
            )
            for sample in selected
        )
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        solved = executor.map(
            _solve_burgers_supervised_sample,
            selected,
            repeat(grid),
            repeat(time_grid),
            repeat(max_internal_physical_step),
            repeat(cfl_safety),
            chunksize=max(1, count // (workers * 8)),
        )
    try:
        solved_results = list(solved)
    except BaseException as error:
        task_ledger = [
            {
                "status": "failed",
                "sample_id": sample.sample_id,
                "error_type": type(error).__name__,
                "error": str(error),
                "diagnostics": {},
            }
            for sample in selected
        ]
        raise BurgersSupervisedSolveError(
            "Burgers supervised process controller failed",
            diagnostics={
                "submitted_count": count,
                "terminal_count": count,
                "task_ledger": task_ledger,
            },
        ) from error
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if len(solved_results) != count:
        raise BurgersSupervisedSolveError(
            "Burgers supervised result count changed",
            diagnostics={
                "submitted_count": count,
                "terminal_count": count,
                "observed_result_count": len(solved_results),
                "task_ledger": [
                    {
                        "status": "failed",
                        "sample_id": sample.sample_id,
                        "error_type": "MissingResult",
                        "error": "worker result count changed",
                        "diagnostics": {},
                    }
                    for sample in selected
                ],
            },
        )
    task_ledger: list[dict[str, Any]] = []
    for index, result in enumerate(solved_results):
        expected_sample_id = selected[index].sample_id
        if result.get("sample_id") != expected_sample_id:
            task_ledger.append(
                {
                    "status": "failed",
                    "sample_id": expected_sample_id,
                    "error_type": "SolveOrderMismatch",
                    "error": "worker sample ID differs from submitted task",
                    "diagnostics": {
                        "observed_sample_id": result.get("sample_id")
                    },
                    "wall_seconds": result.get("wall_seconds"),
                }
            )
        elif result.get("status") == "completed":
            task_ledger.append(
                {
                    "status": "completed",
                    "sample_id": expected_sample_id,
                    "wall_seconds": result["wall_seconds"],
                }
            )
        else:
            task_ledger.append(
                {
                    "status": "failed",
                    "sample_id": expected_sample_id,
                    "error_type": result.get("error_type", "UnknownError"),
                    "error": result.get("error", "worker solve failed"),
                    "diagnostics": result.get("diagnostics", {}),
                    "wall_seconds": result.get("wall_seconds"),
                }
            )
    failures = [
        record for record in task_ledger if record["status"] == "failed"
    ]
    if failures:
        raise BurgersSupervisedSolveError(
            f"{len(failures)} supervised Burgers solve task(s) failed",
            diagnostics={
                "submitted_count": count,
                "terminal_count": len(task_ledger),
                "failed_count": len(failures),
                "task_ledger": task_ledger,
            },
        )
    for index, result in enumerate(solved_results):
        initial_states[index] = result["initial_state"]
        viscosities[index] = result["viscosity"]
        forcing_values[index] = result["forcing"]
        trajectories[index] = result["trajectory"]
    solver_telemetry = task_ledger

    payloads = {
        "sample_ids": np.asarray(
            [sample.sample_id for sample in selected],
            dtype=np.str_,
        ),
        "initial_state": initial_states,
        "viscosity": viscosities,
        "forcing": forcing_values,
        "trajectory": trajectories,
    }
    stored_metadata = {
        **expected_base_metadata,
        "generation_execution": {
            "workers": workers,
            "wall_seconds": time.perf_counter() - generation_started,
            "recovered_incomplete_transaction": cache_recovery,
        },
        "solver_telemetry": solver_telemetry,
        "payload_sha256": _payload_records(payloads),
    }
    archive = io.BytesIO()
    np.savez_compressed(
        archive,
        metadata_json=np.asarray(json.dumps(stored_metadata, sort_keys=True)),
        **payloads,
    )
    publish_cache_bundle(
        cache_path=cache_path,
        cache_bytes=archive.getvalue(),
        metadata_path=metadata_path,
        metadata=stored_metadata,
        cache_key_sha256=cache_key,
    )
    return BurgersTruthArrays(
        split=split,
        sample_ids=tuple(sample.sample_id for sample in selected),
        initial_state=initial_states,
        viscosity=viscosities,
        forcing=forcing_values,
        trajectory=trajectories,
        cache_path=cache_path,
        cache_hit=False,
        metadata=stored_metadata,
    )


def materialize_burgers_truth_cache(
    *,
    protocol_config_path: Path,
    split: str,
    count: int,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    cache_directory: Path,
    max_internal_physical_step: float,
    cfl_safety: float,
    code_paths: Sequence[Path],
    workers: int = 1,
    generation_authorization: Mapping[str, Any] | None = None,
) -> BurgersTruthArrays:
    """Generate/load one immutable cache under a process-safe cache lock."""

    if split not in ALLOWED_SUPERVISED_SPLITS:
        raise ValueError(
            f"R010 may read only {sorted(ALLOWED_SUPERVISED_SPLITS)}; got {split!r}"
        )
    safe_directory = ensure_real_directory(cache_directory, create=True)
    lock_path = safe_directory / f".burgers_{split}_{count}.lock"
    with cache_lock(lock_path):
        return _materialize_burgers_truth_cache_locked(
            protocol_config_path=protocol_config_path,
            split=split,
            count=count,
            grid=grid,
            time_grid=time_grid,
            cache_directory=safe_directory,
            max_internal_physical_step=max_internal_physical_step,
            cfl_safety=cfl_safety,
            code_paths=code_paths,
            workers=workers,
            generation_authorization=generation_authorization,
        )


def make_fno_features(
    arrays: BurgersTruthArrays,
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> NDArray[np.float32]:
    """Build ``u0, nu, forcing, x, t`` channels on the time-space grid."""

    sample_count, num_time, num_space = arrays.trajectory.shape
    expected = (time_grid.physical.size, grid.num_points)
    if (num_time, num_space) != expected:
        raise ValueError(
            f"cached trajectory grid {(num_time, num_space)} does not match {expected}"
        )
    u0 = np.broadcast_to(
        arrays.initial_state[:, None, :, None],
        (sample_count, num_time, num_space, 1),
    )
    viscosity = np.broadcast_to(
        arrays.viscosity[:, None, None, None],
        (sample_count, num_time, num_space, 1),
    )
    forcing = arrays.forcing[..., None]
    x_normalized = np.broadcast_to(
        (grid.physical_points / grid.physical_length)[None, None, :, None],
        (sample_count, num_time, num_space, 1),
    )
    t_normalized = np.broadcast_to(
        time_grid.normalized[None, :, None, None],
        (sample_count, num_time, num_space, 1),
    )
    return np.asarray(
        np.concatenate((u0, viscosity, forcing, x_normalized, t_normalized), axis=-1),
        dtype=np.float32,
    )


class BurgersTrajectoryDataset(Dataset[tuple[Tensor, Tensor]]):
    """In-memory float32 PyTorch view of a hash-validated truth cache."""

    def __init__(
        self,
        arrays: BurgersTruthArrays,
        *,
        grid: PeriodicFourierGrid,
        time_grid: TimeGrid,
    ) -> None:
        self.features = torch.from_numpy(
            make_fno_features(arrays, grid=grid, time_grid=time_grid)
        )
        self.targets = torch.from_numpy(
            np.asarray(arrays.trajectory, dtype=np.float32)
        )
        self.sample_ids = arrays.sample_ids
        self.cache_metadata = dict(arrays.metadata)
        descriptors = self.cache_metadata.get("input_descriptors")
        if not isinstance(descriptors, list) or len(descriptors) != len(self.sample_ids):
            raise ValueError("cache must contain one input descriptor per sample")
        self.input_descriptors = tuple(dict(descriptor) for descriptor in descriptors)
        self.physical_times = np.asarray(time_grid.physical, dtype=np.float64).copy()
        self.physical_length = float(grid.physical_length)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.features[index], self.targets[index]


def set_global_determinism(seed: int) -> dict[str, Any]:
    """Seed Python/NumPy/PyTorch and enable deterministic kernels."""

    if seed < 0:
        raise ValueError("seed must be nonnegative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "seed": seed,
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


@dataclass(frozen=True)
class EvaluationMetrics:
    sample_count: int
    output_shape: tuple[int, int] | None
    finite: bool
    mse: float
    relative_l2: float
    terminal_relative_l2: float
    inference_seconds: float
    inference_seconds_per_sample: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EligibilityResult:
    eligible: bool
    checks: Mapping[str, bool]
    catastrophe_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "checks": dict(self.checks),
            "catastrophe_threshold": self.catastrophe_threshold,
        }


def assess_id_eligibility(
    metrics: EvaluationMetrics,
    *,
    expected_output_shape: tuple[int, int],
    catastrophe_threshold: float,
) -> EligibilityResult:
    """Apply only the preregistered finite/shape/catastrophe ID gate."""

    if catastrophe_threshold <= 0.0:
        raise ValueError("catastrophe_threshold must be positive")
    checks = {
        "finite": bool(metrics.finite),
        "grid_shape": metrics.output_shape == expected_output_shape,
        "below_catastrophe_threshold": bool(
            np.isfinite(metrics.relative_l2)
            and metrics.relative_l2 <= catastrophe_threshold
        ),
    }
    return EligibilityResult(
        eligible=all(checks.values()),
        checks=checks,
        catastrophe_threshold=float(catastrophe_threshold),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _evaluate_trajectory_model(
    model: nn.Module,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    collect_predictions: bool,
) -> tuple[EvaluationMetrics, NDArray[np.float32] | None]:
    """Evaluate full-trajectory ID error and forward-only inference time."""

    model.eval()
    squared_error = 0.0
    squared_truth = 0.0
    terminal_squared_error = 0.0
    terminal_squared_truth = 0.0
    element_count = 0
    sample_count = 0
    finite = True
    output_shape: tuple[int, int] | None = None
    inference_seconds = 0.0
    collected_predictions: list[NDArray[np.float32]] = []

    with torch.no_grad():
        for features, targets in data_loader:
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
            if collect_predictions:
                collected_predictions.append(
                    predictions.detach().cpu().numpy().astype(np.float32, copy=False)
                )
            batch_finite = bool(torch.isfinite(predictions).all().item())
            finite = finite and batch_finite
            if not batch_finite:
                continue
            error = predictions - targets
            squared_error += float(torch.sum(error.square()).item())
            squared_truth += float(torch.sum(targets.square()).item())
            terminal_squared_error += float(torch.sum(error[:, -1].square()).item())
            terminal_squared_truth += float(torch.sum(targets[:, -1].square()).item())
            element_count += error.numel()
            sample_count += predictions.shape[0]

    if not finite or element_count == 0:
        mse = relative_l2 = terminal_relative_l2 = float("inf")
    else:
        mse = squared_error / element_count
        relative_l2 = np.sqrt(
            squared_error / max(squared_truth, np.finfo(float).tiny)
        )
        terminal_relative_l2 = np.sqrt(
            terminal_squared_error
            / max(terminal_squared_truth, np.finfo(float).tiny)
        )
    metrics = EvaluationMetrics(
        sample_count=sample_count,
        output_shape=output_shape,
        finite=finite,
        mse=float(mse),
        relative_l2=float(relative_l2),
        terminal_relative_l2=float(terminal_relative_l2),
        inference_seconds=float(inference_seconds),
        inference_seconds_per_sample=float(
            inference_seconds / max(sample_count, 1)
        ),
    )
    predictions_array = (
        np.concatenate(collected_predictions, axis=0)
        if collect_predictions and collected_predictions
        else None
    )
    return metrics, predictions_array


def evaluate_trajectory_model(
    model: nn.Module,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
) -> EvaluationMetrics:
    """Evaluate full-trajectory ID error and forward-only inference time."""

    metrics, _ = _evaluate_trajectory_model(
        model,
        data_loader,
        device=device,
        collect_predictions=False,
    )
    return metrics


@dataclass(frozen=True)
class FNOTrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    checkpoint_epochs: tuple[int, ...]
    catastrophe_threshold: float

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("optimizer hyperparameters are invalid")
        if not self.checkpoint_epochs:
            raise ValueError("at least one natural epoch checkpoint is required")
        if tuple(sorted(set(self.checkpoint_epochs))) != self.checkpoint_epochs:
            raise ValueError("checkpoint_epochs must be strictly increasing")
        if self.checkpoint_epochs[-1] > self.epochs or self.checkpoint_epochs[0] < 1:
            raise ValueError("checkpoint epochs must lie inside training")
        if self.catastrophe_threshold <= 0.0:
            raise ValueError("catastrophe_threshold must be positive")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FNOTrainingConfig":
        return cls(
            epochs=int(values["epochs"]),
            batch_size=int(values["batch_size"]),
            learning_rate=float(values["learning_rate"]),
            weight_decay=float(values["weight_decay"]),
            checkpoint_epochs=tuple(int(value) for value in values["checkpoint_epochs"]),
            catastrophe_threshold=float(values["catastrophe_threshold"]),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["checkpoint_epochs"] = list(self.checkpoint_epochs)
        return value


def _checkpoint_state(
    model: nn.Module,
    *,
    epoch: int,
    seed: int,
    model_config: FNO2dConfig,
    provenance: Mapping[str, Any],
    id_metrics: EvaluationMetrics,
    eligibility: EligibilityResult,
) -> dict[str, Any]:
    return {
        "schema": "r010-fno-checkpoint-v1",
        "epoch": epoch,
        "seed": seed,
        "model_config": model_config.to_dict(),
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "provenance": dict(provenance),
        "id_validation_metrics": id_metrics.to_dict(),
        "id_eligibility": eligibility.to_dict(),
    }


def _write_prediction_bundle_v2(
    path: Path,
    *,
    sample_ids: Sequence[str],
    candidate_ids: Sequence[str],
    candidate_trajectories: NDArray[np.float32],
    physical_times: FloatArray,
    physical_length: float,
    initial_states: NDArray[np.float32],
    viscosities: NDArray[np.float32],
    forcing_trajectories: NDArray[np.float32],
    input_descriptors: Sequence[Mapping[str, Any]],
    truth_trajectories: NDArray[np.float32],
    metadata: Mapping[str, Any],
) -> None:
    """Write the selector-consumable, non-pickle v2 bundle contract."""

    candidates = np.asarray(candidate_trajectories, dtype=np.float32)
    if candidates.ndim != 4:
        raise ValueError(
            "candidate_trajectories must have shape (sample,candidate,time,space)"
        )
    sample_count, candidate_count, time_count, space_count = candidates.shape
    if len(sample_ids) != sample_count or len(candidate_ids) != candidate_count:
        raise ValueError("sample_ids/candidate_ids do not match candidate axes")
    times = np.asarray(physical_times, dtype=np.float64)
    if times.shape != (time_count,) or np.any(np.diff(times) <= 0.0):
        raise ValueError("physical_times must match and strictly increase")
    if not np.isfinite(physical_length) or physical_length <= 0.0:
        raise ValueError("physical_length must be finite and positive")
    initial = np.asarray(initial_states, dtype=np.float32)
    viscosity = np.asarray(viscosities, dtype=np.float32)
    forcing = np.asarray(forcing_trajectories, dtype=np.float32)
    truth = np.asarray(truth_trajectories, dtype=np.float32)
    if initial.shape != (sample_count, space_count):
        raise ValueError("initial_states shape does not match candidate trajectories")
    if viscosity.shape != (sample_count,):
        raise ValueError("viscosities shape does not match sample axis")
    expected_trajectory_shape = (sample_count, time_count, space_count)
    if forcing.shape != expected_trajectory_shape:
        raise ValueError("forcing_trajectories shape does not match trajectory grid")
    if truth.shape != expected_trajectory_shape:
        raise ValueError("truth_trajectories shape does not match trajectory grid")
    if len(input_descriptors) != sample_count:
        raise ValueError("input_descriptors must contain one mapping per sample")
    descriptors_json = np.asarray(
        [
            json.dumps(dict(descriptor), sort_keys=True, separators=(",", ":"))
            for descriptor in input_descriptors
        ],
        dtype=np.str_,
    )
    if descriptors_json.shape != (sample_count,):
        raise RuntimeError("input descriptor serialization changed shape")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        candidate_ids=np.asarray(candidate_ids, dtype=np.str_),
        candidate_trajectories=candidates,
        physical_times=times,
        physical_length=np.asarray(physical_length, dtype=np.float64),
        initial_states=initial,
        viscosities=viscosity,
        forcing_trajectories=forcing,
        input_descriptors_json=descriptors_json,
        truth_trajectories=truth,
    )
    temporary.replace(path)


def load_prediction_bundle_v2(
    path: Path,
    *,
    allow_truth_for_evaluation: bool = False,
) -> dict[str, Any]:
    """Round-trip and validate a v2 bundle, rejecting truth by default."""

    with np.load(path, allow_pickle=False) as archive:
        if "truth_trajectories" in archive.files and not allow_truth_for_evaluation:
            raise PredictionTruthLeakageError(
                "truth_trajectories are forbidden during selection; explicitly "
                "allow truth only for final evaluation"
            )
        required = {
            "metadata_json",
            "sample_ids",
            "candidate_ids",
            "candidate_trajectories",
            "physical_times",
            "physical_length",
            "initial_states",
            "viscosities",
            "forcing_trajectories",
            "input_descriptors_json",
            "truth_trajectories",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"prediction bundle is missing keys {sorted(missing)}")
        metadata = json.loads(str(archive["metadata_json"].item()))
        if metadata.get("schema") != "r010-prediction-bundle-v2":
            raise ValueError("prediction bundle schema is not v2")
        values = {name: np.asarray(archive[name]).copy() for name in required - {"metadata_json"}}

    candidates = values["candidate_trajectories"]
    if candidates.ndim != 4:
        raise ValueError("candidate_trajectories must have four axes")
    sample_count, candidate_count, time_count, space_count = candidates.shape
    if values["sample_ids"].shape != (sample_count,):
        raise ValueError("sample_ids shape mismatch")
    if values["candidate_ids"].shape != (candidate_count,):
        raise ValueError("candidate_ids shape mismatch")
    if values["physical_times"].shape != (time_count,):
        raise ValueError("physical_times shape mismatch")
    if values["physical_length"].size != 1:
        raise ValueError("physical_length must be scalar")
    if values["initial_states"].shape != (sample_count, space_count):
        raise ValueError("initial_states shape mismatch")
    if values["viscosities"].shape != (sample_count,):
        raise ValueError("viscosities shape mismatch")
    trajectory_shape = (sample_count, time_count, space_count)
    if values["forcing_trajectories"].shape != trajectory_shape:
        raise ValueError("forcing_trajectories shape mismatch")
    if values["truth_trajectories"].shape != trajectory_shape:
        raise ValueError("truth_trajectories shape mismatch")
    if values["input_descriptors_json"].shape != (sample_count,):
        raise ValueError("input_descriptors_json must have one entry per sample")
    descriptors = tuple(
        json.loads(str(value)) for value in values["input_descriptors_json"].tolist()
    )
    if not all(isinstance(descriptor, dict) for descriptor in descriptors):
        raise ValueError("every input descriptor must decode to a mapping")
    return {
        **values,
        "metadata": metadata,
        "input_descriptors": descriptors,
        "physical_length": float(values["physical_length"].reshape(-1)[0]),
    }


def convert_legacy_prediction_bundle_to_v2(
    legacy_path: Path,
    output_path: Path,
    *,
    physical_times: FloatArray,
    physical_length: float,
) -> Path:
    """Convert the original R010 candidate-first bundle without retraining."""

    if legacy_path.resolve() == output_path.resolve():
        raise ValueError("legacy and output prediction bundle paths must differ")
    source_sha256 = file_sha256(legacy_path)
    with np.load(legacy_path, allow_pickle=False) as archive:
        legacy_metadata = json.loads(str(archive["metadata_json"].item()))
        candidates = np.asarray(archive["predicted_trajectories"], dtype=np.float32)
        if candidates.ndim != 4:
            raise ValueError("legacy predicted_trajectories must have four axes")
        legacy_candidate_shape = list(candidates.shape)
        # Legacy order was (candidate,sample,time,space).
        candidates = np.transpose(candidates, (1, 0, 2, 3))
        checkpoint_epochs = np.asarray(archive["checkpoint_epochs"], dtype=np.int64)
        descriptors_raw = np.asarray(archive["input_descriptors_json"])
        if descriptors_raw.ndim == 0:
            parsed = json.loads(str(descriptors_raw.item()))
            if not isinstance(parsed, list):
                raise ValueError("legacy input descriptors must decode to a list")
            descriptors = tuple(parsed)
        else:
            descriptors = tuple(
                json.loads(str(value)) for value in descriptors_raw.tolist()
            )
        sample_ids = tuple(str(value) for value in archive["sample_ids"].tolist())
        initial_states = np.asarray(archive["input_initial_state"], dtype=np.float32)
        viscosities = np.asarray(archive["input_viscosity"], dtype=np.float32)
        forcing = np.asarray(archive["input_forcing"], dtype=np.float32)
        truth = np.asarray(archive["id_truth_trajectory"], dtype=np.float32)
    if file_sha256(legacy_path) != source_sha256:
        raise RuntimeError("legacy prediction bundle changed during conversion")

    times = np.asarray(physical_times, dtype=np.float64).copy()
    candidate_ids = tuple(
        f"epoch-{int(epoch):04d}" for epoch in checkpoint_epochs
    )
    metadata = {
        **legacy_metadata,
        "schema": "r010-prediction-bundle-v2",
        "converted_from_schema": legacy_metadata.get("schema", "legacy"),
        "candidate_axis": "natural epoch checkpoints",
        "axis_order": ["sample", "candidate", "time", "space"],
    }
    _write_prediction_bundle_v2(
        output_path,
        sample_ids=sample_ids,
        candidate_ids=candidate_ids,
        candidate_trajectories=candidates,
        physical_times=times,
        physical_length=physical_length,
        initial_states=initial_states,
        viscosities=viscosities,
        forcing_trajectories=forcing,
        input_descriptors=descriptors,
        truth_trajectories=truth,
        metadata=metadata,
    )
    conversion_manifest = {
        "schema": CONVERSION_MANIFEST_SCHEMA,
        "source": {
            "path": str(legacy_path.resolve()),
            "sha256": source_sha256,
            "schema": legacy_metadata.get("schema", "legacy"),
            "candidate_trajectories_shape": legacy_candidate_shape,
            "sample_ids": list(sample_ids),
            "checkpoint_epochs": checkpoint_epochs.tolist(),
        },
        "output": {
            "path": str(output_path.resolve()),
            "sha256": file_sha256(output_path),
            "schema": metadata["schema"],
            "candidate_trajectories_shape": list(candidates.shape),
            "sample_ids": list(sample_ids),
            "candidate_ids": list(candidate_ids),
        },
        "converter": {
            "callable": (
                "opproprank.training.convert_legacy_prediction_bundle_to_v2"
            ),
            "source_file": "src/opproprank/training.py",
            "source_sha256": file_sha256(Path(__file__)),
        },
        "conversion_parameters": {
            "physical_times": times.tolist(),
            "physical_length": float(physical_length),
            "source_axis_order": ["candidate", "sample", "time", "space"],
            "output_axis_order": ["sample", "candidate", "time", "space"],
        },
    }
    _atomic_json_write(
        output_path.with_suffix(".conversion.json"),
        conversion_manifest,
    )
    return output_path


def train_fno_smoke(
    *,
    train_dataset: BurgersTrajectoryDataset,
    id_validation_dataset: BurgersTrajectoryDataset,
    model_config: FNO2dConfig,
    training_config: FNOTrainingConfig,
    seed: int,
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Train one deterministic run and retain its configured epoch candidates."""

    deterministic = set_global_determinism(seed)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    checkpoints_directory = artifact_directory / "checkpoints"
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    metrics_path = artifact_directory / "metrics.json"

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
    model = build_fno2d(model_config).to(device)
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

    summary: dict[str, Any] = {
        "schema": "r010-fno-smoke-metrics-v1",
        "status": "running",
        "exploratory_only": True,
        "selector_implemented": False,
        "data_splits_used": ["train", "id_validation"],
        "ood_truth_accessed": False,
        "seed": seed,
        "determinism": deterministic,
        "device": {
            "type": device.type,
            "name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu"
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "trainable_parameters": count_trainable_parameters(model),
        "provenance": dict(provenance),
        "epochs": [],
        "checkpoints": [],
    }
    _atomic_json_write(metrics_path, summary)
    training_started = time.perf_counter()
    checkpoint_predictions: list[NDArray[np.float32]] = []

    for epoch in range(1, training_config.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        training_squared_error = 0.0
        training_element_count = 0
        for features, targets in train_loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features)
            loss = loss_function(predictions, targets)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            training_squared_error += float(
                torch.sum((predictions.detach() - targets).square()).item()
            )
            training_element_count += predictions.numel()
        scheduler.step()
        is_checkpoint_epoch = epoch in training_config.checkpoint_epochs
        id_metrics, id_predictions = _evaluate_trajectory_model(
            model,
            id_loader,
            device=device,
            collect_predictions=is_checkpoint_epoch,
        )
        eligibility = assess_id_eligibility(
            id_metrics,
            expected_output_shape=tuple(
                int(value) for value in id_validation_dataset.targets.shape[-2:]
            ),
            catastrophe_threshold=training_config.catastrophe_threshold,
        )
        epoch_record = {
            "epoch": epoch,
            "train_mse": training_squared_error / training_element_count,
            "id_validation": id_metrics.to_dict(),
            "id_eligibility": eligibility.to_dict(),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "wall_seconds": time.perf_counter() - epoch_started,
        }
        summary["epochs"].append(epoch_record)

        if is_checkpoint_epoch:
            if id_predictions is None:
                raise RuntimeError("checkpoint evaluation did not produce predictions")
            checkpoint_predictions.append(id_predictions)
            checkpoint_path = checkpoints_directory / f"epoch_{epoch:04d}.pt"
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(
                _checkpoint_state(
                    model,
                    epoch=epoch,
                    seed=seed,
                    model_config=model_config,
                    provenance=provenance,
                    id_metrics=id_metrics,
                    eligibility=eligibility,
                ),
                temporary,
            )
            temporary.replace(checkpoint_path)
            summary["checkpoints"].append(
                {
                    "epoch": epoch,
                    "path": str(checkpoint_path.resolve()),
                    "sha256": file_sha256(checkpoint_path),
                    "id_validation": id_metrics.to_dict(),
                    "id_eligibility": eligibility.to_dict(),
                }
            )
        _atomic_json_write(metrics_path, summary)

    _synchronize(device)
    if len(checkpoint_predictions) != len(training_config.checkpoint_epochs):
        raise RuntimeError("prediction/checkpoint count mismatch")
    prediction_bundle_path = artifact_directory / "id_prediction_bundle.npz"
    bundle_metadata = {
        "schema": "r010-prediction-bundle-v2",
        "split": "id_validation",
        "sample_count": len(id_validation_dataset.sample_ids),
        "checkpoint_epochs": list(training_config.checkpoint_epochs),
        "checkpoint_sha256": [
            record["sha256"] for record in summary["checkpoints"]
        ],
        "trajectory_shape": list(id_validation_dataset.targets.shape[1:]),
        "axis_order": ["sample", "candidate", "time", "space"],
        "input_channel_order": [
            "initial_state",
            "viscosity",
            "forcing",
            "x_normalized",
            "t_normalized",
        ],
        "truth_role": (
            "ID development evaluation and preregistered catastrophe gate only; "
            "not selector input"
        ),
        "eligibility_inputs": [
            "prediction finiteness",
            "prediction grid/shape",
            "aggregate ID relative_l2 catastrophe threshold",
        ],
        "ood_truth_accessed": False,
        "provenance": dict(provenance),
    }
    id_features = id_validation_dataset.features.numpy()
    _write_prediction_bundle_v2(
        prediction_bundle_path,
        sample_ids=id_validation_dataset.sample_ids,
        candidate_ids=tuple(
            f"epoch-{epoch:04d}" for epoch in training_config.checkpoint_epochs
        ),
        candidate_trajectories=np.stack(checkpoint_predictions, axis=1),
        physical_times=id_validation_dataset.physical_times,
        physical_length=id_validation_dataset.physical_length,
        initial_states=id_features[:, 0, :, 0],
        viscosities=id_features[:, 0, 0, 1],
        forcing_trajectories=id_features[..., 2],
        input_descriptors=id_validation_dataset.input_descriptors,
        truth_trajectories=id_validation_dataset.targets.numpy(),
        metadata=bundle_metadata,
    )
    summary["status"] = "completed"
    summary["training_wall_seconds"] = time.perf_counter() - training_started
    summary["checkpoint_count"] = len(summary["checkpoints"])
    summary["all_checkpoints_eligible"] = all(
        record["id_eligibility"]["eligible"] for record in summary["checkpoints"]
    )
    summary["peak_cuda_memory_mb"] = (
        torch.cuda.max_memory_allocated(device) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    summary["prediction_bundle"] = {
        "path": str(prediction_bundle_path.resolve()),
        "sha256": file_sha256(prediction_bundle_path),
        "metadata": bundle_metadata,
    }
    summary["metrics_path"] = str(metrics_path.resolve())
    _atomic_json_write(metrics_path, summary)
    return summary


__all__ = [
    "ALLOWED_SUPERVISED_SPLITS",
    "BurgersSupervisedSolveError",
    "BurgersTrajectoryDataset",
    "BurgersTruthArrays",
    "EligibilityResult",
    "EvaluationMetrics",
    "FNOTrainingConfig",
    "PredictionTruthLeakageError",
    "assess_id_eligibility",
    "canonical_sha256",
    "evaluate_trajectory_model",
    "file_sha256",
    "load_prediction_bundle_v2",
    "make_fno_features",
    "materialize_burgers_truth_cache",
    "set_global_determinism",
    "source_bundle_sha256",
    "train_fno_smoke",
    "convert_legacy_prediction_bundle_to_v2",
]
