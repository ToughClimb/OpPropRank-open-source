"""Leakage-safe supervised caches for stationary reaction--diffusion models.

Only the ``train`` and ``id_validation`` descriptor splits are accepted.
Fresh OOD descriptors are intentionally inaccessible through this module.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from torch.utils.data import Dataset

from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    ReactionDiffusionLinearSolveError,
    ReactionDiffusionNonlinearSolveError,
    solve_reaction_diffusion_truth,
)
from opproprank.reaction_diffusion_data import (
    ReactionDiffusionInputSpec,
    canonical_sha256,
    load_reaction_diffusion_protocol,
)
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
from opproprank.training import source_bundle_sha256


FloatArray = NDArray[np.float64]
ALLOWED_SUPERVISED_SPLITS = frozenset({"train", "id_validation"})
REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA = (
    "reaction-diffusion-supervised-truth-cache-v1"
)
PAYLOAD_NAMES = (
    "sample_ids",
    "coefficient",
    "forcing",
    "reaction_linear",
    "reaction_cubic",
    "solution",
)


class ReactionDiffusionSupervisedSolveError(RuntimeError):
    """Fail-closed supervised solve error with serializable diagnostics."""

    def __init__(
        self,
        message: str,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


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
    encoded = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(encoded).to_bytes(8, byteorder="big"))
    digest.update(encoded)
    digest.update(contiguous.tobytes(order="C"))
    return {
        "dtype": contract["dtype"],
        "shape": contract["shape"],
        "sha256": digest.hexdigest(),
    }


def _payload_records(
    payloads: Mapping[str, NDArray[Any]],
) -> dict[str, dict[str, Any]]:
    if set(payloads) != set(PAYLOAD_NAMES):
        raise ValueError("reaction-diffusion cache payload names mismatch")
    return {
        name: _array_payload_record(name, payloads[name])
        for name in PAYLOAD_NAMES
    }


@dataclass(frozen=True)
class ReactionDiffusionTruthArrays:
    """Hash-validated native-grid fields and solutions for one ID split."""

    split: str
    sample_ids: tuple[str, ...]
    coefficient: FloatArray
    forcing: FloatArray
    reaction_linear: FloatArray
    reaction_cubic: FloatArray
    solution: FloatArray
    cache_path: Path
    cache_hit: bool
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.split not in ALLOWED_SUPERVISED_SPLITS:
            raise ValueError("reaction-diffusion cache contains a forbidden split")
        count = len(self.sample_ids)
        if self.coefficient.ndim != 3:
            raise ValueError("coefficient must have shape (sample,x,y)")
        if self.forcing.shape != self.coefficient.shape:
            raise ValueError("forcing and coefficient shapes differ")
        if self.solution.shape != self.coefficient.shape:
            raise ValueError("solution and coefficient shapes differ")
        if self.reaction_linear.shape != (count,):
            raise ValueError("reaction_linear shape mismatch")
        if self.reaction_cubic.shape != (count,):
            raise ValueError("reaction_cubic shape mismatch")
        if self.coefficient.shape[0] != count:
            raise ValueError("sample and field counts differ")
        for name, values in (
            ("coefficient", self.coefficient),
            ("forcing", self.forcing),
            ("reaction_linear", self.reaction_linear),
            ("reaction_cubic", self.reaction_cubic),
            ("solution", self.solution),
        ):
            if values.dtype != np.float64 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite float64")
        if np.any(self.coefficient <= 0.0):
            raise ValueError("diffusion coefficient must be positive")
        boundary = np.concatenate(
            (
                self.solution[:, 0, :].ravel(),
                self.solution[:, -1, :].ravel(),
                self.solution[:, :, 0].ravel(),
                self.solution[:, :, -1].ravel(),
            )
        )
        if not np.array_equal(boundary, np.zeros_like(boundary)):
            raise ValueError("cached solution violates the exact zero boundary")


def make_stationary_features(
    arrays: ReactionDiffusionTruthArrays,
    *,
    grid: DirichletGrid2D,
) -> NDArray[np.float32]:
    """Build ``a, f, x, y, lambda, gamma`` complete-array channels."""

    count, size_x, size_y = arrays.solution.shape
    expected = (grid.total_points, grid.total_points)
    if (size_x, size_y) != expected:
        raise ValueError("cached reaction-diffusion grid mismatch")
    coordinates = grid.physical_points / grid.physical_length
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    x_channel = np.broadcast_to(x[None, :, :, None], (count, size_x, size_y, 1))
    y_channel = np.broadcast_to(y[None, :, :, None], (count, size_x, size_y, 1))
    linear = np.broadcast_to(
        arrays.reaction_linear[:, None, None, None],
        (count, size_x, size_y, 1),
    )
    cubic = np.broadcast_to(
        arrays.reaction_cubic[:, None, None, None],
        (count, size_x, size_y, 1),
    )
    return np.asarray(
        np.concatenate(
            (
                arrays.coefficient[..., None],
                arrays.forcing[..., None],
                x_channel,
                y_channel,
                linear,
                cubic,
            ),
            axis=-1,
        ),
        dtype=np.float32,
    )


class ReactionDiffusionDataset(Dataset[tuple[Tensor, Tensor]]):
    """In-memory float32 view of one supervised stationary cache."""

    def __init__(
        self,
        arrays: ReactionDiffusionTruthArrays,
        *,
        grid: DirichletGrid2D,
    ) -> None:
        self.features = torch.from_numpy(make_stationary_features(arrays, grid=grid))
        self.targets = torch.from_numpy(
            np.asarray(arrays.solution, dtype=np.float32)
        )
        self.sample_ids = arrays.sample_ids
        self.cache_metadata = dict(arrays.metadata)
        descriptors = self.cache_metadata.get("input_descriptors")
        if not isinstance(descriptors, list) or len(descriptors) != len(
            self.sample_ids
        ):
            raise ValueError("cache must contain one descriptor per sample")
        self.input_descriptors = tuple(dict(value) for value in descriptors)
        self.physical_length = float(grid.physical_length)
        self.interior_points = int(grid.interior_points)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.features[index], self.targets[index]


def _solve_one(
    sample: ReactionDiffusionInputSpec,
    grid: DirichletGrid2D,
    solver: Mapping[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    coefficient = sample.coefficient(
        grid.physical_points,
        grid.physical_points,
    )
    forcing = sample.forcing(
        grid.physical_points,
        grid.physical_points,
    )
    try:
        truth = solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=sample.reaction_linear,
            reaction_cubic=sample.reaction_cubic,
            grid=grid,
            nonlinear_relative_tolerance=float(
                solver["nonlinear_relative_tolerance"]
            ),
            nonlinear_absolute_tolerance=float(
                solver["nonlinear_absolute_tolerance"]
            ),
            maximum_newton_iterations=int(
                solver["maximum_newton_iterations"]
            ),
            linear_relative_tolerance=float(
                solver["linear_relative_tolerance"]
            ),
            maximum_linear_iterations=int(
                solver["maximum_linear_iterations"]
            ),
        )
    except (
        ReactionDiffusionLinearSolveError,
        ReactionDiffusionNonlinearSolveError,
    ) as error:
        return {
            "status": "failed",
            "sample_id": sample.sample_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "diagnostics": error.diagnostics,
            "wall_seconds": time.perf_counter() - started,
        }
    except BaseException as error:
        return {
            "status": "failed",
            "sample_id": sample.sample_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "diagnostics": {},
            "wall_seconds": time.perf_counter() - started,
        }
    return {
        "status": "completed",
        "sample_id": sample.sample_id,
        "coefficient": coefficient,
        "forcing": forcing,
        "solution": truth.state,
        "telemetry": {
            "newton_iterations": truth.newton_iterations,
            "total_linear_iterations": truth.total_linear_iterations,
            "line_search_reductions": truth.line_search_reductions,
            "residual_norm": truth.residual_norm,
            "relative_nonlinear_residual": truth.relative_nonlinear_residual,
            "iteration_trace": [
                asdict(step) for step in truth.iteration_trace
            ],
            "wall_seconds": time.perf_counter() - started,
        },
    }


def _validate_solver_contract(solver: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "method",
        "dtype",
        "nonlinear_relative_tolerance",
        "nonlinear_absolute_tolerance",
        "maximum_newton_iterations",
        "linear_relative_tolerance",
        "maximum_linear_iterations",
        "independent_recomputation",
    }
    if set(solver) != expected:
        raise ValueError("reaction-diffusion solver contract keys mismatch")
    if solver["method"] != "damped_newton_cg" or solver["dtype"] != "float64":
        raise ValueError("unsupported reaction-diffusion truth solver")
    if solver["independent_recomputation"] is not True:
        raise ValueError("truth solver must retain independent recomputation")
    resolved = dict(solver)
    for key in (
        "nonlinear_relative_tolerance",
        "nonlinear_absolute_tolerance",
        "linear_relative_tolerance",
    ):
        value = float(resolved[key])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{key} must be finite and positive")
        resolved[key] = value
    for key in ("maximum_newton_iterations", "maximum_linear_iterations"):
        if type(resolved[key]) is not int or resolved[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    return resolved


def _load_cache(
    *,
    cache_path: Path,
    metadata_path: Path,
    expected_identity: Mapping[str, Any],
    expected_base_metadata: Mapping[str, Any],
    cache_key_sha256: str,
    require_completion: bool,
) -> ReactionDiffusionTruthArrays:
    reject_symlink_components(cache_path)
    reject_symlink_components(metadata_path)
    reject_symlink_components(cache_completion_path(cache_path))
    with np.load(cache_path, allow_pickle=False) as archive:
        expected_names = set(PAYLOAD_NAMES) | {"metadata_json"}
        if set(archive.files) != expected_names:
            raise RuntimeError("reaction-diffusion cache keys mismatch")
        metadata = strict_json_loads(
            str(archive["metadata_json"].item()),
            name="reaction-diffusion embedded cache metadata",
        )
        payloads = {
            name: np.asarray(archive[name]).copy() for name in PAYLOAD_NAMES
        }
    if not isinstance(metadata, dict):
        raise RuntimeError("reaction-diffusion cache metadata is not a mapping")
    if metadata.get("identity") != dict(expected_identity):
        raise RuntimeError("reaction-diffusion cache identity mismatch")
    observed_base = dict(metadata)
    observed_base.pop("generation_execution", None)
    observed_base.pop("solver_telemetry", None)
    observed_base.pop("payload_sha256", None)
    if observed_base != dict(expected_base_metadata):
        raise RuntimeError("reaction-diffusion cache metadata mismatch")
    sidecar, _ = read_json_mapping(
        metadata_path,
        name="reaction-diffusion cache sidecar",
    )
    if sidecar != metadata:
        raise RuntimeError("reaction-diffusion cache sidecar mismatch")
    if metadata.get("payload_sha256") != _payload_records(payloads):
        raise RuntimeError("reaction-diffusion cache payload digest mismatch")
    telemetry = metadata.get("solver_telemetry")
    if (
        not isinstance(telemetry, list)
        or len(telemetry) != int(expected_base_metadata["count"])
        or [record.get("sample_id") for record in telemetry]
        != list(expected_base_metadata["sample_ids"])
    ):
        raise RuntimeError("reaction-diffusion solver telemetry mismatch")
    if require_completion:
        verify_cache_completion(
            cache_path=cache_path,
            metadata_path=metadata_path,
            cache_key_sha256=cache_key_sha256,
        )
    split = str(expected_identity["runtime_contract"]["split"])
    sample_ids = tuple(str(value) for value in payloads["sample_ids"].tolist())
    return ReactionDiffusionTruthArrays(
        split=split,
        sample_ids=sample_ids,
        coefficient=np.asarray(payloads["coefficient"], dtype=np.float64),
        forcing=np.asarray(payloads["forcing"], dtype=np.float64),
        reaction_linear=np.asarray(
            payloads["reaction_linear"],
            dtype=np.float64,
        ),
        reaction_cubic=np.asarray(
            payloads["reaction_cubic"],
            dtype=np.float64,
        ),
        solution=np.asarray(payloads["solution"], dtype=np.float64),
        cache_path=cache_path,
        cache_hit=True,
        metadata=metadata,
    )


def _materialize_reaction_diffusion_truth_cache_locked(
    *,
    protocol_config_path: Path,
    split: str,
    count: int,
    grid: DirichletGrid2D,
    cache_directory: Path,
    solver_contract: Mapping[str, Any],
    code_paths: Sequence[Path],
    workers: int = 1,
    generation_authorization: Mapping[str, Any] | None = None,
) -> ReactionDiffusionTruthArrays:
    """Generate or load a hash-bound train/ID cache, never OOD truth."""

    if split not in ALLOWED_SUPERVISED_SPLITS:
        raise ValueError(f"supervised cache may not read split {split!r}")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    solver = _validate_solver_contract(solver_contract)
    protocol = load_reaction_diffusion_protocol(protocol_config_path)
    available = protocol.split(split)
    if count > len(available):
        raise ValueError("requested reaction-diffusion sample count is unavailable")
    selected = available[:count]
    input_hashes = [canonical_sha256(sample.to_dict()) for sample in selected]
    input_set_sha256 = canonical_sha256(input_hashes)
    code_sha256, source_hashes = source_bundle_sha256(code_paths)
    runtime_contract = {
        "split": split,
        "count": count,
        "grid": {
            "interior_points": int(grid.interior_points),
            "physical_length": float(grid.physical_length),
            "complete_array_size": int(grid.total_points),
        },
        "truth_solver": solver,
    }
    identity = {
        "schema": REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA,
        "protocol_config_sha256": protocol.config_sha256,
        "runtime_contract_sha256": canonical_sha256(runtime_contract),
        "code_sha256": code_sha256,
        "input_set_sha256": input_set_sha256,
        "runtime_contract": runtime_contract,
        "generation_authorization_sha256": (
            canonical_sha256(generation_authorization)
            if generation_authorization is not None
            else None
        ),
    }
    cache_key = canonical_sha256(identity)
    cache_directory = ensure_real_directory(cache_directory, create=True)
    cache_path = cache_directory / (
        f"{split}_{count}_v1_{cache_key[:16]}.npz"
    )
    metadata_path = cache_path.with_suffix(".json")
    expected_base_metadata = {
        "schema": REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA,
        "identity": identity,
        "protocol_version": protocol.protocol_version,
        "split": split,
        "count": count,
        "sample_ids": [sample.sample_id for sample in selected],
        "input_descriptors": [
            json.loads(
                json.dumps(
                    sample.to_dict(),
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            for sample in selected
        ],
        "input_sha256": input_hashes,
        "source_sha256": source_hashes,
        "generation_authorization": (
            dict(generation_authorization)
            if generation_authorization is not None
            else None
        ),
    }
    completion_path = cache_completion_path(cache_path)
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
        return _load_cache(
            cache_path=cache_path,
            metadata_path=metadata_path,
            expected_identity=identity,
            expected_base_metadata=expected_base_metadata,
            cache_key_sha256=cache_key,
            require_completion=True,
        )
    if member_exists == (True, True, False):
        try:
            recovered = _load_cache(
                cache_path=cache_path,
                metadata_path=metadata_path,
                expected_identity=identity,
                expected_base_metadata=expected_base_metadata,
                cache_key_sha256=cache_key,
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

    started = time.perf_counter()
    if workers == 1:
        solved = (_solve_one(sample, grid, solver) for sample in selected)
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        solved = executor.map(
            _solve_one,
            selected,
            (grid for _ in selected),
            (solver for _ in selected),
            chunksize=max(1, count // (workers * 8)),
        )
    coefficient = np.empty(
        (count, grid.total_points, grid.total_points),
        dtype=np.float64,
    )
    forcing = np.empty_like(coefficient)
    solution = np.empty_like(coefficient)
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
        raise ReactionDiffusionSupervisedSolveError(
            "reaction-diffusion process controller failed",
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
        raise ReactionDiffusionSupervisedSolveError(
            "reaction-diffusion supervised result count changed",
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
    records: list[dict[str, Any]] = []
    for index, result in enumerate(solved_results):
        expected_sample_id = selected[index].sample_id
        if result.get("sample_id") != expected_sample_id:
            records.append(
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
            records.append(
                {
                    "status": "completed",
                    "sample_id": expected_sample_id,
                    **dict(result["telemetry"]),
                }
            )
        else:
            records.append(
                {
                    "status": "failed",
                    "sample_id": expected_sample_id,
                    "error_type": result.get("error_type", "UnknownError"),
                    "error": result.get("error", "worker solve failed"),
                    "diagnostics": result.get("diagnostics", {}),
                    "wall_seconds": result.get("wall_seconds"),
                }
            )
    failures = [record for record in records if record["status"] == "failed"]
    if failures:
        raise ReactionDiffusionSupervisedSolveError(
            f"{len(failures)} reaction-diffusion solve task(s) failed",
            diagnostics={
                "submitted_count": count,
                "terminal_count": len(records),
                "failed_count": len(failures),
                "task_ledger": records,
            },
        )
    for index, result in enumerate(solved_results):
        coefficient[index] = result["coefficient"]
        forcing[index] = result["forcing"]
        solution[index] = result["solution"]
    reaction_linear = np.asarray(
        [sample.reaction_linear for sample in selected],
        dtype=np.float64,
    )
    reaction_cubic = np.asarray(
        [sample.reaction_cubic for sample in selected],
        dtype=np.float64,
    )
    payloads: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(
            [sample.sample_id for sample in selected],
            dtype=np.str_,
        ),
        "coefficient": coefficient,
        "forcing": forcing,
        "reaction_linear": reaction_linear,
        "reaction_cubic": reaction_cubic,
        "solution": solution,
    }
    metadata = {
        **expected_base_metadata,
        "generation_execution": {
            "workers": workers,
            "wall_seconds": time.perf_counter() - started,
            "recovered_incomplete_transaction": cache_recovery,
        },
        "solver_telemetry": records,
        "payload_sha256": _payload_records(payloads),
    }
    archive = io.BytesIO()
    np.savez_compressed(
        archive,
        metadata_json=np.asarray(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        ),
        **payloads,
    )
    publish_cache_bundle(
        cache_path=cache_path,
        cache_bytes=archive.getvalue(),
        metadata_path=metadata_path,
        metadata=metadata,
        cache_key_sha256=cache_key,
    )
    return ReactionDiffusionTruthArrays(
        split=split,
        sample_ids=tuple(sample.sample_id for sample in selected),
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        solution=solution,
        cache_path=cache_path,
        cache_hit=False,
        metadata=metadata,
    )


def materialize_reaction_diffusion_truth_cache(
    *,
    protocol_config_path: Path,
    split: str,
    count: int,
    grid: DirichletGrid2D,
    cache_directory: Path,
    solver_contract: Mapping[str, Any],
    code_paths: Sequence[Path],
    workers: int = 1,
    generation_authorization: Mapping[str, Any] | None = None,
) -> ReactionDiffusionTruthArrays:
    """Generate/load one immutable cache under a process-safe cache lock."""

    if split not in ALLOWED_SUPERVISED_SPLITS:
        raise ValueError(f"supervised cache may not read split {split!r}")
    safe_directory = ensure_real_directory(cache_directory, create=True)
    lock_path = safe_directory / f".reaction_diffusion_{split}_{count}.lock"
    with cache_lock(lock_path):
        return _materialize_reaction_diffusion_truth_cache_locked(
            protocol_config_path=protocol_config_path,
            split=split,
            count=count,
            grid=grid,
            cache_directory=safe_directory,
            solver_contract=solver_contract,
            code_paths=code_paths,
            workers=workers,
            generation_authorization=generation_authorization,
        )


__all__ = [
    "ALLOWED_SUPERVISED_SPLITS",
    "REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA",
    "ReactionDiffusionDataset",
    "ReactionDiffusionSupervisedSolveError",
    "ReactionDiffusionTruthArrays",
    "make_stationary_features",
    "materialize_reaction_diffusion_truth_cache",
]
