#!/usr/bin/env python3
"""Train/ID-only stability pilot for the reaction--diffusion CNO cell.

This is deliberately not a candidate-production or paper-evidence entrypoint.
It reuses the authenticated train/ID caches from a failed formal R062 run,
screens a fixed learning-rate grid on one development seed, and confirms the
largest passing rate on two independent development seeds.  The shared
protocol loader materializes frozen fresh-OOD *descriptors* for validation,
but none enter training, selection, or confirmation, and no fresh-OOD truth
is solved or read.
"""

from __future__ import annotations

import os

for _thread_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any, Mapping

import torch

from opproprank.fresh_candidate_pipeline import (
    _load_cell_datasets,
    _reaction_cache_source_paths,
)
from opproprank.fresh_candidates import (
    FreshTrainingConfig,
    _model_config,
    _train_one_run,
)
from opproprank.fresh_protocol import load_fresh_validation_protocol
from opproprank.reaction_diffusion import DirichletGrid2D
from opproprank.reaction_diffusion_data import (
    load_reaction_diffusion_protocol,
)
from opproprank.reaction_diffusion_training import (
    REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA,
    _validate_solver_contract,
)
from opproprank.secure_artifacts import (
    cache_completion_path,
    canonical_json_bytes,
    exclusive_json_write,
    read_json_mapping,
    read_regular_file_bytes,
)
from opproprank.training import canonical_sha256, source_bundle_sha256


PILOT_SCHEMA = "rd-cno-optimizer-pilot-v2"
PILOT_RESULT_SCHEMA = "rd-cno-optimizer-pilot-result-v2"
PILOT_MANIFEST_SCHEMA = "rd-cno-optimizer-pilot-manifest-v2"
SCREENING_LEARNING_RATES = (1.0e-3, 5.0e-4, 2.0e-4, 1.0e-4)
SCREENING_SEED = 73120991
CONFIRMATION_SEEDS = (73120992, 73120993)
TARGET_MAXIMUM_ID_RELATIVE_L2 = 1.0
LOOSE_SCREENING_MAXIMUM_ID_RELATIVE_L2 = 1.0e15
FAILED_ARTIFACT_FILES = (
    "pipeline_failure.json",
    "resolved_config.json",
    "supervised_data.json",
)
THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _file_sha256(path: Path, *, name: str) -> str:
    return hashlib.sha256(
        read_regular_file_bytes(path, name=name)
    ).hexdigest()


def _file_record(path: Path, *, name: str) -> dict[str, Any]:
    data = read_regular_file_bytes(path, name=name)
    return {
        "path": str(path.resolve(strict=True)),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _failed_artifact_sources(
    failed_artifact: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    values: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for filename in FAILED_ARTIFACT_FILES:
        path = failed_artifact / filename
        value, digest = read_json_mapping(
            path,
            name=f"failed R062 {filename}",
        )
        record = _file_record(path, name=f"failed R062 {filename}")
        if record["sha256"] != digest:
            raise RuntimeError(f"{filename} changed during bound read")
        values[filename] = value
        records[filename] = record
    return (
        values["pipeline_failure.json"],
        values["resolved_config.json"],
        values["supervised_data.json"],
        records,
    )


def _cache_bindings(
    *,
    supervised: Mapping[str, Any],
    resolved: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    try:
        records = supervised["pdes"]["reaction_diffusion"]
        authorization = resolved["cache_generation_authorization"]
    except (KeyError, TypeError) as error:
        raise ValueError("failed R062 cache records are incomplete") from error
    result: dict[str, dict[str, Any]] = {}
    for split in ("train", "id_validation"):
        expected = records[split]
        if (
            not isinstance(expected, Mapping)
            or expected.get("generation_authorization") != authorization
        ):
            raise RuntimeError(
                f"failed R062 {split} cache authorization mismatch"
            )
        paths = {
            "cache": (expected["cache_path"], expected["cache_sha256"]),
            "metadata": (
                expected["metadata_path"],
                expected["metadata_sha256"],
            ),
            "completion": (
                expected["completion_path"],
                expected["completion_sha256"],
            ),
        }
        verified_files: dict[str, dict[str, Any]] = {}
        for label, (raw_path, expected_sha256) in paths.items():
            record = _file_record(
                Path(raw_path),
                name=f"failed R062 {split} {label}",
            )
            if record["sha256"] != expected_sha256:
                raise RuntimeError(
                    f"failed R062 {split} {label} digest mismatch"
                )
            verified_files[label] = record
        sample_ids = expected.get("sample_ids")
        if not isinstance(sample_ids, list):
            raise ValueError(f"failed R062 {split} sample IDs are invalid")
        result[split] = {
            "expected_record_canonical_sha256": hashlib.sha256(
                canonical_json_bytes(expected)
            ).hexdigest(),
            "count": int(expected["count"]),
            "input_set_sha256": str(expected["input_set_sha256"]),
            "sample_ids_canonical_sha256": hashlib.sha256(
                canonical_json_bytes(sample_ids)
            ).hexdigest(),
            "source_generation_cache_hit": bool(expected["cache_hit"]),
            "generation_authorization": dict(authorization),
            "verified_files": verified_files,
        }
    return result


def _verify_bound_inputs(request: Mapping[str, Any]) -> None:
    failed_artifact = Path(request["failed_artifact"])
    source_files = request["source_files"]
    for filename in FAILED_ARTIFACT_FILES:
        expected = source_files[filename]
        observed = _file_record(
            failed_artifact / filename,
            name=f"worker-bound failed R062 {filename}",
        )
        if observed != expected:
            raise RuntimeError(
                f"worker-bound failed R062 {filename} changed"
            )
    protocol_record = _file_record(
        Path(request["protocol_path"]),
        name="worker-bound optimizer pilot protocol",
    )
    if protocol_record != request["protocol_file"]:
        raise RuntimeError("optimizer pilot protocol changed")
    for split, binding in request["cache_bindings"].items():
        for label, expected in binding["verified_files"].items():
            observed = _file_record(
                Path(expected["path"]),
                name=f"worker-bound {split} {label}",
            )
            if observed != expected:
                raise RuntimeError(
                    f"worker-bound {split} {label} changed"
                )


def _verify_cache_hit_identity(
    *,
    repository_root: Path,
    cache_root: Path,
    protocol: Mapping[str, Any],
    generation_authorization: Mapping[str, Any],
    split: str,
    binding: Mapping[str, Any],
) -> None:
    """Prove the materializer will select the pre-existing bound cache."""

    data_config = (
        repository_root
        / protocol["inputs"]["reaction_diffusion"]["config_path"]
    )
    input_protocol = load_reaction_diffusion_protocol(data_config)
    count = int(binding["count"])
    protocol_count = int(
        protocol["candidates"][
            (
                "train_sample_count"
                if split == "train"
                else "id_validation_sample_count"
            )
        ]
    )
    if count != protocol_count:
        raise RuntimeError(
            f"{split} cache count differs from the materializer request"
        )
    selected = input_protocol.split(split)[:count]
    if len(selected) != count:
        raise RuntimeError(f"{split} descriptor count changed")
    input_hashes = [
        canonical_sha256(sample.to_dict())
        for sample in selected
    ]
    grid = DirichletGrid2D(
        interior_points=int(
            protocol["grids"]["reaction_diffusion"][
                "native_interior"
            ]
        ),
        physical_length=float(
            protocol["grids"]["reaction_diffusion"][
                "physical_length"
            ]
        ),
    )
    runtime_contract = {
        "split": split,
        "count": count,
        "grid": {
            "interior_points": int(grid.interior_points),
            "physical_length": float(grid.physical_length),
            "complete_array_size": int(grid.total_points),
        },
        "truth_solver": _validate_solver_contract(
            protocol["solvers"]["reaction_diffusion_oracle"]
        ),
    }
    code_sha256, _ = source_bundle_sha256(
        _reaction_cache_source_paths(repository_root)
    )
    identity = {
        "schema": REACTION_DIFFUSION_TRUTH_CACHE_SCHEMA,
        "protocol_config_sha256": input_protocol.config_sha256,
        "runtime_contract_sha256": canonical_sha256(
            runtime_contract
        ),
        "code_sha256": code_sha256,
        "input_set_sha256": canonical_sha256(input_hashes),
        "runtime_contract": runtime_contract,
        "generation_authorization_sha256": canonical_sha256(
            generation_authorization
        ),
    }
    metadata_path = Path(
        binding["verified_files"]["metadata"]["path"]
    )
    metadata, _ = read_json_mapping(
        metadata_path,
        name=f"bound {split} cache metadata",
    )
    cache_path = Path(binding["verified_files"]["cache"]["path"])
    completion_path = Path(
        binding["verified_files"]["completion"]["path"]
    )
    if (
        metadata_path.resolve(strict=True)
        != cache_path.with_suffix(".json").resolve(strict=True)
        or completion_path.resolve(strict=True)
        != cache_completion_path(cache_path).resolve(strict=True)
    ):
        raise RuntimeError(f"{split} bound cache triad is inconsistent")
    expected_cache_directory = (
        cache_root.resolve(strict=True) / "reaction_diffusion"
    ).resolve(strict=True)
    if any(
        path.resolve(strict=True).parent != expected_cache_directory
        for path in (cache_path, metadata_path, completion_path)
    ):
        raise RuntimeError(
            f"{split} bound cache is outside the materializer target"
        )
    expected_cache_key = canonical_sha256(identity)
    if (
        metadata.get("identity") != identity
        or cache_path.name
        != f"{split}_{count}_v1_{expected_cache_key[:16]}.npz"
    ):
        raise RuntimeError(
            f"{split} cache identity drift would trigger regeneration"
        )


def _cuda_context() -> dict[str, Any]:
    available = bool(torch.cuda.is_available())
    context: dict[str, Any] = {
        "available": available,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_count": int(torch.cuda.device_count()) if available else 0,
    }
    if not available:
        return context
    logical_index = int(torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(logical_index)
    context.update(
        {
            "logical_device_index": logical_index,
            "device_name": str(properties.name),
            "device_uuid": str(properties.uuid),
            "total_memory_bytes": int(properties.total_memory),
        }
    )
    return context


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "commit": commit,
        "short_commit": commit[:12],
        "dirty": bool(status),
        "status_porcelain": status,
    }


def _checkpoint_record(
    summary: Mapping[str, Any],
    *,
    epoch: int,
) -> Mapping[str, Any]:
    matches = [
        value for value in summary["checkpoints"]
        if int(value["epoch"]) == epoch
    ]
    if len(matches) != 1:
        raise RuntimeError(f"pilot checkpoint epoch {epoch} is missing")
    return matches[0]


def screening_row_passes(
    row: Mapping[str, Any],
    *,
    maximum_id_relative_l2: float = TARGET_MAXIMUM_ID_RELATIVE_L2,
) -> bool:
    """Return the predeclared train/ID-only screening decision."""

    if row.get("status") != "completed":
        return False
    epoch_20 = row.get("epoch_20")
    history = row.get("training_history")
    if not isinstance(epoch_20, Mapping) or not isinstance(history, list):
        return False
    metrics = epoch_20.get("id_validation")
    if not isinstance(metrics, Mapping):
        return False
    losses = [
        value.get("train_mse")
        for value in history
        if isinstance(value, Mapping)
    ]
    return (
        len(losses) == 20
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in losses
        )
        and metrics.get("finite") is True
        and metrics.get("hard_constraint_max_abs") == 0.0
        and isinstance(metrics.get("relative_l2"), (int, float))
        and not isinstance(metrics["relative_l2"], bool)
        and math.isfinite(float(metrics["relative_l2"]))
        and float(metrics["relative_l2"]) <= maximum_id_relative_l2
    )


def select_largest_passing_learning_rate(
    rows: list[Mapping[str, Any]],
) -> float:
    """Choose the least conservative rate; never optimize the ID score."""

    passing = [
        float(row["learning_rate"])
        for row in rows
        if screening_row_passes(row)
    ]
    if not passing:
        raise RuntimeError("no screening learning rate passed the ID gate")
    return max(passing)


def _cache_load_record(
    dataset: Any,
    *,
    split: str,
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    cache_path = Path(binding["verified_files"]["cache"]["path"])
    metadata_path = Path(
        binding["verified_files"]["metadata"]["path"]
    )
    observed = {
        "cache": _file_record(cache_path, name=f"loaded {split} cache"),
        "metadata": _file_record(
            metadata_path,
            name=f"loaded {split} cache metadata",
        ),
        "completion": _file_record(
            Path(binding["verified_files"]["completion"]["path"]),
            name=f"loaded {split} cache completion",
        ),
    }
    if observed != binding["verified_files"]:
        raise RuntimeError(f"loaded {split} cache evidence changed")
    metadata, metadata_sha256 = read_json_mapping(
        metadata_path,
        name=f"loaded {split} cache metadata",
    )
    if (
        metadata_sha256 != observed["metadata"]["sha256"]
        or dataset.cache_metadata != metadata
        or hashlib.sha256(
            canonical_json_bytes(list(dataset.sample_ids))
        ).hexdigest()
        != binding["sample_ids_canonical_sha256"]
    ):
        raise RuntimeError(f"loaded {split} dataset evidence mismatch")
    return {
        "split": split,
        "cache_hit": True,
        "cache_hit_verification": (
            "cache, metadata, and completion were hash-verified and "
            "contract-published before worker launch; the immutable cache "
            "loader returned the identical metadata and sample-ID sequence"
        ),
        "expected_record_canonical_sha256": binding[
            "expected_record_canonical_sha256"
        ],
        "input_set_sha256": binding["input_set_sha256"],
        "sample_ids_canonical_sha256": binding[
            "sample_ids_canonical_sha256"
        ],
        "files": observed,
    }


def _failure_file_record(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return _file_record(path, name="optimizer pilot worker failure")


def _failure_resource_telemetry(
    *,
    worker_context: Mapping[str, Any] | None,
    external_failure: bool,
) -> dict[str, Any]:
    if external_failure:
        return {
            "available": False,
            "reason": (
                "worker future raised outside the worker return path; "
                "child CUDA counters are unavailable"
            ),
            "peak_cuda_memory_allocated_bytes": None,
            "peak_cuda_memory_reserved_bytes": None,
        }
    if (
        worker_context is None
        or worker_context.get("cuda", {}).get("available") is not True
        or not torch.cuda.is_available()
    ):
        return {
            "available": False,
            "reason": "worker CUDA context was unavailable",
            "peak_cuda_memory_allocated_bytes": None,
            "peak_cuda_memory_reserved_bytes": None,
        }
    try:
        logical_index = int(
            worker_context["cuda"]["logical_device_index"]
        )
        return {
            "available": True,
            "reason": None,
            "peak_cuda_memory_allocated_bytes": int(
                torch.cuda.max_memory_allocated(logical_index)
            ),
            "peak_cuda_memory_reserved_bytes": int(
                torch.cuda.max_memory_reserved(logical_index)
            ),
        }
    except BaseException as error:
        return {
            "available": False,
            "reason": (
                "CUDA peak counters could not be read after failure: "
                f"{type(error).__name__}: {error}"
            ),
            "peak_cuda_memory_allocated_bytes": None,
            "peak_cuda_memory_reserved_bytes": None,
        }


def _failed_worker_row(
    request: Mapping[str, Any],
    error: BaseException,
    *,
    worker_context: Mapping[str, Any] | None,
    external_failure: bool,
) -> dict[str, Any]:
    artifact_directory = Path(request["artifact_directory"])
    artifact_directory.mkdir(parents=True, exist_ok=True)
    training_failure = _failure_file_record(
        artifact_directory / "failure.json"
    )
    resource_telemetry = _failure_resource_telemetry(
        worker_context=worker_context,
        external_failure=external_failure,
    )
    failure_path = artifact_directory / (
        "pilot_external_failure.json"
        if external_failure
        else "pilot_worker_failure.json"
    )
    failure = {
        "schema": "rd-cno-optimizer-pilot-worker-failure-v1",
        "status": "failed",
        "stage": (
            "confirmation"
            if bool(request["confirmation"])
            else "screening"
        ),
        "learning_rate": float(request["learning_rate"]),
        "seed": int(request["seed"]),
        "worker_slot": int(request["worker_slot"]),
        "external_failure": bool(external_failure),
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "worker_context": (
            dict(worker_context)
            if worker_context is not None
            else None
        ),
        "resource_telemetry": resource_telemetry,
        "training_failure": training_failure,
        "fresh_descriptors_materialized_for_protocol_validation": True,
        "fresh_descriptors_consumed_by_training_or_selection": False,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }
    exclusive_json_write(failure_path, failure)
    return {
        "status": "failed",
        "stage": failure["stage"],
        "learning_rate": failure["learning_rate"],
        "seed": failure["seed"],
        "worker_slot": failure["worker_slot"],
        "error_type": failure["error_type"],
        "error": failure["error"],
        "worker_context": failure["worker_context"],
        "resource_telemetry": resource_telemetry,
        "peak_cuda_memory_bytes": resource_telemetry[
            "peak_cuda_memory_allocated_bytes"
        ],
        "artifact_directory": str(artifact_directory),
        "failure_artifact": _file_record(
            failure_path,
            name="optimizer pilot worker failure",
        ),
        "training_failure": training_failure,
        "fresh_descriptors_materialized_for_protocol_validation": True,
        "fresh_descriptors_consumed_by_training_or_selection": False,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }


def _worker(request: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    worker_context: dict[str, Any] | None = None
    try:
        worker_context = {
            "pid": os.getpid(),
            "worker_slot": int(request["worker_slot"]),
            "multiprocessing_start_method": (
                multiprocessing.get_start_method()
            ),
            "thread_environment": {
                key: os.environ.get(key)
                for key in THREAD_ENVIRONMENT_KEYS
            },
            "cuda": _cuda_context(),
        }
        _verify_bound_inputs(request)
        failed_artifact = Path(request["failed_artifact"])
        resolved, resolved_sha256 = read_json_mapping(
            failed_artifact / "resolved_config.json",
            name="failed R062 resolved config",
        )
        supervised, supervised_sha256 = read_json_mapping(
            failed_artifact / "supervised_data.json",
            name="failed R062 supervised data",
        )
        if (
            resolved_sha256
            != request["source_files"]["resolved_config.json"]["sha256"]
            or supervised_sha256
            != request["source_files"]["supervised_data.json"]["sha256"]
        ):
            raise RuntimeError("worker failed-artifact bindings changed")
        protocol_path = Path(request["protocol_path"])
        protocol = load_fresh_validation_protocol(protocol_path)
        for split in ("train", "id_validation"):
            _verify_cache_hit_identity(
                repository_root=Path(request["repository_root"]),
                cache_root=Path(
                    resolved["execution"]["cache_root"]
                ),
                protocol=protocol,
                generation_authorization=resolved[
                    "cache_generation_authorization"
                ],
                split=split,
                binding=request["cache_bindings"][split],
            )
        train_dataset, id_dataset = _load_cell_datasets(
            {
                "repository_root": request["repository_root"],
                "protocol_path": str(protocol_path),
                "pde": "reaction_diffusion",
                "cache_generation_authorization": resolved[
                    "cache_generation_authorization"
                ],
                "supervised_data": supervised,
                "cache_root": resolved["execution"]["cache_root"],
            }
        )
        cache_loads = {
            "train": _cache_load_record(
                train_dataset,
                split="train",
                binding=request["cache_bindings"]["train"],
            ),
            "id_validation": _cache_load_record(
                id_dataset,
                split="id_validation",
                binding=request["cache_bindings"]["id_validation"],
            ),
        }
        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if device.type != "cuda":
            raise RuntimeError("RD-CNO optimizer pilot requires CUDA")
        confirmation = bool(request["confirmation"])
        training_config = FreshTrainingConfig(
            epochs=40 if confirmation else 20,
            batch_size=int(protocol["candidates"]["batch_size"]),
            learning_rate=float(request["learning_rate"]),
            weight_decay=float(
                protocol["candidates"]["optimizer"]["weight_decay"]
            ),
            checkpoint_epochs=(
                (20, 40) if confirmation else (10, 20)
            ),
            scheduler="none",
            maximum_id_relative_l2=(
                TARGET_MAXIMUM_ID_RELATIVE_L2
                if confirmation
                else LOOSE_SCREENING_MAXIMUM_ID_RELATIVE_L2
            ),
        )
        summary = _train_one_run(
            train_dataset=train_dataset,
            id_dataset=id_dataset,
            pde="reaction_diffusion",
            architecture="cno",
            ensemble="optimizer_pilot",
            seed=int(request["seed"]),
            model_config=_model_config(
                protocol,
                pde="reaction_diffusion",
                architecture="cno",
            ),
            training_config=training_config,
            device=device,
            artifact_directory=Path(request["artifact_directory"]),
            provenance={
                **dict(request["provenance"]),
                "worker_context": worker_context,
                "cache_loads": cache_loads,
            },
        )
        epoch_20 = _checkpoint_record(summary, epoch=20)
        return {
            "status": "completed",
            "stage": (
                "confirmation" if confirmation else "screening"
            ),
            "learning_rate": float(request["learning_rate"]),
            "seed": int(request["seed"]),
            "worker_slot": int(request["worker_slot"]),
            "epoch_20": epoch_20,
            "epoch_40": (
                _checkpoint_record(summary, epoch=40)
                if confirmation
                else None
            ),
            "training_history": summary["epochs"],
            "peak_cuda_memory_bytes": summary[
                "peak_cuda_memory_bytes"
            ],
            "elapsed_seconds": time.perf_counter() - started,
            "artifact_directory": request["artifact_directory"],
            "worker_context": worker_context,
            "cache_loads": cache_loads,
            "fresh_descriptors_materialized_for_protocol_validation": True,
            "fresh_descriptors_consumed_by_training_or_selection": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
    except BaseException as error:
        return _failed_worker_row(
            request,
            error,
            worker_context=worker_context,
            external_failure=False,
        )


def _run_parallel(
    requests: list[dict[str, Any]],
    *,
    parallel_jobs: int,
    stage: str,
    ledger_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=parallel_jobs,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {
            executor.submit(_worker, request): request
            for request in requests
        }
        for future in as_completed(futures):
            request = futures[future]
            try:
                result = future.result()
            except BaseException as error:
                result = _failed_worker_row(
                    request,
                    error,
                    worker_context=None,
                    external_failure=True,
                )
            results.append(result)
    ordered = sorted(
        results,
        key=lambda value: (
            -float(value["learning_rate"]),
            int(value["seed"]),
        ),
    )
    execution = {
        "schema": "rd-cno-optimizer-pilot-stage-execution-v1",
        "stage": stage,
        "multiprocessing_start_method": "spawn",
        "requested_parallel_jobs": parallel_jobs,
        "effective_parallel_jobs": min(parallel_jobs, len(requests)),
        "submitted_count": len(requests),
        "terminal_count": len(ordered),
        "completed_count": sum(
            row["status"] == "completed" for row in ordered
        ),
        "failed_count": sum(
            row["status"] == "failed" for row in ordered
        ),
        "tasks": [
            {
                "learning_rate": row["learning_rate"],
                "seed": row["seed"],
                "worker_slot": row["worker_slot"],
                "status": row["status"],
                "worker_context": row.get("worker_context"),
                "peak_cuda_memory_bytes": row.get(
                    "peak_cuda_memory_bytes"
                ),
                "resource_telemetry": row.get(
                    "resource_telemetry"
                ),
                "failure_artifact": row.get("failure_artifact"),
            }
            for row in ordered
        ],
    }
    if execution["terminal_count"] != execution["submitted_count"]:
        raise RuntimeError(f"{stage} task accounting is incomplete")
    exclusive_json_write(ledger_path, execution)
    return ordered, execution


def _artifact_manifest(artifact_directory: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in sorted(artifact_directory.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        data = read_regular_file_bytes(path, name="optimizer pilot artifact")
        records.append(
            {
                "path": path.relative_to(artifact_directory).as_posix(),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return {
        "schema": PILOT_MANIFEST_SCHEMA,
        "status": "complete",
        "evidence_eligible": False,
        "files": records,
        "aggregate_sha256": hashlib.sha256(
            json.dumps(
                records,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "publication_rule": "artifact manifest published last",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failed-artifact", type=Path, required=True)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    git = _git_state(repository_root)
    if git["dirty"]:
        raise RuntimeError("optimizer pilot requires a clean worktree")
    if not 1 <= args.parallel_jobs <= 4:
        raise ValueError("parallel-jobs must lie between one and four")
    failed_artifact = args.failed_artifact.resolve(strict=True)
    (
        failed,
        resolved,
        supervised,
        source_files,
    ) = _failed_artifact_sources(
        failed_artifact
    )
    if (
        failed.get("status") != "failed"
        or failed.get("stage") != "candidate_training"
        or failed.get("fresh_ood_inputs_used_for_training") is not False
        or failed.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("optimizer pilot source is not an authorized failure")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_directory = args.artifacts_root.resolve() / (
        f"rd_cno_optimizer_pilot_{timestamp}_{git['short_commit']}"
    )
    artifact_directory.mkdir(parents=True, exist_ok=False)
    protocol_path = repository_root / "configs/fresh_validation_protocol.yaml"
    protocol_file = _file_record(
        protocol_path,
        name="optimizer pilot protocol",
    )
    cache_bindings = _cache_bindings(
        supervised=supervised,
        resolved=resolved,
    )
    provenance = {
        "schema": PILOT_SCHEMA,
        "status": "development_only",
        "evidence_eligible": False,
        "repository_git": git,
        "failed_r062_artifact": str(failed_artifact),
        "failed_r062_source_files": source_files,
        "protocol_file": protocol_file,
        "cache_generation_authorization": resolved[
            "cache_generation_authorization"
        ],
        "cache_bindings": cache_bindings,
        "selection_rule": (
            "largest fixed-grid learning rate whose screening seed has "
            "finite 20-epoch history, exact boundary constraint, and "
            "ID relative L2 <= 1.0"
        ),
        "baseline_learning_rate_rejected_by_formal_run": 2.0e-3,
        "screening_learning_rates": list(SCREENING_LEARNING_RATES),
        "screening_seed": SCREENING_SEED,
        "confirmation_seeds": list(CONFIRMATION_SEEDS),
        "execution": {
            "multiprocessing_start_method": "spawn",
            "requested_parallel_jobs": args.parallel_jobs,
            "screening_effective_parallel_jobs": min(
                args.parallel_jobs,
                len(SCREENING_LEARNING_RATES),
            ),
            "confirmation_effective_parallel_jobs": min(
                args.parallel_jobs,
                len(CONFIRMATION_SEEDS),
            ),
            "thread_environment": {
                key: os.environ.get(key)
                for key in THREAD_ENVIRONMENT_KEYS
            },
            "controller_pid": os.getpid(),
            "controller_cuda": _cuda_context(),
        },
        "fresh_descriptors_materialized_for_protocol_validation": True,
        "fresh_descriptors_consumed_by_training_or_selection": False,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }
    exclusive_json_write(
        artifact_directory / "pilot_contract.json",
        provenance,
    )
    try:
        screening_requests = [
            {
                "repository_root": str(repository_root),
                "protocol_path": str(protocol_path),
                "protocol_file": protocol_file,
                "failed_artifact": str(failed_artifact),
                "source_files": source_files,
                "cache_bindings": cache_bindings,
                "artifact_directory": str(
                    artifact_directory
                    / "screening"
                    / (
                        f"lr_{learning_rate:.1e}_seed_{SCREENING_SEED}"
                    )
                ),
                "learning_rate": learning_rate,
                "seed": SCREENING_SEED,
                "confirmation": False,
                "worker_slot": worker_slot,
                "provenance": provenance,
            }
            for worker_slot, learning_rate in enumerate(
                SCREENING_LEARNING_RATES
            )
        ]
        screening, screening_execution = _run_parallel(
            screening_requests,
            parallel_jobs=args.parallel_jobs,
            stage="screening",
            ledger_path=(
                artifact_directory / "screening_execution.json"
            ),
        )
        selected_learning_rate = select_largest_passing_learning_rate(
            screening
        )
        confirmation_requests = [
            {
                "repository_root": str(repository_root),
                "protocol_path": str(protocol_path),
                "protocol_file": protocol_file,
                "failed_artifact": str(failed_artifact),
                "source_files": source_files,
                "cache_bindings": cache_bindings,
                "artifact_directory": str(
                    artifact_directory
                    / "confirmation"
                    / (
                        f"lr_{selected_learning_rate:.1e}_seed_{seed}"
                    )
                ),
                "learning_rate": selected_learning_rate,
                "seed": seed,
                "confirmation": True,
                "worker_slot": worker_slot,
                "provenance": provenance,
            }
            for worker_slot, seed in enumerate(CONFIRMATION_SEEDS)
        ]
        confirmation, confirmation_execution = _run_parallel(
            confirmation_requests,
            parallel_jobs=min(args.parallel_jobs, len(confirmation_requests)),
            stage="confirmation",
            ledger_path=(
                artifact_directory / "confirmation_execution.json"
            ),
        )
        if (
            len(confirmation) != len(CONFIRMATION_SEEDS)
            or any(
                row.get("status") != "completed"
                for row in confirmation
            )
            or any(
                row["epoch_20"]["id_eligibility"]["eligible"] is not True
                or row["epoch_40"]["id_eligibility"]["eligible"] is not True
                for row in confirmation
            )
        ):
            raise RuntimeError(
                "optimizer confirmation did not complete both frozen seeds"
            )
        result = {
            "schema": PILOT_RESULT_SCHEMA,
            "status": "DEV_ONLY_OPTIMIZER_STABILITY_PASS",
            "evidence_eligible": False,
            "selected_learning_rate": selected_learning_rate,
            "screening": screening,
            "confirmation": confirmation,
            "execution": {
                "screening": screening_execution,
                "confirmation": confirmation_execution,
            },
            "source_files": source_files,
            "protocol_file": protocol_file,
            "cache_bindings": cache_bindings,
            "fresh_descriptors_materialized_for_protocol_validation": True,
            "fresh_descriptors_consumed_by_training_or_selection": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        exclusive_json_write(
            artifact_directory / "pilot_result.json",
            result,
        )
        exclusive_json_write(
            artifact_directory / "artifact_manifest.json",
            _artifact_manifest(artifact_directory),
        )
    except BaseException as error:
        exclusive_json_write(
            artifact_directory / "pilot_failure.json",
            {
                "schema": PILOT_RESULT_SCHEMA,
                "status": "DEV_ONLY_OPTIMIZER_STABILITY_FAIL",
                "evidence_eligible": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "source_files": source_files,
                "protocol_file": protocol_file,
                "cache_bindings": cache_bindings,
                "fresh_descriptors_materialized_for_protocol_validation": True,
                "fresh_descriptors_consumed_by_training_or_selection": False,
                "fresh_ood_inputs_used_for_training": False,
                "fresh_ood_truth_accessed": False,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise
    print(
        json.dumps(
            {
                "artifact_directory": str(artifact_directory),
                "status": result["status"],
                "selected_learning_rate": selected_learning_rate,
                "artifact_manifest_sha256": _file_sha256(
                    artifact_directory / "artifact_manifest.json",
                    name="optimizer pilot artifact manifest",
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
