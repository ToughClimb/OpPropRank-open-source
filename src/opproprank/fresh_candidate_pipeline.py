"""Formal R062 candidate-production pipeline.

The pipeline binds every cell to the R061 protocol artifact, materializes
only train/ID truth, trains all eight frozen cells, and publishes the
aggregate manifest last.
"""

from __future__ import annotations

from concurrent.futures import CancelledError, ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from importlib.metadata import version as package_version
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
from typing import Any, Callable, Mapping

import numpy as np
import torch

import opproprank.library as library_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.fresh_candidates import (
    CANDIDATE_LIBRARY_SCHEMA,
    FreshTrainingConfig,
    build_fresh_model,
    load_fresh_checkpoint,
    train_fresh_candidate_cell,
)
from opproprank.fresh_protocol import (
    audit_fresh_input_generators,
    audit_model_contracts,
    load_fresh_validation_protocol,
)
from opproprank.models import trainable_parameter_capacity
from opproprank.reaction_diffusion import DirichletGrid2D
from opproprank.reaction_diffusion_training import (
    ReactionDiffusionDataset,
    materialize_reaction_diffusion_truth_cache,
)
from opproprank.secure_artifacts import (
    cache_completion_path,
    ensure_real_directory,
    file_sha256_safe,
    path_lexists,
    read_json_mapping,
    read_regular_file_bytes,
    reject_symlink_components,
    source_snapshot,
)
from opproprank.training import (
    BurgersTrajectoryDataset,
    canonical_sha256,
    file_sha256,
    materialize_burgers_truth_cache,
    source_bundle_sha256,
)


R062_RESULT_SCHEMA = "fresh-validation-candidate-production-result-v1"
R062_AGGREGATE_SCHEMA = "fresh-validation-candidate-libraries-v1"
R062_ARTIFACT_MANIFEST_SCHEMA = (
    "fresh-validation-candidate-production-artifact-manifest-v1"
)
EXPECTED_PROTOCOL_ARTIFACT_SCHEMA = (
    "fresh-validation-protocol-artifact-manifest-v1"
)
EXPECTED_PROTOCOL_FREEZE_SCHEMA = "fresh-validation-protocol-freeze-v1"
THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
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


def _read_json(path: Path) -> dict[str, Any]:
    value, _ = read_json_mapping(path, name=str(path))
    return value


def _append_json_line(path: Path, value: Mapping[str, Any]) -> None:
    """Append and fsync one strict-JSON task-ledger event."""

    reject_symlink_components(path)
    ensure_real_directory(path.parent, create=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        encoded = (
            json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _verify_protocol_freeze(
    *,
    protocol_config_path: Path,
    protocol_freeze_directory: Path,
    expected_artifact_manifest_sha256: str,
) -> dict[str, Any]:
    if (
        len(expected_artifact_manifest_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in expected_artifact_manifest_sha256
        )
    ):
        raise ValueError("expected protocol artifact SHA-256 is invalid")
    directory = ensure_real_directory(
        protocol_freeze_directory,
        create=False,
    )
    manifest_path = directory / "artifact_manifest.json"
    observed_manifest_sha256 = file_sha256_safe(
        manifest_path,
        name="R061 artifact manifest",
    )
    if observed_manifest_sha256 != expected_artifact_manifest_sha256:
        raise RuntimeError("R061 artifact manifest authorization mismatch")
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema") != EXPECTED_PROTOCOL_ARTIFACT_SCHEMA
        or set(manifest) != {
            "schema",
            "files",
            "aggregate_sha256",
            "publication_rule",
        }
        or not isinstance(manifest["files"], list)
    ):
        raise RuntimeError("R061 artifact manifest schema mismatch")
    expected_payloads = {
        "protocol_frozen.json",
        "input_generator_audit.json",
        "model_contract_audit.json",
        "source_manifest.json",
        "summary.json",
    }
    if {str(record.get("path")) for record in manifest["files"]} != expected_payloads:
        raise RuntimeError("R061 artifact payload set mismatch")
    observed_records: list[dict[str, Any]] = []
    for record in manifest["files"]:
        if set(record) != {"path", "bytes", "sha256"}:
            raise RuntimeError("R061 artifact payload record keys mismatch")
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R061 artifact payload path escapes its root")
        payload_path = directory / relative
        if not payload_path.is_file() or payload_path.is_symlink():
            raise RuntimeError("R061 artifact payload is missing or unsafe")
        observed = {
            "path": relative.as_posix(),
            "bytes": payload_path.stat().st_size,
            "sha256": file_sha256_safe(
                payload_path,
                name="R061 artifact payload",
            ),
        }
        if observed != record:
            raise RuntimeError("R061 artifact payload digest mismatch")
        observed_records.append(observed)
    if canonical_sha256(observed_records) != manifest["aggregate_sha256"]:
        raise RuntimeError("R061 artifact aggregate digest mismatch")
    freeze_path = directory / "protocol_frozen.json"
    freeze = _read_json(freeze_path)
    if (
        freeze.get("schema") != EXPECTED_PROTOCOL_FREEZE_SCHEMA
        or freeze.get("status") != "R061_PROTOCOL_FROZEN"
        or freeze.get("fresh_ood_truth_accessed") is not False
        or freeze.get("state")
        != {
            "candidate_libraries_trained": False,
            "fresh_input_generators_frozen": True,
            "fresh_truth_materialized": False,
            "full_input_descriptors_materialized": False,
            "pretruth_diagnostics_frozen": False,
            "pretruth_frozen": False,
            "protocol_frozen": True,
        }
    ):
        raise RuntimeError("R061 protocol state is not the authorized boundary")
    protocol = load_fresh_validation_protocol(protocol_config_path)
    if (
        freeze["protocol"]["canonical_sha256"] != canonical_sha256(protocol)
        or freeze["protocol"]["file_sha256"]
        != file_sha256(protocol_config_path)
        or freeze["protocol"]["value"] != protocol
    ):
        raise RuntimeError("current protocol differs from R061 frozen bytes")
    input_audit = _read_json(directory / "input_generator_audit.json")
    model_audit = _read_json(directory / "model_contract_audit.json")
    if (
        input_audit != freeze.get("input_generator_audit")
        or model_audit != freeze.get("model_contract_audit")
    ):
        raise RuntimeError("R061 standalone audit differs from frozen payload")
    source_manifest = _read_json(directory / "source_manifest.json")
    if (
        set(source_manifest)
        != {
            "schema",
            "protocol_canonical_sha256",
            "files",
            "aggregate_sha256",
        }
        or source_manifest["schema"]
        != "fresh-validation-protocol-source-manifest-v1"
        or source_manifest["protocol_canonical_sha256"]
        != freeze["protocol"]["canonical_sha256"]
        or canonical_sha256(source_manifest["files"])
        != source_manifest["aggregate_sha256"]
        or canonical_sha256(source_manifest)
        != freeze.get("source_manifest_sha256")
    ):
        raise RuntimeError("R061 source manifest binding mismatch")
    repository_root = protocol_config_path.resolve(strict=True).parents[1]
    frozen_source_records: list[dict[str, Any]] = []
    for record in source_manifest["files"]:
        if set(record) != {
            "path",
            "bytes",
            "sha256",
            "device",
            "inode",
            "mtime_ns",
            "ctime_ns",
        }:
            raise RuntimeError("R061 source record keys mismatch")
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R061 source path escapes repository")
        frozen_source_records.append(record)
    current_frozen_sources = source_snapshot(
        tuple(repository_root / str(record["path"]) for record in frozen_source_records),
        repository_root=repository_root,
    )
    current_by_path = {
        record["path"]: record for record in current_frozen_sources["files"]
    }
    for record in frozen_source_records:
        current = current_by_path.get(record["path"])
        if current is None or {
            "path": current["path"],
            "bytes": current["bytes"],
            "sha256": current["sha256"],
        } != {
            "path": record["path"],
            "bytes": record["bytes"],
            "sha256": record["sha256"],
        }:
            raise RuntimeError(
                f"R061 frozen source differs from current bytes: {record['path']}"
            )
    summary = _read_json(directory / "summary.json")
    if (
        summary.get("status") != "R061_PROTOCOL_FROZEN"
        or summary.get("fresh_ood_truth_accessed") is not False
        or summary.get("protocol_sha256")
        != freeze["protocol"]["canonical_sha256"]
        or summary.get("source_manifest_sha256")
        != freeze["source_manifest_sha256"]
    ):
        raise RuntimeError("R061 summary binding mismatch")
    return {
        "directory": str(directory),
        "artifact_manifest_path": str(manifest_path),
        "artifact_manifest_sha256": observed_manifest_sha256,
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "protocol_frozen_path": str(freeze_path),
        "protocol_frozen_sha256": file_sha256_safe(
            freeze_path,
            name="R061 protocol freeze",
        ),
        "protocol_canonical_sha256": freeze["protocol"][
            "canonical_sha256"
        ],
        "protocol_file_sha256": freeze["protocol"]["file_sha256"],
        "frozen_git": freeze["git"],
        "input_generator_audit": freeze["input_generator_audit"],
        "model_contract_audit": freeze["model_contract_audit"],
        "source_manifest": source_manifest,
        "current_frozen_source_snapshot": current_frozen_sources,
    }


def _source_paths(repository_root: Path) -> tuple[Path, ...]:
    relative = (
        "configs/fresh_validation_protocol.yaml",
        "configs/burgers_fresh_validation_data.yaml",
        "configs/reaction_diffusion_fresh_validation_data.yaml",
        "src/opproprank/burgers.py",
        "src/opproprank/data.py",
        "src/opproprank/training.py",
        "src/opproprank/reaction_diffusion.py",
        "src/opproprank/reaction_diffusion_data.py",
        "src/opproprank/reaction_diffusion_training.py",
        "src/opproprank/models.py",
        "src/opproprank/stationary_models.py",
        "src/opproprank/fresh_protocol.py",
        "src/opproprank/fresh_candidates.py",
        "src/opproprank/fresh_candidate_pipeline.py",
        "src/opproprank/secure_artifacts.py",
        "src/opproprank/library.py",
        "scripts/build_fresh_candidate_libraries.py",
    )
    return tuple(repository_root / value for value in relative)


def _validate_execution_contract(
    *,
    protocol: Mapping[str, Any],
    artifacts_root: Path,
    data_workers: int,
) -> dict[str, Any]:
    execution = protocol["execution"]
    expected_workers = int(execution["cpu_workers"])
    expected_threads = int(execution["worker_thread_limit"])
    if data_workers != expected_workers:
        raise RuntimeError(
            f"formal R062 requires exactly {expected_workers} data workers"
        )
    observed_threads = {
        key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS
    }
    expected_thread_text = str(expected_threads)
    if any(value != expected_thread_text for value in observed_threads.values()):
        raise RuntimeError(
            "formal R062 thread environment does not match frozen contract"
        )
    start_method = multiprocessing.get_context("spawn").get_start_method()
    if start_method != execution["multiprocessing_start_method"]:
        raise RuntimeError("multiprocessing start method differs from protocol")
    expected_root = Path(str(execution["artifacts_root"])).resolve()
    observed_root = artifacts_root.resolve()
    if observed_root != expected_root:
        raise RuntimeError("formal R062 artifacts root differs from protocol")
    if execution["require_cuda_for_training"] is not True:
        raise RuntimeError("formal R062 protocol must require CUDA")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("formal R062 training requires an available CUDA device")
    return {
        "data_workers": data_workers,
        "worker_thread_limit": expected_threads,
        "thread_environment": observed_threads,
        "multiprocessing_start_method": start_method,
        "artifacts_root": str(observed_root),
        "cuda_required": True,
        "cuda_available": True,
    }


def _cache_generation_authorization(
    *,
    frozen: Mapping[str, Any],
    git: Mapping[str, Any],
    source_snapshot_value: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "fresh-validation-supervised-cache-authorization-v1",
        "r061_protocol_artifact_manifest_sha256": frozen[
            "artifact_manifest_sha256"
        ],
        "protocol_canonical_sha256": frozen["protocol_canonical_sha256"],
        "git_commit": git["commit"],
        "r062_source_snapshot_aggregate_sha256": source_snapshot_value[
            "aggregate_sha256"
        ],
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
            "thread_environment": {
                key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS
            },
            "multiprocessing_start_method": "spawn",
        },
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }


def _capacity_audit(
    protocol: Mapping[str, Any],
    frozen: Mapping[str, Any],
) -> dict[str, Any]:
    capacities: dict[str, dict[str, dict[str, int]]] = {}
    gaps: dict[str, float] = {}
    for pde in ("burgers", "reaction_diffusion"):
        capacities[pde] = {}
        for architecture in ("fno", "cno"):
            capacities[pde][architecture] = trainable_parameter_capacity(
                build_fresh_model(
                    protocol,
                    pde=pde,
                    architecture=architecture,
                )
            )
        fno = capacities[pde]["fno"]["real_scalar_dof"]
        cno = capacities[pde]["cno"]["real_scalar_dof"]
        gaps[pde] = abs(fno - cno) / fno
    frozen_capacity = frozen["model_contract_audit"]["capacities"]
    if capacities != frozen_capacity:
        raise RuntimeError("R062 model capacities differ from R061 audit")
    maximum = float(
        protocol["candidates"]["capacity_matching"][
            "maximum_relative_gap"
        ]
    )
    if any(value > maximum for value in gaps.values()):
        raise RuntimeError("cross-architecture capacity gap exceeds protocol")
    return {
        "metric": "real_scalar_dof",
        "maximum_relative_gap": maximum,
        "capacities": capacities,
        "relative_gaps": gaps,
    }


def _replay_r061_audits(
    *,
    protocol: Mapping[str, Any],
    frozen: Mapping[str, Any],
    repository_root: Path,
) -> dict[str, Any]:
    """Recompute both R061 audits from current authenticated source bytes."""

    input_audit = audit_fresh_input_generators(
        protocol,
        repository_root=repository_root,
    )
    model_audit = audit_model_contracts(protocol)
    if input_audit != frozen["input_generator_audit"]:
        raise RuntimeError("current input-generator audit differs from R061")
    if model_audit != frozen["model_contract_audit"]:
        raise RuntimeError("current model-contract audit differs from R061")
    return {
        "input_generator_audit_sha256": canonical_sha256(input_audit),
        "model_contract_audit_sha256": canonical_sha256(model_audit),
        "both_exactly_replayed": True,
    }


def _burgers_cache_source_paths(repository_root: Path) -> tuple[Path, ...]:
    return tuple(
        repository_root / value
        for value in (
            "src/opproprank/burgers.py",
            "src/opproprank/data.py",
            "src/opproprank/training.py",
            "src/opproprank/secure_artifacts.py",
        )
    )


def _reaction_cache_source_paths(repository_root: Path) -> tuple[Path, ...]:
    return tuple(
        repository_root / value
        for value in (
            "src/opproprank/reaction_diffusion.py",
            "src/opproprank/reaction_diffusion_data.py",
            "src/opproprank/reaction_diffusion_training.py",
            "src/opproprank/secure_artifacts.py",
        )
    )


def _verify_supervised_data(
    records: Mapping[str, Any],
    *,
    cache_root: Path,
    protocol: Mapping[str, Any],
    generation_authorization: Mapping[str, Any],
) -> None:
    if (
        set(records) != {
            "workers",
            "protocol_loader_materializes_all_descriptors",
            "fresh_ood_inputs_used_for_training",
            "fresh_ood_truth_accessed",
            "pdes",
        }
        or records["workers"] != int(protocol["execution"]["cpu_workers"])
        or records["protocol_loader_materializes_all_descriptors"] is not True
        or records["fresh_ood_inputs_used_for_training"] is not False
        or records["fresh_ood_truth_accessed"] is not False
        or set(records["pdes"]) != {"burgers", "reaction_diffusion"}
    ):
        raise RuntimeError("supervised-data manifest contract mismatch")
    safe_root = ensure_real_directory(cache_root, create=False)
    expected_counts = {
        "train": int(protocol["candidates"]["train_sample_count"]),
        "id_validation": int(
            protocol["candidates"]["id_validation_sample_count"]
        ),
    }
    all_ids: dict[str, dict[str, set[str]]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        pde_records = records["pdes"][pde]
        if set(pde_records) != set(expected_counts):
            raise RuntimeError("supervised-data split set mismatch")
        all_ids[pde] = {}
        for split, expected_count in expected_counts.items():
            record = pde_records[split]
            if (
                record.get("count") != expected_count
                or record.get("generation_authorization")
                != dict(generation_authorization)
                or not isinstance(record.get("sample_ids"), list)
                or len(record["sample_ids"]) != expected_count
                or len(set(record["sample_ids"])) != expected_count
            ):
                raise RuntimeError("supervised-data record identity mismatch")
            all_ids[pde][split] = set(record["sample_ids"])
            for path_key, sha_key in (
                ("cache_path", "cache_sha256"),
                ("metadata_path", "metadata_sha256"),
                ("completion_path", "completion_sha256"),
            ):
                path = Path(str(record[path_key]))
                reject_symlink_components(path)
                try:
                    path.resolve(strict=True).relative_to(safe_root)
                except ValueError as error:
                    raise RuntimeError(
                        "supervised cache path escapes cache root"
                    ) from error
                if file_sha256_safe(path, name=path_key) != record[sha_key]:
                    raise RuntimeError(
                        f"supervised cache digest mismatch: {path_key}"
                    )
        if all_ids[pde]["train"] & all_ids[pde]["id_validation"]:
            raise RuntimeError("train and ID sample IDs overlap")


def _materialize_supervised_data(
    *,
    repository_root: Path,
    protocol: Mapping[str, Any],
    cache_root: Path,
    workers: int,
    generation_authorization: Mapping[str, Any],
) -> dict[str, Any]:
    cache_root = ensure_real_directory(cache_root, create=True)
    burgers_grid = PeriodicFourierGrid(
        num_points=int(protocol["grids"]["burgers"]["native_inference"]),
        physical_length=float(
            protocol["grids"]["burgers"]["physical_length"]
        ),
    )
    burgers_time = TimeGrid.uniform(
        physical_start_time=float(
            protocol["grids"]["burgers"]["physical_start_time"]
        ),
        physical_final_time=float(
            protocol["grids"]["burgers"]["physical_final_time"]
        ),
        num_physical_steps=int(
            protocol["grids"]["burgers"]["physical_output_steps"]
        ),
    )
    burgers_config = repository_root / protocol["inputs"]["burgers"][
        "config_path"
    ]
    burgers_solver = protocol["solvers"]["burgers_oracle"]
    rd_grid = DirichletGrid2D(
        interior_points=int(
            protocol["grids"]["reaction_diffusion"]["native_interior"]
        ),
        physical_length=float(
            protocol["grids"]["reaction_diffusion"]["physical_length"]
        ),
    )
    rd_config = repository_root / protocol["inputs"]["reaction_diffusion"][
        "config_path"
    ]
    rd_solver = protocol["solvers"]["reaction_diffusion_oracle"]
    counts = {
        "train": int(protocol["candidates"]["train_sample_count"]),
        "id_validation": int(
            protocol["candidates"]["id_validation_sample_count"]
        ),
    }
    records: dict[str, Any] = {
        "workers": workers,
        "protocol_loader_materializes_all_descriptors": True,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
        "pdes": {},
    }
    for pde in ("burgers", "reaction_diffusion"):
        records["pdes"][pde] = {}
        for split, count in counts.items():
            if pde == "burgers":
                arrays = materialize_burgers_truth_cache(
                    protocol_config_path=burgers_config,
                    split=split,
                    count=count,
                    grid=burgers_grid,
                    time_grid=burgers_time,
                    cache_directory=cache_root / "burgers",
                    max_internal_physical_step=float(
                        burgers_solver["maximum_internal_step"]
                    ),
                    cfl_safety=float(burgers_solver["cfl_safety"]),
                    code_paths=_burgers_cache_source_paths(repository_root),
                    workers=workers,
                    generation_authorization=generation_authorization,
                )
                input_set_sha256 = arrays.metadata["input_set_sha256"]
            else:
                arrays = materialize_reaction_diffusion_truth_cache(
                    protocol_config_path=rd_config,
                    split=split,
                    count=count,
                    grid=rd_grid,
                    cache_directory=cache_root / "reaction_diffusion",
                    solver_contract=rd_solver,
                    code_paths=_reaction_cache_source_paths(repository_root),
                    workers=workers,
                    generation_authorization=generation_authorization,
                )
                input_set_sha256 = arrays.metadata["identity"][
                    "input_set_sha256"
                ]
            records["pdes"][pde][split] = {
                "count": count,
                "cache_path": str(arrays.cache_path.resolve()),
                "cache_sha256": file_sha256(arrays.cache_path),
                "metadata_path": str(
                    arrays.cache_path.with_suffix(".json").resolve()
                ),
                "metadata_sha256": file_sha256(
                    arrays.cache_path.with_suffix(".json")
                ),
                "completion_path": str(
                    cache_completion_path(arrays.cache_path).resolve()
                ),
                "completion_sha256": file_sha256(
                    cache_completion_path(arrays.cache_path)
                ),
                "cache_hit": arrays.cache_hit,
                "input_set_sha256": input_set_sha256,
                "sample_ids": list(arrays.sample_ids),
                "generation_authorization": dict(generation_authorization),
                "generation_execution": arrays.metadata[
                    "generation_execution"
                ],
            }
    return records


def _load_cell_datasets(request: Mapping[str, Any]) -> tuple[Any, Any]:
    repository_root = Path(request["repository_root"])
    protocol = load_fresh_validation_protocol(Path(request["protocol_path"]))
    pde = str(request["pde"])
    generation_authorization = request["cache_generation_authorization"]
    expected_cache_records = request["supervised_data"]["pdes"][pde]
    workers = 1
    if pde == "burgers":
        grid = PeriodicFourierGrid(
            num_points=int(protocol["grids"]["burgers"]["native_inference"]),
            physical_length=float(
                protocol["grids"]["burgers"]["physical_length"]
            ),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(
                protocol["grids"]["burgers"]["physical_start_time"]
            ),
            physical_final_time=float(
                protocol["grids"]["burgers"]["physical_final_time"]
            ),
            num_physical_steps=int(
                protocol["grids"]["burgers"]["physical_output_steps"]
            ),
        )
        solver = protocol["solvers"]["burgers_oracle"]
        config = repository_root / protocol["inputs"]["burgers"][
            "config_path"
        ]
        common = {
            "protocol_config_path": config,
            "grid": grid,
            "time_grid": time_grid,
            "cache_directory": Path(request["cache_root"]) / "burgers",
            "max_internal_physical_step": float(
                solver["maximum_internal_step"]
            ),
            "cfl_safety": float(solver["cfl_safety"]),
            "code_paths": _burgers_cache_source_paths(repository_root),
            "workers": workers,
            "generation_authorization": generation_authorization,
        }
        train_arrays = materialize_burgers_truth_cache(
            split="train",
            count=int(protocol["candidates"]["train_sample_count"]),
            **common,
        )
        id_arrays = materialize_burgers_truth_cache(
            split="id_validation",
            count=int(
                protocol["candidates"]["id_validation_sample_count"]
            ),
            **common,
        )
        loaded = {"train": train_arrays, "id_validation": id_arrays}
        for split, arrays in loaded.items():
            expected = expected_cache_records[split]
            if (
                list(arrays.sample_ids) != expected["sample_ids"]
                or arrays.metadata["input_set_sha256"]
                != expected["input_set_sha256"]
                or file_sha256_safe(arrays.cache_path, name="training cache")
                != expected["cache_sha256"]
                or file_sha256_safe(
                    arrays.cache_path.with_suffix(".json"),
                    name="training cache metadata",
                )
                != expected["metadata_sha256"]
                or file_sha256_safe(
                    cache_completion_path(arrays.cache_path),
                    name="training cache completion",
                )
                != expected["completion_sha256"]
            ):
                raise RuntimeError("Burgers worker cache evidence mismatch")
        return (
            BurgersTrajectoryDataset(
                train_arrays,
                grid=grid,
                time_grid=time_grid,
            ),
            BurgersTrajectoryDataset(
                id_arrays,
                grid=grid,
                time_grid=time_grid,
            ),
        )
    grid = DirichletGrid2D(
        interior_points=int(
            protocol["grids"]["reaction_diffusion"]["native_interior"]
        ),
        physical_length=float(
            protocol["grids"]["reaction_diffusion"]["physical_length"]
        ),
    )
    config = repository_root / protocol["inputs"]["reaction_diffusion"][
        "config_path"
    ]
    common = {
        "protocol_config_path": config,
        "grid": grid,
        "cache_directory": Path(request["cache_root"]) / "reaction_diffusion",
        "solver_contract": protocol["solvers"][
            "reaction_diffusion_oracle"
        ],
        "code_paths": _reaction_cache_source_paths(repository_root),
        "workers": workers,
        "generation_authorization": generation_authorization,
    }
    train_arrays = materialize_reaction_diffusion_truth_cache(
        split="train",
        count=int(protocol["candidates"]["train_sample_count"]),
        **common,
    )
    id_arrays = materialize_reaction_diffusion_truth_cache(
        split="id_validation",
        count=int(protocol["candidates"]["id_validation_sample_count"]),
        **common,
    )
    loaded = {"train": train_arrays, "id_validation": id_arrays}
    for split, arrays in loaded.items():
        expected = expected_cache_records[split]
        if (
            list(arrays.sample_ids) != expected["sample_ids"]
            or arrays.metadata["identity"]["input_set_sha256"]
            != expected["input_set_sha256"]
            or file_sha256_safe(arrays.cache_path, name="training cache")
            != expected["cache_sha256"]
            or file_sha256_safe(
                arrays.cache_path.with_suffix(".json"),
                name="training cache metadata",
            )
            != expected["metadata_sha256"]
            or file_sha256_safe(
                cache_completion_path(arrays.cache_path),
                name="training cache completion",
            )
            != expected["completion_sha256"]
        ):
            raise RuntimeError(
                "reaction-diffusion worker cache evidence mismatch"
            )
    return (
        ReactionDiffusionDataset(train_arrays, grid=grid),
        ReactionDiffusionDataset(id_arrays, grid=grid),
    )


def _train_cell_worker(request: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    train_dataset, id_dataset = _load_cell_datasets(request)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal R062 training requires CUDA")
    manifest_path = train_fresh_candidate_cell(
        protocol_config_path=Path(request["protocol_path"]),
        train_dataset=train_dataset,
        id_dataset=id_dataset,
        pde=str(request["pde"]),
        architecture=str(request["architecture"]),
        ensemble=str(request["ensemble"]),
        device=device,
        artifact_directory=Path(request["artifact_directory"]),
        provenance=request["provenance"],
    )
    return {
        "cell_id": request["cell_id"],
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _execute_cell_requests(
    *,
    requests: list[dict[str, Any]],
    parallel_cells: int,
    task_ledger_path: Path,
    worker: Callable[[Mapping[str, Any]], dict[str, Any]] = _train_cell_worker,
) -> dict[str, dict[str, Any]]:
    """Execute cells and terminalize every submitted task in the ledger."""

    cell_results: dict[str, dict[str, Any]] = {}
    for request in requests:
        _append_json_line(
            task_ledger_path,
            {
                "event": "submitted",
                "cell_id": request["cell_id"],
                "utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    if parallel_cells == 1:
        for request_index, request in enumerate(requests):
            try:
                result = worker(request)
            except BaseException as error:
                _append_json_line(
                    task_ledger_path,
                    {
                        "event": "failed",
                        "cell_id": request["cell_id"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "diagnostics": getattr(error, "diagnostics", {}),
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                for remaining in requests[request_index + 1 :]:
                    _append_json_line(
                        task_ledger_path,
                        {
                            "event": "cancelled",
                            "cell_id": remaining["cell_id"],
                            "reason": "not_started_after_serial_failure",
                            "utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                raise
            cell_results[str(result["cell_id"])] = result
            _append_json_line(
                task_ledger_path,
                {
                    "event": "completed",
                    "cell_id": result["cell_id"],
                    "manifest_sha256": result["manifest_sha256"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
            )
        return cell_results
    first_error: BaseException | None = None
    terminal_cells: set[str] = set()
    with ProcessPoolExecutor(
        max_workers=parallel_cells,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {
            executor.submit(worker, request): request for request in requests
        }
        for future in as_completed(futures):
            request = futures[future]
            cell_id = str(request["cell_id"])
            try:
                result = future.result()
            except CancelledError:
                terminal_cells.add(cell_id)
                _append_json_line(
                    task_ledger_path,
                    {
                        "event": "cancelled",
                        "cell_id": cell_id,
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
            except BaseException as error:
                terminal_cells.add(cell_id)
                _append_json_line(
                    task_ledger_path,
                    {
                        "event": "failed",
                        "cell_id": cell_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "diagnostics": getattr(error, "diagnostics", {}),
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                if first_error is None:
                    first_error = error
                    for other in futures:
                        if other is not future:
                            other.cancel()
            else:
                terminal_cells.add(cell_id)
                cell_results[str(result["cell_id"])] = result
                _append_json_line(
                    task_ledger_path,
                    {
                        "event": "completed",
                        "cell_id": result["cell_id"],
                        "manifest_sha256": result["manifest_sha256"],
                        "elapsed_seconds": result["elapsed_seconds"],
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
    for future, request in futures.items():
        cell_id = str(request["cell_id"])
        if cell_id in terminal_cells:
            continue
        if future.cancelled():
            event: dict[str, Any] = {
                "event": "cancelled",
                "cell_id": cell_id,
            }
        else:
            try:
                result = future.result()
            except BaseException as error:
                event = {
                    "event": "failed",
                    "cell_id": cell_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "diagnostics": getattr(error, "diagnostics", {}),
                }
                if first_error is None:
                    first_error = error
            else:
                cell_results[str(result["cell_id"])] = result
                event = {
                    "event": "completed",
                    "cell_id": result["cell_id"],
                    "manifest_sha256": result["manifest_sha256"],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
        event["utc"] = datetime.now(timezone.utc).isoformat()
        _append_json_line(task_ledger_path, event)
    if first_error is not None:
        raise first_error
    return cell_results


def _contained_regular_file(path: Path, *, root: Path, name: str) -> Path:
    reject_symlink_components(path)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root.resolve(strict=True))
    except ValueError as error:
        raise RuntimeError(f"{name} escapes its authorized root") from error
    if not resolved.is_file():
        raise RuntimeError(f"{name} is not a regular file")
    return resolved


def _validate_candidate_libraries(
    *,
    protocol: Mapping[str, Any],
    artifact_directory: Path,
    ordered_results: list[dict[str, Any]],
    base_provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Replay all 8 cells, 32 runs, and 64 immutable checkpoints."""

    expected_cells = list(protocol["candidates"]["cells"])
    if len(expected_cells) != 8 or len(ordered_results) != 8:
        raise RuntimeError("candidate aggregate must contain exactly eight cells")
    expected_manifest_keys = {
        "schema",
        "status",
        "cell_id",
        "pde",
        "architecture",
        "ensemble",
        "candidate_count",
        "candidate_axis_order",
        "seeds",
        "checkpoint_epochs",
        "model_config",
        "training_config",
        "parameter_capacity",
        "train_sample_count",
        "id_validation_sample_count",
        "output_shape",
        "eligibility_contract",
        "candidates",
        "training_runs",
        "provenance",
        "fresh_ood_inputs_used_for_training",
        "fresh_ood_truth_accessed",
    }
    manifests: list[dict[str, Any]] = []
    seen_candidates: set[str] = set()
    total_runs = 0
    total_candidates = 0
    cells_root = (artifact_directory / "cells").resolve(strict=True)
    for expected_cell, result in zip(expected_cells, ordered_results, strict=True):
        pde = str(expected_cell["pde"])
        architecture = str(expected_cell["architecture"])
        ensemble = str(expected_cell["ensemble"])
        training_config = FreshTrainingConfig.from_protocol(
            protocol,
            pde=pde,
            architecture=architecture,
        ).to_dict()
        checkpoint_epochs = list(training_config["checkpoint_epochs"])
        cell_id = f"{pde}:{architecture}:{ensemble}"
        if (
            set(result)
            != {
                "cell_id",
                "manifest_path",
                "manifest_sha256",
                "elapsed_seconds",
            }
            or result["cell_id"] != cell_id
            or not np.isfinite(result["elapsed_seconds"])
            or result["elapsed_seconds"] < 0.0
        ):
            raise RuntimeError(f"cell result contract mismatch: {cell_id}")
        cell_root = (
            cells_root / f"{pde}_{architecture}_{ensemble}"
        ).resolve(strict=True)
        manifest_path = _contained_regular_file(
            Path(result["manifest_path"]),
            root=cell_root,
            name="cell manifest",
        )
        if (
            manifest_path != cell_root / "candidate_library_manifest.json"
            or file_sha256_safe(manifest_path, name="cell manifest")
            != result["manifest_sha256"]
        ):
            raise RuntimeError(f"cell manifest digest mismatch: {cell_id}")
        manifest = _read_json(manifest_path)
        expected_provenance = {**dict(base_provenance), "cell_id": cell_id}
        seeds = [int(value) for value in expected_cell["seeds"]]
        if (
            set(manifest) != expected_manifest_keys
            or manifest["schema"] != CANDIDATE_LIBRARY_SCHEMA
            or manifest["status"] != "frozen"
            or manifest["cell_id"] != cell_id
            or manifest["pde"] != pde
            or manifest["architecture"] != architecture
            or manifest["ensemble"] != ensemble
            or manifest["candidate_count"] != 8
            or manifest["seeds"] != seeds
            or manifest["checkpoint_epochs"] != checkpoint_epochs
            or manifest["training_config"] != training_config
            or manifest["train_sample_count"]
            != int(protocol["candidates"]["train_sample_count"])
            or manifest["id_validation_sample_count"]
            != int(protocol["candidates"]["id_validation_sample_count"])
            or manifest["provenance"] != expected_provenance
            or manifest["fresh_ood_inputs_used_for_training"] is not False
            or manifest["fresh_ood_truth_accessed"] is not False
            or len(manifest["training_runs"]) != 4
            or len(manifest["candidates"]) != 8
        ):
            raise RuntimeError(f"cell manifest contract mismatch: {cell_id}")
        expected_capacity = trainable_parameter_capacity(
            build_fresh_model(protocol, pde=pde, architecture=architecture)
        )
        if manifest["parameter_capacity"] != expected_capacity:
            raise RuntimeError(f"cell capacity mismatch: {cell_id}")
        run_provenances: dict[int, dict[str, Any]] = {}
        metric_checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
        for run_index, (seed, run) in enumerate(
            zip(seeds, manifest["training_runs"], strict=True)
        ):
            required_run_keys = {
                "training_run_index",
                "seed",
                "artifact_directory",
                "metrics_path",
                "metrics_sha256",
                "checkpoint_count",
                "all_checkpoints_eligible",
                "training_wall_seconds",
                "peak_cuda_memory_bytes",
                "parameter_capacity",
                "provenance",
            }
            expected_run_provenance = {
                **expected_provenance,
                "candidate_library_schema": CANDIDATE_LIBRARY_SCHEMA,
                "pde": pde,
                "architecture": architecture,
                "ensemble": ensemble,
                "training_run_index": run_index,
                "library_seed_order": seeds,
                "candidate_checkpoint_epochs": checkpoint_epochs,
                "fresh_ood_inputs_used_for_training": False,
                "fresh_ood_truth_accessed": False,
            }
            if (
                set(run) != required_run_keys
                or run["training_run_index"] != run_index
                or run["seed"] != seed
                or run["checkpoint_count"] != 2
                or run["all_checkpoints_eligible"] is not True
                or run["parameter_capacity"] != expected_capacity
                or run["provenance"] != expected_run_provenance
            ):
                raise RuntimeError(f"training-run contract mismatch: {cell_id}")
            run_root = Path(run["artifact_directory"]).resolve(strict=True)
            try:
                run_root.relative_to(cell_root / "runs")
            except ValueError as error:
                raise RuntimeError("training-run directory escapes cell") from error
            metrics_path = _contained_regular_file(
                Path(run["metrics_path"]),
                root=run_root,
                name="training metrics",
            )
            if (
                metrics_path != run_root / "metrics.json"
                or file_sha256_safe(metrics_path, name="training metrics")
                != run["metrics_sha256"]
            ):
                raise RuntimeError("training metrics digest mismatch")
            metrics = _read_json(metrics_path)
            if (
                metrics.get("schema") != "fresh-validation-training-run-v1"
                or metrics.get("status") != "completed"
                or metrics.get("pde") != pde
                or metrics.get("architecture") != architecture
                or metrics.get("ensemble") != ensemble
                or metrics.get("seed") != seed
                or metrics.get("checkpoint_count") != 2
                or metrics.get("all_checkpoints_eligible") is not True
                or metrics.get("provenance") != expected_run_provenance
                or [
                    value.get("epoch")
                    for value in metrics.get("checkpoints", [])
                ]
                != checkpoint_epochs
            ):
                raise RuntimeError("training metrics contract mismatch")
            for checkpoint in metrics["checkpoints"]:
                checkpoint_path = _contained_regular_file(
                    Path(checkpoint["path"]),
                    root=run_root / "checkpoints",
                    name="metrics checkpoint",
                )
                if (
                    file_sha256_safe(
                        checkpoint_path,
                        name="metrics checkpoint",
                    )
                    != checkpoint["sha256"]
                    or checkpoint["id_eligibility"].get("eligible") is not True
                ):
                    raise RuntimeError("metrics checkpoint digest mismatch")
                metric_checkpoints[(seed, int(checkpoint["epoch"]))] = checkpoint
            run_provenances[seed] = expected_run_provenance
            total_runs += 1
        expected_pairs = [
            (seed, epoch) for seed in seeds for epoch in checkpoint_epochs
        ]
        observed_pairs: list[tuple[int, int]] = []
        for candidate in manifest["candidates"]:
            required_candidate_keys = {
                "candidate_id",
                "training_run_index",
                "seed",
                "epoch",
                "checkpoint_path",
                "checkpoint_sha256",
                "checkpoint_provenance_sha256",
                "id_validation",
                "id_eligibility",
            }
            seed = int(candidate.get("seed", -1))
            epoch = int(candidate.get("epoch", -1))
            expected_id = (
                f"{pde}-{architecture}-{ensemble}-seed-{seed}-"
                f"epoch-{epoch:04d}"
            )
            if (
                set(candidate) != required_candidate_keys
                or (seed, epoch) not in expected_pairs
                or candidate["candidate_id"] != expected_id
                or candidate["training_run_index"] != seeds.index(seed)
                or candidate["id_eligibility"].get("eligible") is not True
                or candidate["checkpoint_provenance_sha256"]
                != canonical_sha256(run_provenances[seed])
                or expected_id in seen_candidates
            ):
                raise RuntimeError(f"candidate contract mismatch: {cell_id}")
            metric_checkpoint = metric_checkpoints.get((seed, epoch))
            if (
                metric_checkpoint is None
                or metric_checkpoint["path"] != candidate["checkpoint_path"]
                or metric_checkpoint["sha256"]
                != candidate["checkpoint_sha256"]
                or metric_checkpoint["id_validation"]
                != candidate["id_validation"]
                or metric_checkpoint["id_eligibility"]
                != candidate["id_eligibility"]
            ):
                raise RuntimeError("candidate differs from run metrics")
            run_root = (
                cell_root / "runs" / f"seed_{seed}"
            ).resolve(strict=True)
            checkpoint_path = _contained_regular_file(
                Path(candidate["checkpoint_path"]),
                root=run_root / "checkpoints",
                name="candidate checkpoint",
            )
            model, payload = load_fresh_checkpoint(
                checkpoint_path,
                expected_sha256=candidate["checkpoint_sha256"],
                expected_pde=pde,
                expected_architecture=architecture,
                expected_ensemble=ensemble,
            )
            if (
                payload["seed"] != seed
                or payload["epoch"] != epoch
                or payload["provenance"] != run_provenances[seed]
                or payload["id_validation"] != candidate["id_validation"]
                or payload["id_eligibility"] != candidate["id_eligibility"]
                or trainable_parameter_capacity(model) != expected_capacity
            ):
                raise RuntimeError("candidate checkpoint replay mismatch")
            seen_candidates.add(expected_id)
            observed_pairs.append((seed, epoch))
            total_candidates += 1
        if observed_pairs != expected_pairs:
            raise RuntimeError(f"candidate axis order mismatch: {cell_id}")
        manifests.append(manifest)
    if total_runs != 32 or total_candidates != 64 or len(seen_candidates) != 64:
        raise RuntimeError("aggregate is not exactly 32 runs / 64 checkpoints")
    return manifests


def _artifact_manifest(artifact_directory: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(artifact_directory.rglob("*")):
        if path == artifact_directory / "artifact_manifest.json":
            continue
        if path.is_symlink():
            raise RuntimeError("R062 artifacts must not contain symlinks")
        if not path.is_file():
            continue
        relative = path.relative_to(artifact_directory).as_posix()
        payload = read_regular_file_bytes(
            path,
            name="R062 artifact payload",
        )
        files.append(
            {
                "path": relative,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {
        "schema": R062_ARTIFACT_MANIFEST_SCHEMA,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": (
            "artifact_manifest.json is published last after all eight "
            "candidate-library manifests validate"
        ),
    }


def _environment_record() -> dict[str, Any]:
    try:
        nvidia_smi = subprocess.run(
            ["nvidia-smi"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        nvidia_smi = f"unavailable: {type(error).__name__}: {error}"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "thread_environment": {
            key: os.environ.get(key)
            for key in THREAD_ENVIRONMENT_KEYS
        },
        "nvidia_smi": nvidia_smi,
    }


def _revalidate_formal_inputs(
    *,
    repository_root: Path,
    protocol_config_path: Path,
    protocol_freeze_directory: Path,
    expected_protocol_artifact_manifest_sha256: str,
    initial_git: Mapping[str, Any],
    initial_source_snapshot: Mapping[str, Any],
    initial_frozen: Mapping[str, Any],
) -> None:
    current_git = _git_state(repository_root)
    if current_git != dict(initial_git) or current_git["dirty"]:
        raise RuntimeError("git state changed during formal R062")
    current_frozen = _verify_protocol_freeze(
        protocol_config_path=protocol_config_path,
        protocol_freeze_directory=protocol_freeze_directory,
        expected_artifact_manifest_sha256=(
            expected_protocol_artifact_manifest_sha256
        ),
    )
    for key in (
        "artifact_manifest_sha256",
        "artifact_aggregate_sha256",
        "protocol_canonical_sha256",
        "protocol_file_sha256",
        "source_manifest",
        "current_frozen_source_snapshot",
        "input_generator_audit",
        "model_contract_audit",
    ):
        if current_frozen[key] != initial_frozen[key]:
            raise RuntimeError(f"R061 authorization changed during R062: {key}")
    current_sources = source_snapshot(
        _source_paths(repository_root),
        repository_root=repository_root,
    )
    if current_sources != dict(initial_source_snapshot):
        raise RuntimeError("R062 source changed during formal execution")
    protocol = load_fresh_validation_protocol(protocol_config_path)
    _replay_r061_audits(
        protocol=protocol,
        frozen=current_frozen,
        repository_root=repository_root,
    )


def run_fresh_candidate_pipeline(
    *,
    repository_root: Path,
    protocol_config_path: Path,
    protocol_freeze_directory: Path,
    expected_protocol_artifact_manifest_sha256: str,
    artifacts_root: Path,
    cache_root: Path,
    data_workers: int,
    parallel_cells: int,
) -> dict[str, Any]:
    """Execute formal R062 from a clean repository state."""

    repository_root = repository_root.resolve(strict=True)
    protocol_config_path = protocol_config_path.resolve(strict=True)
    if type(data_workers) is not int or data_workers < 1:
        raise ValueError("data_workers must be a positive integer")
    if type(parallel_cells) is not int or not 1 <= parallel_cells <= 4:
        raise ValueError("parallel_cells must lie between one and four")
    git = _git_state(repository_root)
    if git["dirty"]:
        raise RuntimeError("formal R062 requires a clean worktree")
    frozen = _verify_protocol_freeze(
        protocol_config_path=protocol_config_path,
        protocol_freeze_directory=protocol_freeze_directory,
        expected_artifact_manifest_sha256=(
            expected_protocol_artifact_manifest_sha256
        ),
    )
    protocol = load_fresh_validation_protocol(protocol_config_path)
    execution_contract = _validate_execution_contract(
        protocol=protocol,
        artifacts_root=artifacts_root,
        data_workers=data_workers,
    )
    r061_audit_replay = _replay_r061_audits(
        protocol=protocol,
        frozen=frozen,
        repository_root=repository_root,
    )
    capacity = _capacity_audit(protocol, frozen)
    r062_source_snapshot = source_snapshot(
        _source_paths(repository_root),
        repository_root=repository_root,
    )
    source_sha256, source_files = source_bundle_sha256(
        _source_paths(repository_root)
    )
    artifacts_root = ensure_real_directory(artifacts_root, create=True)
    cache_root = ensure_real_directory(cache_root, create=True)
    cache_authorization = _cache_generation_authorization(
        frozen=frozen,
        git=git,
        source_snapshot_value=r062_source_snapshot,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_directory = artifacts_root / (
        f"r062_candidates_{timestamp}_{git['short_commit']}_"
        f"{source_sha256[:12]}"
    )
    artifact_directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    stage = "initialization"
    task_ledger_path: Path | None = None
    try:
        resolved = {
            "schema": "fresh-validation-candidate-production-resolved-v1",
            "status": "running",
            "artifact_directory": str(artifact_directory.resolve()),
            "protocol": frozen,
            "git": git,
            "source_bundle_sha256": source_sha256,
            "source_sha256": source_files,
            "source_snapshot": r062_source_snapshot,
            "capacity_audit": capacity,
            "r061_audit_replay": r061_audit_replay,
            "execution": {
                **execution_contract,
                "parallel_cells": parallel_cells,
                "cache_root": str(cache_root.resolve()),
            },
            "cache_generation_authorization": cache_authorization,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        library_module._exclusive_json_write(
            artifact_directory / "resolved_config.json",
            resolved,
        )
        library_module._exclusive_json_write(
            artifact_directory / "environment.json",
            _environment_record(),
        )
        stage = "supervised_data_cache"
        supervised_data = _materialize_supervised_data(
            repository_root=repository_root,
            protocol=protocol,
            cache_root=cache_root,
            workers=data_workers,
            generation_authorization=cache_authorization,
        )
        _verify_supervised_data(
            supervised_data,
            cache_root=cache_root,
            protocol=protocol,
            generation_authorization=cache_authorization,
        )
        library_module._exclusive_json_write(
            artifact_directory / "supervised_data.json",
            supervised_data,
        )
        base_provenance = {
            "r061_protocol_artifact_manifest_sha256": frozen[
                "artifact_manifest_sha256"
            ],
            "protocol_canonical_sha256": frozen[
                "protocol_canonical_sha256"
            ],
            "protocol_file_sha256": frozen["protocol_file_sha256"],
            "r062_source_bundle_sha256": source_sha256,
            "r062_source_sha256": source_files,
            "git": git,
            "supervised_data": supervised_data,
            "allowed_supervised_splits": ["train", "id_validation"],
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        cells_directory = artifact_directory / "cells"
        cells_directory.mkdir(exist_ok=False)
        requests: list[dict[str, Any]] = []
        for cell in protocol["candidates"]["cells"]:
            pde = str(cell["pde"])
            architecture = str(cell["architecture"])
            ensemble = str(cell["ensemble"])
            cell_id = f"{pde}:{architecture}:{ensemble}"
            requests.append(
                {
                    "repository_root": str(repository_root),
                    "protocol_path": str(protocol_config_path),
                    "cache_root": str(cache_root.resolve()),
                    "cache_generation_authorization": cache_authorization,
                    "supervised_data": supervised_data,
                    "pde": pde,
                    "architecture": architecture,
                    "ensemble": ensemble,
                    "cell_id": cell_id,
                    "artifact_directory": str(
                        cells_directory
                        / f"{pde}_{architecture}_{ensemble}"
                    ),
                    "provenance": {
                        **base_provenance,
                        "cell_id": cell_id,
                    },
                }
            )
        stage = "candidate_training"
        task_ledger_path = artifact_directory / "cell_task_ledger.jsonl"
        cell_results = _execute_cell_requests(
            requests=requests,
            parallel_cells=parallel_cells,
            task_ledger_path=task_ledger_path,
        )
        ordered_results = [
            cell_results[
                f"{cell['pde']}:{cell['architecture']}:{cell['ensemble']}"
            ]
            for cell in protocol["candidates"]["cells"]
        ]
        if len(ordered_results) != 8:
            raise RuntimeError("R062 did not complete all eight cells")
        _verify_supervised_data(
            supervised_data,
            cache_root=cache_root,
            protocol=protocol,
            generation_authorization=cache_authorization,
        )
        _validated_manifests = _validate_candidate_libraries(
            protocol=protocol,
            artifact_directory=artifact_directory,
            ordered_results=ordered_results,
            base_provenance=base_provenance,
        )
        _revalidate_formal_inputs(
            repository_root=repository_root,
            protocol_config_path=protocol_config_path,
            protocol_freeze_directory=protocol_freeze_directory,
            expected_protocol_artifact_manifest_sha256=(
                expected_protocol_artifact_manifest_sha256
            ),
            initial_git=git,
            initial_source_snapshot=r062_source_snapshot,
            initial_frozen=frozen,
        )
        _verify_supervised_data(
            supervised_data,
            cache_root=cache_root,
            protocol=protocol,
            generation_authorization=cache_authorization,
        )
        aggregate = {
            "schema": R062_AGGREGATE_SCHEMA,
            "status": "frozen",
            "cell_count": 8,
            "training_run_count": 32,
            "candidate_count_per_cell": 8,
            "cells": ordered_results,
            "capacity_audit": capacity,
            "supervised_data": supervised_data,
            "protocol": {
                "canonical_sha256": frozen[
                    "protocol_canonical_sha256"
                ],
                "artifact_manifest_sha256": frozen[
                    "artifact_manifest_sha256"
                ],
            },
            "git": git,
            "source_bundle_sha256": source_sha256,
            "failure_policy": "none_fail_entire_cell",
            "candidate_replacement": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        aggregate_path = artifact_directory / "candidate_libraries_manifest.json"
        library_module._exclusive_json_write(aggregate_path, aggregate)
        result = {
            "schema": R062_RESULT_SCHEMA,
            "status": "R062_CANDIDATES_FROZEN",
            "artifact_directory": str(artifact_directory.resolve()),
            "candidate_libraries_manifest": {
                "path": str(aggregate_path.resolve()),
                "sha256": file_sha256(aggregate_path),
            },
            "cell_count": 8,
            "training_run_count": 32,
            "candidate_count": 64,
            "elapsed_seconds": time.perf_counter() - started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
            "pretruth_frozen": False,
        }
        result_path = artifact_directory / "pipeline_result.json"
        library_module._exclusive_json_write(result_path, result)
        _revalidate_formal_inputs(
            repository_root=repository_root,
            protocol_config_path=protocol_config_path,
            protocol_freeze_directory=protocol_freeze_directory,
            expected_protocol_artifact_manifest_sha256=(
                expected_protocol_artifact_manifest_sha256
            ),
            initial_git=git,
            initial_source_snapshot=r062_source_snapshot,
            initial_frozen=frozen,
        )
        artifact_manifest = _artifact_manifest(artifact_directory)
        artifact_manifest_path = artifact_directory / "artifact_manifest.json"
        library_module._exclusive_json_write(
            artifact_manifest_path,
            artifact_manifest,
        )
        return {
            **result,
            "artifact_manifest": {
                "path": str(artifact_manifest_path.resolve()),
                "sha256": file_sha256(artifact_manifest_path),
                "aggregate_sha256": artifact_manifest[
                    "aggregate_sha256"
                ],
            },
        }
    except BaseException as error:
        failure = {
            "schema": "fresh-validation-candidate-production-failure-v1",
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_replacement": False,
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        diagnostics = getattr(error, "diagnostics", None)
        if diagnostics is not None:
            failure["error_diagnostics"] = diagnostics
        if (
            task_ledger_path is not None
            and path_lexists(task_ledger_path)
        ):
            failure["cell_task_ledger"] = {
                "path": str(task_ledger_path.resolve(strict=True)),
                "sha256": file_sha256_safe(
                    task_ledger_path,
                    name="cell task ledger",
                ),
            }
        library_module._exclusive_json_write(
            artifact_directory / "pipeline_failure.json",
            failure,
        )
        raise


__all__ = [
    "R062_AGGREGATE_SCHEMA",
    "R062_ARTIFACT_MANIFEST_SCHEMA",
    "R062_RESULT_SCHEMA",
    "run_fresh_candidate_pipeline",
]
