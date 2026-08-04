"""Formal, accelerated candidate-library production for R085."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
from typing import Any, Mapping

import numpy as np
import torch
import yaml

import opproprank.library as library_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.data import load_burgers_protocol
from opproprank.fresh_candidate_pipeline import (
    _burgers_cache_source_paths,
    _reaction_cache_source_paths,
)
from opproprank.fresh_protocol import (
    _semantic_burgers_sha256,
    load_fresh_validation_protocol,
)
from opproprank.library_selection import _prior_semantic_registry
from opproprank.r085_candidates import train_r085_candidate_library
from opproprank.r085_freeze import git_state, verify_r085_protocol_freeze
from opproprank.r085_protocol import (
    canonical_sha256,
    file_sha256,
    library_id,
    load_r085_protocol,
)
from opproprank.reaction_diffusion import DirichletGrid2D
from opproprank.reaction_diffusion_data import (
    load_reaction_diffusion_protocol,
    semantic_descriptor_sha256 as reaction_semantic_sha256,
)
from opproprank.reaction_diffusion_training import (
    ReactionDiffusionDataset,
    materialize_reaction_diffusion_truth_cache,
)
from opproprank.secure_artifacts import cache_completion_path
from opproprank.training import (
    BurgersTrajectoryDataset,
    materialize_burgers_truth_cache,
)


R085_CANDIDATE_RESULT_SCHEMA = "r085-candidate-production-result-v1"
R085_CANDIDATE_MANIFEST_SCHEMA = "r085-candidate-production-manifest-v1"
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _merge_semantic_split(
    accumulated: set[str],
    split_hashes: set[str],
    *,
    expected_count: int,
    name: str,
) -> None:
    if len(split_hashes) != expected_count:
        raise RuntimeError(f"{name} supervised descriptors duplicate")
    if split_hashes & accumulated:
        raise RuntimeError(f"{name} train and ID descriptors overlap")
    accumulated.update(split_hashes)


def _append_json_line(path: Path, value: Mapping[str, Any]) -> None:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _write_resolved_config(
    *,
    template_path: Path,
    root_seed: int,
    destination: Path,
) -> dict[str, Any]:
    with template_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict) or type(value.get("root_seed")) is not int:
        raise ValueError("R085 input template is invalid")
    value["root_seed"] = root_seed
    rendered = yaml.safe_dump(value, sort_keys=False).encode("utf-8")
    library_module._publish_new_bytes(destination, rendered)
    return {
        "path": str(destination.resolve()),
        "sha256": file_sha256(destination),
        "root_seed": root_seed,
    }


def _historical_semantic_hashes(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    result = {"burgers": set(), "reaction_diffusion": set()}
    for path in sorted((repository_root / "configs").glob("*.yaml")):
        try:
            first = path.read_text(encoding="utf-8").splitlines()[0]
        except (OSError, IndexError, UnicodeDecodeError):
            continue
        if first in {
            "protocol_version: burgers-input-v1",
            "protocol_version: burgers-fresh-validation-input-v1",
        }:
            manifest = load_burgers_protocol(path)
            result["burgers"].update(
                _semantic_burgers_sha256(sample.to_dict())
                for sample in manifest.samples
            )
        elif first == "protocol_version: reaction-diffusion-fresh-validation-input-v1":
            manifest = load_reaction_diffusion_protocol(path)
            result["reaction_diffusion"].update(
                reaction_semantic_sha256(sample.to_dict())
                for sample in manifest.samples
            )
    discovered, sources = _prior_semantic_registry(
        repository_root,
        {
            "sources": {
                "candidate_data_configs": {
                    "burgers": protocol["source_contracts"]["burgers_data_template"],
                    "reaction_diffusion": protocol["source_contracts"][
                        "reaction_diffusion_data_template"
                    ],
                },
                "historical_artifact_root": protocol["source_contracts"][
                    "historical_artifact_root"
                ],
            }
        },
    )
    result["burgers"].update(discovered["burgers"])
    result["reaction_diffusion"].update(discovered["reaction_diffusion"])
    return result, sources


def historical_registry_evidence(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Build a path-stable, hash-authenticated historical overlap boundary."""

    hashes, sources = _historical_semantic_hashes(repository_root, protocol)
    historical_root = Path(
        str(protocol["source_contracts"]["historical_artifact_root"])
    ).resolve(strict=True)
    normalized: list[dict[str, Any]] = []
    for source in sources:
        if source["kind"] == "candidate_train_id_source_config":
            normalized.append(
                {
                    "kind": source["kind"],
                    "pde": source["pde"],
                    "path": protocol["source_contracts"][
                        f"{source['pde']}_data_template"
                        if source["pde"] == "burgers"
                        else "reaction_diffusion_data_template"
                    ],
                    "sha256": source["sha256"],
                    "semantic_descriptor_count": source[
                        "semantic_descriptor_count"
                    ],
                }
            )
            continue
        path = Path(str(source["path"])).resolve(strict=True)
        if historical_root not in path.parents:
            raise RuntimeError("historical input manifest escapes its frozen root")
        normalized.append(
            {
                **{key: value for key, value in source.items() if key != "path"},
                "path": path.relative_to(historical_root).as_posix(),
            }
        )
    evidence = {
        "schema": "r085-historical-semantic-registry-evidence-v1",
        "semantic_counts": {key: len(value) for key, value in hashes.items()},
        "sources": normalized,
        "sources_aggregate_sha256": canonical_sha256(normalized),
    }
    return hashes, evidence


def _cache_record(arrays: Any, *, pde: str) -> dict[str, Any]:
    completion = cache_completion_path(arrays.cache_path)
    metadata_path = arrays.cache_path.with_suffix(".json")
    input_set = (
        arrays.metadata["input_set_sha256"]
        if pde == "burgers"
        else arrays.metadata["identity"]["input_set_sha256"]
    )
    return {
        "count": len(arrays.sample_ids),
        "sample_ids": list(arrays.sample_ids),
        "input_set_sha256": input_set,
        "cache_path": str(arrays.cache_path.resolve()),
        "cache_sha256": file_sha256(arrays.cache_path),
        "metadata_path": str(metadata_path.resolve()),
        "metadata_sha256": file_sha256(metadata_path),
        "completion_path": str(completion.resolve()),
        "completion_sha256": file_sha256(completion),
        "cache_hit": arrays.cache_hit,
        "generation_authorization": arrays.metadata["generation_authorization"],
        "generation_execution": arrays.metadata["generation_execution"],
    }


def _materialize_one_replicate(
    *,
    repository_root: Path,
    candidate_contract: Mapping[str, Any],
    pde: str,
    replicate: str,
    config_path: Path,
    cache_root: Path,
    workers: int,
    generation_authorization: Mapping[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    records: dict[str, Any] = {}
    semantic_hashes: set[str] = set()
    if pde == "burgers":
        grid = PeriodicFourierGrid(
            num_points=int(candidate_contract["grids"]["burgers"]["native_inference"]),
            physical_length=float(candidate_contract["grids"]["burgers"]["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(candidate_contract["grids"]["burgers"]["physical_start_time"]),
            physical_final_time=float(candidate_contract["grids"]["burgers"]["physical_final_time"]),
            num_physical_steps=int(candidate_contract["grids"]["burgers"]["physical_output_steps"]),
        )
        solver = candidate_contract["solvers"]["burgers_oracle"]
        manifest = load_burgers_protocol(config_path)
        for split in ("train", "id_validation"):
            samples = manifest.split(split)
            arrays = materialize_burgers_truth_cache(
                protocol_config_path=config_path,
                split=split,
                count=len(samples),
                grid=grid,
                time_grid=time_grid,
                cache_directory=cache_root / pde / replicate,
                max_internal_physical_step=float(solver["maximum_internal_step"]),
                cfl_safety=float(solver["cfl_safety"]),
                code_paths=_burgers_cache_source_paths(repository_root),
                workers=workers,
                generation_authorization=generation_authorization,
            )
            records[split] = _cache_record(arrays, pde=pde)
            hashes = {_semantic_burgers_sha256(sample.to_dict()) for sample in samples}
            _merge_semantic_split(
                semantic_hashes,
                hashes,
                expected_count=len(samples),
                name="R085 Burgers",
            )
        return records, semantic_hashes

    grid = DirichletGrid2D(
        interior_points=int(candidate_contract["grids"]["reaction_diffusion"]["native_interior"]),
        physical_length=float(candidate_contract["grids"]["reaction_diffusion"]["physical_length"]),
    )
    solver = candidate_contract["solvers"]["reaction_diffusion_oracle"]
    manifest = load_reaction_diffusion_protocol(config_path)
    for split in ("train", "id_validation"):
        samples = manifest.split(split)
        arrays = materialize_reaction_diffusion_truth_cache(
            protocol_config_path=config_path,
            split=split,
            count=len(samples),
            grid=grid,
            cache_directory=cache_root / pde / replicate,
            solver_contract=solver,
            code_paths=_reaction_cache_source_paths(repository_root),
            workers=workers,
            generation_authorization=generation_authorization,
        )
        records[split] = _cache_record(arrays, pde=pde)
        hashes = {reaction_semantic_sha256(sample.to_dict()) for sample in samples}
        _merge_semantic_split(
            semantic_hashes,
            hashes,
            expected_count=len(samples),
            name="R085 RD",
        )
    return records, semantic_hashes


def _reload_datasets(request: Mapping[str, Any]) -> tuple[Any, Any]:
    repository_root = Path(str(request["repository_root"]))
    candidate_contract = load_fresh_validation_protocol(
        Path(str(request["candidate_contract_path"]))
    )
    config_path = Path(str(request["resolved_config_path"]))
    cache_root = Path(str(request["cache_root"]))
    pde = str(request["pde"])
    replicate = str(request["replicate"])
    authorization = request["generation_authorization"]
    if pde == "burgers":
        grid = PeriodicFourierGrid(
            num_points=int(candidate_contract["grids"]["burgers"]["native_inference"]),
            physical_length=float(candidate_contract["grids"]["burgers"]["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(candidate_contract["grids"]["burgers"]["physical_start_time"]),
            physical_final_time=float(candidate_contract["grids"]["burgers"]["physical_final_time"]),
            num_physical_steps=int(candidate_contract["grids"]["burgers"]["physical_output_steps"]),
        )
        solver = candidate_contract["solvers"]["burgers_oracle"]
        common = {
            "protocol_config_path": config_path,
            "grid": grid,
            "time_grid": time_grid,
            "cache_directory": cache_root / pde / replicate,
            "max_internal_physical_step": float(solver["maximum_internal_step"]),
            "cfl_safety": float(solver["cfl_safety"]),
            "code_paths": _burgers_cache_source_paths(repository_root),
            "workers": 1,
            "generation_authorization": authorization,
        }
        train_arrays = materialize_burgers_truth_cache(
            split="train", count=2048, **common
        )
        id_arrays = materialize_burgers_truth_cache(
            split="id_validation", count=256, **common
        )
        return (
            BurgersTrajectoryDataset(train_arrays, grid=grid, time_grid=time_grid),
            BurgersTrajectoryDataset(id_arrays, grid=grid, time_grid=time_grid),
        )
    grid = DirichletGrid2D(
        interior_points=int(candidate_contract["grids"]["reaction_diffusion"]["native_interior"]),
        physical_length=float(candidate_contract["grids"]["reaction_diffusion"]["physical_length"]),
    )
    solver = candidate_contract["solvers"]["reaction_diffusion_oracle"]
    common = {
        "protocol_config_path": config_path,
        "grid": grid,
        "cache_directory": cache_root / pde / replicate,
        "solver_contract": solver,
        "code_paths": _reaction_cache_source_paths(repository_root),
        "workers": 1,
        "generation_authorization": authorization,
    }
    train_arrays = materialize_reaction_diffusion_truth_cache(
        split="train", count=2048, **common
    )
    id_arrays = materialize_reaction_diffusion_truth_cache(
        split="id_validation", count=256, **common
    )
    return (
        ReactionDiffusionDataset(train_arrays, grid=grid),
        ReactionDiffusionDataset(id_arrays, grid=grid),
    )


def _train_worker(request: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    identifier = str(request["library_id"])
    try:
        train, validation = _reload_datasets(request)
        if not torch.cuda.is_available():
            raise RuntimeError("R085 formal candidate training requires CUDA")
        candidate_contract = load_fresh_validation_protocol(
            Path(str(request["candidate_contract_path"]))
        )
        manifest_path = train_r085_candidate_library(
            candidate_contract=candidate_contract,
            library_specification=request["library_specification"],
            train_dataset=train,
            id_dataset=validation,
            device=torch.device("cuda:0"),
            artifact_directory=Path(str(request["artifact_directory"])),
            provenance=request["provenance"],
        )
        return {
            "library_id": identifier,
            "status": "completed",
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": file_sha256(manifest_path),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except BaseException as error:
        directory = Path(str(request["artifact_directory"]))
        failure_path = directory / "candidate_library_failure.json"
        scientific_status = None
        if failure_path.exists():
            try:
                with failure_path.open("r", encoding="utf-8") as stream:
                    scientific_status = json.load(stream).get("status")
            except (OSError, json.JSONDecodeError):
                scientific_status = None
        return {
            "library_id": identifier,
            "status": (
                "training_failure"
                if scientific_status == "TRAINING_FAILURE"
                else "infrastructure_failure"
            ),
            "failure_path": str(failure_path.resolve()) if failure_path.exists() else None,
            "failure_sha256": file_sha256(failure_path) if failure_path.exists() else None,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
        }


def _terminalize_training_future(future: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    """Convert every worker-pool outcome into one explicit library terminal state."""

    try:
        result = future.result()
    except BaseException as error:
        return {
            "library_id": str(request["library_id"]),
            "status": "infrastructure_failure",
            "failure_path": None,
            "failure_sha256": None,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": 0.0,
        }
    if (
        not isinstance(result, Mapping)
        or result.get("library_id") != request["library_id"]
        or result.get("status")
        not in {"completed", "training_failure", "infrastructure_failure"}
    ):
        return {
            "library_id": str(request["library_id"]),
            "status": "infrastructure_failure",
            "failure_path": None,
            "failure_sha256": None,
            "error_type": "InvalidWorkerTerminalResult",
            "error": "worker returned an invalid terminal result",
            "traceback": "",
            "elapsed_seconds": 0.0,
        }
    return dict(result)


def _schedule_training_requests(
    requests: list[dict[str, Any]],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Apply a frozen execution-only queue order without changing libraries."""

    schedule = protocol["execution"].get("training_schedule")
    if schedule is None:
        return list(requests)
    if schedule != "development_profile_longest_first_v1":
        raise ValueError("unsupported candidate-training schedule")
    priority_values = list(protocol["execution"]["training_priority"])
    priority = {value: index for index, value in enumerate(priority_values)}
    if len(priority) != len(priority_values):
        raise ValueError("candidate-training priority contains duplicates")
    observed = {
        f"{request['pde']}:{request['library_specification']['architecture']}"
        for request in requests
    }
    if observed != set(priority):
        raise ValueError("candidate-training priority does not cover all cells")
    return sorted(
        requests,
        key=lambda request: (
            priority[
                f"{request['pde']}:"
                f"{request['library_specification']['architecture']}"
            ],
            str(request["replicate"]),
        ),
    )


def run_r085_candidate_production(
    *,
    repository_root: Path,
    protocol_path: Path,
    protocol_freeze_directory: Path,
    expected_protocol_freeze_manifest_sha256: str,
    artifacts_root: Path,
    cache_root: Path,
    data_workers: int,
    parallel_cells: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    repository_root = repository_root.resolve(strict=True)
    state = git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError("R085 formal candidate production requires tracked-clean git")
    if any(os.environ.get(key) != "1" for key in THREAD_KEYS):
        raise RuntimeError("R085 numerical worker thread limits must all equal one")
    if multiprocessing.get_context("spawn").get_start_method() != "spawn":
        raise RuntimeError("R085 requires spawn multiprocessing")
    if not torch.cuda.is_available():
        raise RuntimeError("R085 formal candidate production requires CUDA")
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    if protocol["status"] != "PROTOCOL_FROZEN":
        raise RuntimeError("R085 protocol is not frozen")
    if repository_root != Path(
        str(protocol["execution"]["repository_worktree"])
    ).resolve():
        raise RuntimeError("R085 candidate production is running from the wrong worktree")
    if artifacts_root.resolve() != Path(
        str(protocol["execution"]["artifacts_root"])
    ).resolve():
        raise RuntimeError("R085 candidate artifacts root differs from protocol")
    if cache_root.resolve() != Path(
        str(protocol["execution"]["cache_root"])
    ).resolve():
        raise RuntimeError("R085 candidate cache root differs from protocol")
    if data_workers != int(protocol["execution"]["burgers_truth_workers"]):
        raise RuntimeError("R085 candidate data-worker count differs from protocol")
    if parallel_cells != int(protocol["execution"]["training_parallel_cells"]):
        raise RuntimeError("R085 training concurrency differs from protocol")
    frozen = verify_r085_protocol_freeze(
        repository_root=repository_root,
        protocol_path=protocol_path,
        freeze_directory=protocol_freeze_directory,
        expected_manifest_sha256=expected_protocol_freeze_manifest_sha256,
    )
    candidate_contract_path = repository_root / protocol["source_contracts"]["candidate_contract_path"]
    candidate_contract = load_fresh_validation_protocol(candidate_contract_path)
    run_prefix = {
        "R087_FRESH_LIBRARY_REPLICATION": "r087",
        "R088_FRESH_INPUT_CONFIRMATION": "r088",
        "R089_FRESH_INPUT_CONFIRMATION": "r089",
        "R090_FRESH_INPUT_CONFIRMATION": "r090",
        "R091_NEW_LIBRARY_REPLICATION": "r091",
        "R093_ROBUST_LIBRARY_REPLICATION": "r093",
    }.get(protocol["run"]["name"], "r085")

    root = library_module._ensure_real_directory(artifacts_root, create=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_directory = root / f"{run_prefix}_candidates_{stamp}_{state['short_commit']}"
    artifact_directory.mkdir(exist_ok=False)
    cells_root = artifact_directory / "libraries"
    cells_root.mkdir()
    resolved_root = artifact_directory / "resolved_input_configs"
    resolved_root.mkdir()
    ledger_path = artifact_directory / "task_ledger.jsonl"
    cache_root.mkdir(parents=True, exist_ok=True)

    generation_authorization = {
        "schema": "r085-supervised-cache-authorization-v1",
        "protocol_freeze_manifest_sha256": expected_protocol_freeze_manifest_sha256,
        "protocol_canonical_sha256": canonical_sha256(protocol),
        "git_commit": state["commit"],
        "python": platform.python_version(),
        "worker_thread_limit": 1,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }
    historical, historical_evidence = historical_registry_evidence(
        repository_root,
        protocol,
    )
    if frozen.get("supplemental_evidence", {}).get(
        "historical_semantic_registry"
    ) != historical_evidence:
        raise RuntimeError(
            "R085 historical semantic registry differs from protocol freeze"
        )
    historical_sources = historical_evidence["sources"]
    observed_new = {"burgers": set(), "reaction_diffusion": set()}
    data_records: dict[str, dict[str, Any]] = {
        "burgers": {},
        "reaction_diffusion": {},
    }
    resolved_configs: dict[str, dict[str, dict[str, Any]]] = {
        "burgers": {},
        "reaction_diffusion": {},
    }
    templates = {
        "burgers": repository_root / protocol["source_contracts"]["burgers_data_template"],
        "reaction_diffusion": repository_root / protocol["source_contracts"]["reaction_diffusion_data_template"],
    }
    for pde in ("burgers", "reaction_diffusion"):
        for replicate in ("r1", "r2", "r3", "r4"):
            root_seed = int(
                protocol["candidate_generation"]["data_seed_by_pde_replicate"][pde][replicate]
            )
            config_path = resolved_root / f"{pde}_{replicate}.yaml"
            resolved_configs[pde][replicate] = _write_resolved_config(
                template_path=templates[pde],
                root_seed=root_seed,
                destination=config_path,
            )
            workers = (
                data_workers
                if pde == "burgers"
                else int(protocol["execution"]["reaction_diffusion_truth_workers"])
            )
            records, hashes = _materialize_one_replicate(
                repository_root=repository_root,
                candidate_contract=candidate_contract,
                pde=pde,
                replicate=replicate,
                config_path=config_path,
                cache_root=cache_root,
                workers=workers,
                generation_authorization=generation_authorization,
            )
            expected_supervised_count = int(
                protocol["candidate_generation"]["train_sample_count"]
            ) + int(
                protocol["candidate_generation"]["id_validation_sample_count"]
            )
            if len(hashes) != expected_supervised_count:
                raise RuntimeError(
                    f"R085 {pde}:{replicate} semantic count changed: "
                    f"{len(hashes)} != {expected_supervised_count}"
                )
            if hashes & historical[pde]:
                raise RuntimeError(f"R085 {pde} supervised inputs overlap historical inputs")
            if hashes & observed_new[pde]:
                raise RuntimeError(f"R085 {pde} replicate supervised inputs overlap")
            observed_new[pde].update(hashes)
            data_records[pde][replicate] = records

    overlap_audit = {
        "schema": "r085-supervised-semantic-overlap-audit-v1",
        "historical_counts": {key: len(value) for key, value in historical.items()},
        "historical_sources": historical_sources,
        "r085_counts": {key: len(value) for key, value in observed_new.items()},
        "historical_overlap_count": 0,
        "within_r085_overlap_count": 0,
        "passed": True,
    }
    library_module._exclusive_json_write(artifact_directory / "supervised_overlap_audit.json", overlap_audit)
    supervised_manifest = {
        "schema": "r085-supervised-data-manifest-v1",
        "resolved_configs": resolved_configs,
        "records": data_records,
        "generation_authorization": generation_authorization,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
    }
    library_module._exclusive_json_write(artifact_directory / "supervised_data_manifest.json", supervised_manifest)

    requests: list[dict[str, Any]] = []
    for specification in protocol["candidate_generation"]["libraries"]:
        identifier = library_id(specification)
        pde = str(specification["pde"])
        replicate = str(specification["replicate"])
        cell_directory = cells_root / identifier.replace(":", "_")
        provenance = {
            "protocol_freeze": frozen,
            "candidate_production_git": state,
            "library_id": identifier,
            "resolved_input_config": resolved_configs[pde][replicate],
            "supervised_data": {pde: data_records[pde][replicate]},
            "allowed_supervised_splits": ["train", "id_validation"],
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        request = {
            "library_id": identifier,
            "library_specification": specification,
            "repository_root": str(repository_root),
            "candidate_contract_path": str(candidate_contract_path),
            "resolved_config_path": resolved_configs[pde][replicate]["path"],
            "cache_root": str(cache_root),
            "pde": pde,
            "replicate": replicate,
            "generation_authorization": generation_authorization,
            "artifact_directory": str(cell_directory),
            "provenance": provenance,
        }
        requests.append(request)

    requests = _schedule_training_requests(requests, protocol)
    for scheduling_rank, request in enumerate(requests):
        request["scheduling_rank"] = scheduling_rank
        _append_json_line(
            ledger_path,
            {
                "event": "submitted",
                "library_id": request["library_id"],
                "scheduling_rank": scheduling_rank,
                "training_schedule": protocol["execution"].get(
                    "training_schedule", "protocol_order"
                ),
                "utc": datetime.now(timezone.utc).isoformat(),
            },
        )

    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=parallel_cells,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = {executor.submit(_train_worker, request): request for request in requests}
        for future in as_completed(futures):
            request = futures[future]
            result = _terminalize_training_future(future, request)
            results[str(result["library_id"])] = result
            _append_json_line(
                ledger_path,
                {
                    "event": result["status"],
                    "library_id": result["library_id"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
            )

    for specification in protocol["candidate_generation"]["libraries"]:
        identifier = library_id(specification)
        if identifier not in results:
            results[identifier] = {
                "library_id": identifier,
                "status": "infrastructure_failure",
                "failure_path": None,
                "failure_sha256": None,
                "error_type": "MissingTerminalResult",
                "error": "worker pool ended without a terminal result",
                "traceback": "",
                "elapsed_seconds": 0.0,
            }
            _append_json_line(
                ledger_path,
                {
                    "event": "infrastructure_failure",
                    "library_id": identifier,
                    "error": "worker pool ended without a terminal result",
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
            )
    ordered_results = [results[library_id(spec)] for spec in protocol["candidate_generation"]["libraries"]]
    completed = sum(result["status"] == "completed" for result in ordered_results)
    training_failed = sum(
        result["status"] == "training_failure" for result in ordered_results
    )
    infrastructure_failed = sum(
        result["status"] == "infrastructure_failure" for result in ordered_results
    )
    failed = training_failed + infrastructure_failed
    if infrastructure_failed:
        terminal_status = "R085_CANDIDATE_PRODUCTION_INVALID_INFRASTRUCTURE_FAILURE"
    elif training_failed:
        terminal_status = "R085_CANDIDATES_TERMINAL_WITH_TRAINING_FAILURES"
    else:
        terminal_status = "R085_CANDIDATES_FROZEN"
    bundle_gate: dict[str, Any] | None = None
    if protocol["run"]["name"] == "R093_ROBUST_LIBRARY_REPLICATION":
        gate = protocol["selectors"]["library_homogeneity_gate"]
        absolute_trigger = float(gate["absolute_id_relative_l2_trigger"])
        ratio_trigger = float(gate["max_to_median_ratio_trigger"])
        gate_rows: list[dict[str, Any]] = []
        for terminal in ordered_results:
            if terminal["status"] != "completed":
                gate_rows.append(
                    {
                        "library_id": terminal["library_id"],
                        "training_terminal_status": terminal["status"],
                        "gate_available": False,
                        "gate_pass": False,
                        "gate_action": "training_terminal_failure",
                    }
                )
                continue
            path = Path(str(terminal["manifest_path"])).resolve(strict=True)
            with path.open("r", encoding="utf-8") as stream:
                library_manifest = json.load(stream)
            errors = np.asarray(
                [
                    record["id_validation"]["relative_l2"]
                    for record in library_manifest["candidates"]
                ],
                dtype=np.float64,
            )
            if errors.shape != (8,) or not np.all(np.isfinite(errors)):
                raise RuntimeError("R093 ID-only bundle gate received invalid metrics")
            median = float(np.median(errors))
            maximum = float(np.max(errors))
            ratio = maximum / max(median, np.finfo(np.float64).tiny)
            rejected = maximum > absolute_trigger and ratio > ratio_trigger
            gate_rows.append(
                {
                    "library_id": terminal["library_id"],
                    "training_terminal_status": terminal["status"],
                    "gate_available": True,
                    "candidate_id_relative_l2": errors.tolist(),
                    "median_id_relative_l2": median,
                    "maximum_id_relative_l2": maximum,
                    "maximum_to_median_ratio": ratio,
                    "absolute_trigger": absolute_trigger,
                    "ratio_trigger": ratio_trigger,
                    "reject_condition": gate["reject_condition"],
                    "gate_pass": not rejected,
                    "gate_action": (
                        "evaluate_unconditional_primary_and_abstain_secondary_endpoint"
                        if rejected
                        else "evaluate_unconditional_and_secondary_endpoints"
                    ),
                }
            )
        bundle_gate = {
            "schema": "r093-id-only-library-homogeneity-gate-v1",
            "design_status": gate["design_status"],
            "allowed_data": gate["allowed_data"],
            "fresh_ood_inputs_accessed": False,
            "fresh_ood_truth_accessed": False,
            "candidate_removal_performed": False,
            "formal_primary_evaluates_all_libraries": True,
            "library_count": len(gate_rows),
            "accepted_library_count": sum(
                bool(row["gate_pass"]) for row in gate_rows
            ),
            "abstained_library_count": sum(
                not bool(row["gate_pass"]) for row in gate_rows
            ),
            "rows": gate_rows,
        }
        bundle_gate["aggregate_sha256"] = canonical_sha256(bundle_gate)
        library_module._exclusive_json_write(
            artifact_directory / "candidate_bundle_homogeneity_gate.json",
            bundle_gate,
        )

    result_payload = {
        "schema": R085_CANDIDATE_RESULT_SCHEMA,
        "status": terminal_status,
        "protocol_freeze": frozen,
        "git": state,
        "generation_authorization": generation_authorization,
        "library_count_expected": 16,
        "library_count_completed": completed,
        "library_count_failed": failed,
        "library_count_training_failed": training_failed,
        "library_count_infrastructure_failed": infrastructure_failed,
        "results": ordered_results,
        "training_schedule": protocol["execution"].get(
            "training_schedule", "protocol_order"
        ),
        "training_submission_order": [
            request["library_id"] for request in requests
        ],
        "supervised_overlap_audit": overlap_audit,
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
        "wall_seconds": time.perf_counter() - started,
        "candidate_bundle_homogeneity_gate": (
            None
            if bundle_gate is None
            else {
                "path": str(
                    (
                        artifact_directory
                        / "candidate_bundle_homogeneity_gate.json"
                    ).resolve()
                ),
                "sha256": file_sha256(
                    artifact_directory
                    / "candidate_bundle_homogeneity_gate.json"
                ),
                "accepted_library_count": bundle_gate[
                    "accepted_library_count"
                ],
                "abstained_library_count": bundle_gate[
                    "abstained_library_count"
                ],
            }
        ),
    }
    result_path = artifact_directory / "result.json"
    library_module._exclusive_json_write(result_path, result_payload)

    files = []
    for path in sorted(artifact_directory.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files.append(
                {
                    "path": path.relative_to(artifact_directory).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    manifest = {
        "schema": R085_CANDIDATE_MANIFEST_SCHEMA,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": "manifest_written_last_after_all_16_libraries_terminal",
    }
    manifest_path = artifact_directory / "artifact_manifest.json"
    library_module._exclusive_json_write(manifest_path, manifest)
    return {
        "artifact_directory": str(artifact_directory.resolve()),
        "artifact_manifest_path": str(manifest_path.resolve()),
        "artifact_manifest_sha256": file_sha256(manifest_path),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "result_path": str(result_path.resolve()),
        "result_sha256": file_sha256(result_path),
        "status": result_payload["status"],
        "library_count_completed": completed,
        "library_count_failed": failed,
        "library_count_training_failed": training_failed,
        "library_count_infrastructure_failed": infrastructure_failed,
        "wall_seconds": result_payload["wall_seconds"],
    }


__all__ = [
    "R085_CANDIDATE_MANIFEST_SCHEMA",
    "R085_CANDIDATE_RESULT_SCHEMA",
    "run_r085_candidate_production",
]
