"""Accelerated, truth-blind R085 instance and library-selection audit."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

import opproprank.library as library_module
from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.library_selection_deployment import (
    common_features,
    configure_deterministic_inference,
)
from opproprank.r085_physics_diagnostic import (
    task_output,
    task_scores,
    task_weights,
    timed_physics_solve,
)
from opproprank.r085_common import (
    infer_r085_library,
    materialize_r085_input_manifest,
    verify_r085_candidate_artifact,
)
from opproprank.r085_evaluation_freeze import (
    git_state,
    verify_r085_evaluation_freeze,
)
from opproprank.r085_protocol import canonical_sha256, file_sha256, load_r085_protocol
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    reaction_diffusion_residual_scores,
)
from opproprank.selectors import full_residual_scores


R085_PRETRUTH_SCHEMA = "r085-pretruth-audit-v1"
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
SCORE_METHODS = (
    "propagated_physics",
    "raw_residual",
    "mean_centrality",
    "geometric_medoid",
    "ensemble_disagreement",
    "reversed_physics",
)
R093_SCORE_METHODS = (
    "propagated_physics",
    "arithmetic_propagated_physics",
    "raw_residual",
    "mean_centrality",
    "geometric_medoid",
    "ensemble_disagreement",
    "reversed_physics",
)
_WORKER_PDE: str | None = None
_WORKER_SPECS: tuple[Any, ...] = ()
_WORKER_DIAGNOSTIC: Mapping[str, Any] | None = None
_WORKER_MEMMAP_PATH: str | None = None
_WORKER_MEMMAP: np.ndarray | None = None


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    library_module._exclusive_json_write(path, dict(value))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty R085 table: {path.name}")
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise ValueError(f"R085 CSV rows have inconsistent fields: {path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_npz(path: Path, **arrays: Any) -> None:
    with path.open("xb") as stream:
        # These arrays are read repeatedly during reveal.  Uncompressed NPZ is
        # materially faster and disk capacity is not a constraint on this host.
        np.savez(stream, **arrays)


def _artifact_manifest(directory: Path) -> dict[str, Any]:
    files = [
        {
            "path": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    value = {
        "schema": "r085-pretruth-audit-artifact-manifest-v1",
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": "manifest_written_last",
    }
    _write_json(directory / "artifact_manifest.json", value)
    return value


def _resolved_diagnostic_config(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    path = repository_root / str(protocol["source_contracts"]["candidate_contract_path"])
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    value["solvers"]["burgers_diagnostic"]["method"] = protocol["diagnostic"][
        "burgers_method"
    ]
    if (
        int(value["grids"]["burgers"]["common_space"])
        != int(protocol["diagnostic"]["common_space"]["burgers_points"])
        or int(value["grids"]["reaction_diffusion"]["common_interior"])
        != int(
            protocol["diagnostic"]["common_space"][
                "reaction_diffusion_interior_points"
            ]
        )
    ):
        raise RuntimeError("R085 diagnostic common-space contract changed")
    if protocol["run"]["name"] == "R093_ROBUST_LIBRARY_REPLICATION":
        value["candidate_reference_policy"] = protocol["diagnostic"][
            "primary_reference_policy"
        ]
        value["arithmetic_comparator_reference_policy"] = protocol[
            "diagnostic"
        ]["arithmetic_comparator_reference_policy"]
        value["score_methods"] = list(R093_SCORE_METHODS)
    return value


def _worker_initialize(
    pde: str,
    specs: Sequence[Any],
    diagnostic_config: Mapping[str, Any],
) -> None:
    global _WORKER_PDE, _WORKER_SPECS, _WORKER_DIAGNOSTIC
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    _WORKER_PDE = pde
    _WORKER_SPECS = tuple(specs)
    _WORKER_DIAGNOSTIC = diagnostic_config


def _audit_one_memmap(arguments: tuple[str, int, str, bool]) -> dict[str, Any]:
    global _WORKER_MEMMAP_PATH, _WORKER_MEMMAP
    path_text, input_index, cell_id, candidate_specific = arguments
    if _WORKER_PDE is None or _WORKER_DIAGNOSTIC is None:
        raise RuntimeError("R085 audit worker was not initialized")
    if _WORKER_MEMMAP_PATH != path_text:
        _WORKER_MEMMAP = np.load(path_text, mmap_mode="r", allow_pickle=False)
        _WORKER_MEMMAP_PATH = path_text
    if _WORKER_MEMMAP is None:
        raise RuntimeError("R085 audit prediction memmap is unavailable")
    candidates = np.asarray(_WORKER_MEMMAP[input_index], dtype=np.float64)
    spec = _WORKER_SPECS[input_index]
    pde = _WORKER_PDE
    task_outputs = np.stack([task_output(pde, candidate) for candidate in candidates])
    weights = task_weights(pde, _WORKER_DIAGNOSTIC)
    started = time.perf_counter()
    primary_reference_policy = str(
        _WORKER_DIAGNOSTIC.get(
            "candidate_reference_policy",
            "arithmetic_mean",
        )
    )
    q, telemetry = timed_physics_solve(
        pde,
        candidates,
        spec,
        _WORKER_DIAGNOSTIC,
        reference_policy=primary_reference_policy,
    )
    propagated = task_scores(task_outputs, q, weights)
    arithmetic_scores: np.ndarray | None = None
    arithmetic_q: np.ndarray | None = None
    arithmetic_telemetry: dict[str, Any] | None = None
    if primary_reference_policy != "arithmetic_mean":
        arithmetic_q, arithmetic_telemetry = timed_physics_solve(
            pde,
            candidates,
            spec,
            _WORKER_DIAGNOSTIC,
            reference_policy=str(
                _WORKER_DIAGNOSTIC[
                    "arithmetic_comparator_reference_policy"
                ]
            ),
        )
        arithmetic_scores = task_scores(
            task_outputs,
            arithmetic_q,
            weights,
        )
    mean = np.mean(task_outputs, axis=0)
    centrality = task_scores(task_outputs, mean, weights)
    difference = task_outputs[:, None] - task_outputs[None]
    axes = tuple(range(2, difference.ndim))
    pair_d2 = np.sum(weights[None, None] * difference * difference, axis=axes)
    disagreement = np.mean(pair_d2, axis=1)
    medoid = np.mean(np.sqrt(np.maximum(pair_d2, 0.0)), axis=1)
    identity_offset = disagreement - centrality
    identity_error = float(np.ptp(identity_offset))
    identity_scale = max(
        1.0,
        float(np.max(np.abs(disagreement))),
        float(np.max(np.abs(centrality))),
    )
    if identity_error > 1.0e-10 * identity_scale:
        raise RuntimeError(
            "ensemble disagreement and mean centrality rankings diverged"
        )
    reference_index = telemetry.get("reference_candidate_index")
    reference_task = (
        mean
        if reference_index is None
        else task_outputs[int(reference_index)]
    )
    reversed_scores = task_scores(
        task_outputs,
        2.0 * reference_task - q,
        weights,
    )
    if pde == "burgers":
        config = _WORKER_DIAGNOSTIC["grids"]["burgers"]
        grid = PeriodicFourierGrid(
            num_points=int(config["common_space"]),
            physical_length=float(config["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(config["physical_start_time"]),
            physical_final_time=float(config["physical_final_time"]),
            num_physical_steps=int(config["physical_output_steps"]),
        )
        raw = full_residual_scores(
            candidates,
            initial_state=spec.initial_state(grid.physical_points),
            viscosity=float(spec.viscosity),
            time_grid=time_grid,
            grid=grid,
            forcing=spec.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(config["physical_final_time"]),
            ),
            include_initial_condition=True,
        )
    else:
        config = _WORKER_DIAGNOSTIC["grids"]["reaction_diffusion"]
        grid = DirichletGrid2D(
            interior_points=int(config["common_interior"]),
            physical_length=float(config["physical_length"]),
        )
        raw = reaction_diffusion_residual_scores(
            candidates,
            coefficient=spec.coefficient(grid.physical_points, grid.physical_points),
            forcing=spec.forcing(grid.physical_points, grid.physical_points),
            reaction_linear=float(spec.reaction_linear),
            reaction_cubic=float(spec.reaction_cubic),
            grid=grid,
        )
    candidate_specific_scores: np.ndarray | None = None
    candidate_specific_telemetry: list[dict[str, Any]] = []
    if candidate_specific:
        candidate_specific_scores = np.empty(candidates.shape[0], dtype=np.float64)
        for candidate_index in range(candidates.shape[0]):
            estimate, item_telemetry = timed_physics_solve(
                pde,
                candidates[candidate_index : candidate_index + 1],
                spec,
                _WORKER_DIAGNOSTIC,
            )
            candidate_specific_scores[candidate_index] = task_scores(
                task_outputs[candidate_index : candidate_index + 1],
                estimate,
                weights,
            )[0]
            candidate_specific_telemetry.append(
                {"candidate_index": candidate_index, **item_telemetry}
            )
    score_arrays = [propagated]
    if arithmetic_scores is not None:
        score_arrays.append(arithmetic_scores)
    score_arrays.extend(
        (raw, centrality, medoid, disagreement, reversed_scores)
    )
    return {
        "cell_id": cell_id,
        "input_index": input_index,
        "input_id": spec.sample_id,
        "input_stratum": spec.split,
        "scores": np.stack(score_arrays),
        "q_sha256": hashlib.sha256(
            np.ascontiguousarray(q, dtype=np.float64).tobytes()
        ).hexdigest(),
        "primary_reference_policy": primary_reference_policy,
        "arithmetic_q_sha256": (
            None
            if arithmetic_q is None
            else hashlib.sha256(
                np.ascontiguousarray(arithmetic_q, dtype=np.float64).tobytes()
            ).hexdigest()
        ),
        "centrality_identity_error": identity_error,
        "wall_seconds": time.perf_counter() - started,
        "solver_telemetry": telemetry,
        "arithmetic_solver_telemetry": arithmetic_telemetry,
        "candidate_specific_scores": candidate_specific_scores,
        "candidate_specific_telemetry": candidate_specific_telemetry,
    }


def _stage_inference(
    *,
    candidate_root: Path,
    library_manifest: Mapping[str, Any],
    all_features: np.ndarray,
    grid: int,
    batch_size: int,
    instance_count: int,
    audit_count: int,
    instance_input_ids: Sequence[str],
    scratch_root: Path,
    output_directory: Path,
) -> dict[str, Any]:
    identifiers, predictions, telemetry = infer_r085_library(
        candidate_root=candidate_root,
        library_manifest=library_manifest,
        features=all_features,
        grid=grid,
        batch_size=batch_size,
        device=torch.device("cuda:0"),
    )
    cell_id = str(library_manifest["library_id"])
    safe = cell_id.replace(":", "_")
    instance = predictions[:instance_count]
    task = instance[:, :, -1] if library_manifest["pde"] == "burgers" else instance
    instance_path = output_directory / "instance_predictions" / f"{safe}.npz"
    _write_npz(
        instance_path,
        schema=np.asarray("r085-instance-task-predictions-v1"),
        cell_id=np.asarray(cell_id),
        input_ids=np.asarray(tuple(instance_input_ids)),
        candidate_ids=np.asarray(identifiers),
        task_predictions=np.asarray(task, dtype=np.float32),
    )
    expected_total = instance_count + audit_count
    if predictions.shape[0] != expected_total:
        raise RuntimeError("R085 instance/audit inference population changed")
    scratch_path = scratch_root / f"{safe}.npy"
    with scratch_path.open("xb") as stream:
        np.save(stream, np.asarray(predictions, dtype=np.float32), allow_pickle=False)
    del predictions, instance, task
    return {
        "cell_id": cell_id,
        "candidate_ids": identifiers,
        "scratch_path": str(scratch_path),
        "instance_prediction_path": str(instance_path.resolve()),
        "instance_prediction_sha256": file_sha256(instance_path),
        "inference_telemetry": telemetry,
    }


def run_r085_pretruth_audit(
    *,
    repository_root: Path,
    protocol_path: Path,
    candidate_root: Path,
    expected_candidate_manifest_sha256: str,
    evaluation_freeze_root: Path,
    evaluation_freeze_manifest_sha256: str,
    output_directory: Path,
) -> dict[str, Any]:
    """Compute truth-free audit scores and freeze all checkpoint routes."""

    started = time.perf_counter()
    repository_root = repository_root.resolve(strict=True)
    git = git_state(repository_root)
    if git["dirty"]:
        raise RuntimeError("R085 pretruth requires tracked-clean source")
    if any(os.environ.get(key) != "1" for key in THREAD_KEYS):
        raise RuntimeError("R085 pretruth worker thread limits must equal one")
    if not torch.cuda.is_available():
        raise RuntimeError("R085 pretruth candidate inference requires CUDA")
    if output_directory.exists():
        raise FileExistsError(output_directory)
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    evaluation_freeze = verify_r085_evaluation_freeze(
        repository_root=repository_root,
        protocol_path=protocol_path,
        candidate_root=candidate_root,
        candidate_manifest_sha256=expected_candidate_manifest_sha256,
        freeze_root=evaluation_freeze_root,
        freeze_manifest_sha256=evaluation_freeze_manifest_sha256,
        require_same_commit=True,
    )
    candidate = verify_r085_candidate_artifact(
        candidate_root,
        expected_manifest_sha256=expected_candidate_manifest_sha256,
    )
    candidate_bundle_gate: dict[str, Any] | None = None
    if protocol["run"]["name"] == "R093_ROBUST_LIBRARY_REPLICATION":
        gate_path = candidate_root / "candidate_bundle_homogeneity_gate.json"
        with gate_path.open("r", encoding="utf-8") as stream:
            gate_value = json.load(stream)
        if (
            gate_value.get("schema")
            != "r093-id-only-library-homogeneity-gate-v1"
            or gate_value.get("fresh_ood_inputs_accessed") is not False
            or gate_value.get("fresh_ood_truth_accessed") is not False
            or gate_value.get("candidate_removal_performed") is not False
            or int(gate_value.get("library_count", -1)) != 16
        ):
            raise RuntimeError("R093 candidate-bundle gate is invalid")
        candidate_bundle_gate = {
            "path": str(gate_path.resolve()),
            "sha256": file_sha256(gate_path),
            "aggregate_sha256": gate_value["aggregate_sha256"],
            "accepted_library_count": gate_value["accepted_library_count"],
            "abstained_library_count": gate_value["abstained_library_count"],
            "bound_before_fresh_ood_input_materialization": True,
        }
    output_directory.mkdir(parents=True)
    (output_directory / "instance_predictions").mkdir()
    (output_directory / "instance_score_arrays").mkdir()
    (output_directory / "audit_score_arrays").mkdir()
    input_manifest, specs = materialize_r085_input_manifest(
        repository_root=repository_root,
        protocol=protocol,
        candidate_root=candidate_root,
        output_directory=output_directory,
    )
    _write_json(output_directory / "input_manifest.json", input_manifest)
    diagnostic = _resolved_diagnostic_config(repository_root, protocol)
    _write_json(output_directory / "resolved_diagnostic_config.json", diagnostic)
    score_methods = tuple(
        str(value) for value in diagnostic.get("score_methods", SCORE_METHODS)
    )
    expected_score_methods = (
        R093_SCORE_METHODS
        if protocol["run"]["name"] == "R093_ROBUST_LIBRARY_REPLICATION"
        else SCORE_METHODS
    )
    if score_methods != expected_score_methods:
        raise RuntimeError("R085/R093 score-method contract changed")
    configure_deterministic_inference()

    features = {
        pde: common_features(
            pde,
            specs["instancewise"][pde] + specs["audit"][pde],
            diagnostic,
        )
        for pde in ("burgers", "reaction_diffusion")
    }
    solver_rows: list[dict[str, Any]] = []
    candidate_specific_rows: list[dict[str, Any]] = []
    candidate_specific_solver_rows: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    score_index: dict[str, Any] = {}
    score_lookup: dict[str, dict[str, np.ndarray]] = {}
    candidate_ids: dict[str, tuple[str, ...]] = {}
    scratch_root = Path(tempfile.mkdtemp(prefix="r085-audit-", dir="/dev/shm"))
    try:
        for pde in ("burgers", "reaction_diffusion"):
            libraries = [
                value
                for identifier, value in sorted(candidate["libraries"].items())
                if identifier.startswith(f"{pde}:")
            ]
            worker_count = int(
                protocol["execution"][
                    "burgers_truth_workers"
                    if pde == "burgers"
                    else "reaction_diffusion_truth_workers"
                ]
            )
            grid = int(
                protocol["diagnostic"]["common_space"][
                    "burgers_points"
                    if pde == "burgers"
                    else "reaction_diffusion_interior_points"
                ]
            )
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=context,
                initializer=_worker_initialize,
                initargs=(
                    pde,
                    specs["instancewise"][pde] + specs["audit"][pde],
                    diagnostic,
                ),
            ) as executor:
                development_ids: set[str] = set()
                by_stratum: dict[str, list[str]] = {}
                for spec in specs["instancewise"][pde]:
                    by_stratum.setdefault(str(spec.split), []).append(spec.sample_id)
                for values in by_stratum.values():
                    development_ids.update(values[:4])
                if len(development_ids) != 12:
                    raise RuntimeError(
                        "R085 candidate-specific development subset changed"
                    )
                staged = _stage_inference(
                    candidate_root=candidate_root,
                    library_manifest=libraries[0],
                    all_features=features[pde],
                    grid=grid,
                    batch_size=int(
                        protocol["inference"]["batch_size"][pde][
                            libraries[0]["architecture"]
                        ]
                    ),
                    instance_count=240,
                    audit_count=1152,
                    instance_input_ids=tuple(
                        spec.sample_id for spec in specs["instancewise"][pde]
                    ),
                    scratch_root=scratch_root,
                    output_directory=output_directory,
                )
                for index, library_manifest in enumerate(libraries):
                    current = staged
                    futures = [
                        executor.submit(
                            _audit_one_memmap,
                            (
                                current["scratch_path"],
                                input_index,
                                current["cell_id"],
                                (
                                    specs["instancewise"][pde]
                                    + specs["audit"][pde]
                                )[input_index].sample_id
                                in development_ids,
                            ),
                        )
                        for input_index in range(240 + 1152)
                    ]
                    staged = (
                        _stage_inference(
                            candidate_root=candidate_root,
                            library_manifest=libraries[index + 1],
                            all_features=features[pde],
                            grid=grid,
                            batch_size=int(
                                protocol["inference"]["batch_size"][pde][
                                    libraries[index + 1]["architecture"]
                                ]
                            ),
                            instance_count=240,
                            audit_count=1152,
                            instance_input_ids=tuple(
                                spec.sample_id
                                for spec in specs["instancewise"][pde]
                            ),
                            scratch_root=scratch_root,
                            output_directory=output_directory,
                        )
                        if index + 1 < len(libraries)
                        else None
                    )
                    rows = [future.result() for future in futures]
                    rows.sort(key=lambda row: row["input_index"])
                    Path(current["scratch_path"]).unlink()
                    cell_id = current["cell_id"]
                    ids = tuple(current["candidate_ids"])
                    candidate_ids[cell_id] = ids
                    instance_rows = rows[:240]
                    audit_rows = rows[240:]
                    combined_matrix = np.stack(
                        [row["scores"] for row in rows], axis=1
                    )
                    instance_matrix = combined_matrix[:, :240]
                    matrix = combined_matrix[:, 240:]
                    score_lookup[cell_id] = {
                        method: matrix[method_index]
                        for method_index, method in enumerate(score_methods)
                    }
                    library = candidate["libraries"][cell_id]
                    score_lookup[cell_id]["id_validation"] = np.broadcast_to(
                        np.asarray(
                            [record["id_validation"]["relative_l2"] for record in library["candidates"]],
                            dtype=np.float64,
                        )[None],
                        (1152, 8),
                    )
                    instance_id = np.broadcast_to(
                        np.asarray(
                            [
                                record["id_validation"]["relative_l2"]
                                for record in library["candidates"]
                            ],
                            dtype=np.float64,
                        )[None],
                        (240, 8),
                    )
                    instance_score_path = (
                        output_directory
                        / "instance_score_arrays"
                        / f"{cell_id.replace(':', '_')}.npz"
                    )
                    _write_npz(
                        instance_score_path,
                        schema=np.asarray("r085-instance-score-array-v1"),
                        cell_id=np.asarray(cell_id),
                        input_ids=np.asarray(
                            [row["input_id"] for row in instance_rows]
                        ),
                        candidate_ids=np.asarray(ids),
                        methods=np.asarray(score_methods + ("id_validation",)),
                        scores=np.stack(
                            [instance_matrix[index] for index in range(len(score_methods))]
                            + [instance_id]
                        ),
                    )
                    score_path = output_directory / "audit_score_arrays" / f"{cell_id.replace(':', '_')}.npz"
                    _write_npz(
                        score_path,
                        schema=np.asarray("r085-audit-score-array-v1"),
                        cell_id=np.asarray(cell_id),
                        input_ids=np.asarray(
                            [row["input_id"] for row in audit_rows]
                        ),
                        candidate_ids=np.asarray(ids),
                        methods=np.asarray(score_methods + ("id_validation",)),
                        scores=np.stack(
                            [score_lookup[cell_id][method] for method in score_methods + ("id_validation",)]
                        ),
                    )
                    score_index[cell_id] = {
                        "path": str(score_path.resolve()),
                        "sha256": file_sha256(score_path),
                        "shape": [len(score_methods) + 1, 1152, 8],
                    }
                    for record in current["inference_telemetry"]:
                        inference_rows.append({"cell_id": cell_id, **record})
                    for row in rows:
                        telemetry = row["solver_telemetry"]
                        population = (
                            "instancewise" if row["input_index"] < 240 else "audit"
                        )
                        solver_rows.append(
                            {
                                "cell_id": cell_id,
                                "pde": pde,
                                "input_id": row["input_id"],
                                "input_stratum": row["input_stratum"],
                                "population": population,
                                "diagnostic_method": "propagated_physics",
                                "reference_policy": row[
                                    "primary_reference_policy"
                                ],
                                "total_worker_wall_seconds": row["wall_seconds"],
                                "shared_solver_wall_seconds": telemetry[
                                    "wall_seconds"
                                ],
                                "shared_solver_cpu_seconds": telemetry[
                                    "cpu_seconds"
                                ],
                                "solver_method": telemetry.get("method", "boundary_eliminated_cg"),
                                "solver_iterations": telemetry.get(
                                    "internal_rk4_steps",
                                    telemetry.get("linear_iterations", ""),
                                ),
                            }
                        )
                        arithmetic_telemetry = row[
                            "arithmetic_solver_telemetry"
                        ]
                        if arithmetic_telemetry is not None:
                            solver_rows.append(
                                {
                                    "cell_id": cell_id,
                                    "pde": pde,
                                    "input_id": row["input_id"],
                                    "input_stratum": row["input_stratum"],
                                    "population": population,
                                    "diagnostic_method": (
                                        "arithmetic_propagated_physics"
                                    ),
                                    "reference_policy": arithmetic_telemetry[
                                        "reference_policy"
                                    ],
                                    "total_worker_wall_seconds": (
                                        arithmetic_telemetry["wall_seconds"]
                                    ),
                                    "shared_solver_wall_seconds": (
                                        arithmetic_telemetry["wall_seconds"]
                                    ),
                                    "shared_solver_cpu_seconds": (
                                        arithmetic_telemetry["cpu_seconds"]
                                    ),
                                    "solver_method": arithmetic_telemetry.get(
                                        "method", "boundary_eliminated_cg"
                                    ),
                                    "solver_iterations": arithmetic_telemetry.get(
                                        "internal_rk4_steps",
                                        arithmetic_telemetry.get(
                                            "linear_iterations", ""
                                        ),
                                    ),
                                }
                            )
                        q_rows.append(
                            {
                                "cell_id": cell_id,
                                "input_id": row["input_id"],
                                "input_stratum": row["input_stratum"],
                                "population": population,
                                "q_sha256": row["q_sha256"],
                                "primary_reference_policy": row[
                                    "primary_reference_policy"
                                ],
                                "arithmetic_q_sha256": row[
                                    "arithmetic_q_sha256"
                                ],
                                "centrality_identity_error": row[
                                    "centrality_identity_error"
                                ],
                                "fresh_truth_accessed": False,
                            }
                        )
                        candidate_specific_scores = row[
                            "candidate_specific_scores"
                        ]
                        if candidate_specific_scores is not None:
                            for candidate_index, score in enumerate(
                                candidate_specific_scores
                            ):
                                candidate_specific_rows.append(
                                    {
                                        "cell_id": cell_id,
                                        "pde": pde,
                                        "input_id": row["input_id"],
                                        "input_stratum": row["input_stratum"],
                                        "candidate_id": ids[candidate_index],
                                        "candidate_index": candidate_index,
                                        "candidate_specific_score": float(score),
                                        "confirmatory_evidence": False,
                                        "fresh_truth_accessed": False,
                                    }
                                )
                            for item in row["candidate_specific_telemetry"]:
                                candidate_specific_solver_rows.append(
                                    {
                                        "cell_id": cell_id,
                                        "pde": pde,
                                        "input_id": row["input_id"],
                                        "candidate_id": ids[
                                            int(item["candidate_index"])
                                        ],
                                        "wall_seconds": item["wall_seconds"],
                                        "cpu_seconds": item["cpu_seconds"],
                                        "process_peak_rss_mib": item[
                                            "process_peak_rss_mib"
                                        ],
                                        "internal_rk4_steps_or_linear_iterations": item.get(
                                            "internal_rk4_steps",
                                            item.get("linear_iterations", ""),
                                        ),
                                    }
                                )
                    print(
                        json.dumps(
                            {
                                "event": "r085_audit_cell_complete",
                                "cell_id": cell_id,
                                "completed_cells": index + 1,
                                "pde_cell_count": len(libraries),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    finally:
        for path in scratch_root.glob("*"):
            if path.is_file():
                path.unlink()
        scratch_root.rmdir()

    selectors = tuple(
        dict.fromkeys(
            (
                str(protocol["selectors"]["primary"]),
                *(str(value) for value in protocol["selectors"]["baselines"]),
                *(str(value) for value in protocol["selectors"]["controls"]),
            )
        )
    )
    available = set(score_methods) | {"id_validation", "random_frozen"}
    if not set(selectors).issubset(available):
        raise RuntimeError("R085/R093 selector route references missing scores")
    selection_rows: list[dict[str, Any]] = []
    selector_rows: list[dict[str, Any]] = []
    input_index = {
        pde: {
            spec.sample_id: index for index, spec in enumerate(specs["audit"][pde])
        }
        for pde in ("burgers", "reaction_diffusion")
    }
    for cell_id in sorted(candidate_ids):
        pde = cell_id.split(":", 1)[0]
        ids = candidate_ids[cell_id]
        for panel in input_manifest["audit_panels"][pde]:
            panel_id = panel["panel_id"]
            for budget in (24, 48, 96, 144):
                selected_indices = [input_index[pde][value] for value in panel["budgets"][str(budget)]]
                for selector in selectors:
                    if selector == "random_frozen":
                        digest = hashlib.sha256(
                            f"{canonical_sha256(protocol)}:{cell_id}:{panel_id}:{budget}".encode()
                        ).digest()
                        chosen = int.from_bytes(digest[:8], "big") % 8
                        aggregate = np.ones(8, dtype=np.float64)
                        aggregate[chosen] = 0.0
                    else:
                        aggregate = np.mean(
                            score_lookup[cell_id][selector][selected_indices], axis=0
                        )
                        chosen = min(
                            range(8), key=lambda item: (float(aggregate[item]), ids[item])
                        )
                    ranking = sorted(
                        range(8), key=lambda item: (float(aggregate[item]), ids[item])
                    )
                    ranks = {item: rank + 1 for rank, item in enumerate(ranking)}
                    for candidate_index, identifier in enumerate(ids):
                        selector_rows.append(
                            {
                                "cell_id": cell_id,
                                "audit_panel": panel_id,
                                "audit_budget": budget,
                                "selector": selector,
                                "candidate_id": identifier,
                                "aggregate_audit_score": float(aggregate[candidate_index]),
                                "audit_rank": ranks[candidate_index],
                                "selected": int(candidate_index == chosen),
                            }
                        )
                    selection_rows.append(
                        {
                            "cell_id": cell_id,
                            "pde": pde,
                            "architecture": cell_id.split(":")[1],
                            "replicate": cell_id.split(":")[2],
                            "audit_panel": panel_id,
                            "audit_budget": budget,
                            "selector": selector,
                            "selected_checkpoint": ids[chosen],
                            "selected_candidate_index": chosen,
                            "selection_score": float(aggregate[chosen]),
                            "tie_breaking_rule": "minimum_score_then_lexicographic_candidate_id",
                            "fresh_truth_accessed": False,
                        }
                    )
    if len(selection_rows) != 16 * 8 * 4 * len(selectors):
        raise RuntimeError("R085 frozen route population changed")
    _write_csv(output_directory / "audit_solver_telemetry.csv", solver_rows)
    _write_csv(output_directory / "audit_q_hashes.csv", q_rows)
    _write_csv(output_directory / "audit_inference_telemetry.csv", inference_rows)
    _write_csv(
        output_directory / "development_candidate_specific_scores.csv",
        candidate_specific_rows,
    )
    _write_csv(
        output_directory / "candidate_specific_solver_telemetry.csv",
        candidate_specific_solver_rows,
    )
    _write_csv(output_directory / "selector_scores.csv", selector_rows)
    _write_csv(output_directory / "selected_checkpoint_manifest.csv", selection_rows)
    _write_json(output_directory / "audit_score_index.json", score_index)
    summary = {
        "schema": R085_PRETRUTH_SCHEMA,
        "status": "R085_AUDIT_SELECTIONS_FROZEN_NO_TRUTH",
        "git": git,
        "protocol_canonical_sha256": canonical_sha256(protocol),
        "candidate_artifact": {
            key: value for key, value in candidate.items() if key != "libraries"
        },
        "candidate_bundle_homogeneity_gate": candidate_bundle_gate,
        "evaluation_freeze": {
            "root": evaluation_freeze["root"],
            "manifest_sha256": evaluation_freeze["manifest_sha256"],
            "aggregate_sha256": evaluation_freeze["aggregate_sha256"],
            "git_commit": evaluation_freeze["freeze"]["git"]["commit"],
        },
        "instance_input_count_per_pde": 240,
        "audit_input_count_per_pde": 1152,
        "cell_count": 16,
        "selection_route_count": len(selection_rows),
        "physics_solve_count": len(solver_rows),
        "score_methods": list(score_methods),
        "selection_methods": list(selectors),
        "candidate_specific_development_inputs_per_pde": 12,
        "candidate_specific_score_count": len(candidate_specific_rows),
        "candidate_specific_solve_count": len(candidate_specific_solver_rows),
        "candidate_specific_confirmatory_evidence": False,
        "ensemble_disagreement_route_omitted": True,
        "ensemble_disagreement_reason": (
            "squared ensemble disagreement equals squared mean-centrality "
            "score plus a candidate-independent constant"
        ),
        "centrality_identity_max_abs_ranking_error": max(
            float(row["centrality_identity_error"]) for row in q_rows
        ),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "deployment_q_computed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_directory / "summary.json", summary)
    manifest = _artifact_manifest(output_directory)
    return {
        **summary,
        "artifact_directory": str(output_directory.resolve()),
        "artifact_manifest_sha256": file_sha256(
            output_directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
    }


__all__ = ["R085_PRETRUTH_SCHEMA", "run_r085_pretruth_audit"]
