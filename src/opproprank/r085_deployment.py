"""Capability-isolated selected-checkpoint deployment for R085.

This module intentionally imports no residual, correction, tangent, PDE truth,
or physics-diagnostic implementation.  It can only reconstruct frozen input
descriptors and run allow-listed neural-operator checkpoints.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from opproprank.library_selection_deployment import (
    _load_deployment_checkpoint,
    _predict,
    _retarget,
    canonical_sha256,
    common_features,
    configure_deterministic_inference,
    file_sha256,
    specs_from_manifest,
)
from opproprank.r085_protocol import load_r085_protocol
from opproprank.r085_evaluation_freeze import verify_r085_evaluation_freeze


R085_DEPLOYMENT_SCHEMA = "r085-selected-checkpoint-deployment-v1"
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"deployment JSON payload is invalid: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty deployment table")
    fields = list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_npz(path: Path, **arrays: Any) -> None:
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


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


def _candidate_manifest(
    candidate_root: Path,
    *,
    pde: str,
    architecture: str,
    replicate: str,
) -> dict[str, Any]:
    path = (
        candidate_root
        / "libraries"
        / f"{pde}_{architecture}_{replicate}"
        / "candidate_library_manifest.json"
    )
    value = _read_json(path)
    if (
        value.get("status") != "frozen"
        or value.get("library_id") != f"{pde}:{architecture}:{replicate}"
        or value.get("candidate_count") != 8
        or len(value.get("candidates", ())) != 8
    ):
        raise RuntimeError("R085 deployment candidate manifest changed")
    return value


def _verify_artifact(root: Path, expected_manifest_sha256: str) -> dict[str, Any]:
    directory = root.resolve(strict=True)
    manifest_path = directory / "artifact_manifest.json"
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("deployment artifact authorization mismatch")
    manifest = _read_json(manifest_path)
    records = manifest.get("files")
    if not isinstance(records, list) or canonical_sha256(records) != manifest.get(
        "aggregate_sha256"
    ):
        raise RuntimeError("deployment artifact manifest changed")
    for record in records:
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("deployment artifact path is unsafe")
        path = directory / relative
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != int(record["bytes"])
            or file_sha256(path) != str(record["sha256"])
        ):
            raise RuntimeError(f"deployment artifact payload changed: {relative}")
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != manifest_path
    }
    declared = {str(record["path"]) for record in records}
    if actual != declared:
        raise RuntimeError("deployment artifact file set changed")
    return manifest


def _infer_selected(
    *,
    candidate_root: Path,
    manifest: Mapping[str, Any],
    allowlist: Sequence[str],
    features: np.ndarray,
    grid: int,
    batch_size: int,
) -> tuple[tuple[str, ...], np.ndarray, list[dict[str, Any]]]:
    requested = set(allowlist)
    available = {
        str(record["candidate_id"]): record for record in manifest["candidates"]
    }
    if not requested or not requested <= set(available):
        raise RuntimeError("R085 deployment allowlist changed")
    ordered = tuple(
        str(record["candidate_id"])
        for record in manifest["candidates"]
        if str(record["candidate_id"]) in requested
    )
    pde = str(manifest["pde"])
    architecture = str(manifest["architecture"])
    replicate = str(manifest["replicate"])
    root = candidate_root.resolve(strict=True)
    device = torch.device("cuda:0")
    outputs: list[np.ndarray] = []
    telemetry: list[dict[str, Any]] = []
    for identifier in ordered:
        record = available[identifier]
        checkpoint = Path(str(record["checkpoint_path"])).resolve(strict=True)
        if root not in checkpoint.parents:
            raise RuntimeError("deployment checkpoint escapes candidate artifact")
        model, payload = _load_deployment_checkpoint(
            checkpoint,
            expected_sha256=str(record["checkpoint_sha256"]),
            expected_pde=pde,
            expected_architecture=architecture,
            expected_ensemble=replicate,
        )
        active = _retarget(model, pde=pde, architecture=architecture, grid=grid).to(device)
        values, timing = _predict(
            active,
            np.asarray(features, dtype=np.float32),
            batch_size=batch_size,
            device=device,
        )
        if values.shape != features.shape[:-1]:
            raise RuntimeError("selected checkpoint output shape changed")
        if pde == "burgers":
            hard_error = float(np.max(np.abs(values[:, 0] - features[:, 0, :, 0])))
            task = values[:, -1]
        else:
            boundary = np.concatenate(
                (values[:, 0].ravel(), values[:, -1].ravel(), values[:, :, 0].ravel(), values[:, :, -1].ravel())
            )
            hard_error = float(np.max(np.abs(boundary)))
            task = values
        if hard_error != 0.0 or timing["first_batch_replay_max_abs"] > 1.0e-8:
            raise RuntimeError("selected checkpoint replay/hard constraint failed")
        if int(payload["seed"]) != int(record["seed"]) or int(payload["epoch"]) != int(record["epoch"]):
            raise RuntimeError("selected checkpoint identity changed")
        outputs.append(np.asarray(task, dtype=np.float32))
        telemetry.append(
            {
                "candidate_id": identifier,
                "checkpoint_sha256": record["checkpoint_sha256"],
                "hard_constraint_max_abs": hard_error,
                **timing,
            }
        )
        if active is not model:
            del active
        del model
        torch.cuda.empty_cache()
    return ordered, np.stack(outputs, axis=1), telemetry


def _cell_worker(request: Mapping[str, Any]) -> dict[str, Any]:
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    configure_deterministic_inference()
    started = time.perf_counter()
    candidate_root = Path(str(request["candidate_root"]))
    manifest = _candidate_manifest(
        candidate_root,
        pde=str(request["pde"]),
        architecture=str(request["architecture"]),
        replicate=str(request["replicate"]),
    )
    ordered, outputs, telemetry = _infer_selected(
        candidate_root=candidate_root,
        manifest=manifest,
        allowlist=request["allowlist"],
        features=np.load(str(request["feature_path"]), mmap_mode="r", allow_pickle=False),
        grid=int(request["grid"]),
        batch_size=int(request["batch_size"]),
    )
    output_path = Path(str(request["output_path"]))
    _write_npz(
        output_path,
        schema=np.asarray("r085-selected-task-predictions-v1"),
        cell_id=np.asarray(request["cell_id"]),
        input_ids=np.asarray(request["input_ids"]),
        candidate_ids=np.asarray(ordered),
        task_predictions=outputs,
    )
    return {
        "cell_id": request["cell_id"],
        "status": "completed",
        "allowlisted_candidate_count": len(ordered),
        "allowlisted_candidate_ids": list(ordered),
        "input_count": len(request["input_ids"]),
        "prediction_path": str(output_path.resolve()),
        "prediction_sha256": file_sha256(output_path),
        "telemetry": telemetry,
        "elapsed_seconds": time.perf_counter() - started,
        "q_compute_count": 0,
        "diagnostic_compute_count": 0,
        "selector_compute_count": 0,
        "truth_compute_count": 0,
    }


def run_r085_selected_deployment(
    *,
    repository_root: Path,
    protocol_path: Path,
    candidate_root: Path,
    candidate_manifest_sha256: str,
    pretruth_root: Path,
    pretruth_manifest_sha256: str,
    evaluation_freeze_root: Path,
    evaluation_freeze_manifest_sha256: str,
    output_directory: Path,
) -> dict[str, Any]:
    """Run the frozen union of selected checkpoints with no physics access."""

    started = time.perf_counter()
    if output_directory.exists():
        raise FileExistsError(output_directory)
    for key in THREAD_KEYS:
        if os.environ.get(key) != "1":
            raise RuntimeError("deployment numerical thread limits must equal one")
    if not torch.cuda.is_available():
        raise RuntimeError("R085 deployment requires CUDA")
    _verify_artifact(candidate_root, candidate_manifest_sha256)
    _verify_artifact(pretruth_root, pretruth_manifest_sha256)
    pretruth_summary = _read_json(pretruth_root / "summary.json")
    audited_candidate = pretruth_summary.get("candidate_artifact", {})
    if (
        Path(str(audited_candidate.get("root", ""))).resolve(strict=True)
        != candidate_root.resolve(strict=True)
        or audited_candidate.get("artifact_manifest_sha256")
        != candidate_manifest_sha256
    ):
        raise RuntimeError(
            "deployment candidate artifact differs from the audited artifact"
        )
    repository_root = repository_root.resolve(strict=True)
    git = _git_state(repository_root)
    if git["dirty"]:
        raise RuntimeError("R085 deployment requires tracked-clean source")
    protocol = load_r085_protocol(
        protocol_path,
        repository_root=repository_root,
    )
    evaluation_freeze = verify_r085_evaluation_freeze(
        repository_root=repository_root,
        protocol_path=protocol_path,
        candidate_root=candidate_root,
        candidate_manifest_sha256=candidate_manifest_sha256,
        freeze_root=evaluation_freeze_root,
        freeze_manifest_sha256=evaluation_freeze_manifest_sha256,
        require_same_commit=True,
    )
    if pretruth_summary.get("protocol_canonical_sha256") != canonical_sha256(
        protocol
    ):
        raise RuntimeError("deployment protocol differs from the audited protocol")
    if pretruth_summary.get("git", {}).get("commit") != git["commit"]:
        raise RuntimeError("deployment source commit differs from the audit commit")
    audited_evaluation = pretruth_summary.get("evaluation_freeze", {})
    if (
        audited_evaluation.get("root") != evaluation_freeze["root"]
        or audited_evaluation.get("manifest_sha256")
        != evaluation_freeze["manifest_sha256"]
        or audited_evaluation.get("aggregate_sha256")
        != evaluation_freeze["aggregate_sha256"]
    ):
        raise RuntimeError("deployment evaluation freeze differs from the audit")
    if (
        protocol["fresh_inputs"]["deployment"]["q_allowed"] is not False
        or protocol["fresh_inputs"]["deployment"]["diagnostic_allowed"] is not False
        or protocol["fresh_inputs"]["deployment"]["selector_allowed"] is not False
        or protocol["fresh_inputs"]["deployment"]["reselection_allowed"] is not False
    ):
        raise RuntimeError("R085 deployment capability isolation changed")
    input_manifest = _read_json(pretruth_root / "input_manifest.json")
    specs = specs_from_manifest(input_manifest, population="deployment")
    selections = _read_csv(pretruth_root / "selected_checkpoint_manifest.csv")
    by_cell: dict[str, set[str]] = {}
    for row in selections:
        by_cell.setdefault(row["cell_id"], set()).add(row["selected_checkpoint"])
    selection_methods = tuple(
        dict.fromkeys(
            (
                str(protocol["selectors"]["primary"]),
                *(str(value) for value in protocol["selectors"]["baselines"]),
                *(str(value) for value in protocol["selectors"]["controls"]),
            )
        )
    )
    if (
        len(by_cell) != 16
        or len(selections) != 16 * 8 * 4 * len(selection_methods)
        or {str(row["selector"]) for row in selections}
        != set(selection_methods)
    ):
        raise RuntimeError("R085 deployment route universe changed")
    output_directory.mkdir(parents=True)
    predictions_root = output_directory / "predictions"
    predictions_root.mkdir()
    diagnostic_path = pretruth_root / "resolved_diagnostic_config.json"
    diagnostic = _read_json(diagnostic_path)
    declared_diagnostic = next(
        (
            record
            for record in _read_json(
                pretruth_root / "artifact_manifest.json"
            )["files"]
            if record["path"] == "resolved_diagnostic_config.json"
        ),
        None,
    )
    if (
        declared_diagnostic is None
        or file_sha256(diagnostic_path) != declared_diagnostic["sha256"]
    ):
        raise RuntimeError("deployment diagnostic config is not authenticated")
    features = {
        pde: common_features(pde, specs[pde], diagnostic)
        for pde in ("burgers", "reaction_diffusion")
    }
    scratch_root = Path(
        tempfile.mkdtemp(prefix="r085-deployment-", dir="/dev/shm")
    )
    feature_paths: dict[str, str] = {}
    for pde, array in features.items():
        path = scratch_root / f"{pde}_features.npy"
        with path.open("xb") as stream:
            np.save(stream, np.asarray(array, dtype=np.float32), allow_pickle=False)
        feature_paths[pde] = str(path)
    del features
    requests = []
    for cell_id, allowlist in sorted(by_cell.items()):
        pde, architecture, replicate = cell_id.split(":")
        grid = int(
            protocol["diagnostic"]["common_space"][
                "burgers_points" if pde == "burgers" else "reaction_diffusion_interior_points"
            ]
        )
        requests.append(
            {
                "cell_id": cell_id,
                "pde": pde,
                "architecture": architecture,
                "replicate": replicate,
                "candidate_root": str(candidate_root.resolve()),
                "allowlist": sorted(allowlist),
                "feature_path": feature_paths[pde],
                "grid": grid,
                "batch_size": int(protocol["inference"]["batch_size"][pde][architecture]),
                "input_ids": [spec.sample_id for spec in specs[pde]],
                "output_path": str(predictions_root / f"{cell_id.replace(':', '_')}.npz"),
            }
        )
    results: list[dict[str, Any]] = []
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(
            max_workers=int(protocol["inference"]["parallel_gpu_cells"]),
            mp_context=context,
        ) as executor:
            futures = [executor.submit(_cell_worker, request) for request in requests]
            for future in as_completed(futures):
                results.append(future.result())
    finally:
        for path in scratch_root.glob("*"):
            if path.is_file():
                path.unlink()
        scratch_root.rmdir()
    results.sort(key=lambda item: item["cell_id"])
    route_rows = []
    result_by_cell = {row["cell_id"]: row for row in results}
    for selection in selections:
        result = result_by_cell[selection["cell_id"]]
        if selection["selected_checkpoint"] not in result["allowlisted_candidate_ids"]:
            raise RuntimeError("frozen route checkpoint was not executed")
        route_rows.append(
            {
                **selection,
                "prediction_path": result["prediction_path"],
                "prediction_sha256": result["prediction_sha256"],
                "q_computed": False,
                "diagnostic_computed": False,
                "selector_computed": False,
                "reselection_performed": False,
                "truth_accessed": False,
            }
        )
    _write_csv(output_directory / "executed_routes.csv", route_rows)
    _write_json(output_directory / "cell_results.json", {"results": results})
    summary = {
        "schema": R085_DEPLOYMENT_SCHEMA,
        "status": "R085_SELECTED_ONLY_DEPLOYMENT_COMPLETE_PRETRUTH",
        "cell_count": len(results),
        "route_count": len(route_rows),
        "input_count_per_pde": 960,
        "q_compute_count": 0,
        "diagnostic_compute_count": 0,
        "selector_compute_count": 0,
        "reselection_count": 0,
        "truth_compute_count": 0,
        "elapsed_seconds": time.perf_counter() - started,
        "pretruth_manifest_sha256": pretruth_manifest_sha256,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "git": git,
        "evaluation_freeze_manifest_sha256": (
            evaluation_freeze_manifest_sha256
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    files = [
        {
            "path": path.relative_to(output_directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(output_directory.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    artifact = {
        "schema": "r085-selected-deployment-artifact-manifest-v1",
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": "manifest_written_last",
    }
    _write_json(output_directory / "artifact_manifest.json", artifact)
    return {
        **summary,
        "artifact_directory": str(output_directory.resolve()),
        "artifact_manifest_sha256": file_sha256(output_directory / "artifact_manifest.json"),
        "artifact_aggregate_sha256": artifact["aggregate_sha256"],
    }


__all__ = ["R085_DEPLOYMENT_SCHEMA", "run_r085_selected_deployment"]
