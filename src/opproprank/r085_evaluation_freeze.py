"""Cryptographic stage freezes for R085 audit, deployment, and truth reveal."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

from opproprank.r085_protocol import (
    canonical_sha256,
    file_sha256,
    load_r085_protocol,
)


R085_EVALUATION_FREEZE_SCHEMA = "r085-evaluation-freeze-v1"
R085_EVALUATION_MANIFEST_SCHEMA = "r085-evaluation-freeze-manifest-v1"
R085_PRETRUTH_BOUNDARY_SCHEMA = "r085-pretruth-boundary-freeze-v1"
R085_AUTHORIZATION_SCHEMA = "r085-truth-reveal-authorization-v1"


_NUMERICAL_PACKAGES = ("numpy", "scipy", "pyamg", "torch")
_NUMERICAL_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "CUBLAS_WORKSPACE_CONFIG",
)


def runtime_environment_fingerprint() -> dict[str, Any]:
    """Describe the numerical runtime that is frozen before OOD evaluation."""

    import torch

    devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "compute_capability": [
                        int(properties.major),
                        int(properties.minor),
                    ],
                    "total_memory_bytes": int(properties.total_memory),
                    "multiprocessor_count": int(properties.multi_processor_count),
                }
            )
    return {
        "schema": "r085-runtime-environment-v1",
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": str(Path(sys.executable).resolve()),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in _NUMERICAL_PACKAGES
        },
        "torch_runtime": {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": int(torch.cuda.device_count()),
            "devices": devices,
        },
        "thread_and_determinism_environment": {
            name: os.environ.get(name) for name in _NUMERICAL_ENVIRONMENT_KEYS
        },
    }


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                dict(value), indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def git_state(repository_root: Path) -> dict[str, Any]:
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


def _artifact_root(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError("R085 artifact root is unsafe")
    return path.resolve(strict=True)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"R085 JSON is not a mapping: {path}")
    return value


def _records(root: Path, relative_paths: Sequence[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for text in relative_paths:
        relative = Path(text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("R085 evaluation source path is unsafe")
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"R085 evaluation source missing: {relative}")
        records.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    if len(records) != len({record["path"] for record in records}):
        raise ValueError("R085 evaluation source list contains duplicates")
    return records


def _verify_evaluation_source_records(
    *,
    frozen_records: Sequence[Mapping[str, Any]],
    current_records: Sequence[Mapping[str, Any]],
    recovery_records: Sequence[Mapping[str, Any]] | None,
) -> bool:
    """Verify exact frozen bytes or an explicitly bound recovery delta."""

    frozen = [dict(record) for record in frozen_records]
    current = [dict(record) for record in current_records]
    if recovery_records is None:
        if current != frozen:
            raise RuntimeError("R085 evaluation source bytes changed")
        return False
    frozen_by_path = {str(record["path"]): record for record in frozen}
    current_by_path = {str(record["path"]): record for record in current}
    recovery_by_path = {
        str(record["path"]): dict(record) for record in recovery_records
    }
    if (
        len(frozen_by_path) != len(frozen)
        or len(current_by_path) != len(current)
        or len(recovery_by_path) != len(recovery_records)
        or set(frozen_by_path) != set(current_by_path)
    ):
        raise RuntimeError("R085 recovery source records contain duplicates")
    changed_paths = {
        path
        for path, observed in current_by_path.items()
        if observed != frozen_by_path[path]
    }
    if changed_paths != set(recovery_by_path):
        raise RuntimeError("R085 recovery source scope changed")
    if any(
        current_by_path[path] != recovery_by_path[path]
        for path in changed_paths
    ):
        raise RuntimeError("R085 recovery source bytes changed")
    return True


def verify_artifact(
    root: Path,
    expected_manifest_sha256: str,
    *,
    expected_schema: str | None = None,
) -> dict[str, Any]:
    """Verify every declared byte and reject undeclared payloads."""

    directory = root.resolve(strict=True)
    manifest_path = directory / "artifact_manifest.json"
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("R085 artifact authorization mismatch")
    manifest = _read_json(manifest_path)
    if expected_schema is not None and manifest.get("schema") != expected_schema:
        raise RuntimeError("R085 artifact manifest schema changed")
    records = manifest.get("files")
    if not isinstance(records, list) or canonical_sha256(records) != manifest.get(
        "aggregate_sha256"
    ):
        raise RuntimeError("R085 artifact aggregate changed")
    declared: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise RuntimeError("R085 artifact record changed")
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R085 artifact path is unsafe")
        payload = directory / relative
        if (
            not payload.is_file()
            or payload.is_symlink()
            or payload.stat().st_size != int(record["bytes"])
            or file_sha256(payload) != str(record["sha256"])
        ):
            raise RuntimeError(f"R085 artifact payload changed: {relative}")
        declared.add(relative.as_posix())
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual != declared:
        raise RuntimeError("R085 artifact file set changed")
    return {
        "root": str(directory),
        "manifest_sha256": expected_manifest_sha256,
        "aggregate_sha256": manifest["aggregate_sha256"],
        "file_count": len(records),
        "schema": manifest.get("schema"),
    }


def _verify_candidate_completion(candidate_root: Path) -> dict[str, Any]:
    result = _read_json(candidate_root.resolve(strict=True) / "result.json")
    terminals = result.get("results")
    if (
        result.get("status") != "R085_CANDIDATES_FROZEN"
        or result.get("library_count_completed") != 16
        or result.get("library_count_failed") != 0
        or result.get("fresh_ood_inputs_used_for_training") is not False
        or result.get("fresh_ood_truth_accessed") is not False
        or not isinstance(terminals, list)
        or len(terminals) != 16
        or any(item.get("status") != "completed" for item in terminals)
    ):
        raise RuntimeError("R085 candidate artifact is not scientifically complete")
    return {
        "result_sha256": file_sha256(candidate_root / "result.json"),
        "library_count_completed": 16,
        "library_count_failed": 0,
        "fresh_ood_truth_accessed": False,
    }


def _publication_manifest(
    directory: Path,
    *,
    schema: str,
) -> dict[str, Any]:
    files = [
        {
            "path": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    manifest = {
        "schema": schema,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": "manifest_written_last",
    }
    _write_json(directory / "artifact_manifest.json", manifest)
    return manifest


def freeze_r085_evaluation(
    *,
    repository_root: Path,
    protocol_path: Path,
    candidate_root: Path,
    candidate_manifest_sha256: str,
    artifacts_root: Path,
    source_paths: Sequence[str],
) -> dict[str, Any]:
    """Freeze code, candidate bytes, and numerical reveal amendments."""

    repository_root = repository_root.resolve(strict=True)
    state = git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError("R085 evaluation freeze requires tracked-clean source")
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    run_prefix = {
        "R087_FRESH_LIBRARY_REPLICATION": "r087",
        "R088_FRESH_INPUT_CONFIRMATION": "r088",
        "R089_FRESH_INPUT_CONFIRMATION": "r089",
        "R090_FRESH_INPUT_CONFIRMATION": "r090",
        "R091_NEW_LIBRARY_REPLICATION": "r091",
        "R093_ROBUST_LIBRARY_REPLICATION": "r093",
    }.get(protocol["run"]["name"], "r085")
    candidate = verify_artifact(
        candidate_root,
        candidate_manifest_sha256,
        expected_schema="r085-candidate-production-manifest-v1",
    )
    candidate_completion = _verify_candidate_completion(candidate_root)
    sources = _records(repository_root, source_paths)
    runtime_environment = runtime_environment_fingerprint()
    amendments = {
        "schema": "r085-evaluation-numerical-amendments-v1",
        "independent_truth_recomputation_maximum_absolute_difference": 1.0e-12,
        "tolerant_pairwise_truth_absolute_tie_tolerance": float(
            protocol["metrics"]["tolerant_oracle_best_absolute"]
        ),
        "pairwise_tolerance_clarification": (
            "the protocol named tolerant pairwise accuracy but omitted a "
            "separate value; before any R085 truth access it is fixed to the "
            "already preregistered tolerant-oracle absolute tolerance"
        ),
        "reaction_diffusion_linear_preconditioner": "pyamg_ruge_stuben_v1",
        "reaction_diffusion_linear_postcheck_roundoff_factor": float(
            protocol["truth"]["reaction_diffusion"].get(
                "linear_postcheck_roundoff_factor",
                64.0,
            )
        ),
        "selected_checkpoint_replay_maximum_absolute_difference": 1.0e-8,
        "random_selector_derivation": (
            "sha256(protocol_canonical_sha256:cell_id:panel_id:budget) "
            "first_8_bytes_big_endian_mod_8"
        ),
        "truth_reveal_requires_separate_committed_authorization": True,
        "scientific_metrics_or_gates_changed": False,
        "fresh_ood_truth_accessed": False,
    }
    root = _artifact_root(artifacts_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = root / f"{run_prefix}_evaluation_freeze_{stamp}_{state['short_commit']}"
    directory.mkdir(exist_ok=False)
    freeze = {
        "schema": R085_EVALUATION_FREEZE_SCHEMA,
        "status": "R085_EVALUATION_FROZEN_BEFORE_OOD_TRUTH",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": state,
        "protocol": {
            "path": protocol_path.relative_to(repository_root).as_posix(),
            "file_sha256": file_sha256(protocol_path),
            "canonical_sha256": canonical_sha256(protocol),
        },
        "candidate_artifact": candidate,
        "candidate_scientific_completion": candidate_completion,
        "source_records": sources,
        "source_aggregate_sha256": canonical_sha256(sources),
        "runtime_environment": runtime_environment,
        "runtime_environment_sha256": canonical_sha256(runtime_environment),
        "numerical_amendments": amendments,
        "fresh_ood_truth_materialized": False,
        "fresh_ood_truth_accessed": False,
    }
    _write_json(directory / "evaluation_freeze.json", freeze)
    _write_json(directory / "numerical_amendments.json", amendments)
    manifest = _publication_manifest(
        directory,
        schema=R085_EVALUATION_MANIFEST_SCHEMA,
    )
    return {
        "directory": str(directory.resolve()),
        "artifact_manifest_sha256": file_sha256(
            directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "git_commit": state["commit"],
        "protocol_canonical_sha256": canonical_sha256(protocol),
        "candidate_artifact_manifest_sha256": candidate_manifest_sha256,
    }


def verify_r085_evaluation_freeze(
    *,
    repository_root: Path,
    protocol_path: Path,
    candidate_root: Path,
    candidate_manifest_sha256: str,
    freeze_root: Path,
    freeze_manifest_sha256: str,
    require_same_commit: bool = True,
    recovery_source_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Authenticate the evaluation boundary against current source bytes."""

    repository_root = repository_root.resolve(strict=True)
    state = git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError("R085 evaluation execution requires clean source")
    artifact = verify_artifact(
        freeze_root,
        freeze_manifest_sha256,
        expected_schema=R085_EVALUATION_MANIFEST_SCHEMA,
    )
    freeze = _read_json(Path(artifact["root"]) / "evaluation_freeze.json")
    if (
        freeze.get("schema") != R085_EVALUATION_FREEZE_SCHEMA
        or freeze.get("status") != "R085_EVALUATION_FROZEN_BEFORE_OOD_TRUTH"
        or freeze.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("R085 evaluation freeze state changed")
    if require_same_commit and state["commit"] != freeze["git"]["commit"]:
        raise RuntimeError("R085 execution commit differs from evaluation freeze")
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    if (
        freeze["protocol"]["file_sha256"] != file_sha256(protocol_path)
        or freeze["protocol"]["canonical_sha256"] != canonical_sha256(protocol)
    ):
        raise RuntimeError("R085 evaluation protocol binding changed")
    candidate = verify_artifact(
        candidate_root,
        candidate_manifest_sha256,
        expected_schema="r085-candidate-production-manifest-v1",
    )
    if candidate != freeze["candidate_artifact"]:
        raise RuntimeError("R085 evaluation candidate binding changed")
    if _verify_candidate_completion(candidate_root) != freeze[
        "candidate_scientific_completion"
    ]:
        raise RuntimeError("R085 candidate scientific completion changed")
    sources = _records(
        repository_root,
        [record["path"] for record in freeze["source_records"]],
    )
    recovery_applied = _verify_evaluation_source_records(
        frozen_records=freeze["source_records"],
        current_records=sources,
        recovery_records=recovery_source_records,
    )
    runtime_environment = runtime_environment_fingerprint()
    if (
        runtime_environment != freeze.get("runtime_environment")
        or canonical_sha256(runtime_environment)
        != freeze.get("runtime_environment_sha256")
    ):
        raise RuntimeError("R085 numerical runtime environment changed")
    return {
        **artifact,
        "freeze": freeze,
        "current_git": state,
        "require_same_commit": require_same_commit,
        "source_recovery_applied": recovery_applied,
    }


def freeze_r085_pretruth_boundary(
    *,
    repository_root: Path,
    protocol_path: Path,
    candidate_root: Path,
    candidate_manifest_sha256: str,
    evaluation_freeze_root: Path,
    evaluation_freeze_manifest_sha256: str,
    pretruth_root: Path,
    pretruth_manifest_sha256: str,
    deployment_root: Path,
    deployment_manifest_sha256: str,
    artifacts_root: Path,
) -> dict[str, Any]:
    """Bind all no-truth stages before a separate reveal authorization."""

    repository_root = repository_root.resolve(strict=True)
    evaluation = verify_r085_evaluation_freeze(
        repository_root=repository_root,
        protocol_path=protocol_path,
        candidate_root=candidate_root,
        candidate_manifest_sha256=candidate_manifest_sha256,
        freeze_root=evaluation_freeze_root,
        freeze_manifest_sha256=evaluation_freeze_manifest_sha256,
        require_same_commit=True,
    )
    pretruth = verify_artifact(
        pretruth_root,
        pretruth_manifest_sha256,
        expected_schema="r085-pretruth-audit-artifact-manifest-v1",
    )
    deployment = verify_artifact(
        deployment_root,
        deployment_manifest_sha256,
        expected_schema="r085-selected-deployment-artifact-manifest-v1",
    )
    pretruth_summary = _read_json(Path(pretruth["root"]) / "summary.json")
    deployment_summary = _read_json(Path(deployment["root"]) / "summary.json")
    if (
        pretruth_summary.get("status")
        != "R085_AUDIT_SELECTIONS_FROZEN_NO_TRUTH"
        or pretruth_summary.get("fresh_truth_accessed") is not False
        or deployment_summary.get("status")
        != "R085_SELECTED_ONLY_DEPLOYMENT_COMPLETE_PRETRUTH"
        or any(
            int(deployment_summary.get(key, -1)) != 0
            for key in (
                "q_compute_count",
                "diagnostic_compute_count",
                "selector_compute_count",
                "reselection_count",
                "truth_compute_count",
            )
        )
        or pretruth_summary.get("git", {}).get("commit")
        != evaluation["freeze"]["git"]["commit"]
        or deployment_summary.get("git", {}).get("commit")
        != evaluation["freeze"]["git"]["commit"]
        or pretruth_summary.get("candidate_artifact", {}).get(
            "artifact_manifest_sha256"
        )
        != candidate_manifest_sha256
        or pretruth_summary.get("evaluation_freeze", {}).get(
            "manifest_sha256"
        )
        != evaluation_freeze_manifest_sha256
        or deployment_summary.get("candidate_manifest_sha256")
        != candidate_manifest_sha256
        or deployment_summary.get("pretruth_manifest_sha256")
        != pretruth_manifest_sha256
        or deployment_summary.get("evaluation_freeze_manifest_sha256")
        != evaluation_freeze_manifest_sha256
    ):
        raise RuntimeError("R085 no-truth boundary validation failed")
    bindings = {
        "candidate": verify_artifact(
            candidate_root,
            candidate_manifest_sha256,
            expected_schema="r085-candidate-production-manifest-v1",
        ),
        "evaluation_freeze": {
            key: evaluation[key]
            for key in (
                "root",
                "manifest_sha256",
                "aggregate_sha256",
                "file_count",
                "schema",
            )
        },
        "pretruth": pretruth,
        "selected_only_deployment": deployment,
    }
    state = git_state(repository_root)
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    run_prefix = {
        "R087_FRESH_LIBRARY_REPLICATION": "r087",
        "R088_FRESH_INPUT_CONFIRMATION": "r088",
        "R089_FRESH_INPUT_CONFIRMATION": "r089",
        "R090_FRESH_INPUT_CONFIRMATION": "r090",
        "R091_NEW_LIBRARY_REPLICATION": "r091",
        "R093_ROBUST_LIBRARY_REPLICATION": "r093",
    }.get(protocol["run"]["name"], "r085")
    root = _artifact_root(artifacts_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = root / f"{run_prefix}_pretruth_boundary_{stamp}_{state['short_commit']}"
    directory.mkdir(exist_ok=False)
    _write_json(directory / "bindings.json", bindings)
    freeze = {
        "schema": R085_PRETRUTH_BOUNDARY_SCHEMA,
        "status": "R085_PRETRUTH_BOUNDARY_FROZEN",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": state,
        "bindings_sha256": file_sha256(directory / "bindings.json"),
        "protocol_canonical_sha256": evaluation["freeze"]["protocol"][
            "canonical_sha256"
        ],
        "fresh_ood_truth_materialized": False,
        "fresh_ood_truth_accessed": False,
        "deployment_q_compute_count": 0,
        "deployment_truth_compute_count": 0,
    }
    _write_json(directory / "pretruth_boundary.json", freeze)
    manifest = _publication_manifest(
        directory,
        schema="r085-pretruth-boundary-manifest-v1",
    )
    return {
        "directory": str(directory.resolve()),
        "artifact_manifest_sha256": file_sha256(
            directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "git_commit": state["commit"],
        "fresh_ood_truth_accessed": False,
    }


__all__ = [
    "R085_AUTHORIZATION_SCHEMA",
    "R085_EVALUATION_FREEZE_SCHEMA",
    "R085_EVALUATION_MANIFEST_SCHEMA",
    "R085_PRETRUTH_BOUNDARY_SCHEMA",
    "freeze_r085_evaluation",
    "freeze_r085_pretruth_boundary",
    "git_state",
    "runtime_environment_fingerprint",
    "verify_artifact",
    "verify_r085_evaluation_freeze",
]
