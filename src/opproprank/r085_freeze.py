"""Immutable protocol freeze and verification for R085."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from importlib.metadata import version as package_version
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import opproprank.library as library_module
from opproprank.r085_protocol import (
    canonical_sha256,
    file_sha256,
    load_r085_protocol,
)


R085_FREEZE_SCHEMA = "r085-protocol-freeze-v1"
R085_FREEZE_MANIFEST_SCHEMA = "r085-protocol-freeze-artifact-manifest-v1"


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


def _source_records(
    repository_root: Path,
    relative_paths: Sequence[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative_text in relative_paths:
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("R085 freeze source path is unsafe")
        path = repository_root / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"R085 freeze source is missing or unsafe: {relative}")
        records.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    if len({record["path"] for record in records}) != len(records):
        raise ValueError("R085 freeze source list contains duplicates")
    return records


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    library_module._exclusive_json_write(path, dict(value))


def freeze_r085_protocol(
    *,
    repository_root: Path,
    protocol_path: Path,
    artifacts_root: Path,
    source_paths: Sequence[str],
    supplemental_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    repository_root = repository_root.resolve(strict=True)
    state = git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError("R085 formal protocol freeze requires tracked-clean git")
    protocol = load_r085_protocol(
        protocol_path,
        repository_root=repository_root,
    )
    if protocol["status"] != "PROTOCOL_FROZEN":
        raise RuntimeError("R085 protocol status must be PROTOCOL_FROZEN")
    if repository_root != Path(
        str(protocol["execution"]["repository_worktree"])
    ).resolve():
        raise RuntimeError("R085 protocol freeze is running from the wrong worktree")
    if artifacts_root.resolve() != Path(
        str(protocol["execution"]["artifacts_root"])
    ).resolve():
        raise RuntimeError("R085 protocol freeze artifacts root changed")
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
    directory = root / f"{run_prefix}_protocol_{stamp}_{state['short_commit']}"
    directory.mkdir(exist_ok=False)

    protocol_bytes = protocol_path.read_bytes()
    library_module._publish_new_bytes(directory / "protocol.yaml", protocol_bytes)
    sources = _source_records(repository_root, source_paths)
    freeze = {
        "schema": R085_FREEZE_SCHEMA,
        "status": "R085_PROTOCOL_FROZEN",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": state,
        "protocol": {
            "path": protocol_path.relative_to(repository_root).as_posix(),
            "file_sha256": file_sha256(protocol_path),
            "canonical_sha256": canonical_sha256(protocol),
            "value": protocol,
        },
        "source_records": sources,
        "source_aggregate_sha256": canonical_sha256(sources),
        "supplemental_evidence": dict(supplemental_evidence or {}),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"
            ),
        },
        "fresh_ood_inputs_materialized": False,
        "fresh_ood_truth_accessed": False,
        "candidate_libraries_trained": False,
    }
    _write_json(directory / "protocol_frozen.json", freeze)
    summary = {
        "schema": "r085-protocol-freeze-summary-v1",
        "status": "R085_PROTOCOL_FROZEN",
        "protocol_sha256": freeze["protocol"]["canonical_sha256"],
        "git_commit": state["commit"],
        "source_file_count": len(sources),
        "source_aggregate_sha256": freeze["source_aggregate_sha256"],
        "fresh_ood_truth_accessed": False,
    }
    _write_json(directory / "summary.json", summary)
    payloads = []
    for name in ("protocol.yaml", "protocol_frozen.json", "summary.json"):
        path = directory / name
        payloads.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    manifest = {
        "schema": R085_FREEZE_MANIFEST_SCHEMA,
        "files": payloads,
        "aggregate_sha256": canonical_sha256(payloads),
        "publication_rule": "manifest_written_last",
    }
    manifest_path = directory / "artifact_manifest.json"
    _write_json(manifest_path, manifest)
    return {
        "directory": str(directory.resolve()),
        "artifact_manifest_path": str(manifest_path.resolve()),
        "artifact_manifest_sha256": file_sha256(manifest_path),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "protocol_canonical_sha256": freeze["protocol"]["canonical_sha256"],
        "git_commit": state["commit"],
    }


def verify_r085_protocol_freeze(
    *,
    repository_root: Path,
    protocol_path: Path,
    freeze_directory: Path,
    expected_manifest_sha256: str,
) -> dict[str, Any]:
    current_git = git_state(repository_root)
    if current_git["dirty"]:
        raise RuntimeError("R085 execution requires tracked-clean frozen source")
    directory = freeze_directory.resolve(strict=True)
    manifest_path = directory / "artifact_manifest.json"
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("R085 protocol-freeze manifest authorization mismatch")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema") != R085_FREEZE_MANIFEST_SCHEMA:
        raise RuntimeError("R085 protocol-freeze manifest schema mismatch")
    observed = []
    for record in manifest["files"]:
        path = directory / str(record["path"])
        current = {
            "path": str(record["path"]),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        if current != record:
            raise RuntimeError("R085 protocol-freeze payload digest mismatch")
        observed.append(current)
    if canonical_sha256(observed) != manifest["aggregate_sha256"]:
        raise RuntimeError("R085 protocol-freeze aggregate digest mismatch")
    with (directory / "protocol_frozen.json").open("r", encoding="utf-8") as stream:
        freeze = json.load(stream)
    if freeze.get("schema") != R085_FREEZE_SCHEMA or freeze.get("status") != "R085_PROTOCOL_FROZEN":
        raise RuntimeError("R085 protocol freeze state mismatch")
    if current_git["commit"] != freeze["git"]["commit"]:
        raise RuntimeError("R085 execution commit differs from protocol freeze")
    observed_environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": package_version("scipy"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if observed_environment != freeze["environment"]:
        raise RuntimeError("R085 execution environment differs from protocol freeze")
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    if (
        freeze["protocol"]["file_sha256"] != file_sha256(protocol_path)
        or freeze["protocol"]["canonical_sha256"] != canonical_sha256(protocol)
        or freeze["protocol"]["value"] != protocol
    ):
        raise RuntimeError("R085 current protocol differs from frozen bytes")
    current_sources = _source_records(
        repository_root,
        [record["path"] for record in freeze["source_records"]],
    )
    if current_sources != freeze["source_records"]:
        raise RuntimeError("R085 frozen source bytes changed")
    return {
        "directory": str(directory),
        "artifact_manifest_sha256": expected_manifest_sha256,
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "protocol_canonical_sha256": freeze["protocol"]["canonical_sha256"],
        "git": freeze["git"],
        "source_records": freeze["source_records"],
        "source_aggregate_sha256": freeze["source_aggregate_sha256"],
        "supplemental_evidence": freeze["supplemental_evidence"],
        "verified_execution_git": current_git,
    }


__all__ = [
    "R085_FREEZE_MANIFEST_SCHEMA",
    "R085_FREEZE_SCHEMA",
    "freeze_r085_protocol",
    "git_state",
    "verify_r085_protocol_freeze",
]
