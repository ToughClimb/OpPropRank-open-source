"""Fail-closed primitives for the prospective R092 sine--Gordon study.

The module deliberately separates truth-blind candidate/audit stages from the
authorized terminal-truth reveal.  It contains no model-selection tuning and
all aggregation rules are read from the frozen protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


PROTOCOL_SCHEMA = "r092-sine-gordon-prospective-protocol-v1"
PROTOCOL_STATUS = "PROTOCOL_FROZEN"
SINE_GORDON_STRATA = ("id", "frequency", "parameter", "combined")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def historical_stratum_counts(population: Mapping[str, Any]) -> dict[str, int]:
    """Resolve an auditable historical population into explicit stratum counts."""

    count = int(population["inputs_per_stratum"])
    if count < 0:
        raise ValueError("historical inputs_per_stratum must be nonnegative")
    requested = population.get("strata", SINE_GORDON_STRATA)
    if not isinstance(requested, Sequence) or isinstance(requested, (str, bytes)):
        raise ValueError("historical strata must be a sequence")
    strata = tuple(str(value) for value in requested)
    if len(set(strata)) != len(strata) or not set(strata).issubset(
        SINE_GORDON_STRATA
    ):
        raise ValueError("historical strata are invalid or duplicated")
    return {
        stratum: count if stratum in strata else 0
        for stratum in SINE_GORDON_STRATA
    }


def write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = -1
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def load_protocol(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        protocol = json.load(stream)
    if not isinstance(protocol, dict):
        raise ValueError("R092 protocol must be a JSON object")
    if protocol.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("unsupported R092 protocol schema")
    if protocol.get("status") != PROTOCOL_STATUS:
        raise ValueError("R092 protocol is not frozen")
    required = {
        "run",
        "candidate_generation",
        "fresh_inputs",
        "diagnostic",
        "truth",
        "metrics",
        "hypotheses",
        "bootstrap",
        "compute",
        "development_evidence",
    }
    missing = required.difference(protocol)
    if missing:
        raise ValueError(f"R092 protocol lacks sections: {sorted(missing)}")
    generation = protocol["candidate_generation"]
    libraries = generation.get("libraries")
    if not isinstance(libraries, list) or len(libraries) != 8:
        raise ValueError("R092 requires exactly eight frozen candidate libraries")
    identifiers = [str(item.get("library_id")) for item in libraries]
    expected = {
        f"sine_gordon:{architecture}:r{replicate}"
        for architecture in ("fno", "cno")
        for replicate in range(1, 5)
    }
    if set(identifiers) != expected or len(set(identifiers)) != 8:
        raise ValueError("R092 library universe changed")
    if protocol["fresh_inputs"].get("truth_allowed_before_reveal") is not False:
        raise ValueError("R092 pre-reveal truth boundary is not closed")
    if int(protocol["bootstrap"].get("replicates", 0)) != 10_000:
        raise ValueError("R092 requires 10,000 frozen bootstrap replicates")
    evidence = protocol["development_evidence"]
    if not isinstance(evidence, list) or len(evidence) < 8:
        raise ValueError("R092 requires the complete development evidence boundary")
    roles = set()
    for record in evidence:
        if not isinstance(record, Mapping) or set(record) != {"role", "path", "sha256"}:
            raise ValueError("R092 development evidence record changed")
        role = str(record["role"])
        path = Path(str(record["path"]))
        digest = str(record["sha256"])
        if role in roles or not path.is_absolute() or len(digest) != 64:
            raise ValueError("R092 development evidence identity is invalid")
        if not path.is_file() or path.is_symlink() or file_sha256(path) != digest:
            raise RuntimeError(f"R092 development evidence changed: {role}")
        roles.add(role)
    required_roles = {
        "gpu_sweep_manifest",
        "gpu_sweep_result",
        "fno_40_epoch_stability",
        "cno_40_epoch_stability",
        "numerical_sanity_manifest",
        "oracle_calibration_seed_1_manifest",
        "oracle_calibration_seed_2_manifest",
        "independent_oracle_manifest",
    }
    if not required_roles.issubset(roles):
        raise ValueError("R092 development evidence roles are incomplete")
    return protocol


def git_state(repository: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip()), "status": status}


def source_records(repository: Path, paths: Sequence[str]) -> list[dict[str, Any]]:
    records = []
    for relative_string in paths:
        relative = Path(relative_string)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe R092 source path: {relative}")
        path = repository / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"R092 source is not a regular file: {relative}")
        records.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    return records


def publish_artifact_manifest(root: Path, *, schema: str) -> dict[str, Any]:
    root = root.resolve(strict=True)
    manifest_path = root / "artifact_manifest.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        raise FileExistsError(manifest_path)
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise RuntimeError(f"R092 artifact contains symlink: {path}")
        relative = path.relative_to(root).as_posix()
        records.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    manifest = {
        "schema": schema,
        "root": str(root),
        "files": records,
        "aggregate_sha256": canonical_sha256(records),
    }
    write_json_exclusive(manifest_path, manifest)
    return {
        **manifest,
        "manifest_sha256": file_sha256(manifest_path),
    }


def verify_artifact(
    root: Path,
    manifest_sha256: str,
    *,
    schema: str,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    manifest_path = root / "artifact_manifest.json"
    if file_sha256(manifest_path) != manifest_sha256:
        raise RuntimeError("R092 artifact manifest authorization mismatch")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    records = manifest.get("files")
    if (
        manifest.get("schema") != schema
        or not isinstance(records, list)
        or canonical_sha256(records) != manifest.get("aggregate_sha256")
    ):
        raise RuntimeError("R092 artifact manifest is invalid")
    declared = set()
    for record in records:
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("unsafe R092 artifact path")
        path = root / relative
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != int(record["bytes"])
            or file_sha256(path) != str(record["sha256"])
        ):
            raise RuntimeError(f"R092 artifact payload changed: {relative}")
        declared.add(relative.as_posix())
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual != declared:
        raise RuntimeError("R092 artifact file set changed")
    return {**manifest, "manifest_sha256": manifest_sha256}


def pair_indices(candidate_count: int) -> tuple[np.ndarray, np.ndarray]:
    if candidate_count < 2:
        raise ValueError("at least two candidates are required")
    return np.triu_indices(candidate_count, k=1)


def strict_pair_accuracy(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Return per-input pair correctness, with exact ties counted incorrect."""

    predicted = np.asarray(scores, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if predicted.shape != reference.shape or predicted.ndim != 2:
        raise ValueError("score and truth matrices must have identical 2-D shape")
    left, right = pair_indices(predicted.shape[1])
    predicted_gap = predicted[:, right] - predicted[:, left]
    truth_gap = reference[:, right] - reference[:, left]
    return (np.sign(predicted_gap) == np.sign(truth_gap)) & (truth_gap != 0.0)


def top1_correct(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    predicted = np.asarray(scores, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if predicted.shape != reference.shape or predicted.ndim != 2:
        raise ValueError("score and truth matrices must have identical 2-D shape")
    return np.argmin(predicted, axis=1) == np.argmin(reference, axis=1)


def clustered_bootstrap_means(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Bootstrap input clusters while retaining all cell/pair dependence."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 1 or array.shape[0] < 2:
        raise ValueError("bootstrap values need at least two input clusters")
    cluster_means = np.mean(array.reshape(array.shape[0], -1), axis=1)
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=np.float64)
    batch = 256
    for start in range(0, replicates, batch):
        stop = min(replicates, start + batch)
        indices = rng.integers(
            0,
            cluster_means.size,
            size=(stop - start, cluster_means.size),
        )
        output[start:stop] = np.mean(cluster_means[indices], axis=1)
    return output


def percentile_interval(samples: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(tuple(samples), dtype=np.float64)
    return float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))


__all__ = [
    "PROTOCOL_SCHEMA",
    "PROTOCOL_STATUS",
    "canonical_sha256",
    "clustered_bootstrap_means",
    "file_sha256",
    "git_state",
    "historical_stratum_counts",
    "load_protocol",
    "pair_indices",
    "percentile_interval",
    "publish_artifact_manifest",
    "source_records",
    "strict_pair_accuracy",
    "top1_correct",
    "verify_artifact",
    "write_json_exclusive",
]
