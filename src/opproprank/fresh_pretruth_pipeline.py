"""Truth-free cross-grid diagnostics for the frozen fresh-candidate study.

This module implements the R063/R064 bridge that was intentionally absent
from candidate production:

* materialize the 480 frozen OOD *inputs* without solving either PDE truth;
* replay every frozen checkpoint at the two stress-grid endpoints;
* keep a second, strictly fixed-candidate path by transferring only the
  native-grid outputs;
* compute one mean-candidate linearized physics correction per
  input/cell/grid;
* publish the exact C1/C2 transition domain through
  :mod:`opproprank.confirmatory_statistics`.

No oracle truth is imported or materialized in this module.  The task fields
are stored in an 18-dimensional isometric coordinate system induced by the
two endpoint candidate sets and two truth-free diagnostic estimates.  This
preserves the complete endpoint score vectors (not only their pair gaps)
while avoiding repeated storage of full 2D fields.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RectBivariateSpline
import torch
from torch import nn
import yaml

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    dealiased_product,
    fourier_derivative,
)
from opproprank.confirmatory_statistics import (
    DiagnosticTransitionBundle,
    construct_diagnostic_pair_table,
    write_confirmatory_adjudications,
    write_pretruth_diagnostic_artifact,
)
from opproprank.data import BurgersInputSpec, load_burgers_protocol
from opproprank.fresh_candidates import load_fresh_checkpoint
from opproprank.fresh_protocol import (
    EXPECTED_STRATA,
    FROZEN_PROTOCOL_CANONICAL_SHA256,
    _semantic_burgers_sha256,
    load_fresh_validation_protocol,
)
from opproprank.models import (
    CNO1dTrajectory,
    retarget_cno1d_trajectory,
)
from opproprank.multigrid import periodic_fourier_resample
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    solve_linearized_reaction_diffusion,
)
from opproprank.reaction_diffusion_data import (
    ReactionDiffusionInputSpec,
    load_reaction_diffusion_protocol,
    semantic_descriptor_sha256 as reaction_diffusion_semantic_sha256,
)
from opproprank.secure_artifacts import (
    ensure_real_directory,
    path_lexists,
)
from opproprank.stationary_models import (
    StationaryCNO2d,
    retarget_stationary_cno2d,
)


FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]
TASK_COORDINATE_DIMENSION = 18
PIPELINE_SCHEMA = "fresh-validation-pretruth-pipeline-v1"
INPUT_MANIFEST_SCHEMA = "fresh-validation-input-manifest-v1"
PREDICTION_SCHEMA = "fresh-validation-reinference-predictions-v1"
SOURCE_MANIFEST_SCHEMA = "fresh-validation-pretruth-source-manifest-v1"
INPUT_REPLICATION_SCHEMA = "fresh-validation-input-replication-v1"
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_PREDICTION_BATCH_SIZE = {
    ("burgers", "fno"): 16,
    ("burgers", "cno"): 8,
    ("reaction_diffusion", "fno"): 4,
    ("reaction_diffusion", "cno"): 1,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    data = (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written < 1:
                raise OSError("short write while publishing JSON")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new_npz(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    try:
        remaining = memoryview(buffer.getvalue())
        while remaining:
            written = os.write(descriptor, remaining)
            if written < 1:
                raise OSError("short write while publishing NPZ")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _record_progress(
    output_directory: Path,
    event: str,
    **fields: Any,
) -> None:
    payload = {
        "event": event,
        "utc": _utc_now(),
        **fields,
    }
    data = (
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path = output_directory / "progress.jsonl"
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND,
        0o644,
    )
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written < 1:
                raise OSError("short write while recording progress")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    print(json.dumps(payload, sort_keys=True), flush=True)


def _write_new_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(fieldnames),
            extrasaction="ignore",
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    name: (
                        json.dumps(value, sort_keys=True)
                        if isinstance(value, (list, tuple, dict))
                        else value
                    )
                    for name, value in record.items()
                    if name in fieldnames
                }
            )
        stream.flush()
        os.fsync(stream.fileno())


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    return {
        "commit": commit,
        "short_commit": commit[:12],
        "dirty": bool(status.strip()),
        "porcelain": status.splitlines(),
    }


def _strict_json(path: Path, *, name: str) -> dict[str, Any]:
    with path.open("rb") as stream:
        data = stream.read()

    def reject_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{name} contains duplicate key {key!r}")
            result[key] = value
        return result

    value = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=reject_pairs,
        parse_constant=lambda constant: (_ for _ in ()).throw(
            ValueError(f"{name} contains {constant}")
        ),
    )
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a mapping")
    return value


def _repository_file(repository_root: Path, value: Any, *, name: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or relative == Path(".") or ".." in relative.parts:
        raise ValueError(f"{name} must be a safe repository-relative path")
    resolved = (repository_root / relative).resolve(strict=True)
    try:
        resolved.relative_to(repository_root)
    except ValueError as error:
        raise ValueError(f"{name} escapes the repository") from error
    if not resolved.is_file() or resolved.is_symlink():
        raise ValueError(f"{name} must be a regular non-symlink file")
    return resolved


def _distribution_sha256(path: Path) -> tuple[int, str]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict) or type(value.get("root_seed")) is not int:
        raise ValueError(f"input config has no integer root_seed: {path}")
    root_seed = int(value["root_seed"])
    distribution = dict(value)
    del distribution["root_seed"]
    return root_seed, _canonical_sha256(distribution)


def load_input_replication_protocol(
    path: Path,
    *,
    repository_root: Path,
    base_protocol_path: Path,
    base_protocol: Mapping[str, Any],
    candidate_artifact_directory: Path,
) -> dict[str, Any]:
    """Validate a new-input-only protocol without touching PDE truth."""

    value = _strict_json(path, name="input replication protocol")
    expected_keys = {
        "schema",
        "status",
        "replication_id",
        "base_protocol_path",
        "base_protocol_canonical_sha256",
        "candidate_artifact_directory",
        "candidate_artifact_manifest_sha256",
        "prior_input_manifest_path",
        "prior_input_manifest_sha256",
        "samples_per_stratum",
        "pdes",
        "prohibitions",
    }
    if set(value) != expected_keys:
        raise ValueError("input replication protocol keys changed")
    if (
        value["schema"] != INPUT_REPLICATION_SCHEMA
        or value["status"] != "PRETRUTH_PROTOCOL_FROZEN"
        or value["replication_id"] != "r081_prospective_truth_replication"
        or int(value["samples_per_stratum"]) != 80
    ):
        raise ValueError("input replication protocol identity changed")
    declared_base = _repository_file(
        repository_root,
        value["base_protocol_path"],
        name="base_protocol_path",
    )
    if declared_base != base_protocol_path.resolve(strict=True):
        raise ValueError("input replication base protocol path mismatch")
    canonical = _canonical_sha256(base_protocol)
    if (
        value["base_protocol_canonical_sha256"] != canonical
        or canonical != FROZEN_PROTOCOL_CANONICAL_SHA256
    ):
        raise ValueError("input replication base protocol digest mismatch")
    declared_candidates = Path(
        str(value["candidate_artifact_directory"])
    ).resolve(strict=True)
    if declared_candidates != candidate_artifact_directory.resolve(strict=True):
        raise ValueError("input replication candidate artifact mismatch")
    candidate_manifest = declared_candidates / "artifact_manifest.json"
    if (
        _file_sha256(candidate_manifest)
        != value["candidate_artifact_manifest_sha256"]
    ):
        raise ValueError("input replication candidate manifest digest mismatch")
    prior_manifest = Path(str(value["prior_input_manifest_path"]))
    if (
        not prior_manifest.is_absolute()
        or not prior_manifest.is_file()
        or prior_manifest.is_symlink()
        or _file_sha256(prior_manifest)
        != value["prior_input_manifest_sha256"]
    ):
        raise ValueError("prior input manifest binding mismatch")
    prior = _strict_json(prior_manifest, name="prior input manifest")
    if (
        prior.get("fresh_truth_materialized") is not False
        or prior.get("fresh_truth_accessed") is not False
    ):
        raise ValueError("prior input manifest crosses the pretruth boundary")
    required_prohibitions = {
        "no_truth_access_before_pretruth_freeze_and_authorization",
        "no_input_or_candidate_filtering_after_truth",
        "no_selector_metric_tolerance_or_certificate_change",
        "no_semantic_overlap_with_candidate_training_id_or_prior_reveal_inputs",
    }
    if set(value["prohibitions"]) != required_prohibitions:
        raise ValueError("input replication prohibitions changed")
    pdes = value["pdes"]
    if not isinstance(pdes, dict) or set(pdes) != {
        "burgers",
        "reaction_diffusion",
    }:
        raise ValueError("input replication PDE set changed")
    for pde in ("burgers", "reaction_diffusion"):
        record = pdes[pde]
        if not isinstance(record, dict) or set(record) != {
            "config_path",
            "root_seed",
        }:
            raise ValueError(f"input replication record changed for {pde}")
        new_path = _repository_file(
            repository_root,
            record["config_path"],
            name=f"pdes.{pde}.config_path",
        )
        base_path = _repository_file(
            repository_root,
            base_protocol["inputs"][pde]["config_path"],
            name=f"base inputs.{pde}.config_path",
        )
        new_seed, new_distribution = _distribution_sha256(new_path)
        base_seed, base_distribution = _distribution_sha256(base_path)
        if new_seed != int(record["root_seed"]):
            raise ValueError(f"input replication root seed mismatch for {pde}")
        if new_seed == base_seed:
            raise ValueError(f"input replication did not change the {pde} seed")
        if new_distribution != base_distribution:
            raise ValueError(f"input distribution changed for {pde}")
    return value


def _validate_thread_contract() -> dict[str, str]:
    observed = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    if any(value != "1" for value in observed.values()):
        raise RuntimeError(
            "formal pretruth diagnostics require all BLAS/OpenMP thread "
            "variables to equal one"
        )
    return {name: str(value) for name, value in observed.items()}


def _source_manifest(
    repository_root: Path,
    *,
    candidate_artifact_directory: Path,
    protocol_config_path: Path | None = None,
    input_replication_protocol_path: Path | None = None,
    input_replication: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    relative_sources = [
        (
            "configs/fresh_validation_protocol.yaml"
            if protocol_config_path is None
            else protocol_config_path.resolve(strict=True)
            .relative_to(repository_root)
            .as_posix()
        ),
        "configs/burgers_fresh_validation_data.yaml",
        "configs/reaction_diffusion_fresh_validation_data.yaml",
        "scripts/run_fresh_pretruth_diagnostics.py",
        "src/opproprank/burgers.py",
        "src/opproprank/confirmatory_statistics.py",
        "src/opproprank/data.py",
        "src/opproprank/fresh_candidates.py",
        "src/opproprank/fresh_pretruth_pipeline.py",
        "src/opproprank/fresh_protocol.py",
        "src/opproprank/models.py",
        "src/opproprank/multigrid.py",
        "src/opproprank/reaction_diffusion.py",
        "src/opproprank/reaction_diffusion_data.py",
        "src/opproprank/stationary_models.py",
    ]
    if input_replication_protocol_path is not None:
        relative_sources.append(
            input_replication_protocol_path.resolve(strict=True)
            .relative_to(repository_root)
            .as_posix()
        )
        if input_replication is None:
            raise ValueError("input replication source metadata is missing")
        relative_sources.extend(
            str(input_replication["pdes"][pde]["config_path"])
            for pde in ("burgers", "reaction_diffusion")
        )
    relative_sources = sorted(set(relative_sources))
    source_records = [
        {
            "path": relative,
            "sha256": _file_sha256(repository_root / relative),
        }
        for relative in relative_sources
    ]
    candidate_records = [
        {
            "path": path.name,
            "sha256": _file_sha256(path),
        }
        for path in (
            candidate_artifact_directory / "pipeline_result.json",
            candidate_artifact_directory / "candidate_libraries_manifest.json",
            candidate_artifact_directory / "artifact_manifest.json",
        )
    ]
    return {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "source_files": source_records,
        "candidate_artifact_files": candidate_records,
        "aggregate_sha256": _canonical_sha256(
            {
                "source_files": source_records,
                "candidate_artifact_files": candidate_records,
            }
        ),
    }


def _select_fresh_samples(
    samples_by_split: Mapping[str, Sequence[Any]],
) -> tuple[Any, ...]:
    selected: list[Any] = []
    for stratum in EXPECTED_STRATA:
        values = tuple(samples_by_split[stratum])
        if len(values) != 80:
            raise RuntimeError(
                f"fresh stratum {stratum!r} contains {len(values)} inputs"
            )
        selected.extend(values)
    if len(selected) != 240:
        raise RuntimeError("fresh input count differs from 240")
    identifiers = [sample.sample_id for sample in selected]
    if len(set(identifiers)) != len(identifiers):
        raise RuntimeError("fresh input IDs are not unique")
    return tuple(selected)


def materialize_input_manifest(
    repository_root: Path,
    protocol: Mapping[str, Any],
    *,
    input_replication: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[Any, ...]]]:
    """Materialize descriptors only; no numerical truth solve is reachable."""

    config_paths = {
        pde: (
            protocol["inputs"][pde]["config_path"]
            if input_replication is None
            else input_replication["pdes"][pde]["config_path"]
        )
        for pde in ("burgers", "reaction_diffusion")
    }
    burgers_protocol = load_burgers_protocol(
        repository_root / config_paths["burgers"]
    )
    reaction_protocol = load_reaction_diffusion_protocol(
        repository_root / config_paths["reaction_diffusion"]
    )
    selected_burgers = _select_fresh_samples(
        {
            stratum: burgers_protocol.split(stratum)
            for stratum in EXPECTED_STRATA
        }
    )
    selected_reaction = _select_fresh_samples(
        {
            stratum: reaction_protocol.split(stratum)
            for stratum in EXPECTED_STRATA
        }
    )
    payloads: dict[str, list[dict[str, Any]]] = {}
    for pde, selected, semantic_hash in (
        ("burgers", selected_burgers, _semantic_burgers_sha256),
        (
            "reaction_diffusion",
            selected_reaction,
            reaction_diffusion_semantic_sha256,
        ),
    ):
        records = [
            {
                "sample_id": sample.sample_id,
                "input_stratum": sample.split,
                "descriptor": sample.to_dict(),
                "semantic_sha256": semantic_hash(sample.to_dict()),
            }
            for sample in selected
        ]
        if len({record["semantic_sha256"] for record in records}) != 240:
            raise RuntimeError(f"{pde} fresh semantic descriptors are not unique")
        payloads[pde] = records
    replication_audit: dict[str, Any] | None = None
    if input_replication is not None:
        prior_path = Path(str(input_replication["prior_input_manifest_path"]))
        prior = _strict_json(prior_path, name="prior input manifest")
        overlap_audit: dict[str, Any] = {}
        base_manifests = {
            "burgers": load_burgers_protocol(
                repository_root / protocol["inputs"]["burgers"]["config_path"]
            ),
            "reaction_diffusion": load_reaction_diffusion_protocol(
                repository_root
                / protocol["inputs"]["reaction_diffusion"]["config_path"]
            ),
        }
        semantic_functions = {
            "burgers": _semantic_burgers_sha256,
            "reaction_diffusion": reaction_diffusion_semantic_sha256,
        }
        for pde in ("burgers", "reaction_diffusion"):
            new_hashes = {
                str(record["semantic_sha256"]) for record in payloads[pde]
            }
            prior_hashes = {
                str(record["semantic_sha256"])
                for record in prior["pdes"][pde]
            }
            base_hashes = {
                semantic_functions[pde](sample.to_dict())
                for sample in base_manifests[pde].samples
            }
            prior_overlap = new_hashes & prior_hashes
            candidate_data_overlap = new_hashes & base_hashes
            if prior_overlap or candidate_data_overlap:
                raise RuntimeError(
                    f"{pde} prospective inputs overlap prior/candidate data"
                )
            overlap_audit[pde] = {
                "new_fresh_count": len(new_hashes),
                "prior_reveal_count": len(prior_hashes),
                "candidate_data_descriptor_count": len(base_hashes),
                "prior_reveal_overlap_count": len(prior_overlap),
                "candidate_data_overlap_count": len(candidate_data_overlap),
            }
        replication_audit = {
            "schema": INPUT_REPLICATION_SCHEMA,
            "replication_id": input_replication["replication_id"],
            "input_replication_protocol_sha256": _canonical_sha256(
                input_replication
            ),
            "prior_input_manifest_path": str(prior_path.resolve(strict=True)),
            "prior_input_manifest_sha256": _file_sha256(prior_path),
            "root_seeds": {
                pde: int(input_replication["pdes"][pde]["root_seed"])
                for pde in ("burgers", "reaction_diffusion")
            },
            "semantic_overlap": overlap_audit,
            "truth_accessed": False,
        }
    manifest = {
        "schema": INPUT_MANIFEST_SCHEMA,
        "protocol_canonical_sha256": FROZEN_PROTOCOL_CANONICAL_SHA256,
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "pdes": payloads,
        "aggregate_sha256": _canonical_sha256(payloads),
    }
    if replication_audit is not None:
        manifest["input_replication"] = replication_audit
    return manifest, {
        "burgers": selected_burgers,
        "reaction_diffusion": selected_reaction,
    }


def _burgers_features(
    samples: Sequence[BurgersInputSpec],
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> tuple[Float32Array, FloatArray, FloatArray, FloatArray]:
    initial = np.stack(
        [sample.initial_state(grid.physical_points) for sample in samples]
    )
    viscosity = np.asarray(
        [sample.viscosity for sample in samples],
        dtype=np.float64,
    )
    forcing = np.stack(
        [
            sample.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(time_grid.physical[-1]),
            )
            for sample in samples
        ]
    )
    count = len(samples)
    time_count = time_grid.physical.size
    space_count = grid.num_points
    u0 = np.broadcast_to(
        initial[:, None, :, None],
        (count, time_count, space_count, 1),
    )
    nu = np.broadcast_to(
        viscosity[:, None, None, None],
        (count, time_count, space_count, 1),
    )
    x = np.broadcast_to(
        (grid.physical_points / grid.physical_length)[None, None, :, None],
        (count, time_count, space_count, 1),
    )
    t = np.broadcast_to(
        time_grid.normalized[None, :, None, None],
        (count, time_count, space_count, 1),
    )
    features = np.asarray(
        np.concatenate((u0, nu, forcing[..., None], x, t), axis=-1),
        dtype=np.float32,
    )
    return features, initial, viscosity, forcing


def _reaction_fields(
    samples: Sequence[ReactionDiffusionInputSpec],
    *,
    grid: DirichletGrid2D,
) -> tuple[Float32Array, FloatArray, FloatArray, FloatArray, FloatArray]:
    coefficient = np.stack(
        [
            sample.coefficient(
                grid.physical_points,
                grid.physical_points,
            )
            for sample in samples
        ]
    )
    forcing = np.stack(
        [
            sample.forcing(
                grid.physical_points,
                grid.physical_points,
            )
            for sample in samples
        ]
    )
    linear = np.asarray(
        [sample.reaction_linear for sample in samples],
        dtype=np.float64,
    )
    cubic = np.asarray(
        [sample.reaction_cubic for sample in samples],
        dtype=np.float64,
    )
    count = len(samples)
    size = grid.total_points
    coordinates = grid.physical_points / grid.physical_length
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    features = np.asarray(
        np.concatenate(
            (
                coefficient[..., None],
                forcing[..., None],
                np.broadcast_to(x[None, ..., None], (count, size, size, 1)),
                np.broadcast_to(y[None, ..., None], (count, size, size, 1)),
                np.broadcast_to(
                    linear[:, None, None, None],
                    (count, size, size, 1),
                ),
                np.broadcast_to(
                    cubic[:, None, None, None],
                    (count, size, size, 1),
                ),
            ),
            axis=-1,
        ),
        dtype=np.float32,
    )
    return features, coefficient, forcing, linear, cubic


def _predict_model(
    model: nn.Module,
    features: Float32Array,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[Float32Array, float, float]:
    model.eval()
    outputs: list[Float32Array] = []
    replay_max = 0.0
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch_np = np.ascontiguousarray(
                features[start : start + batch_size]
            )
            batch = torch.from_numpy(batch_np).to(
                device,
                non_blocking=True,
            )
            prediction = model(batch)
            if not bool(torch.isfinite(prediction).all().item()):
                raise FloatingPointError("checkpoint inference is non-finite")
            primary = prediction.detach().cpu().numpy().astype(
                np.float32,
                copy=False,
            )
            if start == 0:
                for _ in range(2):
                    replay = model(batch)
                    replay_max = max(
                        replay_max,
                        float(
                            torch.max(torch.abs(replay - prediction))
                            .detach()
                            .cpu()
                            .item()
                        ),
                    )
            outputs.append(primary)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (
        np.concatenate(outputs, axis=0),
        time.perf_counter() - started,
        replay_max,
    )


def _retarget_model(
    model: nn.Module,
    *,
    pde: str,
    architecture: str,
    grid: int,
) -> nn.Module:
    if architecture == "fno":
        return model
    if pde == "burgers":
        if not isinstance(model, CNO1dTrajectory):
            raise TypeError("Burgers CNO checkpoint has the wrong model type")
        return retarget_cno1d_trajectory(model, spatial_size=grid)
    if not isinstance(model, StationaryCNO2d):
        raise TypeError("reaction-diffusion CNO has the wrong model type")
    return retarget_stationary_cno2d(model, interior_size=grid)


def _candidate_manifest(
    candidate_artifact_directory: Path,
    *,
    pde: str,
    architecture: str,
    ensemble: str,
) -> tuple[dict[str, Any], Path]:
    cell_directory = (
        candidate_artifact_directory
        / "cells"
        / f"{pde}_{architecture}_{ensemble}"
    )
    manifest_path = cell_directory / "candidate_library_manifest.json"
    manifest = _strict_json(manifest_path, name="candidate manifest")
    if (
        manifest.get("pde") != pde
        or manifest.get("architecture") != architecture
        or manifest.get("ensemble") != ensemble
        or manifest.get("candidate_count") != 8
        or len(manifest.get("candidates", ())) != 8
    ):
        raise RuntimeError("candidate cell manifest contract mismatch")
    return manifest, manifest_path


def _infer_cell(
    *,
    candidate_artifact_directory: Path,
    pde: str,
    architecture: str,
    ensemble: str,
    endpoint_features: Mapping[int, Float32Array],
    device: torch.device,
) -> tuple[tuple[str, ...], dict[int, Float32Array], list[dict[str, Any]]]:
    manifest, _ = _candidate_manifest(
        candidate_artifact_directory,
        pde=pde,
        architecture=architecture,
        ensemble=ensemble,
    )
    grids = tuple(sorted(endpoint_features))
    predictions: dict[int, list[Float32Array]] = {
        grid: [] for grid in grids
    }
    records: list[dict[str, Any]] = []
    candidate_ids: list[str] = []
    for candidate in manifest["candidates"]:
        checkpoint = Path(candidate["checkpoint_path"])
        expected_root = candidate_artifact_directory.resolve(strict=True)
        resolved = checkpoint.resolve(strict=True)
        if expected_root not in resolved.parents:
            raise RuntimeError("candidate checkpoint escapes the R062 artifact")
        model, payload = load_fresh_checkpoint(
            resolved,
            expected_sha256=str(candidate["checkpoint_sha256"]),
            expected_pde=pde,
            expected_architecture=architecture,
            expected_ensemble=ensemble,
        )
        candidate_id = str(candidate["candidate_id"])
        if (
            payload["seed"] != candidate["seed"]
            or payload["epoch"] != candidate["epoch"]
        ):
            raise RuntimeError("candidate checkpoint identity mismatch")
        candidate_ids.append(candidate_id)
        for grid in grids:
            active = _retarget_model(
                model,
                pde=pde,
                architecture=architecture,
                grid=grid,
            )
            active = active.to(device)
            values, seconds, replay_error = _predict_model(
                active,
                endpoint_features[grid],
                batch_size=_PREDICTION_BATCH_SIZE[(pde, architecture)],
                device=device,
            )
            expected_output_shape = endpoint_features[grid].shape[:-1]
            if values.shape != expected_output_shape:
                raise RuntimeError(
                    "checkpoint re-inference output shape changed"
                )
            if pde == "burgers":
                hard_error = float(
                    np.max(
                        np.abs(
                            values[:, 0, :]
                            - endpoint_features[grid][:, 0, :, 0]
                        )
                    )
                )
            else:
                boundary = np.concatenate(
                    (
                        values[:, 0, :].reshape(-1),
                        values[:, -1, :].reshape(-1),
                        values[:, :, 0].reshape(-1),
                        values[:, :, -1].reshape(-1),
                    )
                )
                hard_error = float(np.max(np.abs(boundary)))
            if hard_error != 0.0:
                raise RuntimeError(
                    "checkpoint re-inference violated its exact hard constraint"
                )
            if replay_error > 1.0e-8:
                raise RuntimeError(
                    "deterministic inference replay tolerance failed"
                )
            predictions[grid].append(values)
            records.append(
                {
                    "candidate_id": candidate_id,
                    "grid": grid,
                    "seconds": seconds,
                    "seconds_per_sample": seconds / values.shape[0],
                    "first_batch_replay_max_abs": replay_error,
                    "hard_constraint_max_abs": hard_error,
                }
            )
            if active is not model:
                del active
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(set(candidate_ids)) != 8:
        raise RuntimeError("candidate identifiers are not unique")
    stacked = {
        grid: np.stack(values, axis=1).astype(np.float32, copy=False)
        for grid, values in predictions.items()
    }
    return tuple(candidate_ids), stacked, records


def _linear_dirichlet_transfer(
    values: ArrayLike,
    *,
    source_grid: DirichletGrid2D,
    target_grid: DirichletGrid2D,
) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-2:] != (
        source_grid.total_points,
        source_grid.total_points,
    ):
        raise ValueError("Dirichlet transfer source shape mismatch")
    flattened = array.reshape(-1, *array.shape[-2:])
    result = np.empty(
        (
            flattened.shape[0],
            target_grid.total_points,
            target_grid.total_points,
        ),
        dtype=np.float64,
    )
    for index, field in enumerate(flattened):
        interpolator = RectBivariateSpline(
            source_grid.physical_points,
            source_grid.physical_points,
            field,
            kx=1,
            ky=1,
            s=0.0,
        )
        result[index] = interpolator(
            target_grid.physical_points,
            target_grid.physical_points,
            grid=True,
        )
        result[index][target_grid.boundary_mask] = 0.0
    return result.reshape(
        *array.shape[:-2],
        target_grid.total_points,
        target_grid.total_points,
    )


def _task_coordinates(
    q_h: ArrayLike,
    q_H: ArrayLike,
    candidates_h: ArrayLike,
    candidates_H: ArrayLike,
    quadrature_weights: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return a candidate-induced isometry that preserves all pair gaps."""

    left = np.asarray(candidates_h, dtype=np.float64)
    right = np.asarray(candidates_H, dtype=np.float64)
    if left.shape != right.shape or left.shape[0] != 8:
        raise ValueError("transition endpoints require eight matching candidates")
    weights = np.asarray(quadrature_weights, dtype=np.float64).reshape(-1)
    if np.any(weights <= 0.0):
        raise ValueError("task quadrature weights must be positive")
    left_flat = left.reshape(8, -1)
    right_flat = right.reshape(8, -1)
    q_left = np.asarray(q_h, dtype=np.float64).reshape(-1)
    q_right = np.asarray(q_H, dtype=np.float64).reshape(-1)
    if (
        left_flat.shape[1] != weights.size
        or q_left.shape != weights.shape
        or q_right.shape != weights.shape
    ):
        raise ValueError("task fields and quadrature weights disagree")
    root_weights = np.sqrt(weights)
    transition_whitened = np.concatenate(
        (
            left_flat * root_weights,
            right_flat * root_weights,
            (q_left * root_weights)[None, :],
            (q_right * root_weights)[None, :],
        ),
        axis=0,
    )
    _, _, right_transpose = np.linalg.svd(
        transition_whitened,
        full_matrices=False,
    )
    coordinate_basis = right_transpose.T
    active_coordinates = transition_whitened @ coordinate_basis
    transition_coordinates = np.zeros(
        (18, TASK_COORDINATE_DIMENSION),
        dtype=np.float64,
    )
    transition_coordinates[:, : active_coordinates.shape[1]] = (
        active_coordinates
    )
    left_coordinates = transition_coordinates[:8]
    right_coordinates = transition_coordinates[8:16]
    q_left_coordinates = transition_coordinates[16]
    q_right_coordinates = transition_coordinates[17]

    def gaps(q: FloatArray, candidates: FloatArray) -> FloatArray:
        residual = candidates - q[None, :]
        scores = np.einsum("nd,nd->n", residual, residual, optimize=True)
        return np.asarray(
            [
                scores[j] - scores[i]
                for i in range(8)
                for j in range(i + 1, 8)
            ],
            dtype=np.float64,
        )

    full_left_scores = np.einsum(
        "nd,d,nd->n",
        left_flat - q_left[None, :],
        weights,
        left_flat - q_left[None, :],
        optimize=True,
    )
    full_right_scores = np.einsum(
        "nd,d,nd->n",
        right_flat - q_right[None, :],
        weights,
        right_flat - q_right[None, :],
        optimize=True,
    )
    coordinate_left_residual = (
        left_coordinates - q_left_coordinates[None, :]
    )
    coordinate_right_residual = (
        right_coordinates - q_right_coordinates[None, :]
    )
    coordinate_left_scores = np.einsum(
        "nd,nd->n",
        coordinate_left_residual,
        coordinate_left_residual,
        optimize=True,
    )
    coordinate_right_scores = np.einsum(
        "nd,nd->n",
        coordinate_right_residual,
        coordinate_right_residual,
        optimize=True,
    )
    full_left_gaps = np.asarray(
        [
            full_left_scores[j] - full_left_scores[i]
            for i in range(8)
            for j in range(i + 1, 8)
        ]
    )
    full_right_gaps = np.asarray(
        [
            full_right_scores[j] - full_right_scores[i]
            for i in range(8)
            for j in range(i + 1, 8)
        ]
    )
    coordinate_error = max(
        float(np.max(np.abs(coordinate_left_scores - full_left_scores))),
        float(np.max(np.abs(coordinate_right_scores - full_right_scores))),
        float(
            np.max(
                np.abs(
                    gaps(q_left_coordinates, left_coordinates)
                    - full_left_gaps
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    gaps(q_right_coordinates, right_coordinates)
                    - full_right_gaps
                )
            )
        ),
    )
    scale = max(
        1.0,
        float(np.max(np.abs(full_left_scores))),
        float(np.max(np.abs(full_right_scores))),
        float(np.max(np.abs(full_left_gaps))),
        float(np.max(np.abs(full_right_gaps))),
    )
    if coordinate_error > 1.0e-10 * scale:
        raise RuntimeError(
            "candidate-induced task coordinates changed a pair gap"
        )
    return (
        np.asarray(q_left_coordinates, dtype=np.float64),
        np.asarray(q_right_coordinates, dtype=np.float64),
        np.asarray(left_coordinates, dtype=np.float64),
        np.asarray(right_coordinates, dtype=np.float64),
        np.ones(TASK_COORDINATE_DIMENSION, dtype=np.float64),
    )


def _burgers_terminal_weights(grid: PeriodicFourierGrid) -> FloatArray:
    return np.full(
        grid.num_points,
        grid.physical_spacing,
        dtype=np.float64,
    )


def _reaction_field_weights(grid: DirichletGrid2D) -> FloatArray:
    one = np.full(
        grid.total_points,
        grid.physical_spacing,
        dtype=np.float64,
    )
    one[[0, -1]] *= 0.5
    return np.outer(one, one)


def _solve_burgers_tangent_rk4(
    reference: FloatArray,
    *,
    initial_state: FloatArray,
    viscosity: float,
    forcing: FloatArray,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    maximum_internal_step: float,
    cfl_safety: float,
) -> tuple[FloatArray, int]:
    """Integrate the frozen ``tangent_spectral_rk4`` diagnostic.

    Writing the corrected state as ``w=v+delta`` eliminates the time
    derivative of the interpolated reference:

    ``w_t = nu*w_xx - d_x(v*w) + 0.5*d_x(v*v) + f``.

    The reference and forcing are linearly interpolated between frozen
    neural-operator output times.  This is intentionally separate from the
    backward-Euler diagnostic used by the earlier exploratory grid audit.
    """

    expected = (time_grid.physical.size, grid.num_points)
    if reference.shape != expected or forcing.shape != expected:
        raise ValueError("Burgers tangent RK4 arrays have the wrong shape")
    if initial_state.shape != (grid.num_points,):
        raise ValueError("Burgers tangent RK4 initial state has the wrong shape")
    if (
        not maximum_internal_step > 0.0
        or not 0.0 < cfl_safety <= 1.0
    ):
        raise ValueError("Burgers tangent RK4 stability contract is invalid")
    current = np.asarray(initial_state, dtype=np.float64).copy()
    internal_steps = 0
    for output_index in range(time_grid.physical.size - 1):
        interval_start = float(time_grid.physical[output_index])
        interval_end = float(time_grid.physical[output_index + 1])
        interval_span = interval_end - interval_start
        current_time = interval_start

        def interpolate(values: FloatArray, physical_time: float) -> FloatArray:
            fraction = float(
                np.clip(
                    (physical_time - interval_start) / interval_span,
                    0.0,
                    1.0,
                )
            )
            return (
                (1.0 - fraction) * values[output_index]
                + fraction * values[output_index + 1]
            )

        def rhs(state: FloatArray, physical_time: float) -> FloatArray:
            at_reference = interpolate(reference, physical_time)
            at_forcing = interpolate(forcing, physical_time)
            diffusion = viscosity * fourier_derivative(
                state,
                grid,
                order=2,
            )
            linearized_convection = fourier_derivative(
                dealiased_product(at_reference, state, grid),
                grid,
                order=1,
            )
            reference_convection = 0.5 * fourier_derivative(
                dealiased_product(at_reference, at_reference, grid),
                grid,
                order=1,
            )
            return (
                diffusion
                - linearized_convection
                + reference_convection
                + at_forcing
            )

        while current_time < interval_end:
            at_reference = interpolate(reference, current_time)
            maximum_speed = float(np.max(np.abs(at_reference)))
            advective = np.inf
            if maximum_speed > np.finfo(float).tiny:
                advective = (
                    cfl_safety
                    * grid.physical_spacing
                    / maximum_speed
                )
            maximum_wavenumber = float(
                np.max(np.abs(grid.angular_wavenumbers))
            )
            diffusive = np.inf
            if viscosity > 0.0 and maximum_wavenumber > 0.0:
                diffusive = (
                    cfl_safety
                    / (viscosity * maximum_wavenumber**2)
                )
            step = min(
                interval_end - current_time,
                maximum_internal_step,
                advective,
                diffusive,
            )
            if not np.isfinite(step) or step <= 0.0:
                raise FloatingPointError(
                    "Burgers tangent RK4 produced an invalid step"
                )
            half = 0.5 * step
            k1 = rhs(current, current_time)
            k2 = rhs(current + half * k1, current_time + half)
            k3 = rhs(current + half * k2, current_time + half)
            k4 = rhs(current + step * k3, current_time + step)
            current = current + (step / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )
            if not np.all(np.isfinite(current)):
                raise FloatingPointError(
                    "Burgers tangent RK4 estimate became non-finite"
                )
            current_time += step
            if (
                interval_end - current_time
                <= 32.0
                * np.finfo(float).eps
                * max(1.0, abs(interval_end))
            ):
                current_time = interval_end
            internal_steps += 1
    return current, internal_steps


def _solve_burgers_tangent_integrating_factor_rk4(
    reference: FloatArray,
    *,
    initial_state: FloatArray,
    viscosity: float,
    forcing: FloatArray,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    maximum_internal_step: float,
    cfl_safety: float,
) -> tuple[FloatArray, int]:
    """Integrate the tangent diagnostic with a Lawson IFRK4 scheme.

    The diffusion multiplier is applied exactly in Fourier space.  The
    remaining time-dependent affine operator is identical to
    :func:`_solve_burgers_tangent_rk4`, including linear interpolation of the
    frozen reference and forcing and the 2/3-rule product.  Removing only the
    explicit parabolic stability restriction makes the cost depend on the
    configured time step and advective CFL rather than on ``dx**2 / nu``.
    """

    expected = (time_grid.physical.size, grid.num_points)
    if reference.shape != expected or forcing.shape != expected:
        raise ValueError("Burgers tangent IFRK4 arrays have the wrong shape")
    if initial_state.shape != (grid.num_points,):
        raise ValueError(
            "Burgers tangent IFRK4 initial state has the wrong shape"
        )
    if viscosity < 0.0:
        raise ValueError("Burgers tangent IFRK4 viscosity must be nonnegative")
    if (
        not maximum_internal_step > 0.0
        or not 0.0 < cfl_safety <= 1.0
    ):
        raise ValueError("Burgers tangent IFRK4 stability contract is invalid")

    mask = grid.two_thirds_mask
    wavenumbers = grid.angular_wavenumbers
    linear = -viscosity * wavenumbers * wavenumbers
    transformed = np.asarray(
        np.fft.fft(np.asarray(initial_state, dtype=np.float64)),
        dtype=np.complex128,
    )
    internal_steps = 0

    for output_index in range(time_grid.physical.size - 1):
        interval_start = float(time_grid.physical[output_index])
        interval_end = float(time_grid.physical[output_index + 1])
        interval_span = interval_end - interval_start
        current_time = interval_start

        def interpolate(values: FloatArray, physical_time: float) -> FloatArray:
            fraction = float(
                np.clip(
                    (physical_time - interval_start) / interval_span,
                    0.0,
                    1.0,
                )
            )
            return (
                (1.0 - fraction) * values[output_index]
                + fraction * values[output_index + 1]
            )

        def nonlinear_fourier(
            transformed_state: NDArray[np.complex128],
            physical_time: float,
        ) -> NDArray[np.complex128]:
            at_reference = interpolate(reference, physical_time)
            at_forcing = interpolate(forcing, physical_time)
            reference_transformed = np.fft.fft(at_reference) * mask
            reference_filtered = np.fft.ifft(reference_transformed).real
            state_filtered = np.fft.ifft(transformed_state * mask).real
            mixed_product = (
                np.fft.fft(reference_filtered * state_filtered) * mask
            )
            reference_product = (
                np.fft.fft(reference_filtered * reference_filtered) * mask
            )
            return np.asarray(
                -1j * wavenumbers * mixed_product
                + 0.5j * wavenumbers * reference_product
                + np.fft.fft(at_forcing),
                dtype=np.complex128,
            )

        while current_time < interval_end:
            at_reference = interpolate(reference, current_time)
            maximum_speed = float(np.max(np.abs(at_reference)))
            advective = np.inf
            if maximum_speed > np.finfo(float).tiny:
                advective = (
                    cfl_safety
                    * grid.physical_spacing
                    / maximum_speed
                )
            step = min(
                interval_end - current_time,
                maximum_internal_step,
                advective,
            )
            if not np.isfinite(step) or step <= 0.0:
                raise FloatingPointError(
                    "Burgers tangent IFRK4 produced an invalid step"
                )

            half = 0.5 * step
            exponential_half = np.exp(half * linear)
            exponential_full = exponential_half * exponential_half
            n1 = nonlinear_fourier(transformed, current_time)
            stage2 = exponential_half * (transformed + half * n1)
            n2 = nonlinear_fourier(stage2, current_time + half)
            stage3 = exponential_half * transformed + half * n2
            n3 = nonlinear_fourier(stage3, current_time + half)
            stage4 = (
                exponential_full * transformed
                + step * exponential_half * n3
            )
            n4 = nonlinear_fourier(stage4, current_time + step)
            transformed = np.asarray(
                exponential_full * transformed
                + (step / 6.0)
                * (
                    exponential_full * n1
                    + 2.0 * exponential_half * n2
                    + 2.0 * exponential_half * n3
                    + n4
                ),
                dtype=np.complex128,
            )
            if not np.all(np.isfinite(transformed)):
                raise FloatingPointError(
                    "Burgers tangent IFRK4 estimate became non-finite"
                )
            current_time += step
            if (
                interval_end - current_time
                <= 32.0
                * np.finfo(float).eps
                * max(1.0, abs(interval_end))
            ):
                current_time = interval_end
            internal_steps += 1

    current = np.asarray(np.fft.ifft(transformed).real, dtype=np.float64)
    if not np.all(np.isfinite(current)):
        raise FloatingPointError(
            "Burgers tangent IFRK4 terminal state became non-finite"
        )
    return current, internal_steps


def _candidate_reference(
    candidates: FloatArray,
    *,
    policy: str,
) -> tuple[FloatArray, int | None]:
    """Select a deterministic shared state reference for one candidate bundle.

    ``arithmetic_mean`` preserves the frozen R085--R091 implementation.
    ``geometric_medoid`` selects an observed candidate minimizing the sum of
    full-state Euclidean distances.  Uniform grid factors do not affect its
    argmin, and using an observed candidate preserves every exact hard
    constraint already satisfied by the candidate library.
    """

    values = np.asarray(candidates, dtype=np.float64)
    if values.ndim < 2 or values.shape[0] < 1:
        raise ValueError("candidate bundle must contain at least one state")
    if not np.all(np.isfinite(values)):
        raise ValueError("candidate bundle contains non-finite values")
    if policy == "arithmetic_mean":
        return np.asarray(np.mean(values, axis=0), dtype=np.float64), None
    if policy != "geometric_medoid":
        raise ValueError(f"unsupported candidate reference policy: {policy}")
    flattened = values.reshape(values.shape[0], -1)
    # N is small (eight in the formal protocol), while a 2-D trajectory can
    # be large.  Accumulating the upper triangle avoids materializing an
    # N-by-N-by-state tensor in every parallel solver worker.
    totals = np.zeros(values.shape[0], dtype=np.float64)
    for left in range(values.shape[0]):
        for right in range(left + 1, values.shape[0]):
            delta = flattened[left] - flattened[right]
            distance = float(np.sqrt(delta @ delta))
            totals[left] += distance
            totals[right] += distance
    index = int(np.argmin(totals))
    return np.asarray(values[index], dtype=np.float64).copy(), index


def _burgers_estimate(
    candidates: FloatArray,
    *,
    initial_state: FloatArray,
    viscosity: float,
    forcing: FloatArray,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    maximum_internal_step: float,
    cfl_safety: float,
    method: str = "tangent_spectral_rk4",
    reference_policy: str = "arithmetic_mean",
) -> tuple[FloatArray, dict[str, Any]]:
    reference, reference_index = _candidate_reference(
        candidates,
        policy=reference_policy,
    )
    if method == "tangent_spectral_rk4":
        solver = _solve_burgers_tangent_rk4
    elif method == "tangent_integrating_factor_rk4":
        solver = _solve_burgers_tangent_integrating_factor_rk4
    else:
        raise ValueError(f"unsupported Burgers tangent method: {method}")
    estimate, internal_steps = solver(
        reference,
        initial_state=initial_state,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
        maximum_internal_step=maximum_internal_step,
        cfl_safety=cfl_safety,
    )
    return np.asarray(estimate, dtype=np.float64), {
        "internal_rk4_steps": internal_steps,
        "method": method,
        "maximum_internal_step": maximum_internal_step,
        "cfl_safety": cfl_safety,
        "reference_policy": reference_policy,
        "reference_candidate_index": reference_index,
    }


def _reaction_estimate(
    candidates: FloatArray,
    *,
    coefficient: FloatArray,
    forcing: FloatArray,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    relative_tolerance: float,
    maximum_iterations: int,
    reference_policy: str = "arithmetic_mean",
) -> tuple[FloatArray, dict[str, Any]]:
    reference, reference_index = _candidate_reference(
        candidates,
        policy=reference_policy,
    )
    correction = solve_linearized_reaction_diffusion(
        reference,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
        relative_tolerance=relative_tolerance,
        maximum_iterations=maximum_iterations,
    )
    estimate = reference + correction.state
    return np.asarray(estimate, dtype=np.float64), {
        "relative_linear_residual": correction.relative_linear_residual,
        "linear_iterations": correction.iterations,
        "build_wall_seconds": correction.build_wall_seconds,
        "solve_wall_seconds": correction.solve_wall_seconds,
        "reference_policy": reference_policy,
        "reference_candidate_index": reference_index,
    }


def _bundle_mapping(
    *,
    pde: str,
    input_id: str,
    input_stratum: str,
    cell_id: str,
    scenario: str,
    coarse_grid: int,
    fine_grid: int,
    candidate_ids: tuple[str, ...],
    q_h: FloatArray,
    q_H: FloatArray,
    candidates_h: FloatArray,
    candidates_H: FloatArray,
    weights: FloatArray,
) -> dict[str, Any]:
    arrays = _task_coordinates(
        q_h,
        q_H,
        candidates_h,
        candidates_H,
        weights,
    )
    return {
        "pde": pde,
        "input_id": input_id,
        "input_stratum": input_stratum,
        "cell_id": cell_id,
        "scenario": scenario,
        "coarse_grid": coarse_grid,
        "fine_grid": fine_grid,
        "candidate_ids": candidate_ids,
        "diagnostic_task_estimate_h": arrays[0],
        "diagnostic_task_estimate_H": arrays[1],
        "candidate_task_outputs_h": arrays[2],
        "candidate_task_outputs_H": arrays[3],
        "quadrature_weights": arrays[4],
    }


def _burgers_diagnostic_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    grids = tuple(int(value) for value in arguments["grids"])
    common_count = max(grids)
    native_count = min(grids)
    time_grid = TimeGrid.from_physical(arguments["physical_times"])
    physical_length = float(arguments["physical_length"])
    native_candidates = np.asarray(
        arguments["native_candidates"],
        dtype=np.float64,
    )
    common_reinference = np.asarray(
        arguments["common_reinference"],
        dtype=np.float64,
    )
    fixed: dict[int, FloatArray] = {}
    for count in grids:
        fixed[count] = periodic_fourier_resample(
            native_candidates,
            count,
        )
    reinference = {
        native_count: native_candidates,
        common_count: common_reinference,
    }
    q_fixed: dict[int, FloatArray] = {}
    q_reinference: dict[int, FloatArray] = {}
    solve_records: list[dict[str, Any]] = []
    for scenario, values_by_grid, destinations in (
        ("fixed_candidate", fixed, q_fixed),
        ("checkpoint_reinference", reinference, q_reinference),
    ):
        for count, candidates in values_by_grid.items():
            estimate, diagnostics = _burgers_estimate(
                candidates,
                initial_state=np.asarray(
                    arguments["initial"][count],
                    dtype=np.float64,
                ),
                viscosity=float(arguments["viscosity"]),
                forcing=np.asarray(
                    arguments["forcing"][count],
                    dtype=np.float64,
                ),
                grid=PeriodicFourierGrid(
                    num_points=count,
                    physical_length=physical_length,
                ),
                time_grid=time_grid,
                maximum_internal_step=float(
                    arguments["maximum_internal_step"]
                ),
                cfl_safety=float(arguments["cfl_safety"]),
                method=str(
                    arguments.get("method", "tangent_spectral_rk4")
                ),
            )
            destinations[count] = periodic_fourier_resample(
                estimate,
                common_count,
            )
            solve_records.append(
                {
                    "scenario": scenario,
                    "grid": count,
                    **diagnostics,
                }
            )
    common_grid = PeriodicFourierGrid(
        num_points=common_count,
        physical_length=physical_length,
    )
    fixed_common = periodic_fourier_resample(
        native_candidates[:, -1],
        common_count,
    )
    reinference_common = {
        native_count: fixed_common,
        common_count: common_reinference[:, -1],
    }
    weights = _burgers_terminal_weights(common_grid)
    bundles = []
    for coarse, fine in zip(grids[:-1], grids[1:], strict=True):
        bundles.append(
            _bundle_mapping(
                pde="burgers",
                input_id=str(arguments["input_id"]),
                input_stratum=str(arguments["input_stratum"]),
                cell_id=str(arguments["cell_id"]),
                scenario="fixed_candidate",
                coarse_grid=coarse,
                fine_grid=fine,
                candidate_ids=tuple(arguments["candidate_ids"]),
                q_h=q_fixed[coarse],
                q_H=q_fixed[fine],
                candidates_h=fixed_common,
                candidates_H=fixed_common,
                weights=weights,
            )
        )
    bundles.append(
        _bundle_mapping(
            pde="burgers",
            input_id=str(arguments["input_id"]),
            input_stratum=str(arguments["input_stratum"]),
            cell_id=str(arguments["cell_id"]),
            scenario="checkpoint_reinference",
            coarse_grid=native_count,
            fine_grid=common_count,
            candidate_ids=tuple(arguments["candidate_ids"]),
            q_h=q_reinference[native_count],
            q_H=q_reinference[common_count],
            candidates_h=reinference_common[native_count],
            candidates_H=reinference_common[common_count],
            weights=weights,
        )
    )
    return {
        "input_index": int(arguments["input_index"]),
        "bundles": bundles,
        "solve_records": solve_records,
    }


def _reaction_diagnostic_worker(
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    grids = tuple(int(value) for value in arguments["grids"])
    common_count = max(grids)
    native_count = min(grids)
    physical_length = float(arguments["physical_length"])
    native_grid = DirichletGrid2D(
        interior_points=native_count,
        physical_length=physical_length,
    )
    common_grid = DirichletGrid2D(
        interior_points=common_count,
        physical_length=physical_length,
    )
    native_candidates = np.asarray(
        arguments["native_candidates"],
        dtype=np.float64,
    )
    common_reinference = np.asarray(
        arguments["common_reinference"],
        dtype=np.float64,
    )
    fixed: dict[int, FloatArray] = {}
    for count in grids:
        fixed[count] = _linear_dirichlet_transfer(
            native_candidates,
            source_grid=native_grid,
            target_grid=DirichletGrid2D(
                interior_points=count,
                physical_length=physical_length,
            ),
        )
    reinference = {
        native_count: native_candidates,
        common_count: common_reinference,
    }
    q_fixed: dict[int, FloatArray] = {}
    q_reinference: dict[int, FloatArray] = {}
    solve_records: list[dict[str, Any]] = []
    for scenario, values_by_grid, destinations in (
        ("fixed_candidate", fixed, q_fixed),
        ("checkpoint_reinference", reinference, q_reinference),
    ):
        for count, candidates in values_by_grid.items():
            grid = DirichletGrid2D(
                interior_points=count,
                physical_length=physical_length,
            )
            estimate, diagnostics = _reaction_estimate(
                candidates,
                coefficient=np.asarray(
                    arguments["coefficient"][count],
                    dtype=np.float64,
                ),
                forcing=np.asarray(
                    arguments["forcing"][count],
                    dtype=np.float64,
                ),
                reaction_linear=float(arguments["reaction_linear"]),
                reaction_cubic=float(arguments["reaction_cubic"]),
                grid=grid,
                relative_tolerance=float(arguments["relative_tolerance"]),
                maximum_iterations=int(arguments["maximum_iterations"]),
            )
            destinations[count] = _linear_dirichlet_transfer(
                estimate,
                source_grid=grid,
                target_grid=common_grid,
            )
            solve_records.append(
                {
                    "scenario": scenario,
                    "grid": count,
                    **diagnostics,
                }
            )
    fixed_common = _linear_dirichlet_transfer(
        native_candidates,
        source_grid=native_grid,
        target_grid=common_grid,
    )
    reinference_common = {
        native_count: fixed_common,
        common_count: common_reinference,
    }
    weights = _reaction_field_weights(common_grid)
    bundles = []
    for coarse, fine in zip(grids[:-1], grids[1:], strict=True):
        bundles.append(
            _bundle_mapping(
                pde="reaction_diffusion",
                input_id=str(arguments["input_id"]),
                input_stratum=str(arguments["input_stratum"]),
                cell_id=str(arguments["cell_id"]),
                scenario="fixed_candidate",
                coarse_grid=coarse,
                fine_grid=fine,
                candidate_ids=tuple(arguments["candidate_ids"]),
                q_h=q_fixed[coarse],
                q_H=q_fixed[fine],
                candidates_h=fixed_common,
                candidates_H=fixed_common,
                weights=weights,
            )
        )
    bundles.append(
        _bundle_mapping(
            pde="reaction_diffusion",
            input_id=str(arguments["input_id"]),
            input_stratum=str(arguments["input_stratum"]),
            cell_id=str(arguments["cell_id"]),
            scenario="checkpoint_reinference",
            coarse_grid=native_count,
            fine_grid=common_count,
            candidate_ids=tuple(arguments["candidate_ids"]),
            q_h=q_reinference[native_count],
            q_H=q_reinference[common_count],
            candidates_h=reinference_common[native_count],
            candidates_H=reinference_common[common_count],
            weights=weights,
        )
    )
    return {
        "input_index": int(arguments["input_index"]),
        "bundles": bundles,
        "solve_records": solve_records,
    }


def _instantiate_bundle(value: Mapping[str, Any]) -> DiagnosticTransitionBundle:
    return DiagnosticTransitionBundle(
        pde=str(value["pde"]),
        input_id=str(value["input_id"]),
        input_stratum=str(value["input_stratum"]),
        cell_id=str(value["cell_id"]),
        scenario=str(value["scenario"]),
        coarse_grid=int(value["coarse_grid"]),
        fine_grid=int(value["fine_grid"]),
        candidate_ids=tuple(str(item) for item in value["candidate_ids"]),
        diagnostic_task_estimate_h=np.asarray(
            value["diagnostic_task_estimate_h"],
            dtype=np.float64,
        ),
        diagnostic_task_estimate_H=np.asarray(
            value["diagnostic_task_estimate_H"],
            dtype=np.float64,
        ),
        candidate_task_outputs_h=np.asarray(
            value["candidate_task_outputs_h"],
            dtype=np.float64,
        ),
        candidate_task_outputs_H=np.asarray(
            value["candidate_task_outputs_H"],
            dtype=np.float64,
        ),
        quadrature_weights=np.asarray(
            value["quadrature_weights"],
            dtype=np.float64,
        ),
    )


def _prediction_payload(
    *,
    pde: str,
    cell_id: str,
    candidate_ids: tuple[str, ...],
    predictions: Mapping[int, Float32Array],
) -> dict[str, NDArray[Any]]:
    payload: dict[str, NDArray[Any]] = {
        "schema": np.asarray(PREDICTION_SCHEMA),
        "pde": np.asarray(pde),
        "cell_id": np.asarray(cell_id),
        "candidate_ids": np.asarray(candidate_ids, dtype=str),
    }
    for grid, values in sorted(predictions.items()):
        payload[f"grid_{grid}"] = np.asarray(values, dtype=np.float32)
    return payload


def _load_prediction_payload(
    path: Path,
) -> tuple[str, tuple[str, ...], dict[int, Float32Array]]:
    with np.load(path, allow_pickle=False) as archive:
        schema = str(archive["schema"].item())
        if schema != PREDICTION_SCHEMA:
            raise RuntimeError("prediction payload schema mismatch")
        cell_id = str(archive["cell_id"].item())
        candidate_ids = tuple(str(value) for value in archive["candidate_ids"])
        predictions = {
            int(key.removeprefix("grid_")): np.asarray(
                archive[key],
                dtype=np.float32,
            )
            for key in archive.files
            if key.startswith("grid_")
        }
    return cell_id, candidate_ids, predictions


def _environment_record(
    *,
    thread_environment: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "thread_environment": dict(thread_environment),
    }


def run_fresh_pretruth_pipeline(
    *,
    repository_root: Path,
    protocol_config_path: Path,
    candidate_artifact_directory: Path,
    output_directory: Path,
    workers: int,
    input_replication_protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Run and adjudicate the frozen truth-free C1/C2 experiment."""

    started = time.perf_counter()
    stage = "initialization"
    repository_root = repository_root.resolve(strict=True)
    protocol_config_path = protocol_config_path.resolve(strict=True)
    candidate_artifact_directory = candidate_artifact_directory.resolve(
        strict=True
    )
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    git = _git_state(repository_root)
    if git["dirty"]:
        raise RuntimeError("formal pretruth diagnostics require a clean worktree")
    thread_environment = _validate_thread_contract()
    workspace_config = os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )
    if workspace_config != ":4096:8":
        raise RuntimeError("CUBLAS deterministic workspace contract changed")
    protocol = load_fresh_validation_protocol(protocol_config_path)
    input_replication: dict[str, Any] | None = None
    if input_replication_protocol_path is not None:
        input_replication_protocol_path = (
            input_replication_protocol_path.resolve(strict=True)
        )
        input_replication = load_input_replication_protocol(
            input_replication_protocol_path,
            repository_root=repository_root,
            base_protocol_path=protocol_config_path,
            base_protocol=protocol,
            candidate_artifact_directory=candidate_artifact_directory,
        )
    candidate_result = _strict_json(
        candidate_artifact_directory / "pipeline_result.json",
        name="R062 pipeline result",
    )
    if (
        candidate_result.get("status") != "R062_CANDIDATES_FROZEN"
        or candidate_result.get("candidate_count") != 64
        or candidate_result.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("candidate artifact is not a frozen R062 library")
    candidate_aggregate_path = (
        candidate_artifact_directory / "candidate_libraries_manifest.json"
    )
    candidate_aggregate_sha256 = _file_sha256(candidate_aggregate_path)
    declared_aggregate = candidate_result.get(
        "candidate_libraries_manifest"
    )
    if (
        not isinstance(declared_aggregate, Mapping)
        or Path(str(declared_aggregate.get("path"))).resolve(strict=True)
        != candidate_aggregate_path
        or declared_aggregate.get("sha256")
        != candidate_aggregate_sha256
    ):
        raise RuntimeError("R062 candidate aggregate binding mismatch")
    artifact_manifest = _strict_json(
        candidate_artifact_directory / "artifact_manifest.json",
        name="R062 artifact manifest",
    )
    records = artifact_manifest.get("files")
    if (
        artifact_manifest.get("schema")
        != "fresh-validation-candidate-production-artifact-manifest-v1"
        or not isinstance(records, list)
        or artifact_manifest.get("aggregate_sha256")
        != _canonical_sha256(records)
    ):
        raise RuntimeError("R062 artifact manifest records are missing")
    declared_paths = {str(record["path"]) for record in records}
    for record in records:
        path = candidate_artifact_directory / str(record["path"])
        if _file_sha256(path) != record["sha256"]:
            raise RuntimeError("R062 artifact payload digest mismatch")
    actual_paths = {
        path.relative_to(candidate_artifact_directory).as_posix()
        for path in candidate_artifact_directory.rglob("*")
        if path.is_file()
        and path != candidate_artifact_directory / "artifact_manifest.json"
    }
    if actual_paths != declared_paths:
        raise RuntimeError("R062 artifact exact file set mismatch")

    output = Path(os.path.abspath(os.fspath(output_directory)))
    if path_lexists(output):
        raise FileExistsError(output)
    ensure_real_directory(output.parent, create=True)
    output.mkdir()
    try:
        _record_progress(
            output,
            "pipeline_started",
            git_commit=git["commit"],
            workers=workers,
        )
        _write_new_json(
            output / "resolved_config.json",
            {
                "schema": PIPELINE_SCHEMA,
                "status": "running",
                "protocol_canonical_sha256": (
                    FROZEN_PROTOCOL_CANONICAL_SHA256
                ),
                "candidate_artifact_directory": str(
                    candidate_artifact_directory
                ),
                "candidate_library_aggregate_sha256": (
                    candidate_aggregate_sha256
                ),
                "input_replication_protocol_path": (
                    None
                    if input_replication_protocol_path is None
                    else str(input_replication_protocol_path)
                ),
                "input_replication_protocol_sha256": (
                    None
                    if input_replication_protocol_path is None
                    else _file_sha256(input_replication_protocol_path)
                ),
                "git": git,
                "workers": workers,
                "task_coordinate_dimension": TASK_COORDINATE_DIMENSION,
                "fresh_truth_materialized": False,
                "fresh_truth_accessed": False,
                "started_utc": _utc_now(),
            },
        )
        _write_new_json(
            output / "environment.json",
            _environment_record(
                thread_environment=thread_environment,
            ),
        )
        stage = "source_and_input_manifest"
        source_manifest = _source_manifest(
            repository_root,
            candidate_artifact_directory=candidate_artifact_directory,
            protocol_config_path=protocol_config_path,
            input_replication_protocol_path=input_replication_protocol_path,
            input_replication=input_replication,
        )
        _write_new_json(output / "source_manifest.json", source_manifest)
        source_manifest_sha256 = _file_sha256(
            output / "source_manifest.json"
        )
        input_manifest, samples_by_pde = materialize_input_manifest(
            repository_root,
            protocol,
            input_replication=input_replication,
        )
        _write_new_json(output / "input_manifest.json", input_manifest)
        input_manifest_sha256 = _file_sha256(
            output / "input_manifest.json"
        )
        _record_progress(
            output,
            "input_manifest_frozen",
            input_count=480,
            input_manifest_sha256=input_manifest_sha256,
        )

        stage = "input_materialization"
        burgers_grid_counts = tuple(
            int(value) for value in protocol["grids"]["burgers"]["diagnostic"]
        )
        reaction_grid_counts = tuple(
            int(value)
            for value in protocol["grids"]["reaction_diffusion"][
                "diagnostic_interior"
            ]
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
        burgers_fields: dict[int, dict[str, FloatArray]] = {}
        burgers_features: dict[int, Float32Array] = {}
        for count in burgers_grid_counts:
            features, initial, viscosity, forcing = _burgers_features(
                samples_by_pde["burgers"],
                grid=PeriodicFourierGrid(
                    num_points=count,
                    physical_length=float(
                        protocol["grids"]["burgers"]["physical_length"]
                    ),
                ),
                time_grid=time_grid,
            )
            burgers_fields[count] = {
                "initial": initial,
                "viscosity": viscosity,
                "forcing": forcing,
            }
            if count in {
                min(burgers_grid_counts),
                max(burgers_grid_counts),
            }:
                burgers_features[count] = features
        reaction_fields: dict[int, dict[str, FloatArray]] = {}
        reaction_features: dict[int, Float32Array] = {}
        for count in reaction_grid_counts:
            features, coefficient, forcing, linear, cubic = (
                _reaction_fields(
                    samples_by_pde["reaction_diffusion"],
                    grid=DirichletGrid2D(
                        interior_points=count,
                        physical_length=float(
                            protocol["grids"]["reaction_diffusion"][
                                "physical_length"
                            ]
                        ),
                    ),
                )
            )
            reaction_fields[count] = {
                "coefficient": coefficient,
                "forcing": forcing,
                "reaction_linear": linear,
                "reaction_cubic": cubic,
            }
            if count in {
                min(reaction_grid_counts),
                max(reaction_grid_counts),
            }:
                reaction_features[count] = features

        stage = "checkpoint_reinference"
        predictions_directory = output / "predictions"
        predictions_directory.mkdir()
        inference_records: list[dict[str, Any]] = []
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if device.type != "cuda":
            raise RuntimeError("formal checkpoint re-inference requires CUDA")
        torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        cells = [
            (str(cell["pde"]), str(cell["architecture"]), str(cell["ensemble"]))
            for cell in protocol["candidates"]["cells"]
        ]
        prediction_records: list[dict[str, Any]] = []
        for pde, architecture, ensemble in cells:
            cell_id = f"{pde}:{architecture}:{ensemble}"
            endpoint_features = (
                burgers_features
                if pde == "burgers"
                else reaction_features
            )
            candidate_ids, predictions, records_for_cell = _infer_cell(
                candidate_artifact_directory=candidate_artifact_directory,
                pde=pde,
                architecture=architecture,
                ensemble=ensemble,
                endpoint_features=endpoint_features,
                device=device,
            )
            prediction_path = (
                predictions_directory
                / f"{pde}_{architecture}_{ensemble}.npz"
            )
            _write_new_npz(
                prediction_path,
                _prediction_payload(
                    pde=pde,
                    cell_id=cell_id,
                    candidate_ids=candidate_ids,
                    predictions=predictions,
                ),
            )
            prediction_records.append(
                {
                    "cell_id": cell_id,
                    "path": prediction_path.name,
                    "sha256": _file_sha256(prediction_path),
                    "bytes": prediction_path.stat().st_size,
                }
            )
            inference_records.extend(
                {"cell_id": cell_id, **record}
                for record in records_for_cell
            )
            _record_progress(
                output,
                "cell_reinference_completed",
                cell_id=cell_id,
                prediction_sha256=prediction_records[-1]["sha256"],
            )
        _write_new_json(
            output / "prediction_manifest.json",
            {
                "schema": PREDICTION_SCHEMA,
                "records": prediction_records,
                "aggregate_sha256": _canonical_sha256(
                    prediction_records
                ),
                "inference_records": inference_records,
                "fresh_truth_materialized": False,
                "fresh_truth_accessed": False,
            },
        )

        stage = "physics_diagnostics"
        bundle_values: list[DiagnosticTransitionBundle] = []
        solve_records: list[dict[str, Any]] = []
        context = multiprocessing.get_context("spawn")
        for pde, architecture, ensemble in cells:
            cell_id = f"{pde}:{architecture}:{ensemble}"
            prediction_path = (
                predictions_directory
                / f"{pde}_{architecture}_{ensemble}.npz"
            )
            loaded_cell, candidate_ids, predictions = (
                _load_prediction_payload(prediction_path)
            )
            if loaded_cell != cell_id:
                raise RuntimeError("prediction cell identity mismatch")
            samples = samples_by_pde[pde]
            arguments: list[dict[str, Any]] = []
            if pde == "burgers":
                grids = burgers_grid_counts
                native = min(grids)
                common = max(grids)
                for index, sample in enumerate(samples):
                    arguments.append(
                        {
                            "input_index": index,
                            "input_id": sample.sample_id,
                            "input_stratum": sample.split,
                            "cell_id": cell_id,
                            "candidate_ids": candidate_ids,
                            "grids": grids,
                            "physical_times": time_grid.physical,
                            "physical_length": float(
                                protocol["grids"]["burgers"][
                                    "physical_length"
                                ]
                            ),
                            "native_candidates": predictions[native][index],
                            "common_reinference": predictions[common][index],
                            "initial": {
                                grid: burgers_fields[grid]["initial"][index]
                                for grid in grids
                            },
                            "viscosity": burgers_fields[native]["viscosity"][
                                index
                            ],
                            "forcing": {
                                grid: burgers_fields[grid]["forcing"][index]
                                for grid in grids
                            },
                            "maximum_internal_step": protocol["solvers"][
                                "burgers_diagnostic"
                            ]["maximum_internal_step"],
                            "cfl_safety": protocol["solvers"][
                                "burgers_diagnostic"
                            ]["cfl_safety"],
                            "method": protocol["solvers"][
                                "burgers_diagnostic"
                            ].get("method", "tangent_spectral_rk4"),
                        }
                    )
                worker = _burgers_diagnostic_worker
            else:
                grids = reaction_grid_counts
                native = min(grids)
                common = max(grids)
                for index, sample in enumerate(samples):
                    arguments.append(
                        {
                            "input_index": index,
                            "input_id": sample.sample_id,
                            "input_stratum": sample.split,
                            "cell_id": cell_id,
                            "candidate_ids": candidate_ids,
                            "grids": grids,
                            "physical_length": float(
                                protocol["grids"]["reaction_diffusion"][
                                    "physical_length"
                                ]
                            ),
                            "native_candidates": predictions[native][index],
                            "common_reinference": predictions[common][index],
                            "coefficient": {
                                grid: reaction_fields[grid]["coefficient"][
                                    index
                                ]
                                for grid in grids
                            },
                            "forcing": {
                                grid: reaction_fields[grid]["forcing"][index]
                                for grid in grids
                            },
                            "reaction_linear": reaction_fields[native][
                                "reaction_linear"
                            ][index],
                            "reaction_cubic": reaction_fields[native][
                                "reaction_cubic"
                            ][index],
                            "relative_tolerance": protocol["solvers"][
                                "reaction_diffusion_diagnostic"
                            ]["linear_relative_tolerance"],
                            "maximum_iterations": protocol["solvers"][
                                "reaction_diffusion_diagnostic"
                            ]["maximum_linear_iterations"],
                        }
                    )
                worker = _reaction_diagnostic_worker
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=context,
            ) as executor:
                results = list(executor.map(worker, arguments, chunksize=1))
            if [result["input_index"] for result in results] != list(
                range(240)
            ):
                raise RuntimeError("diagnostic worker result order changed")
            for result in results:
                bundle_values.extend(
                    _instantiate_bundle(value)
                    for value in result["bundles"]
                )
                solve_records.extend(
                    {
                        "pde": pde,
                        "cell_id": cell_id,
                        "input_index": result["input_index"],
                        **record,
                    }
                    for record in result["solve_records"]
                )
            _record_progress(
                output,
                "cell_physics_diagnostics_completed",
                cell_id=cell_id,
                input_count=len(results),
                bundle_count=sum(
                    len(result["bundles"]) for result in results
                ),
            )
        _write_new_json(
            output / "solver_diagnostics.json",
            {
                "schema": "fresh-validation-solver-diagnostics-v1",
                "records": solve_records,
                "maximum_reaction_diffusion_relative_linear_residual": max(
                    float(record["relative_linear_residual"])
                    for record in solve_records
                    if record["pde"] == "reaction_diffusion"
                ),
                "fresh_truth_materialized": False,
                "fresh_truth_accessed": False,
            },
        )

        stage = "pretruth_freeze"
        pretruth_directory = write_pretruth_diagnostic_artifact(
            output_directory=output / "pretruth",
            bundles=bundle_values,
            protocol_canonical_sha256=FROZEN_PROTOCOL_CANONICAL_SHA256,
            git_commit=git["commit"],
            source_manifest_sha256=source_manifest_sha256,
            input_manifest_sha256=input_manifest_sha256,
            candidate_library_aggregate_sha256=(
                candidate_aggregate_sha256
            ),
        )
        pretruth_manifest_sha256 = _file_sha256(
            pretruth_directory / "artifact_manifest.json"
        )
        _record_progress(
            output,
            "pretruth_frozen",
            bundle_count=len(bundle_values),
            pretruth_artifact_manifest_sha256=(
                pretruth_manifest_sha256
            ),
        )
        stage = "confirmatory_adjudication"
        fixed_table = construct_diagnostic_pair_table(
            pretruth_directory,
            scenario="fixed_candidate",
            expected_pretruth_artifact_sha256=(
                pretruth_manifest_sha256
            ),
        )
        reinference_table = construct_diagnostic_pair_table(
            pretruth_directory,
            scenario="checkpoint_reinference",
            expected_pretruth_artifact_sha256=(
                pretruth_manifest_sha256
            ),
        )
        c1_path, c2_path, _adjudication_manifest_path = (
            write_confirmatory_adjudications(
                output_directory=output / "adjudication",
                c1_table=fixed_table,
                c2_table=reinference_table,
            )
        )
        c1 = _strict_json(
            c1_path,
            name="C1 adjudication",
        )
        c2 = _strict_json(
            c2_path,
            name="C2 adjudication",
        )
        fixed_csv_fields = (
            "pde",
            "input_id",
            "input_stratum",
            "cell_id",
            "coarse_grid",
            "fine_grid",
            "pair_id",
            "gap_h",
            "gap_H",
            "diagnostic_label_tolerance_hH",
            "diagnostic_label_h",
            "diagnostic_label_H",
            "either_endpoint_non_tie",
            "diagnostic_flip",
            "pair_margin_h",
            "actual_gap_change",
        )
        reinference_csv_fields = (
            *fixed_csv_fields,
            "first_order_gap_drift",
            "linearization_remainder",
            "rank_active_fragility",
            "inverse_margin",
            "total_candidate_drift_norm",
            "directed_crossing_score",
        )
        _write_new_csv(
            output / "fixed_candidate_convergence.csv",
            fixed_table.pair_records,
            fieldnames=fixed_csv_fields,
        )
        _write_new_csv(
            output / "reinference_drift.csv",
            reinference_table.pair_records,
            fieldnames=reinference_csv_fields,
        )
        _write_new_csv(
            output / "fixed_candidate_cell_summary.csv",
            c1.get("cell_results", []),
            fieldnames=(
                "pde",
                "cell_id",
                "coarse_grid",
                "fine_grid",
                "top1_flip_count",
                "non_tie_pair_count",
                "non_tie_pair_flip_count",
                "non_tie_pair_flip_rate",
                "input_event_count",
                "input_event_rate",
                "input_event_one_sided_95_upper",
                "valid_discrepancy_inputs",
                "excluded_all_tie_inputs",
                "gap_discrepancy_median",
                "gap_discrepancy_p95",
            ),
        )
        exported_tables = {
            name: _file_sha256(output / name)
            for name in (
                "fixed_candidate_convergence.csv",
                "reinference_drift.csv",
                "fixed_candidate_cell_summary.csv",
            )
        }
        result = {
            "schema": PIPELINE_SCHEMA,
            "status": "R064_PRETRUTH_ADJUDICATED",
            "artifact_directory": str(output),
            "protocol_canonical_sha256": FROZEN_PROTOCOL_CANONICAL_SHA256,
            "candidate_library_aggregate_sha256": (
                candidate_aggregate_sha256
            ),
            "input_replication_protocol_sha256": (
                None
                if input_replication_protocol_path is None
                else _file_sha256(input_replication_protocol_path)
            ),
            "input_manifest_sha256": input_manifest_sha256,
            "source_manifest_sha256": source_manifest_sha256,
            "pretruth_artifact_manifest_sha256": (
                pretruth_manifest_sha256
            ),
            "adjudication_artifact_manifest_sha256": _file_sha256(
                _adjudication_manifest_path
            ),
            "c1_status": c1["status"],
            "c2_status": c2["status"],
            "exported_table_sha256": exported_tables,
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "completed_utc": _utc_now(),
        }
        ending_git = _git_state(repository_root)
        if ending_git != git:
            raise RuntimeError("git state changed during formal pretruth run")
        ending_source = _source_manifest(
            repository_root,
            candidate_artifact_directory=candidate_artifact_directory,
            protocol_config_path=protocol_config_path,
            input_replication_protocol_path=input_replication_protocol_path,
            input_replication=input_replication,
        )
        if ending_source != source_manifest:
            raise RuntimeError("source bytes changed during formal pretruth run")
        for record in records:
            path = candidate_artifact_directory / str(record["path"])
            if _file_sha256(path) != record["sha256"]:
                raise RuntimeError(
                    "R062 artifact changed during formal pretruth run"
                )
        _write_new_json(output / "pipeline_result.json", result)
        _record_progress(
            output,
            "pipeline_completed",
            c1_status=c1["status"],
            c2_status=c2["status"],
            elapsed_seconds=result["elapsed_seconds"],
        )
        return result
    except BaseException as error:
        failure = {
            "schema": PIPELINE_SCHEMA,
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "failed_utc": _utc_now(),
        }
        if not path_lexists(output / "pipeline_failure.json"):
            _write_new_json(output / "pipeline_failure.json", failure)
        raise


__all__ = [
    "INPUT_MANIFEST_SCHEMA",
    "PIPELINE_SCHEMA",
    "PREDICTION_SCHEMA",
    "TASK_COORDINATE_DIMENSION",
    "_burgers_diagnostic_worker",
    "_linear_dirichlet_transfer",
    "_reaction_diagnostic_worker",
    "_task_coordinates",
    "load_input_replication_protocol",
    "materialize_input_manifest",
    "run_fresh_pretruth_pipeline",
]
