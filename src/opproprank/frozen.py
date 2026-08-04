"""Strict two-phase freezing and evaluation for Burgers OOD selection.

Phase 1 consumes a prediction bundle that contains no truth-like payload,
runs every frozen selector, and writes an immutable JSON selection artifact
plus a SHA-256 sidecar. Phase 2 validates and deterministically replays that
selection before it opens a separate truth-only bundle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
import hashlib
import io
import json
from numbers import Real
import os
from pathlib import Path
import secrets
import stat
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import yaml

import opproprank.library as library_module
from opproprank.data import load_burgers_protocol
from opproprank.selectors import (
    DISCRETE_RESIDUAL_CONTRACT,
    FULL_RESIDUAL_PRODUCT_NORM,
    NORMALIZED_REGRET_DENOMINATOR_POLICY,
    NORMALIZED_REGRET_EPSILON,
    PAIRWISE_ACCURACY_TIE_POLICY,
    SELECTOR_METHODS,
    TRUTH_LOSS_TIE_TOLERANCE_POLICY,
    PredictionBundle,
    SelectionRecord,
    evaluate_selection_records,
    run_bundle_selectors,
)


SELECTION_CONFIG_SCHEMA = "burgers-ood-selection-config-v1"
DEVELOPMENT_SELECTION_CONFIG_SCHEMA = (
    "burgers-ood-selection-development-config-v1"
)
FROZEN_SELECTION_SCHEMA = "burgers-ood-frozen-selection-v1"
DEVELOPMENT_FROZEN_SELECTION_SCHEMA = (
    "burgers-ood-development-frozen-selection-v1"
)
FROZEN_SELECTION_MANIFEST_SCHEMA = (
    "burgers-ood-frozen-selection-manifest-v1"
)
DEVELOPMENT_FROZEN_SELECTION_MANIFEST_SCHEMA = (
    "burgers-ood-development-frozen-selection-manifest-v1"
)
TRUTH_BUNDLE_SCHEMA = "burgers-ood-truth-bundle-v2"
DEVELOPMENT_TRUTH_BUNDLE_SCHEMA = (
    "burgers-ood-development-truth-bundle-v1"
)
FROZEN_EVALUATION_SCHEMA = "burgers-ood-frozen-evaluation-v1"
FROZEN_EVALUATION_MANIFEST_SCHEMA = (
    "burgers-ood-frozen-evaluation-manifest-v1"
)

FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND = 1.0e-6
FROZEN_SELECTOR_SCORE_TIE_TOLERANCE = 1.0e-12
FROZEN_NORMALIZED_REGRET_EPSILON = 1.0e-12
FROZEN_METHODS = tuple(SELECTOR_METHODS)
PRODUCTION_MODE = "production_fno8"
DEVELOPMENT_MODE = "development_synthetic"
PRODUCTION_SAMPLE_COUNT = 90
PRODUCTION_CANDIDATE_COUNT = 8
PRODUCTION_TIME_COUNT = 21
PRODUCTION_SPACE_COUNT = 48
PRODUCTION_SEEDS = (20260730, 20260731, 20260732, 20260733)
PRODUCTION_CHECKPOINT_EPOCHS = (8, 16)
PRODUCTION_SPLITS = (
    "pilot_ood_hf",
    "pilot_ood_nu",
    "pilot_ood_mix",
)
PRODUCTION_SPLIT_COUNTS = {split: 30 for split in PRODUCTION_SPLITS}
PRODUCTION_CANDIDATE_IDS = tuple(
    f"fno-seed-{seed}-epoch-{epoch:04d}"
    for seed in PRODUCTION_SEEDS
    for epoch in PRODUCTION_CHECKPOINT_EPOCHS
)

DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA = (
    "burgers-ood-development-prediction-bundle-v1"
)
_DEVELOPMENT_PREDICTION_KEYS = frozenset(
    {
        "metadata_json",
        "sample_ids",
        "candidate_ids",
        "candidate_trajectories",
        "physical_times",
        "physical_length",
        "initial_states",
        "viscosities",
        "forcing_trajectories",
        "input_descriptors_json",
    }
)
_RUNTIME_RECORD_FIELDS = frozenset(
    {
        "runtime_seconds",
        "post_correction_nonlinear_defect_runtime_seconds",
    }
)


@dataclass(frozen=True)
class FileSnapshot:
    """Bytes and identity captured from one regular, non-symlink file."""

    path: Path
    data: bytes
    sha256: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


def canonical_sha256(value: Any) -> str:
    """Hash a JSON value under the artifact's canonical encoding."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _absolute_path(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _require_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _assert_no_symlink_components(path: Path) -> None:
    absolute = _absolute_path(path)
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current = current / component
        try:
            status = os.lstat(current)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(f"symlink paths are forbidden: {current}")


def _same_file_identity(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        first.st_dev,
        first.st_ino,
        first.st_mode,
        first.st_size,
        first.st_mtime_ns,
        first.st_ctime_ns,
    ) == (
        second.st_dev,
        second.st_ino,
        second.st_mode,
        second.st_size,
        second.st_mtime_ns,
        second.st_ctime_ns,
    )


def _read_regular_file(path: Path, *, label: str) -> FileSnapshot:
    absolute = _absolute_path(path)
    _assert_no_symlink_components(absolute)
    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(absolute, flags)
    except OSError as error:
        raise ValueError(f"cannot open {label} {absolute}: {error}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} must be a regular non-symlink file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if not _same_file_identity(before, after):
            raise RuntimeError(f"{label} changed while it was being read")
        data = b"".join(chunks)
        if len(data) != before.st_size:
            raise RuntimeError(f"{label} size changed while it was being read")
    finally:
        os.close(descriptor)
    return FileSnapshot(
        path=absolute,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        device=before.st_dev,
        inode=before.st_ino,
        size=before.st_size,
        mtime_ns=before.st_mtime_ns,
        ctime_ns=before.st_ctime_ns,
    )


def file_sha256(path: Path) -> str:
    """Hash exactly the bytes read from a regular, non-symlink file."""

    return _read_regular_file(path, label="file").sha256


def sidecar_manifest_path(path: Path) -> Path:
    """Return the non-self-referential manifest path for an artifact."""

    return path.with_suffix(path.suffix + ".manifest.json")


def _reject_duplicate_pairs(
    pairs: Sequence[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON contains non-finite constant {value}")


def _load_json_bytes(data: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot parse {label} JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON mapping")
    return value


def _prepare_output_parent(path: Path) -> Path:
    absolute = _absolute_path(path)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(absolute.parent)
    parent_status = os.lstat(absolute.parent)
    if not stat.S_ISDIR(parent_status.st_mode):
        raise ValueError(f"output parent is not a directory: {absolute.parent}")
    return absolute


def _safe_atomic_write_bytes(path: Path, data: bytes) -> None:
    absolute = _prepare_output_parent(path)
    if os.path.lexists(absolute):
        raise FileExistsError(f"refusing to overwrite output: {absolute}")
    _require_output_basename(absolute.name)
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_CLOEXEC", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_descriptor = os.open(absolute.parent, directory_flags)
    parent_status = os.stat(absolute.parent, follow_symlinks=False)
    opened_status = os.fstat(directory_descriptor)
    if (
        parent_status.st_dev,
        parent_status.st_ino,
        parent_status.st_mode,
    ) != (
        opened_status.st_dev,
        opened_status.st_ino,
        opened_status.st_mode,
    ):
        os.close(directory_descriptor)
        raise RuntimeError("output directory changed during validation")
    temporary_name = (
        f".{absolute.name}.{secrets.token_hex(16)}.tmp"
    )
    temporary_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    temporary_flags |= getattr(os, "O_CLOEXEC", 0)
    temporary_flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = -1
    try:
        descriptor = os.open(
            temporary_name,
            temporary_flags,
            0o600,
            dir_fd=directory_descriptor,
        )
        temporary_status = os.fstat(descriptor)
        if not stat.S_ISREG(temporary_status.st_mode):
            raise RuntimeError("atomic output temporary is not a regular file")
        view = memoryview(data)
        written = 0
        while written < len(view):
            count = os.write(descriptor, view[written:])
            if count <= 0:
                raise OSError("atomic output write made no progress")
            written += count
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        try:
            os.link(
                temporary_name,
                absolute.name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            raise FileExistsError(
                f"refusing to overwrite output: {absolute}"
            ) from None
        os.fsync(directory_descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary_name, dir_fd=directory_descriptor)
        except FileNotFoundError:
            pass
        os.close(directory_descriptor)


def _require_output_basename(value: str) -> None:
    if (
        not value
        or value in {".", ".."}
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError("output filename must be basename-only")


def _rollback_published_bytes(path: Path, expected: bytes) -> None:
    """Best-effort rollback without unlinking a replaced target."""

    try:
        snapshot = _read_regular_file(path, label="partial published output")
    except (OSError, RuntimeError, ValueError):
        return
    if snapshot.data != expected:
        return
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_CLOEXEC", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        directory_descriptor = os.open(
            snapshot.path.parent,
            directory_flags,
        )
    except OSError:
        return
    try:
        try:
            current = os.stat(
                snapshot.path.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        if (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
            current.st_ctime_ns,
        ) != (
            snapshot.device,
            snapshot.inode,
            snapshot.size,
            snapshot.mtime_ns,
            snapshot.ctime_ns,
        ):
            return
        os.unlink(snapshot.path.name, dir_fd=directory_descriptor)
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def _safe_atomic_write_pair(
    first_path: Path,
    first_data: bytes,
    second_path: Path,
    second_data: bytes,
) -> None:
    """Publish an exact two-file pair, rolling back the first on failure."""

    first = _absolute_path(first_path)
    second = _absolute_path(second_path)
    if first == second:
        raise ValueError("paired output paths must be distinct")
    if os.path.lexists(first) or os.path.lexists(second):
        raise FileExistsError(
            f"refusing to overwrite paired outputs: {first}, {second}"
        )
    _safe_atomic_write_bytes(first, first_data)
    try:
        _safe_atomic_write_bytes(second, second_data)
    except BaseException:
        _rollback_published_bytes(first, first_data)
        raise


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_json_artifact(
    path: Path,
    value: Mapping[str, Any],
    *,
    manifest_schema: str,
    manifest_context: Mapping[str, Any],
) -> Path:
    path = _absolute_path(path)
    manifest_path = sidecar_manifest_path(path)
    if os.path.lexists(path) or os.path.lexists(manifest_path):
        raise FileExistsError(
            f"refusing to overwrite artifact or manifest: {path}, {manifest_path}"
        )
    artifact_bytes = _json_bytes(value)
    manifest = {
        "schema": manifest_schema,
        "artifact": {
            "path": str(path),
            "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "schema": value["schema"],
        },
        **dict(manifest_context),
    }
    _safe_atomic_write_pair(
        path,
        artifact_bytes,
        manifest_path,
        _json_bytes(manifest),
    )
    return manifest_path


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _code_paths(repository_root: Path) -> tuple[Path, ...]:
    relative_paths = (
        "src/opproprank/burgers.py",
        "src/opproprank/data.py",
        "src/opproprank/frozen.py",
        "src/opproprank/geometry.py",
        "src/opproprank/library.py",
        "src/opproprank/selectors.py",
        "src/opproprank/truth.py",
        "scripts/freeze_burgers_ood_selection.py",
        "scripts/generate_burgers_ood_truth.py",
        "scripts/evaluate_frozen_burgers_selection.py",
    )
    paths = tuple(repository_root / relative for relative in relative_paths)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"frozen-selection code files missing: {missing}")
    return paths


def _code_provenance(repository_root: Path) -> dict[str, Any]:
    hashes = {
        str(path.relative_to(repository_root)): file_sha256(path)
        for path in _code_paths(repository_root)
    }
    return {
        "aggregate_sha256": canonical_sha256(hashes),
        "file_sha256": hashes,
    }


def _run_git(
    repository_root: Path,
    arguments: Sequence[str],
) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_provenance(repository_root: Path) -> dict[str, Any]:
    status = _run_git(repository_root, ("status", "--porcelain=v1"))
    return {
        "commit": _run_git(repository_root, ("rev-parse", "HEAD")),
        "branch": _run_git(repository_root, ("branch", "--show-current")),
        "dirty": bool(status),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    pairs = loader.construct_pairs(node, deep=deep)
    result: dict[Any, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"YAML contains duplicate key {key!r}")
        result[key] = value
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _load_yaml_bytes(data: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = yaml.load(data.decode("utf-8"), Loader=_UniqueKeySafeLoader)
    except (UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot parse {label} YAML: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a mapping")
    return value


def _load_selection_config_snapshot(
    path: Path,
) -> tuple[dict[str, Any], FileSnapshot]:
    snapshot = _read_regular_file(path, label="OOD selection config")
    value = _load_yaml_bytes(snapshot.data, label="OOD selection config")
    expected_top_level = {
        "schema",
        "mode",
        "input",
        "residual",
        "selector",
        "evaluation",
    }
    if set(value) != expected_top_level:
        raise ValueError(
            "OOD selection config keys must be exactly "
            f"{sorted(expected_top_level)}"
        )
    schema = value.get("schema")
    mode = value.get("mode")
    expected_schema = {
        PRODUCTION_MODE: SELECTION_CONFIG_SCHEMA,
        DEVELOPMENT_MODE: DEVELOPMENT_SELECTION_CONFIG_SCHEMA,
    }.get(mode)
    if expected_schema is None or schema != expected_schema:
        raise ValueError(
            "OOD selection config must use an explicit matching production or "
            "development mode/schema"
        )
    for section in ("input", "residual", "selector", "evaluation"):
        if not isinstance(value.get(section), dict):
            raise ValueError(f"config section {section!r} must be a mapping")

    residual = value["residual"]
    expected_residual = {
        "include_initial_condition": True,
        "product_norm": FULL_RESIDUAL_PRODUCT_NORM,
    }
    if residual != expected_residual:
        raise ValueError(
            "residual config must retain the frozen IC and product norm"
        )

    selector = value["selector"]
    expected_selector_keys = {
        "methods",
        "reference_policy",
        "relative_tolerance",
        "maximum_iterations",
    }
    if set(selector) != expected_selector_keys:
        raise ValueError(
            f"selector keys must be exactly {sorted(expected_selector_keys)}"
        )
    methods = tuple(str(method) for method in selector.get("methods", ()))
    if methods != FROZEN_METHODS:
        raise ValueError(
            f"selector.methods must be exactly {list(FROZEN_METHODS)}"
        )
    if selector.get("reference_policy") != "candidate_mean":
        raise ValueError("selector.reference_policy must be candidate_mean")
    relative_value = selector.get("relative_tolerance")
    if isinstance(relative_value, (bool, np.bool_)) or not isinstance(
        relative_value,
        Real,
    ):
        raise ValueError("selector.relative_tolerance must be a real number")
    relative_tolerance = float(relative_value)
    if not np.isfinite(relative_tolerance) or not 0.0 < relative_tolerance < 1.0:
        raise ValueError("selector.relative_tolerance must lie in (0, 1)")
    maximum_iterations = selector.get("maximum_iterations")
    if (
        isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, int)
        or maximum_iterations < 1
    ):
        raise ValueError("selector.maximum_iterations must be a positive integer")
    if mode == PRODUCTION_MODE and (
        relative_tolerance != 1.0e-10 or maximum_iterations != 100
    ):
        raise ValueError(
            "production selector tolerance/iteration contract must remain "
            "exactly 1e-10/100"
        )

    evaluation = value["evaluation"]
    required_evaluation = {
        "truth_solver_loss_error_bound",
        "selector_score_tie_tolerance",
        "normalized_regret_epsilon",
    }
    if set(evaluation) != required_evaluation:
        raise ValueError(
            "evaluation config keys must be exactly "
            f"{sorted(required_evaluation)}"
        )
    for name in required_evaluation:
        if isinstance(evaluation[name], (bool, np.bool_)) or not isinstance(
            evaluation[name],
            Real,
        ):
            raise ValueError(f"evaluation.{name} must be a real number")
    truth_bound = float(evaluation["truth_solver_loss_error_bound"])
    score_tolerance = float(evaluation["selector_score_tie_tolerance"])
    regret_epsilon = float(evaluation["normalized_regret_epsilon"])
    if truth_bound != FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND:
        raise ValueError(
            "evaluation.truth_solver_loss_error_bound must remain frozen at "
            f"{FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND}"
        )
    if score_tolerance != FROZEN_SELECTOR_SCORE_TIE_TOLERANCE:
        raise ValueError(
            "evaluation.selector_score_tie_tolerance must remain frozen at "
            f"{FROZEN_SELECTOR_SCORE_TIE_TOLERANCE}"
        )
    if (
        regret_epsilon != FROZEN_NORMALIZED_REGRET_EPSILON
        or regret_epsilon != NORMALIZED_REGRET_EPSILON
    ):
        raise ValueError(
            "evaluation.normalized_regret_epsilon must remain frozen at "
            f"{FROZEN_NORMALIZED_REGRET_EPSILON}"
        )

    input_config = value["input"]
    expected_input_keys = {
        "prediction_bundle_path",
        "runtime_contract",
    }
    if mode == PRODUCTION_MODE:
        expected_input_keys.add("protocol_config")
    if set(input_config) != expected_input_keys:
        raise ValueError(
            f"{mode} input keys must be exactly {sorted(expected_input_keys)}"
        )
    runtime_contract = input_config.get("runtime_contract")
    if runtime_contract is not None:
        required_runtime = {
            "physical_length",
            "physical_time_start",
            "physical_time_final",
        }
        if (
            not isinstance(runtime_contract, dict)
            or set(runtime_contract) != required_runtime
        ):
            raise ValueError(
                "input.runtime_contract must be null or contain exactly "
                f"{sorted(required_runtime)}"
            )
        for name in required_runtime:
            if isinstance(
                runtime_contract[name],
                (bool, np.bool_),
            ) or not isinstance(runtime_contract[name], Real):
                raise ValueError(
                    f"input.runtime_contract.{name} must be a real number"
                )
        physical_length = float(runtime_contract["physical_length"])
        physical_start = float(runtime_contract["physical_time_start"])
        physical_final = float(runtime_contract["physical_time_final"])
        if (
            not np.isfinite(physical_length)
            or physical_length <= 0.0
            or not np.isfinite(physical_start)
            or not np.isfinite(physical_final)
            or physical_final <= physical_start
        ):
            raise ValueError("input.runtime_contract has invalid physical values")
    if mode == PRODUCTION_MODE:
        expected_runtime = {
            "physical_length": 2.0 * np.pi,
            "physical_time_start": 0.0,
            "physical_time_final": 0.2,
        }
        if runtime_contract != expected_runtime:
            raise ValueError(
                "production input.runtime_contract must equal the frozen "
                "48x21 Burgers physical contract"
            )
        if input_config.get("protocol_config") != "configs/burgers_data.yaml":
            raise ValueError(
                "production input.protocol_config must be "
                "configs/burgers_data.yaml"
            )
    return value, snapshot


def load_selection_config(path: Path) -> dict[str, Any]:
    """Load and validate the explicit production/development Phase 1 contract."""

    return _load_selection_config_snapshot(path)[0]


def _configured_prediction_path(
    config: Mapping[str, Any],
    config_path: Path,
    override: Path | None,
) -> Path:
    if override is not None:
        return _absolute_path(override)
    configured = config["input"].get("prediction_bundle_path")
    if configured in (None, ""):
        raise ValueError(
            "prediction bundle must be supplied by --prediction-bundle or "
            "input.prediction_bundle_path"
        )
    path = Path(str(configured))
    if not path.is_absolute():
        path = config_path.parent / path
    return _absolute_path(path)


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
    encoded_contract = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(encoded_contract).to_bytes(8, byteorder="big"))
    digest.update(encoded_contract)
    digest.update(contiguous.tobytes(order="C"))
    return {
        "dtype": contract["dtype"],
        "shape": contract["shape"],
        "sha256": digest.hexdigest(),
    }


def _payload_records(
    payloads: Mapping[str, NDArray[Any]],
) -> dict[str, dict[str, Any]]:
    return {
        name: _array_payload_record(name, values)
        for name, values in payloads.items()
    }


def _decode_npz_snapshot(
    snapshot: FileSnapshot,
    *,
    expected_keys: frozenset[str],
    label: str,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    try:
        with np.load(io.BytesIO(snapshot.data), allow_pickle=False) as archive:
            names = list(archive.files)
            if len(names) != len(set(names)):
                raise ValueError(f"{label} contains duplicate NPZ member names")
            if set(names) != expected_keys:
                missing = sorted(expected_keys.difference(names))
                extra = sorted(set(names).difference(expected_keys))
                raise ValueError(
                    f"{label} key mismatch; missing={missing}, extra={extra}"
                )
            metadata_array = np.asarray(archive["metadata_json"])
            if (
                metadata_array.shape != ()
                or metadata_array.dtype.kind != "U"
                or metadata_array.dtype.hasobject
            ):
                raise ValueError(
                    f"{label} metadata_json must be one scalar Unicode array"
                )
            metadata = json.loads(
                str(metadata_array.item()),
                object_pairs_hook=_reject_duplicate_pairs,
                parse_constant=_reject_json_constant,
            )
            if not isinstance(metadata, dict):
                raise ValueError(f"{label} metadata must be a mapping")
            payloads = {
                name: np.asarray(archive[name]).copy()
                for name in names
                if name != "metadata_json"
            }
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        if isinstance(error, ValueError) and str(error).startswith(label):
            raise
        raise ValueError(f"cannot parse {label}: {error}") from error
    for name, values in payloads.items():
        if values.dtype.hasobject:
            raise ValueError(f"{label} {name} must not use object dtype")
    return metadata, payloads


def _require_string_vector(
    values: NDArray[Any],
    *,
    name: str,
    count: int,
    unique: bool,
) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.dtype.kind != "U" or array.shape != (count,):
        raise ValueError(f"{name} must be a Unicode vector of shape ({count},)")
    result = tuple(str(value) for value in array.tolist())
    if not all(result) or (unique and len(set(result)) != len(result)):
        raise ValueError(f"{name} must contain nonempty unique strings")
    return result


def _strict_descriptor_tuple(
    values: NDArray[Any],
    *,
    count: int,
) -> tuple[dict[str, Any], ...]:
    rendered = _require_string_vector(
        values,
        name="input_descriptors_json",
        count=count,
        unique=False,
    )
    descriptors: list[dict[str, Any]] = []
    for index, value in enumerate(rendered):
        try:
            descriptor = json.loads(
                value,
                object_pairs_hook=_reject_duplicate_pairs,
                parse_constant=_reject_json_constant,
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"input descriptor {index} is invalid JSON"
            ) from error
        if not isinstance(descriptor, dict):
            raise ValueError(f"input descriptor {index} must be a mapping")
        descriptors.append(descriptor)
    return tuple(descriptors)


def _validate_finite_array(
    values: NDArray[Any],
    *,
    name: str,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
) -> NDArray[Any]:
    array = np.asarray(values)
    if array.dtype != dtype or array.shape != shape:
        raise ValueError(
            f"{name} must have dtype {dtype} and shape {shape}, got "
            f"{array.dtype}/{array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_nonnegative_runtime(value: Any, *, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite nonnegative number")
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return parsed


def _development_prediction_payload(
    bundle: PredictionBundle,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    if bundle.truth_trajectories is not None:
        raise ValueError("development Phase 1 bundle must not contain truth")
    if bundle.forcing_trajectories is None:
        raise ValueError(
            "development Phase 1 bundle must contain explicit forcing"
        )
    payloads: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(bundle.sample_ids, dtype=np.str_),
        "candidate_ids": np.asarray(bundle.candidate_ids, dtype=np.str_),
        "candidate_trajectories": np.asarray(
            bundle.candidate_trajectories,
            dtype=np.float64,
        ),
        "physical_times": np.asarray(bundle.physical_times, dtype=np.float64),
        "physical_length": np.asarray(
            bundle.physical_length,
            dtype=np.float64,
        ),
        "initial_states": np.asarray(bundle.initial_states, dtype=np.float64),
        "viscosities": np.asarray(bundle.viscosities, dtype=np.float64),
        "forcing_trajectories": np.asarray(
            bundle.forcing_trajectories,
            dtype=np.float64,
        ),
        "input_descriptors_json": np.asarray(
            [
                json.dumps(
                    descriptor,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                for descriptor in bundle.input_descriptors
            ],
            dtype=np.str_,
        ),
    }
    metadata = {
        "schema": DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA,
        "mode": DEVELOPMENT_MODE,
        "truth_payload_present": False,
        "payload_sha256": _payload_records(payloads),
    }
    return metadata, payloads


def write_development_prediction_bundle(
    bundle: PredictionBundle,
    path: Path,
) -> None:
    """Write a synthetic-only prediction artifact that cannot be production evidence."""

    metadata, payloads = _development_prediction_payload(bundle)
    destination = _absolute_path(path)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        metadata_json=np.asarray(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        ),
        **payloads,
    )
    sidecar_bytes = (
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _safe_atomic_write_pair(
        destination,
        buffer.getvalue(),
        destination.with_suffix(".json"),
        sidecar_bytes,
    )


def _load_development_prediction_bundle(
    path: Path,
) -> tuple[PredictionBundle, str]:
    snapshot = _read_regular_file(path, label="development prediction bundle")
    metadata, payloads = _decode_npz_snapshot(
        snapshot,
        expected_keys=_DEVELOPMENT_PREDICTION_KEYS,
        label="development prediction bundle",
    )
    if set(metadata) != {
        "schema",
        "mode",
        "truth_payload_present",
        "payload_sha256",
    }:
        raise ValueError("development prediction metadata schema mismatch")
    if (
        metadata.get("schema") != DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA
        or metadata.get("mode") != DEVELOPMENT_MODE
        or metadata.get("truth_payload_present") is not False
    ):
        raise ValueError("development prediction mode/schema mismatch")
    if metadata.get("payload_sha256") != _payload_records(payloads):
        raise ValueError("development prediction payload hash mismatch")
    sidecar_snapshot = _read_regular_file(
        snapshot.path.with_suffix(".json"),
        label="development prediction sidecar",
    )
    if _load_json_bytes(
        sidecar_snapshot.data,
        label="development prediction sidecar",
    ) != metadata:
        raise ValueError("development prediction sidecar mismatch")
    candidates = np.asarray(payloads["candidate_trajectories"])
    if candidates.dtype != np.float64 or candidates.ndim != 4:
        raise ValueError(
            "development candidate_trajectories must be four-dimensional float64"
        )
    sample_count, candidate_count, time_count, space_count = candidates.shape
    sample_ids = _require_string_vector(
        payloads["sample_ids"],
        name="sample_ids",
        count=sample_count,
        unique=True,
    )
    candidate_ids = _require_string_vector(
        payloads["candidate_ids"],
        name="candidate_ids",
        count=candidate_count,
        unique=True,
    )
    descriptors = _strict_descriptor_tuple(
        payloads["input_descriptors_json"],
        count=sample_count,
    )
    _validate_finite_array(
        candidates,
        name="candidate_trajectories",
        dtype=np.dtype(np.float64),
        shape=(sample_count, candidate_count, time_count, space_count),
    )
    times = _validate_finite_array(
        payloads["physical_times"],
        name="physical_times",
        dtype=np.dtype(np.float64),
        shape=(time_count,),
    )
    if time_count < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("development physical_times must be strictly increasing")
    length_array = _validate_finite_array(
        payloads["physical_length"],
        name="physical_length",
        dtype=np.dtype(np.float64),
        shape=(),
    )
    physical_length = float(length_array)
    if physical_length <= 0.0:
        raise ValueError("development physical_length must be positive")
    initial_states = _validate_finite_array(
        payloads["initial_states"],
        name="initial_states",
        dtype=np.dtype(np.float64),
        shape=(sample_count, space_count),
    )
    viscosities = _validate_finite_array(
        payloads["viscosities"],
        name="viscosities",
        dtype=np.dtype(np.float64),
        shape=(sample_count,),
    )
    if np.any(viscosities <= 0.0):
        raise ValueError("development viscosities must be strictly positive")
    forcing = _validate_finite_array(
        payloads["forcing_trajectories"],
        name="forcing_trajectories",
        dtype=np.dtype(np.float64),
        shape=(sample_count, time_count, space_count),
    )
    for sample_id, descriptor in zip(sample_ids, descriptors, strict=True):
        if descriptor.get("sample_id") != sample_id:
            raise ValueError("development descriptor sample_id mismatch")
        if not isinstance(descriptor.get("split"), str) or not descriptor["split"]:
            raise ValueError("development descriptor split is invalid")
    return (
        PredictionBundle(
            sample_ids=sample_ids,
            candidate_ids=candidate_ids,
            candidate_trajectories=candidates,
            physical_times=times,
            physical_length=physical_length,
            initial_states=initial_states,
            viscosities=viscosities,
            input_descriptors=descriptors,
            forcing_trajectories=forcing,
            physical_times_source="development_npz_explicit",
            physical_length_source="development_npz_explicit",
        ),
        snapshot.sha256,
    )


def _configured_protocol_path(
    config: Mapping[str, Any],
    config_path: Path,
) -> Path:
    configured = Path(str(config["input"]["protocol_config"]))
    if configured.is_absolute():
        return _absolute_path(configured)
    repository_candidate = _repository_root() / configured
    if repository_candidate.exists():
        return _absolute_path(repository_candidate)
    return _absolute_path(config_path.parent / configured)


def _load_production_prediction_bundle(
    path: Path,
    *,
    protocol_config_path: Path,
) -> tuple[PredictionBundle, str, dict[str, Any]]:
    # The producer's public hardened loader is the sole owner of its exact
    # schema, metadata allowlist, payload hashes, descriptor reconstruction,
    # and FNO8 ordering.  Snapshot bracketing binds the bytes it validated to
    # the digest recorded by Phase 1 without duplicating that evolving schema.
    before = _read_regular_file(
        path,
        label="production FNO8 prediction bundle",
    )
    loaded = library_module.load_truth_free_ood_bundle(before.path)
    after = _read_regular_file(
        before.path,
        label="production FNO8 prediction bundle",
    )
    if (
        before.sha256 != after.sha256
        or before.device != after.device
        or before.inode != after.inode
    ):
        raise RuntimeError(
            "production FNO8 prediction bundle changed while it was validated"
        )
    metadata = dict(loaded["metadata"])
    if (
        metadata.get("schema")
        != library_module.TRUTH_FREE_OOD_BUNDLE_SCHEMA
    ):
        raise ValueError("production prediction schema mismatch")
    payloads = {
        name: np.asarray(loaded[name])
        for name in library_module.OOD_BUNDLE_PAYLOAD_NAMES
    }

    candidates = _validate_finite_array(
        payloads["candidate_trajectories"],
        name="candidate_trajectories",
        dtype=np.dtype(np.float32),
        shape=(
            PRODUCTION_SAMPLE_COUNT,
            PRODUCTION_CANDIDATE_COUNT,
            PRODUCTION_TIME_COUNT,
            PRODUCTION_SPACE_COUNT,
        ),
    )
    sample_ids = _require_string_vector(
        payloads["sample_ids"],
        name="sample_ids",
        count=PRODUCTION_SAMPLE_COUNT,
        unique=True,
    )
    candidate_ids = _require_string_vector(
        payloads["candidate_ids"],
        name="candidate_ids",
        count=PRODUCTION_CANDIDATE_COUNT,
        unique=True,
    )
    if candidate_ids != PRODUCTION_CANDIDATE_IDS:
        raise ValueError("production candidate IDs/order are not frozen FNO8")
    expected_seed_epoch = tuple(
        (seed, epoch)
        for seed in PRODUCTION_SEEDS
        for epoch in PRODUCTION_CHECKPOINT_EPOCHS
    )
    candidate_seeds = np.asarray(payloads["candidate_seed"])
    candidate_epochs = np.asarray(payloads["candidate_checkpoint_epoch"])
    if (
        candidate_seeds.dtype != np.int64
        or candidate_epochs.dtype != np.int64
        or candidate_seeds.shape != (PRODUCTION_CANDIDATE_COUNT,)
        or candidate_epochs.shape != (PRODUCTION_CANDIDATE_COUNT,)
        or tuple(
            zip(
                candidate_seeds.tolist(),
                candidate_epochs.tolist(),
                strict=True,
            )
        )
        != expected_seed_epoch
    ):
        raise ValueError("production seed/checkpoint coordinate order mismatch")
    eligibility = np.asarray(payloads["candidate_id_eligible"])
    if (
        eligibility.dtype != np.bool_
        or eligibility.shape != (PRODUCTION_CANDIDATE_COUNT,)
        or not np.all(eligibility)
    ):
        raise ValueError("all production candidates must be bool-eligible")
    checkpoint_hashes = _require_string_vector(
        payloads["candidate_checkpoint_sha256"],
        name="candidate_checkpoint_sha256",
        count=PRODUCTION_CANDIDATE_COUNT,
        unique=True,
    )
    for digest in checkpoint_hashes:
        _require_sha256(digest, label="candidate checkpoint SHA-256")

    split_labels = _require_string_vector(
        payloads["sample_split_labels"],
        name="sample_split_labels",
        count=PRODUCTION_SAMPLE_COUNT,
        unique=False,
    )
    expected_split_labels = tuple(
        split
        for split in PRODUCTION_SPLITS
        for _ in range(PRODUCTION_SPLIT_COUNTS[split])
    )
    if split_labels != expected_split_labels:
        raise ValueError("production split labels/order must be 30/30/30")
    expected_times = np.linspace(0.0, 0.2, 21, dtype=np.float64)
    times = _validate_finite_array(
        payloads["physical_times"],
        name="physical_times",
        dtype=np.dtype(np.float64),
        shape=(PRODUCTION_TIME_COUNT,),
    )
    if not np.array_equal(times, expected_times):
        raise ValueError("production physical time grid is not exactly frozen")
    length_array = _validate_finite_array(
        payloads["physical_length"],
        name="physical_length",
        dtype=np.dtype(np.float64),
        shape=(),
    )
    physical_length = float(length_array)
    if physical_length != 2.0 * np.pi:
        raise ValueError("production physical length is not exactly 2*pi")
    initial_states = _validate_finite_array(
        payloads["initial_states"],
        name="initial_states",
        dtype=np.dtype(np.float32),
        shape=(PRODUCTION_SAMPLE_COUNT, PRODUCTION_SPACE_COUNT),
    )
    viscosities = _validate_finite_array(
        payloads["viscosities"],
        name="viscosities",
        dtype=np.dtype(np.float32),
        shape=(PRODUCTION_SAMPLE_COUNT,),
    )
    if np.any(viscosities <= 0.0):
        raise ValueError("production viscosities must be strictly positive")
    forcing = _validate_finite_array(
        payloads["forcing_trajectories"],
        name="forcing_trajectories",
        dtype=np.dtype(np.float32),
        shape=(
            PRODUCTION_SAMPLE_COUNT,
            PRODUCTION_TIME_COUNT,
            PRODUCTION_SPACE_COUNT,
        ),
    )
    descriptors = _strict_descriptor_tuple(
        payloads["input_descriptors_json"],
        count=PRODUCTION_SAMPLE_COUNT,
    )

    protocol_snapshot = _read_regular_file(
        protocol_config_path,
        label="frozen Burgers protocol config",
    )
    protocol = load_burgers_protocol(protocol_snapshot.path)
    protocol_after = _read_regular_file(
        protocol_snapshot.path,
        label="frozen Burgers protocol config",
    )
    if (
        protocol_after.sha256 != protocol_snapshot.sha256
        or protocol_after.device != protocol_snapshot.device
        or protocol_after.inode != protocol_snapshot.inode
    ):
        raise RuntimeError(
            "frozen Burgers protocol config changed while it was parsed"
        )
    selected = tuple(
        sample
        for split in PRODUCTION_SPLITS
        for sample in protocol.split(split)[:30]
    )
    expected_descriptors = tuple(
        json.loads(
            json.dumps(
                sample.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
        for sample in selected
    )
    if descriptors != expected_descriptors:
        raise ValueError("production descriptors do not match frozen protocol")
    if sample_ids != tuple(sample.sample_id for sample in selected):
        raise ValueError("production sample IDs/order do not match protocol")
    expected_initial = np.asarray(
        [
            sample.initial_state(
                2.0
                * np.pi
                * np.arange(PRODUCTION_SPACE_COUNT)
                / PRODUCTION_SPACE_COUNT
            )
            for sample in selected
        ],
        dtype=np.float32,
    )
    expected_viscosities = np.asarray(
        [sample.viscosity for sample in selected],
        dtype=np.float32,
    )
    expected_forcing = np.asarray(
        [
            sample.forcing(
                expected_times,
                2.0
                * np.pi
                * np.arange(PRODUCTION_SPACE_COUNT)
                / PRODUCTION_SPACE_COUNT,
                physical_final_time=0.2,
            )
            for sample in selected
        ],
        dtype=np.float32,
    )
    if (
        not np.array_equal(initial_states, expected_initial)
        or not np.array_equal(viscosities, expected_viscosities)
        or not np.array_equal(forcing, expected_forcing)
    ):
        raise ValueError(
            "production u0/viscosity/forcing do not match frozen descriptors"
        )

    descriptor_hashes = [
        canonical_sha256(descriptor) for descriptor in descriptors
    ]
    input_contract = {
        "protocol_config_sha256": protocol.config_sha256,
        "sample_descriptor_sha256": descriptor_hashes,
        "sample_split_labels": list(split_labels),
        "physical_times": times.tolist(),
        "num_space_points": PRODUCTION_SPACE_COUNT,
        "physical_length": physical_length,
    }
    if metadata.get("input_set_sha256") != canonical_sha256(input_contract):
        raise ValueError("production input-set SHA-256 mismatch")
    if metadata.get("data_protocol_config_sha256") != protocol.config_sha256:
        raise ValueError("production protocol config SHA-256 mismatch")
    for key in (
        "config_sha256",
        "config_file_sha256",
        "code_sha256",
        "candidate_library_manifest_sha256",
    ):
        _require_sha256(metadata.get(key), label=key)
    for mapping_name in (
        "code_source_sha256",
        "training_input_set_sha256",
    ):
        mapping = metadata.get(mapping_name)
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{mapping_name} must be a nonempty mapping")
        for name, digest in mapping.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{mapping_name} keys must be nonempty strings")
            _require_sha256(digest, label=f"{mapping_name}[{name}]")
    if (
        metadata.get("sample_count") != PRODUCTION_SAMPLE_COUNT
        or metadata.get("candidate_count") != PRODUCTION_CANDIDATE_COUNT
        or metadata.get("sample_split_counts") != PRODUCTION_SPLIT_COUNTS
        or metadata.get("candidate_ids") != list(PRODUCTION_CANDIDATE_IDS)
        or metadata.get("candidate_seeds") != candidate_seeds.tolist()
        or metadata.get("candidate_checkpoint_epochs")
        != candidate_epochs.tolist()
        or metadata.get("candidate_checkpoint_sha256")
        != list(checkpoint_hashes)
        or metadata.get("trajectory_shape")
        != [PRODUCTION_TIME_COUNT, PRODUCTION_SPACE_COUNT]
        or metadata.get("axis_order")
        != ["sample", "candidate", "time", "space"]
        or metadata.get("input_channel_order")
        != [
            "initial_state",
            "viscosity",
            "forcing",
            "x_normalized",
            "t_normalized",
        ]
        or metadata.get("eligibility_scope") != ["train", "id_validation"]
        or metadata.get("eligibility_inputs")
        != ["below_catastrophe_threshold", "finite", "grid_shape"]
        or metadata.get("ood_candidate_filtering") is not False
        or metadata.get("candidate_replacement") is not False
        or metadata.get("ood_truth_accessed") is not False
    ):
        raise ValueError("production FNO8 metadata contract mismatch")
    raw_eligibility = metadata.get("candidate_id_eligibility")
    if not isinstance(raw_eligibility, list) or len(raw_eligibility) != 8:
        raise ValueError("production candidate eligibility metadata is invalid")
    for item in raw_eligibility:
        if (
            not isinstance(item, dict)
            or set(item) != {
                "eligible",
                "checks",
                "catastrophe_threshold",
            }
            or item.get("eligible") is not True
            or item.get("catastrophe_threshold") != 2.0
            or item.get("checks")
            != {
                "below_catastrophe_threshold": True,
                "finite": True,
                "grid_shape": True,
            }
        ):
            raise ValueError("production candidate ID gate metadata is invalid")
    inference = metadata.get("inference")
    if not isinstance(inference, list) or len(inference) != 8:
        raise ValueError("production inference runtime metadata is invalid")
    for expected_id, item in zip(PRODUCTION_CANDIDATE_IDS, inference, strict=True):
        if (
            not isinstance(item, dict)
            or set(item)
            != {"candidate_id", "seconds", "seconds_per_sample"}
            or item.get("candidate_id") != expected_id
        ):
            raise ValueError("production inference runtime record mismatch")
        seconds = _validate_nonnegative_runtime(
            item["seconds"],
            label=f"inference runtime for {expected_id}",
        )
        seconds_per_sample = _validate_nonnegative_runtime(
            item["seconds_per_sample"],
            label=f"inference per-sample runtime for {expected_id}",
        )
        if seconds_per_sample != seconds / PRODUCTION_SAMPLE_COUNT:
            raise ValueError(
                f"production inference per-sample runtime mismatch for "
                f"{expected_id}"
            )
    return (
        PredictionBundle(
            sample_ids=sample_ids,
            candidate_ids=candidate_ids,
            candidate_trajectories=candidates,
            physical_times=times,
            physical_length=physical_length,
            initial_states=initial_states,
            viscosities=viscosities,
            input_descriptors=descriptors,
            forcing_trajectories=forcing,
            physical_times_source="production_fno8_npz_explicit",
            physical_length_source="production_fno8_npz_explicit",
        ),
        before.sha256,
        metadata,
    )


def _load_phase1_prediction_bundle(
    path: Path,
    *,
    config: Mapping[str, Any],
    config_path: Path,
) -> tuple[PredictionBundle, str, dict[str, Any] | None]:
    if config["mode"] == PRODUCTION_MODE:
        return _load_production_prediction_bundle(
            path,
            protocol_config_path=_configured_protocol_path(config, config_path),
        )
    bundle, digest = _load_development_prediction_bundle(path)
    return bundle, digest, None


def _resolved_physical_contract(bundle: PredictionBundle) -> dict[str, Any]:
    return {
        "physical_times": bundle.physical_times.tolist(),
        "physical_time_start": float(bundle.physical_times[0]),
        "physical_time_final": float(bundle.physical_times[-1]),
        "physical_time_point_count": int(bundle.physical_times.size),
        "physical_length": float(bundle.physical_length),
        "physical_times_source": bundle.physical_times_source,
        "physical_length_source": bundle.physical_length_source,
    }


def _selection_contract(selector: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "methods": list(FROZEN_METHODS),
        "reference_policy": "candidate_mean",
        "relative_tolerance": float(selector["relative_tolerance"]),
        "maximum_iterations": int(selector["maximum_iterations"]),
        "discrete_residual_contract": DISCRETE_RESIDUAL_CONTRACT,
        "residual_norm_contract": FULL_RESIDUAL_PRODUCT_NORM,
        "runtime_seconds": (
            "selector_only;excludes_post_correction_nonlinear_defect"
        ),
    }


def _evaluation_contract() -> dict[str, Any]:
    return {
        "truth_solver_loss_error_bound": (
            FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND
        ),
        "truth_loss_tie_tolerance_policy": (
            TRUTH_LOSS_TIE_TOLERANCE_POLICY
        ),
        "selector_score_tie_tolerance": (
            FROZEN_SELECTOR_SCORE_TIE_TOLERANCE
        ),
        "normalized_regret_epsilon": (
            FROZEN_NORMALIZED_REGRET_EPSILON
        ),
        "normalized_regret_denominator_policy": (
            NORMALIZED_REGRET_DENOMINATOR_POLICY
        ),
        "pairwise_accuracy_tie_policy": (
            PAIRWISE_ACCURACY_TIE_POLICY
        ),
    }


def _predeclared_split_labels(
    bundle: PredictionBundle,
) -> dict[str, str]:
    labels: dict[str, str] = {}
    for sample_id, descriptor in zip(
        bundle.sample_ids,
        bundle.input_descriptors,
        strict=True,
    ):
        if descriptor.get("sample_id") != sample_id:
            raise ValueError(
                f"input descriptor sample_id does not match {sample_id!r}"
            )
        split = descriptor.get("split")
        if not isinstance(split, str) or not split:
            raise ValueError(
                f"input descriptor for {sample_id!r} must predeclare split"
            )
        labels[sample_id] = split
    return labels


def _records_payload(
    records: Sequence[SelectionRecord],
) -> list[dict[str, Any]]:
    return [record.to_dict() for record in records]


def _selection_projection(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            key: value
            for key, value in record.items()
            if key not in _RUNTIME_RECORD_FIELDS
        }
        for record in records
    ]


def records_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """Hash complete serialized records, including recorded timings."""

    return canonical_sha256(list(records))


def selection_fingerprint_sha256(
    records: Sequence[Mapping[str, Any]],
) -> str:
    """Hash deterministic selector outputs while excluding wall-clock timings."""

    return canonical_sha256(_selection_projection(records))


def _selection_problem_table(
    records: Sequence[Mapping[str, Any]],
    sample_ids: Sequence[str],
) -> dict[str, str]:
    table: dict[str, str] = {}
    for sample_id in sample_ids:
        hashes = {
            str(record["selection_problem_sha256"])
            for record in records
            if record["sample_id"] == sample_id
        }
        if len(hashes) != 1:
            raise ValueError(
                f"sample {sample_id!r} does not have one selection problem hash"
            )
        table[sample_id] = hashes.pop()
    return table


def _validate_record_layout(
    records: Sequence[Mapping[str, Any]],
    *,
    sample_ids: Sequence[str],
) -> None:
    expected = [
        (sample_id, method)
        for sample_id in sample_ids
        for method in FROZEN_METHODS
    ]
    actual = [
        (record.get("sample_id"), record.get("method"))
        for record in records
    ]
    if actual != expected:
        raise ValueError(
            "frozen records must contain exactly four methods in sample-major "
            "frozen order"
        )


def _validate_record_runtimes(records: Sequence[Mapping[str, Any]]) -> None:
    for index, record in enumerate(records):
        for field_name in _RUNTIME_RECORD_FIELDS:
            value = record.get(field_name)
            if value is None and field_name.startswith("post_correction"):
                continue
            _validate_nonnegative_runtime(
                value,
                label=f"selection record {index} {field_name}",
            )


def freeze_burgers_ood_selection(
    *,
    config_path: Path,
    output_path: Path,
    prediction_bundle_path: Path | None = None,
) -> dict[str, Any]:
    """Run truth-free selection and write a frozen artifact plus manifest."""

    config_path = _absolute_path(config_path)
    output_path = _absolute_path(output_path)
    config, config_snapshot = _load_selection_config_snapshot(config_path)
    prediction_path = _configured_prediction_path(
        config,
        config_path,
        prediction_bundle_path,
    )
    if output_path in {
        prediction_path,
        config_path,
    }:
        raise ValueError("selection output must differ from input and config files")
    manifest_path = sidecar_manifest_path(output_path)
    if os.path.lexists(output_path) or os.path.lexists(manifest_path):
        raise FileExistsError(
            f"refusing to overwrite artifact or manifest: "
            f"{output_path}, {manifest_path}"
        )

    repository_root = _repository_root()
    config_file_hash = config_snapshot.sha256
    code_before = _code_provenance(repository_root)
    git_provenance = _git_provenance(repository_root)

    # Both modes use exact allowlists. Production accepts only the hardened
    # FNO8 schema; development artifacts carry a disjoint schema and mode.
    bundle, prediction_file_hash, production_metadata = (
        _load_phase1_prediction_bundle(
        prediction_path,
        config=config,
        config_path=config_path,
    )
    )
    if bundle.truth_trajectories is not None:
        raise RuntimeError("truth unexpectedly materialized in Phase 1")

    selector = config["selector"]
    records = run_bundle_selectors(
        bundle,
        methods=FROZEN_METHODS,
        reference_policy="candidate_mean",
        relative_tolerance=float(selector["relative_tolerance"]),
        maximum_iterations=int(selector["maximum_iterations"]),
    )
    serialized_records = _records_payload(records)
    _validate_record_runtimes(serialized_records)
    _validate_record_layout(
        serialized_records,
        sample_ids=bundle.sample_ids,
    )
    split_labels_by_sample = _predeclared_split_labels(bundle)

    code_after = _code_provenance(repository_root)
    if code_after != code_before:
        raise RuntimeError("selection code changed during Phase 1")

    full_records_hash = records_sha256(serialized_records)
    selection_fingerprint = selection_fingerprint_sha256(serialized_records)
    mode = str(config["mode"])
    artifact_schema = (
        FROZEN_SELECTION_SCHEMA
        if mode == PRODUCTION_MODE
        else DEVELOPMENT_FROZEN_SELECTION_SCHEMA
    )
    manifest_schema = (
        FROZEN_SELECTION_MANIFEST_SCHEMA
        if mode == PRODUCTION_MODE
        else DEVELOPMENT_FROZEN_SELECTION_MANIFEST_SCHEMA
    )
    artifact: dict[str, Any] = {
        "schema": artifact_schema,
        "mode": mode,
        "production_evidence_eligible": mode == PRODUCTION_MODE,
        "phase": "selection_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "truth_accessed": False,
        "evaluation_performed": False,
        "input_prediction_bundle": {
            "path": str(prediction_path),
            "sha256": prediction_file_hash,
            "schema": (
                library_module.TRUTH_FREE_OOD_BUNDLE_SCHEMA
                if mode == PRODUCTION_MODE
                else DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA
            ),
            "truth_payload_present": False,
            "candidate_library_manifest_sha256": (
                None
                if production_metadata is None
                else production_metadata["candidate_library_manifest_sha256"]
            ),
            "data_protocol_config_sha256": (
                None
                if production_metadata is None
                else production_metadata["data_protocol_config_sha256"]
            ),
            "input_set_sha256": (
                None
                if production_metadata is None
                else production_metadata["input_set_sha256"]
            ),
        },
        "selection_config": {
            "path": str(config_path),
            "file_sha256": config_file_hash,
            "canonical_sha256": canonical_sha256(config),
            "value": config,
        },
        "code": code_before,
        "git": git_provenance,
        "sample_count": bundle.sample_count,
        "candidate_count": bundle.candidate_count,
        "sample_ids": list(bundle.sample_ids),
        "candidate_ids": list(bundle.candidate_ids),
        "predeclared_split_labels_by_sample": split_labels_by_sample,
        "resolved_physical_contract": _resolved_physical_contract(bundle),
        "selection_contract": _selection_contract(selector),
        "evaluation_contract_frozen_pretruth": _evaluation_contract(),
        "records_sha256": full_records_hash,
        "selection_fingerprint_sha256": selection_fingerprint,
        "selection_problem_sha256_by_sample": _selection_problem_table(
            serialized_records,
            bundle.sample_ids,
        ),
        "records": serialized_records,
    }
    manifest_path = _write_json_artifact(
        output_path,
        artifact,
        manifest_schema=manifest_schema,
        manifest_context={
            "phase": "selection_only",
            "mode": mode,
            "production_evidence_eligible": mode == PRODUCTION_MODE,
            "prediction_bundle_sha256": prediction_file_hash,
            "selection_config_file_sha256": config_file_hash,
            "code_aggregate_sha256": code_before["aggregate_sha256"],
            "records_sha256": full_records_hash,
            "selection_fingerprint_sha256": selection_fingerprint,
        },
    )
    return {
        "artifact": artifact,
        "artifact_path": output_path,
        "artifact_sha256": file_sha256(output_path),
        "manifest_path": manifest_path,
    }


def _validate_selection_manifest(
    artifact_path: Path,
    *,
    expected_selection_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    expected_digest = _require_sha256(
        expected_selection_sha256,
        label="expected frozen selection SHA-256",
    )
    artifact_path = _absolute_path(artifact_path)
    manifest_path = sidecar_manifest_path(artifact_path)
    artifact_snapshot = _read_regular_file(
        artifact_path,
        label="frozen selection artifact",
    )
    if artifact_snapshot.sha256 != expected_digest:
        raise ValueError(
            "frozen selection SHA-256 does not match the externally expected "
            "pre-truth digest"
        )
    manifest_snapshot = _read_regular_file(
        manifest_path,
        label="frozen selection manifest",
    )
    artifact = _load_json_bytes(
        artifact_snapshot.data,
        label="frozen selection artifact",
    )
    manifest = _load_json_bytes(
        manifest_snapshot.data,
        label="frozen selection manifest",
    )
    mode = artifact.get("mode")
    expected_artifact_schema = {
        PRODUCTION_MODE: FROZEN_SELECTION_SCHEMA,
        DEVELOPMENT_MODE: DEVELOPMENT_FROZEN_SELECTION_SCHEMA,
    }.get(mode)
    expected_manifest_schema = {
        PRODUCTION_MODE: FROZEN_SELECTION_MANIFEST_SCHEMA,
        DEVELOPMENT_MODE: DEVELOPMENT_FROZEN_SELECTION_MANIFEST_SCHEMA,
    }.get(mode)
    if expected_artifact_schema is None:
        raise ValueError("frozen selection mode is invalid")
    expected_artifact_fields = {
        "schema",
        "mode",
        "production_evidence_eligible",
        "phase",
        "created_at_utc",
        "truth_accessed",
        "evaluation_performed",
        "input_prediction_bundle",
        "selection_config",
        "code",
        "git",
        "sample_count",
        "candidate_count",
        "sample_ids",
        "candidate_ids",
        "predeclared_split_labels_by_sample",
        "resolved_physical_contract",
        "selection_contract",
        "evaluation_contract_frozen_pretruth",
        "records_sha256",
        "selection_fingerprint_sha256",
        "selection_problem_sha256_by_sample",
        "records",
    }
    if set(artifact) != expected_artifact_fields:
        missing = sorted(expected_artifact_fields - set(artifact))
        extra = sorted(set(artifact) - expected_artifact_fields)
        raise ValueError(
            f"frozen selection artifact key mismatch; missing={missing}, "
            f"extra={extra}"
        )
    expected_manifest_fields = {
        "schema",
        "artifact",
        "phase",
        "mode",
        "production_evidence_eligible",
        "prediction_bundle_sha256",
        "selection_config_file_sha256",
        "code_aggregate_sha256",
        "records_sha256",
        "selection_fingerprint_sha256",
    }
    if set(manifest) != expected_manifest_fields:
        raise ValueError("frozen selection manifest key mismatch")
    if manifest.get("schema") != expected_manifest_schema:
        raise ValueError("frozen selection manifest schema mismatch")
    if artifact.get("schema") != expected_artifact_schema:
        raise ValueError("frozen selection artifact schema mismatch")
    expected_evidence = mode == PRODUCTION_MODE
    if (
        artifact.get("production_evidence_eligible") is not expected_evidence
        or manifest.get("production_evidence_eligible") is not expected_evidence
        or manifest.get("mode") != mode
    ):
        raise ValueError("selection production-evidence mode mismatch")
    if manifest.get("phase") != "selection_only":
        raise ValueError("frozen selection manifest phase mismatch")
    manifest_artifact = manifest.get("artifact")
    if (
        not isinstance(manifest_artifact, dict)
        or set(manifest_artifact) != {"path", "sha256", "schema"}
    ):
        raise ValueError("frozen selection manifest artifact record is missing")
    if manifest_artifact.get("path") != str(artifact_path):
        raise ValueError("frozen selection manifest artifact path mismatch")
    if manifest_artifact.get("sha256") != artifact_snapshot.sha256:
        raise ValueError("frozen selection artifact SHA-256 mismatch")
    if manifest_artifact.get("schema") != expected_artifact_schema:
        raise ValueError("frozen selection manifest artifact schema mismatch")
    return artifact, manifest, artifact_snapshot.sha256


def _selection_record_from_dict(value: Mapping[str, Any]) -> SelectionRecord:
    expected = {field.name for field in fields(SelectionRecord)}
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ValueError(
            f"selection record schema mismatch; missing={missing}, extra={extra}"
        )
    payload = dict(value)
    payload["scores"] = np.asarray(value["scores"])
    payload["ordering"] = np.asarray(value["ordering"])
    post_scores = value["post_correction_nonlinear_defect_scores"]
    payload["post_correction_nonlinear_defect_scores"] = (
        None if post_scores is None else np.asarray(post_scores)
    )
    record = SelectionRecord(**payload)
    _validate_record_runtimes([value])
    return record


def _verify_code_provenance(
    recorded: Mapping[str, Any],
    repository_root: Path,
) -> None:
    current = _code_provenance(repository_root)
    if dict(recorded) != current:
        raise ValueError(
            "current selector/evaluation code does not match frozen code hashes"
        )


def _verify_frozen_selection_pretruth(
    artifact_path: Path,
    *,
    expected_selection_sha256: str,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    str,
    PredictionBundle,
    tuple[SelectionRecord, ...],
]:
    artifact, manifest, artifact_sha256 = _validate_selection_manifest(
        artifact_path,
        expected_selection_sha256=expected_selection_sha256,
    )
    mode = artifact["mode"]
    if artifact.get("phase") != "selection_only":
        raise ValueError("frozen selection artifact is not selection-only")
    if (
        artifact.get("truth_accessed") is not False
        or artifact.get("evaluation_performed") is not False
    ):
        raise ValueError("frozen selection artifact violates phase separation")

    raw_records = artifact.get("records")
    if not isinstance(raw_records, list) or not all(
        isinstance(record, dict) for record in raw_records
    ):
        raise ValueError("frozen selection records must be a list of mappings")
    _validate_record_runtimes(raw_records)
    if artifact.get("records_sha256") != records_sha256(raw_records):
        raise ValueError("frozen selection complete records SHA-256 mismatch")
    computed_selection_fingerprint = selection_fingerprint_sha256(raw_records)
    if (
        artifact.get("selection_fingerprint_sha256")
        != computed_selection_fingerprint
    ):
        raise ValueError("frozen selection fingerprint mismatch")
    for key in (
        "records_sha256",
        "selection_fingerprint_sha256",
    ):
        if manifest.get(key) != artifact.get(key):
            raise ValueError(
                f"selection manifest and artifact disagree on {key}"
            )

    sample_ids_raw = artifact.get("sample_ids")
    candidate_ids_raw = artifact.get("candidate_ids")
    if (
        not isinstance(sample_ids_raw, list)
        or not all(isinstance(value, str) and value for value in sample_ids_raw)
        or len(set(sample_ids_raw)) != len(sample_ids_raw)
    ):
        raise ValueError("frozen sample_ids are invalid")
    if (
        not isinstance(candidate_ids_raw, list)
        or not all(
            isinstance(value, str) and value for value in candidate_ids_raw
        )
        or len(set(candidate_ids_raw)) != len(candidate_ids_raw)
    ):
        raise ValueError("frozen candidate_ids are invalid")
    _validate_record_layout(raw_records, sample_ids=sample_ids_raw)

    config_record = artifact.get("selection_config")
    if (
        not isinstance(config_record, dict)
        or set(config_record)
        != {"path", "file_sha256", "canonical_sha256", "value"}
    ):
        raise ValueError("frozen selection config record is missing")
    config_path = _absolute_path(Path(str(config_record.get("path", ""))))
    config, config_snapshot = _load_selection_config_snapshot(config_path)
    if config_snapshot.sha256 != config_record.get("file_sha256"):
        raise ValueError("frozen selection config file SHA-256 mismatch")
    if canonical_sha256(config) != config_record.get("canonical_sha256"):
        raise ValueError("frozen selection canonical config SHA-256 mismatch")
    if config_record.get("value") != config:
        raise ValueError("frozen selection embedded config mismatch")
    if config.get("mode") != mode:
        raise ValueError("selection config mode differs from artifact mode")
    if manifest.get("selection_config_file_sha256") != config_record.get(
        "file_sha256"
    ):
        raise ValueError("manifest selection config SHA-256 mismatch")
    if artifact.get("selection_contract") != _selection_contract(
        config["selector"]
    ):
        raise ValueError("frozen selection contract mismatch")
    if artifact.get("evaluation_contract_frozen_pretruth") != (
        _evaluation_contract()
    ):
        raise ValueError("frozen pre-truth evaluation contract mismatch")

    code_record = artifact.get("code")
    if not isinstance(code_record, dict):
        raise ValueError("frozen code provenance is missing")
    _verify_code_provenance(code_record, _repository_root())
    if manifest.get("code_aggregate_sha256") != code_record.get(
        "aggregate_sha256"
    ):
        raise ValueError("manifest code aggregate SHA-256 mismatch")

    input_record = artifact.get("input_prediction_bundle")
    if (
        not isinstance(input_record, dict)
        or set(input_record)
        != {
            "path",
            "sha256",
            "schema",
            "truth_payload_present",
            "candidate_library_manifest_sha256",
            "data_protocol_config_sha256",
            "input_set_sha256",
        }
    ):
        raise ValueError("frozen prediction bundle record is missing")
    prediction_path = _absolute_path(Path(str(input_record.get("path", ""))))
    bundle, prediction_sha256, production_metadata = (
        _load_phase1_prediction_bundle(
            prediction_path,
            config=config,
            config_path=config_path,
        )
    )
    if prediction_sha256 != input_record.get("sha256"):
        raise ValueError("frozen prediction bundle SHA-256 mismatch")
    if manifest.get("prediction_bundle_sha256") != prediction_sha256:
        raise ValueError("manifest prediction bundle SHA-256 mismatch")
    if input_record.get("truth_payload_present") is not False:
        raise ValueError("Phase 1 prediction bundle was not truth-free")
    expected_prediction_schema = (
        library_module.TRUTH_FREE_OOD_BUNDLE_SCHEMA
        if mode == PRODUCTION_MODE
        else DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA
    )
    if input_record.get("schema") != expected_prediction_schema:
        raise ValueError("frozen prediction bundle schema record mismatch")
    expected_library_sha = (
        None
        if production_metadata is None
        else production_metadata["candidate_library_manifest_sha256"]
    )
    if (
        input_record.get("candidate_library_manifest_sha256")
        != expected_library_sha
    ):
        raise ValueError("candidate library provenance changed after Phase 1")
    expected_protocol_sha = (
        None
        if production_metadata is None
        else production_metadata["data_protocol_config_sha256"]
    )
    expected_input_set_sha = (
        None
        if production_metadata is None
        else production_metadata["input_set_sha256"]
    )
    if (
        input_record.get("data_protocol_config_sha256")
        != expected_protocol_sha
        or input_record.get("input_set_sha256") != expected_input_set_sha
    ):
        raise ValueError("prediction input/protocol provenance changed after Phase 1")
    if list(bundle.sample_ids) != sample_ids_raw:
        raise ValueError("prediction bundle sample IDs/order changed")
    if list(bundle.candidate_ids) != candidate_ids_raw:
        raise ValueError("prediction bundle candidate IDs/order changed")
    if artifact.get("sample_count") != bundle.sample_count:
        raise ValueError("frozen sample count mismatch")
    if artifact.get("candidate_count") != bundle.candidate_count:
        raise ValueError("frozen candidate count mismatch")
    if mode == PRODUCTION_MODE and (
        bundle.sample_count != PRODUCTION_SAMPLE_COUNT
        or bundle.candidate_count != PRODUCTION_CANDIDATE_COUNT
        or bundle.candidate_ids != PRODUCTION_CANDIDATE_IDS
    ):
        raise ValueError("production selection is not the exact FNO8 pilot")
    if artifact.get("resolved_physical_contract") != (
        _resolved_physical_contract(bundle)
    ):
        raise ValueError("prediction bundle resolved physical contract changed")
    split_labels_by_sample = _predeclared_split_labels(bundle)
    if artifact.get("predeclared_split_labels_by_sample") != (
        split_labels_by_sample
    ):
        raise ValueError("predeclared split labels changed after Phase 1")

    records = tuple(
        _selection_record_from_dict(record) for record in raw_records
    )
    selector = config["selector"]
    replayed = run_bundle_selectors(
        bundle,
        methods=FROZEN_METHODS,
        reference_policy="candidate_mean",
        relative_tolerance=float(selector["relative_tolerance"]),
        maximum_iterations=int(selector["maximum_iterations"]),
    )
    replayed_payload = _records_payload(replayed)
    replayed_fingerprint = selection_fingerprint_sha256(replayed_payload)
    if replayed_fingerprint != computed_selection_fingerprint:
        raise ValueError(
            "deterministic selector replay does not match frozen scores/order/"
            "selection/problem hashes"
        )

    problem_table = _selection_problem_table(raw_records, sample_ids_raw)
    if artifact.get("selection_problem_sha256_by_sample") != problem_table:
        raise ValueError("frozen selection problem hash table mismatch")
    if _selection_problem_table(
        replayed_payload,
        sample_ids_raw,
    ) != problem_table:
        raise ValueError("replayed selection problem hashes do not match")
    return artifact, manifest, artifact_sha256, bundle, records


def _load_truth_bundle(path: Path) -> dict[str, Any]:
    # Local import preserves the pretruth dependency direction: this function
    # is not called until the complete frozen selection has been verified.
    from opproprank.truth import load_truth_bundle

    return load_truth_bundle(path)


def _validate_truth_against_selection(
    truth: Mapping[str, Any],
    bundle: PredictionBundle,
    artifact: Mapping[str, Any],
    *,
    artifact_path: Path,
    artifact_sha256: str,
) -> None:
    if truth["sample_ids"] != bundle.sample_ids:
        raise ValueError("truth sample IDs/order do not match frozen selection")
    expected_split_labels = tuple(
        artifact["predeclared_split_labels_by_sample"][sample_id]
        for sample_id in bundle.sample_ids
    )
    if truth["split_labels"] != expected_split_labels:
        raise ValueError(
            "truth split labels do not match Phase 1 predeclared splits"
        )
    if not np.array_equal(truth["physical_times"], bundle.physical_times):
        raise ValueError("truth physical time grid does not match selection")
    if truth["physical_length"] != bundle.physical_length:
        raise ValueError("truth physical length does not match selection")
    expected_shape = (
        bundle.sample_count,
        bundle.physical_times.size,
        bundle.candidate_trajectories.shape[-1],
    )
    if (
        truth["oracle_projected_truth_trajectories"].shape != expected_shape
        or truth["coarse_projected_truth_trajectories"].shape
        != expected_shape
    ):
        raise ValueError(
            "truth trajectory sample/time/space grid does not match selection"
        )
    if truth["input_descriptors"] != tuple(
        dict(descriptor) for descriptor in bundle.input_descriptors
    ):
        raise ValueError("truth descriptors do not match Phase 1")
    comparison_dtype = (
        np.float32
        if artifact["mode"] == PRODUCTION_MODE
        else np.float64
    )
    if (
        not np.array_equal(
            np.asarray(truth["initial_states"], dtype=comparison_dtype),
            np.asarray(bundle.initial_states, dtype=comparison_dtype),
        )
        or not np.array_equal(
            np.asarray(truth["viscosities"], dtype=comparison_dtype),
            np.asarray(bundle.viscosities, dtype=comparison_dtype),
        )
        or not np.array_equal(
            np.asarray(truth["forcing_trajectories"], dtype=comparison_dtype),
            np.asarray(bundle.forcing_trajectories, dtype=comparison_dtype),
        )
    ):
        raise ValueError("truth u0/viscosity/forcing do not match Phase 1")
    metadata = truth["metadata"]
    if (
        metadata["frozen_selection"]["sha256"] != artifact_sha256
        or _absolute_path(Path(metadata["frozen_selection"]["path"]))
        != _absolute_path(artifact_path)
        or metadata["frozen_selection"]["selection_fingerprint_sha256"]
        != artifact["selection_fingerprint_sha256"]
        or metadata["prediction_bundle"]["sha256"]
        != artifact["input_prediction_bundle"]["sha256"]
        or _absolute_path(Path(metadata["prediction_bundle"]["path"]))
        != _absolute_path(
            Path(artifact["input_prediction_bundle"]["path"])
        )
        or metadata["mode"] != artifact["mode"]
    ):
        raise ValueError("truth provenance does not bind the frozen selection")
    production_protocol_sha = artifact["input_prediction_bundle"][
        "data_protocol_config_sha256"
    ]
    if (
        production_protocol_sha is not None
        and metadata["protocol"]["config_sha256"] != production_protocol_sha
    ):
        raise ValueError("truth protocol hash differs from Phase 1")


def _aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate an empty evaluation stratum")
    absolute = np.asarray(
        [float(row["absolute_regret"]) for row in rows],
        dtype=np.float64,
    )
    normalized = np.asarray(
        [float(row["normalized_regret"]) for row in rows],
        dtype=np.float64,
    )
    pairwise_rows = [
        row for row in rows if row["pairwise_accuracy"] is not None
    ]
    total_pairs = sum(
        int(row["pairwise_comparable_pairs"]) for row in pairwise_rows
    )
    weighted_pairwise = (
        None
        if total_pairs == 0
        else sum(
            float(row["pairwise_accuracy"])
            * int(row["pairwise_comparable_pairs"])
            for row in pairwise_rows
        )
        / total_pairs
    )
    return {
        "record_count": len(rows),
        "top1_accuracy": float(
            np.mean([bool(row["top1_correct"]) for row in rows])
        ),
        "mean_absolute_regret": float(np.mean(absolute)),
        "median_absolute_regret": float(np.median(absolute)),
        "mean_normalized_regret": float(np.mean(normalized)),
        "median_normalized_regret": float(np.median(normalized)),
        "pairwise_accuracy_defined_record_count": len(pairwise_rows),
        "pairwise_comparable_pairs": total_pairs,
        "pairwise_accuracy_weighted": weighted_pairwise,
    }


def _stratified_metrics(
    evaluations: Sequence[Mapping[str, Any]],
    split_labels_by_sample: Mapping[str, str],
) -> dict[str, Any]:
    overall_by_method = {
        method: _aggregate_metrics(
            [row for row in evaluations if row["method"] == method]
        )
        for method in FROZEN_METHODS
    }
    split_names = sorted(set(split_labels_by_sample.values()))
    by_split: dict[str, Any] = {}
    for split_name in split_names:
        sample_ids = [
            sample_id
            for sample_id, label in split_labels_by_sample.items()
            if label == split_name
        ]
        sample_set = set(sample_ids)
        by_split[split_name] = {
            "sample_count": len(sample_ids),
            "sample_ids": sample_ids,
            "by_method": {
                method: _aggregate_metrics(
                    [
                        row
                        for row in evaluations
                        if row["method"] == method
                        and row["sample_id"] in sample_set
                    ]
                )
                for method in FROZEN_METHODS
            },
        }
    return {
        "overall_sample_count": len(split_labels_by_sample),
        "overall_by_method": overall_by_method,
        "by_split": by_split,
    }


def evaluate_frozen_burgers_selection(
    *,
    frozen_selection_path: Path,
    truth_bundle_path: Path,
    output_path: Path,
    expected_selection_sha256: str,
) -> dict[str, Any]:
    """Validate a frozen selection, then evaluate against separate truth."""

    frozen_selection_path = _absolute_path(frozen_selection_path)
    truth_bundle_path = _absolute_path(truth_bundle_path)
    output_path = _absolute_path(output_path)
    if truth_bundle_path == frozen_selection_path:
        raise ValueError("truth bundle must be separate from selection artifact")
    if output_path in {frozen_selection_path, truth_bundle_path}:
        raise ValueError("evaluation output must differ from all inputs")
    if (
        os.path.lexists(output_path)
        or os.path.lexists(sidecar_manifest_path(output_path))
    ):
        raise FileExistsError("refusing to overwrite evaluation output")

    # All artifact, code, config, candidate, input, grid, record, and replay
    # validation completes before the truth bundle is opened.
    (
        artifact,
        _manifest,
        artifact_sha256,
        selection_bundle,
        records,
    ) = _verify_frozen_selection_pretruth(
        frozen_selection_path,
        expected_selection_sha256=expected_selection_sha256,
    )

    prediction_path = _absolute_path(
        Path(artifact["input_prediction_bundle"]["path"])
    )
    if truth_bundle_path == prediction_path:
        raise ValueError(
            "truth bundle must be a separate file from the prediction bundle"
        )
    truth = _load_truth_bundle(truth_bundle_path)
    _validate_truth_against_selection(
        truth,
        selection_bundle,
        artifact,
        artifact_path=frozen_selection_path,
        artifact_sha256=artifact_sha256,
    )
    from opproprank.truth import (
        _verify_truth_arrays_by_independent_recomputation,
        recompute_refinement_bounds,
    )

    mode = str(artifact["mode"])
    if mode == PRODUCTION_MODE:
        truth_recomputation = (
            _verify_truth_arrays_by_independent_recomputation(truth)
        )
    else:
        truth_recomputation = {
            "required_for_production": False,
            "performed": False,
            "passed": False,
            "comparison": None,
            "reason": "development artifacts are never production evidence",
        }

    refinement_bounds, actual_bound = recompute_refinement_bounds(
        candidates=selection_bundle.candidate_trajectories,
        oracle_projected=truth["oracle_projected_truth_trajectories"],
        coarse_projected=truth["coarse_projected_truth_trajectories"],
        physical_length=truth["physical_length"],
    )
    generation_refinement = truth["metadata"]["refinement"]
    if generation_refinement["generation_bound_shape"] != list(
        refinement_bounds.shape
    ):
        raise ValueError("truth generation refinement-bound shape mismatch")
    if generation_refinement["generation_recomputed_max"] != actual_bound:
        raise ValueError(
            "truth generation refinement scalar disagrees with evaluator "
            "recomputation"
        )
    if actual_bound > FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND:
        raise ValueError(
            "Gate B recomputed refinement bound exceeds the frozen 1e-6: "
            f"{actual_bound}"
        )

    evaluation_bundle = PredictionBundle(
        sample_ids=selection_bundle.sample_ids,
        candidate_ids=selection_bundle.candidate_ids,
        candidate_trajectories=selection_bundle.candidate_trajectories,
        physical_times=selection_bundle.physical_times,
        physical_length=selection_bundle.physical_length,
        initial_states=selection_bundle.initial_states,
        viscosities=selection_bundle.viscosities,
        input_descriptors=selection_bundle.input_descriptors,
        forcing_trajectories=selection_bundle.forcing_trajectories,
        truth_trajectories=truth["oracle_projected_truth_trajectories"],
        physical_times_source=selection_bundle.physical_times_source,
        physical_length_source=selection_bundle.physical_length_source,
    )
    evaluations = [
        dict(row)
        for row in evaluate_selection_records(
            evaluation_bundle,
            records,
            truth_solver_loss_error_bound=(
                FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND
            ),
            selector_score_tie_tolerance=(
                FROZEN_SELECTOR_SCORE_TIE_TOLERANCE
            ),
        )
    ]
    split_by_sample = {
        sample_id: artifact["predeclared_split_labels_by_sample"][sample_id]
        for sample_id in selection_bundle.sample_ids
    }
    for row in evaluations:
        row["split"] = split_by_sample[row["sample_id"]]

    evaluation_output: dict[str, Any] = {
        "schema": FROZEN_EVALUATION_SCHEMA,
        "mode": mode,
        "production_evidence_eligible": (
            mode == PRODUCTION_MODE
            and truth["metadata"]["production_evidence_eligible"] is True
            and truth_recomputation["performed"] is True
            and truth_recomputation["passed"] is True
        ),
        "phase": "evaluation_only_after_frozen_selection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_was_replayed_for_verification_only": True,
        "selection_was_modified_after_truth": False,
        "frozen_selection": {
            "path": str(frozen_selection_path),
            "sha256": artifact_sha256,
            "selection_fingerprint_sha256": artifact[
                "selection_fingerprint_sha256"
            ],
            "records_sha256": artifact["records_sha256"],
        },
        "truth_bundle": {
            "path": str(truth_bundle_path),
            "sha256": truth["sha256"],
            "schema": truth["metadata"]["schema"],
            "actual_truth_solver_loss_error_bound": actual_bound,
            "frozen_maximum_truth_solver_loss_error_bound": (
                FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND
            ),
            "gate_b_refinement_bound_passed": True,
            "refinement_bound_shape": list(refinement_bounds.shape),
            "refinement_bound_recomputed_by_evaluator": True,
            "independent_truth_recomputation": truth_recomputation,
            "metadata": truth["metadata"],
        },
        "evaluation_contract": artifact[
            "evaluation_contract_frozen_pretruth"
        ],
        "sample_count": selection_bundle.sample_count,
        "candidate_count": selection_bundle.candidate_count,
        "sample_ids": list(selection_bundle.sample_ids),
        "candidate_ids": list(selection_bundle.candidate_ids),
        "resolved_physical_contract": artifact[
            "resolved_physical_contract"
        ],
        "evaluations": evaluations,
        "stratified_metrics": _stratified_metrics(
            evaluations,
            split_by_sample,
        ),
    }
    manifest_path = _write_json_artifact(
        output_path,
        evaluation_output,
        manifest_schema=FROZEN_EVALUATION_MANIFEST_SCHEMA,
        manifest_context={
            "phase": "evaluation_only_after_frozen_selection",
            "mode": mode,
            "production_evidence_eligible": evaluation_output[
                "production_evidence_eligible"
            ],
            "frozen_selection_sha256": artifact_sha256,
            "selection_fingerprint_sha256": artifact[
                "selection_fingerprint_sha256"
            ],
            "truth_bundle_sha256": truth["sha256"],
        },
    )
    return {
        "artifact": evaluation_output,
        "artifact_path": output_path,
        "artifact_sha256": file_sha256(output_path),
        "manifest_path": manifest_path,
    }


__all__ = [
    "DEVELOPMENT_FROZEN_SELECTION_MANIFEST_SCHEMA",
    "DEVELOPMENT_FROZEN_SELECTION_SCHEMA",
    "DEVELOPMENT_MODE",
    "DEVELOPMENT_PREDICTION_BUNDLE_SCHEMA",
    "DEVELOPMENT_SELECTION_CONFIG_SCHEMA",
    "DEVELOPMENT_TRUTH_BUNDLE_SCHEMA",
    "FROZEN_EVALUATION_MANIFEST_SCHEMA",
    "FROZEN_EVALUATION_SCHEMA",
    "FROZEN_METHODS",
    "FROZEN_NORMALIZED_REGRET_EPSILON",
    "FROZEN_SELECTION_MANIFEST_SCHEMA",
    "FROZEN_SELECTION_SCHEMA",
    "FROZEN_SELECTOR_SCORE_TIE_TOLERANCE",
    "FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND",
    "SELECTION_CONFIG_SCHEMA",
    "TRUTH_BUNDLE_SCHEMA",
    "canonical_sha256",
    "evaluate_frozen_burgers_selection",
    "file_sha256",
    "freeze_burgers_ood_selection",
    "load_selection_config",
    "records_sha256",
    "selection_fingerprint_sha256",
    "sidecar_manifest_path",
    "write_development_prediction_bundle",
]
