"""Audited FNO8 multigrid experiment pipeline.

This module implements an explicitly exploratory post-Gate-B audit.  It
freezes and runs all truth-free diagnostics before materializing new
672/1344 terminal oracle fields, but it records that the original 48-point
pilot truth had already been revealed before this protocol was designed.
Consequently, these outputs are not mislabeled as confirmatory evidence.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
import yaml

import opproprank.library as library_module
from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    solve_burgers_truth,
)
from opproprank.data import BurgersInputSpec, load_burgers_protocol
from opproprank.multigrid import (
    candidate_change_metrics,
    comparison_mode_jacobian_actions,
    comparison_principal_angles,
    correction_probe_jacobian_mismatch,
    csr_grid_audit,
    jacobian_mode_mismatch,
    pair_gap_matrix,
    periodic_fourier_resample,
    residual_mismatch,
    terminal_squared_losses,
)


FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]

CONFIG_SCHEMA = "burgers-multigrid-audit-config-v1"
PROTOCOL_SCHEMA = "burgers-multigrid-frozen-protocol-v1"
PRETRUTH_SCHEMA = "burgers-multigrid-pretruth-manifest-v1"
PRETRUTH_AUDIT_SCHEMA = "burgers-multigrid-pretruth-audit-v1"
ORACLE_SCHEMA = "burgers-multigrid-oracle-terminals-v1"
POSTTRUTH_SCHEMA = "burgers-multigrid-posttruth-audit-v1"
SCENARIOS = ("fixed_candidate", "checkpoint_reevaluation")

_THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: NDArray[Any]) -> str:
    values = np.ascontiguousarray(np.asarray(array))
    header = json.dumps(
        {"dtype": values.dtype.str, "shape": list(values.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _require_exact_keys(
    value: Any,
    expected: set[str],
    *,
    name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != expected:
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(expected - set(value))}, "
            f"extra={sorted(set(value) - expected)}"
        )
    return value


def _positive_int(value: Any, *, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_float(
    value: Any,
    *,
    name: str,
    positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    parsed = float(value)
    if not np.isfinite(parsed) or (positive and parsed <= 0.0):
        raise ValueError(f"{name} must be a finite positive number")
    return parsed


def load_multigrid_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate the frozen multigrid configuration."""

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _require_exact_keys(
        raw,
        {
            "schema",
            "mode",
            "run",
            "source",
            "grid",
            "selector",
            "oracle",
            "audit",
            "execution",
        },
        name="multigrid config",
    )
    if config["schema"] != CONFIG_SCHEMA:
        raise ValueError("multigrid config schema mismatch")
    if config["mode"] != "exploratory_post_gate_b_fno8":
        raise ValueError("multigrid config must use the explicit exploratory mode")
    run = _require_exact_keys(
        config["run"],
        {"name", "confirmatory_eligible", "reason"},
        name="run config",
    )
    if (
        not isinstance(run["name"], str)
        or not run["name"]
        or run["confirmatory_eligible"] is not False
        or run["reason"] != "protocol_designed_after_pilot_truth_reveal"
    ):
        raise ValueError("run must be explicitly posttruth exploratory")
    source = _require_exact_keys(
        config["source"],
        {
            "prediction_bundle",
            "candidate_manifest",
            "protocol_config",
            "split_counts",
        },
        name="source config",
    )
    for name in ("prediction_bundle", "candidate_manifest", "protocol_config"):
        if not isinstance(source[name], str) or not source[name]:
            raise ValueError(f"source.{name} must be a nonempty path")
    expected_splits = tuple(library_module.PILOT_OOD_SPLITS)
    if (
        not isinstance(source["split_counts"], dict)
        or tuple(source["split_counts"]) != expected_splits
        or any(
            _positive_int(source["split_counts"][split], name=f"split {split}")
            != 30
            for split in expected_splits
        )
    ):
        raise ValueError("source split counts must be the frozen 30/30/30 pilot")
    grid = _require_exact_keys(
        config["grid"],
        {
            "native_space_points",
            "diagnostic_space_points",
            "common_space_points",
            "physical_length",
            "physical_start_time",
            "physical_final_time",
            "num_physical_steps",
            "fixed_candidate_reconstruction",
            "oracle_projection",
        },
        name="grid config",
    )
    diagnostic_grids = tuple(
        _positive_int(value, name="diagnostic grid")
        for value in grid["diagnostic_space_points"]
    )
    if (
        diagnostic_grids != (48, 96, 192)
        or _positive_int(
            grid["native_space_points"],
            name="native_space_points",
        )
        != 48
        or _positive_int(
            grid["common_space_points"],
            name="common_space_points",
        )
        != 192
        or grid["fixed_candidate_reconstruction"]
        != "periodic_fourier_bandlimited"
        or grid["oracle_projection"] != "periodic_fourier_bandlimited"
    ):
        raise ValueError("grid hierarchy/reconstruction differs from the audit")
    physical_length = _finite_float(
        grid["physical_length"],
        name="physical_length",
        positive=True,
    )
    if (
        physical_length != 2.0 * np.pi
        or _finite_float(
            grid["physical_start_time"],
            name="physical_start_time",
        )
        != 0.0
        or _finite_float(
            grid["physical_final_time"],
            name="physical_final_time",
            positive=True,
        )
        != 0.2
        or _positive_int(
            grid["num_physical_steps"],
            name="num_physical_steps",
        )
        != 20
    ):
        raise ValueError("physical grid contract differs from Gate B")
    selector = _require_exact_keys(
        config["selector"],
        {
            "method",
            "reference_policy",
            "comparison_rank_relative_tolerance",
            "linear_relative_tolerance",
            "maximum_iterations",
            "selector_score_tie_tolerance",
        },
        name="selector config",
    )
    if (
        selector["method"] != "csr_p"
        or selector["reference_policy"] != "candidate_mean"
        or _finite_float(
            selector["comparison_rank_relative_tolerance"],
            name="comparison rank tolerance",
        )
        != 1.0e-10
        or _finite_float(
            selector["linear_relative_tolerance"],
            name="linear tolerance",
        )
        != 1.0e-10
        or _positive_int(
            selector["maximum_iterations"],
            name="maximum_iterations",
        )
        != 100
        or _finite_float(
            selector["selector_score_tie_tolerance"],
            name="selector score tie tolerance",
        )
        != 1.0e-12
    ):
        raise ValueError("selector contract is invalid")
    oracle = _require_exact_keys(
        config["oracle"],
        {
            "method",
            "dtype",
            "coarse_space_points",
            "oracle_space_points",
            "coarse_max_internal_physical_step",
            "oracle_max_internal_physical_step",
            "cfl_safety",
            "frozen_truth_solver_loss_error_bound",
            "truth_tie_policy",
        },
        name="oracle config",
    )
    if (
        oracle["method"] != "RK4"
        or oracle["dtype"] != "float64"
        or _positive_int(
            oracle["coarse_space_points"],
            name="coarse_space_points",
        )
        != 672
        or _positive_int(
            oracle["oracle_space_points"],
            name="oracle_space_points",
        )
        != 1344
        or _finite_float(oracle["cfl_safety"], name="cfl_safety")
        != 0.25
        or _finite_float(
            oracle["coarse_max_internal_physical_step"],
            name="coarse internal step",
            positive=True,
        )
        != 0.00028571428571428574
        or _finite_float(
            oracle["oracle_max_internal_physical_step"],
            name="oracle internal step",
            positive=True,
        )
        != 0.00014285714285714287
        or _finite_float(
            oracle["frozen_truth_solver_loss_error_bound"],
            name="truth solver loss error bound",
        )
        != 1.0e-6
        or oracle["truth_tie_policy"]
        != "max_10x_solver_bound_or_1e-3_median_loss"
    ):
        raise ValueError("oracle contract differs from the audited truth profile")
    audit = _require_exact_keys(
        config["audit"],
        {
            "grid_pairs",
            "residual_contract",
            "jacobian_probes",
            "restricted_stability_space",
            "candidate_change_metrics",
            "report_quantiles",
        },
        name="audit config",
    )
    pairs = tuple(tuple(int(v) for v in pair) for pair in audit["grid_pairs"])
    if (
        pairs != ((48, 96), (96, 192), (48, 192))
        or audit["residual_contract"] != "dx_l2_ic_plus_dt_dx_l2_pde"
        or audit["jacobian_probes"]
        != ["aligned_comparison_modes", "fine_shared_correction"]
        or audit["restricted_stability_space"]
        != "retained_terminal_comparison_induced_trajectory_span"
        or audit["candidate_change_metrics"]
        != ["terminal_dx_l2", "trajectory_dt_dx_l2"]
    ):
        raise ValueError("audit definitions differ from the frozen protocol")
    quantiles = tuple(float(value) for value in audit["report_quantiles"])
    if quantiles != (0.0, 0.25, 0.5, 0.75, 0.95, 1.0):
        raise ValueError("report quantiles differ from the frozen protocol")
    execution = _require_exact_keys(
        config["execution"],
        {
            "inference_batch_size",
            "diagnostic_workers",
            "truth_workers",
            "worker_thread_limit",
            "multiprocessing_start_method",
            "require_cuda",
            "native_replay_absolute_tolerance",
            "artifacts_root",
        },
        name="execution config",
    )
    for name in (
        "inference_batch_size",
        "diagnostic_workers",
        "truth_workers",
        "worker_thread_limit",
    ):
        _positive_int(execution[name], name=name)
    if (
        execution["multiprocessing_start_method"] not in {"spawn", "forkserver"}
        or execution["require_cuda"] is not True
        or _finite_float(
            execution["native_replay_absolute_tolerance"],
            name="native replay tolerance",
        )
        <= 0.0
        or not isinstance(execution["artifacts_root"], str)
        or not Path(execution["artifacts_root"]).is_absolute()
    ):
        raise ValueError("execution contract is invalid")
    return config


def _write_new_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_new_bytes(
        path,
        (
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )


def _write_new_npz(path: Path, payload: Mapping[str, NDArray[Any]]) -> None:
    stream = io.BytesIO()
    np.savez_compressed(stream, **payload)
    _write_new_bytes(path, stream.getvalue())


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "commit": commit,
        "dirty": bool(status.strip()),
        "status_porcelain": status.splitlines(),
    }


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_repository_path(
    value: str | Path,
    *,
    repository_root: Path,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = repository_root / path
    return path.resolve()


def _audit_source_paths(
    config: Mapping[str, Any],
    *,
    config_path: Path,
    repository_root: Path,
) -> dict[str, Path]:
    prediction_bundle = _resolve_repository_path(
        config["source"]["prediction_bundle"],
        repository_root=repository_root,
    )
    return {
        "prediction_bundle": prediction_bundle,
        "prediction_sidecar": prediction_bundle.with_suffix(".json"),
        "candidate_manifest": _resolve_repository_path(
            config["source"]["candidate_manifest"],
            repository_root=repository_root,
        ),
        "protocol_config": _resolve_repository_path(
            config["source"]["protocol_config"],
            repository_root=repository_root,
        ),
        "audit_config": _resolve_repository_path(
            config_path,
            repository_root=repository_root,
        ),
    }


def _audit_code_paths(repository_root: Path) -> dict[str, Path]:
    return {
        "multigrid.py": (
            repository_root / "src" / "opproprank" / "multigrid.py"
        ),
        "multigrid_pipeline.py": (
            repository_root
            / "src"
            / "opproprank"
            / "multigrid_pipeline.py"
        ),
        "burgers.py": (
            repository_root / "src" / "opproprank" / "burgers.py"
        ),
        "data.py": repository_root / "src" / "opproprank" / "data.py",
        "library.py": (
            repository_root / "src" / "opproprank" / "library.py"
        ),
        "models.py": (
            repository_root / "src" / "opproprank" / "models.py"
        ),
        "run_burgers_multigrid_audit.py": (
            repository_root
            / "scripts"
            / "run_burgers_multigrid_audit.py"
        ),
    }


def _verify_frozen_protocol(
    *,
    config_path: Path,
    output_directory: Path,
    pretruth_manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Re-bind every mutable input to the pretruth protocol snapshot."""

    repository_root = _repository_root()
    config = load_multigrid_config(config_path)
    protocol_path = output_directory / "LOSS_GRID_PROTOCOL_FROZEN.json"
    manifest_protocol = _require_exact_keys(
        pretruth_manifest.get("protocol"),
        {"path", "sha256"},
        name="pretruth protocol reference",
    )
    if (
        Path(manifest_protocol["path"]).resolve() != protocol_path.resolve()
        or _file_sha256(protocol_path) != manifest_protocol["sha256"]
    ):
        raise RuntimeError("frozen protocol path or digest changed after prepare")
    protocol = _read_json(protocol_path)
    if (
        protocol.get("schema") != PROTOCOL_SCHEMA
        or protocol.get("truth_accessed") is not False
        or protocol.get("resolved_config") != config
    ):
        raise RuntimeError("current config differs from the frozen protocol")

    source_paths = _audit_source_paths(
        config,
        config_path=config_path,
        repository_root=repository_root,
    )
    code_paths = _audit_code_paths(repository_root)
    for path in (*source_paths.values(), *code_paths.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    observed_source_paths = {
        name: str(path.resolve()) for name, path in source_paths.items()
    }
    observed_source_sha256 = {
        name: _file_sha256(path) for name, path in source_paths.items()
    }
    observed_code_sha256 = {
        name: _file_sha256(path) for name, path in code_paths.items()
    }
    if (
        protocol.get("source_paths") != observed_source_paths
        or protocol.get("source_sha256") != observed_source_sha256
        or protocol.get("code_sha256") != observed_code_sha256
        or protocol.get("config_sha256")
        != observed_source_sha256["audit_config"]
        or pretruth_manifest.get("source_sha256")
        != observed_source_sha256
    ):
        raise RuntimeError(
            "config, source, or code changed after the pretruth freeze"
        )
    return config, protocol, protocol_path


def _initialize_worker(thread_limit: int) -> None:
    rendered = str(thread_limit)
    for name in _THREAD_LIMIT_VARIABLES:
        os.environ[name] = rendered


def _quantile_summary(
    values: NDArray[Any],
    quantiles: Sequence[float],
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {
            "count": int(array.size),
            "finite_count": 0,
            "quantiles": {},
        }
    return {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "mean": float(np.mean(finite)),
        "standard_deviation": float(np.std(finite)),
        "quantiles": {
            f"{float(q):.2f}": float(np.quantile(finite, q))
            for q in quantiles
        },
    }


def _load_fno8_source(
    config: Mapping[str, Any],
    *,
    sample_limit: int | None,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    tuple[tuple[dict[str, Any], Mapping[str, Any]], ...],
]:
    source = config["source"]
    bundle_path = Path(source["prediction_bundle"])
    manifest_path = Path(source["candidate_manifest"])
    bundle = library_module.load_truth_free_ood_bundle(bundle_path)
    manifest, _ = library_module._read_json_mapping(
        manifest_path,
        name="candidate manifest",
    )
    first_metrics = manifest["candidates"][0]["id_validation"]
    loaded = library_module._validate_manifest_for_prediction(
        manifest,
        schema=library_module.CANDIDATE_LIBRARY_SCHEMA,
        expected_seeds=tuple(manifest["seeds"]),
        expected_checkpoint_epochs=tuple(manifest["checkpoint_epochs"]),
        expected_model_config=manifest["model_config"],
        expected_training_config=manifest["training_config"],
        expected_sample_count=int(first_metrics["sample_count"]),
        expected_output_shape=tuple(first_metrics["output_shape"]),
    )
    if (
        bundle["candidate_ids"].tolist()
        != [record["candidate_id"] for record, _ in loaded]
        or bundle["candidate_checkpoint_sha256"].tolist()
        != [record["checkpoint_sha256"] for record, _ in loaded]
        or bundle["candidate_seed"].tolist()
        != [record["seed"] for record, _ in loaded]
        or bundle["candidate_checkpoint_epoch"].tolist()
        != [record["epoch"] for record, _ in loaded]
    ):
        raise RuntimeError("prediction bundle and candidate manifest disagree")
    if sample_limit is not None:
        if not 1 <= sample_limit <= int(bundle["sample_ids"].size):
            raise ValueError("sample_limit lies outside the source bundle")
        for name in (
            "sample_ids",
            "sample_split_labels",
            "candidate_trajectories",
            "initial_states",
            "viscosities",
            "forcing_trajectories",
            "input_descriptors_json",
        ):
            bundle[name] = bundle[name][:sample_limit]
        bundle["input_descriptors"] = bundle["input_descriptors"][:sample_limit]
    return bundle, manifest, loaded


def _materialize_inputs_by_grid(
    config: Mapping[str, Any],
    source_bundle: Mapping[str, Any],
) -> dict[int, library_module.OODInputArrays]:
    grid_config = config["grid"]
    time_grid = TimeGrid.uniform(
        physical_start_time=float(grid_config["physical_start_time"]),
        physical_final_time=float(grid_config["physical_final_time"]),
        num_physical_steps=int(grid_config["num_physical_steps"]),
    )
    result: dict[int, library_module.OODInputArrays] = {}
    sample_count = int(source_bundle["sample_ids"].size)
    for space_count in grid_config["diagnostic_space_points"]:
        grid = PeriodicFourierGrid(
            num_points=int(space_count),
            physical_length=float(grid_config["physical_length"]),
        )
        inputs = library_module.materialize_pilot_ood_inputs(
            protocol_config_path=Path(config["source"]["protocol_config"]),
            grid=grid,
            time_grid=time_grid,
            split_counts=config["source"]["split_counts"],
        )
        if (
            tuple(inputs.sample_ids[:sample_count])
            != tuple(source_bundle["sample_ids"].tolist())
            or tuple(inputs.sample_split_labels[:sample_count])
            != tuple(source_bundle["sample_split_labels"].tolist())
            or tuple(inputs.input_descriptors[:sample_count])
            != tuple(source_bundle["input_descriptors"])
        ):
            raise RuntimeError("reconstructed grid inputs differ from source samples")
        # Keep the complete 90-sample inference batch even for a sanity
        # prefix.  FFT kernels can have batch-shape-dependent roundoff; using
        # the original batch context permits a meaningful replay check against
        # the frozen production bundle.  Downstream diagnostics slice the
        # requested prefix only after inference.
        result[int(space_count)] = inputs
    native = result[int(grid_config["native_space_points"])]
    for name, source_name in (
        ("initial_states", "initial_states"),
        ("viscosities", "viscosities"),
        ("forcing_trajectories", "forcing_trajectories"),
    ):
        if not np.array_equal(
            getattr(native, name)[:sample_count],
            source_bundle[source_name],
        ):
            raise RuntimeError(f"native reconstructed {name} differs from source")
    return result


def _infer_same_checkpoints(
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    loaded_candidates: Sequence[
        tuple[dict[str, Any], Mapping[str, Any]]
    ],
    inputs_by_grid: Mapping[int, library_module.OODInputArrays],
    source_bundle: Mapping[str, Any],
) -> tuple[dict[int, Float32Array], list[dict[str, Any]], float]:
    execution = config["execution"]
    if execution["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError("multigrid checkpoint reevaluation requires CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    grids = tuple(int(value) for value in config["grid"]["diagnostic_space_points"])
    requested_sample_count = int(source_bundle["sample_ids"].size)
    per_grid_predictions: dict[int, list[Float32Array]] = {
        grid: [] for grid in grids
    }
    timings: list[dict[str, Any]] = []
    for record, checkpoint in loaded_candidates:
        model = library_module._load_candidate_model(
            record,
            checkpoint,
            device=device,
            expected_model_config=manifest["model_config"],
        )
        for grid in grids:
            values, seconds = library_module._predict_candidate(
                model,
                inputs_by_grid[grid].features,
                batch_size=int(execution["inference_batch_size"]),
                device=device,
            )
            per_grid_predictions[grid].append(
                values[:requested_sample_count]
            )
            timings.append(
                {
                    "candidate_id": record["candidate_id"],
                    "space_points": grid,
                    "seconds": float(seconds),
                    "seconds_per_sample": float(
                        seconds / values.shape[0]
                    ),
                    "inference_sample_count": int(values.shape[0]),
                    "retained_audit_sample_count": requested_sample_count,
                }
            )
        del model
    stacked = {
        grid: np.stack(values, axis=1)
        for grid, values in per_grid_predictions.items()
    }
    native_grid = int(config["grid"]["native_space_points"])
    replay_error = float(
        np.max(
            np.abs(
                stacked[native_grid].astype(np.float64)
                - np.asarray(
                    source_bundle["candidate_trajectories"],
                    dtype=np.float64,
                )
            )
        )
    )
    if replay_error > float(execution["native_replay_absolute_tolerance"]):
        raise RuntimeError(
            "native checkpoint replay differs from the frozen source bundle: "
            f"{replay_error}"
        )
    return stacked, timings, replay_error


def _comparison_operator_mismatch(
    coarse_candidates: FloatArray,
    fine_candidates: FloatArray,
    *,
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
    fine_retained_singular_value: float | None,
) -> dict[str, float | None]:
    if not np.isclose(
        coarse_grid.physical_length,
        fine_grid.physical_length,
        rtol=0.0,
        atol=64.0
        * np.finfo(np.float64).eps
        * max(
            abs(coarse_grid.physical_length),
            abs(fine_grid.physical_length),
            1.0,
        ),
    ):
        raise ValueError("comparison grids have different physical lengths")
    if fine_grid.num_points < coarse_grid.num_points:
        raise ValueError("fine comparison grid is smaller than coarse grid")
    coarse_differences = (
        coarse_candidates[1:, -1] - coarse_candidates[0, -1]
    ).T
    fine_differences = (
        fine_candidates[1:, -1] - fine_candidates[0, -1]
    ).T
    coarse_lift = periodic_fourier_resample(
        coarse_differences.T,
        fine_grid.num_points,
    ).T
    difference = np.sqrt(fine_grid.physical_spacing) * (
        coarse_lift - fine_differences
    )
    fine_operator = (
        np.sqrt(fine_grid.physical_spacing) * fine_differences
    )
    absolute = float(np.linalg.norm(difference, ord=2))
    fine_norm = float(np.linalg.norm(fine_operator, ord=2))
    gamma = (
        None
        if fine_retained_singular_value is None
        else float(fine_retained_singular_value)
    )
    return {
        "absolute_spectral_norm": absolute,
        "relative_to_fine_operator": float(
            absolute / max(fine_norm, np.finfo(float).tiny)
        ),
        "fine_min_retained_singular_value": gamma,
        "epsilon_over_gamma": (
            None
            if gamma is None
            else float(absolute / max(gamma, np.finfo(float).tiny))
        ),
    }


def _sample_pretruth_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    grids = tuple(int(value) for value in arguments["grids"])
    grid_pairs = tuple(
        (int(pair[0]), int(pair[1]))
        for pair in arguments["grid_pairs"]
    )
    physical_length = float(arguments["physical_length"])
    time_grid = TimeGrid.from_physical(arguments["physical_times"])
    viscosity = float(arguments["viscosity"])
    fixed = {
        grid: np.asarray(arguments["fixed"][grid], dtype=np.float64)
        for grid in grids
    }
    native = {
        grid: np.asarray(arguments["native"][grid], dtype=np.float64)
        for grid in grids
    }
    initial = {
        grid: np.asarray(arguments["initial"][grid], dtype=np.float64)
        for grid in grids
    }
    forcing = {
        grid: np.asarray(arguments["forcing"][grid], dtype=np.float64)
        for grid in grids
    }
    audit_by_scenario: dict[str, dict[int, Any]] = {
        scenario: {} for scenario in SCENARIOS
    }
    candidates_by_scenario = {
        "fixed_candidate": fixed,
        "checkpoint_reevaluation": native,
    }
    for scenario, candidate_grids in candidates_by_scenario.items():
        for space_count in grids:
            audit_by_scenario[scenario][space_count] = csr_grid_audit(
                candidate_grids[space_count],
                initial_state=initial[space_count],
                viscosity=viscosity,
                time_grid=time_grid,
                grid=PeriodicFourierGrid(
                    num_points=space_count,
                    physical_length=physical_length,
                ),
                forcing=forcing[space_count],
                rank_relative_tolerance=float(
                    arguments["rank_relative_tolerance"]
                ),
                linear_relative_tolerance=float(
                    arguments["linear_relative_tolerance"]
                ),
                maximum_iterations=int(arguments["maximum_iterations"]),
            )

    common_space_count = int(arguments["common_space_points"])
    common_grid = PeriodicFourierGrid(
        num_points=common_space_count,
        physical_length=physical_length,
    )
    native_on_common_records: dict[int, dict[str, Any]] = {}
    for source_space_count in grids:
        if source_space_count == common_space_count:
            common_audit = audit_by_scenario[
                "checkpoint_reevaluation"
            ][common_space_count]
        else:
            common_audit = csr_grid_audit(
                periodic_fourier_resample(
                    native[source_space_count],
                    common_space_count,
                ),
                initial_state=initial[common_space_count],
                viscosity=viscosity,
                time_grid=time_grid,
                grid=common_grid,
                forcing=forcing[common_space_count],
                rank_relative_tolerance=float(
                    arguments["rank_relative_tolerance"]
                ),
                linear_relative_tolerance=float(
                    arguments["linear_relative_tolerance"]
                ),
                maximum_iterations=int(arguments["maximum_iterations"]),
            )
        native_on_common_records[source_space_count] = {
            "scores": common_audit.scores,
            "ordering": common_audit.ordering,
            "score_gap": common_audit.score_gap,
            "relative_linear_residual": (
                common_audit.relative_linear_residual
            ),
        }

    grid_records: dict[str, dict[int, dict[str, Any]]] = {
        scenario: {} for scenario in SCENARIOS
    }
    for scenario in SCENARIOS:
        for space_count in grids:
            audit = audit_by_scenario[scenario][space_count]
            restricted = audit.restricted
            grid_records[scenario][space_count] = {
                "scores": audit.scores,
                "ordering": audit.ordering,
                "score_gap": audit.score_gap,
                "comparison_singular_values": (
                    audit.comparison.singular_values
                ),
                "comparison_centered_singular_values": (
                    audit.comparison.centered_singular_values
                ),
                "comparison_rank": audit.comparison.rank,
                "comparison_absolute_tolerance": (
                    audit.comparison.absolute_tolerance
                ),
                "relative_linear_residual": (
                    audit.relative_linear_residual
                ),
                "linear_iterations": audit.linear_iterations,
                "restricted_status": restricted["status"],
                "restricted_jacobian_singular_values": np.asarray(
                    restricted["restricted_jacobian_singular_values"],
                    dtype=np.float64,
                ),
                "task_normalized_residual_singular_values": np.asarray(
                    restricted[
                        "task_normalized_residual_singular_values"
                    ],
                    dtype=np.float64,
                ),
                "restricted_jacobian_min_gain": restricted[
                    "restricted_jacobian_min_gain"
                ],
                "restricted_jacobian_max_gain": restricted[
                    "restricted_jacobian_max_gain"
                ],
                "restricted_jacobian_condition": restricted[
                    "restricted_jacobian_condition"
                ],
                "restricted_task_decoder_gain": restricted[
                    "restricted_task_decoder_gain"
                ],
            }

    cross_records: dict[str, dict[tuple[int, int], dict[str, Any]]] = {
        scenario: {} for scenario in SCENARIOS
    }
    for scenario in SCENARIOS:
        candidates = candidates_by_scenario[scenario]
        for coarse_count, fine_count in grid_pairs:
            coarse_grid = PeriodicFourierGrid(
                num_points=coarse_count,
                physical_length=physical_length,
            )
            fine_grid = PeriodicFourierGrid(
                num_points=fine_count,
                physical_length=physical_length,
            )
            coarse_audit = audit_by_scenario[scenario][coarse_count]
            fine_audit = audit_by_scenario[scenario][fine_count]
            fine_gamma = (
                None
                if fine_audit.comparison.rank == 0
                else float(
                    fine_audit.comparison.singular_values[
                        fine_audit.comparison.rank - 1
                    ]
                )
            )
            coefficients = (
                fine_audit.comparison.normalized_coefficients
            )
            coarse_modes, coarse_actions = (
                comparison_mode_jacobian_actions(
                    candidates[coarse_count],
                    coarse_audit.reference_trajectory,
                    coefficients,
                    viscosity=viscosity,
                    time_grid=time_grid,
                    grid=coarse_grid,
                )
            )
            fine_modes, fine_actions = comparison_mode_jacobian_actions(
                candidates[fine_count],
                fine_audit.reference_trajectory,
                coefficients,
                viscosity=viscosity,
                time_grid=time_grid,
                grid=fine_grid,
            )
            if coarse_modes.shape[0] != fine_modes.shape[0]:
                raise RuntimeError("aligned comparison mode count changed")
            cross_records[scenario][(coarse_count, fine_count)] = {
                "principal_angles": comparison_principal_angles(
                    coarse_audit.comparison.basis,
                    fine_audit.comparison.basis,
                    coarse_grid=coarse_grid,
                    fine_grid=fine_grid,
                ),
                "comparison_operator_mismatch": (
                    _comparison_operator_mismatch(
                        candidates[coarse_count],
                        candidates[fine_count],
                        coarse_grid=coarse_grid,
                        fine_grid=fine_grid,
                        fine_retained_singular_value=fine_gamma,
                    )
                ),
                "residual_mismatch": residual_mismatch(
                    coarse_audit.reference_defect_blocks,
                    fine_audit.reference_defect_blocks,
                    time_grid=time_grid,
                    coarse_grid=coarse_grid,
                    fine_grid=fine_grid,
                ),
                "jacobian_mode_mismatch": jacobian_mode_mismatch(
                    coarse_actions,
                    fine_actions,
                    fine_modes,
                    time_grid=time_grid,
                    coarse_grid=coarse_grid,
                    fine_grid=fine_grid,
                ),
                "correction_probe_mismatch": (
                    correction_probe_jacobian_mismatch(
                        coarse_reference=(
                            coarse_audit.reference_trajectory
                        ),
                        fine_reference=fine_audit.reference_trajectory,
                        fine_correction=(
                            fine_audit.correction_trajectory
                        ),
                        viscosity=viscosity,
                        time_grid=time_grid,
                        coarse_grid=coarse_grid,
                        fine_grid=fine_grid,
                    )
                ),
            }

    change = {
        space_count: candidate_change_metrics(
            native[space_count],
            fixed[space_count],
            time_grid=time_grid,
            grid=PeriodicFourierGrid(
                num_points=space_count,
                physical_length=physical_length,
            ),
        )
        for space_count in grids
    }
    return {
        "sample_index": int(arguments["sample_index"]),
        "grid_records": grid_records,
        "cross_records": cross_records,
        "candidate_change": change,
        "native_on_common_records": native_on_common_records,
    }


def _allocate_pretruth_arrays(
    *,
    sample_count: int,
    candidate_count: int,
    grids: Sequence[int],
    grid_pairs: Sequence[tuple[int, int]],
) -> dict[str, NDArray[Any]]:
    scenario_count = len(SCENARIOS)
    grid_count = len(grids)
    pair_count = len(grid_pairs)
    max_rank = candidate_count - 1
    shape_scores = (scenario_count, grid_count, sample_count, candidate_count)
    shape_ranked = (scenario_count, grid_count, sample_count, max_rank)
    shape_scalar = (scenario_count, grid_count, sample_count)
    shape_cross = (scenario_count, pair_count, sample_count)
    return {
        "scores": np.full(shape_scores, np.nan, dtype=np.float64),
        "ordering": np.full(shape_scores, -1, dtype=np.int64),
        "selected_index": np.full(shape_scalar, -1, dtype=np.int64),
        "score_gap": np.full(shape_scalar, np.nan, dtype=np.float64),
        "comparison_singular_values": np.full(
            shape_ranked,
            np.nan,
            dtype=np.float64,
        ),
        "comparison_centered_singular_values": np.full(
            shape_ranked,
            np.nan,
            dtype=np.float64,
        ),
        "comparison_rank": np.full(shape_scalar, -1, dtype=np.int64),
        "comparison_absolute_tolerance": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "relative_linear_residual": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "linear_iterations": np.full(shape_scalar, -1, dtype=np.int64),
        "restricted_jacobian_singular_values": np.full(
            shape_ranked,
            np.nan,
            dtype=np.float64,
        ),
        "task_normalized_residual_singular_values": np.full(
            shape_ranked,
            np.nan,
            dtype=np.float64,
        ),
        "restricted_jacobian_min_gain": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "restricted_jacobian_max_gain": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "restricted_jacobian_condition": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "restricted_task_decoder_gain": np.full(
            shape_scalar,
            np.nan,
            dtype=np.float64,
        ),
        "restricted_status": np.full(
            shape_scalar,
            "",
            dtype="<U64",
        ),
        "principal_angle_max_degrees": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "projector_distance_2": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "comparison_operator_mismatch_absolute": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "comparison_operator_mismatch_relative": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "comparison_operator_epsilon_over_gamma": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "residual_mismatch_absolute": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "residual_mismatch_relative": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "jacobian_epsilon_restricted_max": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "jacobian_relative_action_max": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "jacobian_relative_action_status": np.full(
            shape_cross,
            "",
            dtype="<U64",
        ),
        "correction_probe_jacobian_absolute": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "correction_probe_jacobian_relative": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "correction_probe_jacobian_operator_normalized": np.full(
            shape_cross,
            np.nan,
            dtype=np.float64,
        ),
        "candidate_change_terminal_absolute": np.full(
            (grid_count, sample_count, candidate_count),
            np.nan,
            dtype=np.float64,
        ),
        "candidate_change_terminal_relative": np.full(
            (grid_count, sample_count, candidate_count),
            np.nan,
            dtype=np.float64,
        ),
        "candidate_change_trajectory_absolute": np.full(
            (grid_count, sample_count, candidate_count),
            np.nan,
            dtype=np.float64,
        ),
        "candidate_change_trajectory_relative": np.full(
            (grid_count, sample_count, candidate_count),
            np.nan,
            dtype=np.float64,
        ),
        "native_on_common_scores": np.full(
            (grid_count, sample_count, candidate_count),
            np.nan,
            dtype=np.float64,
        ),
        "native_on_common_selected_index": np.full(
            (grid_count, sample_count),
            -1,
            dtype=np.int64,
        ),
        "native_on_common_score_gap": np.full(
            (grid_count, sample_count),
            np.nan,
            dtype=np.float64,
        ),
        "native_on_common_relative_linear_residual": np.full(
            (grid_count, sample_count),
            np.nan,
            dtype=np.float64,
        ),
    }


def _collate_pretruth_result(
    arrays: dict[str, NDArray[Any]],
    result: Mapping[str, Any],
    *,
    grids: Sequence[int],
    grid_pairs: Sequence[tuple[int, int]],
) -> None:
    sample_index = int(result["sample_index"])
    for scenario_index, scenario in enumerate(SCENARIOS):
        for grid_index, space_count in enumerate(grids):
            record = result["grid_records"][scenario][space_count]
            scores = np.asarray(record["scores"], dtype=np.float64)
            ordering = np.asarray(record["ordering"], dtype=np.int64)
            arrays["scores"][
                scenario_index, grid_index, sample_index
            ] = scores
            arrays["ordering"][
                scenario_index, grid_index, sample_index
            ] = ordering
            arrays["selected_index"][
                scenario_index, grid_index, sample_index
            ] = int(ordering[0])
            arrays["score_gap"][
                scenario_index, grid_index, sample_index
            ] = float(record["score_gap"])
            singular_values = np.asarray(
                record["comparison_singular_values"],
                dtype=np.float64,
            )
            arrays["comparison_singular_values"][
                scenario_index,
                grid_index,
                sample_index,
                : singular_values.size,
            ] = singular_values
            centered_singular_values = np.asarray(
                record["comparison_centered_singular_values"],
                dtype=np.float64,
            )
            arrays["comparison_centered_singular_values"][
                scenario_index,
                grid_index,
                sample_index,
                : centered_singular_values.size,
            ] = centered_singular_values
            rank = int(record["comparison_rank"])
            arrays["comparison_rank"][
                scenario_index, grid_index, sample_index
            ] = rank
            arrays["comparison_absolute_tolerance"][
                scenario_index, grid_index, sample_index
            ] = float(record["comparison_absolute_tolerance"])
            arrays["relative_linear_residual"][
                scenario_index, grid_index, sample_index
            ] = float(record["relative_linear_residual"])
            arrays["linear_iterations"][
                scenario_index, grid_index, sample_index
            ] = int(record["linear_iterations"])
            arrays["restricted_status"][
                scenario_index, grid_index, sample_index
            ] = str(record["restricted_status"])
            for output_name, record_name in (
                (
                    "restricted_jacobian_singular_values",
                    "restricted_jacobian_singular_values",
                ),
                (
                    "task_normalized_residual_singular_values",
                    "task_normalized_residual_singular_values",
                ),
            ):
                values = np.asarray(record[record_name], dtype=np.float64)
                arrays[output_name][
                    scenario_index,
                    grid_index,
                    sample_index,
                    : values.size,
                ] = values
            for name in (
                "restricted_jacobian_min_gain",
                "restricted_jacobian_max_gain",
                "restricted_jacobian_condition",
                "restricted_task_decoder_gain",
            ):
                value = record[name]
                arrays[name][
                    scenario_index, grid_index, sample_index
                ] = np.nan if value is None else float(value)

        for pair_index, pair in enumerate(grid_pairs):
            record = result["cross_records"][scenario][pair]
            angles = record["principal_angles"]
            operator = record["comparison_operator_mismatch"]
            residual = record["residual_mismatch"]
            jacobian = record["jacobian_mode_mismatch"]
            correction = record["correction_probe_mismatch"]
            indices = (scenario_index, pair_index, sample_index)
            arrays["principal_angle_max_degrees"][indices] = float(
                angles["maximum_angle_degrees"]
            )
            arrays["projector_distance_2"][indices] = float(
                angles["projector_distance_2"]
            )
            arrays["comparison_operator_mismatch_absolute"][indices] = float(
                operator["absolute_spectral_norm"]
            )
            arrays["comparison_operator_mismatch_relative"][indices] = float(
                operator["relative_to_fine_operator"]
            )
            arrays["comparison_operator_epsilon_over_gamma"][indices] = (
                np.nan
                if operator["epsilon_over_gamma"] is None
                else float(operator["epsilon_over_gamma"])
            )
            arrays["residual_mismatch_absolute"][indices] = float(
                residual["absolute"]
            )
            arrays["residual_mismatch_relative"][indices] = float(
                residual["relative_to_fine"]
            )
            arrays["jacobian_epsilon_restricted_max"][indices] = float(
                jacobian["epsilon_J_restricted_max"]
            )
            relative_action = jacobian["relative_action_max"]
            arrays["jacobian_relative_action_max"][indices] = (
                np.nan
                if relative_action is None
                else float(relative_action)
            )
            arrays["jacobian_relative_action_status"][indices] = str(
                jacobian["relative_action_status"]
            )
            arrays["correction_probe_jacobian_absolute"][indices] = float(
                correction["absolute"]
            )
            arrays["correction_probe_jacobian_relative"][indices] = float(
                correction["relative_to_fine_action"]
            )
            arrays[
                "correction_probe_jacobian_operator_normalized"
            ][indices] = float(correction["operator_normalized"])

    for grid_index, space_count in enumerate(grids):
        change = result["candidate_change"][space_count]
        for output_name, record_name in (
            (
                "candidate_change_terminal_absolute",
                "terminal_absolute",
            ),
            (
                "candidate_change_terminal_relative",
                "terminal_relative",
            ),
            (
                "candidate_change_trajectory_absolute",
                "trajectory_absolute",
            ),
            (
                "candidate_change_trajectory_relative",
                "trajectory_relative",
            ),
        ):
            arrays[output_name][grid_index, sample_index] = np.asarray(
                change[record_name],
                dtype=np.float64,
            )
        common_record = result["native_on_common_records"][space_count]
        arrays["native_on_common_scores"][
            grid_index, sample_index
        ] = np.asarray(common_record["scores"], dtype=np.float64)
        arrays["native_on_common_selected_index"][
            grid_index, sample_index
        ] = int(np.asarray(common_record["ordering"])[0])
        arrays["native_on_common_score_gap"][
            grid_index, sample_index
        ] = float(common_record["score_gap"])
        arrays["native_on_common_relative_linear_residual"][
            grid_index, sample_index
        ] = float(common_record["relative_linear_residual"])


def _pretruth_summary(
    arrays: Mapping[str, NDArray[Any]],
    *,
    grids: Sequence[int],
    grid_pairs: Sequence[tuple[int, int]],
    quantiles: Sequence[float],
    inference_timings: Sequence[Mapping[str, Any]],
    native_replay_error: float,
) -> dict[str, Any]:
    per_grid: dict[str, Any] = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        per_grid[scenario] = {}
        for grid_index, space_count in enumerate(grids):
            ranks = arrays["comparison_rank"][
                scenario_index, grid_index
            ]
            minimum_singular = np.asarray(
                [
                    arrays["comparison_singular_values"][
                        scenario_index,
                        grid_index,
                        sample_index,
                        int(rank) - 1,
                    ]
                    if int(rank) > 0
                    else np.nan
                    for sample_index, rank in enumerate(ranks)
                ],
                dtype=np.float64,
            )
            singular_spectrum = np.asarray(
                arrays["comparison_singular_values"][
                    scenario_index, grid_index
                ],
                dtype=np.float64,
            )
            centered_spectrum = np.asarray(
                arrays["comparison_centered_singular_values"][
                    scenario_index, grid_index
                ],
                dtype=np.float64,
            )
            leading = singular_spectrum[:, :1]
            relative_spectrum = singular_spectrum / np.where(
                np.isfinite(leading) & (leading > 0.0),
                leading,
                np.nan,
            )
            centered_leading = centered_spectrum[:, :1]
            relative_centered_spectrum = centered_spectrum / np.where(
                np.isfinite(centered_leading) & (centered_leading > 0.0),
                centered_leading,
                np.nan,
            )
            per_grid[scenario][str(space_count)] = {
                "comparison_rank": _quantile_summary(ranks, quantiles),
                "comparison_singular_value_spectrum": {
                    str(index + 1): {
                        "absolute": _quantile_summary(
                            singular_spectrum[:, index],
                            quantiles,
                        ),
                        "relative_to_leading": _quantile_summary(
                            relative_spectrum[:, index],
                            quantiles,
                        ),
                    }
                    for index in range(singular_spectrum.shape[1])
                },
                "comparison_centered_singular_value_spectrum": {
                    str(index + 1): {
                        "absolute": _quantile_summary(
                            centered_spectrum[:, index],
                            quantiles,
                        ),
                        "relative_to_leading": _quantile_summary(
                            relative_centered_spectrum[:, index],
                            quantiles,
                        ),
                    }
                    for index in range(centered_spectrum.shape[1])
                },
                "minimum_retained_singular_value": _quantile_summary(
                    minimum_singular,
                    quantiles,
                ),
                "score_gap": _quantile_summary(
                    arrays["score_gap"][scenario_index, grid_index],
                    quantiles,
                ),
                "relative_linear_residual": _quantile_summary(
                    arrays["relative_linear_residual"][
                        scenario_index, grid_index
                    ],
                    quantiles,
                ),
                "linear_iterations": _quantile_summary(
                    arrays["linear_iterations"][
                        scenario_index, grid_index
                    ],
                    quantiles,
                ),
                "restricted_jacobian_min_gain": _quantile_summary(
                    arrays["restricted_jacobian_min_gain"][
                        scenario_index, grid_index
                    ],
                    quantiles,
                ),
                "restricted_jacobian_condition": _quantile_summary(
                    arrays["restricted_jacobian_condition"][
                        scenario_index, grid_index
                    ],
                    quantiles,
                ),
                "restricted_task_decoder_gain": _quantile_summary(
                    arrays["restricted_task_decoder_gain"][
                        scenario_index, grid_index
                    ],
                    quantiles,
                ),
                "restricted_status_counts": {
                    str(value): int(count)
                    for value, count in zip(
                        *np.unique(
                            arrays["restricted_status"][
                                scenario_index, grid_index
                            ],
                            return_counts=True,
                        ),
                        strict=True,
                    )
                },
            }
    cross_grid: dict[str, Any] = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        cross_grid[scenario] = {}
        for pair_index, pair in enumerate(grid_pairs):
            key = f"{pair[0]}_to_{pair[1]}"
            cross_grid[scenario][key] = {
                "principal_angle_max_degrees": _quantile_summary(
                    arrays["principal_angle_max_degrees"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "projector_distance_2": _quantile_summary(
                    arrays["projector_distance_2"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "comparison_operator_mismatch_relative": (
                    _quantile_summary(
                        arrays[
                            "comparison_operator_mismatch_relative"
                        ][scenario_index, pair_index],
                        quantiles,
                    )
                ),
                "comparison_operator_epsilon_over_gamma": (
                    _quantile_summary(
                        arrays[
                            "comparison_operator_epsilon_over_gamma"
                        ][scenario_index, pair_index],
                        quantiles,
                    )
                ),
                "residual_mismatch_absolute": _quantile_summary(
                    arrays["residual_mismatch_absolute"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "residual_mismatch_relative": _quantile_summary(
                    arrays["residual_mismatch_relative"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "jacobian_epsilon_restricted_max": _quantile_summary(
                    arrays["jacobian_epsilon_restricted_max"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "jacobian_relative_action_max": _quantile_summary(
                    arrays["jacobian_relative_action_max"][
                        scenario_index, pair_index
                    ],
                    quantiles,
                ),
                "jacobian_relative_action_status_counts": {
                    str(status): int(count)
                    for status, count in zip(
                        *np.unique(
                            arrays["jacobian_relative_action_status"][
                                scenario_index, pair_index
                            ],
                            return_counts=True,
                        ),
                        strict=True,
                    )
                },
                "correction_probe_jacobian_operator_normalized": (
                    _quantile_summary(
                        arrays[
                            "correction_probe_jacobian_operator_normalized"
                        ][scenario_index, pair_index],
                        quantiles,
                    )
                ),
            }
    candidate_change = {
        str(space_count): {
            "terminal_absolute": _quantile_summary(
                arrays["candidate_change_terminal_absolute"][grid_index],
                quantiles,
            ),
            "terminal_relative": _quantile_summary(
                arrays["candidate_change_terminal_relative"][grid_index],
                quantiles,
            ),
            "trajectory_absolute": _quantile_summary(
                arrays["candidate_change_trajectory_absolute"][grid_index],
                quantiles,
            ),
            "trajectory_relative": _quantile_summary(
                arrays["candidate_change_trajectory_relative"][grid_index],
                quantiles,
            ),
        }
        for grid_index, space_count in enumerate(grids)
    }
    factorial_common_diagnostic = {
        str(space_count): {
            "score_gap": _quantile_summary(
                arrays["native_on_common_score_gap"][grid_index],
                quantiles,
            ),
            "relative_linear_residual": _quantile_summary(
                arrays[
                    "native_on_common_relative_linear_residual"
                ][grid_index],
                quantiles,
            ),
        }
        for grid_index, space_count in enumerate(grids)
    }
    return {
        "schema": PRETRUTH_AUDIT_SCHEMA,
        "created_at_utc": _utc_now(),
        "phase": "truth_free_diagnostics_complete",
        "truth_accessed_by_this_phase": False,
        "prior_pilot_truth_was_already_revealed": True,
        "confirmatory_eligible": False,
        "native_replay_max_absolute_error": native_replay_error,
        "per_grid": per_grid,
        "cross_grid": cross_grid,
        "candidate_change": candidate_change,
        "factorial_common_diagnostic": factorial_common_diagnostic,
        "checkpoint_inference": list(inference_timings),
    }


def prepare_multigrid_audit(
    *,
    config_path: Path,
    output_directory: Path,
    sample_limit: int | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run and freeze every truth-free part of the multigrid audit."""

    repository_root = _repository_root()
    config = load_multigrid_config(config_path)
    git = _git_state(repository_root)
    if git["dirty"] and not allow_dirty:
        raise RuntimeError("formal pretruth audit requires a clean git tree")
    if output_directory.exists():
        raise FileExistsError(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)

    source_bundle, manifest, loaded_candidates = _load_fno8_source(
        config,
        sample_limit=sample_limit,
    )
    grids = tuple(
        int(value) for value in config["grid"]["diagnostic_space_points"]
    )
    grid_pairs = tuple(
        tuple(int(value) for value in pair)
        for pair in config["audit"]["grid_pairs"]
    )
    time_grid = TimeGrid.uniform(
        physical_start_time=float(config["grid"]["physical_start_time"]),
        physical_final_time=float(config["grid"]["physical_final_time"]),
        num_physical_steps=int(config["grid"]["num_physical_steps"]),
    )
    if not np.array_equal(
        np.asarray(source_bundle["physical_times"], dtype=np.float64),
        time_grid.physical,
    ):
        raise RuntimeError("source bundle time grid differs from audit")
    inputs_by_grid = _materialize_inputs_by_grid(config, source_bundle)

    source_paths = _audit_source_paths(
        config,
        config_path=config_path,
        repository_root=repository_root,
    )
    source_sha256 = {
        name: _file_sha256(path)
        for name, path in source_paths.items()
    }
    code_paths = _audit_code_paths(repository_root)
    for path in code_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = {
        "schema": PROTOCOL_SCHEMA,
        "created_at_utc": _utc_now(),
        "mode": config["mode"],
        "confirmatory_eligible": False,
        "information_order": {
            "original_pilot_truth_revealed_before_protocol_design": True,
            "new_full_672_1344_terminal_fields_accessed": False,
            "all_analysis_definitions_frozen_before_new_full_field_oracle": True,
        },
        "resolved_config": config,
        "config_sha256": source_sha256["audit_config"],
        "source_paths": {
            name: str(path.resolve())
            for name, path in source_paths.items()
        },
        "source_sha256": source_sha256,
        "code_sha256": {
            name: _file_sha256(path)
            for name, path in code_paths.items()
        },
        "git": git,
        "sample_limit": sample_limit,
        "sample_count": int(source_bundle["sample_ids"].size),
        "candidate_count": int(source_bundle["candidate_ids"].size),
        "candidate_ids": source_bundle["candidate_ids"].tolist(),
        "definitions": {
            "fixed_candidate": (
                "frozen 48-point trajectory with periodic Fourier lift"
            ),
            "checkpoint_reevaluation": (
                "same strict-loaded checkpoint queried at each grid"
            ),
            "epsilon_r": (
                "fixed_candidate isolates the product-norm discretization "
                "mismatch between lifted coarse and fine mean-reference "
                "residuals; checkpoint_reevaluation is a total cross-grid "
                "mismatch that also includes candidate/reference drift"
            ),
            "epsilon_J": (
                "restricted operator norm of the aligned-action mismatch per "
                "trajectory-L2 norm; fixed_candidate isolates a grid "
                "commutator, whereas checkpoint_reevaluation additionally "
                "contains candidate/reference/direction drift"
            ),
            "restricted_stability": (
                "generalized singular values of the mean-reference Jacobian "
                "on retained terminal-comparison-induced trajectory modes "
                "whose terminal fields are dx-L2 orthonormal; terminal-null "
                "candidate directions are intentionally excluded"
            ),
            "continuum_reference": (
                "separately executed, same-solver-family 672/1344 RK4 "
                "space-and-internal-step refinement; not an independent "
                "oracle or a formal continuum certificate"
            ),
            "flip_attribution": (
                "non-additive two-by-two factorial contrasts: fixed/common, "
                "fixed/target, target-checkpoint/common, and "
                "target-checkpoint/target; edge flip counts are reported "
                "separately and are not claimed as unique causal effects"
            ),
        },
        "truth_accessed": False,
    }
    protocol_path = output_directory / "LOSS_GRID_PROTOCOL_FROZEN.json"
    _write_new_json(protocol_path, protocol)

    native_predictions, inference_timings, replay_error = (
        _infer_same_checkpoints(
            config,
            manifest,
            loaded_candidates,
            inputs_by_grid,
            source_bundle,
        )
    )
    fixed_native = np.asarray(
        source_bundle["candidate_trajectories"],
        dtype=np.float64,
    )
    sample_count, candidate_count = fixed_native.shape[:2]
    fixed_by_grid = {
        space_count: periodic_fourier_resample(
            fixed_native,
            space_count,
        )
        for space_count in grids
    }
    arrays = _allocate_pretruth_arrays(
        sample_count=sample_count,
        candidate_count=candidate_count,
        grids=grids,
        grid_pairs=grid_pairs,
    )
    arguments = [
        {
            "sample_index": sample_index,
            "grids": grids,
            "grid_pairs": grid_pairs,
            "common_space_points": int(
                config["grid"]["common_space_points"]
            ),
            "physical_length": float(config["grid"]["physical_length"]),
            "physical_times": time_grid.physical,
            "viscosity": float(
                inputs_by_grid[grids[0]].viscosities[sample_index]
            ),
            "fixed": {
                space_count: fixed_by_grid[space_count][sample_index]
                for space_count in grids
            },
            "native": {
                space_count: native_predictions[space_count][sample_index]
                for space_count in grids
            },
            "initial": {
                space_count: inputs_by_grid[space_count].initial_states[
                    sample_index
                ]
                for space_count in grids
            },
            "forcing": {
                space_count: inputs_by_grid[
                    space_count
                ].forcing_trajectories[sample_index]
                for space_count in grids
            },
            "rank_relative_tolerance": float(
                config["selector"][
                    "comparison_rank_relative_tolerance"
                ]
            ),
            "linear_relative_tolerance": float(
                config["selector"]["linear_relative_tolerance"]
            ),
            "maximum_iterations": int(
                config["selector"]["maximum_iterations"]
            ),
        }
        for sample_index in range(sample_count)
    ]
    worker_count = min(
        int(config["execution"]["diagnostic_workers"]),
        sample_count,
    )
    started = time.perf_counter()
    if worker_count == 1:
        for index, item in enumerate(arguments, start=1):
            _collate_pretruth_result(
                arrays,
                _sample_pretruth_worker(item),
                grids=grids,
                grid_pairs=grid_pairs,
            )
            print(
                f"[multigrid-pretruth] completed {index}/{sample_count}",
                file=sys.stderr,
                flush=True,
            )
    else:
        context = multiprocessing.get_context(
            config["execution"]["multiprocessing_start_method"]
        )
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(int(config["execution"]["worker_thread_limit"]),),
        ) as executor:
            futures = {
                executor.submit(_sample_pretruth_worker, item): int(
                    item["sample_index"]
                )
                for item in arguments
            }
            report_every = max(1, sample_count // 10)
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                _collate_pretruth_result(
                    arrays,
                    result,
                    grids=grids,
                    grid_pairs=grid_pairs,
                )
                completed += 1
                if (
                    completed == 1
                    or completed % report_every == 0
                    or completed == sample_count
                ):
                    print(
                        "[multigrid-pretruth] completed "
                        f"{completed}/{sample_count} with "
                        f"{worker_count} workers",
                        file=sys.stderr,
                        flush=True,
                    )
    diagnostic_seconds = time.perf_counter() - started
    if np.any(arrays["selected_index"] < 0):
        raise RuntimeError("pretruth diagnostic results are incomplete")

    npz_payload: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(
            source_bundle["sample_ids"],
            dtype=np.str_,
        ),
        "sample_split_labels": np.asarray(
            source_bundle["sample_split_labels"],
            dtype=np.str_,
        ),
        "candidate_ids": np.asarray(
            source_bundle["candidate_ids"],
            dtype=np.str_,
        ),
        "scenario_names": np.asarray(SCENARIOS, dtype=np.str_),
        "diagnostic_space_points": np.asarray(grids, dtype=np.int64),
        "grid_pairs": np.asarray(grid_pairs, dtype=np.int64),
        "physical_times": np.asarray(
            source_bundle["physical_times"],
            dtype=np.float64,
        ),
        "physical_length": np.asarray(
            source_bundle["physical_length"],
            dtype=np.float64,
        ),
        "source_candidate_trajectories_48": np.asarray(
            source_bundle["candidate_trajectories"],
            dtype=np.float32,
        ),
        **arrays,
    }
    for space_count in grids:
        npz_payload[
            f"checkpoint_reevaluation_trajectories_{space_count}"
        ] = np.asarray(
            native_predictions[space_count],
            dtype=np.float32,
        )
    audit_npz_path = output_directory / "PRETRUTH_AUDIT.npz"
    _write_new_npz(audit_npz_path, npz_payload)
    summary = _pretruth_summary(
        arrays,
        grids=grids,
        grid_pairs=grid_pairs,
        quantiles=config["audit"]["report_quantiles"],
        inference_timings=inference_timings,
        native_replay_error=replay_error,
    )
    summary["diagnostic_wall_seconds"] = float(diagnostic_seconds)
    summary["sample_count"] = sample_count
    summary["candidate_count"] = candidate_count
    summary["raw_npz_sha256"] = _file_sha256(audit_npz_path)
    summary["raw_payload_sha256"] = {
        name: _array_sha256(values)
        for name, values in npz_payload.items()
    }
    summary_path = output_directory / "PRETRUTH_AUDIT.json"
    _write_new_json(summary_path, summary)

    manifest_payload = {
        "schema": PRETRUTH_SCHEMA,
        "created_at_utc": _utc_now(),
        "phase": "pretruth_complete",
        "mode": config["mode"],
        "confirmatory_eligible": False,
        "prior_pilot_truth_was_already_revealed": True,
        "new_full_672_1344_terminal_fields_accessed": False,
        "truth_accessed_by_prepare_phase": False,
        "protocol": {
            "path": str(protocol_path.resolve()),
            "sha256": _file_sha256(protocol_path),
        },
        "pretruth_audit": {
            "npz_path": str(audit_npz_path.resolve()),
            "npz_sha256": _file_sha256(audit_npz_path),
            "json_path": str(summary_path.resolve()),
            "json_sha256": _file_sha256(summary_path),
        },
        "source_sha256": source_sha256,
        "sample_count": sample_count,
        "candidate_count": candidate_count,
        "candidate_ids": source_bundle["candidate_ids"].tolist(),
        "diagnostic_space_points": list(grids),
        "git": git,
        "truth_accessed": False,
    }
    manifest_path = output_directory / "PRETRUTH_MANIFEST.json"
    _write_new_json(manifest_path, manifest_payload)
    return {
        "status": "pretruth_complete",
        "output_directory": output_directory.resolve(),
        "protocol_path": protocol_path.resolve(),
        "pretruth_manifest_path": manifest_path.resolve(),
        "pretruth_manifest_sha256": _file_sha256(manifest_path),
        "pretruth_audit_path": audit_npz_path.resolve(),
        "pretruth_audit_sha256": _file_sha256(audit_npz_path),
        "sample_count": sample_count,
        "candidate_count": candidate_count,
        "diagnostic_wall_seconds": diagnostic_seconds,
        "truth_accessed": False,
        "confirmatory_eligible": False,
    }


def _forcing_callable(
    spec: BurgersInputSpec,
    *,
    physical_final_time: float,
) -> Any:
    def evaluate(
        physical_time: float,
        spatial_points: FloatArray,
    ) -> FloatArray:
        return spec.forcing(
            np.asarray([physical_time], dtype=np.float64),
            spatial_points,
            physical_final_time=physical_final_time,
        )[0]

    return evaluate


def _oracle_terminal_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    spec = arguments["spec"]
    if not isinstance(spec, BurgersInputSpec):
        raise TypeError("oracle worker requires a BurgersInputSpec")
    physical_times = np.asarray(
        arguments["physical_times"],
        dtype=np.float64,
    )
    time_grid = TimeGrid.from_physical(physical_times)
    physical_length = float(arguments["physical_length"])
    forcing = _forcing_callable(
        spec,
        physical_final_time=float(time_grid.physical[-1]),
    )
    result: dict[str, Any] = {"sample_id": spec.sample_id}
    for label in ("coarse", "oracle"):
        space_count = int(arguments[f"{label}_space_points"])
        grid = PeriodicFourierGrid(
            num_points=space_count,
            physical_length=physical_length,
        )
        initial = spec.initial_state(grid.physical_points)
        started = time.perf_counter()
        trajectory = solve_burgers_truth(
            initial,
            viscosity=spec.viscosity,
            time_grid=time_grid,
            grid=grid,
            forcing=forcing,
            max_internal_physical_step=float(
                arguments[f"{label}_max_internal_physical_step"]
            ),
            cfl_safety=float(arguments["cfl_safety"]),
        )
        seconds = time.perf_counter() - started
        if (
            trajectory.shape
            != (time_grid.physical.size, space_count)
            or not np.all(np.isfinite(trajectory))
            or not np.array_equal(trajectory[0], initial)
        ):
            raise RuntimeError(
                f"{spec.sample_id} {label} truth solve is invalid"
            )
        result[f"terminal_{space_count}"] = np.asarray(
            trajectory[-1],
            dtype=np.float64,
        )
        result[f"seconds_{space_count}"] = float(seconds)
    return result


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON mapping")
    return value


def generate_multigrid_oracle_terminals(
    *,
    config_path: Path,
    output_directory: Path,
    expected_pretruth_manifest_sha256: str,
    authorize: bool,
) -> dict[str, Any]:
    """Materialize new 672/1344 terminal fields after a hash-bound freeze."""

    if not authorize:
        raise PermissionError("explicit oracle authorization is required")
    manifest_path = output_directory / "PRETRUTH_MANIFEST.json"
    observed_manifest_sha = _file_sha256(manifest_path)
    if observed_manifest_sha != expected_pretruth_manifest_sha256:
        raise RuntimeError(
            "pretruth manifest SHA-256 differs from the authorized value"
        )
    pretruth_manifest = _read_json(manifest_path)
    if (
        pretruth_manifest.get("schema") != PRETRUTH_SCHEMA
        or pretruth_manifest.get("phase") != "pretruth_complete"
        or pretruth_manifest.get("truth_accessed") is not False
        or pretruth_manifest.get("confirmatory_eligible") is not False
    ):
        raise ValueError("pretruth manifest is not an eligible audit freeze")
    config, frozen_protocol, protocol_path = _verify_frozen_protocol(
        config_path=config_path,
        output_directory=output_directory,
        pretruth_manifest=pretruth_manifest,
    )
    pretruth_npz_path = output_directory / "PRETRUTH_AUDIT.npz"
    if (
        _file_sha256(pretruth_npz_path)
        != pretruth_manifest["pretruth_audit"]["npz_sha256"]
    ):
        raise RuntimeError("pretruth raw arrays changed after prepare")
    with np.load(pretruth_npz_path, allow_pickle=False) as archive:
        sample_ids = tuple(
            str(value) for value in archive["sample_ids"].tolist()
        )
        physical_times = np.asarray(
            archive["physical_times"],
            dtype=np.float64,
        )
        physical_length = float(
            np.asarray(archive["physical_length"]).item()
        )
    source_paths = _audit_source_paths(
        config,
        config_path=config_path,
        repository_root=_repository_root(),
    )
    protocol = load_burgers_protocol(
        source_paths["protocol_config"]
    )
    spec_by_id = {spec.sample_id: spec for spec in protocol.samples}
    if any(sample_id not in spec_by_id for sample_id in sample_ids):
        raise RuntimeError("pretruth sample is absent from the frozen protocol")
    specs = tuple(spec_by_id[sample_id] for sample_id in sample_ids)
    source_bundle = library_module.load_truth_free_ood_bundle(
        source_paths["prediction_bundle"]
    )
    source_descriptor_by_id = {
        str(sample_id): descriptor
        for sample_id, descriptor in zip(
            source_bundle["sample_ids"].tolist(),
            source_bundle["input_descriptors"],
            strict=True,
        )
    }
    if any(
        source_descriptor_by_id[spec.sample_id]
        != json.loads(json.dumps(spec.to_dict(), sort_keys=True))
        for spec in specs
    ):
        raise RuntimeError("oracle descriptors differ from the prediction source")
    oracle_config = config["oracle"]
    arguments = [
        {
            "spec": spec,
            "physical_times": physical_times,
            "physical_length": physical_length,
            "coarse_space_points": int(
                oracle_config["coarse_space_points"]
            ),
            "oracle_space_points": int(
                oracle_config["oracle_space_points"]
            ),
            "coarse_max_internal_physical_step": float(
                oracle_config[
                    "coarse_max_internal_physical_step"
                ]
            ),
            "oracle_max_internal_physical_step": float(
                oracle_config[
                    "oracle_max_internal_physical_step"
                ]
            ),
            "cfl_safety": float(oracle_config["cfl_safety"]),
        }
        for spec in specs
    ]
    worker_count = min(
        int(config["execution"]["truth_workers"]),
        len(arguments),
    )
    terminals_672 = np.empty(
        (len(arguments), int(oracle_config["coarse_space_points"])),
        dtype=np.float64,
    )
    terminals_1344 = np.empty(
        (len(arguments), int(oracle_config["oracle_space_points"])),
        dtype=np.float64,
    )
    seconds_672 = np.empty(len(arguments), dtype=np.float64)
    seconds_1344 = np.empty(len(arguments), dtype=np.float64)
    index_by_id = {
        sample_id: index for index, sample_id in enumerate(sample_ids)
    }
    started = time.perf_counter()
    if worker_count == 1:
        iterator = (
            _oracle_terminal_worker(arguments[index])
            for index in range(len(arguments))
        )
        for completed, result in enumerate(iterator, start=1):
            index = index_by_id[result["sample_id"]]
            terminals_672[index] = result["terminal_672"]
            terminals_1344[index] = result["terminal_1344"]
            seconds_672[index] = result["seconds_672"]
            seconds_1344[index] = result["seconds_1344"]
            print(
                f"[multigrid-oracle] completed {completed}/{len(arguments)}",
                file=sys.stderr,
                flush=True,
            )
    else:
        context = multiprocessing.get_context(
            config["execution"]["multiprocessing_start_method"]
        )
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(int(config["execution"]["worker_thread_limit"]),),
        ) as executor:
            futures = {
                executor.submit(_oracle_terminal_worker, item): index
                for index, item in enumerate(arguments)
            }
            report_every = max(1, len(arguments) // 10)
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                index = index_by_id[result["sample_id"]]
                terminals_672[index] = result["terminal_672"]
                terminals_1344[index] = result["terminal_1344"]
                seconds_672[index] = result["seconds_672"]
                seconds_1344[index] = result["seconds_1344"]
                completed += 1
                if (
                    completed == 1
                    or completed % report_every == 0
                    or completed == len(arguments)
                ):
                    print(
                        f"[multigrid-oracle] completed "
                        f"{completed}/{len(arguments)} with "
                        f"{worker_count} workers",
                        file=sys.stderr,
                        flush=True,
                    )
    wall_seconds = time.perf_counter() - started
    if (
        not np.all(np.isfinite(terminals_672))
        or not np.all(np.isfinite(terminals_1344))
        or not np.all(np.isfinite(seconds_672))
        or not np.all(np.isfinite(seconds_1344))
    ):
        raise RuntimeError("oracle batch contains missing or non-finite results")
    oracle_npz_path = output_directory / "ORACLE_TERMINALS.npz"
    payload = {
        "sample_ids": np.asarray(sample_ids, dtype=np.str_),
        "terminal_672": terminals_672,
        "terminal_1344": terminals_1344,
        "seconds_672": seconds_672,
        "seconds_1344": seconds_1344,
        "physical_times": physical_times,
        "physical_length": np.asarray(physical_length, dtype=np.float64),
    }
    _write_new_npz(oracle_npz_path, payload)
    metadata = {
        "schema": ORACLE_SCHEMA,
        "created_at_utc": _utc_now(),
        "phase": "oracle_terminals_materialized",
        "confirmatory_eligible": False,
        "prior_pilot_truth_was_already_revealed": True,
        "authorization": {
            "pretruth_manifest_path": str(manifest_path.resolve()),
            "pretruth_manifest_sha256": observed_manifest_sha,
            "frozen_protocol_path": str(protocol_path.resolve()),
            "frozen_protocol_sha256": _file_sha256(protocol_path),
            "frozen_config_sha256": frozen_protocol["config_sha256"],
            "frozen_source_sha256": frozen_protocol["source_sha256"],
            "frozen_code_sha256": frozen_protocol["code_sha256"],
            "explicit_authorize_flag": True,
        },
        "solver": dict(oracle_config),
        "sample_count": len(sample_ids),
        "sample_ids_sha256": _array_sha256(payload["sample_ids"]),
        "wall_seconds": float(wall_seconds),
        "sum_cpu_seconds_672": float(np.sum(seconds_672)),
        "sum_cpu_seconds_1344": float(np.sum(seconds_1344)),
        "payload_sha256": {
            name: _array_sha256(values)
            for name, values in payload.items()
        },
        "npz_sha256": _file_sha256(oracle_npz_path),
        "truth_accessed": True,
    }
    metadata_path = output_directory / "ORACLE_TERMINALS.json"
    _write_new_json(metadata_path, metadata)
    return {
        "status": "oracle_terminals_complete",
        "oracle_npz_path": oracle_npz_path.resolve(),
        "oracle_npz_sha256": _file_sha256(oracle_npz_path),
        "oracle_metadata_path": metadata_path.resolve(),
        "oracle_metadata_sha256": _file_sha256(metadata_path),
        "pretruth_manifest_sha256": observed_manifest_sha,
        "sample_count": len(sample_ids),
        "wall_seconds": wall_seconds,
        "truth_accessed": True,
        "confirmatory_eligible": False,
    }


def _pair_labels(
    losses: FloatArray,
    *,
    tolerance: float,
) -> NDArray[np.int8]:
    gaps = pair_gap_matrix(losses)
    labels = np.zeros(gaps.shape, dtype=np.int8)
    labels[gaps > tolerance] = 1
    labels[gaps < -tolerance] = -1
    return labels


def _score_labels(
    scores: FloatArray,
    *,
    tolerance: float,
) -> NDArray[np.int8]:
    gaps = pair_gap_matrix(scores)
    labels = np.zeros(gaps.shape, dtype=np.int8)
    labels[gaps > tolerance] = 1
    labels[gaps < -tolerance] = -1
    return labels


def _minimizer_set(
    values: FloatArray,
    *,
    tolerance: float,
) -> NDArray[np.int64]:
    array = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(array))
    return np.flatnonzero(array - minimum <= tolerance).astype(np.int64)


def _unique_minimizer(
    values: FloatArray,
    *,
    tolerance: float,
) -> int | None:
    minimizers = _minimizer_set(values, tolerance=tolerance)
    return int(minimizers[0]) if minimizers.size == 1 else None


def _evaluate_score_vector(
    scores: FloatArray,
    losses: FloatArray,
    *,
    truth_tolerance: float,
    score_tolerance: float,
) -> dict[str, Any]:
    ordering = np.argsort(scores, kind="stable")
    selected = int(ordering[0])
    optimum = float(np.min(losses))
    strict_oracle = int(np.argmin(losses))
    oracle_tie = _minimizer_set(losses, tolerance=truth_tolerance)
    comparable = 0
    credit = 0.0
    concordant = 0
    predicted_ties = 0
    for left in range(losses.size):
        for right in range(left + 1, losses.size):
            truth_gap = float(losses[right] - losses[left])
            if abs(truth_gap) <= truth_tolerance:
                continue
            comparable += 1
            score_gap = float(scores[right] - scores[left])
            if abs(score_gap) <= score_tolerance:
                predicted_ties += 1
                credit += 0.5
            elif (score_gap > 0.0) == (truth_gap > 0.0):
                concordant += 1
                credit += 1.0
    return {
        "selected_index": selected,
        "strict_oracle_index": strict_oracle,
        "oracle_tie_indices": oracle_tie,
        "top1_tolerant": bool(selected in oracle_tie),
        "top1_strict": selected == strict_oracle,
        "absolute_regret": float(losses[selected] - optimum),
        "pairwise_comparable": comparable,
        "pairwise_credit": credit,
        "pairwise_concordant": concordant,
        "pairwise_predicted_ties": predicted_ties,
        "pairwise_accuracy": (
            np.nan if comparable == 0 else float(credit / comparable)
        ),
    }


def _agreement_counts(
    reference: NDArray[np.int8],
    comparison: NDArray[np.int8],
) -> dict[str, int | float | None]:
    upper = np.triu_indices(reference.shape[0], k=1)
    reference_values = reference[upper]
    comparison_values = comparison[upper]
    reference_comparable = reference_values != 0
    comparison_comparable = comparison_values != 0
    both_comparable = reference_comparable & comparison_comparable
    count = int(np.count_nonzero(reference_comparable))
    disagreements = int(
        np.count_nonzero(
            both_comparable
            & (comparison_values != reference_values)
        )
    )
    comparison_ties = int(
        np.count_nonzero(reference_comparable & ~comparison_comparable)
    )
    exact_mismatches = int(
        np.count_nonzero(comparison_values != reference_values)
    )
    reference_ties = int(np.count_nonzero(~reference_comparable))
    comparison_total_ties = int(np.count_nonzero(~comparison_comparable))
    tie_transitions = int(
        np.count_nonzero(reference_comparable != comparison_comparable)
    )
    return {
        "total_pairs": int(reference_values.size),
        "reference_comparable_pairs": count,
        "comparison_comparable_pairs": int(
            np.count_nonzero(comparison_comparable)
        ),
        "reference_ties": reference_ties,
        "comparison_total_ties": comparison_total_ties,
        "tie_transitions": tie_transitions,
        "exact_label_mismatches": exact_mismatches,
        "strict_disagreements": disagreements,
        "comparison_ties": comparison_ties,
        "agreement_rate_excluding_comparison_ties": (
            None
            if count - comparison_ties == 0
            else float(
                1.0 - disagreements / (count - comparison_ties)
            )
        ),
    }


def evaluate_multigrid_audit(
    *,
    config_path: Path,
    output_directory: Path,
    expected_pretruth_manifest_sha256: str,
    expected_oracle_metadata_sha256: str,
) -> dict[str, Any]:
    """Evaluate frozen scores against the new 672/1344 terminal fields."""

    manifest_path = output_directory / "PRETRUTH_MANIFEST.json"
    if _file_sha256(manifest_path) != expected_pretruth_manifest_sha256:
        raise RuntimeError("pretruth manifest differs from the expected digest")
    pretruth_manifest = _read_json(manifest_path)
    config, frozen_protocol, protocol_path = _verify_frozen_protocol(
        config_path=config_path,
        output_directory=output_directory,
        pretruth_manifest=pretruth_manifest,
    )
    pretruth_npz_path = output_directory / "PRETRUTH_AUDIT.npz"
    if (
        _file_sha256(pretruth_npz_path)
        != pretruth_manifest["pretruth_audit"]["npz_sha256"]
    ):
        raise RuntimeError("pretruth arrays changed before evaluation")
    oracle_metadata_path = output_directory / "ORACLE_TERMINALS.json"
    if _file_sha256(oracle_metadata_path) != expected_oracle_metadata_sha256:
        raise RuntimeError("oracle metadata differs from the expected digest")
    oracle_metadata = _read_json(oracle_metadata_path)
    oracle_npz_path = output_directory / "ORACLE_TERMINALS.npz"
    if (
        oracle_metadata.get("schema") != ORACLE_SCHEMA
        or oracle_metadata["authorization"]["pretruth_manifest_sha256"]
        != expected_pretruth_manifest_sha256
        or oracle_metadata["authorization"]["frozen_protocol_path"]
        != str(protocol_path.resolve())
        or oracle_metadata["authorization"]["frozen_protocol_sha256"]
        != _file_sha256(protocol_path)
        or oracle_metadata["authorization"]["frozen_config_sha256"]
        != frozen_protocol["config_sha256"]
        or oracle_metadata["authorization"]["frozen_source_sha256"]
        != frozen_protocol["source_sha256"]
        or oracle_metadata["authorization"]["frozen_code_sha256"]
        != frozen_protocol["code_sha256"]
        or oracle_metadata["npz_sha256"] != _file_sha256(oracle_npz_path)
    ):
        raise RuntimeError("oracle artifact is not bound to the pretruth freeze")

    with np.load(pretruth_npz_path, allow_pickle=False) as archive:
        pretruth = {
            name: np.asarray(archive[name]).copy()
            for name in archive.files
        }
    with np.load(oracle_npz_path, allow_pickle=False) as archive:
        oracle = {
            name: np.asarray(archive[name]).copy()
            for name in archive.files
        }
    if oracle_metadata["payload_sha256"] != {
        name: _array_sha256(values) for name, values in oracle.items()
    }:
        raise RuntimeError("oracle payload digest mismatch")
    sample_ids = tuple(str(value) for value in pretruth["sample_ids"].tolist())
    candidate_ids = tuple(
        str(value) for value in pretruth["candidate_ids"].tolist()
    )
    split_labels = tuple(
        str(value)
        for value in pretruth["sample_split_labels"].tolist()
    )
    if tuple(oracle["sample_ids"].tolist()) != sample_ids:
        raise RuntimeError("oracle and pretruth sample orders differ")
    grids = tuple(
        int(value)
        for value in pretruth["diagnostic_space_points"].tolist()
    )
    if grids != tuple(config["grid"]["diagnostic_space_points"]):
        raise RuntimeError("pretruth diagnostic grids differ from config")
    source_candidates = np.asarray(
        pretruth["source_candidate_trajectories_48"],
        dtype=np.float64,
    )
    scores = np.asarray(pretruth["scores"], dtype=np.float64)
    sample_count, candidate_count = source_candidates.shape[:2]
    scenario_count = len(SCENARIOS)
    grid_count = len(grids)
    shape_loss = (
        scenario_count,
        grid_count,
        sample_count,
        candidate_count,
    )
    losses_grid = np.full(shape_loss, np.nan, dtype=np.float64)
    losses_672 = np.full(shape_loss, np.nan, dtype=np.float64)
    losses_1344 = np.full(shape_loss, np.nan, dtype=np.float64)
    truth_tolerance = np.full(
        (scenario_count, grid_count, sample_count),
        np.nan,
        dtype=np.float64,
    )
    selected_index = np.full(
        (scenario_count, grid_count, sample_count),
        -1,
        dtype=np.int64,
    )
    strict_oracle_index = np.full_like(selected_index, -1)
    top1_tolerant = np.zeros_like(selected_index, dtype=np.bool_)
    top1_strict = np.zeros_like(selected_index, dtype=np.bool_)
    absolute_regret = np.full(
        selected_index.shape,
        np.nan,
        dtype=np.float64,
    )
    pairwise_accuracy = np.full_like(
        absolute_regret,
        np.nan,
        dtype=np.float64,
    )
    pairwise_comparable = np.zeros_like(selected_index, dtype=np.int64)
    pairwise_credit = np.zeros_like(absolute_regret, dtype=np.float64)
    predicted_labels = np.zeros(
        (*selected_index.shape, candidate_count, candidate_count),
        dtype=np.int8,
    )
    truth_labels_grid = np.zeros_like(predicted_labels)
    truth_labels_672 = np.zeros_like(predicted_labels)
    truth_labels_1344 = np.zeros_like(predicted_labels)
    physical_length = float(pretruth["physical_length"].item())
    grid_672 = PeriodicFourierGrid(672, physical_length)
    grid_1344 = PeriodicFourierGrid(1344, physical_length)
    terminal_672 = np.asarray(oracle["terminal_672"], dtype=np.float64)
    terminal_1344 = np.asarray(oracle["terminal_1344"], dtype=np.float64)
    solver_bound = float(
        config["oracle"]["frozen_truth_solver_loss_error_bound"]
    )
    score_tolerance = float(
        config["selector"]["selector_score_tie_tolerance"]
    )

    for sample_index in range(sample_count):
        fixed_672 = periodic_fourier_resample(
            source_candidates[sample_index, :, -1],
            672,
        )
        fixed_1344 = periodic_fourier_resample(
            source_candidates[sample_index, :, -1],
            1344,
        )
        for grid_index, space_count in enumerate(grids):
            diagnostic_grid = PeriodicFourierGrid(
                space_count,
                physical_length,
            )
            truth_on_grid = periodic_fourier_resample(
                terminal_1344[sample_index],
                space_count,
            )
            fixed_grid = periodic_fourier_resample(
                source_candidates[sample_index, :, -1],
                space_count,
            )
            native_grid = np.asarray(
                pretruth[
                    f"checkpoint_reevaluation_trajectories_{space_count}"
                ][sample_index, :, -1],
                dtype=np.float64,
            )
            scenario_candidates = {
                "fixed_candidate": (
                    fixed_grid,
                    fixed_672,
                    fixed_1344,
                ),
                "checkpoint_reevaluation": (
                    native_grid,
                    periodic_fourier_resample(native_grid, 672),
                    periodic_fourier_resample(native_grid, 1344),
                ),
            }
            for scenario_index, scenario in enumerate(SCENARIOS):
                candidates_grid, candidates_672, candidates_1344 = (
                    scenario_candidates[scenario]
                )
                current_grid_losses = terminal_squared_losses(
                    truth_on_grid,
                    candidates_grid,
                    grid=diagnostic_grid,
                )
                current_672_losses = terminal_squared_losses(
                    terminal_672[sample_index],
                    candidates_672,
                    grid=grid_672,
                )
                current_1344_losses = terminal_squared_losses(
                    terminal_1344[sample_index],
                    candidates_1344,
                    grid=grid_1344,
                )
                losses_grid[
                    scenario_index, grid_index, sample_index
                ] = current_grid_losses
                losses_672[
                    scenario_index, grid_index, sample_index
                ] = current_672_losses
                losses_1344[
                    scenario_index, grid_index, sample_index
                ] = current_1344_losses
                tolerance = max(
                    10.0 * solver_bound,
                    1.0e-3 * float(np.median(current_1344_losses)),
                )
                truth_tolerance[
                    scenario_index, grid_index, sample_index
                ] = tolerance
                evaluation = _evaluate_score_vector(
                    scores[scenario_index, grid_index, sample_index],
                    current_1344_losses,
                    truth_tolerance=tolerance,
                    score_tolerance=score_tolerance,
                )
                indices = (scenario_index, grid_index, sample_index)
                selected_index[indices] = evaluation["selected_index"]
                strict_oracle_index[indices] = evaluation[
                    "strict_oracle_index"
                ]
                top1_tolerant[indices] = evaluation["top1_tolerant"]
                top1_strict[indices] = evaluation["top1_strict"]
                absolute_regret[indices] = evaluation["absolute_regret"]
                pairwise_accuracy[indices] = evaluation[
                    "pairwise_accuracy"
                ]
                pairwise_comparable[indices] = evaluation[
                    "pairwise_comparable"
                ]
                pairwise_credit[indices] = evaluation["pairwise_credit"]
                predicted_labels[indices] = _score_labels(
                    scores[indices],
                    tolerance=score_tolerance,
                )
                truth_labels_grid[indices] = _pair_labels(
                    current_grid_losses,
                    tolerance=tolerance,
                )
                truth_labels_672[indices] = _pair_labels(
                    current_672_losses,
                    tolerance=tolerance,
                )
                truth_labels_1344[indices] = _pair_labels(
                    current_1344_losses,
                    tolerance=tolerance,
                )

    observed_loss_refinement_difference = float(
        np.max(np.abs(losses_672 - losses_1344))
    )
    if observed_loss_refinement_difference > solver_bound:
        raise RuntimeError(
            "observed 672-to-1344 candidate-loss refinement difference "
            f"{observed_loss_refinement_difference} exceeds the frozen "
            f"{solver_bound} bound"
        )

    raw_payload: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(sample_ids, dtype=np.str_),
        "sample_split_labels": np.asarray(split_labels, dtype=np.str_),
        "candidate_ids": np.asarray(candidate_ids, dtype=np.str_),
        "scenario_names": np.asarray(SCENARIOS, dtype=np.str_),
        "diagnostic_space_points": np.asarray(grids, dtype=np.int64),
        "losses_grid": losses_grid,
        "losses_672": losses_672,
        "losses_1344": losses_1344,
        "truth_tolerance": truth_tolerance,
        "selected_index": selected_index,
        "strict_oracle_index": strict_oracle_index,
        "top1_tolerant": top1_tolerant,
        "top1_strict": top1_strict,
        "absolute_regret": absolute_regret,
        "pairwise_accuracy": pairwise_accuracy,
        "pairwise_comparable": pairwise_comparable,
        "pairwise_credit": pairwise_credit,
        "predicted_pair_labels": predicted_labels,
        "truth_pair_labels_grid": truth_labels_grid,
        "truth_pair_labels_672": truth_labels_672,
        "truth_pair_labels_1344": truth_labels_1344,
    }
    post_npz_path = output_directory / "POSTTRUTH_AUDIT.npz"
    _write_new_npz(post_npz_path, raw_payload)

    quantiles = config["audit"]["report_quantiles"]
    aggregate: dict[str, Any] = {}
    grid_rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        aggregate[scenario] = {}
        for grid_index, space_count in enumerate(grids):
            comparable_total = int(
                np.sum(pairwise_comparable[scenario_index, grid_index])
            )
            credit_total = float(
                np.sum(pairwise_credit[scenario_index, grid_index])
            )
            grid_agreements = [
                _agreement_counts(
                    truth_labels_1344[
                        scenario_index, grid_index, sample_index
                    ],
                    truth_labels_grid[
                        scenario_index, grid_index, sample_index
                    ],
                )
                for sample_index in range(sample_count)
            ]
            refinement_agreements = [
                _agreement_counts(
                    truth_labels_1344[
                        scenario_index, grid_index, sample_index
                    ],
                    truth_labels_672[
                        scenario_index, grid_index, sample_index
                    ],
                )
                for sample_index in range(sample_count)
            ]
            gap_difference = np.max(
                np.abs(
                    (
                        losses_672[
                            scenario_index, grid_index, :, :, None
                        ]
                        - losses_672[
                            scenario_index, grid_index, :, None, :
                        ]
                    )
                    - (
                        losses_1344[
                            scenario_index, grid_index, :, :, None
                        ]
                        - losses_1344[
                            scenario_index, grid_index, :, None, :
                        ]
                    )
                ),
                axis=(-2, -1),
            )
            aggregate[scenario][str(space_count)] = {
                "top1_tolerant": {
                    "correct": int(
                        np.count_nonzero(
                            top1_tolerant[scenario_index, grid_index]
                        )
                    ),
                    "total": sample_count,
                    "accuracy": float(
                        np.mean(
                            top1_tolerant[scenario_index, grid_index]
                        )
                    ),
                },
                "top1_strict": {
                    "correct": int(
                        np.count_nonzero(
                            top1_strict[scenario_index, grid_index]
                        )
                    ),
                    "total": sample_count,
                    "accuracy": float(
                        np.mean(top1_strict[scenario_index, grid_index])
                    ),
                },
                "pairwise_accuracy": {
                    "credit": credit_total,
                    "comparable_pairs": comparable_total,
                    "accuracy": (
                        None
                        if comparable_total == 0
                        else float(credit_total / comparable_total)
                    ),
                    "mean_per_sample": float(
                        np.nanmean(
                            pairwise_accuracy[
                                scenario_index, grid_index
                            ]
                        )
                    ),
                },
                "absolute_regret": _quantile_summary(
                    absolute_regret[scenario_index, grid_index],
                    quantiles,
                ),
                "score_gap": _quantile_summary(
                    pretruth["score_gap"][scenario_index, grid_index],
                    quantiles,
                ),
                "grid_to_1344_pair_label_disagreements": int(
                    sum(
                        value["strict_disagreements"]
                        for value in grid_agreements
                    )
                ),
                "grid_to_1344_pair_label_ties": int(
                    sum(
                        value["comparison_ties"]
                        for value in grid_agreements
                    )
                ),
                "grid_to_1344_exact_label_mismatches": int(
                    sum(
                        value["exact_label_mismatches"]
                        for value in grid_agreements
                    )
                ),
                "grid_1344_pair_label_ties": int(
                    sum(
                        value["reference_ties"]
                        for value in grid_agreements
                    )
                ),
                "grid_pair_label_total_ties": int(
                    sum(
                        value["comparison_total_ties"]
                        for value in grid_agreements
                    )
                ),
                "grid_to_1344_tie_transitions": int(
                    sum(
                        value["tie_transitions"]
                        for value in grid_agreements
                    )
                ),
                "672_to_1344_pair_label_disagreements": int(
                    sum(
                        value["strict_disagreements"]
                        for value in refinement_agreements
                    )
                ),
                "672_to_1344_exact_label_mismatches": int(
                    sum(
                        value["exact_label_mismatches"]
                        for value in refinement_agreements
                    )
                ),
                "1344_pair_label_ties": int(
                    sum(
                        value["reference_ties"]
                        for value in refinement_agreements
                    )
                ),
                "672_pair_label_ties": int(
                    sum(
                        value["comparison_total_ties"]
                        for value in refinement_agreements
                    )
                ),
                "672_to_1344_tie_transitions": int(
                    sum(
                        value["tie_transitions"]
                        for value in refinement_agreements
                    )
                ),
                "672_to_1344_pair_label_ties": int(
                    sum(
                        value["comparison_ties"]
                        for value in refinement_agreements
                    )
                ),
                "672_to_1344_max_pair_gap_change": _quantile_summary(
                    gap_difference,
                    quantiles,
                ),
            }
            for sample_index, sample_id in enumerate(sample_ids):
                rank = int(
                    pretruth["comparison_rank"][
                        scenario_index, grid_index, sample_index
                    ]
                )
                minimum_singular = (
                    np.nan
                    if rank == 0
                    else float(
                        pretruth["comparison_singular_values"][
                            scenario_index,
                            grid_index,
                            sample_index,
                            rank - 1,
                        ]
                    )
                )
                grid_rows.append(
                    {
                        "scenario": scenario,
                        "space_points": space_count,
                        "sample_id": sample_id,
                        "split": split_labels[sample_index],
                        "selected_candidate": candidate_ids[
                            selected_index[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ],
                        "strict_oracle_candidate": candidate_ids[
                            strict_oracle_index[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ],
                        "top1_tolerant": bool(
                            top1_tolerant[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "top1_strict": bool(
                            top1_strict[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "absolute_regret": float(
                            absolute_regret[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "pairwise_accuracy": float(
                            pairwise_accuracy[
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "score_gap": float(
                            pretruth["score_gap"][
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "comparison_rank": rank,
                        "minimum_retained_singular_value": (
                            minimum_singular
                        ),
                        "restricted_jacobian_min_gain": float(
                            pretruth["restricted_jacobian_min_gain"][
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "restricted_jacobian_condition": float(
                            pretruth["restricted_jacobian_condition"][
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "restricted_task_decoder_gain": float(
                            pretruth["restricted_task_decoder_gain"][
                                scenario_index,
                                grid_index,
                                sample_index,
                            ]
                        ),
                        "max_loss_difference_672_1344": float(
                            np.max(
                                np.abs(
                                    losses_672[
                                        scenario_index,
                                        grid_index,
                                        sample_index,
                                    ]
                                    - losses_1344[
                                        scenario_index,
                                        grid_index,
                                        sample_index,
                                    ]
                                )
                            )
                        ),
                    }
                )

    common_space_count = int(config["grid"]["common_space_points"])
    baseline_grid_index = grids.index(common_space_count)
    flip_rows: list[dict[str, Any]] = []
    flip_summary: dict[str, Any] = {
        "contract": (
            "two-by-two factorial contrasts with A=fixed candidates on the "
            "common diagnostic grid, B=fixed candidates on the target grid, "
            "C=target-grid checkpoint candidates lifted to the common "
            "diagnostic grid, and D=those candidates on the target grid; "
            "edge flip counts are non-additive and are not unique causal "
            "attributions"
        ),
        "common_diagnostic_space_points": common_space_count,
        "per_grid": {},
    }
    upper = np.triu_indices(candidate_count, k=1)
    for grid_index, space_count in enumerate(grids):
        counts = {
            "total_pair_comparisons": (
                sample_count * candidate_count * (candidate_count - 1) // 2
            ),
            "fixed_diagnostic_eligible": 0,
            "fixed_diagnostic_ties": 0,
            "fixed_diagnostic_flips": 0,
            "candidate_common_diagnostic_eligible": 0,
            "candidate_common_diagnostic_ties": 0,
            "candidate_common_diagnostic_flips": 0,
            "candidate_target_diagnostic_eligible": 0,
            "candidate_target_diagnostic_ties": 0,
            "candidate_target_diagnostic_flips": 0,
            "native_diagnostic_eligible": 0,
            "native_diagnostic_ties": 0,
            "native_diagnostic_flips": 0,
            "total_eligible": 0,
            "total_ties": 0,
            "total_flips": 0,
            "candidate_oracle_eligible": 0,
            "candidate_oracle_ties": 0,
            "candidate_oracle_label_flips": 0,
            "top1_fixed_diagnostic_unique_flips": 0,
            "top1_candidate_common_diagnostic_unique_flips": 0,
            "top1_candidate_target_diagnostic_unique_flips": 0,
            "top1_native_diagnostic_unique_flips": 0,
            "top1_total_unique_flips": 0,
            "top1_candidate_oracle_unique_flips": 0,
            "top1_fixed_diagnostic_unique_eligible": 0,
            "top1_fixed_diagnostic_ambiguous": 0,
            "top1_candidate_common_diagnostic_unique_eligible": 0,
            "top1_candidate_common_diagnostic_ambiguous": 0,
            "top1_candidate_target_diagnostic_unique_eligible": 0,
            "top1_candidate_target_diagnostic_ambiguous": 0,
            "top1_native_diagnostic_unique_eligible": 0,
            "top1_native_diagnostic_ambiguous": 0,
            "top1_total_unique_eligible": 0,
            "top1_total_ambiguous": 0,
            "top1_candidate_oracle_unique_eligible": 0,
            "top1_candidate_oracle_ambiguous": 0,
        }
        for sample_index, sample_id in enumerate(sample_ids):
            score_a = scores[0, baseline_grid_index, sample_index]
            score_b = scores[0, grid_index, sample_index]
            score_c = pretruth["native_on_common_scores"][
                grid_index, sample_index
            ]
            score_d = scores[1, grid_index, sample_index]
            label_a = _score_labels(
                score_a,
                tolerance=score_tolerance,
            )
            label_b = _score_labels(
                score_b,
                tolerance=score_tolerance,
            )
            label_c = _score_labels(
                score_c,
                tolerance=score_tolerance,
            )
            label_d = _score_labels(
                score_d,
                tolerance=score_tolerance,
            )
            fixed_truth = truth_labels_1344[
                0, baseline_grid_index, sample_index
            ]
            native_truth = truth_labels_1344[
                1, grid_index, sample_index
            ]

            unique_score = {
                "a": _unique_minimizer(
                    score_a,
                    tolerance=score_tolerance,
                ),
                "b": _unique_minimizer(
                    score_b,
                    tolerance=score_tolerance,
                ),
                "c": _unique_minimizer(
                    score_c,
                    tolerance=score_tolerance,
                ),
                "d": _unique_minimizer(
                    score_d,
                    tolerance=score_tolerance,
                ),
            }
            top1_edges = {
                "top1_fixed_diagnostic_unique_flips": ("a", "b"),
                "top1_candidate_common_diagnostic_unique_flips": (
                    "a",
                    "c",
                ),
                "top1_candidate_target_diagnostic_unique_flips": (
                    "b",
                    "d",
                ),
                "top1_native_diagnostic_unique_flips": ("c", "d"),
                "top1_total_unique_flips": ("a", "d"),
            }
            for name, (left_key, right_key) in top1_edges.items():
                left_value = unique_score[left_key]
                right_value = unique_score[right_key]
                prefix = name.removesuffix("_flips")
                if left_value is None or right_value is None:
                    counts[f"{prefix.replace('_unique', '')}_ambiguous"] += 1
                else:
                    counts[f"{prefix}_eligible"] += 1
                    if left_value != right_value:
                        counts[name] += 1
            fixed_truth_unique = _unique_minimizer(
                losses_1344[0, baseline_grid_index, sample_index],
                tolerance=float(
                    truth_tolerance[
                        0, baseline_grid_index, sample_index
                    ]
                ),
            )
            native_truth_unique = _unique_minimizer(
                losses_1344[1, grid_index, sample_index],
                tolerance=float(
                    truth_tolerance[1, grid_index, sample_index]
                ),
            )
            if fixed_truth_unique is None or native_truth_unique is None:
                counts["top1_candidate_oracle_ambiguous"] += 1
            else:
                counts["top1_candidate_oracle_unique_eligible"] += 1
                if fixed_truth_unique != native_truth_unique:
                    counts["top1_candidate_oracle_unique_flips"] += 1

            for left, right in zip(*upper, strict=True):
                pair_labels = {
                    "a": int(label_a[left, right]),
                    "b": int(label_b[left, right]),
                    "c": int(label_c[left, right]),
                    "d": int(label_d[left, right]),
                    "truth_fixed": int(fixed_truth[left, right]),
                    "truth_native": int(native_truth[left, right]),
                }
                edge_definitions = {
                    "fixed_diagnostic": ("a", "b"),
                    "candidate_common_diagnostic": ("a", "c"),
                    "candidate_target_diagnostic": ("b", "d"),
                    "native_diagnostic": ("c", "d"),
                    "total": ("a", "d"),
                    "candidate_oracle": (
                        "truth_fixed",
                        "truth_native",
                    ),
                }
                edge_flips: dict[str, bool | None] = {}
                for edge_name, (
                    left_key,
                    right_key,
                ) in edge_definitions.items():
                    left_value = pair_labels[left_key]
                    right_value = pair_labels[right_key]
                    if left_value == 0 or right_value == 0:
                        counts[f"{edge_name}_ties"] += 1
                        edge_flips[edge_name] = None
                    else:
                        counts[f"{edge_name}_eligible"] += 1
                        flipped = left_value != right_value
                        edge_flips[edge_name] = flipped
                        if flipped:
                            flip_key = (
                                "candidate_oracle_label_flips"
                                if edge_name == "candidate_oracle"
                                else f"{edge_name}_flips"
                            )
                            counts[flip_key] += 1

                gap_a = float(score_a[right] - score_a[left])
                gap_b = float(score_b[right] - score_b[left])
                gap_c = float(score_c[right] - score_c[left])
                gap_d = float(score_d[right] - score_d[left])
                interaction = gap_d - gap_b - gap_c + gap_a
                if any(value is True for value in edge_flips.values()):
                    flip_rows.append(
                        {
                            "sample_id": sample_id,
                            "split": split_labels[sample_index],
                            "space_points": space_count,
                            "left_candidate": candidate_ids[left],
                            "right_candidate": candidate_ids[right],
                            "fixed_diagnostic_flip_A_to_B": edge_flips[
                                "fixed_diagnostic"
                            ],
                            "candidate_flip_on_common_A_to_C": edge_flips[
                                "candidate_common_diagnostic"
                            ],
                            "candidate_flip_on_target_B_to_D": edge_flips[
                                "candidate_target_diagnostic"
                            ],
                            "native_diagnostic_flip_C_to_D": edge_flips[
                                "native_diagnostic"
                            ],
                            "total_flip_A_to_D": edge_flips["total"],
                            "candidate_oracle_label_flip": edge_flips[
                                "candidate_oracle"
                            ],
                            "A_fixed_common_gap_j_minus_i": gap_a,
                            "B_fixed_target_gap_j_minus_i": gap_b,
                            "C_native_common_gap_j_minus_i": gap_c,
                            "D_native_target_gap_j_minus_i": gap_d,
                            "factorial_interaction_gap_j_minus_i": (
                                interaction
                            ),
                            "fixed_1344_truth_gap_j_minus_i": float(
                                losses_1344[
                                    0,
                                    baseline_grid_index,
                                    sample_index,
                                    right,
                                ]
                                - losses_1344[
                                    0,
                                    baseline_grid_index,
                                    sample_index,
                                    left,
                                ]
                            ),
                            "native_1344_truth_gap_j_minus_i": float(
                                losses_1344[
                                    1,
                                    grid_index,
                                    sample_index,
                                    right,
                                ]
                                - losses_1344[
                                    1,
                                    grid_index,
                                    sample_index,
                                    left,
                                ]
                            ),
                        }
                    )
        flip_summary["per_grid"][str(space_count)] = counts

    fixed_refinement = {
        "exact_label_mismatches": int(
            aggregate["fixed_candidate"][str(common_space_count)][
                "672_to_1344_exact_label_mismatches"
            ]
        ),
        "pair_label_ties_672": int(
            aggregate["fixed_candidate"][str(common_space_count)][
                "672_pair_label_ties"
            ]
        ),
        "pair_label_ties_1344": int(
            aggregate["fixed_candidate"][str(common_space_count)][
                "1344_pair_label_ties"
            ]
        ),
        "tie_transitions": int(
            aggregate["fixed_candidate"][str(common_space_count)][
                "672_to_1344_tie_transitions"
            ]
        ),
    }
    native_refinement = {
        str(space_count): {
            "exact_label_mismatches": int(
                aggregate["checkpoint_reevaluation"][str(space_count)][
                    "672_to_1344_exact_label_mismatches"
                ]
            ),
            "pair_label_ties_672": int(
                aggregate["checkpoint_reevaluation"][str(space_count)][
                    "672_pair_label_ties"
                ]
            ),
            "pair_label_ties_1344": int(
                aggregate["checkpoint_reevaluation"][str(space_count)][
                    "1344_pair_label_ties"
                ]
            ),
            "tie_transitions": int(
                aggregate["checkpoint_reevaluation"][str(space_count)][
                    "672_to_1344_tie_transitions"
                ]
            ),
        }
        for space_count in grids
    }
    fixed_grid_disagreements = sum(
        aggregate["fixed_candidate"][str(space_count)][
            "grid_to_1344_exact_label_mismatches"
        ]
        for space_count in grids
    )
    refinement_records = (fixed_refinement, *native_refinement.values())
    exact_label_stable = all(
        record["exact_label_mismatches"] == 0
        for record in refinement_records
    )
    decisive_label_stable = exact_label_stable and all(
        record["pair_label_ties_672"] == 0
        and record["pair_label_ties_1344"] == 0
        for record in refinement_records
    )
    if decisive_label_stable:
        continuum_status = (
            "EMPIRICALLY_DECISIVE_LABEL_STABLE_AT_672_1344"
        )
    elif exact_label_stable:
        continuum_status = (
            "EMPIRICALLY_LABEL_IDENTICAL_WITH_TIES_AT_672_1344"
        )
    else:
        continuum_status = "GRID_LABEL_MISMATCH_AT_672_1344"
    summary = {
        "schema": POSTTRUTH_SCHEMA,
        "created_at_utc": _utc_now(),
        "phase": "posttruth_evaluation_complete",
        "mode": config["mode"],
        "confirmatory_eligible": False,
        "information_order": {
            "original_pilot_truth_revealed_before_protocol_design": True,
            "pretruth_manifest_sha256": (
                expected_pretruth_manifest_sha256
            ),
            "oracle_metadata_sha256": expected_oracle_metadata_sha256,
        },
        "sample_count": sample_count,
        "candidate_count": candidate_count,
        "aggregate": aggregate,
        "flip_attribution": flip_summary,
        "continuum_migration": {
            "status": continuum_status,
            "scope": (
                "same-solver-family empirical 672/1344 terminal-loss "
                "refinement with spatial resolution and maximum internal "
                "step refined together; not an independent oracle, not an "
                "isolated temporal-refinement study, and not a formal "
                "continuum certificate"
            ),
            "fixed_candidate_counted_once_at_common_diagnostic_grid": (
                common_space_count
            ),
            "frozen_maximum_candidate_loss_refinement_difference": (
                solver_bound
            ),
            "observed_maximum_candidate_loss_refinement_difference": (
                observed_loss_refinement_difference
            ),
            "exact_label_stable": exact_label_stable,
            "decisive_label_stable": decisive_label_stable,
            "fixed_candidate_672_to_1344": fixed_refinement,
            "fixed_candidate_diagnostic_grid_to_1344_exact_label_mismatches": (
                fixed_grid_disagreements
            ),
            "checkpoint_reevaluation_by_source_grid": native_refinement,
        },
        "raw_npz_path": str(post_npz_path.resolve()),
        "raw_npz_sha256": _file_sha256(post_npz_path),
        "raw_payload_sha256": {
            name: _array_sha256(values)
            for name, values in raw_payload.items()
        },
        "truth_accessed": True,
    }
    summary_path = output_directory / "POSTTRUTH_AUDIT.json"
    _write_new_json(summary_path, summary)

    grid_csv_path = output_directory / "GRID_AUDIT_TABLE.csv"
    grid_stream = io.StringIO()
    grid_writer = csv.DictWriter(
        grid_stream,
        fieldnames=list(grid_rows[0]),
        lineterminator="\n",
    )
    grid_writer.writeheader()
    grid_writer.writerows(grid_rows)
    _write_new_bytes(grid_csv_path, grid_stream.getvalue().encode("utf-8"))

    flip_csv_path = output_directory / "FLIP_ATTRIBUTION.csv"
    flip_stream = io.StringIO()
    flip_fieldnames = (
        list(flip_rows[0])
        if flip_rows
        else [
            "sample_id",
            "split",
            "space_points",
            "left_candidate",
            "right_candidate",
            "fixed_diagnostic_flip_A_to_B",
            "candidate_flip_on_common_A_to_C",
            "candidate_flip_on_target_B_to_D",
            "native_diagnostic_flip_C_to_D",
            "total_flip_A_to_D",
            "candidate_oracle_label_flip",
            "A_fixed_common_gap_j_minus_i",
            "B_fixed_target_gap_j_minus_i",
            "C_native_common_gap_j_minus_i",
            "D_native_target_gap_j_minus_i",
            "factorial_interaction_gap_j_minus_i",
            "fixed_1344_truth_gap_j_minus_i",
            "native_1344_truth_gap_j_minus_i",
        ]
    )
    flip_writer = csv.DictWriter(
        flip_stream,
        fieldnames=flip_fieldnames,
        lineterminator="\n",
    )
    flip_writer.writeheader()
    flip_writer.writerows(flip_rows)
    _write_new_bytes(flip_csv_path, flip_stream.getvalue().encode("utf-8"))

    return {
        "status": "posttruth_evaluation_complete",
        "summary_path": summary_path.resolve(),
        "summary_sha256": _file_sha256(summary_path),
        "raw_npz_path": post_npz_path.resolve(),
        "raw_npz_sha256": _file_sha256(post_npz_path),
        "grid_table_path": grid_csv_path.resolve(),
        "flip_attribution_path": flip_csv_path.resolve(),
        "sample_count": sample_count,
        "candidate_count": candidate_count,
        "continuum_status": continuum_status,
        "truth_accessed": True,
        "confirmatory_eligible": False,
    }
