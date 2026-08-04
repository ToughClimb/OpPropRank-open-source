"""Authorized hidden-truth reveal and confirmatory adjudication for R085."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np

import opproprank.library as library_module
from opproprank.fresh_protocol import EXPECTED_STRATA
from opproprank.fresh_truth_reveal import (
    _run_parallel_truth,
)
from opproprank.library_selection_deployment import common_features, specs_from_manifest
from opproprank.r085_common import verify_r085_candidate_artifact
from opproprank.r085_deployment import _cell_worker
from opproprank.r085_evaluation_freeze import (
    R085_AUTHORIZATION_SCHEMA,
    R085_PRETRUTH_BOUNDARY_SCHEMA,
    git_state,
    verify_artifact,
    verify_r085_evaluation_freeze,
)
from opproprank.r085_physics_diagnostic import task_weights
from opproprank.r085_protocol import canonical_sha256, file_sha256, load_r085_protocol
from opproprank.r085_statistics import (
    build_instancewise_results,
    build_library_selection_results,
    squared_hilbert_losses,
)
from opproprank.r087_oracle_qc import (
    aggregate_qc_summaries,
    audit_loss_refinement,
    formal_qc_checks,
)


R085_REVEAL_SCHEMA = "r085-truth-reveal-result-v1"
R085_SOLVER_RECOVERY_AMENDMENT_SCHEMA = (
    "r085-truth-reveal-solver-recovery-amendment-v1"
)
R085_SOLVER_RECOVERY_AUTHORIZATION_SCHEMA = (
    "r085-truth-reveal-solver-recovery-authorization-v1"
)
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
        raise RuntimeError(f"R085 JSON is not a mapping: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    library_module._exclusive_json_write(path, dict(value))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty R085 reveal table: {path.name}")
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise ValueError(f"R085 reveal CSV fields differ: {path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_npz(path: Path, **arrays: Any) -> None:
    with path.open("xb") as stream:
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
    manifest = {
        "schema": "r085-truth-reveal-artifact-manifest-v1",
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "publication_rule": "manifest_written_last",
    }
    _write_json(directory / "artifact_manifest.json", manifest)
    return manifest


def _authorization_is_committed(
    repository_root: Path,
    authorization_path: Path,
    freeze_commit: str,
) -> None:
    relative = authorization_path.relative_to(repository_root).as_posix()
    subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{relative}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
    )
    tracked = subprocess.run(
        ["git", "show", f"HEAD:{relative}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
    ).stdout
    if tracked != authorization_path.read_bytes():
        raise RuntimeError("R085 authorization bytes differ from committed HEAD")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_commit, "HEAD"],
        cwd=repository_root,
        check=False,
    )
    if ancestry.returncode != 0:
        raise RuntimeError("R085 authorization commit is not after the freeze")
    changed = subprocess.run(
        ["git", "diff", "--name-only", f"{freeze_commit}..HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if changed != [relative]:
        raise RuntimeError(
            "R085 source changed after evaluation freeze; only the committed "
            "authorization record is permitted"
        )


def _git_changed_paths(
    repository_root: Path,
    start_commit: str,
    end_commit: str,
) -> list[str]:
    return subprocess.run(
        ["git", "diff", "--name-only", f"{start_commit}..{end_commit}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _tracked_file_bytes(
    repository_root: Path,
    commit: str,
    relative_path: str,
) -> bytes:
    return subprocess.run(
        ["git", "show", f"{commit}:{relative_path}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
    ).stdout


def _solver_recovery_authorization(
    *,
    repository_root: Path,
    authorization_path: Path,
    authorization: Mapping[str, Any],
    state: Mapping[str, Any],
    protocol_canonical_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Authenticate the disclosed pre-metric numerical recovery lineage."""

    if (
        authorization.get("schema")
        != R085_SOLVER_RECOVERY_AUTHORIZATION_SCHEMA
        or authorization.get("status")
        != "AUTHORIZED_AFTER_PRE_METRIC_SOLVER_RECOVERY"
        or authorization.get("protocol_canonical_sha256")
        != protocol_canonical_sha256
        or authorization.get("fresh_truth_accessed_before_recovery") is not True
        or authorization.get("pre_metric_failure_count") != 2
        or authorization.get("reporting_schema_recovery_authorized") is not True
        or (
            authorization.get(
                "truth_ranking_metrics_computed_before_recovery"
            )
            is not False
        )
        or (
            authorization.get(
                "selector_metric_budget_tolerance_or_gate_change_authorized"
            )
            is not False
        )
        or (
            authorization.get(
                "requires_separate_committed_recovery_authorization"
            )
            is not True
        )
    ):
        raise RuntimeError("R085 solver recovery authorization changed")
    relative_authorization = authorization_path.relative_to(
        repository_root
    ).as_posix()
    if _tracked_file_bytes(
        repository_root,
        "HEAD",
        relative_authorization,
    ) != authorization_path.read_bytes():
        raise RuntimeError("R085 solver recovery authorization is not committed")

    recovery_commit = str(authorization["recovery_implementation_commit"])
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", recovery_commit, "HEAD"],
        cwd=repository_root,
        check=False,
    )
    if ancestry.returncode != 0:
        raise RuntimeError("R085 solver recovery commit is not an ancestor")
    if _git_changed_paths(repository_root, recovery_commit, "HEAD") != [
        relative_authorization
    ]:
        raise RuntimeError(
            "R085 files changed after solver recovery; only its committed "
            "authorization is permitted"
        )

    amendment_path = (
        repository_root / str(authorization["solver_recovery_amendment_path"])
    ).resolve(strict=True)
    if (
        file_sha256(amendment_path)
        != authorization.get("solver_recovery_amendment_sha256")
    ):
        raise RuntimeError("R085 solver recovery amendment digest changed")
    amendment = _read_json(amendment_path)
    if (
        amendment.get("schema") != R085_SOLVER_RECOVERY_AMENDMENT_SCHEMA
        or amendment.get("status")
        != "POST_FAILURE_PRE_METRIC_RECOVERIES"
        or amendment.get("failed_reveal_count") != 2
        or amendment.get("truth_accessed_before_recovery") is not True
        or amendment.get("truth_ranking_metrics_computed_before_recovery")
        is not False
        or amendment.get(
            "truth_ranking_metrics_computed_before_either_recovery"
        )
        is not False
        or amendment.get("successful_manifest_emitted_before_recovery")
        is not False
        or amendment.get("selector_changed") is not False
        or amendment.get("metric_changed") is not False
        or amendment.get("tie_tolerance_changed") is not False
        or amendment.get("hypothesis_gate_changed") is not False
        or amendment.get("candidate_population_changed") is not False
        or amendment.get("truth_discrete_problem_changed") is not False
        or amendment.get("requested_solver_tolerance_changed") is not False
        or amendment.get("iteration_budget_changed") is not False
        or amendment.get("linear_postcheck_allowance_changed") is not False
        or amendment.get("candidate_diagnostic_numerical_path_preserved")
        is not True
        or amendment.get("frozen_candidate_diagnostic_regression_sha256")
        != "4e6bde838c34ed1055aa3eb7bc6cee503170fffb1032ad7f703bb84a3b62532b"
        or amendment.get("reporting_schema_recovery_only") is not True
        or amendment.get("truth_worker_schema_validation_added") is not True
        or amendment.get("reporting_schema_fields_added_as_null_for_burgers")
        != [
            "coarse_linear_iterations",
            "fine_linear_iterations",
            "coarse_max_complete_relative_linear_residual",
            "fine_max_complete_relative_linear_residual",
            "coarse_allowed_complete_relative_linear_residual",
            "fine_allowed_complete_relative_linear_residual",
        ]
    ):
        raise RuntimeError("R085 solver recovery scientific scope changed")
    expected_contract = {
        "reaction_diffusion_coarse_interior_points": 511,
        "reaction_diffusion_fine_interior_points": 767,
        "reaction_diffusion_common_interior_points": 128,
        "nonlinear_relative_tolerance": 1.0e-11,
        "nonlinear_absolute_tolerance": 1.0e-13,
        "maximum_newton_iterations": 30,
        "linear_relative_tolerance": 1.0e-12,
        "maximum_linear_iterations": 6000,
        "linear_preconditioner": "pyamg_ruge_stuben_v1",
        "linear_postcheck_roundoff_factor": 64.0,
    }
    if amendment.get("unchanged_numerical_contract") != expected_contract:
        raise RuntimeError("R085 solver recovery numerical contract changed")
    if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
        raise RuntimeError("R085 solver recovery requires extended longdouble")
    evidence_files = amendment.get("evidence_files")
    if not isinstance(evidence_files, list) or not evidence_files:
        raise RuntimeError("R085 solver recovery evidence is missing")
    evidence_by_role: dict[str, dict[str, Any]] = {}
    for record in evidence_files:
        if not isinstance(record, dict):
            raise RuntimeError("R085 solver recovery evidence record changed")
        role = str(record.get("role"))
        if role in evidence_by_role:
            raise RuntimeError("R085 solver recovery evidence role is duplicated")
        evidence_path = Path(str(record["path"])).resolve(strict=True)
        if evidence_path.is_symlink() or not evidence_path.is_file():
            raise RuntimeError("R085 solver recovery evidence path is unsafe")
        if file_sha256(evidence_path) != record.get("sha256"):
            raise RuntimeError("R085 solver recovery evidence digest changed")
        evidence_by_role[role] = {
            **record,
            "resolved_path": str(evidence_path),
        }
    required_roles = {
        "original_reveal_failure",
        "original_failure_reproduction",
        "fixed_failure_sample",
        "fixed_failure_state",
        "passing_sample_equivalence",
        "old_passing_states",
        "new_passing_states",
        "full_recovery_scan",
        "prior_recovery_amendment",
        "prior_recovery_authorization",
        "reporting_reveal_failure",
        "reporting_truth_archive",
    }
    if set(evidence_by_role) != required_roles:
        raise RuntimeError("R085 solver recovery evidence scope changed")
    original_failure = _read_json(
        Path(evidence_by_role["original_reveal_failure"]["resolved_path"])
    )
    reproduced = _read_json(
        Path(
            evidence_by_role["original_failure_reproduction"]["resolved_path"]
        )
    )
    fixed = _read_json(
        Path(evidence_by_role["fixed_failure_sample"]["resolved_path"])
    )
    equivalence = _read_json(
        Path(evidence_by_role["passing_sample_equivalence"]["resolved_path"])
    )
    full_scan = _read_json(
        Path(evidence_by_role["full_recovery_scan"]["resolved_path"])
    )
    reporting_failure = _read_json(
        Path(evidence_by_role["reporting_reveal_failure"]["resolved_path"])
    )
    prior_recovery_authorization = _read_json(
        Path(
            evidence_by_role["prior_recovery_authorization"][
                "resolved_path"
            ]
        )
    )
    full_scan_sample_ids = [
        str(value) for value in full_scan.get("sample_ids", [])
    ]
    if (
        original_failure.get("status") != "REVEAL_FAILURE"
        or original_failure.get("successful_artifact_published") is not False
        or reproduced.get("status")
        != "R085_TRUTH_SOLVER_FAILURE_REPRODUCED"
        or reproduced.get("confirmatory_metrics_computed") is not False
        or fixed.get("status")
        != "R085_TRUTH_SOLVER_FAILURE_NOT_REPRODUCED"
        or fixed.get("confirmatory_metrics_computed") is not False
        or equivalence.get("strict_pair_sign_changes") != 0
        or equivalence.get("top1_changes") != 0
        or equivalence.get("strict_pair_comparisons") != 5376
        or equivalence.get("top1_comparisons") != 192
        or equivalence.get("cell_count") != 8
        or equivalence.get("confirmatory_metrics_computed") is not False
        or full_scan.get("status")
        != "R085_TRUTH_SOLVER_FAILURE_NOT_REPRODUCED"
        or full_scan.get("confirmatory_metrics_computed") is not False
        or reporting_failure.get("status") != "REVEAL_FAILURE"
        or reporting_failure.get("successful_artifact_published") is not False
        or reporting_failure.get("exception_type") != "ValueError"
        or reporting_failure.get("exception_message")
        != "R085 reveal CSV fields differ: truth_solver_telemetry.csv"
        or prior_recovery_authorization.get("status")
        != "AUTHORIZED_AFTER_PRE_METRIC_SOLVER_RECOVERY"
        or full_scan.get("diagnostic_start_index") != 0
        or full_scan.get("diagnostic_stop_index") != 1200
        or len(full_scan_sample_ids) != 1200
        or len(set(full_scan_sample_ids)) != 1200
        or float(
            full_scan["maximum_fine_complete_relative_linear_residual"]
        )
        > float(
            full_scan[
                "maximum_fine_allowed_complete_relative_linear_residual"
            ]
        )
    ):
        raise RuntimeError("R085 solver recovery evidence content changed")
    if (
        equivalence.get("old_npz_sha256")
        != evidence_by_role["old_passing_states"]["sha256"]
        or equivalence.get("new_npz_sha256")
        != evidence_by_role["new_passing_states"]["sha256"]
        or str(Path(str(equivalence["old_npz"])).resolve(strict=True))
        != evidence_by_role["old_passing_states"]["resolved_path"]
        or str(Path(str(equivalence["new_npz"])).resolve(strict=True))
        != evidence_by_role["new_passing_states"]["resolved_path"]
        or str(Path(str(fixed["result_npz"])).resolve(strict=True))
        != evidence_by_role["fixed_failure_state"]["resolved_path"]
    ):
        raise RuntimeError("R085 solver recovery state evidence changed")
    failure_path = (
        Path(str(amendment["original_failed_reveal_directory"]))
        / "REVEAL_FAILURE.json"
    ).resolve(strict=True)
    failed_root = failure_path.parent
    expected_failed_records = amendment.get(
        "original_failed_reveal_file_records"
    )
    if not isinstance(expected_failed_records, list):
        raise RuntimeError("R085 failed-reveal inventory is missing")
    observed_failed_records = []
    for path in sorted(failed_root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("R085 failed-reveal inventory contains symlink")
        if not path.is_file():
            continue
        observed_failed_records.append(
            {
                "path": path.relative_to(failed_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    if (
        file_sha256(failure_path) != amendment.get("original_failure_sha256")
        or str(failure_path)
        != evidence_by_role["original_reveal_failure"]["resolved_path"]
        or observed_failed_records != expected_failed_records
    ):
        raise RuntimeError("R085 original failure binding changed")
    reporting_failure_path = (
        Path(str(amendment["reporting_failed_reveal_directory"]))
        / "REVEAL_FAILURE.json"
    ).resolve(strict=True)
    reporting_failed_root = reporting_failure_path.parent
    expected_reporting_failed_records = amendment.get(
        "reporting_failed_reveal_file_records"
    )
    if not isinstance(expected_reporting_failed_records, list):
        raise RuntimeError("R085 reporting-failure inventory is missing")
    observed_reporting_failed_records = []
    for path in sorted(reporting_failed_root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(
                "R085 reporting-failure inventory contains symlink"
            )
        if not path.is_file():
            continue
        observed_reporting_failed_records.append(
            {
                "path": path.relative_to(reporting_failed_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    prior_amendment_path = (
        repository_root / "configs/r085_truth_reveal_solver_recovery.json"
    ).resolve(strict=True)
    prior_authorization_path = (
        repository_root
        / "configs/r085_truth_reveal_solver_recovery_authorization.json"
    ).resolve(strict=True)
    if (
        file_sha256(reporting_failure_path)
        != amendment.get("reporting_failure_sha256")
        or str(reporting_failure_path)
        != evidence_by_role["reporting_reveal_failure"]["resolved_path"]
        or str(reporting_failed_root / "truth_common_space.npz")
        != evidence_by_role["reporting_truth_archive"]["resolved_path"]
        or observed_reporting_failed_records
        != expected_reporting_failed_records
        or str(prior_amendment_path)
        != evidence_by_role["prior_recovery_amendment"]["resolved_path"]
        or str(prior_authorization_path)
        != evidence_by_role["prior_recovery_authorization"]["resolved_path"]
    ):
        raise RuntimeError("R085 reporting failure binding changed")
    original_authorization_path = (
        repository_root / str(authorization["original_authorization_path"])
    ).resolve(strict=True)
    original_authorization_commit = str(
        authorization["original_authorization_commit"]
    )
    original_relative = original_authorization_path.relative_to(
        repository_root
    ).as_posix()
    if (
        file_sha256(original_authorization_path)
        != authorization.get("original_authorization_sha256")
        or _tracked_file_bytes(
            repository_root,
            original_authorization_commit,
            original_relative,
        )
        != original_authorization_path.read_bytes()
    ):
        raise RuntimeError("R085 original reveal authorization changed")
    original = _read_json(original_authorization_path)
    if (
        original.get("schema") != R085_AUTHORIZATION_SCHEMA
        or original.get("status") != "AUTHORIZED_AFTER_R085_PRETRUTH_BOUNDARY"
        or original.get("protocol_canonical_sha256")
        != protocol_canonical_sha256
    ):
        raise RuntimeError("R085 original reveal authorization is invalid")
    freeze_commit = str(original["freeze_git_commit"])
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_commit, recovery_commit],
        cwd=repository_root,
        check=False,
    )
    if ancestry.returncode != 0:
        raise RuntimeError("R085 solver recovery is not descended from freeze")
    original_ancestry = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            original_authorization_commit,
            recovery_commit,
        ],
        cwd=repository_root,
        check=False,
    )
    if original_ancestry.returncode != 0:
        raise RuntimeError("R085 original authorization lineage changed")
    allowed = list(amendment.get("allowed_files_since_freeze", []))
    if allowed != sorted(set(allowed)):
        raise RuntimeError("R085 solver recovery file scope is not canonical")
    if _git_changed_paths(
        repository_root,
        freeze_commit,
        recovery_commit,
    ) != allowed:
        raise RuntimeError("R085 solver recovery git scope changed")
    if str(state["commit"]) != subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip():
        raise RuntimeError("R085 solver recovery git state changed")
    return original, amendment, {
        "authorization_path": relative_authorization,
        "authorization_sha256": file_sha256(authorization_path),
        "recovery_implementation_commit": recovery_commit,
        "amendment_path": amendment_path.relative_to(repository_root).as_posix(),
        "amendment_sha256": file_sha256(amendment_path),
        "original_failed_reveal_directory": amendment[
            "original_failed_reveal_directory"
        ],
        "original_failure_sha256": amendment["original_failure_sha256"],
        "evidence_class": (
            "prospective_selectors_with_two_post_failure_pre_metric_"
            "recoveries"
        ),
    }


def _truth_config(
    protocol: Mapping[str, Any],
    diagnostic: Mapping[str, Any],
    amendments: Mapping[str, Any],
    pde: str,
) -> dict[str, Any]:
    if pde == "burgers":
        grid = diagnostic["grids"]["burgers"]
        truth = protocol["truth"]["burgers"]
        times = np.linspace(
            float(grid["physical_start_time"]),
            float(grid["physical_final_time"]),
            int(grid["physical_output_steps"]) + 1,
            dtype=np.float64,
        )
        return {
            "physical_times": times.tolist(),
            "coarse_oracle_points": int(truth["coarse_points"]),
            "fine_oracle_points": int(truth["fine_points"]),
            "common_points": int(
                protocol["diagnostic"]["common_space"]["burgers_points"]
            ),
            "physical_length": float(grid["physical_length"]),
            "maximum_internal_step": float(truth["maximum_internal_step"]),
            "cfl_safety": float(truth["cfl_safety"]),
            "integration_backend": "integrating_factor_rk4",
        }
    if pde != "reaction_diffusion":
        raise ValueError(pde)
    grid = diagnostic["grids"]["reaction_diffusion"]
    truth = protocol["truth"]["reaction_diffusion"]
    return {
        "coarse_oracle_interior_points": int(truth["coarse_interior_points"]),
        "fine_oracle_interior_points": int(truth["fine_interior_points"]),
        "common_interior_points": int(
            protocol["diagnostic"]["common_space"][
                "reaction_diffusion_interior_points"
            ]
        ),
        "physical_length": float(grid["physical_length"]),
        "nonlinear_relative_tolerance": float(
            truth["nonlinear_relative_tolerance"]
        ),
        "nonlinear_absolute_tolerance": float(
            truth["nonlinear_absolute_tolerance"]
        ),
        "maximum_newton_iterations": int(truth["maximum_newton_iterations"]),
        "linear_relative_tolerance": float(truth["linear_relative_tolerance"]),
        "maximum_linear_iterations": int(truth["maximum_linear_iterations"]),
        "linear_preconditioner": amendments[
            "reaction_diffusion_linear_preconditioner"
        ],
        "linear_postcheck_roundoff_factor": float(
            amendments["reaction_diffusion_linear_postcheck_roundoff_factor"]
        ),
        "fine_initialization": str(truth.get("fine_initialization", "zero")),
    }


def _verify_independent_truth_absolute(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    *,
    maximum_absolute_difference: float,
) -> dict[str, Any]:
    if len(first) != len(second):
        raise RuntimeError("R085 independent truth population changed")
    maximum = 0.0
    worst: dict[str, Any] | None = None
    for left, right in zip(first, second, strict=True):
        if str(left["sample_id"]) != str(right["sample_id"]):
            raise RuntimeError("R085 independent truth input order changed")
        for endpoint in ("coarse", "fine"):
            lhs = np.asarray(left[endpoint], dtype=np.float64)
            rhs = np.asarray(right[endpoint], dtype=np.float64)
            if lhs.shape != rhs.shape:
                raise RuntimeError("R085 independent truth shape changed")
            difference = float(np.max(np.abs(lhs - rhs)))
            if difference > maximum:
                maximum = difference
                worst = {
                    "sample_id": str(left["sample_id"]),
                    "endpoint": endpoint,
                    "maximum_absolute_difference": difference,
                }
    if maximum > maximum_absolute_difference:
        raise RuntimeError(
            "R085 independent truth absolute replay tolerance failed: "
            f"{maximum} > {maximum_absolute_difference}"
        )
    return {
        "comparison": "maximum_absolute_difference",
        "maximum_absolute_difference": maximum,
        "frozen_maximum_absolute_difference": maximum_absolute_difference,
        "worst_case": worst,
        "passed": True,
    }


def _run_oracle_candidate_inference(arguments: Mapping[str, Any]) -> None:
    """Run all deployment candidates on GPU while CPU truth runs in parallel."""

    for key in THREAD_KEYS:
        os.environ[key] = "1"
    candidate_root = Path(str(arguments["candidate_root"])).resolve(strict=True)
    pretruth_root = Path(str(arguments["pretruth_root"])).resolve(strict=True)
    output_root = Path(str(arguments["output_root"])).resolve(strict=True)
    protocol = arguments["protocol"]
    diagnostic = arguments["diagnostic"]
    candidate = verify_r085_candidate_artifact(
        candidate_root,
        expected_manifest_sha256=str(arguments["candidate_manifest_sha256"]),
    )
    input_manifest = _read_json(pretruth_root / "input_manifest.json")
    specs = specs_from_manifest(input_manifest, population="deployment")
    features = {
        pde: common_features(pde, specs[pde], diagnostic)
        for pde in ("burgers", "reaction_diffusion")
    }
    predictions_root = output_root / "oracle_predictions"
    predictions_root.mkdir(exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix="r085-oracle-infer-", dir="/dev/shm"))
    try:
        feature_paths = {}
        for pde, values in features.items():
            path = scratch / f"{pde}.npy"
            with path.open("xb") as stream:
                np.save(stream, np.asarray(values, dtype=np.float32), allow_pickle=False)
            feature_paths[pde] = str(path)
        del features
        requests = []
        for cell_id, library in sorted(candidate["libraries"].items()):
            pde, architecture, replicate = cell_id.split(":")
            requests.append(
                {
                    "cell_id": cell_id,
                    "pde": pde,
                    "architecture": architecture,
                    "replicate": replicate,
                    "candidate_root": str(candidate_root),
                    "allowlist": [
                        str(item["candidate_id"]) for item in library["candidates"]
                    ],
                    "feature_path": feature_paths[pde],
                    "grid": int(
                        protocol["diagnostic"]["common_space"][
                            "burgers_points"
                            if pde == "burgers"
                            else "reaction_diffusion_interior_points"
                        ]
                    ),
                    "batch_size": int(
                        protocol["inference"]["batch_size"][pde][architecture]
                    ),
                    "input_ids": [spec.sample_id for spec in specs[pde]],
                    "output_path": str(
                        predictions_root / f"{cell_id.replace(':', '_')}.npz"
                    ),
                }
            )
        results = []
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(protocol["inference"]["parallel_gpu_cells"]),
            mp_context=context,
        ) as executor:
            futures = [executor.submit(_cell_worker, request) for request in requests]
            for future in as_completed(futures):
                results.append(future.result())
        results.sort(key=lambda row: row["cell_id"])
        _write_json(
            output_root / "oracle_inference_result.json",
            {
                "schema": "r085-postreveal-oracle-inference-v1",
                "status": "COMPLETED",
                "results": results,
                "cell_count": len(results),
                "candidate_count_per_cell": 8,
                "input_count_per_pde": 960,
            },
        )
    finally:
        for path in scratch.glob("*"):
            if path.is_file():
                path.unlink()
        scratch.rmdir()


def _oracle_process_entry(arguments: Mapping[str, Any]) -> None:
    """Publish a child terminal before propagating GPU inference failures."""

    # Keep the GPU executor and every worker it spawns in an isolated POSIX
    # process group.  A truth-solver failure can then cancel the entire oracle
    # tree rather than leaving re-parented CUDA workers alive under WSL.
    if os.name == "posix":
        os.setsid()
    try:
        _run_oracle_candidate_inference(arguments)
    except BaseException as error:
        output_root = Path(str(arguments["output_root"]))
        try:
            _write_json(
                output_root / "oracle_inference_failure.json",
                {
                    "schema": "r085-postreveal-oracle-inference-failure-v1",
                    "status": "INFRASTRUCTURE_FAILURE",
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "truth_metric_substitution_performed": False,
                },
            )
        finally:
            raise


def _terminate_oracle_process_tree(
    process: multiprocessing.Process,
    *,
    graceful_timeout_seconds: float = 10.0,
) -> None:
    """Terminate exactly one isolated oracle process tree.

    The group leader may have exited before this cleanup runs while executor
    grandchildren remain alive.  Therefore the POSIX process group is probed
    and signalled even when ``process.is_alive()`` is already false.
    """

    process.join(timeout=0.0)
    used_isolated_group = False
    if os.name == "posix" and process.pid is not None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        else:
            used_isolated_group = True
    if not used_isolated_group and process.is_alive():
        process.terminate()
    process.join(timeout=graceful_timeout_seconds)
    if used_isolated_group and process.pid is not None:
        try:
            # SIGTERM may have ended the group leader first.  Kill any
            # executor grandchildren that ignored or had not handled TERM.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.is_alive():
        process.kill()
    process.join(timeout=graceful_timeout_seconds)
    if process.is_alive():
        if not used_isolated_group:
            process.kill()
            process.join(timeout=graceful_timeout_seconds)
    if process.is_alive():
        raise RuntimeError("GPU oracle process tree did not terminate")


def _load_prediction_archive(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        return {
            "cell_id": str(archive["cell_id"]),
            "input_ids": tuple(str(value) for value in archive["input_ids"]),
            "candidate_ids": tuple(str(value) for value in archive["candidate_ids"]),
            "task_predictions": np.asarray(
                archive["task_predictions"], dtype=np.float32
            ),
        }


def _metric_and_cost_results(
    *,
    pretruth_root: Path,
    deployment_root: Path,
    route_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    audit_inference = _read_csv(pretruth_root / "audit_inference_telemetry.csv")
    solver = _read_csv(pretruth_root / "audit_solver_telemetry.csv")
    deployment = _read_json(deployment_root / "cell_results.json")["results"]
    inference_per_input: dict[str, float] = defaultdict(float)
    for row in audit_inference:
        inference_per_input[str(row["cell_id"])] += float(row["seconds_per_sample"])
    shared_by_cell: dict[str, list[float]] = defaultdict(list)
    scoring_by_cell: dict[str, list[float]] = defaultdict(list)
    for row in solver:
        cell = str(row["cell_id"])
        shared = float(row["shared_solver_wall_seconds"])
        total = float(row["total_worker_wall_seconds"])
        if str(row["population"]) == "audit":
            shared_by_cell[cell].append(shared)
            scoring_by_cell[cell].append(max(0.0, total - shared))
    deployment_lookup = {
        (str(cell["cell_id"]), str(item["candidate_id"])): float(
            item.get("candidate_total_seconds_per_sample", item["seconds_per_sample"])
        )
        for cell in deployment
        for item in cell["telemetry"]
    }
    output = []
    for row in route_rows:
        cell = str(row["cell_id"])
        method = str(row["selector"])
        budget = int(row["audit_budget"])
        all_candidates = inference_per_input[cell]
        shared = float(np.median(shared_by_cell[cell]))
        scoring = float(np.median(scoring_by_cell[cell]))
        if method in {
            "propagated_physics",
            "arithmetic_propagated_physics",
        }:
            per_audit = all_candidates + shared + scoring
        elif method == "reversed_physics":
            per_audit = all_candidates + shared + scoring
        elif method in {
            "raw_residual",
            "mean_centrality",
            "geometric_medoid",
        }:
            per_audit = all_candidates + scoring
        else:
            per_audit = 0.0
        selected_inference = deployment_lookup[
            (cell, str(row["selected_checkpoint"]))
        ]
        audit_cost = budget * per_audit
        direct_q = all_candidates + shared
        saving = direct_q - selected_inference
        break_even = float("inf") if saving <= 0 else audit_cost / saving
        output.append(
            {
                "cell_id": cell,
                "audit_panel": row["audit_panel"],
                "audit_budget": budget,
                "selector": method,
                "selected_checkpoint": row["selected_checkpoint"],
                "all_candidate_inference_seconds_per_audit_input": all_candidates,
                "shared_physics_seconds_per_audit_input_median": shared,
                "other_scoring_seconds_per_audit_input_median": scoring,
                "audit_total_seconds_estimate": audit_cost,
                "selected_checkpoint_seconds_per_deployment_input": selected_inference,
                "direct_q_seconds_per_deployment_input_estimate": direct_q,
                "break_even_deployment_inputs": break_even,
                "break_even_exists": np.isfinite(break_even),
                "cost_scope": (
                    "measured component wall times; excludes training, truth reveal, "
                    "and post-reveal oracle evaluation"
                ),
                "acceleration_claim_allowed": False,
            }
        )
    return output


def _candidate_specific_development_results(
    *,
    pretruth_root: Path,
    instance_cells: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate the frozen 12-input/PDE high-cost upper-bound pilot."""

    score_rows = _read_csv(
        pretruth_root / "development_candidate_specific_scores.csv"
    )
    telemetry = _read_csv(
        pretruth_root / "candidate_specific_solver_telemetry.csv"
    )
    score_groups: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in score_rows:
        score_groups[(row["cell_id"], row["input_id"])][row["candidate_id"]] = float(
            row["candidate_specific_score"]
        )
    cost_groups: dict[tuple[str, str], float] = defaultdict(float)
    for row in telemetry:
        cost_groups[(row["cell_id"], row["input_id"])] += float(
            row["wall_seconds"]
        )
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (cell, input_id), scores in sorted(score_groups.items()):
        payload = instance_cells[cell]
        ids = tuple(str(value) for value in payload["candidate_ids"])
        input_index = tuple(payload["input_ids"]).index(input_id)
        truth = np.asarray(payload["truth_losses"])[input_index]
        candidate_specific = np.asarray([scores[value] for value in ids])
        shared = np.asarray(payload["scores"]["propagated_physics"])[input_index]
        truth_best = min(range(8), key=lambda i: (float(truth[i]), ids[i]))
        candidate_specific_best = min(
            range(8), key=lambda i: (float(candidate_specific[i]), ids[i])
        )
        shared_best = min(range(8), key=lambda i: (float(shared[i]), ids[i]))
        candidate_specific_correct = 0
        shared_correct = 0
        for left in range(8):
            for right in range(left + 1, 8):
                truth_sign = np.sign(truth[right] - truth[left])
                candidate_specific_correct += int(
                    np.sign(candidate_specific[right] - candidate_specific[left])
                    == truth_sign
                )
                shared_correct += int(
                    np.sign(shared[right] - shared[left]) == truth_sign
                )
        by_cell[cell].append(
            {
                "candidate_specific_pair_correct": candidate_specific_correct,
                "shared_pair_correct": shared_correct,
                "candidate_specific_top1_correct": int(
                    candidate_specific_best == truth_best
                ),
                "shared_top1_correct": int(shared_best == truth_best),
                "candidate_specific_regret": float(
                    truth[candidate_specific_best] - truth[truth_best]
                ),
                "shared_regret": float(truth[shared_best] - truth[truth_best]),
                "candidate_specific_solver_wall_seconds": cost_groups[(cell, input_id)],
            }
        )
    output = []
    for cell, rows in sorted(by_cell.items()):
        if len(rows) != 12:
            raise RuntimeError("R085 candidate-specific development count changed")
        output.append(
            {
                "cell_id": cell,
                "pde": cell.split(":")[0],
                "architecture": cell.split(":")[1],
                "replicate": cell.split(":")[2],
                "development_input_count": 12,
                "candidate_specific_pairwise_accuracy": sum(
                    row["candidate_specific_pair_correct"] for row in rows
                )
                / (12 * 28),
                "shared_pairwise_accuracy_same_inputs": sum(
                    row["shared_pair_correct"] for row in rows
                )
                / (12 * 28),
                "candidate_specific_top1_accuracy": float(
                    np.mean(
                        [row["candidate_specific_top1_correct"] for row in rows]
                    )
                ),
                "shared_top1_accuracy_same_inputs": float(
                    np.mean([row["shared_top1_correct"] for row in rows])
                ),
                "candidate_specific_mean_regret": float(
                    np.mean([row["candidate_specific_regret"] for row in rows])
                ),
                "shared_mean_regret_same_inputs": float(
                    np.mean([row["shared_regret"] for row in rows])
                ),
                "candidate_specific_solver_wall_seconds_per_input_mean": float(
                    np.mean(
                        [
                            row["candidate_specific_solver_wall_seconds"]
                            for row in rows
                        ]
                    )
                ),
                "confirmatory_evidence": False,
                "selection_route_or_gate_used": False,
            }
        )
    if len(output) != 16:
        raise RuntimeError("R085 candidate-specific development cell count changed")
    return output


def _adjudicate_c1(
    protocol: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    summaries = result["summary_rows"]
    bootstrap = {
        (row["method"], row["metric"]): row
        for row in result["bootstrap_rows"]
        if row["scope"] == "pooled"
    }
    config = protocol["hypotheses"]["C1"]
    cells = [
        row
        for row in summaries
        if row["scope"] == "cell" and row["method"] == "propagated_physics"
    ]
    groups = defaultdict(lambda: {"pair_correct": 0, "pair_total": 0, "top": []})
    for row in cells:
        key = (row["pde"], row["architecture"])
        groups[key]["pair_correct"] += int(row["strict_pair_correct"])
        groups[key]["pair_total"] += int(row["strict_pair_total"])
        groups[key]["top"].append(float(row["strict_top1_accuracy"]))
    group_pair = {
        ":".join(key): value["pair_correct"] / value["pair_total"]
        for key, value in groups.items()
    }
    group_top = {
        ":".join(key): float(np.mean(value["top"]))
        for key, value in groups.items()
    }
    checks = {
        "pooled_pairwise_ci_lower": (
            float(bootstrap[("propagated_physics", "pair")]["ci_low"])
            > float(config["pooled_pairwise_ci_lower_strictly_greater_than"])
        ),
        "pooled_top1_ci_lower": (
            float(bootstrap[("propagated_physics", "top1")]["ci_low"])
            > float(config["pooled_top1_ci_lower_strictly_greater_than"])
        ),
        "group_pairwise_minimum": min(group_pair.values())
        >= float(config["group_pairwise_point_minimum"]),
        "group_top1_minimum": min(group_top.values())
        >= float(config["group_top1_point_minimum"]),
        "propagated_minus_raw_pairwise_ci_lower": (
            float(bootstrap[("propagated_minus_raw", "pair")]["ci_low"])
            > float(
                config[
                    "propagated_minus_raw_pairwise_ci_lower_strictly_greater_than"
                ]
            )
        ),
        "propagated_minus_raw_top1_ci_lower": (
            float(bootstrap[("propagated_minus_raw", "top1")]["ci_low"])
            > float(
                config[
                    "propagated_minus_raw_top1_ci_lower_strictly_greater_than"
                ]
            )
        ),
        "minimum_libraries_pairwise_at_least_0_95": sum(
            float(row["strict_pair_accuracy"]) >= 0.95 for row in cells
        )
        >= int(config["minimum_libraries_pairwise_at_least_0_95"]),
        "minimum_library_top1_accuracy": min(
            float(row["strict_top1_accuracy"]) for row in cells
        )
        >= float(config["minimum_library_top1_accuracy"]),
    }
    return {
        "verdict": (
            str(config["supported_verdict"])
            if all(checks.values())
            else "FRESH_LIBRARY_INSTANCEWISE_NOT_SUPPORTED"
        ),
        "all_gates_passed": all(checks.values()),
        "gates": checks,
        "group_pairwise_accuracy": group_pair,
        "group_top1_accuracy": group_top,
    }


def _r087_conservative_c1_sensitivity(
    *,
    protocol: Mapping[str, Any],
    instance_cells: Mapping[str, Mapping[str, Any]],
    qc_directory: Path,
) -> dict[str, Any]:
    """Count every numerically indeterminate truth decision as incorrect."""

    methods = ("propagated_physics", "raw_residual")
    metrics = ("pair", "top1")
    arrays: dict[str, dict[str, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []
    for cell, payload in sorted(instance_cells.items()):
        safe = cell.replace(":", "_")
        with np.load(
            qc_directory / f"{safe}_instancewise.npz", allow_pickle=False
        ) as archive:
            pair_certificate = np.asarray(
                archive["pair_strict_certificate"], dtype=bool
            )
            top1_certificate = np.asarray(archive["top1_certificate"], dtype=bool)
            qc_input_ids = tuple(str(value) for value in archive["input_ids"])
            qc_candidate_ids = tuple(
                str(value) for value in archive["candidate_ids"]
            )
        input_ids = tuple(str(value) for value in payload["input_ids"])
        candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
        if qc_input_ids != input_ids or qc_candidate_ids != candidate_ids:
            raise RuntimeError("R087 conservative C1 QC alignment changed")
        truth = np.asarray(payload["truth_losses"], dtype=np.float64)
        left, right = np.triu_indices(8, k=1)
        truth_label = np.sign(truth[:, right] - truth[:, left])
        values: dict[str, np.ndarray] = {
            "strata": np.asarray(payload["input_strata"])
        }
        for method in methods:
            score = np.asarray(payload["scores"][method], dtype=np.float64)
            score_label = np.sign(score[:, right] - score[:, left])
            pair_correct = (score_label == truth_label) & pair_certificate
            pair_per_input = np.mean(pair_correct, axis=1)
            truth_best = np.asarray(
                [
                    min(
                        range(8),
                        key=lambda index: (
                            float(truth[row, index]),
                            candidate_ids[index],
                        ),
                    )
                    for row in range(240)
                ],
                dtype=np.int64,
            )
            selected = np.asarray(
                [
                    min(
                        range(8),
                        key=lambda index: (
                            float(score[row, index]),
                            candidate_ids[index],
                        ),
                    )
                    for row in range(240)
                ],
                dtype=np.int64,
            )
            top_correct = (selected == truth_best) & top1_certificate
            values[f"{method}:pair"] = pair_per_input
            values[f"{method}:top1"] = top_correct.astype(np.float64)
            summary_rows.append(
                {
                    "cell_id": cell,
                    "pde": cell.split(":")[0],
                    "architecture": cell.split(":")[1],
                    "replicate": cell.split(":")[2],
                    "method": method,
                    "strict_pair_correct_after_indeterminate_as_error": int(
                        np.sum(pair_correct)
                    ),
                    "strict_pair_total": int(pair_correct.size),
                    "strict_pair_accuracy_after_indeterminate_as_error": float(
                        np.mean(pair_correct)
                    ),
                    "strict_top1_correct_after_indeterminate_as_error": int(
                        np.sum(top_correct)
                    ),
                    "strict_top1_total": 240,
                    "strict_top1_accuracy_after_indeterminate_as_error": float(
                        np.mean(top_correct)
                    ),
                    "indeterminate_pair_count": int(
                        np.count_nonzero(~pair_certificate)
                    ),
                    "indeterminate_top1_count": int(
                        np.count_nonzero(~top1_certificate)
                    ),
                }
            )
        arrays[cell] = values

    replicates = int(protocol["statistics"]["bootstrap_replicates"])
    seed = int(protocol["statistics"]["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    draw_by_pde: dict[str, np.ndarray] = {}
    for pde in ("burgers", "reaction_diffusion"):
        strata = arrays[f"{pde}:fno:r1"]["strata"]
        parts = []
        for name in EXPECTED_STRATA:
            indices = np.flatnonzero(strata == name)
            parts.append(
                indices[
                    rng.integers(0, len(indices), size=(replicates, len(indices)))
                ]
            )
        draw_by_pde[pde] = np.concatenate(parts, axis=1)
    cell_bootstrap: dict[tuple[str, str, str], np.ndarray] = {}
    for cell, values in arrays.items():
        draw = draw_by_pde[cell.split(":")[0]]
        for method in methods:
            for metric in metrics:
                cell_bootstrap[(cell, method, metric)] = np.mean(
                    values[f"{method}:{metric}"][draw], axis=1
                )
    replicate_draw = {
        pde: rng.integers(0, 4, size=(replicates, 4))
        for pde in ("burgers", "reaction_diffusion")
    }
    exposed: dict[str, np.ndarray] = {}
    bootstrap_rows: list[dict[str, Any]] = []
    for method in methods:
        for metric in metrics:
            components = []
            for pde in ("burgers", "reaction_diffusion"):
                for architecture in ("fno", "cno"):
                    stack = np.stack(
                        [
                            cell_bootstrap[
                                (f"{pde}:{architecture}:r{index}", method, metric)
                            ]
                            for index in range(1, 5)
                        ],
                        axis=1,
                    )
                    components.append(
                        np.take_along_axis(stack, replicate_draw[pde], axis=1)
                    )
            pooled = np.mean(np.concatenate(components, axis=1), axis=1)
            exposed[f"{method}:{metric}"] = pooled
            low, high = np.quantile(
                pooled, (0.025, 0.975), method="linear"
            )
            bootstrap_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "bootstrap_mean": float(np.mean(pooled)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                    "indeterminate_policy": "count_as_error",
                }
            )
    for metric in metrics:
        difference = (
            exposed[f"propagated_physics:{metric}"]
            - exposed[f"raw_residual:{metric}"]
        )
        exposed[f"propagated_minus_raw:{metric}"] = difference
        low, high = np.quantile(difference, (0.025, 0.975), method="linear")
        bootstrap_rows.append(
            {
                "method": "propagated_minus_raw",
                "metric": metric,
                "bootstrap_mean": float(np.mean(difference)),
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "indeterminate_policy": "count_as_error",
            }
        )

    prop_rows = [row for row in summary_rows if row["method"] == "propagated_physics"]
    group_pair: dict[str, float] = {}
    group_top: dict[str, float] = {}
    for pde in ("burgers", "reaction_diffusion"):
        for architecture in ("fno", "cno"):
            selected = [
                row
                for row in prop_rows
                if row["pde"] == pde and row["architecture"] == architecture
            ]
            group_pair[f"{pde}:{architecture}"] = sum(
                int(row["strict_pair_correct_after_indeterminate_as_error"])
                for row in selected
            ) / sum(int(row["strict_pair_total"]) for row in selected)
            group_top[f"{pde}:{architecture}"] = sum(
                int(row["strict_top1_correct_after_indeterminate_as_error"])
                for row in selected
            ) / sum(int(row["strict_top1_total"]) for row in selected)
    config = protocol["hypotheses"]["C1"]
    checks = {
        "pooled_pairwise_ci_lower": float(
            np.quantile(
                exposed["propagated_physics:pair"], 0.025, method="linear"
            )
        )
        > float(config["pooled_pairwise_ci_lower_strictly_greater_than"]),
        "pooled_top1_ci_lower": float(
            np.quantile(
                exposed["propagated_physics:top1"], 0.025, method="linear"
            )
        )
        > float(config["pooled_top1_ci_lower_strictly_greater_than"]),
        "group_pairwise_minimum": min(group_pair.values())
        >= float(config["group_pairwise_point_minimum"]),
        "group_top1_minimum": min(group_top.values())
        >= float(config["group_top1_point_minimum"]),
        "propagated_minus_raw_pairwise_ci_lower": float(
            np.quantile(
                exposed["propagated_minus_raw:pair"], 0.025, method="linear"
            )
        )
        > float(
            config[
                "propagated_minus_raw_pairwise_ci_lower_strictly_greater_than"
            ]
        ),
        "propagated_minus_raw_top1_ci_lower": float(
            np.quantile(
                exposed["propagated_minus_raw:top1"], 0.025, method="linear"
            )
        )
        > float(
            config[
                "propagated_minus_raw_top1_ci_lower_strictly_greater_than"
            ]
        ),
        "minimum_libraries_pairwise_at_least_0_95": sum(
            float(row["strict_pair_accuracy_after_indeterminate_as_error"]) >= 0.95
            for row in prop_rows
        )
        >= int(config["minimum_libraries_pairwise_at_least_0_95"]),
        "minimum_library_top1_accuracy": min(
            float(row["strict_top1_accuracy_after_indeterminate_as_error"])
            for row in prop_rows
        )
        >= float(config["minimum_library_top1_accuracy"]),
    }
    return {
        "all_gates_passed": all(checks.values()),
        "gates": checks,
        "group_pairwise_accuracy": group_pair,
        "group_top1_accuracy": group_top,
        "summary_rows": summary_rows,
        "bootstrap_rows": bootstrap_rows,
    }


def _adjudicate_c2_r087(
    protocol: Mapping[str, Any],
    result: Mapping[str, Any],
    losses: Mapping[str, np.ndarray],
    input_manifest: Mapping[str, Any],
    candidate_ids: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Adjudicate R087 with absolute and outlier-robust regret co-primary."""

    config = protocol["hypotheses"]["C2"]
    exposed = result["bootstrap_arrays"]
    routes = result["route_rows"]
    primary = int(config["primary_budget"])
    secondary = int(config["secondary_budget"])

    def upper(key: str) -> float:
        return float(np.quantile(exposed[key], 0.975, method="linear"))

    raw_absolute = upper(
        f"{primary}:propagated_minus_raw_residual:absolute_regret"
    ) < float(
        config["primary_raw_absolute_regret_difference_ci_upper_strictly_less_than"]
    )
    robust_metrics = (
        "trimmed_span_normalized_regret",
        "median_span_normalized_regret",
    )
    raw_robust = {
        metric: upper(f"{primary}:propagated_minus_raw_residual:{metric}")
        < float(
            config[
                "primary_raw_robust_regret_difference_ci_upper_strictly_less_than"
            ]
        )
        for metric in robust_metrics
    }
    noninferiority_margin = float(
        config["model_only_median_scale_nreg_noninferiority_margin"]
    )
    model_only_noninferiority = {
        baseline: upper(
            f"{primary}:propagated_minus_{baseline}:median_span_normalized_regret"
        )
        <= noninferiority_margin
        for baseline in ("id_validation", "mean_centrality", "geometric_medoid")
    }

    propagated = [
        row
        for row in routes
        if int(row["audit_budget"]) == primary
        and row["selector"] == "propagated_physics"
    ]
    raw = {
        (str(row["cell_id"]), str(row["audit_panel"])): row
        for row in routes
        if int(row["audit_budget"]) == primary and row["selector"] == "raw_residual"
    }
    by_cell: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in propagated:
        by_cell[str(row["cell_id"])].append(row)
    top2_cells = 0
    exact_or_tolerant_cells = 0
    persistent_rank5_cells = 0
    cell_diagnostics: dict[str, Any] = {}
    for cell, rows in sorted(by_cell.items()):
        top2 = sum(bool(row["oracle_top2"]) for row in rows)
        exact_or_tolerant = sum(
            bool(row["exact_oracle_best"]) or bool(row["tolerant_oracle_best"])
            for row in rows
        )
        rank5 = sum(int(row["oracle_rank"]) >= 5 for row in rows)
        top2_cells += int(top2 >= 6)
        exact_or_tolerant_cells += int(exact_or_tolerant >= 4)
        persistent_rank5_cells += int(
            rank5 >= int(config["persistent_rank5_or_worse_minimum_panels"])
        )
        cell_diagnostics[cell] = {
            "top2_panel_count": top2,
            "exact_or_tolerant_panel_count": exact_or_tolerant,
            "rank5_or_worse_panel_count": rank5,
            "propagated_absolute_regret": float(
                np.mean([float(row["absolute_regret"]) for row in rows])
            ),
            "raw_absolute_regret": float(
                np.mean(
                    [
                        float(raw[(cell, str(row["audit_panel"]))]["absolute_regret"])
                        for row in rows
                    ]
                )
            ),
        }

    group_not_worse: dict[str, bool] = {}
    for pde in ("burgers", "reaction_diffusion"):
        for architecture in ("fno", "cno"):
            selected = [
                value
                for cell, value in cell_diagnostics.items()
                if cell.startswith(f"{pde}:{architecture}:")
            ]
            prop = float(np.mean([value["propagated_absolute_regret"] for value in selected]))
            raw_value = float(np.mean([value["raw_absolute_regret"] for value in selected]))
            group_not_worse[f"{pde}:{architecture}"] = prop <= raw_value + 1.0e-15

    # Four wave comparisons use absolute regret so a catastrophic worst
    # checkpoint cannot shrink the reported difference through normalization.
    wave_comparisons = []
    for wave_index in range(4):
        method_values = {"propagated_physics": [], "raw_residual": []}
        for cell, array in losses.items():
            pde = cell.split(":")[0]
            wave_ids = input_manifest["deployment_waves"][pde][wave_index]["input_ids"]
            all_ids = input_manifest["populations"]["deployment"]["pdes"][pde]
            index = {
                str(record["sample_id"]): position
                for position, record in enumerate(all_ids)
            }
            draw = [index[value] for value in wave_ids]
            risk = np.mean(np.asarray(array)[draw], axis=0)
            best = float(np.min(risk))
            ids = tuple(candidate_ids[cell])
            for method in method_values:
                cell_routes = [
                    row
                    for row in routes
                    if row["cell_id"] == cell
                    and int(row["audit_budget"]) == primary
                    and row["selector"] == method
                ]
                method_values[method].extend(
                    float(risk[ids.index(row["selected_checkpoint"])]) - best
                    for row in cell_routes
                )
        prop = float(np.mean(method_values["propagated_physics"]))
        raw_value = float(np.mean(method_values["raw_residual"]))
        wave_comparisons.append(
            {
                "wave_index": wave_index,
                "propagated_absolute_regret": prop,
                "raw_absolute_regret": raw_value,
                "better": prop < raw_value,
            }
        )

    checks = {
        "primary_raw_absolute_regret_ci": raw_absolute,
        "primary_raw_robust_regret_ci": all(raw_robust.values()),
        "model_only_robust_noninferiority": all(model_only_noninferiority.values()),
        "libraries_top2_in_at_least_6_panels": top2_cells
        >= int(config["minimum_libraries_with_top2_in_at_least_6_of_8_panels"]),
        "libraries_exact_or_tolerant_best_rate": exact_or_tolerant_cells
        >= int(config["minimum_libraries_exact_or_tolerant_best_rate_at_least_0_5"]),
        "no_persistent_rank5_or_worse_library": persistent_rank5_cells
        <= int(config["maximum_libraries_with_persistent_rank5_or_worse_route"]),
        "minimum_waves_better_than_raw": sum(row["better"] for row in wave_comparisons)
        >= int(config["minimum_waves_with_pooled_propagated_better_than_raw"]),
        "all_groups_absolute_regret_not_worse_than_raw": all(group_not_worse.values()),
    }
    return {
        "verdict": (
            str(config["supported_verdict"])
            if all(checks.values())
            else str(config["partial_verdict"])
        ),
        "all_gates_passed": all(checks.values()),
        "gates": checks,
        "raw_robust_ci_checks": raw_robust,
        "model_only_noninferiority": model_only_noninferiority,
        "top2_6_of_8_library_count": top2_cells,
        "exact_or_tolerant_best_library_count": exact_or_tolerant_cells,
        "persistent_rank5_or_worse_library_count": persistent_rank5_cells,
        "group_absolute_regret_not_worse": group_not_worse,
        "wave_comparisons": wave_comparisons,
        "cell_diagnostics": cell_diagnostics,
        "secondary_budget": secondary,
    }


def _adjudicate_c2(
    protocol: Mapping[str, Any],
    result: Mapping[str, Any],
    losses: Mapping[str, np.ndarray],
    input_manifest: Mapping[str, Any],
    candidate_ids: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    if protocol.get("run", {}).get("name") in {
        "R087_FRESH_LIBRARY_REPLICATION",
        "R088_FRESH_INPUT_CONFIRMATION",
        "R089_FRESH_INPUT_CONFIRMATION",
        "R090_FRESH_INPUT_CONFIRMATION",
        "R091_NEW_LIBRARY_REPLICATION",
        "R093_ROBUST_LIBRARY_REPLICATION",
    }:
        return _adjudicate_c2_r087(
            protocol, result, losses, input_manifest, candidate_ids
        )
    config = protocol["hypotheses"]["C2"]
    exposed = result["bootstrap_arrays"]
    routes = result["route_rows"]
    primary = int(config["primary_budget"])
    secondary = int(config["secondary_budget"])
    baseline_checks = {
        baseline: float(
            np.quantile(
                exposed[
                    f"{primary}:propagated_minus_{baseline}:normalized_regret"
                ],
                0.975,
                method="linear",
            )
        )
        < float(
            config[
                "primary_baseline_nreg_difference_ci_upper_strictly_less_than"
            ]
        )
        for baseline in (
            "raw_residual",
            "id_validation",
            "mean_centrality",
            "geometric_medoid",
        )
    }
    propagated_primary = [
        row
        for row in routes
        if int(row["audit_budget"]) == primary
        and row["selector"] == "propagated_physics"
    ]
    raw_primary = {
        (row["cell_id"], row["audit_panel"]): row
        for row in routes
        if int(row["audit_budget"]) == primary and row["selector"] == "raw_residual"
    }
    by_cell = defaultdict(list)
    for row in propagated_primary:
        by_cell[row["cell_id"]].append(row)
    worse_than_raw = 0
    top2_cells = 0
    maximum_cell_nreg = 0.0
    for cell, values in by_cell.items():
        prop = float(np.mean([float(row["normalized_regret"]) for row in values]))
        raw = float(
            np.mean(
                [
                    float(raw_primary[(cell, row["audit_panel"])]["normalized_regret"])
                    for row in values
                ]
            )
        )
        worse_than_raw += int(prop - raw > 0.05)
        top2_cells += int(sum(bool(row["oracle_top2"]) for row in values) >= 6)
        maximum_cell_nreg = max(maximum_cell_nreg, prop)
    group_better = {}
    for pde in ("burgers", "reaction_diffusion"):
        for architecture in ("fno", "cno"):
            values = [
                row
                for row in propagated_primary
                if row["pde"] == pde and row["architecture"] == architecture
            ]
            prop = float(np.mean([float(row["normalized_regret"]) for row in values]))
            raw = float(
                np.mean(
                    [
                        float(
                            raw_primary[(row["cell_id"], row["audit_panel"])][
                                "normalized_regret"
                            ]
                        )
                        for row in values
                    ]
                )
            )
            group_better[f"{pde}:{architecture}"] = prop < raw
    # Evaluate the four frozen deployment waves separately without treating
    # candidate pairs or waves as independent inferential units.
    wave_comparisons = []
    for wave_index in range(4):
        method_values = {"propagated_physics": [], "raw_residual": []}
        for cell, array in losses.items():
            pde = cell.split(":")[0]
            wave_ids = input_manifest["deployment_waves"][pde][wave_index][
                "input_ids"
            ]
            all_ids = input_manifest["populations"]["deployment"]["pdes"][pde]
            index = {
                str(record["sample_id"]): position
                for position, record in enumerate(all_ids)
            }
            draw = [index[value] for value in wave_ids]
            risk = np.mean(np.asarray(array)[draw], axis=0)
            best = float(np.min(risk))
            denominator = max(
                float(np.max(risk)) - best,
                float(protocol["metrics"]["normalized_regret_floor"]),
            )
            ids = tuple(candidate_ids[cell])
            for method in method_values:
                cell_routes = [
                    row
                    for row in routes
                    if row["cell_id"] == cell
                    and int(row["audit_budget"]) == primary
                    and row["selector"] == method
                ]
                method_values[method].extend(
                    [
                        (float(risk[ids.index(row["selected_checkpoint"])]) - best)
                        / denominator
                        for row in cell_routes
                    ]
                )
        prop = float(np.mean(method_values["propagated_physics"]))
        raw = float(np.mean(method_values["raw_residual"]))
        wave_comparisons.append(
            {"wave_index": wave_index, "propagated_nreg": prop, "raw_nreg": raw, "better": prop < raw}
        )
    checks = {
        "primary_better_than_all_baselines_ci": all(baseline_checks.values()),
        "primary_pooled_nreg_ci_upper": float(
            np.quantile(
                exposed[f"{primary}:propagated_physics:normalized_regret"],
                0.975,
                method="linear",
            )
        )
        < float(config["primary_pooled_nreg_ci_upper_strictly_less_than"]),
        "secondary_pooled_nreg_ci_upper": float(
            np.quantile(
                exposed[f"{secondary}:propagated_physics:normalized_regret"],
                0.975,
                method="linear",
            )
        )
        < float(config["secondary_pooled_nreg_ci_upper_strictly_less_than"]),
        "libraries_worse_than_raw_by_over_0_05": worse_than_raw
        <= int(config["maximum_libraries_worse_than_raw_by_over_0_05"]),
        "libraries_top2_in_at_least_6_panels": top2_cells
        >= int(config["minimum_libraries_with_top2_in_at_least_6_of_8_panels"]),
        "maximum_any_library_mean_nreg": maximum_cell_nreg
        <= float(config["maximum_any_library_mean_nreg"]),
        "minimum_waves_better_than_raw": sum(row["better"] for row in wave_comparisons)
        >= int(config["minimum_waves_with_pooled_propagated_better_than_raw"]),
        "all_pde_architecture_groups_better_than_raw": all(group_better.values()),
    }
    return {
        "verdict": (
            str(config["supported_verdict"])
            if all(checks.values())
            else str(config["partial_verdict"])
        ),
        "all_gates_passed": all(checks.values()),
        "gates": checks,
        "baseline_ci_checks": baseline_checks,
        "worse_than_raw_library_count": worse_than_raw,
        "top2_6_of_8_library_count": top2_cells,
        "maximum_cell_mean_normalized_regret": maximum_cell_nreg,
        "group_better_than_raw": group_better,
        "wave_comparisons": wave_comparisons,
    }


def run_r085_truth_reveal(
    *,
    repository_root: Path,
    protocol_path: Path,
    authorization_path: Path,
    output_directory: Path,
    authorize_hidden_truth: bool,
) -> dict[str, Any]:
    """Reveal fresh truth only after the complete no-truth boundary is frozen."""

    if not authorize_hidden_truth:
        raise PermissionError("--authorize-hidden-truth is required")
    if output_directory.exists():
        raise FileExistsError(output_directory)
    repository_root = repository_root.resolve(strict=True)
    state = git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError("R085 reveal requires tracked-clean source")
    protocol = load_r085_protocol(protocol_path, repository_root=repository_root)
    authorization_path = authorization_path.resolve(strict=True)
    submitted_authorization = _read_json(authorization_path)
    solver_recovery: dict[str, Any] | None = None
    recovery_amendment: dict[str, Any] | None = None
    if (
        submitted_authorization.get("schema")
        == R085_SOLVER_RECOVERY_AUTHORIZATION_SCHEMA
    ):
        (
            authorization,
            recovery_amendment,
            solver_recovery,
        ) = _solver_recovery_authorization(
            repository_root=repository_root,
            authorization_path=authorization_path,
            authorization=submitted_authorization,
            state=state,
            protocol_canonical_sha256=canonical_sha256(protocol),
        )
    else:
        authorization = submitted_authorization
        if (
            authorization.get("schema") != R085_AUTHORIZATION_SCHEMA
            or authorization.get("status")
            != "AUTHORIZED_AFTER_R085_PRETRUTH_BOUNDARY"
            or authorization.get("protocol_canonical_sha256")
            != canonical_sha256(protocol)
        ):
            raise RuntimeError("R085 reveal authorization changed")
    boundary_root = Path(str(authorization["pretruth_boundary_root"]))
    boundary = verify_artifact(
        boundary_root,
        str(authorization["pretruth_boundary_manifest_sha256"]),
        expected_schema="r085-pretruth-boundary-manifest-v1",
    )
    boundary_state = _read_json(
        Path(boundary["root"]) / "pretruth_boundary.json"
    )
    if (
        boundary_state.get("schema") != R085_PRETRUTH_BOUNDARY_SCHEMA
        or boundary_state.get("status") != "R085_PRETRUTH_BOUNDARY_FROZEN"
        or boundary_state.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("R085 authorized pretruth boundary changed")
    if solver_recovery is None:
        _authorization_is_committed(
            repository_root,
            authorization_path,
            str(boundary_state["git"]["commit"]),
        )
    bindings = _read_json(Path(boundary["root"]) / "bindings.json")
    candidate_root = Path(str(bindings["candidate"]["root"]))
    candidate_manifest_sha256 = str(bindings["candidate"]["manifest_sha256"])
    evaluation_root = Path(str(bindings["evaluation_freeze"]["root"]))
    evaluation_manifest_sha256 = str(
        bindings["evaluation_freeze"]["manifest_sha256"]
    )
    evaluation = verify_r085_evaluation_freeze(
        repository_root=repository_root,
        protocol_path=protocol_path,
        candidate_root=candidate_root,
        candidate_manifest_sha256=candidate_manifest_sha256,
        freeze_root=evaluation_root,
        freeze_manifest_sha256=evaluation_manifest_sha256,
        require_same_commit=False,
        recovery_source_records=(
            None
            if recovery_amendment is None
            else recovery_amendment["recovery_source_records"]
        ),
    )
    pretruth_root = Path(str(bindings["pretruth"]["root"]))
    deployment_root = Path(str(bindings["selected_only_deployment"]["root"]))
    verify_artifact(
        pretruth_root,
        str(bindings["pretruth"]["manifest_sha256"]),
        expected_schema="r085-pretruth-audit-artifact-manifest-v1",
    )
    verify_artifact(
        deployment_root,
        str(bindings["selected_only_deployment"]["manifest_sha256"]),
        expected_schema="r085-selected-deployment-artifact-manifest-v1",
    )
    output_directory.mkdir(parents=True)
    started = time.perf_counter()
    diagnostic = _read_json(pretruth_root / "resolved_diagnostic_config.json")
    input_manifest = _read_json(pretruth_root / "input_manifest.json")
    instance_specs = specs_from_manifest(input_manifest, population="instancewise")
    deployment_specs = specs_from_manifest(input_manifest, population="deployment")
    combined_specs = {
        pde: instance_specs[pde] + deployment_specs[pde]
        for pde in ("burgers", "reaction_diffusion")
    }
    amendments = evaluation["freeze"]["numerical_amendments"]

    oracle_arguments = {
        "candidate_root": str(candidate_root),
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "pretruth_root": str(pretruth_root),
        "output_root": str(output_directory),
        "protocol": protocol,
        "diagnostic": diagnostic,
    }
    context = multiprocessing.get_context("spawn")
    oracle_process = context.Process(
        target=_oracle_process_entry,
        args=(oracle_arguments,),
        name="r085-postreveal-gpu-oracle-inference",
    )
    oracle_process.start()
    truth_results: dict[str, list[dict[str, Any]]] = {}
    independent: dict[str, Any] = {}
    solver_rows: list[dict[str, Any]] = []
    try:
        for pde in ("burgers", "reaction_diffusion"):
            config = _truth_config(protocol, diagnostic, amendments, pde)
            workers = int(
                protocol["execution"][
                    "burgers_truth_workers"
                    if pde == "burgers"
                    else "reaction_diffusion_truth_workers"
                ]
            )
            first = _run_parallel_truth(
                pde=pde,
                specs=combined_specs[pde],
                config=config,
                workers=workers,
                thread_limit=1,
                start_method=str(protocol["execution"]["multiprocessing_start_method"]),
            )
            if oracle_process.exitcode not in (None, 0):
                raise RuntimeError(
                    "R085 GPU oracle inference failed during first truth pass"
                )
            second = _run_parallel_truth(
                pde=pde,
                specs=combined_specs[pde],
                config=config,
                workers=workers,
                thread_limit=1,
                start_method=str(protocol["execution"]["multiprocessing_start_method"]),
            )
            if oracle_process.exitcode not in (None, 0):
                raise RuntimeError(
                    "R085 GPU oracle inference failed during replay truth pass"
                )
            independent[pde] = _verify_independent_truth_absolute(
                first,
                second,
                maximum_absolute_difference=float(
                    amendments[
                        "independent_truth_recomputation_maximum_absolute_difference"
                    ]
                ),
            )
            truth_results[pde] = first
            for index, row in enumerate(first):
                population = "instancewise" if index < 240 else "deployment"
                spec = combined_specs[pde][index]
                solver_rows.append(
                    {
                        "pde": pde,
                        "population": population,
                        "input_id": row["sample_id"],
                        "input_stratum": spec.split,
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"sample_id", "coarse", "fine"}
                        },
                    }
                )
        oracle_process.join()
        if oracle_process.exitcode != 0:
            raise RuntimeError(
                f"R085 postreveal GPU inference failed: {oracle_process.exitcode}"
            )
    finally:
        _terminate_oracle_process_tree(oracle_process)

    truth_payload: dict[str, Any] = {}
    truth_lookup: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for pde, rows in truth_results.items():
        truth_payload[f"{pde}_input_ids"] = np.asarray(
            [row["sample_id"] for row in rows]
        )
        truth_payload[f"{pde}_coarse_common"] = np.stack(
            [np.asarray(row["coarse"], dtype=np.float64) for row in rows]
        )
        truth_payload[f"{pde}_fine_common"] = np.stack(
            [np.asarray(row["fine"], dtype=np.float64) for row in rows]
        )
        truth_lookup[pde] = {
            str(row["sample_id"]): (
                np.asarray(row["coarse"], dtype=np.float64),
                np.asarray(row["fine"], dtype=np.float64),
            )
            for row in rows
        }
    _write_npz(output_directory / "truth_common_space.npz", **truth_payload)
    _write_csv(output_directory / "truth_solver_telemetry.csv", solver_rows)

    candidate = verify_r085_candidate_artifact(
        candidate_root,
        expected_manifest_sha256=candidate_manifest_sha256,
    )
    deployment_selected = {
        path.stem: _load_prediction_archive(path)
        for path in sorted((deployment_root / "predictions").glob("*.npz"))
    }
    instance_cells: dict[str, dict[str, Any]] = {}
    deployment_losses: dict[str, np.ndarray] = {}
    deployment_losses_coarse: dict[str, np.ndarray] = {}
    deployment_ids: dict[str, tuple[str, ...]] = {}
    deployment_strata: dict[str, tuple[str, ...]] = {}
    candidate_ids: dict[str, tuple[str, ...]] = {}
    candidate_loss_rows: list[dict[str, Any]] = []
    run_name = str(protocol.get("run", {}).get("name"))
    is_r087 = run_name == "R087_FRESH_LIBRARY_REPLICATION"
    is_r088 = run_name == "R088_FRESH_INPUT_CONFIRMATION"
    is_r089 = run_name == "R089_FRESH_INPUT_CONFIRMATION"
    is_r090 = run_name == "R090_FRESH_INPUT_CONFIRMATION"
    is_r091 = run_name == "R091_NEW_LIBRARY_REPLICATION"
    is_r093 = run_name == "R093_ROBUST_LIBRARY_REPLICATION"
    is_rank_aware = (
        is_r087 or is_r088 or is_r089 or is_r090 or is_r091 or is_r093
    )
    qc_summary_rows: list[dict[str, Any]] = []
    qc_observation_summaries: list[dict[str, Any]] = []
    qc_deployment_mean_summaries: list[dict[str, Any]] = []
    qc_directory = output_directory / "oracle_qc_arrays"
    if is_rank_aware:
        qc_directory.mkdir(exist_ok=False)
    refinement_max = 0.0
    refinement_worst: dict[str, Any] | None = None
    selected_replay_max = 0.0
    pair_tolerance = float(
        amendments["tolerant_pairwise_truth_absolute_tie_tolerance"]
    )
    for cell_id, library in sorted(candidate["libraries"].items()):
        pde = str(library["pde"])
        safe = cell_id.replace(":", "_")
        instance_prediction = _load_prediction_archive(
            pretruth_root / "instance_predictions" / f"{safe}.npz"
        )
        with np.load(
            pretruth_root / "instance_score_arrays" / f"{safe}.npz",
            allow_pickle=False,
        ) as archive:
            score_ids = tuple(str(value) for value in archive["input_ids"])
            score_candidates = tuple(str(value) for value in archive["candidate_ids"])
            methods = tuple(str(value) for value in archive["methods"])
            score_values = np.asarray(archive["scores"], dtype=np.float64)
        oracle = _load_prediction_archive(
            output_directory / "oracle_predictions" / f"{safe}.npz"
        )
        ids = tuple(str(item["candidate_id"]) for item in library["candidates"])
        if (
            instance_prediction["candidate_ids"] != ids
            or score_candidates != ids
            or oracle["candidate_ids"] != ids
            or instance_prediction["input_ids"] != score_ids
        ):
            raise RuntimeError("R085 reveal candidate/input alignment changed")
        candidate_ids[cell_id] = ids
        weights = task_weights(pde, diagnostic)
        instance_truth_coarse = np.stack(
            [truth_lookup[pde][value][0] for value in score_ids]
        )
        instance_truth_fine = np.stack(
            [truth_lookup[pde][value][1] for value in score_ids]
        )
        instance_coarse_loss = squared_hilbert_losses(
            instance_prediction["task_predictions"], instance_truth_coarse, weights
        )
        instance_fine_loss = squared_hilbert_losses(
            instance_prediction["task_predictions"], instance_truth_fine, weights
        )
        instance_cells[cell_id] = {
            "input_ids": score_ids,
            "input_strata": tuple(spec.split for spec in instance_specs[pde]),
            "candidate_ids": ids,
            "truth_losses": instance_fine_loss,
            "scores": {
                method: score_values[index]
                for index, method in enumerate(methods)
            },
        }
        deploy_ids = oracle["input_ids"]
        deployment_ids[cell_id] = deploy_ids
        deployment_strata[cell_id] = tuple(
            spec.split for spec in deployment_specs[pde]
        )
        deploy_truth_coarse = np.stack(
            [truth_lookup[pde][value][0] for value in deploy_ids]
        )
        deploy_truth_fine = np.stack(
            [truth_lookup[pde][value][1] for value in deploy_ids]
        )
        deploy_coarse_loss = squared_hilbert_losses(
            oracle["task_predictions"], deploy_truth_coarse, weights
        )
        deploy_fine_loss = squared_hilbert_losses(
            oracle["task_predictions"], deploy_truth_fine, weights
        )
        deployment_losses[cell_id] = deploy_fine_loss
        deployment_losses_coarse[cell_id] = deploy_coarse_loss
        for population, population_ids, coarse, fine in (
            ("instancewise", score_ids, instance_coarse_loss, instance_fine_loss),
            ("deployment", deploy_ids, deploy_coarse_loss, deploy_fine_loss),
        ):
            qc_audit = None
            if is_rank_aware:
                qc_config = protocol["truth"]["oracle_qc"]
                qc_audit = audit_loss_refinement(
                    coarse=coarse,
                    fine=fine,
                    candidate_ids=ids,
                    input_ids=population_ids,
                    tie_tolerance=pair_tolerance,
                    hybrid_absolute_tolerance=float(
                        qc_config["hybrid_absolute_tolerance"]
                    ),
                    hybrid_relative_tolerance=float(
                        qc_config["hybrid_relative_tolerance"]
                    ),
                )
                qc_summary_rows.append(
                    {
                        "cell_id": cell_id,
                        "pde": pde,
                        "architecture": cell_id.split(":")[1],
                        "replicate": cell_id.split(":")[2],
                        "population": population,
                        **qc_audit["summary"],
                    }
                )
                qc_observation_summaries.append(qc_audit["summary"])
                pair = qc_audit["pair"]
                top1 = qc_audit["top1"]
                candidate_qc = qc_audit["candidate"]
                _write_npz(
                    qc_directory / f"{safe}_{population}.npz",
                    input_ids=np.asarray(population_ids),
                    candidate_ids=np.asarray(ids),
                    candidate_absolute_difference=candidate_qc[
                        "absolute_difference"
                    ],
                    candidate_normalized_difference=candidate_qc[
                        "normalized_difference"
                    ],
                    candidate_hybrid_allowed=candidate_qc["hybrid_allowed"],
                    candidate_hybrid_pass=candidate_qc["hybrid_pass"],
                    pair_left_index=pair["left_index"],
                    pair_right_index=pair["right_index"],
                    pair_coarse_gap=pair["coarse_gap"],
                    pair_fine_gap=pair["fine_gap"],
                    pair_radius=pair["radius"],
                    pair_interval_lower=pair["interval_lower"],
                    pair_interval_upper=pair["interval_upper"],
                    pair_coarse_strict_label=pair["coarse_strict_label"],
                    pair_fine_strict_label=pair["fine_strict_label"],
                    pair_strict_certificate=pair["strict_certificate"],
                    pair_coarse_tolerance_label=pair[
                        "coarse_tolerance_label"
                    ],
                    pair_fine_tolerance_label=pair["fine_tolerance_label"],
                    pair_tolerance_certificate_label=pair[
                        "tolerance_certificate_label"
                    ],
                    pair_tolerance_certificate=pair[
                        "tolerance_certificate"
                    ],
                    top1_coarse_best_index=top1["coarse_best_index"],
                    top1_fine_best_index=top1["fine_best_index"],
                    top1_certificate=top1["certificate"],
                    top1_change=top1["change"],
                )
            for input_index, input_id in enumerate(population_ids):
                stratum = (
                    instance_cells[cell_id]["input_strata"][input_index]
                    if population == "instancewise"
                    else deployment_strata[cell_id][input_index]
                )
                for candidate_index, candidate_id in enumerate(ids):
                    difference = abs(
                        float(fine[input_index, candidate_index])
                        - float(coarse[input_index, candidate_index])
                    )
                    if difference > refinement_max:
                        refinement_max = difference
                        refinement_worst = {
                            "cell_id": cell_id,
                            "population": population,
                            "input_id": input_id,
                            "candidate_id": candidate_id,
                            "coarse_loss": float(coarse[input_index, candidate_index]),
                            "fine_loss": float(fine[input_index, candidate_index]),
                            "absolute_difference": difference,
                        }
                    candidate_row = {
                            "cell_id": cell_id,
                            "pde": pde,
                            "architecture": cell_id.split(":")[1],
                            "replicate": cell_id.split(":")[2],
                            "population": population,
                            "input_id": input_id,
                            "input_stratum": stratum,
                            "candidate_index": candidate_index,
                            "candidate_id": candidate_id,
                            "coarse_loss": float(coarse[input_index, candidate_index]),
                            "fine_loss": float(fine[input_index, candidate_index]),
                            "absolute_refinement_difference": difference,
                        }
                    if qc_audit is not None:
                        candidate_row.update(
                            {
                                "normalized_refinement_difference": float(
                                    qc_audit["candidate"][
                                        "normalized_difference"
                                    ][input_index, candidate_index]
                                ),
                                "hybrid_allowed_difference": float(
                                    qc_audit["candidate"]["hybrid_allowed"][
                                        input_index, candidate_index
                                    ]
                                ),
                                "hybrid_gate_pass": bool(
                                    qc_audit["candidate"]["hybrid_pass"][
                                        input_index, candidate_index
                                    ]
                                ),
                            }
                        )
                    candidate_loss_rows.append(candidate_row)
        if is_rank_aware:
            mean_audit = audit_loss_refinement(
                coarse=np.mean(deploy_coarse_loss, axis=0, keepdims=True),
                fine=np.mean(deploy_fine_loss, axis=0, keepdims=True),
                candidate_ids=ids,
                input_ids=("deployment_mean",),
                tie_tolerance=pair_tolerance,
                hybrid_absolute_tolerance=float(
                    protocol["truth"]["oracle_qc"]["hybrid_absolute_tolerance"]
                ),
                hybrid_relative_tolerance=float(
                    protocol["truth"]["oracle_qc"]["hybrid_relative_tolerance"]
                ),
            )
            qc_summary_rows.append(
                {
                    "cell_id": cell_id,
                    "pde": pde,
                    "architecture": cell_id.split(":")[1],
                    "replicate": cell_id.split(":")[2],
                    "population": "deployment_mean",
                    **mean_audit["summary"],
                }
            )
            qc_deployment_mean_summaries.append(mean_audit["summary"])
            pair = mean_audit["pair"]
            top1 = mean_audit["top1"]
            _write_npz(
                qc_directory / f"{safe}_deployment_mean.npz",
                candidate_ids=np.asarray(ids),
                pair_left_index=pair["left_index"],
                pair_right_index=pair["right_index"],
                pair_coarse_gap=pair["coarse_gap"],
                pair_fine_gap=pair["fine_gap"],
                pair_radius=pair["radius"],
                pair_strict_certificate=pair["strict_certificate"],
                pair_tolerance_certificate=pair["tolerance_certificate"],
                top1_coarse_best_index=top1["coarse_best_index"],
                top1_fine_best_index=top1["fine_best_index"],
                top1_certificate=top1["certificate"],
                top1_change=top1["change"],
            )
        selected = deployment_selected[safe]
        if selected["input_ids"] != deploy_ids:
            raise RuntimeError("R085 selected deployment input order changed")
        for axis, selected_id in enumerate(selected["candidate_ids"]):
            oracle_axis = ids.index(selected_id)
            selected_replay_max = max(
                selected_replay_max,
                float(
                    np.max(
                        np.abs(
                            np.asarray(
                                selected["task_predictions"][:, axis],
                                dtype=np.float64,
                            )
                            - np.asarray(
                                oracle["task_predictions"][:, oracle_axis],
                                dtype=np.float64,
                            )
                        )
                    )
                ),
            )
    replay_gate = float(
        amendments["selected_checkpoint_replay_maximum_absolute_difference"]
    )
    qc_result: dict[str, Any] | None = None
    if is_rank_aware:
        observation_qc = aggregate_qc_summaries(qc_observation_summaries)
        deployment_mean_qc = aggregate_qc_summaries(
            qc_deployment_mean_summaries
        )
        qc_config = protocol["truth"]["oracle_qc"]
        qc_checks = formal_qc_checks(
            observation=observation_qc,
            deployment_mean=deployment_mean_qc,
            config=qc_config,
            selected_replay_maximum=selected_replay_max,
            selected_replay_tolerance=replay_gate,
        )
        qc_result = {
            "schema": (
                "r093-formal-oracle-qc-v1"
                if is_r093
                else (
                    "r091-formal-oracle-qc-v1"
                    if is_r091
                    else (
                        "r090-formal-oracle-qc-v1"
                        if is_r090
                        else (
                            "r089-formal-oracle-qc-v1"
                            if is_r089
                            else (
                                "r088-formal-oracle-qc-v1"
                                if is_r088
                                else "r087-formal-oracle-qc-v1"
                            )
                        )
                    )
                )
            ),
            "status": (
                (
                    "R093_FORMAL_ORACLE_QC_PASS"
                    if is_r093
                    else (
                        "R091_FORMAL_ORACLE_QC_PASS"
                        if is_r091
                        else (
                            "R090_FORMAL_ORACLE_QC_PASS"
                            if is_r090
                            else (
                                "R089_FORMAL_ORACLE_QC_PASS"
                                if is_r089
                                else (
                                    "R088_FORMAL_ORACLE_QC_PASS"
                                    if is_r088
                                    else "R087_FORMAL_ORACLE_QC_PASS"
                                )
                            )
                        )
                    )
                )
                if all(qc_checks.values())
                else (
                    "R093_FORMAL_ORACLE_QC_FAIL"
                    if is_r093
                    else (
                        "R091_FORMAL_ORACLE_QC_FAIL"
                        if is_r091
                        else (
                            "R090_FORMAL_ORACLE_QC_FAIL"
                            if is_r090
                            else (
                                "R089_FORMAL_ORACLE_QC_FAIL"
                                if is_r089
                                else (
                                    "R088_FORMAL_ORACLE_QC_FAIL"
                                    if is_r088
                                    else "R087_FORMAL_ORACLE_QC_FAIL"
                                )
                            )
                        )
                    )
                )
            ),
            "calibration_artifact_sha256": qc_config[
                "calibration_artifact_sha256"
            ],
            "hybrid_absolute_tolerance": qc_config[
                "hybrid_absolute_tolerance"
            ],
            "hybrid_relative_tolerance": qc_config[
                "hybrid_relative_tolerance"
            ],
            "maximum_tolerance_transition_rate": qc_config[
                "maximum_tolerance_transition_rate"
            ],
            "observation_level": observation_qc,
            "deployment_mean": deployment_mean_qc,
            "checks": qc_checks,
            "all_hard_gates_passed": all(qc_checks.values()),
            "candidate_hybrid_violation_count_report_only": (
                observation_qc["hybrid_violation_count"]
                if qc_config.get("candidate_hybrid_gate_role") == "report_only"
                else None
            ),
            "indeterminate_pairs_retained": observation_qc["pair_count"]
            - observation_qc["strict_pair_certificate_count"],
            "indeterminate_top1_retained": observation_qc["input_count"]
            - observation_qc["top1_certificate_count"],
            "continuum_convergence_theorem_claimed": False,
        }
        if is_r089 or is_r090 or is_r091 or is_r093:
            qc_result["linear_postcheck_calibration_artifact_sha256"] = (
                qc_config["linear_postcheck_calibration_artifact_sha256"]
            )
            qc_result["linear_postcheck_frozen_factor"] = qc_config[
                "linear_postcheck_frozen_factor"
            ]
        _write_csv(output_directory / "candidate_truth_losses.csv", candidate_loss_rows)
        _write_csv(output_directory / "oracle_qc_by_cell.csv", qc_summary_rows)
        _write_json(output_directory / "oracle_qc_summary.json", qc_result)
        premetric_failed = not all(qc_checks.values())
        refinement_gate: float | None = None
    else:
        refinement_gate = float(
            protocol["truth"]["maximum_candidate_loss_refinement_difference"]
        )
        premetric_failed = (
            refinement_max > refinement_gate or selected_replay_max > replay_gate
        )
    if premetric_failed:
        failure = {
            "schema": "r085-truth-reveal-failure-v1",
            "status": "FAILED_PREMETRIC_TRUTH_OR_REPLAY_GATE",
            "maximum_candidate_loss_refinement_difference": refinement_max,
            "refinement_gate": refinement_gate,
            "worst_refinement_record": refinement_worst,
            "maximum_selected_replay_difference": selected_replay_max,
            "selected_replay_gate": replay_gate,
            "truth_accessed": True,
            "confirmatory_metrics_emitted": False,
            "rank_aware_oracle_qc": qc_result,
        }
        _write_json(output_directory / "failure.json", failure)
        raise RuntimeError("R085 premetric truth/replay gate failed")

    c1 = build_instancewise_results(
        cells=instance_cells,
        pair_tolerance=pair_tolerance,
        bootstrap_replicates=int(protocol["statistics"]["bootstrap_replicates"]),
        bootstrap_seed=int(protocol["statistics"]["bootstrap_seed"]),
    )
    c1_conservative = None
    if is_rank_aware:
        c1_conservative = _r087_conservative_c1_sensitivity(
            protocol=protocol,
            instance_cells=instance_cells,
            qc_directory=qc_directory,
        )
    selections = _read_csv(pretruth_root / "selected_checkpoint_manifest.csv")
    selector_scores = _read_csv(pretruth_root / "selector_scores.csv")
    c2 = build_library_selection_results(
        protocol=protocol,
        losses=deployment_losses,
        input_ids=deployment_ids,
        input_strata=deployment_strata,
        candidate_ids=candidate_ids,
        selections=selections,
        selector_scores=selector_scores,
        input_manifest=input_manifest,
    )
    c2_coarse = None
    if is_rank_aware:
        c2_coarse = build_library_selection_results(
            protocol=protocol,
            losses=deployment_losses_coarse,
            input_ids=deployment_ids,
            input_strata=deployment_strata,
            candidate_ids=candidate_ids,
            selections=selections,
            selector_scores=selector_scores,
            input_manifest=input_manifest,
        )
    c1_adjudication = _adjudicate_c1(protocol, c1)
    if c1_conservative is not None:
        standard_passed = bool(c1_adjudication["all_gates_passed"])
        conservative_passed = bool(c1_conservative["all_gates_passed"])
        c1_adjudication = {
            **c1_adjudication,
            "standard_fine_grid_all_gates_passed": standard_passed,
            "conservative_indeterminate_as_error": {
                key: value
                for key, value in c1_conservative.items()
                if key not in {"summary_rows", "bootstrap_rows"}
            },
            "all_gates_passed": standard_passed and conservative_passed,
            "verdict": (
                str(protocol["hypotheses"]["C1"]["supported_verdict"])
                if standard_passed and conservative_passed
                else "FRESH_LIBRARY_INSTANCEWISE_NOT_SUPPORTED"
            ),
        }
    c2_adjudication = _adjudicate_c2(
        protocol, c2, deployment_losses, input_manifest, candidate_ids
    )
    c2_coarse_adjudication = None
    if c2_coarse is not None:
        c2_coarse_adjudication = _adjudicate_c2(
            protocol,
            c2_coarse,
            deployment_losses_coarse,
            input_manifest,
            candidate_ids,
        )
        fine_passed = bool(c2_adjudication["all_gates_passed"])
        coarse_passed = bool(c2_coarse_adjudication["all_gates_passed"])
        gates_equal = c2_adjudication["gates"] == c2_coarse_adjudication["gates"]
        c2_adjudication = {
            **c2_adjudication,
            "fine_grid_all_gates_passed": fine_passed,
            "coarse_grid_all_gates_passed": coarse_passed,
            "coarse_fine_gate_vector_equal": gates_equal,
            "all_gates_passed": fine_passed and coarse_passed and gates_equal,
            "verdict": (
                str(protocol["hypotheses"]["C2"]["supported_verdict"])
                if fine_passed and coarse_passed and gates_equal
                else str(protocol["hypotheses"]["C2"]["partial_verdict"])
            ),
        }
    c3_adjudication: dict[str, Any] | None = None
    if is_r093:
        gate_path = candidate_root / "candidate_bundle_homogeneity_gate.json"
        gate_value = _read_json(gate_path)
        if (
            gate_value.get("schema")
            != "r093-id-only-library-homogeneity-gate-v1"
            or gate_value.get("fresh_ood_inputs_accessed") is not False
            or gate_value.get("fresh_ood_truth_accessed") is not False
            or gate_value.get("candidate_removal_performed") is not False
        ):
            raise RuntimeError("R093 ID-only bundle gate artifact changed")
        gate_rows = {
            str(row["library_id"]): row for row in gate_value["rows"]
        }
        if set(gate_rows) != set(candidate_ids):
            raise RuntimeError("R093 bundle-gate library universe changed")
        primary_rows = {
            str(row["group"]): row
            for row in c1["summary_rows"]
            if row["scope"] == "cell"
            and row["method"] == "propagated_physics"
        }
        if set(primary_rows) != set(candidate_ids):
            raise RuntimeError("R093 primary cell summary universe changed")
        config = protocol["hypotheses"]["C3"]
        accepted = sorted(
            cell for cell, row in gate_rows.items() if bool(row["gate_pass"])
        )
        abstained = sorted(set(candidate_ids) - set(accepted))
        pair_minimum = float(
            config["minimum_accepted_library_pairwise_accuracy"]
        )
        top1_minimum = float(
            config["minimum_accepted_library_top1_accuracy"]
        )
        false_accepts = [
            {
                "cell_id": cell,
                "strict_pair_accuracy": float(
                    primary_rows[cell]["strict_pair_accuracy"]
                ),
                "strict_top1_accuracy": float(
                    primary_rows[cell]["strict_top1_accuracy"]
                ),
            }
            for cell in accepted
            if float(primary_rows[cell]["strict_pair_accuracy"]) < pair_minimum
            or float(primary_rows[cell]["strict_top1_accuracy"]) < top1_minimum
        ]
        coverage = len(accepted) / len(candidate_ids)
        checks = {
            "minimum_library_coverage": coverage
            >= float(config["minimum_library_coverage"]),
            "catastrophic_false_accept_count": len(false_accepts)
            <= int(config["catastrophic_false_accept_allowed"]),
        }
        c3_adjudication = {
            "verdict": (
                "ID_ONLY_LIBRARY_SELECT_OR_ABSTAIN_SUPPORTED"
                if all(checks.values())
                else "ID_ONLY_LIBRARY_SELECT_OR_ABSTAIN_NOT_SUPPORTED"
            ),
            "all_gates_passed": all(checks.values()),
            "checks": checks,
            "coverage": coverage,
            "accepted_library_count": len(accepted),
            "abstained_library_count": len(abstained),
            "accepted_libraries": accepted,
            "abstained_libraries": abstained,
            "false_accepts": false_accepts,
            "accepted_cell_metrics": {
                cell: {
                    "strict_pair_accuracy": float(
                        primary_rows[cell]["strict_pair_accuracy"]
                    ),
                    "strict_top1_accuracy": float(
                        primary_rows[cell]["strict_top1_accuracy"]
                    ),
                }
                for cell in accepted
            },
            "abstained_cell_metrics_posttruth_description_only": {
                cell: {
                    "strict_pair_accuracy": float(
                        primary_rows[cell]["strict_pair_accuracy"]
                    ),
                    "strict_top1_accuracy": float(
                        primary_rows[cell]["strict_top1_accuracy"]
                    ),
                }
                for cell in abstained
            },
            "candidate_removal_performed": False,
            "formal_unconditional_primary_uses_all_libraries": True,
            "interpretation": config["interpretation"],
        }
    cost_rows = _metric_and_cost_results(
        pretruth_root=pretruth_root,
        deployment_root=deployment_root,
        route_rows=c2["route_rows"],
    )
    candidate_specific_development = _candidate_specific_development_results(
        pretruth_root=pretruth_root,
        instance_cells=instance_cells,
    )
    if not is_rank_aware:
        _write_csv(output_directory / "candidate_truth_losses.csv", candidate_loss_rows)
    _write_csv(output_directory / "c1_pairwise_results.csv", c1["pair_rows"])
    _write_csv(output_directory / "c1_top1_results.csv", c1["top1_rows"])
    _write_csv(output_directory / "c1_cell_summary.csv", c1["summary_rows"])
    _write_csv(output_directory / "c1_bootstrap.csv", c1["bootstrap_rows"])
    if c1_conservative is not None:
        _write_csv(
            output_directory / "c1_oracle_conservative_cell_summary.csv",
            c1_conservative["summary_rows"],
        )
        _write_csv(
            output_directory / "c1_oracle_conservative_bootstrap.csv",
            c1_conservative["bootstrap_rows"],
        )
    _write_csv(output_directory / "c2_route_results.csv", c2["route_rows"])
    _write_csv(output_directory / "c2_ranking_results.csv", c2["ranking_rows"])
    _write_csv(output_directory / "c2_bootstrap.csv", c2["bootstrap_rows"])
    if c2_coarse is not None:
        _write_csv(
            output_directory / "c2_coarse_oracle_route_results.csv",
            c2_coarse["route_rows"],
        )
        _write_csv(
            output_directory / "c2_coarse_oracle_bootstrap.csv",
            c2_coarse["bootstrap_rows"],
        )
        _write_json(
            output_directory / "c2_coarse_oracle_adjudication.json",
            c2_coarse_adjudication,
        )
    bootstrap_arrays: dict[str, Any] = {}
    bootstrap_index: dict[str, str] = {}
    for prefix, values in (
        ("c1", c1["bootstrap_arrays"]),
        ("c2", c2["bootstrap_arrays"]),
    ):
        for index, (key, array) in enumerate(sorted(values.items())):
            archive_key = f"{prefix}_{index:03d}"
            bootstrap_arrays[archive_key] = np.asarray(array, dtype=np.float64)
            bootstrap_index[archive_key] = str(key)
    _write_npz(
        output_directory / "bootstrap_replicates.npz",
        **bootstrap_arrays,
    )
    _write_json(
        output_directory / "bootstrap_replicate_index.json",
        {
            "bootstrap_replicates": int(
                protocol["statistics"]["bootstrap_replicates"]
            ),
            "bootstrap_seed": int(protocol["statistics"]["bootstrap_seed"]),
            "arrays": bootstrap_index,
        },
    )
    _write_csv(
        output_directory / "c2_random_expectation.csv",
        c2["random_expectation_rows"],
    )
    _write_csv(output_directory / "cost_and_break_even.csv", cost_rows)
    _write_csv(
        output_directory / "candidate_specific_development_summary.csv",
        candidate_specific_development,
    )
    _write_json(output_directory / "c1_adjudication.json", c1_adjudication)
    _write_json(output_directory / "c2_adjudication.json", c2_adjudication)
    if c3_adjudication is not None:
        _write_json(
            output_directory / "c3_bundle_gate_adjudication.json",
            c3_adjudication,
        )
    if is_r087:
        overall = (
            "R087_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R087_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R087_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    elif is_r088:
        overall = (
            "R088_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R088_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R088_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    elif is_r089:
        overall = (
            "R089_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R089_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R089_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    elif is_r090:
        overall = (
            "R090_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R090_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R090_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    elif is_r091:
        overall = (
            "R091_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R091_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R091_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    elif is_r093:
        overall = (
            "R093_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R093_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R093_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    else:
        overall = (
            "R085_C1_AND_C2_PROSPECTIVELY_SUPPORTED"
            if c1_adjudication["all_gates_passed"]
            and c2_adjudication["all_gates_passed"]
            else (
                "R085_FRESH_LIBRARY_INSTANCEWISE_ONLY"
                if c1_adjudication["all_gates_passed"]
                else "R085_CONFIRMATORY_NOT_SUPPORTED"
            )
        )
    result = {
        "schema": R085_REVEAL_SCHEMA,
        "status": "R085_TRUTH_REVEAL_COMPLETE",
        "overall_verdict": overall,
        "c1_verdict": c1_adjudication["verdict"],
        "c2_verdict": c2_adjudication["verdict"],
        "c3_verdict": (
            None if c3_adjudication is None else c3_adjudication["verdict"]
        ),
        "git": state,
        "protocol_canonical_sha256": canonical_sha256(protocol),
        "pretruth_boundary_manifest_sha256": authorization[
            "pretruth_boundary_manifest_sha256"
        ],
        "input_count_per_pde": 1200,
        "instancewise_input_count_per_pde": 240,
        "deployment_input_count_per_pde": 960,
        "cell_count": 16,
        "candidate_count_per_cell": 8,
        "silent_drops": 0,
        "independent_truth_recomputation": independent,
        "maximum_candidate_loss_refinement_difference": refinement_max,
        "maximum_selected_replay_difference": selected_replay_max,
        "rank_aware_oracle_qc": qc_result,
        "fresh_ood_truth_accessed": True,
        "selector_modified_after_truth": False,
        "solver_recovery": solver_recovery,
        "evidence_class": (
            "prospective_confirmatory"
            if solver_recovery is None
            else solver_recovery["evidence_class"]
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_directory / "result.json", result)
    manifest = _artifact_manifest(output_directory)
    return {
        **result,
        "artifact_directory": str(output_directory.resolve()),
        "artifact_manifest_sha256": file_sha256(
            output_directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
    }


__all__ = [
    "R085_AUTHORIZATION_SCHEMA",
    "R085_REVEAL_SCHEMA",
    "R085_SOLVER_RECOVERY_AMENDMENT_SCHEMA",
    "R085_SOLVER_RECOVERY_AUTHORIZATION_SCHEMA",
    "run_r085_truth_reveal",
]
