"""Frozen fresh hidden-truth reveal and end-to-end ranking adjudication.

The module has a hard two-stage boundary:

1. :func:`freeze_fresh_truth_reveal` reads only R064 pretruth artifacts and
   writes every decision, tolerance, selector definition, and report schema.
2. :func:`run_fresh_truth_reveal` requires a separately committed
   authorization that binds the freeze artifact before any oracle solve is
   reachable.

The exact cross-grid certificate guarantees only the fine-grid diagnostic
sign.  Truth concordance is always reported as an empirical reveal result.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import yaml

from opproprank.exact_gap_certificate_analysis import compute_pair_geometry
from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    solve_burgers_truth,
    solve_burgers_truth_integrating_factor,
)
from opproprank.data import BurgersInputSpec, load_burgers_protocol
from opproprank.fresh_pretruth_pipeline import _linear_dirichlet_transfer
from opproprank.multigrid import periodic_fourier_resample
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    ReactionDiffusionLinearSolveError,
    ReactionDiffusionNonlinearSolveError,
    reaction_diffusion_residual_scores,
    solve_reaction_diffusion_truth,
)
from opproprank.reaction_diffusion_data import (
    ReactionDiffusionInputSpec,
    load_reaction_diffusion_protocol,
)
from opproprank.selectors import full_residual_scores


FloatArray = NDArray[np.float64]
FREEZE_SCHEMA = "fresh-hidden-truth-final-freeze-v1"
FREEZE_MANIFEST_SCHEMA = "fresh-hidden-truth-final-freeze-manifest-v1"
AUTHORIZATION_SCHEMA = "fresh-hidden-truth-reveal-authorization-v1"
AMENDED_AUTHORIZATION_SCHEMA = (
    "fresh-hidden-truth-reveal-amended-authorization-v1"
)
EXECUTION_AMENDMENT_SCHEMA = "fresh-hidden-truth-execution-amendment-v1"
REVEAL_SCHEMA = "fresh-hidden-truth-reveal-v1"
REVEAL_MANIFEST_SCHEMA = "fresh-hidden-truth-reveal-manifest-v1"
EXPECTED_PDES = ("burgers", "reaction_diffusion")
EXPECTED_SCENARIOS = ("fixed_candidate", "checkpoint_reinference")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json(path: Path, *, label: str) -> dict[str, Any]:
    def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            value[key] = item
        return value

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(
            stream,
            object_pairs_hook=reject_duplicate,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"{label} contains non-finite token {token}")
            ),
        )
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _write_new_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o644,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise


def _write_new_json(path: Path, value: Any) -> None:
    _write_new_bytes(
        path,
        (
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8"),
    )


def _write_new_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str] | None = None,
) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table {path.name}")
    columns = list(fieldnames or rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o644,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=columns,
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository_root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def _require_clean_git(repository_root: Path) -> dict[str, Any]:
    state = _git_state(repository_root)
    if state["dirty"]:
        raise RuntimeError(
            "fresh truth freeze/reveal requires a clean worktree: "
            + "; ".join(state["status"])
        )
    return state


def load_fresh_truth_reveal_protocol(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.load(stream, Loader=_UniqueKeyLoader)
    if not isinstance(value, dict):
        raise ValueError("truth-reveal protocol must be a YAML mapping")
    validate_fresh_truth_reveal_protocol(value)
    return value


def _require_mapping(
    value: Any,
    *,
    name: str,
    required: Iterable[str],
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    missing = sorted(set(required) - set(value))
    if missing:
        raise ValueError(f"{name} is missing keys: {missing}")
    return value


def validate_fresh_truth_reveal_protocol(value: Mapping[str, Any]) -> None:
    if value.get("schema") != "fresh-hidden-truth-reveal-protocol-v1":
        raise ValueError("truth-reveal protocol schema changed")
    run = _require_mapping(
        value.get("run"),
        name="run",
        required=(
            "name",
            "stage_before_authorization",
            "selector_changes_after_authorization_allowed",
            "metric_changes_after_authorization_allowed",
            "tolerance_changes_after_authorization_allowed",
            "certificate_changes_after_authorization_allowed",
        ),
    )
    allowed_run_names = {
        "r073_fresh_hidden_truth_reveal",
        "r081_prospective_truth_replication",
    }
    if (
        run["name"] not in allowed_run_names
        or run["stage_before_authorization"] != "PRETRUTH_FINAL_FREEZE"
        or any(
            run[name] is not False
            for name in (
                "selector_changes_after_authorization_allowed",
                "metric_changes_after_authorization_allowed",
                "tolerance_changes_after_authorization_allowed",
                "certificate_changes_after_authorization_allowed",
            )
        )
    ):
        raise ValueError("truth-reveal freeze boundary changed")
    sources = _require_mapping(
        value.get("sources"),
        name="sources",
        required=(
            "formal_pretruth_directory",
            "candidate_artifact_directory",
            "exact_gap_audit_directory",
            "expected_files",
            "expected_protocol_canonical_sha256",
            "expected_candidate_library_aggregate_sha256",
            "expected_inputs_per_pde",
            "expected_candidates_per_cell",
            "expected_cells",
            "expected_reinference_pairs",
            "expected_fixed_pairs",
        ),
    )
    if (
        int(sources["expected_inputs_per_pde"]) != 240
        or int(sources["expected_candidates_per_cell"]) != 8
        or int(sources["expected_cells"]) != 8
        or int(sources["expected_reinference_pairs"]) != 53_760
        or int(sources["expected_fixed_pairs"]) != 134_400
    ):
        raise ValueError("truth-reveal population sizes changed")
    truth = _require_mapping(
        value.get("truth"),
        name="truth",
        required=(
            "common_space",
            "burgers",
            "reaction_diffusion",
            "independent_recomputation",
            "independent_recomputation_max_abs",
            "failure_policy",
            "maximum_candidate_loss_refinement_difference",
        ),
    )
    if (
        truth["independent_recomputation"] is not True
        or float(truth["independent_recomputation_max_abs"]) != 1.0e-12
        or truth["failure_policy"] != "fail_entire_pde_no_metric_rows"
        or float(truth["maximum_candidate_loss_refinement_difference"])
        != 1.0e-6
    ):
        raise ValueError("truth solver/refinement gate changed")
    tolerance = _require_mapping(
        value.get("tolerances"),
        name="tolerances",
        required=(
            "truth_pair_tie",
            "truth_top1_tie",
            "diagnostic_label",
            "non_diagnostic_selector_score_tie",
            "numerical_identity_factor_eps",
        ),
    )
    if (
        float(tolerance["truth_pair_tie"]) != 1.0e-6
        or float(tolerance["truth_top1_tie"]) != 1.0e-6
        or float(tolerance["non_diagnostic_selector_score_tie"]) != 1.0e-12
        or int(tolerance["numerical_identity_factor_eps"]) != 4096
    ):
        raise ValueError("frozen truth/selector tolerance changed")
    certificate = _require_mapping(
        _require_mapping(
            value.get("selectors"),
            name="selectors",
            required=(
                "raw_residual",
                "propagated_physics",
                "id_validation",
                "random_expectation",
                "exact_certificate",
                "margin_only_coverage_matched",
            ),
        )["exact_certificate"],
        name="selectors.exact_certificate",
        required=("first_order_term", "remainder", "pair_rule", "top1_rule"),
    )
    if (
        certificate["first_order_term"]
        != "exact_shared_q_squared_hilbert_gap_term"
        or certificate["remainder"]
        != "2*inner(d_q-(d_i+d_j)/2,d_i-d_j)"
    ):
        raise ValueError("exact certificate identity changed")
    bootstrap = _require_mapping(
        value.get("bootstrap"),
        name="bootstrap",
        required=("unit", "replicates", "seed", "confidence", "interval"),
    )
    if (
        bootstrap["unit"] != "deployment_input_cluster"
        or int(bootstrap["replicates"]) != 10_000
        or int(bootstrap["seed"]) != 80_173_001
        or float(bootstrap["confidence"]) != 0.95
    ):
        raise ValueError("bootstrap contract changed")
    reporting = _require_mapping(
        value.get("reporting"),
        name="reporting",
        required=("scopes", "required_files", "zero_silent_drop"),
    )
    if reporting["zero_silent_drop"] is not True:
        raise ValueError("silent-drop prohibition changed")
    prohibitions = set(value.get("prohibitions", ()))
    required_prohibitions = {
        "no_truth_access_before_final_freeze_artifact",
        "no_selector_or_threshold_tuning_after_truth",
        "no_candidate_filtering_or_replacement_after_truth",
        "no_dropping_failed_inputs_or_negative_cells",
        "no_claim_that_diagnostic_certificate_theoretically_guarantees_truth",
        "no_pooled_claim_without_cell_level_table_and_cluster_interval",
    }
    if not required_prohibitions <= prohibitions:
        raise ValueError("truth-reveal prohibitions changed")
    if run["name"] == "r081_prospective_truth_replication":
        truth_burgers = _require_mapping(
            truth["burgers"],
            name="truth.burgers",
            required=(
                "coarse_oracle_points",
                "fine_oracle_points",
                "integration_backend",
            ),
        )
        truth_rd = _require_mapping(
            truth["reaction_diffusion"],
            name="truth.reaction_diffusion",
            required=(
                "coarse_oracle_interior_points",
                "fine_oracle_interior_points",
                "linear_preconditioner",
                "linear_postcheck_roundoff_factor",
            ),
        )
        execution = _require_mapping(
            value.get("execution"),
            name="execution",
            required=(
                "workers",
                "workers_by_pde",
                "parallel_bootstrap_workers",
                "worker_thread_limit",
                "multiprocessing_start_method",
            ),
        )
        if (
            int(truth_burgers["coarse_oracle_points"]) != 768
            or int(truth_burgers["fine_oracle_points"]) != 1536
            or truth_burgers["integration_backend"]
            != "integrating_factor_rk4"
            or int(truth_rd["coarse_oracle_interior_points"]) != 511
            or int(truth_rd["fine_oracle_interior_points"]) != 767
            or truth_rd["linear_preconditioner"]
            != "pyamg_ruge_stuben_v1"
            or float(truth_rd["linear_postcheck_roundoff_factor"]) != 64.0
            or int(execution["workers"]) != 12
            or execution["workers_by_pde"]
            != {"burgers": 18, "reaction_diffusion": 12}
            or int(execution["parallel_bootstrap_workers"]) != 4
            or int(execution["worker_thread_limit"]) != 1
            or execution["multiprocessing_start_method"] != "spawn"
        ):
            raise ValueError("prospective truth execution contract changed")
        criteria = _require_mapping(
            value.get("confirmatory_criteria"),
            name="confirmatory_criteria",
            required=(
                "schema",
                "scenario",
                "primary_method",
                "reference_method",
                "primary",
                "secondary",
                "failure_policy",
            ),
        )
        primary = _require_mapping(
            criteria["primary"],
            name="confirmatory_criteria.primary",
            required=(
                "pooled_pairwise_ci_low_minimum",
                "pooled_top1_ci_low_minimum",
                "minimum_cell_pairwise_point",
                "minimum_cell_top1_point",
                "minimum_pooled_pairwise_advantage_over_raw",
                "minimum_pooled_top1_advantage_over_raw",
            ),
        )
        secondary = _require_mapping(
            criteria["secondary"],
            name="confirmatory_criteria.secondary",
            required=(
                "minimum_strict_pair_diagnostic_flips",
                "minimum_joint_truth_flip_fraction_given_diagnostic_flip",
            ),
        )
        expected_primary = {
            "pooled_pairwise_ci_low_minimum": 0.95,
            "pooled_top1_ci_low_minimum": 0.90,
            "minimum_cell_pairwise_point": 0.95,
            "minimum_cell_top1_point": 0.90,
            "minimum_pooled_pairwise_advantage_over_raw": 0.20,
            "minimum_pooled_top1_advantage_over_raw": 0.30,
        }
        if (
            criteria["schema"] != "prospective-truth-ranking-criteria-v1"
            or criteria["scenario"] != "checkpoint_reinference"
            or criteria["primary_method"] != "propagated_physics"
            or criteria["reference_method"] != "raw_residual"
            or criteria["failure_policy"] != "any_primary_failure_not_supported"
            or {key: float(primary[key]) for key in expected_primary}
            != expected_primary
            or int(secondary["minimum_strict_pair_diagnostic_flips"]) != 100
            or float(
                secondary[
                    "minimum_joint_truth_flip_fraction_given_diagnostic_flip"
                ]
            )
            != 0.90
        ):
            raise ValueError("prospective confirmatory criteria changed")


def _source_paths(protocol: Mapping[str, Any]) -> dict[str, Path]:
    sources = protocol["sources"]
    formal = Path(str(sources["formal_pretruth_directory"]))
    candidates = Path(str(sources["candidate_artifact_directory"]))
    exact = Path(str(sources["exact_gap_audit_directory"]))
    return {
        "formal": formal,
        "candidates": candidates,
        "exact": exact,
        "pretruth_artifact_manifest": formal
        / "pretruth"
        / "artifact_manifest.json",
        "input_manifest": formal / "input_manifest.json",
        "prediction_manifest": formal / "prediction_manifest.json",
        "pretruth_source_manifest": formal / "source_manifest.json",
        "candidate_artifact_manifest": candidates / "artifact_manifest.json",
        "exact_gap_artifact_manifest": exact / "artifact_manifest.json",
    }


def _verify_frozen_sources(protocol: Mapping[str, Any]) -> dict[str, Any]:
    paths = _source_paths(protocol)
    expected = protocol["sources"]["expected_files"]
    key_map = {
        "pretruth_artifact_manifest": "pretruth_artifact_manifest_sha256",
        "input_manifest": "input_manifest_sha256",
        "prediction_manifest": "prediction_manifest_sha256",
        "pretruth_source_manifest": "pretruth_source_manifest_sha256",
        "candidate_artifact_manifest": "candidate_artifact_manifest_sha256",
        "exact_gap_artifact_manifest": "exact_gap_artifact_manifest_sha256",
    }
    records = []
    for path_key, expected_key in key_map.items():
        path = paths[path_key]
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"frozen source missing/unsafe: {path}")
        actual = _file_sha256(path)
        if actual != str(expected[expected_key]):
            raise RuntimeError(f"frozen source digest mismatch: {path}")
        records.append(
            {"name": path_key, "path": str(path), "sha256": actual}
        )
    pipeline = _strict_json(paths["formal"] / "pipeline_result.json", label="R064 result")
    metadata = _strict_json(
        paths["formal"] / "pretruth" / "pretruth_diagnostic.json",
        label="R064 pretruth metadata",
    )
    if (
        pipeline.get("fresh_truth_materialized") is not False
        or pipeline.get("fresh_truth_accessed") is not False
        or metadata.get("fresh_truth_materialized") is not False
        or metadata.get("fresh_truth_accessed") is not False
        or metadata.get("truth_payload_keys_present") is not False
        or pipeline.get("protocol_canonical_sha256")
        != protocol["sources"]["expected_protocol_canonical_sha256"]
        or pipeline.get("candidate_library_aggregate_sha256")
        != protocol["sources"]["expected_candidate_library_aggregate_sha256"]
    ):
        raise RuntimeError("R064 pretruth boundary/provenance mismatch")
    return {
        "records": records,
        "aggregate_sha256": _canonical_sha256(records),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
    }


def _diagnostic_label(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _scores(q: FloatArray, candidates: FloatArray, weights: FloatArray) -> FloatArray:
    residual = candidates - q[None, :]
    return np.einsum("nd,d,nd->n", residual, weights, residual, optimize=True)


def _cell_parts(cell_id: str) -> tuple[str, str, str]:
    parts = tuple(cell_id.split(":"))
    if len(parts) != 3:
        raise ValueError(f"invalid cell id {cell_id!r}")
    return parts[0], parts[1], parts[2]


def _build_pretruth_decisions(
    protocol: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    formal = _source_paths(protocol)["formal"]
    diagnostic = protocol["tolerances"]["diagnostic_label"]
    absolute_floor = float(diagnostic["absolute_floor"])
    relative_factor = float(diagnostic["relative_factor"])
    pair_rows: list[dict[str, Any]] = []
    top1_rows: list[dict[str, Any]] = []
    fixed_count = 0
    reinference_count = 0
    for pde in EXPECTED_PDES:
        archive_path = formal / "pretruth" / f"{pde}_diagnostic_transitions.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            bundle_count = len(archive["scenario"])
            for index in range(bundle_count):
                scenario = str(archive["scenario"][index])
                if scenario not in EXPECTED_SCENARIOS:
                    raise RuntimeError(f"unexpected scenario {scenario!r}")
                q_h = np.asarray(archive["diagnostic_task_estimate_h"][index], dtype=np.float64)
                q_H = np.asarray(archive["diagnostic_task_estimate_H"][index], dtype=np.float64)
                candidates_h = np.asarray(archive["candidate_task_outputs_h"][index], dtype=np.float64)
                candidates_H = np.asarray(archive["candidate_task_outputs_H"][index], dtype=np.float64)
                weights = np.asarray(archive["quadrature_weights"][index], dtype=np.float64)
                candidate_ids = tuple(str(item) for item in archive["candidate_ids"][index])
                if candidates_h.shape[0] != 8 or len(candidate_ids) != 8:
                    raise RuntimeError("candidate count changed")
                cell_id = str(archive["cell_id"][index])
                _, architecture, ensemble = _cell_parts(cell_id)
                identity = {
                    "pde": pde,
                    "input_id": str(archive["input_id"][index]),
                    "input_stratum": str(archive["input_stratum"][index]),
                    "cell_id": cell_id,
                    "architecture": architecture,
                    "ensemble": ensemble,
                    "scenario": scenario,
                    "coarse_resolution": int(archive["coarse_grid"][index]),
                    "fine_resolution": int(archive["fine_grid"][index]),
                    "bundle_index": index,
                }
                score_h = _scores(q_h, candidates_h, weights)
                score_H = _scores(q_H, candidates_H, weights)
                d_q = q_H - q_h
                candidate_drift = candidates_H - candidates_h
                score_first = np.asarray(
                    [
                        score_h[candidate]
                        + 2.0
                        * np.sum(
                            weights
                            * (q_h - candidates_h[candidate])
                            * (d_q - candidate_drift[candidate])
                        )
                        for candidate in range(8)
                    ],
                    dtype=np.float64,
                )
                bundle_pairs: list[dict[str, Any]] = []
                for left in range(8):
                    for right in range(left + 1, 8):
                        gap_h = float(score_h[right] - score_h[left])
                        gap_H = float(score_H[right] - score_H[left])
                        label_tolerance = absolute_floor + relative_factor * max(
                            1.0,
                            abs(gap_h),
                            abs(gap_H),
                        )
                        geometry = compute_pair_geometry(
                            q_h=q_h,
                            q_H=q_H,
                            y_i_h=candidates_h[left],
                            y_i_H=candidates_H[left],
                            y_j_h=candidates_h[right],
                            y_j_H=candidates_H[right],
                            weights=weights,
                            label_tolerance=label_tolerance,
                        )
                        if (
                            bool(geometry["exact_sign_certified"])
                            and bool(geometry["exact_sign_certificate_error"])
                        ):
                            raise RuntimeError("exact diagnostic certificate failed")
                        row = {
                            **identity,
                            "pair_id": f"{candidate_ids[left]}__{candidate_ids[right]}",
                            "left_index": left,
                            "right_index": right,
                            "left_candidate": candidate_ids[left],
                            "right_candidate": candidate_ids[right],
                            "diagnostic_gap_h": gap_h,
                            "diagnostic_gap_H": gap_H,
                            "diagnostic_label_tolerance": label_tolerance,
                            "diagnostic_label_h": int(geometry["coarse_tolerance_label"]),
                            "diagnostic_label_H": int(geometry["fine_tolerance_label"]),
                            "diagnostic_strict_sign_h": int(geometry["coarse_strict_sign"]),
                            "diagnostic_strict_sign_H": int(geometry["fine_diagnostic_strict_sign"]),
                            "first_order_fine_gap": float(geometry["gap_H_first"]),
                            "first_order_fine_sign": int(geometry["first_order_strict_sign"]),
                            "exact_remainder": float(geometry["remainder_exact"]),
                            "exact_remainder_radius": float(geometry["remainder_exact_radius"]),
                            "numeric_tolerance": float(geometry["numeric_tolerance"]),
                            "chi": float(geometry["absolute_remainder_ratio"]),
                            "exact_sign_certified": bool(geometry["exact_sign_certified"]),
                            "exact_tolerance_certified": bool(geometry["exact_tolerance_certified"]),
                            "exact_tolerance_certified_label": geometry["exact_tolerance_certified_label"],
                            "margin_only_pair_selected": False,
                        }
                        pair_rows.append(row)
                        bundle_pairs.append(row)
                        if scenario == "fixed_candidate":
                            fixed_count += 1
                        else:
                            reinference_count += 1

                first_winner = int(np.argmin(score_first))
                coarse_winner = int(np.argmin(score_h))
                fine_winner = int(np.argmin(score_H))
                coarse_top1_tolerance = absolute_floor + relative_factor * max(
                    1.0,
                    float(np.max(np.abs(score_h))),
                )
                fine_top1_tolerance = absolute_floor + relative_factor * max(
                    1.0,
                    float(np.max(np.abs(score_H))),
                )
                coarse_winner_set = [
                    candidate
                    for candidate in range(8)
                    if float(score_h[candidate] - score_h[coarse_winner])
                    <= coarse_top1_tolerance
                ]
                fine_winner_set = [
                    candidate
                    for candidate in range(8)
                    if float(score_H[candidate] - score_H[fine_winner])
                    <= fine_top1_tolerance
                ]
                ordered = np.argsort(score_first, kind="stable")
                first_margin = float(score_first[ordered[1]] - score_first[ordered[0]])
                lookup = {
                    (int(row["left_index"]), int(row["right_index"])): row
                    for row in bundle_pairs
                }
                exact_top1 = True
                for competitor in range(8):
                    if competitor == first_winner:
                        continue
                    left = min(first_winner, competitor)
                    right = max(first_winner, competitor)
                    pair = lookup[(left, right)]
                    predicted = float(pair["first_order_fine_gap"])
                    favors = predicted > 0.0 if first_winner == left else predicted < 0.0
                    exact_top1 = exact_top1 and favors and bool(pair["exact_sign_certified"])
                if exact_top1 and first_winner != fine_winner:
                    raise RuntimeError("exact diagnostic top-1 certificate failed")
                top1_rows.append(
                    {
                        **identity,
                        "coarse_diagnostic_top1_index": coarse_winner,
                        "coarse_diagnostic_top1_candidate": candidate_ids[coarse_winner],
                        "coarse_diagnostic_top1_tolerance": coarse_top1_tolerance,
                        "coarse_diagnostic_top1_winner_indices_json": json.dumps(coarse_winner_set),
                        "first_order_top1_index": first_winner,
                        "first_order_top1_candidate": candidate_ids[first_winner],
                        "fine_diagnostic_top1_index": fine_winner,
                        "fine_diagnostic_top1_candidate": candidate_ids[fine_winner],
                        "fine_diagnostic_top1_tolerance": fine_top1_tolerance,
                        "fine_diagnostic_top1_winner_indices_json": json.dumps(fine_winner_set),
                        "first_order_top1_margin": first_margin,
                        "exact_top1_certified": exact_top1,
                        "margin_only_top1_selected": False,
                    }
                )
    expected_fixed = int(protocol["sources"]["expected_fixed_pairs"])
    expected_reinference = int(protocol["sources"]["expected_reinference_pairs"])
    if fixed_count != expected_fixed or reinference_count != expected_reinference:
        raise RuntimeError(
            f"pair population mismatch fixed={fixed_count}, reinference={reinference_count}"
        )

    pair_groups: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        pair_groups[
            (
                str(row["pde"]),
                str(row["cell_id"]),
                str(row["scenario"]),
                int(row["coarse_resolution"]),
                int(row["fine_resolution"]),
            )
        ].append(row)
    for rows in pair_groups.values():
        required = sum(bool(row["exact_sign_certified"]) for row in rows)
        ranked = sorted(
            rows,
            key=lambda row: (
                -abs(float(row["first_order_fine_gap"])),
                str(row["input_id"]),
                str(row["pair_id"]),
            ),
        )
        for row in ranked[:required]:
            row["margin_only_pair_selected"] = True

    top1_groups: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in top1_rows:
        top1_groups[
            (
                str(row["pde"]),
                str(row["cell_id"]),
                str(row["scenario"]),
                int(row["coarse_resolution"]),
                int(row["fine_resolution"]),
            )
        ].append(row)
    for rows in top1_groups.values():
        required = sum(bool(row["exact_top1_certified"]) for row in rows)
        ranked = sorted(
            rows,
            key=lambda row: (
                -float(row["first_order_top1_margin"]),
                str(row["input_id"]),
                str(row["first_order_top1_candidate"]),
            ),
        )
        for row in ranked[:required]:
            row["margin_only_top1_selected"] = True

    candidate_directory = _source_paths(protocol)["candidates"]
    id_rows: list[dict[str, Any]] = []
    for cell_dir in sorted((candidate_directory / "cells").iterdir()):
        manifest_path = cell_dir / "candidate_library_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = _strict_json(manifest_path, label="candidate manifest")
        cell_id = str(manifest["cell_id"])
        pde, architecture, ensemble = _cell_parts(cell_id)
        for index, candidate in enumerate(manifest["candidates"]):
            id_rows.append(
                {
                    "pde": pde,
                    "architecture": architecture,
                    "ensemble": ensemble,
                    "cell_id": cell_id,
                    "candidate_index": index,
                    "candidate_id": str(candidate["candidate_id"]),
                    "id_validation_relative_l2": float(candidate["id_validation"]["relative_l2"]),
                    "candidate_manifest_sha256": _file_sha256(manifest_path),
                }
            )
    if len(id_rows) != 64:
        raise RuntimeError(f"expected 64 frozen candidates, got {len(id_rows)}")
    return pair_rows, top1_rows, id_rows


def _artifact_records(directory: Path, names: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {
            "path": name,
            "bytes": (directory / name).stat().st_size,
            "sha256": _file_sha256(directory / name),
        }
        for name in names
    ]


def freeze_fresh_truth_reveal(
    *,
    repository_root: Path,
    protocol_path: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Write the final truth-free decision freeze on a clean commit."""

    root = repository_root.resolve(strict=True)
    if output_directory.exists():
        raise FileExistsError(output_directory)
    git = _require_clean_git(root)
    protocol_snapshot = protocol_path.read_bytes()
    protocol = load_fresh_truth_reveal_protocol(protocol_path)
    source_audit = _verify_frozen_sources(protocol)
    pair_rows, top1_rows, id_rows = _build_pretruth_decisions(protocol)
    if protocol_path.read_bytes() != protocol_snapshot:
        raise RuntimeError("truth-reveal protocol mutated during freeze")
    if _git_state(root) != git:
        raise RuntimeError("git state mutated during truth-reveal freeze")

    output_directory.mkdir(parents=True)
    _write_new_bytes(output_directory / "protocol_frozen.yaml", protocol_snapshot)
    _write_new_csv(output_directory / "decision_pairs.csv", pair_rows)
    _write_new_csv(output_directory / "decision_top1.csv", top1_rows)
    _write_new_csv(output_directory / "id_validation_scores.csv", id_rows)
    _write_new_json(output_directory / "source_audit.json", source_audit)
    freeze = {
        "schema": FREEZE_SCHEMA,
        "status": "PRETRUTH_FINAL_FROZEN",
        "created_at_utc": _utc_now(),
        "git": git,
        "protocol_path": str(protocol_path.resolve(strict=True)),
        "protocol_file_sha256": hashlib.sha256(protocol_snapshot).hexdigest(),
        "protocol_canonical_sha256": _canonical_sha256(protocol),
        "source_audit_sha256": _file_sha256(output_directory / "source_audit.json"),
        "decision_pair_count": len(pair_rows),
        "decision_top1_count": len(top1_rows),
        "id_score_count": len(id_rows),
        "fixed_pair_count": sum(str(row["scenario"]) == "fixed_candidate" for row in pair_rows),
        "reinference_pair_count": sum(str(row["scenario"]) == "checkpoint_reinference" for row in pair_rows),
        "exact_pair_certificate_count": sum(bool(row["exact_sign_certified"]) for row in pair_rows),
        "exact_top1_certificate_count": sum(bool(row["exact_top1_certified"]) for row in top1_rows),
        "margin_pair_count": sum(bool(row["margin_only_pair_selected"]) for row in pair_rows),
        "margin_top1_count": sum(bool(row["margin_only_top1_selected"]) for row in top1_rows),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "selector_metric_tolerance_certificate_locked": True,
        "next_action": "commit authorization binding this artifact manifest before reveal",
    }
    _write_new_json(output_directory / "freeze.json", freeze)
    payload_names = (
        "protocol_frozen.yaml",
        "decision_pairs.csv",
        "decision_top1.csv",
        "id_validation_scores.csv",
        "source_audit.json",
        "freeze.json",
    )
    records = _artifact_records(output_directory, payload_names)
    manifest = {
        "schema": FREEZE_MANIFEST_SCHEMA,
        "files": records,
        "aggregate_sha256": _canonical_sha256(records),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
    }
    _write_new_json(output_directory / "artifact_manifest.json", manifest)
    return {
        **freeze,
        "output_directory": str(output_directory.resolve(strict=True)),
        "artifact_manifest_sha256": _file_sha256(
            output_directory / "artifact_manifest.json"
        ),
    }


def _burgers_spec(value: Mapping[str, Any]) -> BurgersInputSpec:
    return BurgersInputSpec(
        sample_id=str(value["sample_id"]),
        split=str(value["split"]),
        viscosity=float(value["viscosity"]),
        initial_sine=tuple(float(item) for item in value["initial_sine"]),
        initial_cosine=tuple(float(item) for item in value["initial_cosine"]),
        forcing_sine=tuple(float(item) for item in value["forcing_sine"]),
        forcing_cosine=tuple(float(item) for item in value["forcing_cosine"]),
        forcing_temporal_modulation=float(value["forcing_temporal_modulation"]),
        forcing_temporal_cycles=int(value["forcing_temporal_cycles"]),
        forcing_temporal_phase=float(value["forcing_temporal_phase"]),
    )


def _reaction_spec(value: Mapping[str, Any]) -> ReactionDiffusionInputSpec:
    return ReactionDiffusionInputSpec(
        sample_id=str(value["sample_id"]),
        split=str(value["split"]),
        physical_length=float(value["physical_length"]),
        coefficient_floor=float(value["coefficient_floor"]),
        coefficient_log_baseline=float(value["coefficient_log_baseline"]),
        coefficient_modes=tuple(
            (int(item[0]), int(item[1])) for item in value["coefficient_modes"]
        ),
        coefficient_cosine=tuple(float(item) for item in value["coefficient_cosine"]),
        coefficient_sine=tuple(float(item) for item in value["coefficient_sine"]),
        forcing_modes=tuple(
            (int(item[0]), int(item[1])) for item in value["forcing_modes"]
        ),
        forcing_coefficients=tuple(float(item) for item in value["forcing_coefficients"]),
        reaction_linear=float(value["reaction_linear"]),
        reaction_cubic=float(value["reaction_cubic"]),
    )


def _load_frozen_specs(
    protocol: Mapping[str, Any],
) -> tuple[dict[str, tuple[Any, ...]], dict[str, tuple[str, ...]]]:
    manifest = _strict_json(
        _source_paths(protocol)["input_manifest"],
        label="frozen fresh input manifest",
    )
    if (
        manifest.get("fresh_truth_materialized") is not False
        or manifest.get("fresh_truth_accessed") is not False
    ):
        raise RuntimeError("input manifest crosses the pretruth boundary")
    burgers_records = tuple(manifest["pdes"]["burgers"])
    reaction_records = tuple(manifest["pdes"]["reaction_diffusion"])
    burgers = tuple(_burgers_spec(record["descriptor"]) for record in burgers_records)
    reaction = tuple(_reaction_spec(record["descriptor"]) for record in reaction_records)
    if len(burgers) != 240 or len(reaction) != 240:
        raise RuntimeError("fresh truth input count changed")
    for records, specs in ((burgers_records, burgers), (reaction_records, reaction)):
        if [str(record["sample_id"]) for record in records] != [
            spec.sample_id for spec in specs
        ]:
            raise RuntimeError("input descriptor order changed")
        for record, spec in zip(records, specs, strict=True):
            if _canonical_sha256(spec.to_dict()) != _canonical_sha256(
                record["descriptor"]
            ):
                raise RuntimeError("input descriptor reconstruction changed")
    return (
        {"burgers": burgers, "reaction_diffusion": reaction},
        {
            "burgers": tuple(str(record["input_stratum"]) for record in burgers_records),
            "reaction_diffusion": tuple(
                str(record["input_stratum"]) for record in reaction_records
            ),
        },
    )


def _initialize_worker(thread_limit: int) -> None:
    rendered = str(thread_limit)
    for name in THREAD_VARIABLES:
        os.environ[name] = rendered


@contextmanager
def _thread_environment(thread_limit: int) -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    _initialize_worker(thread_limit)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _burgers_truth_worker(
    arguments: tuple[BurgersInputSpec, Mapping[str, Any]],
) -> dict[str, Any]:
    spec, config = arguments
    time_grid = TimeGrid.from_physical(
        np.asarray(config["physical_times"], dtype=np.float64)
    )
    coarse_grid = PeriodicFourierGrid(
        num_points=int(config["coarse_oracle_points"]),
        physical_length=float(config["physical_length"]),
    )
    fine_grid = PeriodicFourierGrid(
        num_points=int(config["fine_oracle_points"]),
        physical_length=float(config["physical_length"]),
    )
    common_points = int(config["common_points"])

    def forcing_for_grid(grid: PeriodicFourierGrid) -> Any:
        """Cache the separable forcing's spatial Fourier profile per grid."""

        points = grid.physical_points
        modes = np.arange(1, spec.max_mode + 1, dtype=np.float64)[:, None]
        phases = modes * points[None, :]
        spatial = (
            np.asarray(spec.forcing_sine, dtype=np.float64) @ np.sin(phases)
            + np.asarray(spec.forcing_cosine, dtype=np.float64) @ np.cos(phases)
        )
        physical_final_time = float(time_grid.physical[-1])

        def evaluate(
            physical_time: float,
            spatial_points: FloatArray,
        ) -> FloatArray:
            if spatial_points.shape != points.shape:
                raise ValueError("forcing spatial grid changed during truth solve")
            envelope = 1.0 + spec.forcing_temporal_modulation * math.cos(
                2.0
                * math.pi
                * spec.forcing_temporal_cycles
                * float(physical_time)
                / physical_final_time
                + spec.forcing_temporal_phase
            )
            return envelope * spatial

        return evaluate

    coarse_forcing = forcing_for_grid(coarse_grid)
    fine_forcing = forcing_for_grid(fine_grid)
    integration_backend = str(config.get("integration_backend", "explicit_rk4"))
    if integration_backend == "explicit_rk4":
        solver = solve_burgers_truth
    elif integration_backend == "integrating_factor_rk4":
        solver = solve_burgers_truth_integrating_factor
    else:
        raise ValueError(f"unknown Burgers integration backend {integration_backend!r}")

    started = time.perf_counter()
    coarse = solver(
        spec.initial_state(coarse_grid.physical_points),
        viscosity=spec.viscosity,
        time_grid=time_grid,
        grid=coarse_grid,
        forcing=coarse_forcing,
        max_internal_physical_step=float(config["maximum_internal_step"]),
        cfl_safety=float(config["cfl_safety"]),
    )
    coarse_seconds = time.perf_counter() - started
    started = time.perf_counter()
    fine = solver(
        spec.initial_state(fine_grid.physical_points),
        viscosity=spec.viscosity,
        time_grid=time_grid,
        grid=fine_grid,
        forcing=fine_forcing,
        max_internal_physical_step=float(config["maximum_internal_step"]),
        cfl_safety=float(config["cfl_safety"]),
    )
    fine_seconds = time.perf_counter() - started
    if (
        coarse_grid.num_points % common_points != 0
        or fine_grid.num_points % common_points != 0
    ):
        raise RuntimeError("Burgers oracle grids are not aligned to common space")
    coarse_terminal = np.ascontiguousarray(
        coarse[-1, :: coarse_grid.num_points // common_points]
    )
    fine_terminal = np.ascontiguousarray(
        fine[-1, :: fine_grid.num_points // common_points]
    )
    if (
        coarse_terminal.shape != (common_points,)
        or fine_terminal.shape != (common_points,)
        or not np.all(np.isfinite(coarse_terminal))
        or not np.all(np.isfinite(fine_terminal))
    ):
        raise RuntimeError("Burgers truth projection is invalid")
    return {
        "sample_id": spec.sample_id,
        "coarse": coarse_terminal,
        "fine": fine_terminal,
        "coarse_seconds": coarse_seconds,
        "fine_seconds": fine_seconds,
        "coarse_residual_norm": None,
        "fine_residual_norm": None,
        "coarse_returned_float64_residual_norm": None,
        "fine_returned_float64_residual_norm": None,
        "coarse_maximum_state_rounding_abs": None,
        "fine_maximum_state_rounding_abs": None,
        "coarse_iterations": None,
        "fine_iterations": None,
        "coarse_linear_iterations": None,
        "fine_linear_iterations": None,
        "coarse_max_complete_relative_linear_residual": None,
        "fine_max_complete_relative_linear_residual": None,
        "coarse_allowed_complete_relative_linear_residual": None,
        "fine_allowed_complete_relative_linear_residual": None,
    }


def _reaction_truth_worker(
    arguments: tuple[ReactionDiffusionInputSpec, Mapping[str, Any]],
) -> dict[str, Any]:
    spec, config = arguments
    coarse_grid = DirichletGrid2D(
        interior_points=int(config["coarse_oracle_interior_points"]),
        physical_length=float(config["physical_length"]),
    )
    fine_grid = DirichletGrid2D(
        interior_points=int(config["fine_oracle_interior_points"]),
        physical_length=float(config["physical_length"]),
    )
    common_grid = DirichletGrid2D(
        interior_points=int(config["common_interior_points"]),
        physical_length=float(config["physical_length"]),
    )

    def solve(
        grid: DirichletGrid2D,
        *,
        initial_state: FloatArray | None = None,
        convergence_reference_state: FloatArray | None = None,
    ) -> tuple[Any, float]:
        coefficient = spec.coefficient(
            grid.physical_points,
            grid.physical_points,
        )
        forcing = spec.forcing(
            grid.physical_points,
            grid.physical_points,
        )
        started = time.perf_counter()
        result = solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=spec.reaction_linear,
            reaction_cubic=spec.reaction_cubic,
            grid=grid,
            initial_state=initial_state,
            convergence_reference_state=convergence_reference_state,
            nonlinear_relative_tolerance=float(config["nonlinear_relative_tolerance"]),
            nonlinear_absolute_tolerance=float(config["nonlinear_absolute_tolerance"]),
            maximum_newton_iterations=int(config["maximum_newton_iterations"]),
            linear_relative_tolerance=float(config["linear_relative_tolerance"]),
            maximum_linear_iterations=int(config["maximum_linear_iterations"]),
            linear_preconditioner=str(
                config.get("linear_preconditioner", "jacobi")
            ),
            linear_postcheck_roundoff_factor=(
                None
                if config.get("linear_postcheck_roundoff_factor") is None
                else float(config["linear_postcheck_roundoff_factor"])
            ),
        )
        return result, time.perf_counter() - started

    try:
        coarse, coarse_seconds = solve(coarse_grid)
        fine_initialization = str(config.get("fine_initialization", "zero"))
        if fine_initialization == "zero":
            fine, fine_seconds = solve(fine_grid)
        elif fine_initialization == "coarse_linear_prolongation":
            fine_initial = _linear_dirichlet_transfer(
                coarse.state,
                source_grid=coarse_grid,
                target_grid=fine_grid,
            )
            fine, fine_seconds = solve(
                fine_grid,
                initial_state=fine_initial,
                convergence_reference_state=np.zeros_like(fine_initial),
            )
        else:
            raise ValueError(
                f"unknown reaction-diffusion fine initialization {fine_initialization!r}"
            )
    except (
        ReactionDiffusionLinearSolveError,
        ReactionDiffusionNonlinearSolveError,
    ) as error:
        error.diagnostics.update(
            {
                "sample_id": spec.sample_id,
                "coarse_oracle_interior_points": coarse_grid.interior_points,
                "fine_oracle_interior_points": fine_grid.interior_points,
            }
        )
        # Preserve the solver exception type while making the failed sample
        # visible in parent-process terminals and console logs.
        error.args = (f"{error}; sample_id={spec.sample_id}",)
        raise
    coarse_common = _linear_dirichlet_transfer(
        coarse.state,
        source_grid=coarse_grid,
        target_grid=common_grid,
    )
    fine_common = _linear_dirichlet_transfer(
        fine.state,
        source_grid=fine_grid,
        target_grid=common_grid,
    )
    return {
        "sample_id": spec.sample_id,
        "coarse": coarse_common,
        "fine": fine_common,
        "coarse_seconds": coarse_seconds,
        "fine_seconds": fine_seconds,
        "coarse_residual_norm": float(coarse.residual_norm),
        "fine_residual_norm": float(fine.residual_norm),
        "coarse_returned_float64_residual_norm": float(
            coarse.returned_float64_residual_norm
        ),
        "fine_returned_float64_residual_norm": float(
            fine.returned_float64_residual_norm
        ),
        "coarse_maximum_state_rounding_abs": float(
            coarse.maximum_state_rounding_abs
        ),
        "fine_maximum_state_rounding_abs": float(
            fine.maximum_state_rounding_abs
        ),
        "coarse_iterations": int(coarse.newton_iterations),
        "fine_iterations": int(fine.newton_iterations),
        "coarse_linear_iterations": int(coarse.total_linear_iterations),
        "fine_linear_iterations": int(fine.total_linear_iterations),
        "coarse_max_complete_relative_linear_residual": max(
            (step.relative_linear_residual for step in coarse.iteration_trace),
            default=0.0,
        ),
        "fine_max_complete_relative_linear_residual": max(
            (step.relative_linear_residual for step in fine.iteration_trace),
            default=0.0,
        ),
        "coarse_allowed_complete_relative_linear_residual": max(
            (
                step.allowed_complete_relative_residual
                for step in coarse.iteration_trace
            ),
            default=0.0,
        ),
        "fine_allowed_complete_relative_linear_residual": max(
            (
                step.allowed_complete_relative_residual
                for step in fine.iteration_trace
            ),
            default=0.0,
        ),
    }


def _run_parallel_truth(
    *,
    pde: str,
    specs: Sequence[Any],
    config: Mapping[str, Any],
    workers: int,
    thread_limit: int,
    start_method: str,
) -> list[dict[str, Any]]:
    worker = _burgers_truth_worker if pde == "burgers" else _reaction_truth_worker
    arguments = [(spec, dict(config)) for spec in specs]
    results: list[dict[str, Any] | None] = [None] * len(arguments)
    if workers == 1:
        serial_results = [worker(argument) for argument in arguments]
        for result in serial_results:
            _validate_truth_worker_result_schema(result)
        return serial_results
    context = multiprocessing.get_context(start_method)

    def indexed_arguments() -> Iterator[tuple[int, str, Any, dict[str, Any]]]:
        for index, (spec, worker_config) in enumerate(arguments):
            yield index, pde, spec, worker_config

    parallel_started = time.perf_counter()
    with _thread_environment(thread_limit):
        # multiprocessing.Pool terminates sibling work immediately if a
        # worker raises.  ProcessPoolExecutor's context manager waits for all
        # already-running jobs during exception unwinding, which previously
        # hid an early solver failure behind minutes of unrelated work.
        with context.Pool(
            processes=min(workers, len(arguments)),
            initializer=_initialize_worker,
            initargs=(thread_limit,),
        ) as pool:
            completed = 0
            for index, result in pool.imap_unordered(
                _indexed_truth_worker,
                indexed_arguments(),
                chunksize=1,
            ):
                _validate_truth_worker_result_schema(result)
                results[index] = result
                completed += 1
                if completed == 1 or completed % 24 == 0 or completed == len(arguments):
                    elapsed = time.perf_counter() - parallel_started
                    print(
                        json.dumps(
                            {
                                "event": "truth_progress",
                                "pde": pde,
                                "completed": completed,
                                "total": len(arguments),
                                "elapsed_seconds": elapsed,
                                "samples_per_second": completed / max(
                                    elapsed,
                                    np.finfo(np.float64).tiny,
                                ),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    if any(result is None for result in results):
        raise RuntimeError(f"{pde} truth worker result is missing")
    return [result for result in results if result is not None]


TRUTH_WORKER_RESULT_FIELDS = (
    "sample_id",
    "coarse",
    "fine",
    "coarse_seconds",
    "fine_seconds",
    "coarse_residual_norm",
    "fine_residual_norm",
    "coarse_returned_float64_residual_norm",
    "fine_returned_float64_residual_norm",
    "coarse_maximum_state_rounding_abs",
    "fine_maximum_state_rounding_abs",
    "coarse_iterations",
    "fine_iterations",
    "coarse_linear_iterations",
    "fine_linear_iterations",
    "coarse_max_complete_relative_linear_residual",
    "fine_max_complete_relative_linear_residual",
    "coarse_allowed_complete_relative_linear_residual",
    "fine_allowed_complete_relative_linear_residual",
)


def _validate_truth_worker_result_schema(result: Mapping[str, Any]) -> None:
    if tuple(result) != TRUTH_WORKER_RESULT_FIELDS:
        raise RuntimeError(
            "truth worker result schema changed: "
            f"expected={TRUTH_WORKER_RESULT_FIELDS}, observed={tuple(result)}"
        )


def _indexed_truth_worker(
    arguments: tuple[int, str, Any, dict[str, Any]],
) -> tuple[int, dict[str, Any]]:
    """Dispatch one indexed truth task for ordered fail-fast collection."""

    index, pde, spec, config = arguments
    worker = _burgers_truth_worker if pde == "burgers" else _reaction_truth_worker
    return index, worker((spec, config))


def _truth_config(protocol: Mapping[str, Any], pde: str) -> dict[str, Any]:
    config = dict(protocol["truth"][pde])
    common = protocol["truth"]["common_space"]
    if pde == "burgers":
        config["common_points"] = int(common["burgers_points"])
    else:
        config["common_interior_points"] = int(
            common["reaction_diffusion_interior_points"]
        )
    return config


def _verify_independent_truth(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    if len(first) != len(second):
        raise RuntimeError("independent truth result counts differ")
    maximum = 0.0
    for left, right in zip(first, second, strict=True):
        if left["sample_id"] != right["sample_id"]:
            raise RuntimeError("independent truth sample order differs")
        for name in ("coarse", "fine"):
            lhs = np.asarray(left[name], dtype=np.float64)
            rhs = np.asarray(right[name], dtype=np.float64)
            if lhs.shape != rhs.shape:
                raise RuntimeError("independent truth array shapes differ")
            error = float(np.max(np.abs(lhs - rhs)))
            maximum = max(maximum, error)
            scale = max(1.0, float(np.max(np.abs(lhs))), float(np.max(np.abs(rhs))))
            if error > tolerance * scale:
                raise RuntimeError(
                    "independent truth recomputation mismatch: "
                    f"{left['sample_id']} {name} {error}"
                )
    return {
        "performed": True,
        "sample_count": len(first),
        "maximum_absolute_difference": maximum,
        "relative_scale_tolerance": tolerance,
        "passed": True,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _csv_bool(value: Any) -> bool:
    if value is True or value == "True" or value == "true" or value == "1":
        return True
    if value is False or value == "False" or value == "false" or value == "0":
        return False
    raise ValueError(f"invalid CSV boolean {value!r}")


def _count_diagnostic_sign_certificate_errors(
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Count strict-sign violations without mixing in tolerant tie labels."""

    return sum(
        (
            bool(row["exact_sign_certified"])
            if isinstance(row["exact_sign_certified"], (bool, np.bool_))
            else _csv_bool(row["exact_sign_certified"])
        )
        and int(row["first_order_label"])
        != int(row["fine_diagnostic_strict_sign"])
        for row in rows
    )


def _verify_frozen_diagnostic_certificates(
    freeze_directory: Path,
) -> dict[str, Any]:
    rows = _read_csv(freeze_directory / "decision_pairs.csv")
    certified = 0
    strict_errors = 0
    tolerant_tie_differences = 0
    for row in rows:
        if not _csv_bool(row["exact_sign_certified"]):
            continue
        certified += 1
        first_sign = int(np.sign(float(row["first_order_fine_gap"])))
        strict_sign = int(row["diagnostic_strict_sign_H"])
        tolerant_label = int(row["diagnostic_label_H"])
        strict_errors += first_sign != strict_sign
        tolerant_tie_differences += first_sign != tolerant_label
    if strict_errors:
        raise RuntimeError(
            "frozen exact certificate violated its strict diagnostic sign"
        )
    return {
        "performed_before_truth_solve": True,
        "decision_pair_count": len(rows),
        "exact_sign_certified_count": certified,
        "strict_sign_error_count": strict_errors,
        "strict_sign_vs_tolerant_label_difference_count": (
            tolerant_tie_differences
        ),
    }


def _verify_freeze_authorization(
    *,
    protocol: Mapping[str, Any],
    authorization_path: Path,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    authorization = _strict_json(authorization_path, label="truth reveal authorization")
    if (
        authorization.get("schema")
        not in (AUTHORIZATION_SCHEMA, AMENDED_AUTHORIZATION_SCHEMA)
        or authorization.get("authorized") is not True
        or authorization.get("selector_metric_tolerance_certificate_locked") is not True
    ):
        raise RuntimeError("truth reveal was not explicitly authorized")
    freeze_directory = Path(str(authorization["freeze_artifact_directory"]))
    manifest_path = freeze_directory / "artifact_manifest.json"
    if (
        not manifest_path.is_file()
        or _file_sha256(manifest_path)
        != str(authorization["freeze_artifact_manifest_sha256"])
    ):
        raise RuntimeError("authorized freeze artifact digest mismatch")
    manifest = _strict_json(manifest_path, label="truth freeze artifact manifest")
    if (
        manifest.get("schema") != FREEZE_MANIFEST_SCHEMA
        or manifest.get("fresh_truth_materialized") is not False
        or manifest.get("fresh_truth_accessed") is not False
    ):
        raise RuntimeError("authorized artifact is not a pretruth freeze")
    freeze = _strict_json(freeze_directory / "freeze.json", label="truth freeze")
    if (
        freeze.get("schema") != FREEZE_SCHEMA
        or freeze.get("status") != "PRETRUTH_FINAL_FROZEN"
        or freeze.get("selector_metric_tolerance_certificate_locked") is not True
        or freeze.get("protocol_canonical_sha256") != _canonical_sha256(protocol)
        or authorization.get("freeze_git_commit") != freeze["git"]["commit"]
        or authorization.get("protocol_canonical_sha256")
        != freeze["protocol_canonical_sha256"]
        or authorization.get("freeze_artifact_aggregate_sha256")
        != manifest["aggregate_sha256"]
    ):
        raise RuntimeError("truth freeze contract mismatch")
    return authorization, freeze_directory, freeze


def _load_execution_amendment(
    authorization: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    if authorization.get("schema") != AMENDED_AUTHORIZATION_SCHEMA:
        raise RuntimeError("authorization does not bind an execution amendment")
    path = Path(str(authorization["execution_amendment_path"]))
    if (
        not path.is_file()
        or path.is_symlink()
        or _file_sha256(path)
        != str(authorization["execution_amendment_sha256"])
    ):
        raise RuntimeError("execution amendment digest mismatch")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.load(stream, Loader=_UniqueKeyLoader)
    if not isinstance(value, dict):
        raise RuntimeError("execution amendment must be a YAML mapping")
    if value.get("schema") != EXECUTION_AMENDMENT_SCHEMA:
        raise RuntimeError("execution amendment scope changed")
    common_locked = (
        value.get("truth_metrics_emitted_before_amendment") is not False
        or value.get("selector_changed") is not False
        or value.get("metric_changed") is not False
        or value.get("tolerance_changed") is not False
        or value.get("certificate_changed") is not False
        or value.get("candidate_population_changed") is not False
        or value.get("pyamg_version") != "5.3.0"
    )
    if common_locked:
        raise RuntimeError("execution amendment scope changed")
    status = str(value.get("status"))
    if status == "POST_FAILURE_EXECUTION_ONLY":
        if (
            value.get("truth_discretization_changed") is not False
            or value.get("reaction_diffusion_linear_preconditioner")
            != "pyamg_smoothed_aggregation_v1"
        ):
            raise RuntimeError("execution amendment scope changed")
        failure_path = (
            Path(str(value["failed_reveal_artifact_directory"])) / "failure.json"
        )
        if (
            not failure_path.is_file()
            or _file_sha256(failure_path)
            != str(value["failed_reveal_failure_sha256"])
        ):
            raise RuntimeError("execution amendment incident evidence mismatch")
    elif status == "POST_ABORT_PERFORMANCE_EXECUTION_ONLY":
        expected_workers = {"burgers": 18, "reaction_diffusion": 12}
        if (
            value.get("success_manifest_emitted_before_amendment") is not False
            or value.get("truth_problem_changed") is not False
            or value.get("truth_spatial_discretization_changed") is not False
            or value.get("truth_time_integrator_changed") is not True
            or value.get("truth_discretization_changed")
            != "temporal_integrator_only"
            or value.get("linear_requested_tolerance_changed") is not False
            or value.get("linear_iteration_budget_changed") is not False
            or value.get("truth_ranking_metrics_computed_before_amendment")
            is not False
            or value.get("truth_oracle_values_accessed_for_backend_equivalence_only")
            is not True
            or value.get("burgers_integration_backend")
            != "integrating_factor_rk4"
            or value.get("reaction_diffusion_linear_preconditioner")
            != "pyamg_ruge_stuben_v1"
            or value.get("workers_by_pde") != expected_workers
            or int(value.get("parallel_bootstrap_workers", 0)) != 4
            or int(value.get("burgers_validation_input_count", 0)) != 240
            or int(value.get("burgers_validation_strict_pair_sign_changes", -1))
            != 0
            or int(
                value.get(
                    "reaction_diffusion_validation_strict_pair_sign_changes", -1
                )
            )
            != 0
        ):
            raise RuntimeError("performance amendment scope changed")
        evidence_files = (
            (
                Path(str(value["original_failed_reveal_artifact_directory"]))
                / "failure.json",
                str(value["original_failed_reveal_failure_sha256"]),
            ),
            (
                Path(str(value["aborted_reveal_artifact_directory"]))
                / "aborted_for_performance_profile.json",
                str(value["aborted_reveal_marker_sha256"]),
            ),
            (
                Path(str(value["burgers_full_population_validation_path"])),
                str(value["burgers_full_population_validation_sha256"]),
            ),
            (
                Path(str(value["reaction_diffusion_validation_path"])),
                str(value["reaction_diffusion_validation_sha256"]),
            ),
        )
        if any(
            not evidence_path.is_file()
            or evidence_path.is_symlink()
            or _file_sha256(evidence_path) != expected_sha256
            for evidence_path, expected_sha256 in evidence_files
        ):
            raise RuntimeError("performance amendment evidence mismatch")
    elif status == "POST_REFINEMENT_GATE_ORACLE_RESOLUTION":
        expected_workers = {"burgers": 18, "reaction_diffusion": 12}
        if (
            value.get("truth_metrics_emitted_before_amendment") is not False
            or value.get("truth_ranking_metrics_computed_before_amendment")
            is not True
            or value.get("truth_ranking_metric_files_emitted_before_amendment")
            is not False
            or value.get("fresh_truth_accessed_before_amendment") is not True
            or value.get("truth_problem_changed") is not False
            or value.get("truth_spatial_discretization_changed") is not True
            or value.get("truth_discretization_changed")
            != "reaction_diffusion_oracle_resolution_only"
            or value.get("reaction_diffusion_original_oracle_interior_points")
            != [255, 511]
            or value.get("reaction_diffusion_coarse_oracle_interior_points")
            != 511
            or value.get("reaction_diffusion_fine_oracle_interior_points")
            != 767
            or value.get("reaction_diffusion_linear_preconditioner")
            != "pyamg_ruge_stuben_v1"
            or value.get("burgers_integration_backend")
            != "integrating_factor_rk4"
            or value.get("workers_by_pde") != expected_workers
            or int(value.get("parallel_bootstrap_workers", 0)) != 4
            or value.get("candidate_loss_refinement_gate_changed") is not False
            or value.get("linear_requested_tolerance_changed") is not False
            or value.get("linear_iteration_budget_changed") is not False
            or value.get("linear_postcheck_roundoff_allowance_changed") is not True
            or float(value.get("linear_postcheck_roundoff_factor", 0.0)) != 64.0
        ):
            raise RuntimeError("refined-oracle amendment scope changed")
        failure_path = (
            Path(str(value["failed_reveal_artifact_directory"])) / "failure.json"
        )
        roundoff_failure_path = (
            Path(str(value["roundoff_failed_reveal_artifact_directory"]))
            / "failure.json"
        )
        certificate_failure_path = (
            Path(str(value["certificate_check_failed_reveal_artifact_directory"]))
            / "failure.json"
        )
        audit_path = Path(str(value["resolution_audit_summary_path"]))
        performance_amendment_path = Path(
            str(value["prior_performance_amendment_path"])
        )
        evidence_files = (
            (failure_path, str(value["failed_reveal_failure_sha256"])),
            (
                roundoff_failure_path,
                str(value["roundoff_failed_reveal_failure_sha256"]),
            ),
            (
                certificate_failure_path,
                str(value["certificate_check_failed_reveal_failure_sha256"]),
            ),
            (audit_path, str(value["resolution_audit_summary_sha256"])),
            (
                performance_amendment_path,
                str(value["prior_performance_amendment_sha256"]),
            ),
        )
        if any(
            not evidence_path.is_file()
            or evidence_path.is_symlink()
            or _file_sha256(evidence_path) != expected_sha256
            for evidence_path, expected_sha256 in evidence_files
        ):
            raise RuntimeError("refined-oracle amendment evidence mismatch")
        audit = _strict_json(audit_path, label="RD oracle-resolution audit")
        transitions = {
            (
                int(row["left_oracle_interior_points"]),
                int(row["right_oracle_interior_points"]),
            ): row
            for row in audit["candidate_loss_transitions"]
        }
        repaired = transitions.get((511, 767))
        if (
            audit.get("schema")
            != "rd-post-gate-oracle-resolution-audit-v1"
            or audit.get("status")
            != "POST_GATE_EXPLORATORY_ORACLE_ADEQUACY_AUDIT"
            or audit.get("truth_selector_metrics_emitted") is not False
            or audit.get("candidate_population_changed") is not False
            or audit.get("selector_changed") is not False
            or audit.get("metric_changed") is not False
            or audit.get("tolerance_changed") is not False
            or audit.get("independent_recomputation", {}).get("passed") is not True
            or repaired is None
            or repaired.get("passes_frozen_gate_on_audited_input") is not True
            or int(repaired.get("rows_exceeding_frozen_gate", -1)) != 0
            or float(
                repaired.get(
                    "maximum_absolute_candidate_loss_difference", math.inf
                )
            )
            > 1.0e-6
        ):
            raise RuntimeError("refined-oracle audit contract mismatch")
    else:
        raise RuntimeError("unsupported execution amendment status")
    return value, path


def _load_prediction_payloads(
    protocol: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    formal = _source_paths(protocol)["formal"]
    manifest = _strict_json(
        formal / "prediction_manifest.json",
        label="prediction manifest",
    )
    records = {str(row["cell_id"]): row for row in manifest["records"]}
    if len(records) != 8:
        raise RuntimeError("prediction manifest cell count changed")
    result: dict[str, dict[str, Any]] = {}
    for cell_id, record in sorted(records.items()):
        path = formal / "predictions" / str(record["path"])
        if _file_sha256(path) != str(record["sha256"]):
            raise RuntimeError(f"prediction digest mismatch: {cell_id}")
        with np.load(path, allow_pickle=False) as archive:
            payload = {name: np.asarray(archive[name]) for name in archive.files}
        if str(payload["cell_id"].item()) != cell_id:
            raise RuntimeError("prediction cell identity mismatch")
        result[cell_id] = payload
    return result


def _periodic_weights(count: int, physical_length: float) -> FloatArray:
    return np.full(count, physical_length / count, dtype=np.float64)


def _candidate_loss(
    candidate: FloatArray,
    truth: FloatArray,
    weights: FloatArray,
) -> float:
    residual = candidate - truth
    return float(np.sum(weights * residual * residual))


def _truth_label(gap: float, tolerance: float) -> int:
    return _diagnostic_label(gap, tolerance)


def _classification(diagnostic_flip: bool, truth_flip: bool) -> str:
    if not diagnostic_flip and not truth_flip:
        return "NO_FLIP"
    if diagnostic_flip and truth_flip:
        return "DIAGNOSTIC_AND_TRUTH_FLIP"
    if diagnostic_flip:
        return "DIAGNOSTIC_ONLY_FLIP"
    return "TRUTH_ONLY_FLIP"


def _interpretation(
    diagnostic_h: int,
    diagnostic_H: int,
    truth_h: int,
    truth_H: int,
) -> str:
    if diagnostic_h == diagnostic_H:
        return "NO_DIAGNOSTIC_FLIP"
    correct_h = diagnostic_h == truth_h
    correct_H = diagnostic_H == truth_H
    if correct_h and correct_H:
        return "TRACKS_TRUTH_AT_BOTH_ENDPOINTS"
    if not correct_h and correct_H:
        return "CORRECTIVE_FLIP"
    if correct_h and not correct_H:
        return "DEGRADING_FLIP"
    return "WRONG_AT_BOTH_ENDPOINTS"


def _score_label(gap: float, tolerance: float) -> int:
    return _diagnostic_label(gap, tolerance)


def _bootstrap_interval(
    records: Sequence[Mapping[str, Any]],
    *,
    numerator: str,
    denominator: str,
    replicates: int,
    seed: int,
    confidence: float,
) -> tuple[float | None, float | None, float | None]:
    result = _bootstrap_intervals(
        records,
        specifications=(("metric", numerator, denominator, seed),),
        replicates=replicates,
        confidence=confidence,
    )
    return result["metric"]


def _bootstrap_intervals(
    records: Sequence[Mapping[str, Any]],
    *,
    specifications: Sequence[tuple[str, str, str, int]],
    replicates: int,
    confidence: float,
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Bootstrap several metrics over one cluster table in a single pass."""

    by_cluster: dict[tuple[str, str], list[Any]] = {}
    for row in records:
        key = (str(row["pde"]), str(row["input_id"]))
        if key not in by_cluster:
            by_cluster[key] = [
                0.0 for _ in range(2 * len(specifications))
            ] + [str(row["input_stratum"])]
        target = by_cluster[key]
        for metric_index, (_, numerator, denominator, _) in enumerate(specifications):
            target[2 * metric_index] += float(row[numerator])
            target[2 * metric_index + 1] += float(row[denominator])

    cluster_values = list(by_cluster.values())
    numeric = np.asarray(
        [value[:-1] for value in cluster_values], dtype=np.float64
    )
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for cluster_index, ((pde, _), value) in enumerate(by_cluster.items()):
        strata[(pde, str(value[-1]))].append(cluster_index)

    output: dict[str, tuple[float | None, float | None, float | None]] = {}
    alpha = 0.5 * (1.0 - confidence)
    for metric_index, (metric, _, _, seed) in enumerate(specifications):
        numerator_values = numeric[:, 2 * metric_index]
        denominator_values = numeric[:, 2 * metric_index + 1]
        total_denominator = float(np.sum(denominator_values))
        if total_denominator <= 0.0:
            output[metric] = (None, None, None)
            continue
        point = float(np.sum(numerator_values)) / total_denominator
        rng = np.random.default_rng(seed)
        boot_numerator = np.zeros(replicates, dtype=np.float64)
        boot_denominator = np.zeros(replicates, dtype=np.float64)
        for cluster_indices in strata.values():
            selected = numeric[
                np.asarray(cluster_indices, dtype=np.int64),
                2 * metric_index : 2 * metric_index + 2,
            ]
            indices = rng.integers(
                0,
                selected.shape[0],
                size=(replicates, selected.shape[0]),
            )
            boot_numerator += np.sum(selected[indices, 0], axis=1)
            boot_denominator += np.sum(selected[indices, 1], axis=1)
        valid = boot_denominator > 0.0
        if int(np.count_nonzero(valid)) < int(0.95 * replicates):
            output[metric] = (point, None, None)
            continue
        distribution = boot_numerator[valid] / boot_denominator[valid]
        lower, upper = np.quantile(
            distribution,
            (alpha, 1.0 - alpha),
            method="linear",
        )
        output[metric] = (point, float(lower), float(upper))
    return output


def _materialize_candidate_truth_rows(
    *,
    protocol: Mapping[str, Any],
    specs: Mapping[str, Sequence[Any]],
    strata: Mapping[str, Sequence[str]],
    truth_results: Mapping[str, Sequence[Mapping[str, Any]]],
    predictions: Mapping[str, Mapping[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[str, str, str, str, int], float],
    dict[tuple[str, str, str], FloatArray],
    dict[str, tuple[str, ...]],
]:
    """Compute frozen truth losses and raw residual scores for all candidates."""

    loss_lookup: dict[tuple[str, str, str, str, int], float] = {}
    raw_scores: dict[tuple[str, str, str], FloatArray] = {}
    candidate_ids_by_cell: dict[str, tuple[str, ...]] = {}
    candidate_rows: list[dict[str, Any]] = []
    refinement_accumulator: dict[tuple[str, str], list[float]] = defaultdict(list)
    truth_maps = {
        pde: {
            str(row["sample_id"]): (
                np.asarray(row["coarse"], dtype=np.float64),
                np.asarray(row["fine"], dtype=np.float64),
            )
            for row in rows
        }
        for pde, rows in truth_results.items()
    }
    common_burgers = int(protocol["truth"]["common_space"]["burgers_points"])
    common_rd = int(
        protocol["truth"]["common_space"]["reaction_diffusion_interior_points"]
    )
    burgers_grid = PeriodicFourierGrid(
        num_points=common_burgers,
        physical_length=float(protocol["truth"]["burgers"]["physical_length"]),
    )
    time_grid = TimeGrid.from_physical(
        np.asarray(protocol["truth"]["burgers"]["physical_times"], dtype=np.float64)
    )
    rd_grid = DirichletGrid2D(
        interior_points=common_rd,
        physical_length=float(
            protocol["truth"]["reaction_diffusion"]["physical_length"]
        ),
    )
    burgers_weights = _periodic_weights(
        common_burgers,
        burgers_grid.physical_length,
    )
    rd_weights = rd_grid.quadrature_weights

    for cell_id, payload in sorted(predictions.items()):
        pde, architecture, ensemble = _cell_parts(cell_id)
        candidate_ids = tuple(str(item) for item in payload["candidate_ids"])
        if len(candidate_ids) != 8:
            raise RuntimeError("prediction candidate count changed")
        candidate_ids_by_cell[cell_id] = candidate_ids
        if pde == "burgers":
            native = np.asarray(payload["grid_48"], dtype=np.float64)
            fine_reinference = np.asarray(payload["grid_384"], dtype=np.float64)
            fixed_common = periodic_fourier_resample(native, common_burgers)
            scenario_values = {
                "fixed_candidate": (fixed_common, fixed_common),
                "checkpoint_reinference": (fixed_common, fine_reinference),
            }
            metric_weights = burgers_weights
        else:
            native = np.asarray(payload["grid_32"], dtype=np.float64)
            fine_reinference = np.asarray(payload["grid_128"], dtype=np.float64)
            fixed_common = _linear_dirichlet_transfer(
                native,
                source_grid=DirichletGrid2D(
                    interior_points=32,
                    physical_length=rd_grid.physical_length,
                ),
                target_grid=rd_grid,
            )
            scenario_values = {
                "fixed_candidate": (fixed_common, fixed_common),
                "checkpoint_reinference": (fixed_common, fine_reinference),
            }
            metric_weights = rd_weights
        expected_shape0 = len(specs[pde])
        if any(values[0].shape[0] != expected_shape0 for values in scenario_values.values()):
            raise RuntimeError("prediction input count changed")

        for input_index, spec in enumerate(specs[pde]):
            sample_id = str(spec.sample_id)
            truth_coarse, truth_fine = truth_maps[pde][sample_id]
            if pde == "burgers":
                initial = spec.initial_state(burgers_grid.physical_points)
                forcing = spec.forcing(
                    time_grid.physical,
                    burgers_grid.physical_points,
                    physical_final_time=float(time_grid.physical[-1]),
                )
                raw_for_scenario = {
                    scenario: full_residual_scores(
                        values[1][input_index],
                        initial_state=initial,
                        viscosity=float(spec.viscosity),
                        time_grid=time_grid,
                        grid=burgers_grid,
                        forcing=forcing,
                        include_initial_condition=True,
                    )
                    for scenario, values in scenario_values.items()
                }
            else:
                coefficient = spec.coefficient(
                    rd_grid.physical_points,
                    rd_grid.physical_points,
                )
                forcing = spec.forcing(
                    rd_grid.physical_points,
                    rd_grid.physical_points,
                )
                raw_for_scenario = {}
                for scenario, values in scenario_values.items():
                    raw_for_scenario[scenario] = reaction_diffusion_residual_scores(
                        values[1][input_index],
                        coefficient=coefficient,
                        forcing=forcing,
                        reaction_linear=float(spec.reaction_linear),
                        reaction_cubic=float(spec.reaction_cubic),
                        grid=rd_grid,
                    )

            for scenario, (values_h, values_H) in scenario_values.items():
                raw_scores[(cell_id, scenario, sample_id)] = np.asarray(
                    raw_for_scenario[scenario],
                    dtype=np.float64,
                )
                for endpoint, values in (("h", values_h), ("H", values_H)):
                    fields = values[input_index]
                    output_fields = fields[:, -1, :] if pde == "burgers" else fields
                    coarse_residuals = output_fields - truth_coarse[None, ...]
                    fine_residuals = output_fields - truth_fine[None, ...]
                    reduction_axes = tuple(range(1, output_fields.ndim))
                    coarse_losses = np.sum(
                        metric_weights[None, ...]
                        * coarse_residuals
                        * coarse_residuals,
                        axis=reduction_axes,
                    )
                    fine_losses = np.sum(
                        metric_weights[None, ...] * fine_residuals * fine_residuals,
                        axis=reduction_axes,
                    )
                    for candidate_index, candidate_id in enumerate(candidate_ids):
                        coarse_loss = float(coarse_losses[candidate_index])
                        fine_loss = float(fine_losses[candidate_index])
                        difference = abs(fine_loss - coarse_loss)
                        loss_lookup[
                            (cell_id, scenario, endpoint, sample_id, candidate_index)
                        ] = fine_loss
                        refinement_accumulator[(pde, sample_id)].append(difference)
                        candidate_rows.append(
                            {
                                "pde": pde,
                                "architecture": architecture,
                                "ensemble": ensemble,
                                "cell_id": cell_id,
                                "input_id": sample_id,
                                "input_stratum": str(strata[pde][input_index]),
                                "scenario": scenario,
                                "endpoint": endpoint,
                                "candidate_index": candidate_index,
                                "candidate_id": candidate_id,
                                "coarse_oracle_loss": coarse_loss,
                                "fine_oracle_loss": fine_loss,
                                "absolute_loss_refinement_difference": difference,
                                "raw_residual_score_H": float(
                                    raw_for_scenario[scenario][candidate_index]
                                ),
                            }
                        )
    refinement_rows = [
        {
            "pde": pde,
            "input_id": sample_id,
            "input_stratum": str(
                strata[pde][
                    next(
                        index
                        for index, spec in enumerate(specs[pde])
                        if spec.sample_id == sample_id
                    )
                ]
            ),
            "candidate_loss_comparisons": len(values),
            "maximum_absolute_candidate_loss_refinement_difference": max(values),
            "mean_absolute_candidate_loss_refinement_difference": float(np.mean(values)),
        }
        for (pde, sample_id), values in sorted(refinement_accumulator.items())
    ]
    expected_candidate_rows = sum(
        len(specs[_cell_parts(cell_id)[0]])
        * len(candidate_ids)
        * len(("fixed_candidate", "checkpoint_reinference"))
        * len(("h", "H"))
        for cell_id, candidate_ids in candidate_ids_by_cell.items()
    )
    expected_refinement_rows = sum(len(pde_specs) for pde_specs in specs.values())
    if (
        len(candidate_rows) != expected_candidate_rows
        or len(refinement_rows) != expected_refinement_rows
    ):
        raise RuntimeError(
            "truth loss table size changed: "
            f"{len(candidate_rows)}/{expected_candidate_rows}, "
            f"{len(refinement_rows)}/{expected_refinement_rows}"
        )
    return (
        candidate_rows,
        refinement_rows,
        loss_lookup,
        raw_scores,
        candidate_ids_by_cell,
    )


def _scope_labels(row: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return (
        ("pooled", "all"),
        ("pde", str(row["pde"])),
        ("architecture", str(row["architecture"])),
        ("cell", str(row["cell_id"])),
    )


def _update_cluster_aggregate(
    aggregate: dict[tuple[Any, ...], dict[str, Any]],
    *,
    row: Mapping[str, Any],
    method: str,
    scenario: str,
    values: Mapping[str, Any],
) -> None:
    normalized: list[tuple[str, str, float | list[float]]] = []
    for name, value in values.items():
        if name.endswith("_values"):
            normalized.append(
                (name, "values", [float(item) for item in value])
            )
        elif name.endswith("_max"):
            normalized.append((name, "max", float(value)))
        else:
            normalized.append((name, "sum", float(value)))
    for scope, group in _scope_labels(row):
        key = (
            scope,
            group,
            scenario,
            method,
            str(row["pde"]),
            str(row["input_id"]),
        )
        target = aggregate.get(key)
        if target is None:
            target = {
                "scope": scope,
                "group": group,
                "scenario": scenario,
                "method": method,
                "pde": str(row["pde"]),
                "input_id": str(row["input_id"]),
                "input_stratum": str(row["input_stratum"]),
            }
            for name, kind, value in normalized:
                target[name] = list(value) if kind == "values" else float(value)
            aggregate[key] = target
            continue
        for name, kind, value in normalized:
            if kind == "values":
                target[name].extend(value)
            elif kind == "max":
                target[name] = max(float(target[name]), float(value))
            else:
                target[name] = float(target[name]) + float(value)


def _stable_seed(base: int, *parts: str) -> int:
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()
    return (base + int(digest[:8], 16)) % (2**32)


def _summarize_pair_aggregate(
    aggregate: Mapping[tuple[Any, ...], Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in aggregate.values():
        groups[
            (
                str(row["scope"]),
                str(row["group"]),
                str(row["scenario"]),
                str(row["method"]),
            )
        ].append(row)
    bootstrap = protocol["bootstrap"]
    result: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        record: dict[str, Any] = {
            "scope": key[0],
            "group": key[1],
            "scenario": key[2],
            "method": key[3],
            "input_cluster_count": len(
                {(str(row["pde"]), str(row["input_id"])) for row in rows}
            ),
        }
        metric_fields = (
            ("pairwise_truth_accuracy", "primary_num", "primary_den"),
            ("strict_pairwise_concordance", "strict_num", "strict_den"),
            ("three_way_tolerant_accuracy", "threeway_num", "threeway_den"),
            ("coverage", "coverage_num", "coverage_den"),
        )
        intervals = _bootstrap_intervals(
            rows,
            specifications=tuple(
                (
                    metric,
                    numerator,
                    denominator,
                    _stable_seed(int(bootstrap["seed"]), *key, metric),
                )
                for metric, numerator, denominator in metric_fields
            ),
            replicates=int(bootstrap["replicates"]),
            confidence=float(bootstrap["confidence"]),
        )
        for metric, numerator, denominator in metric_fields:
            point, lower, upper = intervals[metric]
            record[metric] = point
            record[f"{metric}_ci_low"] = lower
            record[f"{metric}_ci_high"] = upper
            record[f"{metric}_numerator"] = sum(
                float(row[numerator]) for row in rows
            )
            record[f"{metric}_denominator"] = sum(
                float(row[denominator]) for row in rows
            )
        result.append(record)
    return result


def _summarize_top1_aggregate(
    aggregate: Mapping[tuple[Any, ...], Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in aggregate.values():
        groups[
            (
                str(row["scope"]),
                str(row["group"]),
                str(row["scenario"]),
                str(row["method"]),
            )
        ].append(row)
    bootstrap = protocol["bootstrap"]
    result: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        record: dict[str, Any] = {
            "scope": key[0],
            "group": key[1],
            "scenario": key[2],
            "method": key[3],
            "input_cluster_count": len(
                {(str(row["pde"]), str(row["input_id"])) for row in rows}
            ),
        }
        metric_fields = (
            ("top1_truth_accuracy", "top1_num", "selected_den"),
            ("exact_top1_accuracy", "exact_num", "selected_den"),
            ("mean_top1_regret", "regret_sum", "selected_den"),
            ("coverage", "coverage_num", "coverage_den"),
        )
        intervals = _bootstrap_intervals(
            rows,
            specifications=tuple(
                (
                    metric,
                    numerator,
                    denominator,
                    _stable_seed(int(bootstrap["seed"]), *key, metric),
                )
                for metric, numerator, denominator in metric_fields
            ),
            replicates=int(bootstrap["replicates"]),
            confidence=float(bootstrap["confidence"]),
        )
        for metric, numerator, denominator in metric_fields:
            point, lower, upper = intervals[metric]
            record[metric] = point
            record[f"{metric}_ci_low"] = lower
            record[f"{metric}_ci_high"] = upper
            record[f"{metric}_numerator"] = sum(
                float(row[numerator]) for row in rows
            )
            record[f"{metric}_denominator"] = sum(
                float(row[denominator]) for row in rows
            )
        selected_regrets = [
            float(value)
            for row in rows
            for value in row.get("regret_values", ())
        ]
        record["median_top1_regret"] = (
            float(np.median(selected_regrets)) if selected_regrets else None
        )
        record["p95_top1_regret"] = (
            float(np.quantile(selected_regrets, 0.95, method="linear"))
            if selected_regrets
            else None
        )
        record["maximum_top1_regret"] = (
            max(selected_regrets) if selected_regrets else None
        )
        result.append(record)
    return result


def _chi_bin(value: float, configured: Sequence[Any]) -> str:
    edges = [math.inf if str(item) == "inf" else float(item) for item in configured]
    if len(edges) < 2 or edges[0] != 0.0 or not math.isinf(edges[-1]):
        raise ValueError("chi bins must start at zero and end at infinity")
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if left <= value < right or (math.isinf(value) and math.isinf(right)):
            rendered_right = "inf" if math.isinf(right) else f"{right:g}"
            return f"[{left:g},{rendered_right})"
    raise RuntimeError(f"cannot bin chi value {value}")


def _build_truth_adjudication_tables(
    *,
    protocol: Mapping[str, Any],
    freeze_directory: Path,
    loss_lookup: Mapping[tuple[str, str, str, str, int], float],
    raw_scores: Mapping[tuple[str, str, str], FloatArray],
    candidate_ids_by_cell: Mapping[str, tuple[str, ...]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[Any, ...], dict[str, Any]],
    dict[tuple[Any, ...], dict[str, Any]],
]:
    pair_decisions = _read_csv(freeze_directory / "decision_pairs.csv")
    top1_decisions = _read_csv(freeze_directory / "decision_top1.csv")
    id_rows = _read_csv(freeze_directory / "id_validation_scores.csv")
    id_scores: dict[str, FloatArray] = {}
    for cell_id in sorted({row["cell_id"] for row in id_rows}):
        rows = sorted(
            (row for row in id_rows if row["cell_id"] == cell_id),
            key=lambda row: int(row["candidate_index"]),
        )
        ids = tuple(row["candidate_id"] for row in rows)
        if ids != candidate_ids_by_cell[cell_id]:
            raise RuntimeError("ID baseline candidate order changed")
        id_scores[cell_id] = np.asarray(
            [float(row["id_validation_relative_l2"]) for row in rows],
            dtype=np.float64,
        )

    truth_pair_tolerance = float(protocol["tolerances"]["truth_pair_tie"])
    selector_tolerance = float(
        protocol["tolerances"]["non_diagnostic_selector_score_tie"]
    )
    chi_bins = protocol["certificate_truth_audit"]["chi_bins"]
    pair_aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}
    top1_aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}
    truth_covariant_rows: list[dict[str, Any]] = []
    certificate_pair_rows: list[dict[str, Any]] = []

    for row in pair_decisions:
        cell_id = str(row["cell_id"])
        scenario = str(row["scenario"])
        input_id = str(row["input_id"])
        left = int(row["left_index"])
        right = int(row["right_index"])
        losses_h = (
            float(loss_lookup[(cell_id, scenario, "h", input_id, left)]),
            float(loss_lookup[(cell_id, scenario, "h", input_id, right)]),
        )
        losses_H = (
            float(loss_lookup[(cell_id, scenario, "H", input_id, left)]),
            float(loss_lookup[(cell_id, scenario, "H", input_id, right)]),
        )
        truth_gap_h = losses_h[1] - losses_h[0]
        truth_gap_H = losses_H[1] - losses_H[0]
        truth_label_h = _truth_label(truth_gap_h, truth_pair_tolerance)
        truth_label_H = _truth_label(truth_gap_H, truth_pair_tolerance)
        truth_strict_h = int(np.sign(truth_gap_h))
        truth_strict_H = int(np.sign(truth_gap_H))
        diagnostic_label_h = int(row["diagnostic_label_h"])
        diagnostic_label_H = int(row["diagnostic_label_H"])
        diagnostic_strict_h = int(row["diagnostic_strict_sign_h"])
        diagnostic_strict_H = int(row["diagnostic_strict_sign_H"])
        tolerant_diagnostic_flip = diagnostic_label_h != diagnostic_label_H
        tolerant_truth_flip = truth_label_h != truth_label_H
        strict_diagnostic_flip = diagnostic_strict_h != diagnostic_strict_H
        strict_truth_flip = truth_strict_h != truth_strict_H
        common = {
            "pde": str(row["pde"]),
            "architecture": str(row["architecture"]),
            "ensemble": str(row["ensemble"]),
            "cell_id": cell_id,
            "input_id": input_id,
            "input_stratum": str(row["input_stratum"]),
            "scenario": scenario,
            "coarse_resolution": int(row["coarse_resolution"]),
            "fine_resolution": int(row["fine_resolution"]),
            "pair_id": str(row["pair_id"]),
            "left_candidate": str(row["left_candidate"]),
            "right_candidate": str(row["right_candidate"]),
        }
        truth_covariant_rows.append(
            {
                **common,
                "diagnostic_gap_h": float(row["diagnostic_gap_h"]),
                "diagnostic_gap_H": float(row["diagnostic_gap_H"]),
                "truth_gap_h": truth_gap_h,
                "truth_gap_H": truth_gap_H,
                "diagnostic_pair_margin_h": abs(float(row["diagnostic_gap_h"])),
                "diagnostic_pair_margin_H": abs(float(row["diagnostic_gap_H"])),
                "truth_pair_margin_h": abs(truth_gap_h),
                "truth_pair_margin_H": abs(truth_gap_H),
                "diagnostic_label_h": diagnostic_label_h,
                "diagnostic_label_H": diagnostic_label_H,
                "truth_label_h": truth_label_h,
                "truth_label_H": truth_label_H,
                "diagnostic_correct_h": diagnostic_label_h == truth_label_h,
                "diagnostic_correct_H": diagnostic_label_H == truth_label_H,
                "diagnostic_flip": tolerant_diagnostic_flip,
                "truth_flip": tolerant_truth_flip,
                "classification": _classification(
                    tolerant_diagnostic_flip,
                    tolerant_truth_flip,
                ),
                "flip_interpretation": _interpretation(
                    diagnostic_label_h,
                    diagnostic_label_H,
                    truth_label_h,
                    truth_label_H,
                ),
                "strict_diagnostic_sign_h": diagnostic_strict_h,
                "strict_diagnostic_sign_H": diagnostic_strict_H,
                "strict_truth_sign_h": truth_strict_h,
                "strict_truth_sign_H": truth_strict_H,
                "strict_diagnostic_flip": strict_diagnostic_flip,
                "strict_truth_flip": strict_truth_flip,
                "strict_classification": _classification(
                    strict_diagnostic_flip,
                    strict_truth_flip,
                ),
                "strict_flip_interpretation": _interpretation(
                    diagnostic_strict_h,
                    diagnostic_strict_H,
                    truth_strict_h,
                    truth_strict_H,
                ),
                "exact_sign_certified": _csv_bool(row["exact_sign_certified"]),
                "margin_only_pair_selected": _csv_bool(
                    row["margin_only_pair_selected"]
                ),
                "chi": float(row["chi"]),
            }
        )

        raw = raw_scores[(cell_id, scenario, input_id)]
        raw_label = _score_label(float(raw[right] - raw[left]), selector_tolerance)
        ids = id_scores[cell_id]
        id_label = _score_label(float(ids[right] - ids[left]), selector_tolerance)
        exact_selected = _csv_bool(row["exact_sign_certified"])
        margin_selected = _csv_bool(row["margin_only_pair_selected"])
        first_label = int(np.sign(float(row["first_order_fine_gap"])))
        method_predictions: dict[str, tuple[bool, int | None]] = {
            "raw_residual": (True, raw_label),
            "propagated_physics": (True, diagnostic_label_H),
            "id_validation": (True, id_label),
            "exact_certificate": (exact_selected, first_label),
            "margin_only_coverage_matched": (margin_selected, first_label),
            "random_expectation": (True, None),
        }
        for method, (selected, prediction) in method_predictions.items():
            coverage_num = float(selected)
            primary_den = float(selected and truth_label_H != 0)
            strict_den = float(
                selected
                and truth_label_H != 0
                and (prediction is None or prediction != 0)
            )
            threeway_den = float(selected)
            if method == "random_expectation":
                primary_num = 0.5 * primary_den
                strict_num = 0.5 * strict_den
                threeway_num = 0.5 if truth_label_H != 0 else 0.0
            elif not selected or prediction is None:
                primary_num = strict_num = threeway_num = 0.0
            else:
                primary_num = (
                    0.5 if prediction == 0 else float(prediction == truth_label_H)
                ) * primary_den
                strict_num = float(prediction == truth_label_H) * strict_den
                threeway_num = float(prediction == truth_label_H)
            _update_cluster_aggregate(
                pair_aggregate,
                row=common,
                method=method,
                scenario=scenario,
                values={
                    "primary_num": primary_num,
                    "primary_den": primary_den,
                    "strict_num": strict_num,
                    "strict_den": strict_den,
                    "threeway_num": threeway_num,
                    "threeway_den": threeway_den,
                    "coverage_num": coverage_num,
                    "coverage_den": 1.0,
                },
            )
        exact_tolerance = str(row["exact_tolerance_certified_label"])
        exact_tolerance_selected = exact_tolerance != "ABSTAIN"
        certificate_pair_rows.append(
            {
                **common,
                "truth_label_H": truth_label_H,
                "fine_diagnostic_label": diagnostic_label_H,
                "fine_diagnostic_strict_sign": diagnostic_strict_H,
                "first_order_label": first_label,
                "exact_sign_certified": exact_selected,
                "exact_sign_truth_correct": exact_selected
                and first_label == truth_label_H,
                "exact_tolerance_certified": exact_tolerance_selected,
                "exact_tolerance_certified_label": exact_tolerance,
                "exact_tolerance_truth_correct": exact_tolerance_selected
                and int(exact_tolerance) == truth_label_H,
                "margin_only_selected": margin_selected,
                "margin_only_truth_correct": margin_selected
                and first_label == truth_label_H,
                "diagnostic_truth_correct": diagnostic_label_H == truth_label_H,
                "exact_remainder": float(row["exact_remainder"]),
                "exact_remainder_radius": float(row["exact_remainder_radius"]),
                "first_order_fine_gap": float(row["first_order_fine_gap"]),
                "chi": float(row["chi"]),
                "chi_bin": _chi_bin(float(row["chi"]), chi_bins),
            }
        )

    top1_covariant_rows: list[dict[str, Any]] = []
    certificate_top1_rows: list[dict[str, Any]] = []
    truth_top1_tolerance = float(protocol["tolerances"]["truth_top1_tie"])
    for row in top1_decisions:
        cell_id = str(row["cell_id"])
        scenario = str(row["scenario"])
        input_id = str(row["input_id"])
        candidate_ids = candidate_ids_by_cell[cell_id]
        losses_h = np.asarray(
            [
                loss_lookup[(cell_id, scenario, "h", input_id, candidate)]
                for candidate in range(8)
            ],
            dtype=np.float64,
        )
        losses_H = np.asarray(
            [
                loss_lookup[(cell_id, scenario, "H", input_id, candidate)]
                for candidate in range(8)
            ],
            dtype=np.float64,
        )
        truth_h = int(np.argmin(losses_h))
        truth_H = int(np.argmin(losses_H))
        truth_set_h = tuple(
            int(index)
            for index in np.flatnonzero(
                losses_h - losses_h[truth_h] <= truth_top1_tolerance
            )
        )
        truth_set_H = tuple(
            int(index)
            for index in np.flatnonzero(
                losses_H - losses_H[truth_H] <= truth_top1_tolerance
            )
        )
        diagnostic_h = int(row["coarse_diagnostic_top1_index"])
        diagnostic_H = int(row["fine_diagnostic_top1_index"])
        diagnostic_set_h = tuple(
            int(item)
            for item in json.loads(row["coarse_diagnostic_top1_winner_indices_json"])
        )
        diagnostic_set_H = tuple(
            int(item)
            for item in json.loads(row["fine_diagnostic_top1_winner_indices_json"])
        )
        common = {
            "pde": str(row["pde"]),
            "architecture": str(row["architecture"]),
            "ensemble": str(row["ensemble"]),
            "cell_id": cell_id,
            "input_id": input_id,
            "input_stratum": str(row["input_stratum"]),
            "scenario": scenario,
            "coarse_resolution": int(row["coarse_resolution"]),
            "fine_resolution": int(row["fine_resolution"]),
        }
        strict_diag_flip = diagnostic_h != diagnostic_H
        strict_truth_flip = truth_h != truth_H
        tolerant_diag_flip = set(diagnostic_set_h).isdisjoint(diagnostic_set_H)
        tolerant_truth_flip = set(truth_set_h).isdisjoint(truth_set_H)
        top1_covariant_rows.append(
            {
                **common,
                "diagnostic_top1_h": candidate_ids[diagnostic_h],
                "diagnostic_top1_H": candidate_ids[diagnostic_H],
                "truth_top1_h": candidate_ids[truth_h],
                "truth_top1_H": candidate_ids[truth_H],
                "diagnostic_winner_set_h_json": json.dumps(diagnostic_set_h),
                "diagnostic_winner_set_H_json": json.dumps(diagnostic_set_H),
                "truth_winner_set_h_json": json.dumps(truth_set_h),
                "truth_winner_set_H_json": json.dumps(truth_set_H),
                "strict_diagnostic_top1_flip": strict_diag_flip,
                "strict_truth_top1_flip": strict_truth_flip,
                "strict_classification": _classification(
                    strict_diag_flip,
                    strict_truth_flip,
                ),
                "tolerant_diagnostic_top1_flip": tolerant_diag_flip,
                "tolerant_truth_top1_flip": tolerant_truth_flip,
                "tolerant_classification": _classification(
                    tolerant_diag_flip,
                    tolerant_truth_flip,
                ),
                "diagnostic_truth_correct_h": diagnostic_h in truth_set_h,
                "diagnostic_truth_correct_H": diagnostic_H in truth_set_H,
                "exact_top1_certified": _csv_bool(row["exact_top1_certified"]),
                "margin_only_top1_selected": _csv_bool(
                    row["margin_only_top1_selected"]
                ),
            }
        )

        raw = raw_scores[(cell_id, scenario, input_id)]
        ids = id_scores[cell_id]
        first = int(row["first_order_top1_index"])
        exact_selected = _csv_bool(row["exact_top1_certified"])
        margin_selected = _csv_bool(row["margin_only_top1_selected"])
        method_selections: dict[str, tuple[bool, int | None]] = {
            "raw_residual": (True, int(np.argmin(raw))),
            "propagated_physics": (True, diagnostic_H),
            "id_validation": (True, int(np.argmin(ids))),
            "exact_certificate": (exact_selected, first),
            "margin_only_coverage_matched": (margin_selected, first),
            "random_expectation": (True, None),
        }
        optimum = float(losses_H[truth_H])
        for method, (selected, candidate) in method_selections.items():
            if method == "random_expectation":
                top1_num = len(truth_set_H) / 8.0
                exact_num = 1.0 / 8.0
                regret = float(np.mean(losses_H) - optimum)
            elif selected and candidate is not None:
                top1_num = float(candidate in truth_set_H)
                exact_num = float(candidate == truth_H)
                regret = float(losses_H[candidate] - optimum)
            else:
                top1_num = exact_num = regret = 0.0
            _update_cluster_aggregate(
                top1_aggregate,
                row=common,
                method=method,
                scenario=scenario,
                values={
                    "top1_num": top1_num if selected else 0.0,
                    "exact_num": exact_num if selected else 0.0,
                    "regret_sum": regret if selected else 0.0,
                    "regret_max": regret if selected else -math.inf,
                    "regret_values": [regret] if selected else [],
                    "selected_den": float(selected),
                    "coverage_num": float(selected),
                    "coverage_den": 1.0,
                },
            )
        certificate_top1_rows.append(
            {
                **common,
                "first_order_top1_candidate": candidate_ids[first],
                "fine_diagnostic_top1_candidate": candidate_ids[diagnostic_H],
                "truth_top1_candidate": candidate_ids[truth_H],
                "truth_winner_set_json": json.dumps(truth_set_H),
                "exact_top1_certified": exact_selected,
                "exact_top1_truth_correct": exact_selected and first in truth_set_H,
                "exact_top1_regret": float(losses_H[first] - optimum)
                if exact_selected
                else None,
                "margin_only_top1_selected": margin_selected,
                "margin_only_top1_truth_correct": margin_selected
                and first in truth_set_H,
                "margin_only_top1_regret": float(losses_H[first] - optimum)
                if margin_selected
                else None,
                "propagated_top1_truth_correct": diagnostic_H in truth_set_H,
                "propagated_top1_regret": float(losses_H[diagnostic_H] - optimum),
            }
        )
    return (
        truth_covariant_rows,
        top1_covariant_rows,
        certificate_pair_rows,
        certificate_top1_rows,
        pair_aggregate,
        top1_aggregate,
    )


def _summarize_truth_covariant_flips(
    rows: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}
    policies = (
        ("frozen_tolerance", "classification"),
        ("strict_sign", "strict_classification"),
    )
    classes = tuple(protocol["truth_covariant"]["classification_values"])
    for row in rows:
        for scope, group in _scope_labels(row):
            for policy, field in policies:
                observed = str(row[field])
                for classification in classes:
                    key = (
                        scope,
                        group,
                        str(row["scenario"]),
                        policy,
                        classification,
                        str(row["pde"]),
                        str(row["input_id"]),
                    )
                    target = aggregate.setdefault(
                        key,
                        {
                            "scope": scope,
                            "group": group,
                            "scenario": str(row["scenario"]),
                            "label_policy": policy,
                            "classification": classification,
                            "pde": str(row["pde"]),
                            "input_id": str(row["input_id"]),
                            "input_stratum": str(row["input_stratum"]),
                            "count": 0.0,
                            "total": 0.0,
                        },
                    )
                    target["count"] += float(observed == classification)
                    target["total"] += 1.0
    groups: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for value in aggregate.values():
        groups[
            (
                str(value["scope"]),
                str(value["group"]),
                str(value["scenario"]),
                str(value["label_policy"]),
                str(value["classification"]),
            )
        ].append(value)
    bootstrap = protocol["bootstrap"]
    output = []
    for key, values in sorted(groups.items()):
        point, lower, upper = _bootstrap_interval(
            values,
            numerator="count",
            denominator="total",
            replicates=int(bootstrap["replicates"]),
            seed=_stable_seed(int(bootstrap["seed"]), *key),
            confidence=float(bootstrap["confidence"]),
        )
        output.append(
            {
                "scope": key[0],
                "group": key[1],
                "scenario": key[2],
                "label_policy": key[3],
                "classification": key[4],
                "pair_count": int(sum(float(value["total"]) for value in values)),
                "classification_count": int(
                    sum(float(value["count"]) for value in values)
                ),
                "fraction": point,
                "fraction_ci_low": lower,
                "fraction_ci_high": upper,
                "input_cluster_count": len(values),
            }
        )
    return output


def _summarize_certificate_truth(
    rows: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        categories = (
            "exact_certified"
            if bool(row["exact_sign_certified"])
            else "exact_abstained",
            "margin_selected"
            if bool(row["margin_only_selected"])
            else "margin_not_selected",
            f"chi:{row['chi_bin']}",
        )
        truth_label = int(row["truth_label_H"])
        diagnostic_label = int(row["fine_diagnostic_label"])
        for category in categories:
            _update_cluster_aggregate(
                aggregate,
                row=row,
                method=category,
                scenario=str(row["scenario"]),
                values={
                    "primary_num": (
                        float(diagnostic_label == truth_label)
                        if truth_label != 0
                        else 0.0
                    ),
                    "primary_den": float(truth_label != 0),
                    "strict_num": float(
                        truth_label != 0
                        and diagnostic_label != 0
                        and diagnostic_label == truth_label
                    ),
                    "strict_den": float(
                        truth_label != 0 and diagnostic_label != 0
                    ),
                    "threeway_num": float(diagnostic_label == truth_label),
                    "threeway_den": 1.0,
                    "coverage_num": 1.0,
                    "coverage_den": 1.0,
                },
            )
    summaries = _summarize_pair_aggregate(aggregate, protocol=protocol)
    for row in summaries:
        row["subset"] = row.pop("method")
    return summaries


def _summarize_truth_outputs_parallel(
    *,
    pair_aggregate: Mapping[tuple[Any, ...], Mapping[str, Any]],
    top1_aggregate: Mapping[tuple[Any, ...], Mapping[str, Any]],
    truth_covariant_rows: Sequence[Mapping[str, Any]],
    certificate_pair_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Run four independent deterministic bootstrap summaries concurrently."""

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = (
            executor.submit(
                _summarize_pair_aggregate,
                pair_aggregate,
                protocol=protocol,
            ),
            executor.submit(
                _summarize_top1_aggregate,
                top1_aggregate,
                protocol=protocol,
            ),
            executor.submit(
                _summarize_truth_covariant_flips,
                truth_covariant_rows,
                protocol=protocol,
            ),
            executor.submit(
                _summarize_certificate_truth,
                certificate_pair_rows,
                protocol=protocol,
            ),
        )
        pair_metrics, top1_metrics, flip_summary, certificate_summary = (
            future.result() for future in futures
        )
    return pair_metrics, top1_metrics, flip_summary, certificate_summary


def _write_truth_npz(
    path: Path,
    *,
    results: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    if path.exists():
        raise FileExistsError(path)
    arrays: dict[str, NDArray[Any]] = {}
    for pde, rows in results.items():
        arrays[f"{pde}_input_id"] = np.asarray(
            [str(row["sample_id"]) for row in rows]
        )
        arrays[f"{pde}_coarse_common"] = np.stack(
            [np.asarray(row["coarse"], dtype=np.float64) for row in rows]
        )
        arrays[f"{pde}_fine_common"] = np.stack(
            [np.asarray(row["fine"], dtype=np.float64) for row in rows]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def _format_percent(value: Any) -> str:
    return "NA" if value is None else f"{100.0 * float(value):.2f}%"


def _evaluate_confirmatory_criteria(
    *,
    protocol: Mapping[str, Any],
    pair_metrics: Sequence[Mapping[str, Any]],
    top1_metrics: Sequence[Mapping[str, Any]],
    truth_covariant_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    criteria = protocol.get("confirmatory_criteria")
    if criteria is None:
        return None
    scenario = str(criteria["scenario"])
    primary_method = str(criteria["primary_method"])
    reference_method = str(criteria["reference_method"])

    def one(
        rows: Sequence[Mapping[str, Any]],
        *,
        scope: str,
        method: str,
    ) -> Mapping[str, Any]:
        selected = [
            row
            for row in rows
            if row["scope"] == scope
            and row["scenario"] == scenario
            and row["method"] == method
        ]
        if len(selected) != 1:
            raise RuntimeError(
                f"confirmatory metric row is not unique: {scope}/{method}"
            )
        return selected[0]

    pair_primary = one(
        pair_metrics,
        scope="pooled",
        method=primary_method,
    )
    pair_reference = one(
        pair_metrics,
        scope="pooled",
        method=reference_method,
    )
    top_primary = one(
        top1_metrics,
        scope="pooled",
        method=primary_method,
    )
    top_reference = one(
        top1_metrics,
        scope="pooled",
        method=reference_method,
    )
    cell_pairs = [
        row
        for row in pair_metrics
        if row["scope"] == "cell"
        and row["scenario"] == scenario
        and row["method"] == primary_method
    ]
    cell_top1 = [
        row
        for row in top1_metrics
        if row["scope"] == "cell"
        and row["scenario"] == scenario
        and row["method"] == primary_method
    ]
    if len(cell_pairs) != 8 or len(cell_top1) != 8:
        raise RuntimeError("confirmatory cell population changed")
    primary = criteria["primary"]
    observed = {
        "pooled_pairwise_ci_low": float(
            pair_primary["pairwise_truth_accuracy_ci_low"]
        ),
        "pooled_top1_ci_low": float(top_primary["top1_truth_accuracy_ci_low"]),
        "minimum_cell_pairwise_point": min(
            float(row["pairwise_truth_accuracy"]) for row in cell_pairs
        ),
        "minimum_cell_top1_point": min(
            float(row["top1_truth_accuracy"]) for row in cell_top1
        ),
        "pooled_pairwise_advantage_over_raw": float(
            pair_primary["pairwise_truth_accuracy"]
        )
        - float(pair_reference["pairwise_truth_accuracy"]),
        "pooled_top1_advantage_over_raw": float(
            top_primary["top1_truth_accuracy"]
        )
        - float(top_reference["top1_truth_accuracy"]),
    }
    threshold_map = {
        "pooled_pairwise_ci_low": "pooled_pairwise_ci_low_minimum",
        "pooled_top1_ci_low": "pooled_top1_ci_low_minimum",
        "minimum_cell_pairwise_point": "minimum_cell_pairwise_point",
        "minimum_cell_top1_point": "minimum_cell_top1_point",
        "pooled_pairwise_advantage_over_raw": (
            "minimum_pooled_pairwise_advantage_over_raw"
        ),
        "pooled_top1_advantage_over_raw": (
            "minimum_pooled_top1_advantage_over_raw"
        ),
    }
    primary_checks = {
        name: {
            "observed": value,
            "minimum": float(primary[threshold_map[name]]),
            "passed": value >= float(primary[threshold_map[name]]),
        }
        for name, value in observed.items()
    }
    strict_rows = [
        row
        for row in truth_covariant_rows
        if row["scenario"] == scenario
    ]
    diagnostic_flips = sum(bool(row["strict_diagnostic_flip"]) for row in strict_rows)
    joint_flips = sum(
        row["strict_classification"] == "DIAGNOSTIC_AND_TRUTH_FLIP"
        for row in strict_rows
    )
    joint_fraction = (
        float(joint_flips / diagnostic_flips) if diagnostic_flips else None
    )
    secondary = criteria["secondary"]
    secondary_checks = {
        "strict_pair_diagnostic_flip_support": {
            "observed": diagnostic_flips,
            "minimum": int(secondary["minimum_strict_pair_diagnostic_flips"]),
            "passed": diagnostic_flips
            >= int(secondary["minimum_strict_pair_diagnostic_flips"]),
        },
        "joint_truth_flip_fraction_given_diagnostic_flip": {
            "observed": joint_fraction,
            "minimum": float(
                secondary[
                    "minimum_joint_truth_flip_fraction_given_diagnostic_flip"
                ]
            ),
            "passed": joint_fraction is not None
            and joint_fraction
            >= float(
                secondary[
                    "minimum_joint_truth_flip_fraction_given_diagnostic_flip"
                ]
            ),
        },
    }
    supported = all(check["passed"] for check in primary_checks.values())
    return {
        "schema": str(criteria["schema"]),
        "status": "SUPPORTED" if supported else "NOT_SUPPORTED",
        "primary_checks": primary_checks,
        "secondary_checks": secondary_checks,
        "secondary_checks_affect_primary_verdict": False,
    }


def _render_truth_report(
    *,
    summary: Mapping[str, Any],
    pair_metrics: Sequence[Mapping[str, Any]],
    top1_metrics: Sequence[Mapping[str, Any]],
) -> str:
    post_gate_refined_oracle = bool(summary.get("post_gate_refined_oracle"))
    lines = [
        (
            "# Post-gate refined-oracle truth adjudication"
            if post_gate_refined_oracle
            else "# Fresh hidden-truth reveal"
        ),
        "",
        f"> Status: **{summary['status']}**  ",
        f"> Reveal commit: `{summary['git_commit']}`  ",
        "> The exact certificate guarantees diagnostic-sign stability only;",
        "> every diagnostic--truth result below is empirical.",
        "",
        "## Integrity gates",
        "",
        f"- Truth inputs: `{summary['truth_input_count']}`; silently dropped: `0`.",
        f"- Maximum candidate-loss refinement difference: `{summary['maximum_candidate_loss_refinement_difference']:.6e}` (frozen gate `1e-6`).",
        f"- Independent recomputation maximum absolute difference: `{summary['independent_recomputation_max_abs']:.6e}`.",
        "- Maximum RD complete relative linear residual: "
        f"`{summary['maximum_reaction_diffusion_complete_relative_linear_residual']:.6e}` "
        "(allowance "
        f"`{summary['reaction_diffusion_complete_residual_allowance']:.6e}`).",
        f"- Frozen decision-pair count: `{summary['decision_pair_count']}`.",
        "",
        "## Pooled selector results",
        "",
        "| Scenario | Method | Pairwise truth accuracy | Pair coverage | Top-1 truth accuracy | Top-1 coverage | Mean regret | Median regret | P95 regret | Max regret |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if post_gate_refined_oracle:
        lines[6:6] = [
            "> This is not a blind prospective reveal: the original 255→511",
            "> oracle pair failed closed, and the RD oracle was subsequently",
            "> refined to 511→767 under the unchanged 1e-6 gate.",
        ]
    pair_lookup = {
        (str(row["scenario"]), str(row["method"])): row
        for row in pair_metrics
        if row["scope"] == "pooled"
    }
    top_lookup = {
        (str(row["scenario"]), str(row["method"])): row
        for row in top1_metrics
        if row["scope"] == "pooled"
    }
    for key in sorted(set(pair_lookup) & set(top_lookup)):
        pair = pair_lookup[key]
        top = top_lookup[key]
        lines.append(
            "| "
            + " | ".join(
                (
                    key[0],
                    key[1],
                    _format_percent(pair["pairwise_truth_accuracy"]),
                    _format_percent(pair["coverage"]),
                    _format_percent(top["top1_truth_accuracy"]),
                    _format_percent(top["coverage"]),
                    "NA"
                    if top["mean_top1_regret"] is None
                    else f"{float(top['mean_top1_regret']):.6e}",
                    "NA"
                    if top["median_top1_regret"] is None
                    else f"{float(top['median_top1_regret']):.6e}",
                    "NA"
                    if top["p95_top1_regret"] is None
                    else f"{float(top['p95_top1_regret']):.6e}",
                    "NA"
                    if top["maximum_top1_regret"] is None
                    else f"{float(top['maximum_top1_regret']):.6e}",
                )
            )
            + " |"
        )
    confirmatory = summary.get("confirmatory_adjudication")
    if confirmatory is not None:
        lines.extend(
            (
                "",
                "## Prospective confirmatory adjudication",
                "",
                f"Primary verdict: **{confirmatory['status']}**.",
                "",
                "| Primary gate | Observed | Frozen minimum | Passed |",
                "|---|---:|---:|:---:|",
            )
        )
        for name, check in confirmatory["primary_checks"].items():
            lines.append(
                f"| {name} | {float(check['observed']):.6f} | "
                f"{float(check['minimum']):.6f} | {bool(check['passed'])} |"
            )
    lines.extend(
        (
            "",
            "## Interpretation boundary",
            "",
            "- `exact_certificate` and `margin_only_coverage_matched` use identical frozen coverage within each cell/scenario/transition.",
            "- Certified diagnostic-sign errors are checked deterministically; truth concordance is not a theorem.",
            "- Cell-level tables and input-cluster bootstrap intervals are in the CSV artifacts and must accompany any pooled claim.",
            "- Negative cells and abstention are retained without candidate replacement or post-reveal tuning.",
            "",
        )
    )
    return "\n".join(lines)


def run_fresh_truth_reveal(
    *,
    repository_root: Path,
    protocol_path: Path,
    authorization_path: Path,
    output_directory: Path,
    authorize_hidden_truth: bool,
) -> dict[str, Any]:
    """Execute the authorized reveal and frozen end-to-end adjudication."""

    if not authorize_hidden_truth:
        raise PermissionError("fresh hidden-truth reveal requires explicit authorization")
    if output_directory.exists():
        raise FileExistsError(output_directory)
    output_directory.mkdir(parents=True)
    started = time.perf_counter()
    try:
        root = repository_root.resolve(strict=True)
        git = _require_clean_git(root)
        authorization_relative = (
            authorization_path.resolve(strict=True).relative_to(root)
        )
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(authorization_relative)],
            cwd=root,
            text=True,
            capture_output=True,
        )
        if tracked.returncode != 0:
            raise RuntimeError("truth authorization must be committed to git")
        protocol_snapshot = protocol_path.read_bytes()
        protocol = load_fresh_truth_reveal_protocol(protocol_path)
        source_audit = _verify_frozen_sources(protocol)
        authorization, freeze_directory, freeze = _verify_freeze_authorization(
            protocol=protocol,
            authorization_path=authorization_path,
        )
        freeze_commit = str(freeze["git"]["commit"])
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", freeze_commit, git["commit"]],
            cwd=root,
            text=True,
            capture_output=True,
        )
        if ancestor.returncode != 0:
            raise RuntimeError("authorized freeze commit is not an ancestor of reveal")
        execution_amendment: dict[str, Any] | None = None
        execution_amendment_path: Path | None = None
        if authorization["schema"] == AUTHORIZATION_SCHEMA:
            changed_since_freeze = subprocess.run(
                [
                    "git",
                    "diff",
                    "--name-only",
                    f"{freeze_commit}..{git['commit']}",
                ],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.splitlines()
            if changed_since_freeze != [str(authorization_relative)]:
                raise RuntimeError(
                    "post-freeze commit changed files other than the reveal "
                    "authorization: " + repr(changed_since_freeze)
                )
        else:
            execution_amendment, execution_amendment_path = (
                _load_execution_amendment(authorization)
            )
            implementation_commit = str(
                authorization["execution_amendment_git_commit"]
            )
            implementation_is_ancestor = subprocess.run(
                [
                    "git",
                    "merge-base",
                    "--is-ancestor",
                    implementation_commit,
                    git["commit"],
                ],
                cwd=root,
                text=True,
                capture_output=True,
            )
            if implementation_is_ancestor.returncode != 0:
                raise RuntimeError(
                    "execution amendment commit is not an ancestor of reveal"
                )
            implementation_changes = subprocess.run(
                [
                    "git",
                    "diff",
                    "--name-only",
                    f"{freeze_commit}..{implementation_commit}",
                ],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.splitlines()
            expected_changes = sorted(
                str(item)
                for item in execution_amendment[
                    "allowed_implementation_changes_since_freeze"
                ]
            )
            if implementation_changes != expected_changes:
                raise RuntimeError(
                    "execution amendment changed unapproved files: "
                    + repr(implementation_changes)
                )
            post_implementation_changes = subprocess.run(
                [
                    "git",
                    "diff",
                    "--name-only",
                    f"{implementation_commit}..{git['commit']}",
                ],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.splitlines()
            if post_implementation_changes != [str(authorization_relative)]:
                raise RuntimeError(
                    "post-amendment commit changed files other than its "
                    "authorization: " + repr(post_implementation_changes)
                )
        if (
            hashlib.sha256(protocol_snapshot).hexdigest()
            != str(freeze["protocol_file_sha256"])
            or protocol_snapshot
            != (freeze_directory / "protocol_frozen.yaml").read_bytes()
        ):
            raise RuntimeError("authorized protocol bytes changed after freeze")
        expected_decisions = int(freeze["decision_pair_count"])
        if expected_decisions != 188_160:
            raise RuntimeError("authorized decision population changed")
        frozen_diagnostic_certificate_audit = (
            _verify_frozen_diagnostic_certificates(freeze_directory)
        )

        specs, strata = _load_frozen_specs(protocol)
        execution = protocol["execution"]
        default_workers = int(
            execution["workers"]
            if execution_amendment is None
            else execution_amendment["workers"]
        )
        thread_limit = int(execution["worker_thread_limit"])
        start_method = str(execution["multiprocessing_start_method"])
        truth_results: dict[str, list[dict[str, Any]]] = {}
        independent_records: dict[str, dict[str, Any]] = {}
        solver_rows: list[dict[str, Any]] = []
        for pde in EXPECTED_PDES:
            config = _truth_config(protocol, pde)
            pde_workers = int(
                execution.get("workers_by_pde", {}).get(
                    pde,
                    default_workers,
                )
            )
            if execution_amendment is not None:
                pde_workers = int(
                    execution_amendment.get("workers_by_pde", {}).get(
                        pde,
                        default_workers,
                    )
                )
                if pde == "reaction_diffusion":
                    config["linear_preconditioner"] = execution_amendment[
                        "reaction_diffusion_linear_preconditioner"
                    ]
                    if (
                        execution_amendment["status"]
                        == "POST_REFINEMENT_GATE_ORACLE_RESOLUTION"
                    ):
                        config["coarse_oracle_interior_points"] = int(
                            execution_amendment[
                                "reaction_diffusion_coarse_oracle_interior_points"
                            ]
                        )
                        config["fine_oracle_interior_points"] = int(
                            execution_amendment[
                                "reaction_diffusion_fine_oracle_interior_points"
                            ]
                        )
                        config["linear_postcheck_roundoff_factor"] = float(
                            execution_amendment[
                                "linear_postcheck_roundoff_factor"
                            ]
                        )
                elif pde == "burgers":
                    config["integration_backend"] = execution_amendment.get(
                        "burgers_integration_backend",
                        "explicit_rk4",
                    )
            first = _run_parallel_truth(
                pde=pde,
                specs=specs[pde],
                config=config,
                workers=pde_workers,
                thread_limit=thread_limit,
                start_method=start_method,
            )
            second = _run_parallel_truth(
                pde=pde,
                specs=specs[pde],
                config=config,
                workers=pde_workers,
                thread_limit=thread_limit,
                start_method=start_method,
            )
            independent_records[pde] = _verify_independent_truth(
                first,
                second,
                tolerance=float(
                    protocol["truth"]["independent_recomputation_max_abs"]
                ),
            )
            truth_results[pde] = first
            for input_index, row in enumerate(first):
                solver_rows.append(
                    {
                        "pde": pde,
                        "input_id": str(row["sample_id"]),
                        "input_stratum": str(strata[pde][input_index]),
                        "coarse_seconds": float(row["coarse_seconds"]),
                        "fine_seconds": float(row["fine_seconds"]),
                        "coarse_residual_norm": row.get("coarse_residual_norm"),
                        "fine_residual_norm": row.get("fine_residual_norm"),
                        "coarse_iterations": row.get("coarse_iterations"),
                        "fine_iterations": row.get("fine_iterations"),
                        "coarse_linear_iterations": row.get("coarse_linear_iterations"),
                        "fine_linear_iterations": row.get("fine_linear_iterations"),
                        "coarse_max_complete_relative_linear_residual": row.get(
                            "coarse_max_complete_relative_linear_residual"
                        ),
                        "fine_max_complete_relative_linear_residual": row.get(
                            "fine_max_complete_relative_linear_residual"
                        ),
                        "coarse_allowed_complete_relative_linear_residual": row.get(
                            "coarse_allowed_complete_relative_linear_residual"
                        ),
                        "fine_allowed_complete_relative_linear_residual": row.get(
                            "fine_allowed_complete_relative_linear_residual"
                        ),
                    }
                )

        predictions = _load_prediction_payloads(protocol)
        (
            candidate_rows,
            refinement_rows,
            loss_lookup,
            raw_scores,
            candidate_ids_by_cell,
        ) = _materialize_candidate_truth_rows(
            protocol=protocol,
            specs=specs,
            strata=strata,
            truth_results=truth_results,
            predictions=predictions,
        )
        maximum_refinement = max(
            float(row["maximum_absolute_candidate_loss_refinement_difference"])
            for row in refinement_rows
        )
        frozen_gate = float(
            protocol["truth"]["maximum_candidate_loss_refinement_difference"]
        )
        if maximum_refinement > frozen_gate:
            failure = {
                "schema": "fresh-hidden-truth-reveal-failure-v1",
                "status": "FAILED_TRUTH_REFINEMENT_GATE",
                "failed_at_utc": _utc_now(),
                "git_commit": git["commit"],
                "maximum_candidate_loss_refinement_difference": maximum_refinement,
                "frozen_gate": frozen_gate,
                "fresh_truth_accessed": True,
                "fresh_truth_materialized": False,
                "metric_rows_emitted": False,
                "execution_amendment_status": (
                    None
                    if execution_amendment is None
                    else execution_amendment["status"]
                ),
                "effective_reaction_diffusion_oracle_interior_points": [
                    int(
                        _truth_config(protocol, "reaction_diffusion")[
                            "coarse_oracle_interior_points"
                        ]
                        if execution_amendment is None
                        else execution_amendment.get(
                            "reaction_diffusion_coarse_oracle_interior_points",
                            _truth_config(protocol, "reaction_diffusion")[
                                "coarse_oracle_interior_points"
                            ],
                        )
                    ),
                    int(
                        _truth_config(protocol, "reaction_diffusion")[
                            "fine_oracle_interior_points"
                        ]
                        if execution_amendment is None
                        else execution_amendment.get(
                            "reaction_diffusion_fine_oracle_interior_points",
                            _truth_config(protocol, "reaction_diffusion")[
                                "fine_oracle_interior_points"
                            ],
                        )
                    ),
                ],
            }
            _write_new_json(output_directory / "failure.json", failure)
            raise RuntimeError(
                "truth refinement gate failed before metric publication: "
                f"{maximum_refinement} > {frozen_gate}"
            )

        (
            truth_covariant_rows,
            top1_covariant_rows,
            certificate_pair_rows,
            certificate_top1_rows,
            pair_aggregate,
            top1_aggregate,
        ) = _build_truth_adjudication_tables(
            protocol=protocol,
            freeze_directory=freeze_directory,
            loss_lookup=loss_lookup,
            raw_scores=raw_scores,
            candidate_ids_by_cell=candidate_ids_by_cell,
        )
        if (
            len(truth_covariant_rows) != expected_decisions
            or len(certificate_pair_rows) != expected_decisions
            or len(top1_covariant_rows) != int(freeze["decision_top1_count"])
        ):
            raise RuntimeError("truth adjudication silently dropped rows")
        parallel_bootstrap_workers = int(
            execution.get("parallel_bootstrap_workers", 1)
            if execution_amendment is None
            else execution_amendment.get("parallel_bootstrap_workers", 1)
        )
        if parallel_bootstrap_workers == 4:
            (
                pair_metrics,
                top1_metrics,
                flip_summary,
                certificate_summary,
            ) = _summarize_truth_outputs_parallel(
                pair_aggregate=pair_aggregate,
                top1_aggregate=top1_aggregate,
                truth_covariant_rows=truth_covariant_rows,
                certificate_pair_rows=certificate_pair_rows,
                protocol=protocol,
            )
        else:
            pair_metrics = _summarize_pair_aggregate(
                pair_aggregate, protocol=protocol
            )
            top1_metrics = _summarize_top1_aggregate(
                top1_aggregate, protocol=protocol
            )
            flip_summary = _summarize_truth_covariant_flips(
                truth_covariant_rows,
                protocol=protocol,
            )
            certificate_summary = _summarize_certificate_truth(
                certificate_pair_rows,
                protocol=protocol,
            )
        diagnostic_certificate_errors = (
            _count_diagnostic_sign_certificate_errors(certificate_pair_rows)
        )
        if diagnostic_certificate_errors:
            raise RuntimeError("exact certificate violated its diagnostic guarantee")

        _write_truth_npz(output_directory / "truth_arrays.npz", results=truth_results)
        _write_new_csv(output_directory / "solver_diagnostics.csv", solver_rows)
        _write_new_csv(output_directory / "truth_refinement.csv", refinement_rows)
        _write_new_csv(output_directory / "candidate_truth_losses.csv", candidate_rows)
        _write_new_csv(output_directory / "selector_pairwise_metrics.csv", pair_metrics)
        _write_new_csv(output_directory / "selector_top1_metrics.csv", top1_metrics)
        _write_new_csv(output_directory / "truth_covariant_flips.csv", truth_covariant_rows)
        _write_new_csv(
            output_directory / "truth_covariant_flip_summary.csv",
            flip_summary,
        )
        _write_new_csv(
            output_directory / "top1_truth_covariant.csv",
            top1_covariant_rows,
        )
        _write_new_csv(
            output_directory / "certificate_truth_pairs.csv",
            certificate_pair_rows,
        )
        _write_new_csv(
            output_directory / "certificate_truth_summary.csv",
            certificate_summary,
        )
        _write_new_csv(
            output_directory / "certificate_truth_top1.csv",
            certificate_top1_rows,
        )

        pooled_pair = [
            row
            for row in pair_metrics
            if row["scope"] == "pooled"
            and row["scenario"] == "checkpoint_reinference"
        ]
        pooled_top1 = [
            row
            for row in top1_metrics
            if row["scope"] == "pooled"
            and row["scenario"] == "checkpoint_reinference"
        ]
        cell_negative_rows = [
            {
                "kind": "cell_result_retained",
                "scope": "cell",
                "cell": row["group"],
                "scenario": row["scenario"],
                "method": row["method"],
                "pairwise_truth_accuracy": row["pairwise_truth_accuracy"],
                "pairwise_ci_low": row["pairwise_truth_accuracy_ci_low"],
                "pairwise_ci_high": row["pairwise_truth_accuracy_ci_high"],
            }
            for row in pair_metrics
            if row["scope"] == "cell"
        ]
        negative_results = {
            "schema": "fresh-hidden-truth-negative-results-v1",
            "policy": "all cells retained; no post-reveal threshold or candidate change",
            "formal_truth_success_threshold_pre_registered": False,
            "claim_status_rule": (
                "truth metrics are reported descriptively with frozen methods and "
                "bootstrap intervals; no new confirmatory threshold is invented"
            ),
            "cell_results": cell_negative_rows,
        }
        _write_new_json(output_directory / "negative_results.json", negative_results)

        independent_maximum = max(
            float(value["maximum_absolute_difference"])
            for value in independent_records.values()
        )
        post_gate_refined_oracle = bool(
            execution_amendment is not None
            and execution_amendment["status"]
            == "POST_REFINEMENT_GATE_ORACLE_RESOLUTION"
        )
        protocol_rd_truth = _truth_config(protocol, "reaction_diffusion")
        confirmatory_adjudication = _evaluate_confirmatory_criteria(
            protocol=protocol,
            pair_metrics=pair_metrics,
            top1_metrics=top1_metrics,
            truth_covariant_rows=truth_covariant_rows,
        )
        effective_rd_oracles = (
            [
                int(protocol_rd_truth["coarse_oracle_interior_points"]),
                int(protocol_rd_truth["fine_oracle_interior_points"]),
            ]
            if not post_gate_refined_oracle
            else [
                int(
                    execution_amendment[
                        "reaction_diffusion_coarse_oracle_interior_points"
                    ]
                ),
                int(
                    execution_amendment[
                        "reaction_diffusion_fine_oracle_interior_points"
                    ]
                ),
            ]
        )
        summary = {
            "schema": REVEAL_SCHEMA,
            "status": (
                "COMPLETE_POST_GATE_REFINED_ORACLE"
                if post_gate_refined_oracle
                else "COMPLETE"
            ),
            "completed_at_utc": _utc_now(),
            "elapsed_seconds": time.perf_counter() - started,
            "git_commit": git["commit"],
            "authorization_path": str(authorization_path.resolve(strict=True)),
            "authorization_sha256": _file_sha256(authorization_path),
            "execution_amendment_path": (
                None
                if execution_amendment_path is None
                else str(execution_amendment_path.resolve(strict=True))
            ),
            "execution_amendment_sha256": (
                None
                if execution_amendment_path is None
                else _file_sha256(execution_amendment_path)
            ),
            "reaction_diffusion_linear_preconditioner": (
                str(protocol_rd_truth.get("linear_preconditioner", "jacobi"))
                if execution_amendment is None
                else execution_amendment[
                    "reaction_diffusion_linear_preconditioner"
                ]
            ),
            "execution_amendment_status": (
                None
                if execution_amendment is None
                else execution_amendment["status"]
            ),
            "post_gate_refined_oracle": post_gate_refined_oracle,
            "blind_prospective_truth_reveal": not post_gate_refined_oracle,
            "protocol_reaction_diffusion_oracle_interior_points": [
                int(protocol_rd_truth["coarse_oracle_interior_points"]),
                int(protocol_rd_truth["fine_oracle_interior_points"]),
            ],
            "effective_reaction_diffusion_oracle_interior_points": (
                effective_rd_oracles
            ),
            "maximum_reaction_diffusion_complete_relative_linear_residual": max(
                max(
                    float(
                        row.get(
                            "coarse_max_complete_relative_linear_residual",
                            0.0,
                        )
                        or 0.0
                    ),
                    float(
                        row.get(
                            "fine_max_complete_relative_linear_residual",
                            0.0,
                        )
                        or 0.0
                    ),
                )
                for row in solver_rows
                if row["pde"] == "reaction_diffusion"
            ),
            "reaction_diffusion_complete_residual_allowance": max(
                max(
                    float(
                        row.get(
                            "coarse_allowed_complete_relative_linear_residual",
                            0.0,
                        )
                        or 0.0
                    ),
                    float(
                        row.get(
                            "fine_allowed_complete_relative_linear_residual",
                            0.0,
                        )
                        or 0.0
                    ),
                )
                for row in solver_rows
                if row["pde"] == "reaction_diffusion"
            ),
            "freeze_artifact_directory": str(freeze_directory),
            "freeze_artifact_manifest_sha256": str(
                authorization["freeze_artifact_manifest_sha256"]
            ),
            "source_audit_aggregate_sha256": source_audit["aggregate_sha256"],
            "truth_input_count": 480,
            "truth_inputs_per_pde": 240,
            "candidate_truth_loss_row_count": len(candidate_rows),
            "decision_pair_count": len(truth_covariant_rows),
            "decision_top1_count": len(top1_covariant_rows),
            "maximum_candidate_loss_refinement_difference": maximum_refinement,
            "frozen_candidate_loss_refinement_gate": frozen_gate,
            "independent_recomputation": independent_records,
            "independent_recomputation_max_abs": independent_maximum,
            "certified_diagnostic_sign_error_count": diagnostic_certificate_errors,
            "frozen_diagnostic_certificate_audit": (
                frozen_diagnostic_certificate_audit
            ),
            "fresh_truth_accessed": True,
            "fresh_truth_materialized": True,
            "silent_drop_count": 0,
            "selector_changed_after_freeze": False,
            "metric_changed_after_freeze": False,
            "tolerance_changed_after_freeze": False,
            "certificate_changed_after_freeze": False,
            "truth_claim_status": (
                "POST_GATE_REFINED_ORACLE_DESCRIPTIVE_REVEAL_NOT_BLIND"
                if post_gate_refined_oracle
                else (
                    "DESCRIPTIVE_FRESH_REVEAL_NO_PRE_REGISTERED_SUCCESS_THRESHOLD"
                    if confirmatory_adjudication is None
                    else (
                        "PROSPECTIVE_CONFIRMATORY_SUPPORTED"
                        if confirmatory_adjudication["status"] == "SUPPORTED"
                        else "PROSPECTIVE_CONFIRMATORY_NOT_SUPPORTED"
                    )
                )
            ),
            "confirmatory_adjudication": confirmatory_adjudication,
            "pooled_checkpoint_reinference_pair_metrics": pooled_pair,
            "pooled_checkpoint_reinference_top1_metrics": pooled_top1,
        }
        report = _render_truth_report(
            summary=summary,
            pair_metrics=pair_metrics,
            top1_metrics=top1_metrics,
        )
        _write_new_bytes(
            output_directory / "TRUTH_REVEAL_REPORT.md",
            report.encode("utf-8"),
        )
        _write_new_json(output_directory / "summary.json", summary)
        payload_names = (
            "truth_arrays.npz",
            "solver_diagnostics.csv",
            "truth_refinement.csv",
            "candidate_truth_losses.csv",
            "selector_pairwise_metrics.csv",
            "selector_top1_metrics.csv",
            "truth_covariant_flips.csv",
            "truth_covariant_flip_summary.csv",
            "top1_truth_covariant.csv",
            "certificate_truth_pairs.csv",
            "certificate_truth_summary.csv",
            "certificate_truth_top1.csv",
            "negative_results.json",
            "TRUTH_REVEAL_REPORT.md",
            "summary.json",
        )
        records = _artifact_records(output_directory, payload_names)
        manifest = {
            "schema": REVEAL_MANIFEST_SCHEMA,
            "files": records,
            "aggregate_sha256": _canonical_sha256(records),
            "fresh_truth_accessed": True,
            "fresh_truth_materialized": True,
            "zero_silent_drop": True,
        }
        _write_new_json(output_directory / "artifact_manifest.json", manifest)
        return {
            **summary,
            "output_directory": str(output_directory.resolve(strict=True)),
            "artifact_manifest_sha256": _file_sha256(
                output_directory / "artifact_manifest.json"
            ),
        }
    except BaseException as error:
        failure_path = output_directory / "failure.json"
        if not failure_path.exists():
            _write_new_json(
                failure_path,
                {
                    "schema": "fresh-hidden-truth-reveal-failure-v1",
                    "status": "FAILED",
                    "failed_at_utc": _utc_now(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "fresh_truth_may_have_been_accessed": True,
                    "success_manifest_emitted": False,
                    "diagnostics": getattr(error, "diagnostics", {}),
                },
            )
        raise


__all__ = [
    "AMENDED_AUTHORIZATION_SCHEMA",
    "AUTHORIZATION_SCHEMA",
    "EXECUTION_AMENDMENT_SCHEMA",
    "FREEZE_MANIFEST_SCHEMA",
    "FREEZE_SCHEMA",
    "REVEAL_MANIFEST_SCHEMA",
    "REVEAL_SCHEMA",
    "freeze_fresh_truth_reveal",
    "load_fresh_truth_reveal_protocol",
    "run_fresh_truth_reveal",
    "validate_fresh_truth_reveal_protocol",
]
