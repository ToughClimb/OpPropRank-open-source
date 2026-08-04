"""Strict loader for the R085--R091 fresh-library protocol family.

Each prospective run reuses the audited execution implementation while
receiving an independent identity, seeds, artifact root, and frozen digest.
Closed failed runs remain immutable evidence rather than being restarted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


R085_SCHEMA = "r085-fresh-library-replication-protocol-v1"
R087_SCHEMA = "r087-fresh-library-replication-protocol-v1"
R088_SCHEMA = "r088-fresh-input-confirmation-protocol-v1"
R089_SCHEMA = "r089-fresh-input-confirmation-protocol-v1"
R090_SCHEMA = "r090-fresh-input-confirmation-protocol-v1"
R091_SCHEMA = "r091-fresh-library-replication-protocol-v1"
R093_SCHEMA = "r093-robust-library-replication-protocol-v1"
R085_STATUSES = frozenset({"PROTOCOL_DRAFT_PRE_FREEZE", "PROTOCOL_FROZEN"})
FROZEN_R085_CANONICAL_SHA256 = (
    "76cbded6192e351a035ab2aafcee043ca2e21549c2f7c47a10f190d8512b698d"
)
# Filled only after the development calibration and all R087 scientific
# fields are committed.  A draft protocol is valid before this digest exists;
# a frozen R087 protocol is fail-closed until it is set to a 64-byte digest.
FROZEN_R087_CANONICAL_SHA256: str | None = (
    "96398c853a0f060ced6270066971ca7ed9bbbdff9339f673a20f27b748e8dbb8"
)
FROZEN_R088_CANONICAL_SHA256: str | None = (
    "e3173fb76aaef9ad545e485216701978ec132aba202842a527273b739b1e8bb1"
)
FROZEN_R089_CANONICAL_SHA256: str | None = (
    "040199d00711ccd8641b831df3555e72dd0a9785d3fb2f7a780a036d135e8603"
)
FROZEN_R090_CANONICAL_SHA256: str | None = (
    "17befad9e5a17ce9bb086634872299948f8ccffa4633b0e218125b9044205f37"
)
FROZEN_R091_CANONICAL_SHA256: str | None = (
    "189d8f24920c90b5b053674402f8522f7c32d315e6578583cc0220f1bc9365c1"
)
FROZEN_R093_CANONICAL_SHA256: str | None = (
    "13b5c3d064f0d69c1e4365de833d4f1a59125c4d3e2122c9d3d1e5b396acdc7b"
)
RUN_CONTRACTS = {
    "R085_FRESH_LIBRARY_REPLICATION": {
        "schema": R085_SCHEMA,
        "bootstrap_seed": 85090001,
        "frozen_sha256": FROZEN_R085_CANONICAL_SHA256,
    },
    "R087_FRESH_LIBRARY_REPLICATION": {
        "schema": R087_SCHEMA,
        "bootstrap_seed": 87090001,
        "frozen_sha256": FROZEN_R087_CANONICAL_SHA256,
    },
    "R088_FRESH_INPUT_CONFIRMATION": {
        "schema": R088_SCHEMA,
        "bootstrap_seed": 88090001,
        "frozen_sha256": FROZEN_R088_CANONICAL_SHA256,
    },
    "R089_FRESH_INPUT_CONFIRMATION": {
        "schema": R089_SCHEMA,
        "bootstrap_seed": 89090001,
        "frozen_sha256": FROZEN_R089_CANONICAL_SHA256,
    },
    "R090_FRESH_INPUT_CONFIRMATION": {
        "schema": R090_SCHEMA,
        "bootstrap_seed": 90090001,
        "frozen_sha256": FROZEN_R090_CANONICAL_SHA256,
    },
    "R091_NEW_LIBRARY_REPLICATION": {
        "schema": R091_SCHEMA,
        "bootstrap_seed": 91090001,
        "frozen_sha256": FROZEN_R091_CANONICAL_SHA256,
    },
    "R093_ROBUST_LIBRARY_REPLICATION": {
        "schema": R093_SCHEMA,
        "bootstrap_seed": 93090001,
        "frozen_sha256": FROZEN_R093_CANONICAL_SHA256,
    },
}
PDES = ("burgers", "reaction_diffusion")
ARCHITECTURES = ("fno", "cno")
REPLICATES = ("r1", "r2", "r3", "r4")


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys."""


def _unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"R085 protocol contains duplicate key {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _unique_mapping,
)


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


def _require_keys(value: Any, keys: set[str], *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != keys:
        raise ValueError(
            f"{name} keys mismatch; missing={sorted(keys-set(value))}, "
            f"extra={sorted(set(value)-keys)}"
        )
    return value


def _positive_int(value: Any, *, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_sha256(value: Any, *, name: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _validate_sources(protocol: Mapping[str, Any], repository_root: Path) -> None:
    source = protocol["source_contracts"]
    _require_keys(
        source,
        {
            "candidate_contract_path",
            "candidate_contract_sha256",
            "burgers_data_template",
            "burgers_data_template_sha256",
            "reaction_diffusion_data_template",
            "reaction_diffusion_data_template_sha256",
            "historical_artifact_root",
            "historical_candidate_artifact",
            "historical_candidate_artifact_manifest_sha256",
            "historical_candidate_artifact_aggregate_sha256",
            "historical_candidate_library_manifest_sha256",
        },
        name="source_contracts",
    )
    for path_key, digest_key in (
        ("candidate_contract_path", "candidate_contract_sha256"),
        ("burgers_data_template", "burgers_data_template_sha256"),
        (
            "reaction_diffusion_data_template",
            "reaction_diffusion_data_template_sha256",
        ),
    ):
        relative = Path(str(source[path_key]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{path_key} must be repository-relative")
        _validate_sha256(source[digest_key], name=digest_key)
        path = repository_root / relative
        if file_sha256(path) != source[digest_key]:
            raise RuntimeError(f"R085 source contract changed: {relative}")
    historical_root = Path(str(source["historical_artifact_root"]))
    historical = Path(str(source["historical_candidate_artifact"]))
    if not historical_root.is_absolute() or not historical.is_absolute():
        raise ValueError("R085 historical artifact paths must be absolute")
    if historical_root.resolve(strict=True) not in historical.resolve(strict=True).parents:
        raise ValueError("R085 historical candidate artifact escapes its root")
    artifact_manifest = historical / "artifact_manifest.json"
    library_manifest = historical / "candidate_libraries_manifest.json"
    for key in (
        "historical_candidate_artifact_manifest_sha256",
        "historical_candidate_artifact_aggregate_sha256",
        "historical_candidate_library_manifest_sha256",
    ):
        _validate_sha256(source[key], name=key)
    if file_sha256(artifact_manifest) != source[
        "historical_candidate_artifact_manifest_sha256"
    ]:
        raise RuntimeError("R085 historical candidate artifact manifest changed")
    if file_sha256(library_manifest) != source[
        "historical_candidate_library_manifest_sha256"
    ]:
        raise RuntimeError("R085 historical candidate library manifest changed")
    with artifact_manifest.open("r", encoding="utf-8") as stream:
        artifact_value = json.load(stream)
    if artifact_value.get("aggregate_sha256") != source[
        "historical_candidate_artifact_aggregate_sha256"
    ]:
        raise RuntimeError("R085 historical candidate artifact aggregate changed")
    records = artifact_value.get("files")
    if not isinstance(records, list) or canonical_sha256(records) != artifact_value.get(
        "aggregate_sha256"
    ):
        raise RuntimeError("R085 historical candidate artifact records are invalid")
    declared: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise RuntimeError("R085 historical candidate artifact record changed")
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R085 historical candidate artifact path is unsafe")
        payload = historical / relative
        if (
            not payload.is_file()
            or payload.is_symlink()
            or payload.stat().st_size != int(record["bytes"])
            or file_sha256(payload) != str(record["sha256"])
        ):
            raise RuntimeError(
                f"R085 historical candidate payload changed: {relative}"
            )
        declared.add(relative.as_posix())
    actual = {
        path.relative_to(historical).as_posix()
        for path in historical.rglob("*")
        if path.is_file() and path != artifact_manifest
    }
    if actual != declared:
        raise RuntimeError("R085 historical candidate artifact file set changed")


def _validate_candidate_generation(protocol: Mapping[str, Any]) -> None:
    generation = protocol["candidate_generation"]
    if (
        tuple(generation["pdes"]) != PDES
        or tuple(generation["architectures"]) != ARCHITECTURES
        or tuple(generation["replicates"]) != REPLICATES
        or _positive_int(generation["library_count"], name="library_count") != 16
        or generation["primary_seeds_per_library"] != 4
        or generation["reserve_seeds_per_library"] != 2
        or generation["checkpoints_per_seed"] != 2
        or generation["candidates_per_completed_library"] != 8
        or generation["checkpoint_epochs"] != [20, 40]
        or generation["train_sample_count"] != 2048
        or generation["id_validation_sample_count"] != 256
    ):
        raise ValueError("R085 candidate matrix or counts changed")
    if generation["data_shared_between_architectures_within_pde_replicate"] is not True:
        raise ValueError("R085 paired architecture data-sharing contract changed")
    eligibility = generation["eligibility"]
    if eligibility != {
        "allowed_supervised_splits": ["train", "id_validation"],
        "maximum_id_relative_l2": 1.0,
        "require_finite_training_history": True,
        "require_finite_id_metrics": True,
        "require_exact_hard_constraint": True,
        "ood_inputs_allowed": False,
        "ood_truth_allowed": False,
    }:
        raise ValueError("R085 ID-only eligibility contract changed")
    expected = {
        (pde, architecture, replicate)
        for pde in PDES
        for architecture in ARCHITECTURES
        for replicate in REPLICATES
    }
    libraries = generation["libraries"]
    if not isinstance(libraries, list) or len(libraries) != 16:
        raise ValueError("R085 must contain exactly 16 library specifications")
    observed: set[tuple[str, str, str]] = set()
    all_seeds: list[int] = []
    for index, library in enumerate(libraries):
        required = {
            "pde",
            "architecture",
            "replicate",
            "primary_seeds",
            "reserve_seeds",
        }
        _require_keys(library, required, name=f"libraries[{index}]")
        key = (
            str(library["pde"]),
            str(library["architecture"]),
            str(library["replicate"]),
        )
        observed.add(key)
        primary = library["primary_seeds"]
        reserve = library["reserve_seeds"]
        if (
            not isinstance(primary, list)
            or len(primary) != 4
            or not isinstance(reserve, list)
            or len(reserve) != 2
            or any(type(seed) is not int or seed < 1 for seed in primary + reserve)
            or len(set(primary + reserve)) != 6
        ):
            raise ValueError(f"invalid frozen seed set for {key}")
        all_seeds.extend(primary + reserve)
    if observed != expected or len(set(all_seeds)) != len(all_seeds):
        raise ValueError("R085 library identities or training seeds are not unique")
    data_seeds = generation["data_seed_by_pde_replicate"]
    values = [int(data_seeds[pde][replicate]) for pde in PDES for replicate in REPLICATES]
    if len(set(values)) != 8 or any(value < 1 for value in values):
        raise ValueError("R085 train/ID generator seeds must be unique")
    replacement = generation["replacement"]
    if (
        replacement["trigger"] != "failed_primary_seed_id_only_run"
        or replacement["unit"] != "entire_seed_and_both_checkpoints"
        or replacement["ordered_reserve_use"] is not True
        or replacement["maximum_replacements_per_library"] != 2
        or replacement["failed_attempts_retained"] is not True
        or replacement["silent_drop_allowed"] is not False
        or replacement["exhausted_verdict"] != "TRAINING_FAILURE"
    ):
        raise ValueError("R085 reserve replacement contract changed")


def _validate_input_separation(protocol: Mapping[str, Any]) -> None:
    inputs = protocol["fresh_inputs"]
    if inputs["require_zero_semantic_overlap_with_all_historical_and_r085_populations"] is not True:
        raise ValueError("R085 semantic-overlap gate must remain enabled")
    if inputs["shared_across_libraries_within_pde"] is not True:
        raise ValueError("R085 shared fresh-input contract changed")
    roots: list[int] = []
    for cohort in ("instancewise", "audit", "deployment"):
        roots.extend(int(inputs[cohort]["root_seed"][pde]) for pde in PDES)
    if len(set(roots)) != 6:
        raise ValueError("R085 OOD cohort root seeds must be distinct")
    audit = inputs["audit"]
    if (
        audit["panels_per_pde"] != 8
        or audit["inputs_per_stratum_per_panel"] != 48
        or audit["total_per_panel"] != 144
        or audit["total_per_pde"] != 1152
        or audit["nested_budgets"] != [24, 48, 96, 144]
        or audit["balanced_counts_per_stratum"] != [8, 16, 32, 48]
        or audit["primary_budget"] != 144
        or audit["secondary_budget"] != 96
    ):
        raise ValueError("R085 audit budget contract changed")
    deployment = inputs["deployment"]
    if (
        deployment["waves_per_pde"] != 4
        or deployment["inputs_per_stratum_per_wave"] != 80
        or deployment["total_per_wave"] != 240
        or deployment["total_per_pde"] != 960
        or any(
            deployment[key] is not False
            for key in (
                "q_allowed",
                "diagnostic_allowed",
                "selector_allowed",
                "reselection_allowed",
                "truth_allowed_before_reveal",
            )
        )
    ):
        raise ValueError("R085 deployment isolation contract changed")


def _validate_r087_extensions(protocol: Mapping[str, Any]) -> None:
    qc = protocol["truth"].get("oracle_qc")
    _require_keys(
        qc,
        {
            "calibration_status",
            "calibration_artifact_path",
            "calibration_artifact_sha256",
            "hybrid_absolute_tolerance",
            "hybrid_relative_tolerance",
            "pair_interval_radius",
            "indeterminate_policy",
            "require_zero_strict_pair_sign_changes",
            "maximum_tolerance_transition_rate",
            "require_zero_input_top1_changes",
            "require_zero_deployment_mean_top1_changes",
        },
        name="R087 truth.oracle_qc",
    )
    if (
        qc["calibration_status"]
        != "COMPLETE_DEVELOPMENT_THREE_GRID_CALIBRATION"
        or float(qc["hybrid_absolute_tolerance"]) != 1.0e-8
        or float(qc["hybrid_relative_tolerance"]) != 1.0e-5
        or float(qc["maximum_tolerance_transition_rate"]) != 1.0e-4
        or qc["pair_interval_radius"]
        != "abs_loss_refinement_i_plus_abs_loss_refinement_j"
        or qc["indeterminate_policy"]
        != "retain_and_count_as_error_in_conservative_sensitivity"
        or qc["require_zero_strict_pair_sign_changes"] is not True
        or qc["require_zero_input_top1_changes"] is not True
        or qc["require_zero_deployment_mean_top1_changes"] is not True
    ):
        raise ValueError("R087 rank-aware oracle-QC contract changed")
    calibration = Path(str(qc["calibration_artifact_path"])).resolve(strict=True)
    if not calibration.is_dir() or calibration.is_symlink():
        raise RuntimeError("R087 calibration artifact path is unsafe")
    manifest = calibration / "artifact_manifest.json"
    _validate_sha256(
        qc["calibration_artifact_sha256"],
        name="calibration_artifact_sha256",
    )
    if file_sha256(manifest) != qc["calibration_artifact_sha256"]:
        raise RuntimeError("R087 calibration artifact manifest changed")
    with (calibration / "result.json").open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if (
        result.get("status")
        != "R087_ORACLE_QC_DEVELOPMENT_CALIBRATION_COMPLETE"
        or result.get("calibration_passed") is not True
        or result.get("r087_inputs_accessed") is not False
        or result.get("r087_candidates_accessed") is not False
        or float(result.get("fixed_hybrid_absolute_tolerance"))
        != float(qc["hybrid_absolute_tolerance"])
        or float(result.get("fixed_hybrid_relative_tolerance"))
        != float(qc["hybrid_relative_tolerance"])
        or float(result.get("fixed_maximum_tolerance_transition_rate"))
        != float(qc["maximum_tolerance_transition_rate"])
    ):
        raise RuntimeError("R087 calibration evidence content changed")
    metrics = protocol["metrics"]
    if (
        metrics.get("robust_trim_fraction") != 0.10
        or "trimmed_span_normalized_regret"
        not in metrics["library_selection"]
        or "median_span_normalized_regret"
        not in metrics["library_selection"]
        or protocol["statistics"].get("bootstrap_chunk_size") != 256
    ):
        raise ValueError("R087 robust metric or bootstrap contract changed")


def _validate_r088_extensions(protocol: Mapping[str, Any]) -> None:
    qc = protocol["truth"].get("oracle_qc")
    _require_keys(
        qc,
        {
            "calibration_status",
            "calibration_artifact_path",
            "calibration_artifact_sha256",
            "hybrid_absolute_tolerance",
            "hybrid_relative_tolerance",
            "candidate_hybrid_gate_role",
            "pair_interval_radius",
            "indeterminate_policy",
            "require_zero_strict_pair_sign_changes",
            "maximum_tolerance_transition_rate",
            "require_zero_input_top1_changes",
            "require_zero_deployment_mean_top1_changes",
            "require_zero_certified_decision_errors",
            "require_zero_deployment_mean_hybrid_violations",
        },
        name="R088 truth.oracle_qc",
    )
    if (
        qc["calibration_status"]
        != "COMPLETE_POST_R087_RANK_AWARE_CALIBRATION"
        or float(qc["hybrid_absolute_tolerance"]) != 1.0e-8
        or float(qc["hybrid_relative_tolerance"]) != 1.0e-5
        or qc["candidate_hybrid_gate_role"] != "report_only"
        or float(qc["maximum_tolerance_transition_rate"]) != 1.0e-4
        or qc["pair_interval_radius"]
        != "abs_loss_refinement_i_plus_abs_loss_refinement_j"
        or qc["indeterminate_policy"]
        != "retain_and_count_as_error_in_conservative_sensitivity"
        or qc["require_zero_strict_pair_sign_changes"] is not False
        or qc["require_zero_input_top1_changes"] is not True
        or qc["require_zero_deployment_mean_top1_changes"] is not True
        or qc["require_zero_certified_decision_errors"] is not True
        or qc["require_zero_deployment_mean_hybrid_violations"] is not True
    ):
        raise ValueError("R088 rank-aware oracle-QC contract changed")
    calibration = Path(str(qc["calibration_artifact_path"])).resolve(strict=True)
    if not calibration.is_dir() or calibration.is_symlink():
        raise RuntimeError("R088 calibration artifact path is unsafe")
    manifest = calibration / "artifact_manifest.json"
    _validate_sha256(
        qc["calibration_artifact_sha256"],
        name="calibration_artifact_sha256",
    )
    if file_sha256(manifest) != qc["calibration_artifact_sha256"]:
        raise RuntimeError("R088 calibration artifact manifest changed")
    with (calibration / "result.json").open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if (
        result.get("status")
        != "R088_ORACLE_QC_DEVELOPMENT_CALIBRATION_COMPLETE"
        or result.get("rank_aware_calibration_passed") is not True
        or result.get("r087_formal_verdict_changed") is not False
        or result.get("r088_inputs_accessed") is not False
        or result.get("r088_truth_accessed") is not False
        or result.get("raw_candidate_hybrid_gate_used_as_hard_gate") is not False
        or result.get("strict_zero_uncertified_sign_changes_used_as_hard_gate")
        is not False
    ):
        raise RuntimeError("R088 calibration evidence content changed")
    metrics = protocol["metrics"]
    if (
        metrics.get("robust_trim_fraction") != 0.10
        or "trimmed_span_normalized_regret"
        not in metrics["library_selection"]
        or "median_span_normalized_regret"
        not in metrics["library_selection"]
        or protocol["statistics"].get("bootstrap_chunk_size") != 256
    ):
        raise ValueError("R088 robust metric or bootstrap contract changed")


def _validate_r089_extensions(protocol: Mapping[str, Any]) -> None:
    """Validate R088 rank gates plus the closed R088 RD postcheck scan."""

    extra_keys = {
        "linear_postcheck_calibration_status",
        "linear_postcheck_calibration_artifact_path",
        "linear_postcheck_calibration_artifact_sha256",
        "linear_postcheck_frozen_factor",
        "worker_scaling_profile_status",
        "worker_scaling_profile_artifact_path",
        "worker_scaling_profile_artifact_sha256",
        "frozen_reaction_diffusion_truth_workers",
        "fine_initialization_profile_status",
        "fine_initialization_profile_artifact_path",
        "fine_initialization_profile_artifact_sha256",
    }
    qc = protocol["truth"].get("oracle_qc")
    if not isinstance(qc, Mapping) or not extra_keys.issubset(qc):
        raise ValueError("R089 linear-postcheck calibration contract is missing")
    normalized = dict(protocol)
    normalized_truth = dict(protocol["truth"])
    normalized_truth["oracle_qc"] = {
        key: value for key, value in qc.items() if key not in extra_keys
    }
    normalized["truth"] = normalized_truth
    _validate_r088_extensions(normalized)

    if qc["linear_postcheck_calibration_status"] != (
        "COMPLETE_POST_R088_FULL_POPULATION_CALIBRATION"
    ):
        raise ValueError("R089 linear-postcheck calibration status changed")
    calibration = Path(
        str(qc["linear_postcheck_calibration_artifact_path"])
    ).resolve(strict=True)
    if not calibration.is_dir() or calibration.is_symlink():
        raise RuntimeError("R089 linear-postcheck calibration path is unsafe")
    manifest = calibration / "artifact_manifest.json"
    _validate_sha256(
        qc["linear_postcheck_calibration_artifact_sha256"],
        name="linear_postcheck_calibration_artifact_sha256",
    )
    if file_sha256(manifest) != qc[
        "linear_postcheck_calibration_artifact_sha256"
    ]:
        raise RuntimeError("R089 linear-postcheck calibration manifest changed")
    with (calibration / "result.json").open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    frozen_factor = float(qc["linear_postcheck_frozen_factor"])
    truth_factor = float(
        protocol["truth"]["reaction_diffusion"][
            "linear_postcheck_roundoff_factor"
        ]
    )
    if (
        result.get("status")
        != "R089_RD_POSTCHECK_DEVELOPMENT_CALIBRATION_COMPLETE"
        or result.get("r088_formal_verdict_changed") is not False
        or result.get("r089_inputs_accessed") is not False
        or result.get("r089_truth_accessed") is not False
        or result.get("requested_solver_tolerance_changed") is not False
        or result.get("newton_tolerance_changed") is not False
        or result.get("grid_changed") is not False
        or int(result.get("input_count", -1)) != 1200
        or result.get("fine_initialization")
        != "coarse_linear_prolongation"
        or int(result.get("worker_count", -1))
        != int(qc["frozen_reaction_diffusion_truth_workers"])
        or result.get("fine_initialization_profile_manifest_sha256")
        != qc["fine_initialization_profile_artifact_sha256"]
        or result.get("worker_scaling_profile_manifest_sha256")
        != qc["worker_scaling_profile_artifact_sha256"]
        or float(result.get("recommended_frozen_factor")) != frozen_factor
        or truth_factor != frozen_factor
        or frozen_factor <= 64.0
        or not frozen_factor.is_integer()
        or int(frozen_factor) & (int(frozen_factor) - 1)
    ):
        raise RuntimeError("R089 linear-postcheck calibration evidence changed")

    if qc["worker_scaling_profile_status"] != "COMPLETE_POST_R088_PROFILE":
        raise ValueError("R089 worker-scaling profile status changed")
    profile = Path(str(qc["worker_scaling_profile_artifact_path"])).resolve(
        strict=True
    )
    if not profile.is_dir() or profile.is_symlink():
        raise RuntimeError("R089 worker-scaling profile path is unsafe")
    profile_manifest = profile / "artifact_manifest.json"
    _validate_sha256(
        qc["worker_scaling_profile_artifact_sha256"],
        name="worker_scaling_profile_artifact_sha256",
    )
    if file_sha256(profile_manifest) != qc[
        "worker_scaling_profile_artifact_sha256"
    ]:
        raise RuntimeError("R089 worker-scaling profile manifest changed")
    with (profile / "result.json").open("r", encoding="utf-8") as stream:
        profile_result = json.load(stream)
    frozen_workers = int(qc["frozen_reaction_diffusion_truth_workers"])
    if (
        profile_result.get("status")
        != "R089_RD_WORKER_SCALING_PROFILE_COMPLETE"
        or profile_result.get("r089_inputs_accessed") is not False
        or profile_result.get("r089_truth_accessed") is not False
        or profile_result.get("selector_metric_or_gate_tuned") is not False
        or profile_result.get("fine_initialization")
        != "coarse_linear_prolongation"
        or int(profile_result.get("input_count", -1)) != 24
        or frozen_workers not in profile_result.get("worker_counts", [])
        or int(profile_result.get("best_worker_count", -1)) != frozen_workers
        or int(protocol["execution"]["reaction_diffusion_truth_workers"])
        != frozen_workers
    ):
        raise RuntimeError("R089 worker-scaling profile evidence changed")

    if qc["fine_initialization_profile_status"] != "COMPLETE_POST_R088_PROFILE":
        raise ValueError("R089 fine-initialization profile status changed")
    initialization = Path(
        str(qc["fine_initialization_profile_artifact_path"])
    ).resolve(strict=True)
    if not initialization.is_dir() or initialization.is_symlink():
        raise RuntimeError("R089 fine-initialization profile path is unsafe")
    initialization_manifest = initialization / "artifact_manifest.json"
    _validate_sha256(
        qc["fine_initialization_profile_artifact_sha256"],
        name="fine_initialization_profile_artifact_sha256",
    )
    if file_sha256(initialization_manifest) != qc[
        "fine_initialization_profile_artifact_sha256"
    ]:
        raise RuntimeError("R089 fine-initialization profile manifest changed")
    with (initialization / "result.json").open("r", encoding="utf-8") as stream:
        initialization_result = json.load(stream)
    if (
        initialization_result.get("status")
        != "R089_RD_FINE_INITIALIZATION_PROFILE_COMPLETE"
        or initialization_result.get("adoption_passed") is not True
        or initialization_result.get("requested_solver_tolerance_changed")
        is not False
        or initialization_result.get("convergence_reference")
        != "zero_state_residual"
        or initialization_result.get("r089_inputs_accessed") is not False
        or initialization_result.get("r089_truth_accessed") is not False
        or initialization_result.get("selector_metric_or_gate_tuned") is not False
        or protocol["truth"]["reaction_diffusion"].get("fine_initialization")
        != "coarse_linear_prolongation"
    ):
        raise RuntimeError("R089 fine-initialization profile evidence changed")


def _validate_r091_extensions(protocol: Mapping[str, Any]) -> None:
    """Validate R089 numerical gates plus the R091 training profile."""

    _validate_r089_extensions(protocol)
    execution = protocol["execution"]
    required = {
        "training_schedule",
        "training_priority",
        "training_profile_status",
        "training_profile_artifact_path",
        "training_profile_artifact_sha256",
        "training_profile_selected_parallel_cells",
        "training_profile_measured_steps_per_worker",
        "torch_compile_adopted",
        "torch_compile_rejection_reason",
    }
    if not required.issubset(execution):
        raise ValueError("R091 training-performance contract is missing")
    if (
        execution["training_schedule"]
        != "development_profile_longest_first_v1"
        or execution["training_priority"]
        != [
            "reaction_diffusion:cno",
            "burgers:cno",
            "reaction_diffusion:fno",
            "burgers:fno",
        ]
        or execution["training_profile_status"]
        != "COMPLETE_REVEALED_R087_TRAIN_ID_ONLY"
        or int(execution["training_profile_selected_parallel_cells"]) != 4
        or int(execution["training_parallel_cells"]) != 4
        or int(execution["training_profile_measured_steps_per_worker"]) != 128
        or execution["torch_compile_adopted"] is not False
        or execution["torch_compile_rejection_reason"]
        != "unsupported_complex_operator_path_and_no_valid_equivalence_evidence"
    ):
        raise ValueError("R091 training-performance selection changed")
    profile_path = Path(
        str(execution["training_profile_artifact_path"])
    ).resolve(strict=True)
    if not profile_path.is_file() or profile_path.is_symlink():
        raise RuntimeError("R091 training profile path is unsafe")
    _validate_sha256(
        execution["training_profile_artifact_sha256"],
        name="training_profile_artifact_sha256",
    )
    if file_sha256(profile_path) != execution["training_profile_artifact_sha256"]:
        raise RuntimeError("R091 training profile artifact changed")
    with profile_path.open("r", encoding="utf-8") as stream:
        profile = json.load(stream)
    rows = profile.get("rows")
    expected_cells = {
        (pde, architecture, concurrency)
        for pde in PDES
        for architecture in ARCHITECTURES
        for concurrency in (1, 2, 4)
    }
    observed_cells = (
        {
            (
                str(row["pde"]),
                str(row["architecture"]),
                int(row["concurrency"]),
            )
            for row in rows
        }
        if isinstance(rows, list)
        else set()
    )
    selected_rows = [
        row for row in rows or [] if int(row.get("concurrency", -1)) == 4
    ]
    if (
        profile.get("schema")
        != "r091-development-training-concurrency-profile-v1"
        or profile.get("evidence_class")
        != "development_only_revealed_R087_train_ID_data"
        or profile.get("r091_ood_inputs_accessed") is not False
        or profile.get("r091_ood_truth_accessed") is not False
        or profile.get("scientific_contract_changed") is not False
        or profile.get("torch_compile_mode") != "none"
        or observed_cells != expected_cells
        or len(selected_rows) != 4
        or any(
            int(row["measured_steps_per_worker"])
            != int(execution["training_profile_measured_steps_per_worker"])
            or float(row["gpu_utilization_percent"]["median"]) < 84.0
            for row in selected_rows
        )
    ):
        raise RuntimeError("R091 training profile evidence content changed")


def _validate_r093_extensions(protocol: Mapping[str, Any]) -> None:
    """Validate the post-R091 robust-reference prospective contract."""

    _validate_r091_extensions(protocol)
    selectors = protocol["selectors"]
    gate = selectors.get("library_homogeneity_gate")
    _require_keys(
        gate,
        {
            "design_status",
            "allowed_data",
            "absolute_id_relative_l2_trigger",
            "max_to_median_ratio_trigger",
            "reject_condition",
            "action",
            "formal_primary_evaluates_all_libraries",
            "candidate_removal_allowed",
        },
        name="R093 selectors.library_homogeneity_gate",
    )
    if (
        selectors.get("primary") != "propagated_physics"
        or selectors.get("baselines")
        != [
            "arithmetic_propagated_physics",
            "raw_residual",
            "id_validation",
            "mean_centrality",
            "geometric_medoid",
        ]
        or gate["design_status"]
        != "POST_R091_FAILURE_DESIGN_REQUIRES_WHOLE_NEW_BATCH_VALIDATION"
        or gate["allowed_data"] != ["train", "id_validation"]
        or float(gate["absolute_id_relative_l2_trigger"]) != 0.25
        or float(gate["max_to_median_ratio_trigger"]) != 4.0
        or gate["reject_condition"]
        != "max_id_relative_l2_gt_absolute_trigger_AND_max_to_median_gt_ratio_trigger"
        or gate["action"]
        != "library_level_abstain_secondary_endpoint_without_candidate_removal"
        or gate["formal_primary_evaluates_all_libraries"] is not True
        or gate["candidate_removal_allowed"] is not False
    ):
        raise ValueError("R093 ID-only bundle-gate contract changed")

    diagnostic = protocol["diagnostic"]
    required = {
        "candidate_reference",
        "primary_reference_policy",
        "arithmetic_comparator_reference_policy",
        "robust_reference_development_artifacts",
    }
    if not required.issubset(diagnostic):
        raise ValueError("R093 robust-reference contract is missing")
    if (
        diagnostic["candidate_reference"]
        != "full_state_geometric_medoid_then_one_physics_correction"
        or diagnostic["primary_reference_policy"] != "geometric_medoid"
        or diagnostic["arithmetic_comparator_reference_policy"]
        != "arithmetic_mean"
    ):
        raise ValueError("R093 robust-reference policy changed")
    artifacts = diagnostic["robust_reference_development_artifacts"]
    if not isinstance(artifacts, list) or len(artifacts) != 2:
        raise ValueError("R093 requires both disclosed-PDE development artifacts")
    observed_pdes: set[str] = set()
    for index, record in enumerate(artifacts):
        _require_keys(
            record,
            {"pde", "path", "sha256", "evidence_class"},
            name=f"R093 robust development artifact {index}",
        )
        pde = str(record["pde"])
        observed_pdes.add(pde)
        if record["evidence_class"] != "post_R091_reveal_development_only":
            raise ValueError("R093 development evidence class changed")
        path = Path(str(record["path"])).resolve(strict=True)
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("R093 development artifact path is unsafe")
        _validate_sha256(record["sha256"], name="R093 development sha256")
        if file_sha256(path) != record["sha256"]:
            raise RuntimeError("R093 development artifact changed")
    if observed_pdes != set(PDES):
        raise ValueError("R093 development evidence does not cover both PDEs")

    c3 = protocol["hypotheses"].get("C3")
    _require_keys(
        c3,
        {
            "endpoint",
            "minimum_library_coverage",
            "minimum_accepted_library_pairwise_accuracy",
            "minimum_accepted_library_top1_accuracy",
            "catastrophic_false_accept_allowed",
            "interpretation",
        },
        name="R093 hypotheses.C3",
    )
    if (
        c3["endpoint"] != "ID_ONLY_LIBRARY_SELECT_OR_ABSTAIN"
        or float(c3["minimum_library_coverage"]) != 0.75
        or float(c3["minimum_accepted_library_pairwise_accuracy"]) != 0.95
        or float(c3["minimum_accepted_library_top1_accuracy"]) != 0.85
        or int(c3["catastrophic_false_accept_allowed"]) != 0
        or c3["interpretation"]
        != "SECONDARY_PROSPECTIVE_SAFETY_ENDPOINT_NOT_A_VALIDATED_THRESHOLD_THEOREM"
    ):
        raise ValueError("R093 select-or-abstain hypothesis changed")


def validate_r085_protocol(
    protocol: Mapping[str, Any],
    *,
    repository_root: Path | None = None,
) -> None:
    top_keys = {
        "schema",
        "status",
        "run",
        "source_contracts",
        "candidate_generation",
        "fresh_inputs",
        "selectors",
        "diagnostic",
        "inference",
        "truth",
        "metrics",
        "hypotheses",
        "statistics",
        "execution",
        "prohibitions",
    }
    _require_keys(protocol, top_keys, name="R085 protocol")
    run = protocol.get("run")
    run_name = str(run.get("name")) if isinstance(run, Mapping) else ""
    contract = RUN_CONTRACTS.get(run_name)
    if (
        contract is None
        or protocol["schema"] != contract["schema"]
        or protocol["status"] not in R085_STATUSES
    ):
        raise ValueError("fresh-library protocol schema, run, or status mismatch")
    _validate_candidate_generation(protocol)
    _validate_input_separation(protocol)
    if run_name == "R087_FRESH_LIBRARY_REPLICATION":
        _validate_r087_extensions(protocol)
    elif run_name == "R088_FRESH_INPUT_CONFIRMATION":
        _validate_r088_extensions(protocol)
    elif run_name == "R089_FRESH_INPUT_CONFIRMATION":
        _validate_r089_extensions(protocol)
    elif run_name == "R090_FRESH_INPUT_CONFIRMATION":
        _validate_r089_extensions(protocol)
    elif run_name == "R091_NEW_LIBRARY_REPLICATION":
        _validate_r091_extensions(protocol)
    elif run_name == "R093_ROBUST_LIBRARY_REPLICATION":
        _validate_r093_extensions(protocol)
    if protocol["diagnostic"]["burgers_method"] != "tangent_integrating_factor_rk4":
        raise ValueError("R085 must use the accepted accelerated Burgers diagnostic")
    inference = protocol["inference"]
    if inference["batch_size"]["reaction_diffusion"]["cno"] != 4:
        raise ValueError("R085 must use the accepted RD-CNO inference batch")
    if (
        inference["device"] != "cuda"
        or inference["parallel_gpu_cells"] != 4
        or inference["oom_policy"] != "fail_stage_without_scientific_substitution"
        or float(inference["deterministic_replay_max_abs"]) != 1.0e-8
    ):
        raise ValueError("R085 frozen inference execution contract changed")
    statistics = protocol["statistics"]
    if (
        statistics["bootstrap_replicates"] != 10000
        or statistics["bootstrap_seed"] != contract["bootstrap_seed"]
        or statistics["candidate_pairs_are_independent_units"] is not False
        or statistics["hierarchy"]
        != [
            "paired_replicate_within_pde",
            "audit_panel_within_pde",
            "deployment_wave_within_pde",
            "input_within_wave_and_stratum",
        ]
    ):
        raise ValueError("R085 statistical independence contract changed")
    if repository_root is not None:
        _validate_sources(protocol, repository_root)
    if protocol["status"] == "PROTOCOL_FROZEN":
        expected = contract["frozen_sha256"]
        if expected is None:
            raise ValueError(
                f"{run_name} cannot freeze before its canonical digest is pinned"
            )
        if canonical_sha256(protocol) != expected:
            raise ValueError("frozen protocol canonical digest changed")


def load_r085_protocol(
    path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.load(stream, Loader=_UniqueKeyLoader)
    if not isinstance(value, dict):
        raise ValueError("R085 protocol must decode to a mapping")
    validate_r085_protocol(value, repository_root=repository_root)
    return value


def library_id(specification: Mapping[str, Any]) -> str:
    return ":".join(
        str(specification[key])
        for key in ("pde", "architecture", "replicate")
    )


__all__ = [
    "ARCHITECTURES",
    "FROZEN_R085_CANONICAL_SHA256",
    "FROZEN_R087_CANONICAL_SHA256",
    "FROZEN_R088_CANONICAL_SHA256",
    "FROZEN_R089_CANONICAL_SHA256",
    "FROZEN_R090_CANONICAL_SHA256",
    "FROZEN_R091_CANONICAL_SHA256",
    "FROZEN_R093_CANONICAL_SHA256",
    "PDES",
    "REPLICATES",
    "R085_SCHEMA",
    "R087_SCHEMA",
    "R088_SCHEMA",
    "R089_SCHEMA",
    "R090_SCHEMA",
    "R091_SCHEMA",
    "R093_SCHEMA",
    "RUN_CONTRACTS",
    "canonical_sha256",
    "file_sha256",
    "library_id",
    "load_r085_protocol",
    "validate_r085_protocol",
]
