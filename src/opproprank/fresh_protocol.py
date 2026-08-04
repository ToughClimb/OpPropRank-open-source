"""Strict pre-registration contract for the fresh candidate-bundle study.

R061 freezes experimental choices and deterministic input generators.  It
does not train candidates, compute diagnostics, or materialize fresh oracle
truth.  Consequently the successful state is ``PROTOCOL_FROZEN`` rather than
``PRETRUTH_FROZEN``; the latter is only valid after the downstream input and
pretruth-array gates have passed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import traceback
from typing import Any, Mapping, Sequence

import yaml

from opproprank.data import load_burgers_protocol_bytes
from opproprank.frozen import (
    FileSnapshot,
    _assert_no_symlink_components as _assert_no_symlink_components_frozen,
    _read_regular_file as _read_regular_file_snapshot,
    _safe_atomic_write_bytes as _safe_atomic_write_bytes_frozen,
)
from opproprank.reaction_diffusion_data import (
    load_reaction_diffusion_protocol_bytes,
    semantic_descriptor_sha256 as reaction_diffusion_semantic_sha256,
)


CONFIG_SCHEMA = "fresh-candidate-bundle-validation-protocol-v1"
FROZEN_PROTOCOL_CANONICAL_SHA256 = (
    "3edc06f6a3f743cb2c4ee15b2daea46702b006d8556d81d7793cb9984611962d"
)
FREEZE_SCHEMA = "fresh-validation-protocol-freeze-v1"
SOURCE_MANIFEST_SCHEMA = "fresh-validation-protocol-source-manifest-v1"
ARTIFACT_MANIFEST_SCHEMA = "fresh-validation-protocol-artifact-manifest-v1"
PRETRUTH_DIAGNOSTIC_SCHEMA = "fresh-validation-pretruth-diagnostic-v1"
PRETRUTH_MANIFEST_SCHEMA = "fresh-validation-pretruth-artifact-manifest-v1"
ADJUDICATION_SCHEMA = "fresh-validation-adjudication-v1"
ADJUDICATION_MANIFEST_SCHEMA = (
    "fresh-validation-adjudication-artifact-manifest-v1"
)
EXPECTED_PDES = ("burgers", "reaction_diffusion")
EXPECTED_ARCHITECTURES = ("fno", "cno")
EXPECTED_ENSEMBLES = ("e1", "e2")
EXPECTED_STRATA = (
    "fresh_ood_frequency",
    "fresh_ood_parameter",
    "fresh_ood_combined",
)
BURGERS_SEMANTIC_SCHEMA = "periodic-viscous-burgers-physical-input-v1"
BURGERS_SEMANTIC_SUPPORT = 10
REQUIRED_PROHIBITIONS = frozenset(
    {
        "no_fresh_truth_before_pretruth_arrays_are_frozen",
        "no_candidate_selection_using_ood_truth_or_grid_flips",
        "no_threshold_change_after_diagnostic_reveal",
        "no_loss_change_after_diagnostic_reveal",
        "no_grid_change_after_diagnostic_reveal",
        "no_predictor_change_after_diagnostic_reveal",
        "no_pair_level_pseudoreplication",
        "no_silent_sample_or_candidate_drop",
        "no_claim_that_comparison_rank_is_four",
        "no_confirmatory_claim_for_adaptive_rank",
    }
)
TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "run",
        "evidence_boundary",
        "protocol_amendment",
        "matrix",
        "candidates",
        "inputs",
        "grids",
        "losses",
        "solvers",
        "tolerances",
        "c1",
        "c2",
        "truth_covariant",
        "artifacts",
        "execution",
        "prohibitions",
    }
)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"YAML contains duplicate key {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return _read_regular_file_snapshot(path, label="file").sha256


def _mapping(
    value: Any,
    expected: set[str] | frozenset[str],
    *,
    name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    observed = set(value)
    if observed != set(expected):
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(set(expected)-observed)}, "
            f"extra={sorted(observed-set(expected))}"
        )
    return value


def _exact_bool(value: Any, *, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact Boolean")
    return value


def _positive_integer(value: Any, *, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, *, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _finite_number(value: Any, *, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    resolved = float(value)
    if not (-float("inf") < resolved < float("inf")):
        raise ValueError(f"{name} must be finite")
    return resolved


def _positive_number(value: Any, *, name: str) -> float:
    resolved = _finite_number(value, name=name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be positive")
    return resolved


def _unit_interval(value: Any, *, name: str, include_zero: bool = False) -> float:
    resolved = _finite_number(value, name=name)
    lower_ok = resolved >= 0.0 if include_zero else resolved > 0.0
    if not lower_ok or resolved > 1.0:
        raise ValueError(f"{name} must lie in the unit interval")
    return resolved


def _string(value: Any, *, name: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _sha256_string(value: Any, *, name: str) -> str:
    text = _string(value, name=name)
    if len(text) != 64 or any(
        character not in "0123456789abcdef" for character in text
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _string_list(
    value: Any,
    *,
    name: str,
    unique: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    result = tuple(_string(item, name=f"{name}[{index}]") for index, item in enumerate(value))
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _integer_list(
    value: Any,
    *,
    name: str,
    length: int | None = None,
) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    result = tuple(
        _positive_integer(item, name=f"{name}[{index}]")
        for index, item in enumerate(value)
    )
    if length is not None and len(result) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _relative_repository_path(value: Any, *, name: str) -> Path:
    text = _string(value, name=name)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"{name} must be a safe repository-relative path")
    return path


def _strictly_increasing(values: Sequence[int], *, name: str) -> None:
    if any(fine <= coarse for coarse, fine in zip(values[:-1], values[1:], strict=True)):
        raise ValueError(f"{name} must increase strictly")


def _validate_run(config: Mapping[str, Any]) -> None:
    run = _mapping(
        config["run"],
        {
            "name",
            "freeze_stage",
            "target_state",
            "pretruth_frozen",
            "confirmatory_scope",
        },
        name="run",
    )
    if (
        run["name"] != "r061_fresh_validation_protocol"
        or run["freeze_stage"] != "protocol_only"
        or run["target_state"] != "PROTOCOL_FROZEN"
        or _exact_bool(run["pretruth_frozen"], name="run.pretruth_frozen")
        or run["confirmatory_scope"] != "fresh_candidate_bundle_validation"
    ):
        raise ValueError("run must encode the protocol-only R061 state")
    boundary = _mapping(
        config["evidence_boundary"],
        {
            "exploratory_results_may_motivate_design",
            "exploratory_results_are_confirmatory_evidence",
            "fresh_ood_truth_accessed",
            "fresh_ood_truth_artifacts_allowed",
            "protocol_changes_after_diagnostic_reveal_allowed",
        },
        name="evidence_boundary",
    )
    expected = {
        "exploratory_results_may_motivate_design": True,
        "exploratory_results_are_confirmatory_evidence": False,
        "fresh_ood_truth_accessed": False,
        "fresh_ood_truth_artifacts_allowed": False,
        "protocol_changes_after_diagnostic_reveal_allowed": False,
    }
    for key, expected_value in expected.items():
        if _exact_bool(boundary[key], name=f"evidence_boundary.{key}") is not expected_value:
            raise ValueError(f"evidence_boundary.{key} has the wrong value")


def _validate_protocol_amendment(config: Mapping[str, Any]) -> None:
    amendment = _mapping(
        config["protocol_amendment"],
        {
            "amendment_id",
            "stage",
            "trigger",
            "applies_to",
            "previous_learning_rate",
            "selected_learning_rate",
            "selection_rule",
            "failed_r062",
            "audited_optimizer_pilot",
        },
        name="protocol_amendment",
    )
    if (
        amendment["amendment_id"]
        != "r061a_rd_cno_optimizer_stability"
        or amendment["stage"] != "pretruth_train_id_only"
        or amendment["trigger"]
        != "formal_r062_reaction_diffusion_cno_id_failure"
        or amendment["selection_rule"]
        != "largest_fixed_grid_learning_rate_passing_frozen_id_gate"
    ):
        raise ValueError("optimizer amendment identity or selection rule changed")
    applies_to = _mapping(
        amendment["applies_to"],
        {"pde", "architecture"},
        name="protocol_amendment.applies_to",
    )
    if applies_to != {"pde": "reaction_diffusion", "architecture": "cno"}:
        raise ValueError("optimizer amendment must remain scoped to RD-CNO")
    if (
        _positive_number(
            amendment["previous_learning_rate"],
            name="protocol_amendment.previous_learning_rate",
        )
        != 2.0e-3
        or _positive_number(
            amendment["selected_learning_rate"],
            name="protocol_amendment.selected_learning_rate",
        )
        != 1.0e-3
    ):
        raise ValueError("optimizer amendment learning rates changed")

    failed = _mapping(
        amendment["failed_r062"],
        {
            "artifact_name",
            "pipeline_failure_sha256",
            "resolved_config_sha256",
            "supervised_data_sha256",
            "fresh_ood_inputs_used_for_training",
            "fresh_ood_truth_accessed",
        },
        name="protocol_amendment.failed_r062",
    )
    if failed["artifact_name"] != (
        "r062_candidates_20260731T025501Z_ae19e4f028c3_f665e9228066"
    ):
        raise ValueError("failed R062 amendment source changed")
    for key in (
        "pipeline_failure_sha256",
        "resolved_config_sha256",
        "supervised_data_sha256",
    ):
        _sha256_string(failed[key], name=f"failed_r062.{key}")
    for key in (
        "fresh_ood_inputs_used_for_training",
        "fresh_ood_truth_accessed",
    ):
        if _exact_bool(failed[key], name=f"failed_r062.{key}"):
            raise ValueError("failed R062 amendment source must be OOD-truth-free")

    pilot = _mapping(
        amendment["audited_optimizer_pilot"],
        {
            "artifact_name",
            "repository_git_commit",
            "pilot_contract_sha256",
            "screening_execution_sha256",
            "confirmation_execution_sha256",
            "pilot_result_sha256",
            "artifact_manifest_sha256",
            "artifact_aggregate_sha256",
            "status",
            "evidence_eligible",
            "fresh_ood_inputs_used_for_training",
            "fresh_ood_truth_accessed",
        },
        name="protocol_amendment.audited_optimizer_pilot",
    )
    if (
        pilot["artifact_name"]
        != "rd_cno_optimizer_pilot_20260731T040601Z_bc34d5cf16f7"
        or pilot["status"] != "DEV_ONLY_OPTIMIZER_STABILITY_PASS"
    ):
        raise ValueError("audited optimizer-pilot identity changed")
    repository_git_commit = _string(
        pilot["repository_git_commit"],
        name="audited_optimizer_pilot.repository_git_commit",
    )
    if len(repository_git_commit) != 40 or any(
        character not in "0123456789abcdef"
        for character in repository_git_commit
    ):
        raise ValueError(
            "audited_optimizer_pilot.repository_git_commit "
            "must be a lowercase 40-character Git object ID"
        )
    for key in (
        "pilot_contract_sha256",
        "screening_execution_sha256",
        "confirmation_execution_sha256",
        "pilot_result_sha256",
        "artifact_manifest_sha256",
        "artifact_aggregate_sha256",
    ):
        _sha256_string(pilot[key], name=f"audited_optimizer_pilot.{key}")
    for key in (
        "evidence_eligible",
        "fresh_ood_inputs_used_for_training",
        "fresh_ood_truth_accessed",
    ):
        if _exact_bool(pilot[key], name=f"audited_optimizer_pilot.{key}"):
            raise ValueError("optimizer pilot must remain development-only")


def _validate_matrix(config: Mapping[str, Any]) -> None:
    matrix = _mapping(
        config["matrix"],
        {
            "pdes",
            "architectures",
            "ensembles",
            "cells",
            "seeds_per_cell",
            "checkpoints_per_seed",
            "candidates_per_cell",
            "primary_training_runs",
            "fresh_inputs_per_pde",
            "total_fresh_inputs",
        },
        name="matrix",
    )
    if _string_list(matrix["pdes"], name="matrix.pdes") != EXPECTED_PDES:
        raise ValueError("matrix.pdes must freeze the two planned PDEs")
    if (
        _string_list(matrix["architectures"], name="matrix.architectures")
        != EXPECTED_ARCHITECTURES
    ):
        raise ValueError("matrix.architectures must freeze FNO and CNO")
    if _string_list(matrix["ensembles"], name="matrix.ensembles") != EXPECTED_ENSEMBLES:
        raise ValueError("matrix.ensembles must freeze two independent ensembles")
    exact_counts = {
        "cells": 8,
        "seeds_per_cell": 4,
        "checkpoints_per_seed": 2,
        "candidates_per_cell": 8,
        "primary_training_runs": 32,
        "fresh_inputs_per_pde": 240,
        "total_fresh_inputs": 480,
    }
    for key, expected in exact_counts.items():
        if _positive_integer(matrix[key], name=f"matrix.{key}") != expected:
            raise ValueError(f"matrix.{key} must equal {expected}")


def _validate_candidates(config: Mapping[str, Any]) -> None:
    candidates = _mapping(
        config["candidates"],
        {
            "train_sample_count",
            "id_validation_sample_count",
            "epochs",
            "checkpoint_epochs",
            "batch_size",
            "optimizer",
            "eligibility",
            "failure_policy",
            "capacity_matching",
            "model_contracts",
            "cells",
            "forbidden_historical_training_seeds",
        },
        name="candidates",
    )
    if _positive_integer(candidates["train_sample_count"], name="candidates.train_sample_count") != 2048:
        raise ValueError("fresh training count must equal 2048")
    if _positive_integer(candidates["id_validation_sample_count"], name="candidates.id_validation_sample_count") != 256:
        raise ValueError("fresh ID validation count must equal 256")
    epochs = _positive_integer(candidates["epochs"], name="candidates.epochs")
    checkpoints = _integer_list(
        candidates["checkpoint_epochs"],
        name="candidates.checkpoint_epochs",
        length=2,
    )
    if checkpoints[-1] != epochs or checkpoints[0] >= checkpoints[1]:
        raise ValueError("checkpoint epochs must be distinct mid/final epochs")
    _positive_integer(candidates["batch_size"], name="candidates.batch_size")
    optimizer = _mapping(
        candidates["optimizer"],
        {
            "name",
            "learning_rate",
            "learning_rate_overrides",
            "weight_decay",
            "scheduler",
        },
        name="candidates.optimizer",
    )
    if optimizer["name"] != "AdamW" or optimizer["scheduler"] != "none":
        raise ValueError("optimizer must remain the frozen AdamW/no-scheduler contract")
    base_learning_rate = _positive_number(
        optimizer["learning_rate"],
        name="optimizer.learning_rate",
    )
    overrides = _mapping(
        optimizer["learning_rate_overrides"],
        {"reaction_diffusion"},
        name="optimizer.learning_rate_overrides",
    )
    reaction_diffusion_overrides = _mapping(
        overrides["reaction_diffusion"],
        {"cno"},
        name="optimizer.learning_rate_overrides.reaction_diffusion",
    )
    rd_cno_learning_rate = _positive_number(
        reaction_diffusion_overrides["cno"],
        name="optimizer.learning_rate_overrides.reaction_diffusion.cno",
    )
    amendment = config["protocol_amendment"]
    if (
        base_learning_rate != amendment["previous_learning_rate"]
        or rd_cno_learning_rate != amendment["selected_learning_rate"]
    ):
        raise ValueError("optimizer rates disagree with the R061A amendment")
    weight_decay = _finite_number(optimizer["weight_decay"], name="optimizer.weight_decay")
    if weight_decay < 0.0:
        raise ValueError("optimizer.weight_decay must be nonnegative")

    eligibility = _mapping(
        candidates["eligibility"],
        {
            "data_scope",
            "require_finite_training_history",
            "require_finite_id_metrics",
            "require_hard_constraint",
            "maximum_id_relative_l2",
            "ood_metrics_allowed",
        },
        name="candidates.eligibility",
    )
    if eligibility["data_scope"] != "train_and_id_only":
        raise ValueError("candidate eligibility must be train/ID only")
    for key in (
        "require_finite_training_history",
        "require_finite_id_metrics",
        "require_hard_constraint",
    ):
        if not _exact_bool(eligibility[key], name=f"eligibility.{key}"):
            raise ValueError(f"eligibility.{key} must be true")
    if _exact_bool(eligibility["ood_metrics_allowed"], name="eligibility.ood_metrics_allowed"):
        raise ValueError("OOD metrics are forbidden for candidate eligibility")
    _positive_number(
        eligibility["maximum_id_relative_l2"],
        name="eligibility.maximum_id_relative_l2",
    )
    failure = _mapping(
        candidates["failure_policy"],
        {
            "replacement_rule",
            "silent_candidate_drop_allowed",
            "candidate_count_must_equal_eight",
        },
        name="candidates.failure_policy",
    )
    if failure["replacement_rule"] != "none_fail_entire_cell":
        raise ValueError("candidate replacement must fail the entire cell")
    if _exact_bool(
        failure["silent_candidate_drop_allowed"],
        name="failure_policy.silent_candidate_drop_allowed",
    ):
        raise ValueError("silent candidate drop is forbidden")
    if not _exact_bool(
        failure["candidate_count_must_equal_eight"],
        name="failure_policy.candidate_count_must_equal_eight",
    ):
        raise ValueError("every cell must retain exactly eight candidates")
    capacity = _mapping(
        candidates["capacity_matching"],
        {
            "metric",
            "reference_architecture",
            "maximum_relative_gap",
            "enforcement",
            "failure_policy",
        },
        name="candidates.capacity_matching",
    )
    if (
        capacity["metric"] != "real_scalar_dof"
        or capacity["reference_architecture"] != "fno"
        or _unit_interval(
            capacity["maximum_relative_gap"],
            name="capacity_matching.maximum_relative_gap",
        )
        != 0.02
        or capacity["enforcement"] != "before_any_training_run"
        or capacity["failure_policy"] != "fail_cross_architecture_protocol"
    ):
        raise ValueError("cross-architecture capacity-matching contract changed")

    contracts = _mapping(
        candidates["model_contracts"],
        set(EXPECTED_PDES),
        name="candidates.model_contracts",
    )
    expected_implementations = {
        ("burgers", "fno"): "fno2d_trajectory",
        ("burgers", "cno"): "cno1d_trajectory",
        ("reaction_diffusion", "fno"): "stationary_fno2d",
        ("reaction_diffusion", "cno"): "stationary_cno2d",
    }
    for pde in EXPECTED_PDES:
        per_pde = _mapping(
            contracts[pde],
            set(EXPECTED_ARCHITECTURES),
            name=f"model_contracts.{pde}",
        )
        for architecture in EXPECTED_ARCHITECTURES:
            model = per_pde[architecture]
            if not isinstance(model, dict) or not model:
                raise ValueError(f"model_contracts.{pde}.{architecture} must be a mapping")
            if model.get("implementation") != expected_implementations[(pde, architecture)]:
                raise ValueError(f"model implementation mismatch for {pde}/{architecture}")
            _string(
                model.get("implementation_gate"),
                name=f"model_contracts.{pde}.{architecture}.implementation_gate",
            )
            if model["implementation_gate"] != "existing_and_tested":
                raise ValueError(
                    f"model contract {pde}/{architecture} is not freeze-ready"
                )

    forbidden = _integer_list(
        candidates["forbidden_historical_training_seeds"],
        name="candidates.forbidden_historical_training_seeds",
    )
    cells = candidates["cells"]
    if not isinstance(cells, list) or len(cells) != 8:
        raise ValueError("candidates.cells must contain exactly eight cells")
    observed_cells: set[tuple[str, str, str]] = set()
    all_seeds: list[int] = []
    for index, raw_cell in enumerate(cells):
        cell = _mapping(
            raw_cell,
            {"pde", "architecture", "ensemble", "seeds"},
            name=f"candidates.cells[{index}]",
        )
        key = (
            _string(cell["pde"], name=f"cells[{index}].pde"),
            _string(cell["architecture"], name=f"cells[{index}].architecture"),
            _string(cell["ensemble"], name=f"cells[{index}].ensemble"),
        )
        if (
            key[0] not in EXPECTED_PDES
            or key[1] not in EXPECTED_ARCHITECTURES
            or key[2] not in EXPECTED_ENSEMBLES
            or key in observed_cells
        ):
            raise ValueError(f"candidate cell {key} is invalid or duplicated")
        observed_cells.add(key)
        all_seeds.extend(
            _integer_list(
                cell["seeds"],
                name=f"candidates.cells[{index}].seeds",
                length=4,
            )
        )
    expected_cells = {
        (pde, architecture, ensemble)
        for pde in EXPECTED_PDES
        for architecture in EXPECTED_ARCHITECTURES
        for ensemble in EXPECTED_ENSEMBLES
    }
    if observed_cells != expected_cells:
        raise ValueError("candidate cells do not form the planned Cartesian product")
    if len(all_seeds) != 32 or len(set(all_seeds)) != 32:
        raise ValueError("all 32 primary training seeds must be globally unique")
    if set(all_seeds) & set(forbidden):
        raise ValueError("fresh and historical training seeds overlap")


def _validate_inputs(config: Mapping[str, Any]) -> None:
    inputs = _mapping(
        config["inputs"],
        {
            "strata",
            "samples_per_stratum",
            "shared_across_cells_within_pde",
            "semantic_hash_excludes",
            "require_zero_semantic_overlap",
            "burgers",
            "reaction_diffusion",
        },
        name="inputs",
    )
    if _string_list(inputs["strata"], name="inputs.strata") != EXPECTED_STRATA:
        raise ValueError("fresh OOD strata do not match the frozen design")
    if _positive_integer(inputs["samples_per_stratum"], name="inputs.samples_per_stratum") != 80:
        raise ValueError("each fresh OOD stratum must contain 80 inputs")
    if not _exact_bool(
        inputs["shared_across_cells_within_pde"],
        name="inputs.shared_across_cells_within_pde",
    ):
        raise ValueError("fresh inputs must be paired across cells within each PDE")
    if _string_list(
        inputs["semantic_hash_excludes"],
        name="inputs.semantic_hash_excludes",
    ) != ("sample_id", "split"):
        raise ValueError("semantic hashes must exclude only sample_id and split")
    if not _exact_bool(
        inputs["require_zero_semantic_overlap"],
        name="inputs.require_zero_semantic_overlap",
    ):
        raise ValueError("fresh/historical semantic overlap must be forbidden")
    burgers = _mapping(
        inputs["burgers"],
        {"config_path", "root_seed", "historical_config_paths"},
        name="inputs.burgers",
    )
    _relative_repository_path(burgers["config_path"], name="inputs.burgers.config_path")
    if _positive_integer(burgers["root_seed"], name="inputs.burgers.root_seed") != 73160001:
        raise ValueError("Burgers fresh root seed changed")
    historical_paths = burgers["historical_config_paths"]
    if not isinstance(historical_paths, list) or not historical_paths:
        raise ValueError("Burgers historical config paths must be nonempty")
    for index, value in enumerate(historical_paths):
        _relative_repository_path(
            value,
            name=f"inputs.burgers.historical_config_paths[{index}]",
        )
    rd = _mapping(
        inputs["reaction_diffusion"],
        {
            "config_path",
            "root_seed",
            "forbidden_dev_root_seeds",
            "dev_descriptor_policy",
        },
        name="inputs.reaction_diffusion",
    )
    _relative_repository_path(
        rd["config_path"],
        name="inputs.reaction_diffusion.config_path",
    )
    root_seed = _positive_integer(
        rd["root_seed"],
        name="inputs.reaction_diffusion.root_seed",
    )
    forbidden = _integer_list(
        rd["forbidden_dev_root_seeds"],
        name="inputs.reaction_diffusion.forbidden_dev_root_seeds",
    )
    if root_seed in forbidden:
        raise ValueError("reaction-diffusion fresh root seed overlaps a dev seed")
    if (
        rd["dev_descriptor_policy"]
        != "unavailable_manufactured_analytic_cases_recorded_as_noncomparable"
    ):
        raise ValueError("reaction-diffusion dev descriptor policy changed")


def _validate_grids_and_losses(config: Mapping[str, Any]) -> None:
    grids = _mapping(config["grids"], set(EXPECTED_PDES), name="grids")
    burgers = _mapping(
        grids["burgers"],
        {
            "native_inference",
            "diagnostic",
            "common_space",
            "primary_adjacent_transition",
            "primary_stress_transition",
            "oracle_refinement",
            "physical_length",
            "physical_start_time",
            "physical_final_time",
            "physical_output_steps",
            "transfer",
        },
        name="grids.burgers",
    )
    diagnostic = _integer_list(burgers["diagnostic"], name="grids.burgers.diagnostic", length=4)
    if diagnostic != (48, 96, 192, 384):
        raise ValueError("Burgers diagnostic ladder changed")
    _strictly_increasing(diagnostic, name="Burgers diagnostic ladder")
    if (
        _positive_integer(burgers["native_inference"], name="burgers.native_inference") != diagnostic[0]
        or _positive_integer(burgers["common_space"], name="burgers.common_space") != diagnostic[-1]
        or _integer_list(burgers["primary_adjacent_transition"], name="burgers.primary_adjacent_transition", length=2) != (192, 384)
        or _integer_list(burgers["primary_stress_transition"], name="burgers.primary_stress_transition", length=2) != (48, 384)
        or _integer_list(burgers["oracle_refinement"], name="burgers.oracle_refinement", length=2) != (768, 1536)
        or burgers["transfer"] != "periodic_fourier_v1"
    ):
        raise ValueError("Burgers grid endpoints or transfer contract changed")
    _positive_number(burgers["physical_length"], name="burgers.physical_length")
    start = _finite_number(burgers["physical_start_time"], name="burgers.physical_start_time")
    final = _finite_number(burgers["physical_final_time"], name="burgers.physical_final_time")
    if final <= start:
        raise ValueError("Burgers final time must exceed start time")
    _positive_integer(burgers["physical_output_steps"], name="burgers.physical_output_steps")

    rd = _mapping(
        grids["reaction_diffusion"],
        {
            "native_interior",
            "diagnostic_interior",
            "complete_array_sizes",
            "common_interior",
            "primary_adjacent_transition",
            "primary_stress_transition",
            "oracle_refinement_interior",
            "physical_length",
            "transfer",
        },
        name="grids.reaction_diffusion",
    )
    interiors = _integer_list(
        rd["diagnostic_interior"],
        name="rd.diagnostic_interior",
        length=3,
    )
    complete = _integer_list(
        rd["complete_array_sizes"],
        name="rd.complete_array_sizes",
        length=3,
    )
    if interiors != (32, 64, 128) or complete != tuple(value + 2 for value in interiors):
        raise ValueError("reaction-diffusion interior/full-array grid contract changed")
    if (
        _positive_integer(rd["native_interior"], name="rd.native_interior") != 32
        or _positive_integer(rd["common_interior"], name="rd.common_interior") != 128
        or _integer_list(rd["primary_adjacent_transition"], name="rd.primary_adjacent_transition", length=2) != (64, 128)
        or _integer_list(rd["primary_stress_transition"], name="rd.primary_stress_transition", length=2) != (32, 128)
        or _integer_list(rd["oracle_refinement_interior"], name="rd.oracle_refinement_interior", length=2) != (255, 511)
        or rd["transfer"] != "rect_bivariate_spline_linear_v1"
    ):
        raise ValueError("reaction-diffusion grid endpoints or transfer contract changed")
    _positive_number(rd["physical_length"], name="rd.physical_length")

    losses = _mapping(config["losses"], set(EXPECTED_PDES), name="losses")
    burgers_losses = _mapping(
        losses["burgers"],
        {"primary", "secondary"},
        name="losses.burgers",
    )
    if burgers_losses["primary"].get("name") != "terminal_squared_l2":
        raise ValueError("Burgers primary loss must remain terminal squared L2")
    if not isinstance(burgers_losses["secondary"], list) or {
        item.get("name") for item in burgers_losses["secondary"]
    } != {
        "trajectory_integrated_squared_l2",
        "terminal_fourier_qoi_squared_l2",
    }:
        raise ValueError("Burgers secondary losses changed")
    rd_losses = _mapping(
        losses["reaction_diffusion"],
        {"primary", "secondary"},
        name="losses.reaction_diffusion",
    )
    if rd_losses["primary"].get("name") != "full_field_squared_l2":
        raise ValueError("reaction-diffusion primary loss must remain full-field squared L2")
    if (
        not isinstance(rd_losses["secondary"], list)
        or len(rd_losses["secondary"]) != 1
        or rd_losses["secondary"][0].get("name") != "dirichlet_sine_qoi_squared_l2"
        or rd_losses["secondary"][0].get("modes")
        != [[1, 1], [2, 1], [1, 2], [2, 2]]
    ):
        raise ValueError("reaction-diffusion secondary QoI contract changed")


def _validate_solvers_and_tolerances(config: Mapping[str, Any]) -> None:
    solvers = _mapping(
        config["solvers"],
        {
            "burgers_oracle",
            "burgers_diagnostic",
            "reaction_diffusion_oracle",
            "reaction_diffusion_diagnostic",
        },
        name="solvers",
    )
    for name, solver in solvers.items():
        if not isinstance(solver, dict) or not solver:
            raise ValueError(f"solvers.{name} must be a mapping")
        if solver.get("dtype") != "float64":
            raise ValueError(f"solvers.{name} must use float64")
        for key, value in solver.items():
            if "tolerance" in key or key in {"maximum_internal_step", "cfl_safety"}:
                _positive_number(value, name=f"solvers.{name}.{key}")
            if key.startswith("maximum_") and key.endswith("iterations"):
                _positive_integer(value, name=f"solvers.{name}.{key}")
        if "independent_recomputation" in solver and not _exact_bool(
            solver["independent_recomputation"],
            name=f"solvers.{name}.independent_recomputation",
        ):
            raise ValueError(f"solvers.{name} must require independent recomputation")

    tolerances = _mapping(
        config["tolerances"],
        {
            "diagnostic_label",
            "truth_label",
            "fragility_denominator",
            "near_tie",
            "deterministic_replay",
        },
        name="tolerances",
    )
    diagnostic = _mapping(
        tolerances["diagnostic_label"],
        {"formula", "absolute_floor", "relative_factor"},
        name="tolerances.diagnostic_label",
    )
    if diagnostic["formula"] != "absolute_floor+relative_factor*max(1,abs(gap_h),abs(gap_H))":
        raise ValueError("diagnostic label tolerance formula changed")
    _positive_number(diagnostic["absolute_floor"], name="diagnostic.absolute_floor")
    _positive_number(diagnostic["relative_factor"], name="diagnostic.relative_factor")
    truth = _mapping(
        tolerances["truth_label"],
        {"formula", "maximum_loss_error", "equality_is_tie"},
        name="tolerances.truth_label",
    )
    if truth["formula"] != "oracle_gap_error_bound_from_state_refinement":
        raise ValueError("truth label tolerance formula changed")
    _positive_number(truth["maximum_loss_error"], name="truth.maximum_loss_error")
    if not _exact_bool(truth["equality_is_tie"], name="truth.equality_is_tie"):
        raise ValueError("truth equality must be treated as a tie")
    fragility = _mapping(
        tolerances["fragility_denominator"],
        {"formula", "absolute_floor", "relative_factor"},
        name="tolerances.fragility_denominator",
    )
    if fragility["formula"] != "abs(gap_h)+absolute_floor+relative_factor*max(1,max_abs_pair_gap_h)":
        raise ValueError("fragility denominator formula changed")
    _positive_number(fragility["absolute_floor"], name="fragility.absolute_floor")
    _positive_number(fragility["relative_factor"], name="fragility.relative_factor")
    near_tie = _mapping(
        tolerances["near_tie"],
        {"definition", "quantile"},
        name="tolerances.near_tie",
    )
    if near_tie["definition"] != "bottom_decile_of_non_tie_absolute_margin_within_cell_loss_transition":
        raise ValueError("near-tie definition changed")
    if _unit_interval(near_tie["quantile"], name="near_tie.quantile") != 0.10:
        raise ValueError("near-tie quantile must remain 0.10")
    replay = _mapping(
        tolerances["deterministic_replay"],
        {"repetitions", "maximum_absolute_difference"},
        name="tolerances.deterministic_replay",
    )
    if _positive_integer(replay["repetitions"], name="replay.repetitions") < 2:
        raise ValueError("deterministic replay requires at least two repeats")
    _positive_number(
        replay["maximum_absolute_difference"],
        name="replay.maximum_absolute_difference",
    )


def _validate_decision_rules(config: Mapping[str, Any]) -> None:
    c1 = _mapping(
        config["c1"],
        {
            "claim",
            "evaluator",
            "primary_losses_only_for_main_verdict",
            "required_primary_cells",
            "maximum_top1_flips_per_primary_cell",
            "maximum_non_tie_pair_flip_rate_per_cell",
            "top1",
            "gap_discrepancy",
            "input_event_upper_bound",
            "discrepancy_refinement",
            "incomplete_domain_verdict",
            "sufficient_precision_failure_verdict",
        },
        name="c1",
    )
    if c1["claim"] != "fixed_candidate_diagnostic_convergence":
        raise ValueError("C1 claim changed")
    if c1["evaluator"] != "opproprank.confirmatory_statistics_v1":
        raise ValueError("C1 evaluator changed")
    if not _exact_bool(
        c1["primary_losses_only_for_main_verdict"],
        name="c1.primary_losses_only_for_main_verdict",
    ):
        raise ValueError("C1 main verdict must use primary losses")
    if _positive_integer(c1["required_primary_cells"], name="c1.required_primary_cells") != 8:
        raise ValueError("C1 requires all eight primary cells")
    if _nonnegative_integer(
        c1["maximum_top1_flips_per_primary_cell"],
        name="c1.maximum_top1_flips_per_primary_cell",
    ) != 0:
        raise ValueError("C1 top-1 tolerance must remain zero")
    if _unit_interval(
        c1["maximum_non_tie_pair_flip_rate_per_cell"],
        name="c1.maximum_non_tie_pair_flip_rate_per_cell",
    ) != 0.001:
        raise ValueError("C1 pair flip threshold changed")
    top1 = _mapping(
        c1["top1"],
        {
            "score_formula",
            "score_tolerance_formula",
            "winner_set",
            "descriptive_top1",
            "flip_event",
        },
        name="c1.top1",
    )
    if top1 != {
        "score_formula": (
            "weighted_squared_norm(diagnostic_task_estimate-"
            "candidate_task_output)"
        ),
        "score_tolerance_formula": (
            "absolute_floor+relative_factor*max(1,max_abs_score)"
        ),
        "winner_set": "all_candidates_within_score_tolerance_of_minimum",
        "descriptive_top1": "frozen_candidate_order_argmin",
        "flip_event": "disjoint_tolerance_winner_sets",
    }:
        raise ValueError("C1 top-1 construction changed")
    gap_discrepancy = _mapping(
        c1["gap_discrepancy"],
        {
            "pair_formula",
            "non_tie_reference",
            "pair_aggregation_within_input",
            "input_aggregation_within_cell",
            "quantile_method",
            "all_tie_input_policy",
            "minimum_valid_inputs_per_cell",
        },
        name="c1.gap_discrepancy",
    )
    if (
        gap_discrepancy["pair_formula"]
        != "abs(gap_H-gap_h)/max(abs(gap_h),diagnostic_label_tolerance_hH)"
        or gap_discrepancy["non_tie_reference"] != "either_endpoint_non_tie"
        or gap_discrepancy["pair_aggregation_within_input"] != "median"
        or _string_list(
            gap_discrepancy["input_aggregation_within_cell"],
            name="c1.gap_discrepancy.input_aggregation_within_cell",
        )
        != ("median", "p95")
        or gap_discrepancy["quantile_method"] != "linear"
        or gap_discrepancy["all_tie_input_policy"]
        != "exclude_from_discrepancy_only"
        or _positive_integer(
            gap_discrepancy["minimum_valid_inputs_per_cell"],
            name="c1.gap_discrepancy.minimum_valid_inputs_per_cell",
        )
        != 228
    ):
        raise ValueError("C1 normalized gap-discrepancy algorithm changed")
    event = _mapping(
        c1["input_event_upper_bound"],
        {"method", "confidence", "maximum", "denominator", "event"},
        name="c1.input_event_upper_bound",
    )
    if (
        event["method"] != "clopper_pearson_one_sided"
        or _unit_interval(event["confidence"], name="c1.event.confidence") != 0.95
        or _unit_interval(event["maximum"], name="c1.event.maximum") != 0.05
        or event["denominator"] != "all_240_deployment_inputs"
        or event["event"] != "at_least_one_non_tie_fixed_pair_flip"
    ):
        raise ValueError("C1 exact input-event bound changed")
    refinement = _mapping(
        c1["discrepancy_refinement"],
        {
            "statistics",
            "adjacent_transition_order",
            "comparison",
            "decline_rule",
            "minimum_cells_declining",
            "relative_increase_formula",
            "maximum_relative_increase_any_cell",
        },
        name="c1.discrepancy_refinement",
    )
    if _string_list(refinement["statistics"], name="c1.refinement.statistics") != ("median", "p95"):
        raise ValueError("C1 discrepancy statistics changed")
    transition_order = _mapping(
        refinement["adjacent_transition_order"],
        set(EXPECTED_PDES),
        name="c1.refinement.adjacent_transition_order",
    )
    if transition_order != {
        "burgers": [[48, 96], [96, 192], [192, 384]],
        "reaction_diffusion": [[32, 64], [64, 128]],
    }:
        raise ValueError("C1 adjacent transition order changed")
    if (
        refinement["comparison"]
        != "finest_adjacent_vs_immediately_previous_adjacent"
        or refinement["decline_rule"]
        != "finest_strictly_less_than_previous_for_both_statistics"
        or refinement["relative_increase_formula"]
        != "(finest-previous)/max(previous,diagnostic_absolute_floor)"
    ):
        raise ValueError("C1 refinement comparison algorithm changed")
    if _positive_integer(
        refinement["minimum_cells_declining"],
        name="c1.refinement.minimum_cells_declining",
    ) != 6:
        raise ValueError("C1 cell replication requirement changed")
    if _unit_interval(
        refinement["maximum_relative_increase_any_cell"],
        name="c1.refinement.maximum_relative_increase_any_cell",
        include_zero=True,
    ) != 0.20:
        raise ValueError("C1 maximum increase changed")
    if c1["incomplete_domain_verdict"] != "INCONCLUSIVE" or c1["sufficient_precision_failure_verdict"] != "NOT_SUPPORTED":
        raise ValueError("C1 verdict mapping changed")

    c2 = _mapping(
        config["c2"],
        {
            "claim",
            "evaluator",
            "outcome",
            "primary_transition_kind",
            "construction",
            "predictors",
            "bootstrap",
            "ranking_metrics",
            "event_support",
            "support_rule",
            "conditional_model",
            "event_gate_failure_verdict",
            "criteria_failure_verdict",
        },
        name="c2",
    )
    if (
        c2["claim"] != "rank_active_drift_adds_beyond_margin_only"
        or c2["evaluator"] != "opproprank.confirmatory_statistics_v1"
        or c2["outcome"] != "common_space_diagnostic_label_flip"
        or c2["primary_transition_kind"] != "stress"
    ):
        raise ValueError("C2 claim/outcome/transition changed")
    construction = _mapping(
        c2["construction"],
        {
            "source_artifact",
            "artifact_authorization",
            "implementation",
            "task_inner_product",
            "candidate_score",
            "pair_gap_orientation",
            "first_order_gap_drift",
            "fragility_denominator",
            "rank_active_fragility",
            "inverse_margin",
            "total_candidate_drift_norm",
            "directed_crossing",
            "diagnostic_flip",
        },
        name="c2.construction",
    )
    if construction != {
        "source_artifact": "hash_bound_truth_free_PRETRUTH_FROZEN",
        "artifact_authorization": (
            "expected_manifest_sha256_must_match_actual_bytes"
        ),
        "implementation": "construct_diagnostic_pair_table_v1",
        "task_inner_product": "positive_quadrature_weighted_euclidean",
        "candidate_score": (
            "weighted_squared_norm(diagnostic_task_estimate-"
            "candidate_task_output)"
        ),
        "pair_gap_orientation": "score_j-score_i_for_i_lt_j",
        "first_order_gap_drift": (
            "2*inner(y_i-y_j,eta_q)+2*inner(q-y_i,xi_i)-"
            "2*inner(q-y_j,xi_j)"
        ),
        "fragility_denominator": (
            "abs(gap_h)+absolute_floor+relative_factor*"
            "max(1,max_abs_pair_gap_h)"
        ),
        "rank_active_fragility": (
            "abs(first_order_gap_drift)/fragility_denominator"
        ),
        "inverse_margin": "1/fragility_denominator",
        "total_candidate_drift_norm": "sqrt(sum_i(norm(xi_i)^2))",
        "directed_crossing": (
            "-sign(gap_h)*first_order_gap_drift/fragility_denominator"
        ),
        "diagnostic_flip": (
            "tolerance_label(gap_h)!=tolerance_label(gap_H)"
        ),
    }:
        raise ValueError("C2 predictor construction changed")
    predictors = _mapping(
        c2["predictors"],
        {
            "primary",
            "baseline",
            "negative_control",
            "directed_crossing_secondary",
        },
        name="c2.predictors",
    )
    if (
        predictors["primary"] != "rank_active_fragility"
        or predictors["baseline"] != "inverse_margin"
        or predictors["negative_control"] != "total_candidate_drift_norm"
        or not _exact_bool(
            predictors["directed_crossing_secondary"],
            name="c2.predictors.directed_crossing_secondary",
        )
    ):
        raise ValueError("C2 predictor set changed")
    bootstrap = _mapping(
        c2["bootstrap"],
        {
            "cluster_key",
            "cluster_payload",
            "stratify_by",
            "sampling",
            "replicates",
            "seed",
            "confidence",
            "one_sided",
            "lower_quantile",
            "quantile_method",
            "minimum_valid_replicates",
        },
        name="c2.bootstrap",
    )
    if (
        _string_list(bootstrap["cluster_key"], name="c2.bootstrap.cluster_key")
        != ("pde", "input_id")
        or bootstrap["cluster_payload"]
        != "all_four_cells_and_all_28_pairs_for_that_pde_input"
        or _string_list(
            bootstrap["stratify_by"],
            name="c2.bootstrap.stratify_by",
        )
        != ("pde", "input_stratum")
        or bootstrap["sampling"]
        != "within_each_of_six_strata_sample_80_clusters_with_replacement"
        or _positive_integer(bootstrap["replicates"], name="c2.bootstrap.replicates") != 10000
        or _positive_integer(bootstrap["seed"], name="c2.bootstrap.seed") != 73190001
        or _unit_interval(bootstrap["confidence"], name="c2.bootstrap.confidence") != 0.95
        or not _exact_bool(bootstrap["one_sided"], name="c2.bootstrap.one_sided")
        or _unit_interval(
            bootstrap["lower_quantile"],
            name="c2.bootstrap.lower_quantile",
        )
        != 0.05
        or bootstrap["quantile_method"] != "linear"
        or _positive_integer(
            bootstrap["minimum_valid_replicates"],
            name="c2.bootstrap.minimum_valid_replicates",
        )
        != 9500
    ):
        raise ValueError("C2 clustered bootstrap contract changed")
    metrics = _mapping(
        c2["ranking_metrics"],
        {"auroc", "auprc", "cell_delta_auroc_undefined_policy"},
        name="c2.ranking_metrics",
    )
    auroc = _mapping(
        metrics["auroc"],
        {"estimator", "score_ties", "undefined_policy"},
        name="c2.ranking_metrics.auroc",
    )
    auprc = _mapping(
        metrics["auprc"],
        {"estimator", "score_ties", "undefined_policy"},
        name="c2.ranking_metrics.auprc",
    )
    if (
        auroc
        != {
            "estimator": "mann_whitney_probability",
            "score_ties": "half_credit",
            "undefined_policy": "invalid_replicate",
        }
        or auprc
        != {
            "estimator": "average_precision_at_distinct_score_thresholds",
            "score_ties": "grouped",
            "undefined_policy": "descriptive_nan",
        }
        or metrics["cell_delta_auroc_undefined_policy"] != "c2_inconclusive"
    ):
        raise ValueError("C2 AUROC/AUPRC execution rules changed")
    support = _mapping(
        c2["event_support"],
        {
            "minimum_pooled_flips",
            "minimum_distinct_flip_inputs",
            "minimum_cells_with_support",
            "minimum_flips_per_supported_cell",
        },
        name="c2.event_support",
    )
    expected_support = {
        "minimum_pooled_flips": 30,
        "minimum_distinct_flip_inputs": 15,
        "minimum_cells_with_support": 6,
        "minimum_flips_per_supported_cell": 3,
    }
    for key, expected in expected_support.items():
        if _positive_integer(support[key], name=f"c2.event_support.{key}") != expected:
            raise ValueError(f"C2 event-support {key} changed")
    rule = _mapping(
        c2["support_rule"],
        {
            "minimum_delta_auroc",
            "delta_auroc_lower_bound_strictly_positive",
            "minimum_cells_positive_delta",
            "minimum_allowed_cell_delta",
            "margin_conditioned_coefficient_lower_bound_strictly_positive",
            "negative_control_rule",
        },
        name="c2.support_rule",
    )
    if _finite_number(rule["minimum_delta_auroc"], name="c2.minimum_delta_auroc") != 0.02:
        raise ValueError("C2 pooled delta-AUROC threshold changed")
    if _positive_integer(rule["minimum_cells_positive_delta"], name="c2.minimum_cells_positive_delta") != 6:
        raise ValueError("C2 positive-cell requirement changed")
    if _finite_number(rule["minimum_allowed_cell_delta"], name="c2.minimum_allowed_cell_delta") != -0.02:
        raise ValueError("C2 worst-cell delta threshold changed")
    for key in (
        "delta_auroc_lower_bound_strictly_positive",
        "margin_conditioned_coefficient_lower_bound_strictly_positive",
    ):
        if not _exact_bool(rule[key], name=f"c2.support_rule.{key}"):
            raise ValueError(f"c2.support_rule.{key} must be true")
    if (
        rule["negative_control_rule"]
        != "point_auroc_primary_greater_than_or_equal_to_total_drift"
    ):
        raise ValueError("C2 negative-control comparison rule changed")
    conditional = _mapping(
        c2["conditional_model"],
        {
            "response",
            "active_predictor",
            "margin_adjustment",
            "margin_decile_edges",
            "margin_decile_assignment",
            "fixed_effect",
            "link",
            "estimator",
            "ridge_penalty",
            "penalized_terms",
            "maximum_iterations",
            "coefficient_tolerance",
            "nonconvergence_policy",
            "uncertainty",
        },
        name="c2.conditional_model",
    )
    if (
        conditional["response"] != "diagnostic_flip"
        or conditional["active_predictor"]
        != "within_cell_average_tie_percentile_of_abs_first_order_gap_drift"
        or conditional["margin_adjustment"]
        != "within_cell_absolute_margin_decile"
        or conditional["margin_decile_edges"] != "numpy_quantile_linear"
        or conditional["margin_decile_assignment"]
        != "right_closed_via_searchsorted_right_clipped_0_9"
        or conditional["fixed_effect"]
        != "cell_id_8_level_categorical_first_level_reference"
        or conditional["link"] != "logistic"
        or conditional["estimator"] != "ridge_irls"
        or _positive_number(
            conditional["ridge_penalty"],
            name="c2.conditional.ridge_penalty",
        )
        != 1.0e-6
        or conditional["penalized_terms"] != "all_except_intercept"
        or _positive_integer(
            conditional["maximum_iterations"],
            name="c2.conditional.maximum_iterations",
        )
        != 100
        or _positive_number(
            conditional["coefficient_tolerance"],
            name="c2.conditional.coefficient_tolerance",
        )
        != 1.0e-10
        or conditional["nonconvergence_policy"] != "invalid_replicate"
        or conditional["uncertainty"] != "stratified_input_cluster_bootstrap"
    ):
        raise ValueError("C2 conditional model changed")
    if c2["event_gate_failure_verdict"] != "INCONCLUSIVE" or c2["criteria_failure_verdict"] != "NOT_SUPPORTED":
        raise ValueError("C2 verdict mapping changed")


def _validate_outputs_and_prohibitions(config: Mapping[str, Any]) -> None:
    truth = _mapping(
        config["truth_covariant"],
        {"classification_values", "interpretation_values", "required_pair_fields"},
        name="truth_covariant",
    )
    if set(_string_list(truth["classification_values"], name="truth.classification_values")) != {
        "NO_FLIP",
        "DIAGNOSTIC_AND_TRUTH_FLIP",
        "DIAGNOSTIC_ONLY_FLIP",
        "TRUTH_ONLY_FLIP",
    }:
        raise ValueError("truth-covariant classification values changed")
    if set(_string_list(truth["interpretation_values"], name="truth.interpretation_values")) != {
        "TRACKS_TRUTH_AT_BOTH_ENDPOINTS",
        "CORRECTIVE_FLIP",
        "DEGRADING_FLIP",
        "WRONG_AT_BOTH_ENDPOINTS",
        "NO_DIAGNOSTIC_FLIP",
    }:
        raise ValueError("truth-covariant interpretation values changed")
    required_fields = set(
        _string_list(truth["required_pair_fields"], name="truth.required_pair_fields")
    )
    if not {
        "diagnostic_label_h",
        "diagnostic_label_H",
        "truth_label_h",
        "truth_label_H",
        "diagnostic_correct_h",
        "diagnostic_correct_H",
        "diagnostic_flip",
        "truth_flip",
        "classification",
        "flip_interpretation",
        "pair_margin_h",
        "pair_margin_H",
        "candidate_drift_norm",
    }.issubset(required_fields):
        raise ValueError("truth-covariant pair schema is incomplete")

    artifacts = _mapping(
        config["artifacts"],
        {
            "protocol_freeze_schema",
            "input_manifest_schema",
            "candidate_library_schema",
            "pretruth_diagnostic_schema",
            "pretruth_manifest_schema",
            "truth_bundle_schema",
            "adjudication_schema",
            "adjudication_manifest_schema",
            "required_final_tables",
            "failure_record_required",
            "sha256_manifest_required",
            "zero_silent_drop",
        },
        name="artifacts",
    )
    if artifacts["protocol_freeze_schema"] != FREEZE_SCHEMA:
        raise ValueError("protocol freeze artifact schema changed")
    if (
        artifacts["pretruth_diagnostic_schema"]
        != PRETRUTH_DIAGNOSTIC_SCHEMA
    ):
        raise ValueError("pretruth diagnostic schema changed")
    if artifacts["pretruth_manifest_schema"] != PRETRUTH_MANIFEST_SCHEMA:
        raise ValueError("pretruth artifact manifest schema changed")
    if artifacts["adjudication_schema"] != ADJUDICATION_SCHEMA:
        raise ValueError("adjudication schema changed")
    if (
        artifacts["adjudication_manifest_schema"]
        != ADJUDICATION_MANIFEST_SCHEMA
    ):
        raise ValueError("adjudication artifact manifest schema changed")
    required_tables = set(
        _string_list(artifacts["required_final_tables"], name="artifacts.required_final_tables")
    )
    if required_tables != {
        "fixed_candidate_convergence.csv",
        "reinference_drift.csv",
        "truth_covariant_flips.csv",
        "c1_adjudication.json",
        "c2_adjudication.json",
        "negative_results.json",
    }:
        raise ValueError("required final artifact tables changed")
    for key in ("failure_record_required", "sha256_manifest_required", "zero_silent_drop"):
        if not _exact_bool(artifacts[key], name=f"artifacts.{key}"):
            raise ValueError(f"artifacts.{key} must be true")

    execution = _mapping(
        config["execution"],
        {
            "require_clean_git_for_freeze",
            "require_cuda_for_training",
            "cpu_workers",
            "worker_thread_limit",
            "multiprocessing_start_method",
            "artifacts_root",
        },
        name="execution",
    )
    if not _exact_bool(
        execution["require_clean_git_for_freeze"],
        name="execution.require_clean_git_for_freeze",
    ):
        raise ValueError("formal protocol freeze must require a clean commit")
    if not _exact_bool(
        execution["require_cuda_for_training"],
        name="execution.require_cuda_for_training",
    ):
        raise ValueError("confirmatory training must require CUDA")
    _positive_integer(execution["cpu_workers"], name="execution.cpu_workers")
    if _positive_integer(execution["worker_thread_limit"], name="execution.worker_thread_limit") != 1:
        raise ValueError("worker thread limit must remain one")
    if execution["multiprocessing_start_method"] != "spawn":
        raise ValueError("multiprocessing start method must remain spawn")
    if not Path(_string(execution["artifacts_root"], name="execution.artifacts_root")).is_absolute():
        raise ValueError("execution.artifacts_root must be absolute")
    prohibitions = frozenset(
        _string_list(config["prohibitions"], name="prohibitions")
    )
    if prohibitions != REQUIRED_PROHIBITIONS:
        raise ValueError("protocol prohibitions are incomplete or changed")


def validate_fresh_validation_protocol(raw: Any) -> dict[str, Any]:
    config = _mapping(raw, TOP_LEVEL_KEYS, name="fresh validation protocol")
    if config["schema"] != CONFIG_SCHEMA:
        raise ValueError("fresh validation protocol schema mismatch")
    _validate_run(config)
    _validate_protocol_amendment(config)
    _validate_matrix(config)
    _validate_candidates(config)
    _validate_inputs(config)
    _validate_grids_and_losses(config)
    _validate_solvers_and_tolerances(config)
    _validate_decision_rules(config)
    _validate_outputs_and_prohibitions(config)
    training_seeds = {
        seed
        for cell in config["candidates"]["cells"]
        for seed in cell["seeds"]
    }
    auxiliary_seeds = {
        config["inputs"]["burgers"]["root_seed"],
        config["inputs"]["reaction_diffusion"]["root_seed"],
        config["c2"]["bootstrap"]["seed"],
        *config["inputs"]["reaction_diffusion"]["forbidden_dev_root_seeds"],
    }
    if len(
        {
            config["inputs"]["burgers"]["root_seed"],
            config["inputs"]["reaction_diffusion"]["root_seed"],
            config["c2"]["bootstrap"]["seed"],
        }
    ) != 3:
        raise ValueError("input-generator and bootstrap seeds must be distinct")
    if training_seeds & auxiliary_seeds:
        raise ValueError("training and auxiliary random-seed namespaces overlap")
    # The exact canonical hash closes over every protocol leaf, including
    # model/optimizer numbers, quadrature, solvers, tolerances, and schemas.
    observed_sha256 = canonical_sha256(config)
    if observed_sha256 != FROZEN_PROTOCOL_CANONICAL_SHA256:
        raise ValueError(
            "fresh validation protocol canonical SHA-256 mismatch; "
            "at least one frozen leaf changed"
        )
    return config


def load_fresh_validation_protocol_bytes(data: bytes) -> dict[str, Any]:
    if type(data) is not bytes:
        raise TypeError("fresh validation protocol snapshot must be bytes")
    raw = yaml.load(data.decode("utf-8"), Loader=_UniqueKeyLoader)
    return validate_fresh_validation_protocol(raw)


def load_fresh_validation_protocol(path: Path) -> dict[str, Any]:
    return load_fresh_validation_protocol_bytes(path.read_bytes())


def _normalized_float(value: Any, *, name: str) -> float:
    resolved = float(value)
    if not (-float("inf") < resolved < float("inf")):
        raise ValueError(f"{name} must be finite")
    return 0.0 if resolved == 0.0 else resolved


def _normalized_fourier_support(
    value: Any,
    *,
    name: str,
) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a Fourier coefficient sequence")
    coefficients = [
        _normalized_float(item, name=f"{name}[{index}]")
        for index, item in enumerate(value)
    ]
    if len(coefficients) > BURGERS_SEMANTIC_SUPPORT:
        if any(item != 0.0 for item in coefficients[BURGERS_SEMANTIC_SUPPORT:]):
            raise ValueError(
                f"{name} has nonzero modes beyond the canonical support "
                f"{BURGERS_SEMANTIC_SUPPORT}"
            )
        coefficients = coefficients[:BURGERS_SEMANTIC_SUPPORT]
    coefficients.extend(
        [0.0] * (BURGERS_SEMANTIC_SUPPORT - len(coefficients))
    )
    return coefficients


def _semantic_burgers_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize one physical Burgers input across descriptor supports."""

    coefficient_names = (
        "initial_sine",
        "initial_cosine",
        "forcing_sine",
        "forcing_cosine",
    )
    coefficients = {
        name: _normalized_fourier_support(value[name], name=name)
        for name in coefficient_names
    }
    modulation = _normalized_float(
        value["forcing_temporal_modulation"],
        name="forcing_temporal_modulation",
    )
    cycles = int(value["forcing_temporal_cycles"])
    if type(value["forcing_temporal_cycles"]) is not int or cycles < 1:
        raise ValueError("forcing_temporal_cycles must be a positive integer")
    phase = _normalized_float(
        value["forcing_temporal_phase"],
        name="forcing_temporal_phase",
    )
    forcing_is_zero = all(
        coefficient == 0.0
        for name in ("forcing_sine", "forcing_cosine")
        for coefficient in coefficients[name]
    )
    if forcing_is_zero or modulation == 0.0:
        modulation = 0.0
        cycles = 1
        phase = 0.0
    else:
        phase = phase % (2.0 * 3.141592653589793)
        phase = 0.0 if phase == 0.0 else phase
    return {
        "schema": BURGERS_SEMANTIC_SCHEMA,
        "pde": "periodic_viscous_burgers_v1",
        "domain": {
            "space_start": 0.0,
            "space_length": 6.283185307179586,
            "time_start": 0.0,
            "time_final": 0.2,
        },
        "viscosity": _normalized_float(value["viscosity"], name="viscosity"),
        **coefficients,
        "forcing_temporal_modulation": modulation,
        "forcing_temporal_cycles": cycles,
        "forcing_temporal_phase": phase,
    }


def _semantic_burgers_sha256(value: Mapping[str, Any]) -> str:
    return canonical_sha256(_semantic_burgers_payload(value))


def _split_audit(
    *,
    samples: Sequence[Any],
    semantic_hash: Any,
) -> dict[str, Any]:
    hashes = [semantic_hash(sample.to_dict()) for sample in samples]
    sample_ids = [sample.sample_id for sample in samples]
    if len(hashes) != len(set(hashes)):
        raise RuntimeError("input protocol contains semantic duplicates")
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("input protocol contains duplicate sample IDs")
    return {
        "count": len(samples),
        "semantic_hash_aggregate": canonical_sha256(hashes),
        "first_sample_id": sample_ids[0],
        "last_sample_id": sample_ids[-1],
        "first_semantic_sha256": hashes[0],
        "last_semantic_sha256": hashes[-1],
        "_hashes": hashes,
    }


def audit_fresh_input_generators(
    config: Mapping[str, Any],
    *,
    repository_root: Path,
    source_snapshots: Mapping[Path, FileSnapshot] | None = None,
) -> dict[str, Any]:
    """Materialize descriptor metadata and prove fresh/historical separation."""

    root = repository_root.resolve()
    snapshots = source_snapshots or {}

    def source_snapshot(path: Path, *, label: str) -> FileSnapshot:
        absolute = Path(os.path.abspath(os.fspath(path)))
        snapshot = snapshots.get(absolute)
        if snapshot is None:
            snapshot = _read_regular_file_snapshot(absolute, label=label)
        return snapshot

    inputs = config["inputs"]
    burger_path = root / _relative_repository_path(
        inputs["burgers"]["config_path"],
        name="inputs.burgers.config_path",
    )
    rd_path = root / _relative_repository_path(
        inputs["reaction_diffusion"]["config_path"],
        name="inputs.reaction_diffusion.config_path",
    )
    burger_snapshot = source_snapshot(
        burger_path,
        label="fresh Burgers data config",
    )
    rd_snapshot = source_snapshot(
        rd_path,
        label="fresh reaction-diffusion data config",
    )
    burgers = load_burgers_protocol_bytes(burger_snapshot.data)
    reaction_diffusion = load_reaction_diffusion_protocol_bytes(
        rd_snapshot.data
    )
    if burgers.root_seed != inputs["burgers"]["root_seed"]:
        raise RuntimeError("Burgers data config root seed differs from R061")
    if reaction_diffusion.root_seed != inputs["reaction_diffusion"]["root_seed"]:
        raise RuntimeError("reaction-diffusion data config root seed differs from R061")
    expected_splits = {"train", "id_validation", *EXPECTED_STRATA}
    burgers_split_names = {sample.split for sample in burgers.samples}
    rd_split_names = {sample.split for sample in reaction_diffusion.samples}
    if burgers_split_names != expected_splits:
        raise RuntimeError("Burgers data config split set differs from R061")
    if rd_split_names != expected_splits:
        raise RuntimeError("reaction-diffusion data config split set differs from R061")
    for name, expected_count in (("train", 2048), ("id_validation", 256)):
        if len(burgers.split(name)) != expected_count:
            raise RuntimeError(f"Burgers {name} count differs from R061")
        if len(reaction_diffusion.split(name)) != expected_count:
            raise RuntimeError(
                f"reaction-diffusion {name} count differs from R061"
            )

    fresh_burgers: dict[str, Any] = {}
    fresh_burgers_hashes: set[str] = set()
    fresh_rd: dict[str, Any] = {}
    fresh_rd_hashes: set[str] = set()
    for stratum in EXPECTED_STRATA:
        burger_audit = _split_audit(
            samples=burgers.split(stratum),
            semantic_hash=_semantic_burgers_sha256,
        )
        rd_audit = _split_audit(
            samples=reaction_diffusion.split(stratum),
            semantic_hash=reaction_diffusion_semantic_sha256,
        )
        if burger_audit["count"] != 80 or rd_audit["count"] != 80:
            raise RuntimeError("every fresh OOD stratum must materialize 80 inputs")
        fresh_burgers_hashes.update(burger_audit.pop("_hashes"))
        fresh_rd_hashes.update(rd_audit.pop("_hashes"))
        fresh_burgers[stratum] = burger_audit
        fresh_rd[stratum] = rd_audit
    if len(fresh_burgers_hashes) != 240 or len(fresh_rd_hashes) != 240:
        raise RuntimeError("fresh OOD semantic hashes are not unique")
    burgers_train_id_hashes = {
        _semantic_burgers_sha256(sample.to_dict())
        for name in ("train", "id_validation")
        for sample in burgers.split(name)
    }
    rd_train_id_hashes = {
        reaction_diffusion_semantic_sha256(sample.to_dict())
        for name in ("train", "id_validation")
        for sample in reaction_diffusion.split(name)
    }
    if len(burgers_train_id_hashes) != 2304:
        raise RuntimeError("Burgers train/ID descriptors are not semantically unique")
    if len(rd_train_id_hashes) != 2304:
        raise RuntimeError(
            "reaction-diffusion train/ID descriptors are not semantically unique"
        )
    if fresh_burgers_hashes & burgers_train_id_hashes:
        raise RuntimeError("fresh Burgers OOD inputs overlap fresh train/ID inputs")
    if fresh_rd_hashes & rd_train_id_hashes:
        raise RuntimeError(
            "fresh reaction-diffusion OOD inputs overlap fresh train/ID inputs"
        )

    historical_burgers_hashes: set[str] = set()
    historical_records: list[dict[str, Any]] = []
    for index, raw_path in enumerate(inputs["burgers"]["historical_config_paths"]):
        path = root / _relative_repository_path(
            raw_path,
            name=f"historical_config_paths[{index}]",
        )
        historical_snapshot = source_snapshot(
            path,
            label=f"historical Burgers data config {index}",
        )
        manifest = load_burgers_protocol_bytes(historical_snapshot.data)
        hashes = {
            _semantic_burgers_sha256(sample.to_dict())
            for sample in manifest.samples
        }
        historical_burgers_hashes.update(hashes)
        historical_records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "file_sha256": historical_snapshot.sha256,
                "config_sha256": manifest.config_sha256,
                "root_seed": manifest.root_seed,
                "sample_count": len(manifest.samples),
                "semantic_hash_count": len(hashes),
            }
        )
    fresh_historical_overlap = sorted(
        fresh_burgers_hashes & historical_burgers_hashes
    )
    all_new_burgers_hashes = fresh_burgers_hashes | burgers_train_id_hashes
    all_new_historical_overlap = sorted(
        all_new_burgers_hashes & historical_burgers_hashes
    )
    if fresh_historical_overlap:
        raise RuntimeError(
            "fresh Burgers inputs overlap historical inputs semantically"
        )
    if all_new_historical_overlap:
        raise RuntimeError(
            "new Burgers train/ID/OOD inputs overlap historical inputs semantically"
        )
    fresh_roots = {
        burgers.root_seed,
        reaction_diffusion.root_seed,
    }
    if fresh_roots & set(inputs["reaction_diffusion"]["forbidden_dev_root_seeds"]):
        raise RuntimeError("fresh root seeds overlap forbidden dev seeds")
    return {
        "schema": "fresh-validation-input-generator-audit-v1",
        "truth_materialized": False,
        "semantic_hash_excludes": ["sample_id", "split"],
        "burgers_semantic_schema": BURGERS_SEMANTIC_SCHEMA,
        "burgers_semantic_support": BURGERS_SEMANTIC_SUPPORT,
        "burgers": {
            "config_path": burger_path.relative_to(root).as_posix(),
            "config_file_sha256": burger_snapshot.sha256,
            "config_canonical_sha256": burgers.config_sha256,
            "root_seed": burgers.root_seed,
            "train_count": len(burgers.split("train")),
            "id_validation_count": len(burgers.split("id_validation")),
            "fresh_ood_count": len(fresh_burgers_hashes),
            "fresh_ood_semantic_hash_aggregate": canonical_sha256(
                sorted(fresh_burgers_hashes)
            ),
            "train_id_semantic_hash_aggregate": canonical_sha256(
                sorted(burgers_train_id_hashes)
            ),
            "strata": fresh_burgers,
            "historical_sources": historical_records,
            "historical_semantic_hash_count": len(historical_burgers_hashes),
            "fresh_train_id_overlap_count": 0,
            "fresh_historical_overlap_count": 0,
            "all_new_historical_overlap_count": 0,
        },
        "reaction_diffusion": {
            "config_path": rd_path.relative_to(root).as_posix(),
            "config_file_sha256": rd_snapshot.sha256,
            "config_canonical_sha256": reaction_diffusion.config_sha256,
            "root_seed": reaction_diffusion.root_seed,
            "train_count": len(reaction_diffusion.split("train")),
            "id_validation_count": len(
                reaction_diffusion.split("id_validation")
            ),
            "fresh_ood_count": len(fresh_rd_hashes),
            "fresh_ood_semantic_hash_aggregate": canonical_sha256(
                sorted(fresh_rd_hashes)
            ),
            "train_id_semantic_hash_aggregate": canonical_sha256(
                sorted(rd_train_id_hashes)
            ),
            "strata": fresh_rd,
            "forbidden_dev_root_seeds": list(
                inputs["reaction_diffusion"]["forbidden_dev_root_seeds"]
            ),
            "historical_dev_descriptor_policy": inputs[
                "reaction_diffusion"
            ]["dev_descriptor_policy"],
            "historical_dev_semantic_comparison_performed": False,
            "historical_dev_semantic_comparison_reason": (
                "development cases are analytic manufactured cases without "
                "comparable persisted input descriptors"
            ),
            "fresh_train_id_overlap_count": 0,
            "fresh_forbidden_root_overlap_count": 0,
        },
    }


def audit_model_contracts(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify parameter budgets and strict same-checkpoint grid retargeting."""

    import torch

    from opproprank.models import (
        CNO1dConfig,
        FNO2dConfig,
        build_cno1d_trajectory,
        build_fno2d,
        retarget_cno1d_trajectory,
        trainable_parameter_capacity,
    )
    from opproprank.stationary_models import (
        StationaryCNO2dConfig,
        StationaryFNO2dConfig,
        build_stationary_cno2d,
        build_stationary_fno2d,
        retarget_stationary_cno2d,
    )

    with torch.random.fork_rng():
        torch.manual_seed(73150001)
        raw = config["candidates"]["model_contracts"]
        burgers_fno_raw = raw["burgers"]["fno"]
        burgers_cno_raw = raw["burgers"]["cno"]
        rd_fno_raw = raw["reaction_diffusion"]["fno"]
        rd_cno_raw = raw["reaction_diffusion"]["cno"]
        burgers_fno = build_fno2d(
            FNO2dConfig(
                input_channels=burgers_fno_raw["input_channels"],
                width=burgers_fno_raw["width"],
                modes_time=burgers_fno_raw["modes_time"],
                modes_space=burgers_fno_raw["modes_space"],
                num_layers=burgers_fno_raw["num_layers"],
                projection_width=burgers_fno_raw["projection_width"],
                enforce_initial_condition=burgers_fno_raw[
                    "enforce_initial_condition"
                ],
            )
        ).eval()
        burgers_cno = build_cno1d_trajectory(
            CNO1dConfig(
                input_channels=burgers_cno_raw["input_channels"],
                spatial_size=burgers_cno_raw["native_spatial_size"],
                layer_count=burgers_cno_raw["layer_count"],
                residual_blocks=burgers_cno_raw["residual_blocks"],
                neck_blocks=burgers_cno_raw["neck_blocks"],
                channel_multiplier=burgers_cno_raw["channel_multiplier"],
                padding_mode=burgers_cno_raw["padding_mode"],
                use_batch_norm=burgers_cno_raw["use_batch_norm"],
                enforce_initial_condition=burgers_cno_raw[
                    "enforce_initial_condition"
                ],
            )
        ).eval()
        rd_fno = build_stationary_fno2d(
            StationaryFNO2dConfig(
                input_channels=rd_fno_raw["input_channels"],
                width=rd_fno_raw["width"],
                modes_x=rd_fno_raw["modes_x"],
                modes_y=rd_fno_raw["modes_y"],
                num_layers=rd_fno_raw["num_layers"],
                projection_width=rd_fno_raw["projection_width"],
                enforce_zero_boundary=rd_fno_raw["enforce_zero_boundary"],
            )
        ).eval()
        rd_cno = build_stationary_cno2d(
            StationaryCNO2dConfig(
                input_channels=rd_cno_raw["input_channels"],
                native_interior_size=rd_cno_raw["native_interior_size"],
                layer_count=rd_cno_raw["layer_count"],
                residual_blocks=rd_cno_raw["residual_blocks"],
                neck_blocks=rd_cno_raw["neck_blocks"],
                channel_multiplier=rd_cno_raw["channel_multiplier"],
                padding_mode=rd_cno_raw["padding_mode"],
                use_batch_norm=rd_cno_raw["use_batch_norm"],
                enforce_zero_boundary=rd_cno_raw["enforce_zero_boundary"],
            )
        ).eval()
        models = {
            "burgers": {"fno": burgers_fno, "cno": burgers_cno},
            "reaction_diffusion": {"fno": rd_fno, "cno": rd_cno},
        }
        capacities: dict[str, dict[str, dict[str, int]]] = {}
        gaps: dict[str, float] = {}
        threshold = float(
            config["candidates"]["capacity_matching"][
                "maximum_relative_gap"
            ]
        )
        for pde in EXPECTED_PDES:
            capacities[pde] = {
                architecture: trainable_parameter_capacity(
                    models[pde][architecture]
                )
                for architecture in EXPECTED_ARCHITECTURES
            }
            reference = capacities[pde]["fno"]["real_scalar_dof"]
            compared = capacities[pde]["cno"]["real_scalar_dof"]
            gap = abs(compared - reference) / reference
            gaps[pde] = float(gap)
            if gap > threshold:
                raise RuntimeError(
                    f"{pde} FNO/CNO real-scalar parameter-budget gap "
                    f"{gap} exceeds {threshold}"
                )

        def state_schema(module: torch.nn.Module) -> dict[str, Any]:
            records = [
                {
                    "key": name,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "device": str(tensor.device),
                }
                for name, tensor in module.state_dict().items()
            ]
            return {
                "records": records,
                "canonical_sha256": canonical_sha256(records),
            }

        def state_dict_exact(
            first: torch.nn.Module,
            second: torch.nn.Module,
        ) -> bool:
            first_state = first.state_dict()
            second_state = second.state_dict()
            return (
                list(first_state) == list(second_state)
                and all(
                    first_state[name].shape == second_state[name].shape
                    and first_state[name].dtype == second_state[name].dtype
                    and first_state[name].device == second_state[name].device
                    and torch.equal(first_state[name], second_state[name])
                    for name in first_state
                )
                and first.training == second.training
            )

        retarget_checks: dict[str, bool] = {}
        burgers_targets: dict[int, torch.nn.Module] = {}
        for spatial_size in config["grids"]["burgers"]["diagnostic"]:
            target = retarget_cno1d_trajectory(
                burgers_cno,
                spatial_size=spatial_size,
            )
            burgers_targets[spatial_size] = target
            prefix = f"burgers_cno_48_to_{spatial_size}"
            retarget_checks[f"{prefix}_strict_state_schema_dtype_device"] = (
                state_dict_exact(burgers_cno, target)
            )
            retarget_checks[f"{prefix}_capacity_invariant"] = (
                trainable_parameter_capacity(burgers_cno)
                == trainable_parameter_capacity(target)
            )
        rd_targets: dict[int, torch.nn.Module] = {}
        for interior_size in config["grids"]["reaction_diffusion"][
            "diagnostic_interior"
        ]:
            target = retarget_stationary_cno2d(
                rd_cno,
                interior_size=interior_size,
            )
            rd_targets[interior_size] = target
            prefix = f"reaction_diffusion_cno_32_to_{interior_size}"
            retarget_checks[f"{prefix}_strict_state_schema_dtype_device"] = (
                state_dict_exact(rd_cno, target)
            )
            retarget_checks[f"{prefix}_capacity_invariant"] = (
                trainable_parameter_capacity(rd_cno)
                == trainable_parameter_capacity(target)
            )
        burgers_fp64 = retarget_cno1d_trajectory(
            burgers_cno,
            spatial_size=48,
        ).double().eval()
        burgers_fp64_target = retarget_cno1d_trajectory(
            burgers_fp64,
            spatial_size=96,
        )
        retarget_checks[
            "burgers_cno_fp64_dtype_device_training_mode_preserved"
        ] = state_dict_exact(burgers_fp64, burgers_fp64_target)
        rd_fp64 = retarget_stationary_cno2d(
            rd_cno,
            interior_size=32,
        ).double().eval()
        rd_fp64_target = retarget_stationary_cno2d(
            rd_fp64,
            interior_size=64,
        )
        retarget_checks[
            "reaction_diffusion_cno_fp64_dtype_device_training_mode_preserved"
        ] = state_dict_exact(rd_fp64, rd_fp64_target)
        del burgers_fp64, burgers_fp64_target, rd_fp64, rd_fp64_target
        if not all(retarget_checks.values()):
            raise RuntimeError("same-checkpoint CNO retarget contract failed")

        runtime_checks: dict[str, bool] = {}
        with torch.no_grad():
            for spatial_size in config["grids"]["burgers"]["diagnostic"]:
                fno_input = torch.zeros(1, 21, spatial_size, 5)
                cno_reference = next(
                    burgers_targets[spatial_size].parameters()
                )
                cno_input = torch.zeros(
                    1,
                    21,
                    spatial_size,
                    5,
                    dtype=cno_reference.dtype,
                    device=cno_reference.device,
                )
                fno_output = burgers_fno(fno_input)
                cno_output = burgers_targets[spatial_size](cno_input)
                for architecture, output in (
                    ("fno", fno_output),
                    ("cno", cno_output),
                ):
                    prefix = (
                        f"burgers_{architecture}_grid_{spatial_size}"
                    )
                    runtime_checks[f"{prefix}_shape"] = (
                        tuple(output.shape) == (1, 21, spatial_size)
                    )
                    runtime_checks[f"{prefix}_initial_exact"] = (
                        torch.count_nonzero(output[:, 0]).item() == 0
                    )
                    runtime_checks[f"{prefix}_finite"] = bool(
                        torch.isfinite(output).all().item()
                    )
            for interior_size in config["grids"]["reaction_diffusion"][
                "diagnostic_interior"
            ]:
                complete_size = interior_size + 2
                fno_input = torch.zeros(
                    1,
                    complete_size,
                    complete_size,
                    6,
                )
                cno_reference = next(rd_targets[interior_size].parameters())
                cno_input = torch.zeros(
                    1,
                    complete_size,
                    complete_size,
                    6,
                    dtype=cno_reference.dtype,
                    device=cno_reference.device,
                )
                fno_output = rd_fno(fno_input)
                cno_output = rd_targets[interior_size](cno_input)
                for architecture, output in (
                    ("fno", fno_output),
                    ("cno", cno_output),
                ):
                    prefix = (
                        f"reaction_diffusion_{architecture}_grid_"
                        f"{interior_size}"
                    )
                    runtime_checks[f"{prefix}_shape"] = (
                        tuple(output.shape)
                        == (1, complete_size, complete_size)
                    )
                    runtime_checks[f"{prefix}_boundary_exact"] = (
                        torch.count_nonzero(output[:, [0, -1], :]).item()
                        == 0
                        and torch.count_nonzero(
                            output[:, :, [0, -1]]
                        ).item()
                        == 0
                    )
                    runtime_checks[f"{prefix}_finite"] = bool(
                        torch.isfinite(output).all().item()
                    )
            replay_input = torch.zeros(
                1,
                130,
                130,
                6,
                dtype=next(rd_targets[128].parameters()).dtype,
            )
            runtime_checks["reaction_diffusion_cno_128_exact_replay"] = (
                torch.equal(
                    rd_targets[128](replay_input),
                    rd_targets[128](replay_input),
                )
            )
        if not all(runtime_checks.values()):
            raise RuntimeError("protocol-grid model runtime contract failed")
        return {
            "schema": "fresh-validation-model-contract-audit-v2",
            "capacity_claim": "real_parameter_budget_matching_only",
            "capacity_nonclaim": (
                "parameter matching does not establish equal functional "
                "capacity or inductive bias"
            ),
            "metric": "real_scalar_dof",
            "maximum_relative_gap": threshold,
            "model_config_canonical_sha256": {
                pde: {
                    architecture: canonical_sha256(raw[pde][architecture])
                    for architecture in EXPECTED_ARCHITECTURES
                }
                for pde in EXPECTED_PDES
            },
            "state_schemas": {
                "burgers_cno": state_schema(burgers_cno),
                "reaction_diffusion_cno": state_schema(rd_cno),
            },
            "capacities": capacities,
            "relative_gaps": gaps,
            "retarget_checks": retarget_checks,
            "runtime_checks": runtime_checks,
            "all_passed": True,
        }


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
    ).stdout
    return {
        "commit": commit,
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
    }


def _json_bytes(value: Any) -> bytes:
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


def _prepare_output_directory(path: Path) -> Path:
    absolute = Path(os.path.abspath(os.fspath(path)))
    _assert_no_symlink_components_frozen(absolute)
    if absolute.exists():
        status = os.lstat(absolute)
        if not stat.S_ISDIR(status.st_mode):
            raise ValueError("output path exists and is not a directory")
        if any(absolute.iterdir()):
            raise ValueError("output directory must be empty")
    else:
        absolute.mkdir(parents=True)
        _assert_no_symlink_components_frozen(absolute)
        status = os.lstat(absolute)
        if not stat.S_ISDIR(status.st_mode):
            raise ValueError("created output path is not a directory")
    return absolute


def _source_paths(
    *,
    repository_root: Path,
    config: Mapping[str, Any],
    config_path: Path,
) -> list[Path]:
    referenced_paths = [
        repository_root
        / _relative_repository_path(
            config["inputs"]["burgers"]["config_path"],
            name="inputs.burgers.config_path",
        ),
        repository_root
        / _relative_repository_path(
            config["inputs"]["reaction_diffusion"]["config_path"],
            name="inputs.reaction_diffusion.config_path",
        ),
    ]
    referenced_paths.extend(
        repository_root
        / _relative_repository_path(
            value,
            name=f"inputs.burgers.historical_config_paths[{index}]",
        )
        for index, value in enumerate(
            config["inputs"]["burgers"]["historical_config_paths"]
        )
    )
    paths = [
        config_path,
        *referenced_paths,
        repository_root / "src/opproprank/fresh_protocol.py",
        repository_root / "src/opproprank/data.py",
        repository_root / "src/opproprank/reaction_diffusion_data.py",
        repository_root / "src/opproprank/models.py",
        repository_root / "src/opproprank/stationary_models.py",
        repository_root / "src/opproprank/confirmatory_statistics.py",
        repository_root / "src/opproprank/frozen.py",
        repository_root / "scripts/freeze_fresh_validation_protocol.py",
        repository_root / "tests/test_fresh_protocol.py",
        repository_root / "tests/test_reaction_diffusion_data.py",
        repository_root / "tests/test_stationary_models.py",
        repository_root / "tests/test_confirmatory_statistics.py",
    ]
    result: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        absolute = Path(os.path.abspath(os.fspath(path)))
        try:
            absolute.relative_to(repository_root)
        except ValueError as error:
            raise ValueError(
                f"source path lies outside repository root: {absolute}"
            ) from error
        if absolute in seen:
            continue
        seen.add(absolute)
        result.append(absolute)
    return result


def _snapshot_sources(
    *,
    repository_root: Path,
    config: Mapping[str, Any],
    config_snapshot: FileSnapshot,
) -> dict[Path, FileSnapshot]:
    snapshots: dict[Path, FileSnapshot] = {}
    for path in _source_paths(
        repository_root=repository_root,
        config=config,
        config_path=config_snapshot.path,
    ):
        snapshot = (
            config_snapshot
            if path == config_snapshot.path
            else _read_regular_file_snapshot(path, label="R061 source")
        )
        snapshots[path] = snapshot
    return snapshots


def _source_manifest(
    *,
    repository_root: Path,
    config: Mapping[str, Any],
    snapshots: Mapping[Path, FileSnapshot],
) -> dict[str, Any]:
    records = [
        {
            "path": snapshot.path.relative_to(repository_root).as_posix(),
            "sha256": snapshot.sha256,
            "bytes": snapshot.size,
            "device": snapshot.device,
            "inode": snapshot.inode,
            "mtime_ns": snapshot.mtime_ns,
            "ctime_ns": snapshot.ctime_ns,
        }
        for snapshot in snapshots.values()
    ]
    return {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "files": records,
        "aggregate_sha256": canonical_sha256(records),
        "protocol_canonical_sha256": canonical_sha256(config),
    }


def _assert_snapshots_unchanged(
    snapshots: Mapping[Path, FileSnapshot],
) -> None:
    for path, expected in snapshots.items():
        observed = _read_regular_file_snapshot(
            path,
            label="R061 source revalidation",
        )
        if observed != expected:
            raise RuntimeError(
                f"R061 source changed after its initial snapshot: {path}"
            )


def _assert_git_unchanged(
    repository_root: Path,
    expected: Mapping[str, Any],
) -> None:
    observed = _git_state(repository_root)
    if observed != dict(expected):
        raise RuntimeError(
            "git commit or worktree state changed during R061 freeze"
        )


def _artifact_file_records(
    payloads: Mapping[str, bytes],
) -> list[dict[str, Any]]:
    return [
        {
            "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        for name, data in payloads.items()
    ]


def _publish_payloads(
    output_directory: Path,
    payloads: Mapping[str, bytes],
) -> None:
    for name, data in payloads.items():
        _safe_atomic_write_bytes_frozen(output_directory / name, data)


def _write_failure_record(output: Path, value: Mapping[str, Any]) -> None:
    try:
        _safe_atomic_write_bytes_frozen(
            output / "failure.json",
            _json_bytes(value),
        )
    except (OSError, ValueError):
        pass


def _make_read_only(output_directory: Path) -> None:
    for path in output_directory.iterdir():
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    output_directory.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def freeze_fresh_validation_protocol(
    *,
    config_path: Path,
    output_directory: Path,
    repository_root: Path,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Validate and freeze R061 without touching fresh truth."""

    if type(allow_dirty) is not bool:
        raise TypeError("allow_dirty must be an exact Boolean")
    output = _prepare_output_directory(output_directory)
    try:
        root = Path(os.path.abspath(os.fspath(repository_root)))
        _assert_no_symlink_components_frozen(root)
        root_status = os.lstat(root)
        if not stat.S_ISDIR(root_status.st_mode):
            raise ValueError("repository root must be a non-symlink directory")
        config_absolute = Path(os.path.abspath(os.fspath(config_path)))
        config_snapshot = _read_regular_file_snapshot(
            config_absolute,
            label="fresh validation protocol",
        )
        config = load_fresh_validation_protocol_bytes(config_snapshot.data)
        snapshots = _snapshot_sources(
            repository_root=root,
            config=config,
            config_snapshot=config_snapshot,
        )
        git = _git_state(root)
        if (
            config["execution"]["require_clean_git_for_freeze"]
            and git["dirty"]
            and not allow_dirty
        ):
            raise RuntimeError(
                "formal R061 freeze requires a clean git worktree; "
                "use --allow-dirty only for a non-evidentiary sanity run"
            )
        input_audit = audit_fresh_input_generators(
            config,
            repository_root=root,
            source_snapshots=snapshots,
        )
        model_audit = audit_model_contracts(config)
        sources = _source_manifest(
            repository_root=root,
            config=config,
            snapshots=snapshots,
        )
        frozen_at = datetime.now(timezone.utc).isoformat()
        freeze = {
            "schema": FREEZE_SCHEMA,
            "status": (
                "R061_PROTOCOL_SANITY_PASSED"
                if allow_dirty
                else "R061_PROTOCOL_FROZEN"
            ),
            "frozen_at_utc": frozen_at,
            "state": {
                "protocol_frozen": not allow_dirty,
                "fresh_input_generators_frozen": not allow_dirty,
                "full_input_descriptors_materialized": False,
                "candidate_libraries_trained": False,
                "pretruth_diagnostics_frozen": False,
                "pretruth_frozen": False,
                "fresh_truth_materialized": False,
            },
            "evidence_eligibility": {
                "sanity_prefix_only": allow_dirty,
                "protocol_confirmatory_eligible": not allow_dirty,
                "ranking_claim_eligible": False,
                "reason": (
                    "dirty_worktree_sanity_prefix"
                    if allow_dirty
                    else "protocol_only_no_candidates_or_pretruth_arrays"
                ),
            },
            "git": git,
            "protocol": {
                "path": config_snapshot.path.relative_to(root).as_posix(),
                "file_sha256": config_snapshot.sha256,
                "canonical_sha256": canonical_sha256(config),
                "value": config,
            },
            "derived_counts": {
                "pdes": 2,
                "candidate_bundle_cells": 8,
                "primary_training_runs": 32,
                "candidates_per_cell": 8,
                "fresh_inputs_per_pde": 240,
                "total_fresh_inputs": 480,
                "pair_records_per_input_per_cell": 28,
            },
            "input_generator_audit": input_audit,
            "model_contract_audit": model_audit,
            "source_manifest_sha256": canonical_sha256(sources),
            "fresh_ood_truth_accessed": False,
        }
        summary = {
            "schema": "fresh-validation-protocol-freeze-summary-v1",
            "status": freeze["status"],
            "output_directory": str(output),
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "protocol_sha256": freeze["protocol"]["canonical_sha256"],
            "source_manifest_sha256": freeze["source_manifest_sha256"],
            "fresh_ood_truth_accessed": False,
            "fresh_input_counts": {
                "burgers": input_audit["burgers"]["fresh_ood_count"],
                "reaction_diffusion": input_audit["reaction_diffusion"][
                    "fresh_ood_count"
                ],
            },
            "historical_overlap_counts": {
                "burgers": input_audit["burgers"][
                    "fresh_historical_overlap_count"
                ],
                "reaction_diffusion_root_seed": input_audit[
                    "reaction_diffusion"
                ]["fresh_forbidden_root_overlap_count"],
            },
            "model_capacity_relative_gaps": model_audit["relative_gaps"],
            "same_checkpoint_retarget_checks": model_audit[
                "retarget_checks"
            ],
            "protocol_grid_runtime_checks": model_audit["runtime_checks"],
            "model_state_schema_sha256": {
                name: value["canonical_sha256"]
                for name, value in model_audit["state_schemas"].items()
            },
            "pretruth_frozen": False,
            "next_gate": (
                "train ID-only candidate libraries, materialize complete "
                "input manifests, then freeze all pretruth diagnostics"
            ),
        }
        payloads = {
            "protocol_frozen.json": _json_bytes(freeze),
            "input_generator_audit.json": _json_bytes(input_audit),
            "model_contract_audit.json": _json_bytes(model_audit),
            "source_manifest.json": _json_bytes(sources),
            "summary.json": _json_bytes(summary),
        }
        artifact_files = _artifact_file_records(payloads)
        manifest = {
            "schema": ARTIFACT_MANIFEST_SCHEMA,
            "files": artifact_files,
            "aggregate_sha256": canonical_sha256(artifact_files),
            "publication_rule": (
                "artifact_manifest.json is written atomically only after "
                "all payloads and source/git revalidation succeed"
            ),
        }
        # Validate source and git identity immediately before publication.
        _assert_snapshots_unchanged(snapshots)
        _assert_git_unchanged(root, git)
        _publish_payloads(output, payloads)
        # A source mutation during payload publication invalidates the run;
        # no success manifest is emitted in that case.
        _assert_snapshots_unchanged(snapshots)
        _assert_git_unchanged(root, git)
        _safe_atomic_write_bytes_frozen(
            output / "artifact_manifest.json",
            _json_bytes(manifest),
        )
        if not allow_dirty:
            _make_read_only(output)
        return summary
    except Exception as error:
        failure = {
            "schema": "fresh-validation-protocol-freeze-failure-v1",
            "status": "FAILED",
            "stage": "r061_protocol_freeze",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "fresh_ood_truth_accessed": False,
        }
        _write_failure_record(output, failure)
        raise


__all__ = [
    "ARTIFACT_MANIFEST_SCHEMA",
    "CONFIG_SCHEMA",
    "FREEZE_SCHEMA",
    "FROZEN_PROTOCOL_CANONICAL_SHA256",
    "audit_fresh_input_generators",
    "audit_model_contracts",
    "canonical_sha256",
    "file_sha256",
    "freeze_fresh_validation_protocol",
    "load_fresh_validation_protocol",
    "load_fresh_validation_protocol_bytes",
    "validate_fresh_validation_protocol",
]
