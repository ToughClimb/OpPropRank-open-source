#!/usr/bin/env python3
"""Run the R011--R013 Burgers selector smoke.

This is a mechanism and plumbing smoke, not evidence about FNO or OOD
performance. With no ``input.bundle_path`` it creates a small manufactured
bundle in memory. A real NPZ bundle can be supplied later without changing the
selector implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import yaml

from opproprank.burgers import PeriodicFourierGrid, TimeGrid, solve_burgers_truth
from opproprank.selectors import (
    DISCRETE_RESIDUAL_CONTRACT,
    FULL_RESIDUAL_PRODUCT_NORM,
    NORMALIZED_REGRET_EPSILON,
    NORMALIZED_REGRET_DENOMINATOR_POLICY,
    PAIRWISE_ACCURACY_TIE_POLICY,
    TRUTH_LOSS_TIE_TOLERANCE_POLICY,
    PredictionBundle,
    evaluate_selection_records,
    load_prediction_bundle,
    load_selection_bundle,
    run_bundle_selectors,
    save_prediction_bundle,
)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("selector smoke config must contain a mapping")
    return config


def _canonical_sha256(value: Any) -> str:
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _manufactured_bundle(config: Mapping[str, Any]) -> PredictionBundle:
    seed = int(config["seed"])
    sample_count = _positive_integer(config["num_samples"], "num_samples")
    candidate_count = _positive_integer(
        config["num_candidates"], "num_candidates"
    )
    num_points = _positive_integer(config["num_points"], "num_points")
    num_steps = _positive_integer(config["num_time_steps"], "num_time_steps")
    physical_length = float(config["physical_length"])
    physical_final_time = float(config["physical_final_time"])
    perturbation_scale = float(config["candidate_perturbation_scale"])
    if (
        not np.isfinite(physical_length)
        or physical_length <= 0.0
        or not np.isfinite(physical_final_time)
        or physical_final_time <= 0.0
        or not np.isfinite(perturbation_scale)
        or perturbation_scale <= 0.0
    ):
        raise ValueError("manufactured physical scales must be finite and positive")

    rng = np.random.default_rng(seed)
    grid = PeriodicFourierGrid(
        num_points=num_points,
        physical_length=physical_length,
    )
    time_grid = TimeGrid.uniform(
        physical_final_time=physical_final_time,
        num_physical_steps=num_steps,
    )
    x = grid.physical_points
    normalized_time = time_grid.normalized[:, None]
    initial_states = np.empty((sample_count, num_points), dtype=np.float64)
    viscosities = np.empty(sample_count, dtype=np.float64)
    forcing = np.empty(
        (sample_count, time_grid.physical.size, num_points),
        dtype=np.float64,
    )
    truth = np.empty_like(forcing)
    candidates = np.empty(
        (
            sample_count,
            candidate_count,
            time_grid.physical.size,
            num_points,
        ),
        dtype=np.float64,
    )
    descriptors: list[dict[str, Any]] = []

    for sample_index in range(sample_count):
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        viscosity = 0.035 + 0.01 * sample_index
        initial = (
            (0.28 + 0.02 * sample_index) * np.sin(x + phase)
            + 0.08 * np.cos(2.0 * x - 0.5 * phase)
        )
        forcing_amplitude = 0.025 + 0.005 * sample_index

        def forcing_function(
            physical_time: float,
            spatial_points: np.ndarray,
            *,
            amplitude: float = forcing_amplitude,
            local_phase: float = phase,
        ) -> np.ndarray:
            envelope = np.cos(
                2.0 * np.pi * physical_time / physical_final_time + local_phase
            )
            return amplitude * envelope * np.sin(spatial_points)

        forcing_values = np.stack(
            [
                forcing_function(float(physical_time), x)
                for physical_time in time_grid.physical
            ],
            axis=0,
        )
        truth_trajectory = solve_burgers_truth(
            initial,
            viscosity=viscosity,
            time_grid=time_grid,
            grid=grid,
            forcing=forcing_function,
            max_internal_physical_step=float(config["truth_max_internal_step"]),
        )
        initial_states[sample_index] = initial
        viscosities[sample_index] = viscosity
        forcing[sample_index] = forcing_values
        truth[sample_index] = truth_trajectory
        descriptors.append(
            {
                "generator": "manufactured-burgers-selector-smoke",
                "sample_seed": seed,
                "sample_index": sample_index,
                "viscosity": viscosity,
                "phase": phase,
                "forcing_amplitude": forcing_amplitude,
                "truth_role": "final_evaluation_only",
            }
        )

        for candidate_index in range(candidate_count):
            signed_scale = perturbation_scale * (
                candidate_index + 1
            ) * (-1.0 if candidate_index % 2 else 1.0)
            spatial_mode = 1 + (candidate_index % 4)
            perturbation = signed_scale * (
                (0.5 + normalized_time)
                * np.sin(spatial_mode * x + 0.3 * candidate_index)[None, :]
                + 0.2
                * normalized_time
                * np.cos((spatial_mode + 1) * x)[None, :]
            )
            candidates[sample_index, candidate_index] = (
                truth_trajectory + perturbation
            )

    return PredictionBundle(
        sample_ids=tuple(
            f"synthetic-{sample_index:04d}"
            for sample_index in range(sample_count)
        ),
        candidate_ids=tuple(
            f"manufactured-candidate-{candidate_index:03d}"
            for candidate_index in range(candidate_count)
        ),
        candidate_trajectories=candidates,
        physical_times=time_grid.physical,
        physical_length=physical_length,
        initial_states=initial_states,
        viscosities=viscosities,
        input_descriptors=tuple(descriptors),
        forcing_trajectories=forcing,
        truth_trajectories=truth,
        physical_times_source="in_memory_manufactured",
        physical_length_source="in_memory_manufactured",
    )


def _selection_fingerprint(records: list[dict[str, Any]]) -> str:
    frozen = [
        {
            "sample_id": record["sample_id"],
            "method": record["method"],
            "selected_candidate_id": record["selected_candidate_id"],
            "scores": record["scores"],
            "ordering": record["ordering"],
            "reference_policy": record["reference_policy"],
            "comparison_rank": record["comparison_rank"],
            "linearized_correction_solves": record[
                "linearized_correction_solves"
            ],
            "selection_problem_sha256": record[
                "selection_problem_sha256"
            ],
        }
        for record in records
    ]
    return _canonical_sha256(frozen)


def run_smoke(
    config: Mapping[str, Any],
    *,
    bundle_override: Path | None = None,
    write_synthetic_bundle: Path | None = None,
) -> dict[str, Any]:
    input_options = config["input"]
    synthetic_options = config["synthetic"]
    selector_options = config["selector"]
    residual_options = config["residual"]
    evaluation_options = config.get("evaluation")
    required_evaluation_keys = {
        "truth_solver_loss_error_bound",
        "selector_score_tie_tolerance",
        "normalized_regret_epsilon",
    }
    if not isinstance(evaluation_options, Mapping):
        raise ValueError(
            "config must define an evaluation mapping with explicit "
            "truth_solver_loss_error_bound, selector_score_tie_tolerance, "
            "and normalized_regret_epsilon"
        )
    missing_evaluation_keys = sorted(
        required_evaluation_keys - set(evaluation_options)
    )
    if missing_evaluation_keys:
        raise ValueError(
            "evaluation config is missing required keys: "
            + ", ".join(missing_evaluation_keys)
        )
    if residual_options != {
        "include_initial_condition": True,
        "product_norm": FULL_RESIDUAL_PRODUCT_NORM,
    }:
        raise ValueError(
            "smoke residual contract must retain IC and use the frozen product norm"
        )
    configured_path = input_options.get("bundle_path")
    bundle_path = bundle_override or (
        None if configured_path in (None, "") else Path(str(configured_path))
    )
    allow_truth_evaluation = bool(
        input_options.get("allow_truth_for_final_evaluation", False)
    )
    truth_solver_loss_error_bound = float(
        evaluation_options["truth_solver_loss_error_bound"]
    )
    selector_score_tie_tolerance = float(
        evaluation_options["selector_score_tie_tolerance"]
    )
    configured_normalized_regret_epsilon = float(
        evaluation_options["normalized_regret_epsilon"]
    )
    if configured_normalized_regret_epsilon != NORMALIZED_REGRET_EPSILON:
        raise ValueError(
            "evaluation.normalized_regret_epsilon must equal the frozen "
            f"value {NORMALIZED_REGRET_EPSILON}"
        )
    configured_physical_fallback = input_options.get("runtime_contract")
    if configured_physical_fallback is not None and not isinstance(
        configured_physical_fallback,
        Mapping,
    ):
        raise ValueError("input.runtime_contract must be a mapping or null")

    def fallback_value(name: str) -> float | None:
        if configured_physical_fallback is None:
            return None
        return float(configured_physical_fallback[name])

    deferred_manufactured_evaluation_bundle: PredictionBundle | None = None
    if bundle_path is None:
        if not bool(synthetic_options.get("enabled", False)):
            raise ValueError("no prediction bundle supplied and synthetic smoke disabled")
        deferred_manufactured_evaluation_bundle = _manufactured_bundle(
            synthetic_options
        )
        selection_bundle = (
            deferred_manufactured_evaluation_bundle.selection_view()
        )
        bundle_source = "in_memory_manufactured"
        if write_synthetic_bundle is not None:
            save_prediction_bundle(
                deferred_manufactured_evaluation_bundle,
                write_synthetic_bundle,
            )
    else:
        selection_bundle = load_selection_bundle(
            bundle_path,
            physical_length=fallback_value("physical_length"),
            physical_start_time=(
                0.0
                if configured_physical_fallback is None
                else float(
                    configured_physical_fallback["physical_time_start"]
                )
            ),
            physical_final_time=fallback_value("physical_time_final"),
        )
        maximum_samples = input_options.get("maximum_smoke_samples")
        if maximum_samples is not None:
            selection_bundle = selection_bundle.first_samples(
                _positive_integer(
                    maximum_samples,
                    "input.maximum_smoke_samples",
                )
            )
        bundle_source = str(bundle_path)

    # External truth has not been indexed or materialized at this point.
    records = run_bundle_selectors(
        selection_bundle,
        methods=tuple(selector_options["methods"]),
        reference_policy=str(selector_options["reference_policy"]),
        relative_tolerance=float(selector_options["relative_tolerance"]),
        maximum_iterations=int(selector_options["maximum_iterations"]),
    )
    serialized_records = [record.to_dict() for record in records]
    output: dict[str, Any] = {
        "run_kind": "R011-R013 selector smoke",
        "evidence_scope": (
            (
                "synthetic/manufactured plumbing only"
                if bundle_path is None
                else "ID development integration smoke only"
            )
            + "; no FNO/OOD performance claim"
        ),
        "bundle_source": bundle_source,
        "sample_count": selection_bundle.sample_count,
        "candidate_count": selection_bundle.candidate_count,
        "selection_config_sha256": _canonical_sha256(selector_options),
        "selection_fingerprint_sha256": _selection_fingerprint(
            serialized_records
        ),
        "truth_used_by_selection": False,
        "selection_input_truth_present": (
            selection_bundle.truth_trajectories is not None
        ),
        "resolved_physical_contract": {
            "physical_length": selection_bundle.physical_length,
            "physical_time_start": float(
                selection_bundle.physical_times[0]
            ),
            "physical_time_final": float(
                selection_bundle.physical_times[-1]
            ),
            "physical_time_point_count": int(
                selection_bundle.physical_times.size
            ),
            "physical_times_source": (
                selection_bundle.physical_times_source
            ),
            "physical_length_source": (
                selection_bundle.physical_length_source
            ),
        },
        "configured_physical_contract_fallback": (
            None
            if configured_physical_fallback is None
            else dict(configured_physical_fallback)
        ),
        "configured_physical_contract_fallback_used": (
            selection_bundle.physical_times_source.startswith(
                "configured_fallback"
            )
            or selection_bundle.physical_length_source.startswith(
                "configured_fallback"
            )
        ),
        "residual_contract": {
            "blocks": DISCRETE_RESIDUAL_CONTRACT,
            **dict(residual_options),
        },
        "runtime_contract": {
            "runtime_seconds": (
                "selector_only;excludes_post_correction_nonlinear_defect"
            ),
            "post_correction_nonlinear_defect_runtime_seconds": (
                "diagnostic_only;excluded_from_runtime_seconds"
            ),
        },
        "evaluation_metric_contract": {
            "top1_correct": "selected_candidate_is_in_oracle_truth_loss_tie_set",
            "truth_solver_loss_error_bound": (
                truth_solver_loss_error_bound
            ),
            "truth_loss_tie_tolerance_policy": (
                TRUTH_LOSS_TIE_TOLERANCE_POLICY
            ),
            "selector_score_tie_tolerance": (
                selector_score_tie_tolerance
            ),
            "selector_score_tie_tolerance_policy": (
                "absolute_score_difference_at_most_configured_tolerance"
            ),
            "normalized_regret": "absolute_regret/normalized_regret_denominator",
            "normalized_regret_epsilon": NORMALIZED_REGRET_EPSILON,
            "normalized_regret_denominator_policy": (
                NORMALIZED_REGRET_DENOMINATOR_POLICY
            ),
            "pairwise_accuracy_tie_policy": (
                PAIRWISE_ACCURACY_TIE_POLICY
            ),
        },
        "records": serialized_records,
    }
    if (
        allow_truth_evaluation
    ):
        if bundle_path is None:
            if deferred_manufactured_evaluation_bundle is None:
                raise RuntimeError("manufactured evaluation bundle is missing")
            evaluation_bundle = deferred_manufactured_evaluation_bundle
        else:
            evaluation_bundle = load_prediction_bundle(
                bundle_path,
                allow_truth_for_evaluation=True,
                physical_length=fallback_value("physical_length"),
                physical_start_time=(
                    0.0
                    if configured_physical_fallback is None
                    else float(
                        configured_physical_fallback[
                            "physical_time_start"
                        ]
                    )
                ),
                physical_final_time=fallback_value(
                    "physical_time_final"
                ),
            )
            maximum_samples = input_options.get("maximum_smoke_samples")
            if maximum_samples is not None:
                evaluation_bundle = evaluation_bundle.first_samples(
                    _positive_integer(
                        maximum_samples,
                        "input.maximum_smoke_samples",
                    )
                )
        if evaluation_bundle.truth_trajectories is None:
            output["evaluation_phase"] = "truth_absent"
            output["evaluation_runtime_seconds"] = None
            return output
        output["evaluation_phase"] = "after_selection_fingerprint"
        evaluation_start = time.perf_counter()
        output["evaluation"] = list(
            evaluate_selection_records(
                evaluation_bundle,
                records,
                truth_solver_loss_error_bound=(
                    truth_solver_loss_error_bound
                ),
                selector_score_tie_tolerance=(
                    selector_score_tie_tolerance
                ),
            )
        )
        output["evaluation_runtime_seconds"] = (
            time.perf_counter() - evaluation_start
        )
    else:
        output["evaluation_phase"] = "not_requested_or_truth_absent"
        output["evaluation_runtime_seconds"] = None
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/burgers_selector_smoke.yaml"),
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="Optional NPZ predictions bundle overriding input.bundle_path",
    )
    parser.add_argument(
        "--write-synthetic-bundle",
        type=Path,
        help="Optionally persist the generated manufactured NPZ bundle",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write JSON output instead of printing it",
    )
    args = parser.parse_args()

    result = run_smoke(
        _load_config(args.config),
        bundle_override=args.bundle,
        write_synthetic_bundle=args.write_synthetic_bundle,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
