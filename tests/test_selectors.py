from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import copy
import json
import os
import runpy

import numpy as np
import pytest

import opproprank.selectors as selectors
from opproprank.burgers import (
    burgers_defect,
    LinearizedCorrection,
    PeriodicFourierGrid,
    TimeGrid,
)
from opproprank.selectors import (
    DISCRETE_RESIDUAL_CONTRACT,
    FULL_RESIDUAL_PRODUCT_NORM,
    NORMALIZED_REGRET_EPSILON,
    NORMALIZED_REGRET_DENOMINATOR_POLICY,
    PAIRWISE_ACCURACY_TIE_POLICY,
    SELECTOR_SCORE_TIE_TOLERANCE,
    TRUTH_LOSS_TIE_TOLERANCE_POLICY,
    PredictionBundle,
    TruthLeakageError,
    evaluate_selection_records,
    full_residual_scores,
    load_prediction_bundle,
    load_selection_bundle,
    run_bundle_selectors,
    save_prediction_bundle,
    terminal_comparison_subspace,
    terminal_metric,
)


TRUTH_SOLVER_LOSS_ERROR_BOUND = 1.0e-10
FORMAL_R010_V2_BUNDLE = Path(
    os.environ.get("OPPROPRANK_ARTIFACT_ROOT", "artifacts")
) / (
    "r010_fno_smoke/"
    "r010_fno_smoke_20260730T055521Z_3c9a95a1bb9a_afc744185656/"
    "id_prediction_bundle_v2.npz"
)
RUNNER_PATH = Path(__file__).parents[1] / "scripts" / (
    "run_burgers_selector_smoke.py"
)
SMOKE_CONFIG_PATH = Path(__file__).parents[1] / "configs" / (
    "burgers_selector_smoke.yaml"
)


def _constant_bundle(
    candidate_values: list[float],
    *,
    initial_value: float,
    truth_value: float | None = None,
    candidate_ids: tuple[str, ...] | None = None,
) -> PredictionBundle:
    time_count = 3
    space_count = 8
    trajectories = np.stack(
        [
            np.full((time_count, space_count), value, dtype=np.float64)
            for value in candidate_values
        ],
        axis=0,
    )[None, ...]
    truth = (
        None
        if truth_value is None
        else np.full(
            (1, time_count, space_count),
            truth_value,
            dtype=np.float64,
        )
    )
    ids = candidate_ids or tuple(
        f"candidate-{index}" for index in range(len(candidate_values))
    )
    return PredictionBundle(
        sample_ids=("sample-0",),
        candidate_ids=ids,
        candidate_trajectories=trajectories,
        physical_times=np.array([0.0, 0.05, 0.1]),
        physical_length=2.0 * np.pi,
        initial_states=np.full((1, space_count), initial_value),
        viscosities=np.array([0.0]),
        input_descriptors=(
            {
                "kind": "constant-manufactured",
                "initial_value": initial_value,
            },
        ),
        truth_trajectories=truth,
    )


def _patch_exact_correction(
    monkeypatch: pytest.MonkeyPatch,
    target_value: float,
) -> None:
    def fake_solve(reference_trajectory: np.ndarray, **_: object) -> LinearizedCorrection:
        reference = np.asarray(reference_trajectory, dtype=np.float64)
        target = np.full_like(reference, target_value)
        return LinearizedCorrection(
            trajectory=target - reference,
            iterations_per_step=tuple(1 for _ in range(reference.shape[0] - 1)),
            relative_linear_residual=0.0,
        )

    monkeypatch.setattr(selectors, "solve_linearized_correction", fake_solve)


def _ordered_candidate_ids(
    record: selectors.SelectionRecord,
    candidate_ids: tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(candidate_ids[index] for index in record.ordering)


def test_terminal_metric_and_rank_deficient_comparison_geometry() -> None:
    bundle = _constant_bundle([0.0, 1.0, 2.0], initial_value=0.0)
    trajectories = bundle.candidate_trajectories[0]
    grid = PeriodicFourierGrid(num_points=8)

    geometry = terminal_comparison_subspace(trajectories, grid=grid)

    assert geometry.rank == 1
    np.testing.assert_allclose(
        terminal_metric(grid),
        grid.physical_spacing * np.eye(grid.num_points),
    )
    np.testing.assert_allclose(
        geometry.basis.T @ geometry.metric @ geometry.basis,
        np.eye(1),
        atol=1e-12,
    )


def test_full_residual_baseline_cannot_omit_initial_condition() -> None:
    bundle = _constant_bundle([0.0, 1.0], initial_value=1.0)
    grid = PeriodicFourierGrid(num_points=8)
    time_grid = TimeGrid.from_physical(bundle.physical_times)
    trajectories = bundle.candidate_trajectories[0]

    complete = full_residual_scores(
        trajectories,
        initial_state=bundle.initial_states[0],
        viscosity=0.0,
        time_grid=time_grid,
        grid=grid,
    )
    missing_initial = full_residual_scores(
        trajectories,
        initial_state=bundle.initial_states[0],
        viscosity=0.0,
        time_grid=time_grid,
        grid=grid,
        include_initial_condition=False,
    )

    assert np.array_equal(np.argsort(complete, kind="stable"), [1, 0])
    np.testing.assert_allclose(missing_initial, [0.0, 0.0], atol=1e-14)
    record = run_bundle_selectors(
        bundle,
        methods=("full_residual",),
    )[0]
    assert record.selected_candidate_id == "candidate-1"
    assert record.residual_includes_initial_condition
    assert record.discrete_residual_contract == DISCRETE_RESIDUAL_CONTRACT
    assert record.residual_norm_contract == FULL_RESIDUAL_PRODUCT_NORM


def test_full_residual_product_norm_is_stable_under_time_refinement() -> None:
    grid = PeriodicFourierGrid(num_points=8)
    initial = np.zeros(grid.num_points)
    coarse_times = np.array([0.0, 0.5, 1.0])
    refined_times = np.linspace(0.0, 1.0, 5)
    coarse_trajectory = np.broadcast_to(
        coarse_times[:, None],
        (coarse_times.size, grid.num_points),
    )
    refined_trajectory = np.broadcast_to(
        refined_times[:, None],
        (refined_times.size, grid.num_points),
    )

    coarse = full_residual_scores(
        coarse_trajectory[None, ...],
        initial_state=initial,
        viscosity=0.0,
        time_grid=TimeGrid.from_physical(coarse_times),
        grid=grid,
    )
    refined = full_residual_scores(
        refined_trajectory[None, ...],
        initial_state=initial,
        viscosity=0.0,
        time_grid=TimeGrid.from_physical(refined_times),
        grid=grid,
    )

    np.testing.assert_allclose(coarse, refined, atol=1e-13)
    np.testing.assert_allclose(coarse, [2.0 * np.pi], atol=1e-13)


def test_vectorized_full_residual_matches_candidate_loop() -> None:
    rng = np.random.default_rng(2701)
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.uniform(physical_final_time=0.2, num_physical_steps=4)
    trajectories = rng.normal(size=(5, time_grid.physical.size, grid.num_points))
    initial = rng.normal(size=grid.num_points)
    forcing = rng.normal(size=(time_grid.physical.size, grid.num_points))
    vectorized = full_residual_scores(
        trajectories,
        initial_state=initial,
        viscosity=0.017,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
    )
    scalar = []
    for trajectory in trajectories:
        defect = burgers_defect(
            trajectory,
            initial_state=initial,
            viscosity=0.017,
            time_grid=time_grid,
            grid=grid,
            forcing=forcing,
        )
        scalar.append(
            grid.physical_spacing
            * (
                defect.initial @ defect.initial
                + np.sum(
                    time_grid.physical_steps[:, None]
                    * defect.interior
                    * defect.interior
                )
            )
        )
    np.testing.assert_allclose(vectorized, scalar, rtol=2.0e-15, atol=2.0e-12)


def test_csr_p_uses_positive_linearized_correction_sign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _constant_bundle([0.0, 1.0, 3.0], initial_value=0.1)
    _patch_exact_correction(monkeypatch, target_value=0.1)

    record = run_bundle_selectors(bundle, methods=("csr_p",))[0]

    assert record.selected_candidate_id == "candidate-0"
    reference = np.mean(bundle.candidate_trajectories[0], axis=0)
    correct_correction = np.full_like(reference, 0.1) - reference
    wrong_terminal = reference[-1] - correct_correction[-1]
    geometry = terminal_comparison_subspace(
        bundle.candidate_trajectories[0],
        grid=PeriodicFourierGrid(num_points=8),
    )
    anchor = bundle.candidate_trajectories[0, 0, -1]
    wrong_centered = (
        geometry.basis.T
        @ geometry.metric
        @ (wrong_terminal - anchor)
    )
    wrong_scores = selectors._anchor_relative_scores(
        wrong_centered,
        bundle.candidate_trajectories[0, :, -1],
        geometry,
    )
    assert int(np.argmin(wrong_scores)) == 2


def test_single_candidate_is_supported_by_every_selector() -> None:
    bundle = _constant_bundle([0.25], initial_value=0.25)

    records = run_bundle_selectors(bundle)

    assert {record.method for record in records} == {
        "full_residual",
        "csp_full",
        "csp_proj",
        "csr_p",
    }
    for record in records:
        assert record.selected_index == 0
        assert record.ordering.tolist() == [0]
        assert record.scores.shape == (1,)
        assert record.runtime_seconds >= 0.0
    by_method = {record.method: record for record in records}
    assert by_method["csp_proj"].comparison_rank == 0
    assert by_method["csr_p"].comparison_rank == 0
    assert (
        by_method["full_residual"].post_correction_nonlinear_defect_scores
        is None
    )
    assert (
        by_method["full_residual"].post_correction_nonlinear_defect_runtime_seconds
        is None
    )
    assert by_method["full_residual"].linearized_correction_solves == 0
    assert by_method["csp_full"].linearized_correction_solves == 1
    assert by_method["csp_proj"].linearized_correction_solves == 1
    assert by_method["csr_p"].linearized_correction_solves == 1


def test_candidate_permutation_invariance_for_all_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ("zero", "one", "three")
    bundle = _constant_bundle(
        [0.0, 1.0, 3.0],
        initial_value=0.2,
        candidate_ids=ids,
    )
    _patch_exact_correction(monkeypatch, target_value=0.2)
    reference = run_bundle_selectors(bundle)

    permutation = np.array([2, 0, 1])
    permuted = PredictionBundle(
        sample_ids=bundle.sample_ids,
        candidate_ids=tuple(ids[index] for index in permutation),
        candidate_trajectories=bundle.candidate_trajectories[:, permutation],
        physical_times=bundle.physical_times,
        physical_length=bundle.physical_length,
        initial_states=bundle.initial_states,
        viscosities=bundle.viscosities,
        input_descriptors=bundle.input_descriptors,
    )
    repeated = run_bundle_selectors(permuted)

    reference_by_method = {record.method: record for record in reference}
    repeated_by_method = {record.method: record for record in repeated}
    for method in selectors.SELECTOR_METHODS:
        first = reference_by_method[method]
        second = repeated_by_method[method]
        assert first.selected_candidate_id == second.selected_candidate_id == "zero"
        assert _ordered_candidate_ids(first, bundle.candidate_ids) == (
            _ordered_candidate_ids(second, permuted.candidate_ids)
        )
    assert repeated_by_method["csr_p"].reference_policy == "candidate_mean"


def test_truth_is_guarded_during_selection_and_used_only_for_evaluation(
    tmp_path: Path,
) -> None:
    bundle = _constant_bundle(
        [0.0, 1.0, 3.0],
        initial_value=0.2,
        truth_value=0.2,
    )
    with pytest.raises(TruthLeakageError):
        run_bundle_selectors(bundle, methods=("full_residual",))

    path = tmp_path / "predictions.npz"
    save_prediction_bundle(bundle, path)
    with pytest.raises(TruthLeakageError):
        load_prediction_bundle(path)

    selection_bundle = load_selection_bundle(path)
    assert selection_bundle.truth_trajectories is None
    records = run_bundle_selectors(
        selection_bundle,
        methods=("full_residual",),
    )
    evaluation_bundle = load_prediction_bundle(
        path,
        allow_truth_for_evaluation=True,
    )
    evaluations = evaluate_selection_records(
        evaluation_bundle,
        records,
        truth_solver_loss_error_bound=TRUTH_SOLVER_LOSS_ERROR_BOUND,
    )

    assert selection_bundle.truth_trajectories is None
    assert evaluations[0]["selected_candidate_id"] == "candidate-0"
    assert evaluations[0]["top1_correct"]
    assert evaluations[0]["absolute_regret"] == pytest.approx(0.0)
    assert evaluations[0]["normalized_regret"] == pytest.approx(0.0)
    assert evaluations[0]["pairwise_accuracy"] == pytest.approx(1.0)
    assert evaluation_bundle.input_descriptors == bundle.input_descriptors


def test_final_evaluation_freezes_zero_oracle_and_pairwise_tie_policies() -> None:
    zero_oracle_bundle = _constant_bundle(
        [0.0, 1.0],
        initial_value=1.0,
        truth_value=0.0,
    )
    deliberately_wrong = run_bundle_selectors(
        zero_oracle_bundle.selection_view(),
        methods=("full_residual",),
    )[0]
    assert deliberately_wrong.selected_candidate_id == "candidate-1"
    zero_oracle_evaluation = evaluate_selection_records(
        zero_oracle_bundle,
        (deliberately_wrong,),
        truth_solver_loss_error_bound=TRUTH_SOLVER_LOSS_ERROR_BOUND,
    )[0]

    assert not zero_oracle_evaluation["top1_correct"]
    assert zero_oracle_evaluation["oracle_loss"] == pytest.approx(0.0)
    expected_median = np.pi
    assert zero_oracle_evaluation["median_candidate_loss"] == pytest.approx(
        expected_median
    )
    assert zero_oracle_evaluation["normalized_regret_denominator"] == pytest.approx(
        expected_median + NORMALIZED_REGRET_EPSILON
    )
    assert zero_oracle_evaluation["normalized_regret"] == pytest.approx(
        zero_oracle_evaluation["absolute_regret"]
        / (expected_median + NORMALIZED_REGRET_EPSILON)
    )
    assert zero_oracle_evaluation["normalized_regret_epsilon"] == (
        NORMALIZED_REGRET_EPSILON
    )
    assert zero_oracle_evaluation["normalized_regret_denominator_policy"] == (
        NORMALIZED_REGRET_DENOMINATOR_POLICY
    )

    all_zero_bundle = _constant_bundle(
        [0.0, 0.0],
        initial_value=0.0,
        truth_value=0.0,
    )
    all_zero_record = run_bundle_selectors(
        all_zero_bundle.selection_view(),
        methods=("full_residual",),
    )[0]
    all_zero_evaluation = evaluate_selection_records(
        all_zero_bundle,
        (all_zero_record,),
        truth_solver_loss_error_bound=TRUTH_SOLVER_LOSS_ERROR_BOUND,
    )[0]
    assert all_zero_evaluation["normalized_regret_denominator"] == (
        NORMALIZED_REGRET_EPSILON
    )
    assert all_zero_evaluation["normalized_regret"] == pytest.approx(0.0)
    assert all_zero_evaluation["truth_loss_tie_tolerance"] == pytest.approx(
        10.0 * TRUTH_SOLVER_LOSS_ERROR_BOUND
    )

    truth_tie_bundle = _constant_bundle(
        [0.0, 1.0, 2.0],
        initial_value=0.0,
        truth_value=0.5,
    )
    tied_score_record = run_bundle_selectors(
        truth_tie_bundle.selection_view(),
        methods=("full_residual",),
    )[0]
    tied_score_record = replace(
        tied_score_record,
        scores=np.zeros(3),
        ordering=np.arange(3, dtype=np.int64),
    )
    tie_evaluation = evaluate_selection_records(
        truth_tie_bundle,
        (tied_score_record,),
        truth_solver_loss_error_bound=TRUTH_SOLVER_LOSS_ERROR_BOUND,
    )[0]

    assert tie_evaluation["oracle_tie_candidate_ids"] == [
        "candidate-0",
        "candidate-1",
    ]
    assert tie_evaluation["pairwise_comparable_pairs"] == 2
    assert tie_evaluation["pairwise_concordant_pairs"] == 0
    assert tie_evaluation["pairwise_predicted_tie_pairs"] == 2
    assert tie_evaluation["pairwise_accuracy"] == pytest.approx(0.5)
    assert tie_evaluation["pairwise_accuracy_tie_policy"] == (
        PAIRWISE_ACCURACY_TIE_POLICY
    )
    assert tie_evaluation["truth_solver_loss_error_bound"] == (
        TRUTH_SOLVER_LOSS_ERROR_BOUND
    )
    assert tie_evaluation["truth_loss_tie_tolerance"] == pytest.approx(
        max(
            10.0 * TRUTH_SOLVER_LOSS_ERROR_BOUND,
            1.0e-3 * tie_evaluation["median_candidate_loss"],
        )
    )
    assert tie_evaluation["truth_loss_tie_tolerance_policy"] == (
        TRUTH_LOSS_TIE_TOLERANCE_POLICY
    )
    assert tie_evaluation["selector_score_tie_tolerance"] == (
        SELECTOR_SCORE_TIE_TOLERANCE
    )


def test_r010_npz_schema_loads_without_manual_repacking(tmp_path: Path) -> None:
    sample_count, candidate_count, time_count, space_count = 2, 3, 4, 8
    candidate_major = np.arange(
        candidate_count * sample_count * time_count * space_count,
        dtype=np.float32,
    ).reshape(candidate_count, sample_count, time_count, space_count)
    descriptors = [
        {"sample_id": f"sample-{index}", "viscosity": 0.05}
        for index in range(sample_count)
    ]
    path = tmp_path / "r010.npz"
    np.savez_compressed(
        path,
        sample_ids=np.array(["sample-0", "sample-1"]),
        checkpoint_epochs=np.array([4, 8, 12]),
        predicted_trajectories=candidate_major,
        input_descriptors_json=np.asarray(json.dumps(descriptors)),
        input_initial_state=np.zeros((sample_count, space_count)),
        input_viscosity=np.full(sample_count, 0.05),
        input_forcing=np.zeros((sample_count, time_count, space_count)),
        x_normalized=np.arange(space_count) / space_count,
        t_normalized=np.linspace(0.0, 1.0, time_count),
        id_truth_trajectory=np.zeros((sample_count, time_count, space_count)),
    )

    with pytest.raises(TruthLeakageError):
        load_prediction_bundle(
            path,
            physical_length=2.0 * np.pi,
            physical_final_time=0.2,
        )
    bundle = load_prediction_bundle(
        path,
        allow_truth_for_evaluation=True,
        physical_length=2.0 * np.pi,
        physical_final_time=0.2,
    )

    assert bundle.candidate_trajectories.shape == (
        sample_count,
        candidate_count,
        time_count,
        space_count,
    )
    np.testing.assert_array_equal(
        bundle.candidate_trajectories[1, 2],
        candidate_major[2, 1],
    )
    assert bundle.candidate_ids == (
        "checkpoint-epoch-000004",
        "checkpoint-epoch-000008",
        "checkpoint-epoch-000012",
    )
    np.testing.assert_allclose(bundle.physical_times, np.linspace(0.0, 0.2, 4))
    assert bundle.input_descriptors == tuple(descriptors)
    assert bundle.first_samples(1).candidate_trajectories.shape[0] == 1


def test_selector_accounting_and_anchor_relative_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _constant_bundle([0.0, 1.0, 2.0], initial_value=0.4)
    _patch_exact_correction(monkeypatch, target_value=0.5)

    records = run_bundle_selectors(bundle)
    by_method = {record.method: record for record in records}

    assert by_method["full_residual"].reference_policy == (
        "candidate_specific_full_defect"
    )
    assert by_method["csp_full"].reference_policy == "candidate_specific"
    assert by_method["csp_proj"].reference_policy == "candidate_specific"
    assert by_method["csr_p"].reference_policy == "candidate_mean"
    assert by_method["csp_full"].linearized_correction_solves == 3
    assert by_method["csp_proj"].linearized_correction_solves == 3
    assert by_method["csr_p"].linearized_correction_solves == 1
    assert by_method["csp_proj"].comparison_rank == 1
    assert by_method["csr_p"].comparison_rank == 1
    assert by_method["csr_p"].scores[0] == pytest.approx(0.0)
    assert by_method["csr_p"].selected_candidate_id == "candidate-0"
    expected_post_correction_defect = (2.0 * np.pi) * (0.5 - 0.4) ** 2
    for method in ("csp_full", "csp_proj"):
        record = by_method[method]
        assert record.post_correction_nonlinear_defect_scope == (
            "per_candidate_candidate_plus_correction"
        )
        assert record.post_correction_nonlinear_defect_norm_contract == (
            FULL_RESIDUAL_PRODUCT_NORM
        )
        assert record.post_correction_nonlinear_defect_runtime_seconds is not None
        assert record.post_correction_nonlinear_defect_runtime_seconds >= 0.0
        np.testing.assert_allclose(
            record.post_correction_nonlinear_defect_scores,
            np.full(3, expected_post_correction_defect),
            atol=1e-13,
        )
        assert record.maximum_relative_linear_residual == pytest.approx(0.0)
    csr_record = by_method["csr_p"]
    assert csr_record.post_correction_nonlinear_defect_scope == (
        "candidate_mean_reference_plus_correction"
    )
    np.testing.assert_allclose(
        csr_record.post_correction_nonlinear_defect_scores,
        [expected_post_correction_defect],
        atol=1e-13,
    )
    assert csr_record.maximum_relative_linear_residual == pytest.approx(0.0)


def test_exact_selector_score_ties_use_candidate_id_secondary_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _constant_bundle(
        [0.0, 0.0],
        initial_value=0.0,
        candidate_ids=("z-candidate", "a-candidate"),
    )
    _patch_exact_correction(monkeypatch, target_value=0.0)

    first = run_bundle_selectors(bundle)
    permutation = np.array([1, 0])
    permuted = PredictionBundle(
        sample_ids=bundle.sample_ids,
        candidate_ids=tuple(
            bundle.candidate_ids[index] for index in permutation
        ),
        candidate_trajectories=bundle.candidate_trajectories[
            :, permutation
        ],
        physical_times=bundle.physical_times,
        physical_length=bundle.physical_length,
        initial_states=bundle.initial_states,
        viscosities=bundle.viscosities,
        input_descriptors=bundle.input_descriptors,
    )
    second = run_bundle_selectors(permuted)

    assert all(
        record.selected_candidate_id == "a-candidate"
        for record in (*first, *second)
    )
    for record in first:
        assert _ordered_candidate_ids(
            record,
            bundle.candidate_ids,
        ) == ("a-candidate", "z-candidate")
    for record in second:
        assert _ordered_candidate_ids(
            record,
            permuted.candidate_ids,
        ) == ("a-candidate", "z-candidate")


def test_selection_only_loader_never_indexes_truth_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "truth-bearing.npz"
    save_prediction_bundle(
        _constant_bundle(
            [0.0, 1.0],
            initial_value=0.0,
            truth_value=0.0,
        ),
        path,
    )
    with np.load(path, allow_pickle=False) as probe:
        npz_type = type(probe)
    original_getitem = npz_type.__getitem__
    indexed_keys: list[str] = []

    def guarded_getitem(self: object, key: str) -> np.ndarray:
        indexed_keys.append(str(key))
        if "truth" in str(key).lower():
            raise AssertionError("selection-only load indexed truth")
        return original_getitem(self, key)

    monkeypatch.setattr(npz_type, "__getitem__", guarded_getitem)
    selection_bundle = load_selection_bundle(path)

    assert selection_bundle.truth_trajectories is None
    assert not any("truth" in key.lower() for key in indexed_keys)


def test_evaluation_rejects_any_selection_problem_mutation() -> None:
    base = replace(
        _constant_bundle(
            [0.0, 1.0, 2.0],
            initial_value=0.0,
            truth_value=0.1,
        ),
        forcing_trajectories=np.zeros((1, 3, 8), dtype=np.float64),
    )
    record = run_bundle_selectors(
        base.selection_view(),
        methods=("full_residual",),
    )[0]

    reordered = replace(
        base,
        candidate_ids=tuple(reversed(base.candidate_ids)),
        candidate_trajectories=base.candidate_trajectories[:, ::-1],
    )
    changed_trajectory = base.candidate_trajectories.copy()
    changed_trajectory[0, 0, -1, 0] += 1.0e-8
    changed_initial = base.initial_states.copy()
    changed_initial[0, 0] += 1.0e-8
    changed_viscosity = base.viscosities.copy()
    changed_viscosity[0] += 1.0e-8
    changed_forcing = base.forcing_trajectories.copy()
    changed_forcing[0, 1, 0] += 1.0e-8
    mutations = {
        "candidate order": reordered,
        "candidate payload": replace(
            base,
            candidate_trajectories=changed_trajectory,
        ),
        "physical times": replace(
            base,
            physical_times=np.array([0.0, 0.051, 0.1]),
        ),
        "physical length": replace(
            base,
            physical_length=base.physical_length + 1.0e-8,
        ),
        "initial state": replace(base, initial_states=changed_initial),
        "viscosity": replace(base, viscosities=changed_viscosity),
        "forcing": replace(base, forcing_trajectories=changed_forcing),
        "descriptor": replace(
            base,
            input_descriptors=({"mutated": True},),
        ),
    }

    for mutated in mutations.values():
        with pytest.raises(ValueError):
            evaluate_selection_records(
                mutated,
                (record,),
                truth_solver_loss_error_bound=(
                    TRUTH_SOLVER_LOSS_ERROR_BOUND
                ),
            )


def test_evaluation_rejects_record_id_score_and_order_corruption() -> None:
    bundle = _constant_bundle(
        [0.0, 1.0, 2.0],
        initial_value=0.0,
        truth_value=0.0,
    )
    record = run_bundle_selectors(
        bundle.selection_view(),
        methods=("full_residual",),
    )[0]
    corruptions = (
        replace(record, sample_id="unknown-sample"),
        replace(record, selected_candidate_id="candidate-1"),
        replace(record, selected_index=1),
        replace(record, scores=np.zeros((1, 3))),
        replace(record, ordering=np.array([0, 1])),
        replace(record, ordering=np.array([0, 0, 2])),
        replace(record, ordering=np.array([0.0, 1.0, 2.0])),
        replace(record, ordering=np.array([1, 0, 2])),
    )

    for corrupted in corruptions:
        with pytest.raises(ValueError):
            evaluate_selection_records(
                bundle,
                (corrupted,),
                truth_solver_loss_error_bound=(
                    TRUTH_SOLVER_LOSS_ERROR_BOUND
                ),
            )
    with pytest.raises(ValueError, match="truth_solver_loss_error_bound"):
        evaluate_selection_records(
            bundle,
            (record,),
            truth_solver_loss_error_bound=-1.0,
        )
    with pytest.raises(ValueError, match="selector_score_tie_tolerance"):
        evaluate_selection_records(
            bundle,
            (record,),
            truth_solver_loss_error_bound=(
                TRUTH_SOLVER_LOSS_ERROR_BOUND
            ),
            selector_score_tie_tolerance=-1.0,
        )


def test_selector_runtime_excludes_post_defect_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _constant_bundle([0.0, 1.0], initial_value=0.0)
    _patch_exact_correction(monkeypatch, target_value=0.0)
    ticks = iter((10.0, 12.0, 20.0, 27.0))
    monkeypatch.setattr(
        selectors.time,
        "perf_counter",
        lambda: next(ticks),
    )

    record = run_bundle_selectors(bundle, methods=("csp_full",))[0]

    assert record.runtime_seconds == pytest.approx(2.0)
    assert record.post_correction_nonlinear_defect_runtime_seconds == (
        pytest.approx(7.0)
    )


def test_runner_requires_explicit_evaluation_contract() -> None:
    runner = runpy.run_path(str(RUNNER_PATH))
    config = copy.deepcopy(runner["_load_config"](SMOKE_CONFIG_PATH))
    del config["evaluation"]

    with pytest.raises(
        ValueError,
        match="config must define an evaluation mapping",
    ):
        runner["run_smoke"](config)


@pytest.mark.skipif(
    not FORMAL_R010_V2_BUNDLE.is_file(),
    reason="formal R010 v2 artifact is not mounted",
)
def test_formal_r010_v2_runner_integration_uses_bundle_contract() -> None:
    runner = runpy.run_path(str(RUNNER_PATH))
    config = copy.deepcopy(runner["_load_config"](SMOKE_CONFIG_PATH))
    config["input"]["maximum_smoke_samples"] = 1
    config["input"]["runtime_contract"] = {
        "physical_length": 9.0,
        "physical_time_start": -1.0,
        "physical_time_final": 3.0,
    }

    output = runner["run_smoke"](
        config,
        bundle_override=FORMAL_R010_V2_BUNDLE,
    )

    assert output["sample_count"] == 1
    assert output["candidate_count"] == 4
    assert len(output["records"]) == 4
    assert len(output["evaluation"]) == 4
    assert not output["truth_used_by_selection"]
    assert not output["selection_input_truth_present"]
    assert output["evaluation_phase"] == "after_selection_fingerprint"
    assert output["resolved_physical_contract"] == {
        "physical_length": pytest.approx(2.0 * np.pi),
        "physical_time_start": pytest.approx(0.0),
        "physical_time_final": pytest.approx(0.2),
        "physical_time_point_count": 21,
        "physical_times_source": "bundle_physical_times",
        "physical_length_source": "bundle_physical_length",
    }
    assert output["configured_physical_contract_fallback"] == {
        "physical_length": 9.0,
        "physical_time_start": -1.0,
        "physical_time_final": 3.0,
    }
    assert not output["configured_physical_contract_fallback_used"]
    for record in output["records"]:
        for field in (
            "sample_id_sha256",
            "input_descriptor_sha256",
            "candidate_pool_sha256",
            "physical_contract_sha256",
            "sample_input_sha256",
            "selection_problem_sha256",
        ):
            assert len(record[field]) == 64
