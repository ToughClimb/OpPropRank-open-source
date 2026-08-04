from __future__ import annotations

import numpy as np

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    burgers_jacobian_action,
)
from opproprank.candidate_bundle import (
    binary_auroc,
    candidate_drift_decomposition,
    centered_comparison_svd,
    classify_flip,
    interpret_diagnostic_flip,
    modal_gap_attribution,
    pair_gap_matrix,
    rank_active_drift,
    solve_terminal_mode_adjoints,
)
from opproprank.candidate_bundle_pipeline import (
    _comparison_scores_for_target,
    _pairwise_label_evaluation,
)


def _grid(points: int = 16) -> PeriodicFourierGrid:
    return PeriodicFourierGrid(points, 2.0 * np.pi)


def test_centered_comparison_svd_reconstructs_and_is_permutation_invariant() -> None:
    rng = np.random.default_rng(4)
    grid = _grid()
    candidates = rng.normal(size=(5, grid.num_points))
    comparison = centered_comparison_svd(
        candidates,
        grid=grid,
        relative_tolerance=1.0e-12,
    )
    reconstructed = (
        comparison.coordinates @ comparison.basis.T
        + comparison.mean[None, :]
    )
    np.testing.assert_allclose(reconstructed, candidates, atol=1.0e-12)
    gram = (
        grid.physical_spacing
        * comparison.basis.T
        @ comparison.basis
    )
    np.testing.assert_allclose(gram, np.eye(4), atol=1.0e-12)
    permutation = np.array([2, 4, 0, 3, 1])
    permuted = centered_comparison_svd(
        candidates[permutation],
        grid=grid,
        relative_tolerance=1.0e-12,
    )
    np.testing.assert_allclose(
        comparison.singular_values,
        permuted.singular_values,
        atol=1.0e-12,
    )


def test_pure_tangential_drift_has_zero_normal_component() -> None:
    grid = _grid()
    x = grid.physical_points
    candidates = np.stack(
        (
            np.sin(x),
            np.cos(x),
            np.sin(2.0 * x),
            np.cos(2.0 * x),
        )
    )
    centered = candidates - np.mean(candidates, axis=0, keepdims=True)
    mixing = np.array(
        [
            [0.02, -0.01, 0.00, -0.01],
            [0.00, 0.01, -0.02, 0.01],
            [-0.01, 0.00, 0.02, -0.01],
            [0.01, 0.00, 0.00, -0.01],
        ]
    )
    tangential_drift = mixing @ centered
    common = 0.03 * np.sin(3.0 * x)
    fine = candidates + tangential_drift + common[None, :]
    result = candidate_drift_decomposition(
        candidates,
        fine,
        grid=grid,
        relative_tolerance=1.0e-12,
        core_rank=2,
    )
    assert result.normal_norm < 1.0e-12
    assert abs(result.tangential_ratio - 1.0) < 1.0e-12
    assert abs(result.common_ratio**2 + (
        result.centered_norm / result.total_norm
    ) ** 2 - 1.0) < 1.0e-12


def test_modal_gap_contributions_sum_to_full_pair_gaps() -> None:
    rng = np.random.default_rng(8)
    grid = _grid()
    candidates = rng.normal(size=(6, grid.num_points))
    target = rng.normal(size=grid.num_points)
    comparison = centered_comparison_svd(
        candidates,
        grid=grid,
        relative_tolerance=1.0e-12,
    )
    attribution = modal_gap_attribution(
        target,
        candidates,
        comparison,
        grid=grid,
    )
    projected_gaps = np.sum(attribution.contributions, axis=-1)
    losses = grid.physical_spacing * np.sum(
        (candidates - target[None, :]) ** 2,
        axis=1,
    )
    np.testing.assert_allclose(
        projected_gaps,
        pair_gap_matrix(losses),
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        pair_gap_matrix(
            _comparison_scores_for_target(
                target,
                candidates,
                grid=grid,
            )
        ),
        pair_gap_matrix(losses),
        atol=1.0e-11,
    )


def test_mixed_pair_labels_are_evaluated_without_score_surrogate() -> None:
    truth_losses = np.array([0.0, 2.0, 1.0])
    labels = np.array([1, 1, -1], dtype=np.int8)
    result = _pairwise_label_evaluation(
        labels,
        truth_losses,
        truth_tolerance=0.0,
    )
    assert result["pairwise_accuracy"] == 1.0
    assert result["pairwise_comparable"] == 3
    abstained = _pairwise_label_evaluation(
        labels,
        truth_losses,
        truth_tolerance=0.0,
        eligible=np.array([True, False, True]),
    )
    assert abstained["pairwise_accuracy"] == 1.0
    assert abstained["pairwise_coverage"] == 2.0 / 3.0


def test_rank_active_drift_reconstructs_exact_gap_change() -> None:
    rng = np.random.default_rng(3)
    grid = _grid()
    fields = rng.normal(size=(6, grid.num_points))
    result = rank_active_drift(
        fields[0],
        fields[0] + 0.02 * fields[1],
        fields[2],
        fields[3],
        fields[2] + 0.01 * fields[4],
        fields[3] - 0.015 * fields[5],
        grid=grid,
    )
    assert abs(result.actual_change - result.exact_reconstruction) < 1.0e-12


def test_flip_classification_and_auroc() -> None:
    assert classify_flip(1, -1, 1, -1) == "DIAGNOSTIC_AND_TRUTH_FLIP"
    assert classify_flip(1, -1, 1, 1) == "DIAGNOSTIC_ONLY_FLIP"
    assert classify_flip(1, 1, 1, -1) == "TRUTH_ONLY_FLIP"
    assert classify_flip(1, 1, 1, 1) == "NO_FLIP"
    assert (
        interpret_diagnostic_flip(1, -1, 0, -1)
        == "CORRECTIVE_FLIP"
    )
    assert (
        interpret_diagnostic_flip(1, -1, 1, 1)
        == "DEGRADING_FLIP"
    )
    assert (
        interpret_diagnostic_flip(1, -1, 1, -1)
        == "TRACKS_TRUTH_AT_BOTH_ENDPOINTS"
    )
    assert (
        interpret_diagnostic_flip(1, -1, -1, 1)
        == "WRONG_AT_BOTH_ENDPOINTS"
    )
    assert (
        interpret_diagnostic_flip(1, 1, -1, 1)
        == "NO_DIAGNOSTIC_FLIP"
    )
    assert binary_auroc(
        np.array([False, False, True, True]),
        np.array([0.0, 1.0, 2.0, 3.0]),
    ) == 1.0
    assert binary_auroc(
        np.array([False, False]),
        np.array([0.0, 1.0]),
    ) is None


def test_terminal_adjoint_matches_dense_transpose_solve() -> None:
    rng = np.random.default_rng(11)
    grid = _grid(points=8)
    time_grid = TimeGrid.uniform(
        physical_start_time=0.0,
        physical_final_time=0.15,
        num_physical_steps=3,
    )
    reference = 0.1 * rng.normal(
        size=(time_grid.physical.size, grid.num_points)
    )
    mode = rng.normal(size=grid.num_points)
    mode /= np.sqrt(grid.physical_spacing * (mode @ mode))
    result = solve_terminal_mode_adjoints(
        reference,
        mode[None, :],
        viscosity=0.08,
        time_grid=time_grid,
        grid=grid,
        relative_tolerance=1.0e-12,
        maximum_iterations=100,
    )
    dimension = reference.size
    jacobian = np.empty((dimension, dimension), dtype=np.float64)
    for column in range(dimension):
        direction = np.zeros(dimension, dtype=np.float64)
        direction[column] = 1.0
        jacobian[:, column] = burgers_jacobian_action(
            reference,
            direction.reshape(reference.shape),
            viscosity=0.08,
            time_grid=time_grid,
            grid=grid,
        ).as_vector()
    gradient = np.zeros_like(reference)
    gradient[-1] = grid.physical_spacing * mode
    dense = np.linalg.solve(jacobian.T, gradient.reshape(-1))
    np.testing.assert_allclose(
        result.euclidean_duals[0].reshape(-1),
        dense,
        rtol=1.0e-10,
        atol=1.0e-11,
    )
    assert result.relative_residuals[0] < 1.0e-10
