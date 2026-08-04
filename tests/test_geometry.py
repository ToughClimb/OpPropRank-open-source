"""Tests for exact finite-candidate comparison geometry."""

from __future__ import annotations

import numpy as np
import pytest

from opproprank.geometry import (
    comparison_subspace,
    pairwise_contrasts,
    project_onto_subspace,
    projected_ranking_scores,
    random_same_rank_subspace,
    ranking_from_projected_truth,
    squared_hilbert_losses,
)


def _random_problem(
    seed: int = 20260730,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    candidates = rng.normal(size=(7, 11))
    truth = rng.normal(size=11)
    factor = rng.normal(size=(11, 11))
    metric = factor.T @ factor + 0.75 * np.eye(11)
    return truth, candidates, metric


def test_squared_hilbert_losses_use_the_supplied_spd_metric() -> None:
    truth = np.array([1.0, -1.0])
    candidates = np.array([[0.0, 0.0], [2.0, 1.0]])
    metric = np.array([[2.0, 0.5], [0.5, 3.0]])
    expected = np.array([4.0, 16.0])
    losses = squared_hilbert_losses(truth, candidates, metric)
    assert losses.dtype == np.float64
    np.testing.assert_allclose(losses, expected, rtol=0.0, atol=1e-14)


def test_projected_truth_recovers_every_non_tie_pair_and_ranking() -> None:
    truth, candidates, metric = _random_problem()
    subspace = comparison_subspace(candidates, metric)
    projected_truth = subspace.project(truth)

    full_losses = squared_hilbert_losses(truth, candidates, metric)
    full_contrasts = full_losses[None, :] - full_losses[:, None]
    recovered = pairwise_contrasts(projected_truth, candidates, metric)

    assert subspace.rank == candidates.shape[0] - 1
    np.testing.assert_allclose(
        subspace.basis.T @ metric @ subspace.basis,
        np.eye(subspace.rank),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        subspace.projector @ subspace.projector,
        subspace.projector,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(recovered, full_contrasts, rtol=1e-11, atol=1e-11)
    assert float(np.max(np.abs(recovered - full_contrasts))) < 1e-9

    upper_triangle = np.triu(np.ones_like(full_contrasts, dtype=bool), k=1)
    non_ties = upper_triangle & (np.abs(full_contrasts) > 1e-10)
    assert np.count_nonzero(non_ties) == candidates.shape[0] * 6 // 2
    assert np.array_equal(
        np.sign(recovered[non_ties]), np.sign(full_contrasts[non_ties])
    )
    assert np.array_equal(
        ranking_from_projected_truth(projected_truth, candidates, metric),
        np.argsort(full_losses, kind="stable"),
    )


def test_anchor_candidate_permutation_and_basis_rotation_invariance() -> None:
    truth, candidates, metric = _random_problem(seed=8)
    reference = comparison_subspace(candidates, metric, anchor_index=0)
    reference_projection = reference.project(truth)
    reference_contrasts = pairwise_contrasts(
        reference_projection, candidates, metric
    )

    for anchor in range(candidates.shape[0]):
        anchored = comparison_subspace(candidates, metric, anchor_index=anchor)
        np.testing.assert_allclose(
            anchored.projector, reference.projector, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            pairwise_contrasts(anchored.project(truth), candidates, metric),
            reference_contrasts,
            rtol=1e-11,
            atol=1e-11,
        )

    permutation = np.array([4, 0, 6, 2, 1, 5, 3])
    permuted = comparison_subspace(candidates[permutation], metric, anchor_index=3)
    np.testing.assert_allclose(
        permuted.projector, reference.projector, rtol=1e-11, atol=1e-11
    )
    permuted_contrasts = pairwise_contrasts(
        permuted.project(truth), candidates[permutation], metric
    )
    inverse = np.argsort(permutation)
    np.testing.assert_allclose(
        permuted_contrasts[np.ix_(inverse, inverse)],
        reference_contrasts,
        rtol=1e-11,
        atol=1e-11,
    )

    rng = np.random.default_rng(9)
    rotation, _ = np.linalg.qr(rng.normal(size=(reference.rank, reference.rank)))
    rotated_basis = reference.basis @ rotation
    rotated_projection = project_onto_subspace(truth, rotated_basis, metric)
    np.testing.assert_allclose(
        rotated_projection, reference_projection, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        pairwise_contrasts(rotated_projection, candidates, metric),
        reference_contrasts,
        rtol=1e-12,
        atol=1e-12,
    )


def test_rank_tolerance_resolves_nearly_dependent_candidates() -> None:
    dimension = 5
    base = np.arange(dimension, dtype=np.float64)
    first = np.array([1.0, -2.0, 0.5, 1.5, -0.25])
    second = np.array([-0.5, 0.1, 1.0, -1.0, 2.0])
    candidates = np.stack(
        [base, base + first, base + 2.0 * first + 1e-13 * second]
    )
    metric = np.eye(dimension)

    default = comparison_subspace(candidates, metric)
    retained = comparison_subspace(candidates, metric, rank_tolerance=1e-15)
    truncated = comparison_subspace(candidates, metric, rank_tolerance=1e-10)

    assert default.rank == 2
    assert retained.rank == 2
    assert truncated.rank == 1
    assert default.rank_tolerance == pytest.approx(
        default.singular_values[0]
        * max(dimension, candidates.shape[0] - 1)
        * np.finfo(np.float64).eps
    )


def test_random_same_rank_subspace_is_a_reproducible_negative_control() -> None:
    truth, candidates, metric = _random_problem(seed=22)
    comparison = comparison_subspace(candidates, metric)
    random_basis = random_same_rank_subspace(metric, comparison.rank, rng=123)
    repeated = random_same_rank_subspace(metric, comparison.rank, rng=123)

    np.testing.assert_array_equal(random_basis, repeated)
    np.testing.assert_allclose(
        random_basis.T @ metric @ random_basis,
        np.eye(comparison.rank),
        rtol=1e-12,
        atol=1e-12,
    )
    assert random_basis.shape == comparison.basis.shape

    full_losses = squared_hilbert_losses(truth, candidates, metric)
    full_contrasts = full_losses[None, :] - full_losses[:, None]
    random_projection = project_onto_subspace(truth, random_basis, metric)
    random_contrasts = pairwise_contrasts(
        random_projection, candidates, metric
    )
    assert float(np.max(np.abs(random_contrasts - full_contrasts))) > 1e-3


def test_projected_scores_differ_from_losses_only_by_a_constant() -> None:
    truth, candidates, metric = _random_problem(seed=23)
    comparison = comparison_subspace(candidates, metric)
    losses = squared_hilbert_losses(truth, candidates, metric)
    scores = projected_ranking_scores(comparison.project(truth), candidates, metric)
    np.testing.assert_allclose(
        losses - scores,
        np.full(candidates.shape[0], losses[0] - scores[0]),
        rtol=1e-11,
        atol=1e-11,
    )


def test_single_candidate_has_zero_dimensional_comparison_space() -> None:
    candidates = np.array([[2.0, -1.0]])
    metric = np.diag([2.0, 3.0])
    comparison = comparison_subspace(candidates, metric)
    assert comparison.rank == 0
    np.testing.assert_array_equal(comparison.project([4.0, 5.0]), np.zeros(2))
    np.testing.assert_array_equal(
        ranking_from_projected_truth(np.zeros(2), candidates, metric),
        np.array([0]),
    )


def test_generated_basis_remains_usable_for_ill_conditioned_spd_metric() -> None:
    rotation = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    metric = (rotation * np.array([1.0, 1.0e9])) @ rotation.T
    candidates = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    comparison = comparison_subspace(candidates, metric)

    projected = project_onto_subspace(
        np.array([0.3, -0.7]),
        comparison.basis,
        metric,
    )

    assert np.all(np.isfinite(projected))
    np.testing.assert_allclose(projected, [0.3, -0.7], rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize(
    ("metric", "message"),
    [
        (np.array([[1.0, 2.0], [0.0, 1.0]]), "symmetric"),
        (np.array([[1.0, 0.0], [0.0, 0.0]]), "positive definite"),
        (np.array([[1.0, 0.0], [0.0, -1.0]]), "positive definite"),
    ],
)
def test_invalid_metrics_are_rejected(metric: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        comparison_subspace(np.ones((2, 2)), metric)


def test_shape_and_finiteness_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        comparison_subspace(np.empty((0, 2)), np.eye(2))
    with pytest.raises(ValueError, match="truth must have shape"):
        squared_hilbert_losses(np.zeros(3), np.zeros((2, 2)), np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        squared_hilbert_losses(
            np.zeros(2), np.array([[0.0, np.nan]]), np.eye(2)
        )
    with pytest.raises(ValueError, match="metric must have shape"):
        comparison_subspace(np.ones((2, 2)), np.eye(3))
    with pytest.raises(ValueError, match="metric-orthonormal"):
        project_onto_subspace(np.ones(2), np.ones((2, 1)), np.eye(2))
    with pytest.raises(ValueError, match="rank_tolerance"):
        comparison_subspace(np.eye(2), np.eye(2), rank_tolerance=-1.0)
    with pytest.raises(ValueError, match="rank must be"):
        random_same_rank_subspace(np.eye(2), 3)
