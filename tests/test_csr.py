from __future__ import annotations

import numpy as np

from opproprank.csr import csr_adjoint, csr_primal


def _metric_orthonormal_comparison_basis(
    candidate_outputs: np.ndarray,
    metric: np.ndarray,
    tolerance: float = 1e-12,
) -> np.ndarray:
    differences = (candidate_outputs[1:] - candidate_outputs[0]).T
    if differences.shape[1] == 0:
        return np.empty((candidate_outputs.shape[1], 0))
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    metric_sqrt = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    transformed = metric_sqrt @ differences
    left, singular_values, _ = np.linalg.svd(transformed, full_matrices=False)
    rank = int(np.sum(singular_values > tolerance * singular_values[0]))
    return np.linalg.solve(metric_sqrt, left[:, :rank])


def _linear_fixture(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    state_dimension = 9
    output_dimension = 6
    candidate_count = 5

    raw_jacobian = rng.normal(size=(state_dimension, state_dimension))
    jacobian = raw_jacobian.T @ raw_jacobian + 0.7 * np.eye(state_dimension)
    truth = rng.normal(size=state_dimension)
    right_hand_side = jacobian @ truth
    reference = rng.normal(size=state_dimension)
    residual = jacobian @ reference - right_hand_side
    task = rng.normal(size=(output_dimension, state_dimension))
    candidates = rng.normal(size=(candidate_count, output_dimension))
    raw_metric = rng.normal(size=(output_dimension, output_dimension))
    metric = raw_metric.T @ raw_metric + 0.5 * np.eye(output_dimension)
    basis = _metric_orthonormal_comparison_basis(candidates, metric)
    return {
        "jacobian": jacobian,
        "truth": truth,
        "reference": reference,
        "residual": residual,
        "task": task,
        "candidates": candidates,
        "metric": metric,
        "basis": basis,
    }


def test_primal_and_adjoint_recover_exact_linear_comparison_coordinates() -> None:
    fixture = _linear_fixture()
    kwargs = {
        "reference_state": fixture["reference"],
        "residual": fixture["residual"],
        "jacobian": fixture["jacobian"],
        "task_matrix": fixture["task"],
        "candidate_outputs": fixture["candidates"],
        "basis": fixture["basis"],
        "metric": fixture["metric"],
    }
    primal = csr_primal(**kwargs)
    adjoint = csr_adjoint(**kwargs)

    true_output = fixture["task"] @ fixture["truth"]
    exact_coordinates = fixture["basis"].T @ fixture["metric"] @ true_output
    exact_losses = np.einsum(
        "ni,ij,nj->n",
        fixture["candidates"] - true_output,
        fixture["metric"],
        fixture["candidates"] - true_output,
    )

    np.testing.assert_allclose(primal.coordinates, exact_coordinates, atol=1e-10)
    np.testing.assert_allclose(adjoint.coordinates, exact_coordinates, atol=1e-10)
    np.testing.assert_allclose(primal.coordinates, adjoint.coordinates, atol=1e-10)
    assert np.array_equal(primal.ordering, np.argsort(exact_losses, kind="stable"))
    assert np.array_equal(adjoint.ordering, primal.ordering)
    assert primal.accounting.linear_solves == 1
    assert primal.accounting.primal_solves == 1
    assert adjoint.accounting.linear_solves == fixture["basis"].shape[1]
    assert adjoint.accounting.adjoint_solves == fixture["basis"].shape[1]


def test_residual_sign_mutation_changes_coordinates_and_ranking() -> None:
    fixture = _linear_fixture(seed=19)
    common = {
        "reference_state": fixture["reference"],
        "jacobian": fixture["jacobian"],
        "task_matrix": fixture["task"],
        "candidate_outputs": fixture["candidates"],
        "basis": fixture["basis"],
        "metric": fixture["metric"],
    }
    correct = csr_primal(residual=fixture["residual"], **common)
    mutated = csr_primal(residual=-fixture["residual"], **common)
    exact = (
        fixture["basis"].T
        @ fixture["metric"]
        @ fixture["task"]
        @ fixture["truth"]
    )

    assert np.linalg.norm(correct.coordinates - exact) < 1e-9
    assert np.linalg.norm(mutated.coordinates - exact) > 1e-3
    assert not np.array_equal(correct.ordering, mutated.ordering)


def test_task_factorization_can_hold_for_a_singular_state_linearization() -> None:
    # The third state direction is invisible to both the constraint and task.
    jacobian = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    task = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    truth = np.array([0.4, -0.3, 91.0])
    reference = np.array([-0.2, 0.5, -17.0])
    residual = jacobian @ (reference - truth)
    candidates = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, -1.0]])
    basis = _metric_orthonormal_comparison_basis(candidates, np.eye(2))

    estimate = csr_adjoint(
        reference_state=reference,
        residual=residual,
        jacobian=jacobian,
        task_matrix=task,
        candidate_outputs=candidates,
        basis=basis,
    )

    np.testing.assert_allclose(estimate.coordinates, basis.T @ task @ truth, atol=1e-12)


def test_rank_deficient_constraint_is_accepted_when_task_factorization_holds() -> None:
    jacobian = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    task = np.array([[1.0, 0.0, 0.0]])
    truth = np.array([3.0, 8.0, 9.0])
    reference = np.array([-4.0, 2.0, 1.0])
    residual = jacobian @ (reference - truth)
    candidates = np.array([[0.0], [1.0]])
    basis = np.array([[1.0]])
    kwargs = {
        "reference_state": reference,
        "residual": residual,
        "jacobian": jacobian,
        "task_matrix": task,
        "candidate_outputs": candidates,
        "basis": basis,
    }

    primal = csr_primal(**kwargs)
    adjoint = csr_adjoint(**kwargs)

    np.testing.assert_allclose(primal.coordinates, [3.0], atol=1e-12)
    np.testing.assert_allclose(adjoint.coordinates, [3.0], atol=1e-12)


def test_inconsistent_rank_deficient_system_is_rejected() -> None:
    jacobian = np.array([[1.0, 0.0], [2.0, 0.0]])
    with np.testing.assert_raises(np.linalg.LinAlgError):
        csr_primal(
            reference_state=np.zeros(2),
            residual=np.array([1.0, 0.0]),
            jacobian=jacobian,
            task_matrix=np.eye(2),
            candidate_outputs=np.eye(2),
            basis=np.eye(2),
        )


def test_large_minimum_norm_solution_does_not_mask_inconsistency() -> None:
    jacobian = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0e-12, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    with np.testing.assert_raises(np.linalg.LinAlgError):
        csr_primal(
            reference_state=np.zeros(4),
            residual=-np.array([0.0, 1.0, 1.0]),
            jacobian=jacobian,
            task_matrix=np.eye(4),
            candidate_outputs=np.eye(4),
            basis=np.eye(4),
        )


def test_nearly_singular_square_fast_path_cannot_bypass_range_check() -> None:
    jacobian = np.array([[0.07, 0.11], [0.21, 0.33]])
    incompatible_rhs = np.array([-0.3, 0.1])
    with np.testing.assert_raises(np.linalg.LinAlgError):
        csr_primal(
            reference_state=np.zeros(2),
            residual=-incompatible_rhs,
            jacobian=jacobian,
            task_matrix=np.eye(2),
            candidate_outputs=np.eye(2),
            basis=np.eye(2),
        )


def test_truncated_comparison_basis_keeps_ambient_candidate_norm_term() -> None:
    candidates = np.array([[0.0, 1.0], [0.0, 0.0]])
    estimate = csr_primal(
        reference_state=np.zeros(2),
        residual=np.zeros(2),
        jacobian=np.eye(2),
        task_matrix=np.eye(2),
        candidate_outputs=candidates,
        basis=np.empty((2, 0)),
    )

    # A rank-zero affine decoder has no truth coordinate and therefore falls
    # back to distance from the preregistered anchor candidate.
    np.testing.assert_allclose(estimate.candidate_scores, [0.0, 1.0])
    np.testing.assert_array_equal(estimate.ordering, [0, 1])


def test_anchor_centered_scores_avoid_large_common_offset_cancellation() -> None:
    common_offset = 1.0e16
    candidates = np.array(
        [[common_offset, 0.0], [common_offset, 1.0], [common_offset, 2.0]]
    )
    truth = np.array([common_offset, 1.1])
    basis = np.array([[0.0], [1.0]])
    estimate = csr_primal(
        reference_state=truth,
        residual=np.zeros(2),
        jacobian=np.eye(2),
        task_matrix=np.eye(2),
        candidate_outputs=candidates,
        basis=basis,
    )
    exact_losses = np.sum((candidates - truth[None, :]) ** 2, axis=1)

    np.testing.assert_array_equal(
        estimate.ordering,
        np.argsort(exact_losses, kind="stable"),
    )
    np.testing.assert_allclose(
        estimate.candidate_scores - estimate.candidate_scores[0],
        exact_losses - exact_losses[0],
        atol=1e-14,
    )


def test_anchor_centered_scores_are_stable_for_nondiagonal_metric() -> None:
    metric = np.array(
        [
            [1.9587760581290294, -0.0015774836047640702],
            [-0.0015774836047640702, 1.3300764684572968],
        ]
    )
    candidates = np.array(
        [
            [-6.2274874126460086e13, -7.8242188444173453e13],
            [-6.2274874126459977e13, -7.8242188444173578e13],
            [-6.2274874126459867e13, -7.8242188444173703e13],
        ]
    )
    truth = np.array([-6.227487412645997e13, -7.824218844417359e13])
    differences = (candidates[1:] - candidates[0]).T
    cholesky = np.linalg.cholesky(metric)
    left, _, _ = np.linalg.svd(cholesky.T @ differences, full_matrices=False)
    basis = np.linalg.solve(cholesky.T, left[:, :1])
    estimate = csr_primal(
        reference_state=truth,
        residual=np.zeros(2),
        jacobian=np.eye(2),
        task_matrix=np.eye(2),
        candidate_outputs=candidates,
        basis=basis,
        metric=metric,
    )
    residuals = candidates - truth[None, :]
    exact_losses = np.einsum(
        "ni,ij,nj->n", residuals, metric, residuals, optimize=True
    )

    np.testing.assert_array_equal(
        estimate.ordering,
        np.argsort(exact_losses, kind="stable"),
    )


def test_svd_range_check_accepts_compatible_ill_conditioned_system() -> None:
    rng = np.random.default_rng(20260736)
    for _ in range(100):
        left, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        right, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        operator = (
            left[:, :2]
            @ np.diag([1.0, 1.0e-6])
            @ right[:, :2].T
        )
        exact = right[:, :2] @ np.array([1.0, 1.0e6])
        rhs = operator @ exact

    estimate = csr_primal(
        reference_state=np.zeros(4),
        residual=-rhs,
        jacobian=operator,
        task_matrix=right[:, :2].T,
        candidate_outputs=np.array([[0.0, 0.0], [1.0, 0.0]]),
        basis=np.eye(2),
    )

    assert np.all(np.isfinite(estimate.coordinates))


def test_rejects_non_metric_orthonormal_basis() -> None:
    fixture = _linear_fixture()
    bad_basis = 2.0 * fixture["basis"]
    try:
        csr_primal(
            reference_state=fixture["reference"],
            residual=fixture["residual"],
            jacobian=fixture["jacobian"],
            task_matrix=fixture["task"],
            candidate_outputs=fixture["candidates"],
            basis=bad_basis,
            metric=fixture["metric"],
        )
    except ValueError as exc:
        assert "orthonormal" in str(exc)
    else:
        raise AssertionError("a non-orthonormal comparison basis was accepted")
