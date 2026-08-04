from __future__ import annotations

import numpy as np

from opproprank.pdebench_diffusion_reaction import (
    PDEBenchDiffusionReactionParameters,
    cell_centered_neumann_laplacian,
    cell_centered_neumann_laplacian_matrix,
    compute_pdebench_diffusion_reaction_diagnostics,
    diffusion_reaction_rhs,
    diffusion_reaction_rhs_jacobian_action,
    solve_trapezoidal_linearized_correction,
    terminal_truth_losses,
    trapezoidal_diffusion_reaction_defect,
    trapezoidal_diffusion_reaction_jacobian_action,
    trapezoidal_jacobian_finite_difference_relative_error,
)


def test_cell_centered_neumann_laplacian_matches_sparse_matrix() -> None:
    rng = np.random.default_rng(97001001)
    values = rng.standard_normal((5, 6))
    observed = cell_centered_neumann_laplacian(
        values,
        spacing_y=0.3,
        spacing_x=0.2,
    )
    matrix = cell_centered_neumann_laplacian_matrix(
        points_y=5,
        points_x=6,
        spacing_y=0.3,
        spacing_x=0.2,
    )
    expected = (matrix @ values.ravel()).reshape(values.shape)
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(observed.sum(), 0.0, rtol=0.0, atol=1.0e-12)


def test_rhs_jacobian_action_matches_central_difference() -> None:
    rng = np.random.default_rng(97001002)
    state = 0.2 * rng.standard_normal((4, 5, 2))
    perturbation = rng.standard_normal(state.shape)
    step = 1.0e-6
    plus = diffusion_reaction_rhs(
        state + step * perturbation,
        spacing_y=0.4,
        spacing_x=0.3,
    )
    minus = diffusion_reaction_rhs(
        state - step * perturbation,
        spacing_y=0.4,
        spacing_x=0.3,
    )
    observed = (plus - minus) / (2.0 * step)
    expected = diffusion_reaction_rhs_jacobian_action(
        state,
        perturbation,
        spacing_y=0.4,
        spacing_x=0.3,
    )
    np.testing.assert_allclose(observed, expected, rtol=2.0e-9, atol=2.0e-10)


def test_complete_constraint_jacobian_matches_central_difference() -> None:
    rng = np.random.default_rng(97001003)
    reference = 0.2 * rng.standard_normal((6, 4, 5, 2))
    perturbation = rng.standard_normal(reference.shape)
    time = np.linspace(0.45, 0.70, reference.shape[0])
    error = trapezoidal_jacobian_finite_difference_relative_error(
        reference,
        perturbation,
        initial_state=np.zeros(reference.shape[1:]),
        time_values=time,
        spacing_y=0.4,
        spacing_x=0.3,
        finite_difference_step=1.0e-6,
    )
    assert error < 1.0e-9


def test_linearized_correction_closes_complete_constraint() -> None:
    rng = np.random.default_rng(97001004)
    reference = 0.15 * rng.standard_normal((7, 5, 6, 2))
    initial = 0.1 * rng.standard_normal(reference.shape[1:])
    time = np.linspace(0.45, 0.75, reference.shape[0])
    correction = solve_trapezoidal_linearized_correction(
        reference,
        initial_state=initial,
        time_values=time,
        spacing_y=0.25,
        spacing_x=0.2,
        relative_tolerance=1.0e-11,
        absolute_tolerance=1.0e-13,
        maximum_iterations=50,
    )
    defect = trapezoidal_diffusion_reaction_defect(
        reference,
        initial_state=initial,
        time_values=time,
        spacing_y=0.25,
        spacing_x=0.2,
    )
    action = trapezoidal_diffusion_reaction_jacobian_action(
        reference,
        correction.trajectory,
        time_values=time,
        spacing_y=0.25,
        spacing_x=0.2,
    )
    closure = action.as_vector() + defect.as_vector()
    assert correction.relative_closure_norm < 1.0e-10
    assert correction.maximum_step_relative_residual < 1.0e-10
    assert np.linalg.norm(closure) / np.linalg.norm(defect.as_vector()) < 1.0e-10
    assert max(correction.gmres_iterations) <= 10


def test_diagnostics_return_one_shared_task_state_and_two_score_vectors() -> None:
    rng = np.random.default_rng(97001005)
    base = 0.1 * rng.standard_normal((5, 4, 4, 2))
    candidates = np.stack(
        (
            base,
            base + 0.01 * rng.standard_normal(base.shape),
            base + 0.03 * rng.standard_normal(base.shape),
        )
    )
    time = np.linspace(0.45, 0.65, base.shape[0])
    diagnostics = compute_pdebench_diffusion_reaction_diagnostics(
        candidates,
        initial_state=base[0],
        time_values=time,
        spacing_y=0.5,
        spacing_x=0.5,
        parameters=PDEBenchDiffusionReactionParameters(),
        relative_tolerance=1.0e-11,
        absolute_tolerance=1.0e-13,
        maximum_iterations=50,
    )
    assert diagnostics.reference_candidate_index in range(3)
    assert diagnostics.propagated_terminal_state.shape == (4, 4, 2)
    assert diagnostics.propagated_scores.shape == (3,)
    assert diagnostics.raw_residual_scores.shape == (3,)
    assert np.all(diagnostics.propagated_scores >= 0.0)
    assert np.all(diagnostics.raw_residual_scores >= 0.0)
    assert diagnostics.correction_relative_closure_norm < 1.0e-10


def test_terminal_truth_losses_use_cell_area_and_both_fields() -> None:
    truth = np.zeros((2, 3, 2), dtype=np.float64)
    candidates = np.zeros((2, 2, 3, 2), dtype=np.float64)
    candidates[0, ..., 0] = 1.0
    candidates[1, ..., 1] = 2.0
    observed = terminal_truth_losses(
        candidates,
        truth,
        spacing_y=0.25,
        spacing_x=0.5,
    )
    np.testing.assert_allclose(observed, np.array([0.75, 3.0]))
