from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix
import yaml

import opproprank.reaction_diffusion as reaction_diffusion_module
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    ReactionDiffusionLinearSolveError,
    ReactionDiffusionNonlinearSolveError,
    grid_l2_inner,
    grid_l2_norm,
    jacobian_finite_difference_relative_error,
    manufactured_asymmetric_reaction_diffusion_case,
    manufactured_reaction_diffusion_case,
    reaction_diffusion_jacobian_action,
    reaction_diffusion_jacobian_matrix,
    reaction_diffusion_jacobian_transpose_action,
    reaction_diffusion_weighted_jacobian_transpose_action,
    reaction_diffusion_residual,
    reaction_diffusion_residual_scores,
    resample_rectangular_field,
    residual_product_inner,
    residual_product_norm,
    solve_linearized_reaction_diffusion,
    solve_reaction_diffusion_truth,
)
from opproprank.reaction_diffusion_pipeline import (
    _thread_environment,
    load_reaction_diffusion_contract_config,
    run_reaction_diffusion_contract_audit,
)


REACTION_LINEAR = 1.25
REACTION_CUBIC = 0.75
FROZEN_CANDIDATE_DIAGNOSTIC_SHA256 = (
    "4e6bde838c34ed1055aa3eb7bc6cee503170fffb1032ad7f703bb84a3b62532b"
)


def _case(
    interior_points: int,
) -> tuple[DirichletGrid2D, np.ndarray, np.ndarray, np.ndarray]:
    grid = DirichletGrid2D(interior_points)
    solution, coefficient, forcing = manufactured_reaction_diffusion_case(
        grid=grid,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
    )
    return grid, solution, coefficient, forcing


def test_manufactured_residual_converges_at_second_order() -> None:
    errors = []
    for interior_points in (15, 31, 63):
        grid, solution, coefficient, forcing = _case(interior_points)
        residual = reaction_diffusion_residual(
            solution,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
        )
        errors.append(residual_product_norm(residual, grid=grid))
    assert errors[0] / errors[1] > 3.5
    assert errors[1] / errors[2] > 3.5


def test_asymmetric_manufactured_residual_converges_at_second_order() -> None:
    errors = []
    for interior_points in (15, 31, 63):
        grid = DirichletGrid2D(interior_points)
        solution, coefficient, forcing = (
            manufactured_asymmetric_reaction_diffusion_case(
                grid=grid,
                reaction_linear=REACTION_LINEAR,
                reaction_cubic=REACTION_CUBIC,
            )
        )
        residual = reaction_diffusion_residual(
            solution,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
        )
        errors.append(residual_product_norm(residual, grid=grid))
    assert errors[0] / errors[1] > 3.5
    assert errors[1] / errors[2] > 3.5


def test_jacobian_jvp_vjp_and_centered_difference_agree() -> None:
    rng = np.random.default_rng(12)
    grid, solution, coefficient, forcing = _case(10)
    reference = solution + 0.05 * rng.normal(size=solution.shape)
    direction = rng.normal(size=solution.shape)
    dual = rng.normal(size=solution.shape)
    finite_difference_error = jacobian_finite_difference_relative_error(
        reference,
        direction,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
        finite_difference_step=1.0e-5,
    )
    assert finite_difference_error < 1.0e-9

    action = reaction_diffusion_jacobian_action(
        reference,
        direction,
        coefficient=coefficient,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    transpose = reaction_diffusion_jacobian_transpose_action(
        reference,
        dual,
        coefficient=coefficient,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    left = float(np.vdot(action.reshape(-1), dual.reshape(-1)))
    right = float(np.vdot(direction.reshape(-1), transpose.reshape(-1)))
    scale = max(abs(left), abs(right), 1.0)
    assert abs(left - right) / scale < 1.0e-12

    weighted_transpose = (
        reaction_diffusion_weighted_jacobian_transpose_action(
            reference,
            dual,
            coefficient=coefficient,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
        )
    )
    weighted_left = residual_product_inner(action, dual, grid=grid)
    weighted_right = grid_l2_inner(
        direction,
        weighted_transpose,
        grid=grid,
    )
    weighted_scale = max(abs(weighted_left), abs(weighted_right), 1.0)
    assert abs(weighted_left - weighted_right) / weighted_scale < 1.0e-12


def test_linearized_correction_solves_complete_defect() -> None:
    rng = np.random.default_rng(4)
    grid, solution, coefficient, forcing = _case(14)
    reference = solution + 0.08 * rng.normal(size=solution.shape)
    reference[grid.boundary_mask] = 0.02 * rng.normal(
        size=np.count_nonzero(grid.boundary_mask)
    )
    result = solve_linearized_reaction_diffusion(
        reference,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
        relative_tolerance=1.0e-12,
        maximum_iterations=500,
    )
    assert result.relative_linear_residual < 1.0e-10
    assert result.absolute_linear_residual >= 0.0
    assert result.interior_absolute_linear_residual >= 0.0
    assert result.interior_relative_linear_residual >= 0.0
    assert result.right_hand_side_euclidean_norm > 0.0
    assert result.requested_relative_tolerance == 1.0e-12
    assert result.allowed_complete_relative_residual >= 1.0e-11
    assert result.build_wall_seconds >= 0.0
    assert result.solve_wall_seconds >= 0.0
    assert (
        result.process_peak_rss_kib_after
        >= result.process_peak_rss_kib_before
    )
    np.testing.assert_allclose(
        result.state[grid.boundary_mask],
        -reference[grid.boundary_mask],
        rtol=0.0,
        atol=0.0,
    )


def test_failed_cg_retains_structured_residual_and_memory() -> None:
    rng = np.random.default_rng(41)
    grid, solution, coefficient, forcing = _case(14)
    reference = solution + 0.08 * rng.normal(size=solution.shape)
    with pytest.raises(ReactionDiffusionLinearSolveError) as caught:
        solve_linearized_reaction_diffusion(
            reference,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
            relative_tolerance=1.0e-14,
            maximum_iterations=1,
        )
    diagnostics = caught.value.diagnostics
    assert diagnostics["cg_info"] != 0
    assert diagnostics["right_hand_side_euclidean_norm"] > 0.0
    assert diagnostics["interior_absolute_linear_residual"] > 0.0
    assert diagnostics["interior_relative_linear_residual"] > 0.0
    assert diagnostics["solve_wall_seconds"] >= 0.0
    assert (
        diagnostics["process_peak_rss_kib_after_solve"]
        >= diagnostics["process_peak_rss_kib_before_solve"]
    )


@pytest.mark.parametrize(
    "error_type",
    (ReactionDiffusionLinearSolveError, ReactionDiffusionNonlinearSolveError),
)
def test_structured_solver_errors_round_trip_through_multiprocessing_pickle(
    error_type: type[RuntimeError],
) -> None:
    original = error_type(
        "frozen solver incident",
        diagnostics={"iterations": 6000, "nested": [{"residual": 1.2e-11}]},
    )
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is error_type
    assert str(restored) == str(original)
    assert restored.diagnostics == original.diagnostics


def test_pyamg_preconditioner_preserves_truth_solution_and_contract() -> None:
    grid, _, coefficient, forcing = _case(31)
    common = {
        "coefficient": coefficient,
        "forcing": forcing,
        "reaction_linear": REACTION_LINEAR,
        "reaction_cubic": REACTION_CUBIC,
        "grid": grid,
        "nonlinear_relative_tolerance": 1.0e-11,
        "nonlinear_absolute_tolerance": 1.0e-13,
        "maximum_newton_iterations": 20,
        "linear_relative_tolerance": 1.0e-12,
        "maximum_linear_iterations": 1000,
    }
    jacobi = solve_reaction_diffusion_truth(
        **common,
        linear_preconditioner="jacobi",
    )
    amended = solve_reaction_diffusion_truth(
        **common,
        linear_preconditioner="pyamg_smoothed_aggregation_v1",
    )
    robust = solve_reaction_diffusion_truth(
        **common,
        linear_preconditioner="pyamg_ruge_stuben_v1",
    )
    np.testing.assert_allclose(amended.state, jacobi.state, rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(robust.state, jacobi.state, rtol=0.0, atol=2.0e-12)
    assert amended.relative_nonlinear_residual < 2.0e-11
    assert amended.returned_float64_residual_norm >= 0.0
    assert amended.maximum_state_rounding_abs <= np.finfo(np.float64).eps
    assert robust.returned_float64_residual_norm >= 0.0
    assert robust.maximum_state_rounding_abs <= np.finfo(np.float64).eps
    assert all(
        step.relative_linear_residual < 1.0e-10
        for step in amended.iteration_trace
    )
    assert sum(step.linear_iterations for step in robust.iteration_trace) < sum(
        step.linear_iterations for step in amended.iteration_trace
    )


def test_warm_start_can_reuse_zero_start_convergence_reference() -> None:
    grid, exact, coefficient, forcing = _case(31)
    common = {
        "coefficient": coefficient,
        "forcing": forcing,
        "reaction_linear": REACTION_LINEAR,
        "reaction_cubic": REACTION_CUBIC,
        "grid": grid,
        "nonlinear_relative_tolerance": 1.0e-11,
        "nonlinear_absolute_tolerance": 1.0e-13,
        "maximum_newton_iterations": 20,
        "linear_relative_tolerance": 1.0e-12,
        "maximum_linear_iterations": 1000,
        "linear_preconditioner": "pyamg_ruge_stuben_v1",
    }
    baseline = solve_reaction_diffusion_truth(**common)
    warm = solve_reaction_diffusion_truth(
        **common,
        initial_state=0.95 * exact,
        convergence_reference_state=np.zeros_like(exact),
    )
    np.testing.assert_allclose(warm.state, baseline.state, rtol=0.0, atol=2.0e-12)
    assert warm.relative_nonlinear_residual < 2.0e-11
    assert warm.newton_iterations <= baseline.newton_iterations


def test_batched_residual_scores_match_scalar_contract() -> None:
    grid, solution, coefficient, forcing = _case(15)
    x = grid.physical_points
    perturbation = np.sin(np.pi * x)[:, None] * np.sin(2.0 * np.pi * x)[None, :]
    states = np.stack((solution, solution + 0.01 * perturbation, 0.9 * solution))
    batched = reaction_diffusion_residual_scores(
        states,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    scalar = np.asarray(
        [
            residual_product_norm(
                reaction_diffusion_residual(
                    state,
                    coefficient=coefficient,
                    forcing=forcing,
                    reaction_linear=REACTION_LINEAR,
                    reaction_cubic=REACTION_CUBIC,
                    grid=grid,
                ),
                grid=grid,
            )
            ** 2
            for state in states
        ]
    )
    np.testing.assert_allclose(batched, scalar, rtol=2.0e-15, atol=2.0e-15)


def test_cg_replaces_a_stale_recursive_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        nonlocal calls
        calls += 1
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        if calls == 1:
            return np.asarray([0.5 + 5.0e-11]), 0
        return np.asarray([0.5]), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
    )
    assert calls == 2
    assert result[1] == 2
    assert result[3] == 0.0


def test_cg_uses_recomputed_contract_at_iteration_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        return np.asarray([0.5 + 2.5e-12]), 1

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=1,
    )
    assert result[1] == 1
    assert result[3] == pytest.approx(5.0e-12)


def test_inner_cg_normalizes_tiny_right_hand_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[np.ndarray] = []

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        observed.append(np.asarray(args[1], dtype=np.float64).copy())
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        return np.asarray([0.5], dtype=np.float64), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0e-20], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
        normalize_right_hand_side=True,
    )
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], np.asarray([1.0]))
    np.testing.assert_allclose(result[0], np.asarray([5.0e-21]), rtol=0.0, atol=0.0)
    assert result[3] == 0.0


def test_inner_cg_keeps_frozen_unscaled_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[np.ndarray] = []

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        observed.append(np.asarray(args[1], dtype=np.float64).copy())
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5e-20], dtype=np.float64))
        return np.asarray([0.5e-20], dtype=np.float64), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0e-20], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
    )
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], np.asarray([1.0e-20]))
    np.testing.assert_allclose(result[0], np.asarray([0.5e-20]), rtol=0.0, atol=0.0)
    assert result[3] == 0.0


def test_truth_recovery_preserves_frozen_candidate_diagnostic_bytes() -> None:
    grid = DirichletGrid2D(interior_points=31)
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    base = np.sin(np.pi * x) * np.sin(np.pi * y)
    candidates = np.stack(
        [
            (0.1 + 0.01 * index) * base
            + 0.002
            * np.sin((index + 1) * np.pi * x)
            * np.sin(2.0 * np.pi * y)
            for index in range(8)
        ]
    )
    candidates[:, 0, :] = 0.0
    candidates[:, -1, :] = 0.0
    candidates[:, :, 0] = 0.0
    candidates[:, :, -1] = 0.0
    coefficient = 1.0 + 0.1 * np.sin(2.0 * np.pi * x) * np.sin(
        2.0 * np.pi * y
    )
    forcing = 2.0 * base + 0.05 * np.sin(3.0 * np.pi * x) * np.sin(
        np.pi * y
    )
    reference = np.mean(candidates, axis=0)
    correction = solve_linearized_reaction_diffusion(
        reference,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=1.0,
        reaction_cubic=0.1,
        grid=grid,
        relative_tolerance=1.0e-11,
        maximum_iterations=4000,
    )
    estimate = np.asarray(reference + correction.state, dtype=np.float64)
    assert (
        hashlib.sha256(estimate.tobytes()).hexdigest()
        == FROZEN_CANDIDATE_DIAGNOSTIC_SHA256
    )


def test_amg_stops_at_existing_allowed_explicit_residual_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyamg

    class FakeHierarchy:
        def aspreconditioner(self, *, cycle: str) -> None:
            assert cycle == "V"
            return None

    monkeypatch.setattr(
        pyamg,
        "smoothed_aggregation_solver",
        lambda *args, **kwargs: FakeHierarchy(),
    )
    calls = 0

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        nonlocal calls
        calls += 1
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        return np.asarray([0.5 + 2.5e-12]), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
        preconditioner_kind="pyamg_smoothed_aggregation_v1",
    )
    assert calls == 1
    assert result[3] == pytest.approx(5.0e-12)


def test_amg_does_not_restart_below_complete_residual_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyamg

    class FakeHierarchy:
        def aspreconditioner(self, *, cycle: str) -> None:
            assert cycle == "V"
            return None

    monkeypatch.setattr(
        pyamg,
        "ruge_stuben_solver",
        lambda *args, **kwargs: FakeHierarchy(),
    )
    calls = 0

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        nonlocal calls
        calls += 1
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        # Relative explicit residual: 2.5e-11.  This is above the old
        # inner-loop 10*rtol threshold but below the already-declared AMG
        # complete-residual allowance of 32*rtol.
        return np.asarray([0.5 + 1.25e-11]), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
        preconditioner_kind="pyamg_ruge_stuben_v1",
    )
    assert calls == 1
    assert result[1] == 1
    assert result[3] == pytest.approx(2.5e-11)


def test_explicit_roundoff_factor_controls_inner_and_complete_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyamg

    class FakeHierarchy:
        def aspreconditioner(self, *, cycle: str) -> None:
            assert cycle == "V"
            return None

    monkeypatch.setattr(
        pyamg,
        "ruge_stuben_solver",
        lambda *args, **kwargs: FakeHierarchy(),
    )
    calls = 0

    def fake_cg(*args: object, **kwargs: object) -> tuple[np.ndarray, int]:
        nonlocal calls
        calls += 1
        callback = kwargs["callback"]
        assert callable(callback)
        callback(np.asarray([0.5], dtype=np.float64))
        return np.asarray([0.5 + 2.5e-11]), 0

    monkeypatch.setattr(reaction_diffusion_module, "cg", fake_cg)
    result = reaction_diffusion_module._interior_linear_solve(
        csr_matrix(np.asarray([[2.0]], dtype=np.float64)),
        np.asarray([1.0], dtype=np.float64),
        relative_tolerance=1.0e-12,
        maximum_iterations=10,
        preconditioner_kind="pyamg_ruge_stuben_v1",
        complete_residual_allowance_factor=64.0,
    )
    assert calls == 1
    assert result[3] == pytest.approx(5.0e-11)


def test_truth_solver_rejects_invalid_roundoff_factor() -> None:
    grid, _, coefficient, forcing = _case(5)
    with pytest.raises(ValueError, match="roundoff_factor"):
        solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
            linear_postcheck_roundoff_factor=0.5,
        )


def test_interior_jacobian_is_symmetric_positive_definite() -> None:
    grid, solution, coefficient, _ = _case(7)
    matrix = reaction_diffusion_jacobian_matrix(
        solution,
        coefficient=coefficient,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    indices = np.arange(grid.total_points**2).reshape(
        grid.total_points,
        grid.total_points,
    )[1:-1, 1:-1].reshape(-1)
    interior = matrix[indices][:, indices].toarray()
    np.testing.assert_allclose(interior, interior.T, rtol=0.0, atol=0.0)
    assert float(np.min(np.linalg.eigvalsh(interior))) > REACTION_LINEAR


def test_truth_solver_is_residual_accurate_and_spatially_convergent() -> None:
    relative_errors = []
    for interior_points in (15, 31):
        grid, exact, coefficient, forcing = _case(interior_points)
        result = solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
            nonlinear_relative_tolerance=1.0e-11,
            nonlinear_absolute_tolerance=1.0e-13,
            maximum_newton_iterations=20,
            linear_relative_tolerance=1.0e-12,
            maximum_linear_iterations=1000,
        )
        relative_errors.append(
            grid_l2_norm(result.state - exact, grid=grid)
            / grid_l2_norm(exact, grid=grid)
        )
        assert result.relative_nonlinear_residual < 2.0e-11
        assert np.count_nonzero(result.state[grid.boundary_mask]) == 0
        assert len(result.iteration_trace) == result.newton_iterations
        assert all(
            step.residual_norm_after < step.residual_norm_before
            for step in result.iteration_trace
        )
        assert all(
            step.relative_linear_residual < 1.0e-10
            for step in result.iteration_trace
        )
        assert all(
            step.linear_interior_relative_residual < 1.0e-10
            for step in result.iteration_trace
        )
        assert all(
            step.linear_process_peak_rss_kib_after
            >= step.linear_process_peak_rss_kib_before
            for step in result.iteration_trace
        )
    assert relative_errors[0] / relative_errors[1] > 3.5


def test_failed_newton_retains_completed_trace() -> None:
    grid, _, coefficient, forcing = _case(15)
    with pytest.raises(ReactionDiffusionNonlinearSolveError) as caught:
        solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=REACTION_LINEAR,
            reaction_cubic=REACTION_CUBIC,
            grid=grid,
            nonlinear_relative_tolerance=1.0e-14,
            nonlinear_absolute_tolerance=1.0e-16,
            maximum_newton_iterations=1,
            linear_relative_tolerance=1.0e-12,
            maximum_linear_iterations=1000,
        )
    diagnostics = caught.value.diagnostics
    assert diagnostics["failure_kind"] == "maximum_iterations"
    assert diagnostics["nonlinear_current_residual_norm"] > 0.0
    assert diagnostics["nonlinear_convergence_threshold"] > 0.0
    assert len(diagnostics["completed_newton_trace"]) == 1


def test_rectangular_transfer_preserves_dirichlet_boundary() -> None:
    coarse, coarse_exact, _, _ = _case(15)
    fine, fine_exact, _, _ = _case(31)
    transferred = resample_rectangular_field(
        coarse_exact,
        source_grid=coarse,
        target_grid=fine,
        enforce_zero_boundary=True,
    )
    assert np.count_nonzero(transferred[fine.boundary_mask]) == 0
    relative_error = (
        grid_l2_norm(transferred - fine_exact, grid=fine)
        / grid_l2_norm(fine_exact, grid=fine)
    )
    assert relative_error < 2.0e-4
    identity = resample_rectangular_field(
        coarse_exact,
        source_grid=coarse,
        target_grid=coarse,
        enforce_zero_boundary=True,
    )
    np.testing.assert_array_equal(identity, coarse_exact)
    _, coarse_coefficient, _ = manufactured_reaction_diffusion_case(
        grid=coarse,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
    )
    transferred_coefficient = resample_rectangular_field(
        coarse_coefficient,
        source_grid=coarse,
        target_grid=fine,
        enforce_zero_boundary=False,
    )
    assert float(np.min(transferred_coefficient)) > 0.0


def test_grid_metrics_integrate_constant_fields() -> None:
    grid = DirichletGrid2D(15, physical_length=2.0)
    constant = np.ones(
        (grid.total_points, grid.total_points),
        dtype=np.float64,
    )
    assert grid_l2_inner(constant, constant, grid=grid) == 4.0
    boundary_only = np.zeros_like(constant)
    boundary_only[grid.boundary_mask] = 1.0
    assert residual_product_inner(
        boundary_only,
        boundary_only,
        grid=grid,
    ) == 8.0


def test_complete_residual_detects_boundary_corruption() -> None:
    grid, solution, coefficient, forcing = _case(15)
    corrupted = solution.copy()
    corrupted[0, :] = 0.1
    zero_forcing = np.zeros_like(forcing)
    operator_value = reaction_diffusion_residual(
        corrupted,
        coefficient=coefficient,
        forcing=zero_forcing,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    matched_forcing = zero_forcing.copy()
    matched_forcing[1:-1, 1:-1] = operator_value[1:-1, 1:-1]
    residual = reaction_diffusion_residual(
        corrupted,
        coefficient=coefficient,
        forcing=matched_forcing,
        reaction_linear=REACTION_LINEAR,
        reaction_cubic=REACTION_CUBIC,
        grid=grid,
    )
    boundary_norm = float(
        np.sqrt(
            grid.physical_spacing
            * np.sum(residual[grid.boundary_mask] ** 2)
        )
    )
    assert boundary_norm > 0.09
    assert residual_product_norm(residual, grid=grid) >= boundary_norm
    assert np.linalg.norm(residual[1:-1, 1:-1]) < 1.0e-13


def test_dev_contract_pipeline_writes_parseable_outputs(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    config_path = (
        repository_root
        / "configs"
        / "reaction_diffusion_contract_audit.yaml"
    )
    config = load_reaction_diffusion_contract_config(config_path)
    assert config["run"]["confirmatory_eligible"] is False
    output_directory = tmp_path / "r060"
    summary = run_reaction_diffusion_contract_audit(
        config_path=config_path,
        output_directory=output_directory,
        repository_root=repository_root,
        allow_dirty=True,
    )
    assert summary["status"] == "R060_SANITY_PREFIX_PASSED"
    assert summary["sanity_prefix_only"] is True
    assert all(summary["checks"].values())
    expected_files = {
        "artifact_manifest.json",
        "config_frozen.yaml",
        "contract_audit.json",
        "grid_refinement.csv",
        "newton_trace.csv",
        "source_manifest.json",
        "transfer_audit.csv",
    }
    assert {
        path.name for path in output_directory.iterdir()
    } == expected_files
    artifact_manifest = json.loads(
        (output_directory / "artifact_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert {
        item["path"] for item in artifact_manifest["files"]
    } == expected_files - {"artifact_manifest.json"}
    assert len(summary["transfer_rows"]) == 3
    assert {
        row["case_name"] for row in summary["refinement_rows"]
    } == {"symmetric", "asymmetric"}


def test_contract_config_rejects_lossy_integer_coercion(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (
            repository_root
            / "configs"
            / "reaction_diffusion_contract_audit.yaml"
        ).read_text(encoding="utf-8")
    )
    source["solver"]["maximum_newton_iterations"] = 30.5
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text(
        yaml.safe_dump(source, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="positive integer"):
        load_reaction_diffusion_contract_config(malformed)


def test_pipeline_failure_is_recorded_without_overwriting(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (
            repository_root
            / "configs"
            / "reaction_diffusion_contract_audit.yaml"
        ).read_text(encoding="utf-8")
    )
    source["solver"]["maximum_newton_iterations"] = 2.5
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text(
        yaml.safe_dump(source, sort_keys=False),
        encoding="utf-8",
    )
    output_directory = tmp_path / "failed"
    with pytest.raises(ValueError, match="positive integer"):
        run_reaction_diffusion_contract_audit(
            config_path=malformed,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=True,
        )
    failure = json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "R060_FAILED"
    assert failure["stage"] == "load_config"

    with pytest.raises(FileExistsError):
        run_reaction_diffusion_contract_audit(
            config_path=malformed,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=True,
        )
    assert json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    ) == failure


def test_pipeline_retains_failed_solver_diagnostics(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (
            repository_root
            / "configs"
            / "reaction_diffusion_contract_audit.yaml"
        ).read_text(encoding="utf-8")
    )
    source["solver"]["maximum_linear_iterations"] = 1
    failing_config = tmp_path / "cg-failure.yaml"
    failing_config.write_text(
        yaml.safe_dump(source, sort_keys=False),
        encoding="utf-8",
    )
    output_directory = tmp_path / "failed-cg"
    with pytest.raises(ReactionDiffusionLinearSolveError):
        run_reaction_diffusion_contract_audit(
            config_path=failing_config,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=True,
        )
    failure = json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    )
    diagnostics = failure["solver_diagnostics"]
    assert diagnostics["cg_info"] != 0
    assert diagnostics["right_hand_side_euclidean_norm"] > 0.0
    assert diagnostics["interior_relative_linear_residual"] > 0.0
    assert diagnostics["solve_wall_seconds"] >= 0.0
    assert (
        diagnostics["process_peak_rss_kib_after_solve"]
        >= diagnostics["process_peak_rss_kib_before_solve"]
    )


def test_pipeline_retains_failed_newton_context(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (
            repository_root
            / "configs"
            / "reaction_diffusion_contract_audit.yaml"
        ).read_text(encoding="utf-8")
    )
    source["solver"]["maximum_newton_iterations"] = 1
    source["solver"]["nonlinear_relative_tolerance"] = 1.0e-14
    source["solver"]["nonlinear_absolute_tolerance"] = 1.0e-16
    failing_config = tmp_path / "newton-failure.yaml"
    failing_config.write_text(
        yaml.safe_dump(source, sort_keys=False),
        encoding="utf-8",
    )
    output_directory = tmp_path / "failed-newton"
    with pytest.raises(ReactionDiffusionNonlinearSolveError):
        run_reaction_diffusion_contract_audit(
            config_path=failing_config,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=True,
        )
    failure = json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    )
    diagnostics = failure["solver_diagnostics"]
    assert diagnostics["failure_kind"] == "maximum_iterations"
    assert diagnostics["pipeline_case_name"] == "symmetric"
    assert diagnostics["pipeline_interior_points"] == 15
    assert len(diagnostics["completed_newton_trace"]) == 1


def test_pipeline_rejects_non_boolean_allow_dirty(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    config_path = (
        repository_root
        / "configs"
        / "reaction_diffusion_contract_audit.yaml"
    )
    output_directory = tmp_path / "bad-allow-dirty"
    with pytest.raises(TypeError, match="exact Boolean"):
        run_reaction_diffusion_contract_audit(
            config_path=config_path,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty="false",  # type: ignore[arg-type]
        )
    failure = json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "R060_FAILED"
    assert failure["sanity_prefix_only"] is None
    assert failure["received_allow_dirty"] == "'false'"


def test_formal_thread_contract_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    monkeypatch.setattr(
        "opproprank.reaction_diffusion_pipeline."
        "_PRE_NUMERICAL_IMPORT_THREAD_ENVIRONMENT",
        {name: None for name in names},
    )
    monkeypatch.setattr(
        "opproprank.reaction_diffusion_pipeline."
        "_THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT",
        None,
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="fresh-process thread bootstrap"):
        _thread_environment(requested_limit=1, strict=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("NUMEXPR_NUM_THREADS", "1")
    with pytest.raises(RuntimeError, match="fresh-process thread bootstrap"):
        _thread_environment(requested_limit=1, strict=True)


def test_preloaded_numpy_cannot_spoof_formal_bootstrap() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    code = """
import os
import numpy
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["OPPROPRANK_R060_THREAD_BOOTSTRAPPED"] = "1"
from opproprank.reaction_diffusion_pipeline import _thread_environment
try:
    _thread_environment(requested_limit=1, strict=True)
except RuntimeError as error:
    assert "preexisting_numerical_modules" in str(error)
else:
    raise AssertionError("preloaded NumPy incorrectly passed formal bootstrap")
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository_root / "src")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_dirty_formal_attempt_fails_with_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    config_path = (
        repository_root
        / "configs"
        / "reaction_diffusion_contract_audit.yaml"
    )
    monkeypatch.setattr(
        "opproprank.reaction_diffusion_pipeline._git_state",
        lambda _: {
            "commit": "0" * 40,
            "dirty": True,
            "status": [" M synthetic"],
        },
    )
    output_directory = tmp_path / "dirty-formal"
    with pytest.raises(RuntimeError, match="clean worktree"):
        run_reaction_diffusion_contract_audit(
            config_path=config_path,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=False,
        )
    failure = json.loads(
        (output_directory / "failure.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "R060_FAILED"
    assert failure["stage"] == "git_and_environment_preflight"
