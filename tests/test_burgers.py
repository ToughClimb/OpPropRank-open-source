"""Contract tests for the periodic viscous Burgers implementation."""

from __future__ import annotations

import numpy as np
import pytest

from opproprank.burgers import (
    BurgersDefect,
    PeriodicFourierGrid,
    TimeGrid,
    build_linearized_correction_system,
    burgers_rhs,
    burgers_defect,
    burgers_jacobian_action,
    burgers_jacobian_transpose_action,
    burgers_terminal_output,
    dealiased_product,
    fourier_derivative,
    jacobian_finite_difference_relative_error,
    periodic_l2_inner_product,
    periodic_l2_norm,
    solve_burgers_truth,
    solve_burgers_truth_integrating_factor,
    solve_built_linearized_correction,
    solve_linearized_correction,
)
from scripts.profile_burgers import run_profile


def test_fourier_derivatives_and_two_thirds_dealiasing() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    x = grid.physical_points
    field = np.sin(3.0 * x) + 0.25 * np.cos(5.0 * x)

    expected_first = 3.0 * np.cos(3.0 * x) - 1.25 * np.sin(5.0 * x)
    expected_second = -9.0 * np.sin(3.0 * x) - 6.25 * np.cos(5.0 * x)
    assert np.max(np.abs(fourier_derivative(field, grid) - expected_first)) < 2.0e-13
    assert (
        np.max(np.abs(fourier_derivative(field, grid, order=2) - expected_second))
        < 2.0e-12
    )

    # Mode 7 is retained for N=24, while its doubled product mode 14 aliases
    # outside the retained band and is removed by the output projection.
    high = np.sin(7.0 * x)
    product = dealiased_product(high, high, grid)
    assert np.max(np.abs(product - 0.5)) < 2.0e-13


def test_terminal_output_and_periodic_l2_metric_are_resolution_invariant() -> None:
    physical_length = 5.0
    constant = -1.7
    expected_norm = abs(constant) * np.sqrt(physical_length)

    for num_points in (16, 32, 64):
        grid = PeriodicFourierGrid(
            num_points=num_points,
            physical_length=physical_length,
        )
        time_grid = TimeGrid.uniform(
            physical_final_time=0.2,
            num_physical_steps=2,
        )
        trajectory = np.zeros(
            (time_grid.physical.size, grid.num_points),
            dtype=np.float64,
        )
        trajectory[-1] = constant

        output = burgers_terminal_output(
            trajectory,
            time_grid=time_grid,
            grid=grid,
        )
        assert periodic_l2_inner_product(output, output, grid) == pytest.approx(
            constant**2 * physical_length,
            rel=2.0e-15,
        )
        assert periodic_l2_norm(output, grid) == pytest.approx(
            expected_norm,
            rel=2.0e-15,
        )
        output[0] = 0.0
        assert trajectory[-1, 0] == constant


def test_zero_truth_and_zero_full_defect() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.uniform(
        physical_final_time=0.3,
        num_physical_steps=6,
    )
    initial = np.zeros(grid.num_points, dtype=np.float64)
    truth = solve_burgers_truth(
        initial,
        viscosity=0.05,
        time_grid=time_grid,
        grid=grid,
    )
    defect = burgers_defect(
        truth,
        initial_state=initial,
        viscosity=0.05,
        time_grid=time_grid,
        grid=grid,
    )

    assert truth.dtype == np.float64
    assert np.array_equal(truth, np.zeros_like(truth))
    assert defect.euclidean_norm() == 0.0


def test_physical_time_not_normalized_time_drives_linear_defect() -> None:
    grid = PeriodicFourierGrid(num_points=16)
    time_grid = TimeGrid.uniform(
        physical_start_time=2.0,
        physical_final_time=5.0,
        num_physical_steps=6,
    )
    offset = 0.4
    physical_slope = -0.3
    trajectory = offset + physical_slope * (
        time_grid.physical[:, None] - time_grid.physical[0]
    )
    trajectory = np.broadcast_to(
        trajectory,
        (time_grid.physical.size, grid.num_points),
    ).copy()
    initial = np.full(grid.num_points, offset, dtype=np.float64)

    defect = burgers_defect(
        trajectory,
        initial_state=initial,
        viscosity=0.07,
        time_grid=time_grid,
        grid=grid,
        forcing=lambda physical_time, x: np.full_like(x, physical_slope),
    )

    assert time_grid.normalized[-1] == pytest.approx(1.0)
    assert not np.allclose(time_grid.physical_steps, np.diff(time_grid.normalized))
    assert defect.euclidean_norm() < 2.0e-15


def test_manufactured_truth_converges_under_rk4_refinement() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.from_physical([0.0, 1.0])
    x = grid.physical_points
    viscosity = 0.01
    amplitude = 0.35
    decay = 1.1
    initial = amplitude * np.sin(x)

    def exact(physical_time: float) -> np.ndarray:
        return amplitude * np.exp(-decay * physical_time) * np.sin(x)

    def forcing(physical_time: float, points: np.ndarray) -> np.ndarray:
        time_amplitude = amplitude * np.exp(-decay * physical_time)
        return (
            (viscosity - decay) * time_amplitude * np.sin(points)
            + 0.5 * time_amplitude**2 * np.sin(2.0 * points)
        )

    coarse = solve_burgers_truth(
        initial,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
        max_internal_physical_step=0.1,
    )
    reference = solve_burgers_truth(
        initial,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
        max_internal_physical_step=0.05,
    )
    target = exact(time_grid.physical[-1])
    coarse_error = np.linalg.norm(coarse[-1] - target)
    reference_error = np.linalg.norm(reference[-1] - target)

    assert coarse_error > 0.0
    assert reference_error < coarse_error / 8.0
    assert reference_error < 2.0e-7


def test_fused_rhs_matches_unfused_spectral_formula() -> None:
    grid = PeriodicFourierGrid(num_points=96)
    x = grid.physical_points
    state = 0.31 * np.sin(x) - 0.17 * np.cos(3.0 * x) + 0.04 * np.sin(11.0 * x)

    def forcing(physical_time: float, points: np.ndarray) -> np.ndarray:
        return (1.0 + 0.2 * np.cos(physical_time)) * np.sin(2.0 * points)

    viscosity = 0.013
    legacy = (
        viscosity * fourier_derivative(state, grid, order=2)
        - 0.5
        * fourier_derivative(
            dealiased_product(state, state, grid), grid, order=1
        )
        + forcing(0.07, x)
    )
    fused = burgers_rhs(
        state,
        physical_time=0.07,
        viscosity=viscosity,
        grid=grid,
        forcing=forcing,
    )
    np.testing.assert_allclose(fused, legacy, rtol=0.0, atol=2.0e-13)


def test_integrating_factor_rk4_matches_explicit_reference() -> None:
    grid = PeriodicFourierGrid(num_points=48)
    time_grid = TimeGrid.from_physical([0.0, 0.1, 0.2])
    x = grid.physical_points
    initial = 0.4 * np.sin(x) - 0.1 * np.cos(2.0 * x)

    def forcing(physical_time: float, points: np.ndarray) -> np.ndarray:
        return (1.0 + 0.1 * np.cos(3.0 * physical_time)) * 0.07 * np.sin(points)

    common = {
        "initial_state": initial,
        "viscosity": 0.02,
        "time_grid": time_grid,
        "grid": grid,
        "forcing": forcing,
        "max_internal_physical_step": 2.5e-4,
        "cfl_safety": 0.2,
    }
    explicit = solve_burgers_truth(**common)
    accelerated = solve_burgers_truth_integrating_factor(**common)
    np.testing.assert_allclose(accelerated, explicit, rtol=0.0, atol=2.0e-11)


def _smooth_trajectory(
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> np.ndarray:
    t = time_grid.normalized[:, None]
    x = grid.physical_points[None, :]
    return (
        0.35 * (1.0 + 0.2 * t) * np.sin(x)
        - 0.12 * (1.0 - 0.1 * t) * np.cos(2.0 * x)
        + 0.04 * t * np.sin(3.0 * x)
    )


def test_jvp_matches_centered_finite_difference() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.uniform(
        physical_final_time=0.4,
        num_physical_steps=8,
    )
    reference = _smooth_trajectory(time_grid, grid)
    t = time_grid.normalized[:, None]
    x = grid.physical_points[None, :]
    perturbation = (
        (0.1 + 0.07 * t) * np.cos(x)
        + 0.03 * (1.0 - t) * np.sin(4.0 * x)
    )
    initial = reference[0] - 0.02 * np.cos(grid.physical_points)

    relative_error = jacobian_finite_difference_relative_error(
        reference,
        perturbation,
        initial_state=initial,
        viscosity=0.04,
        time_grid=time_grid,
        grid=grid,
        finite_difference_step=1.0e-4,
    )

    assert relative_error < 2.0e-10


def test_jacobian_transpose_satisfies_dot_product_identity() -> None:
    rng = np.random.default_rng(174)
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.from_physical([0.2, 0.23, 0.31, 0.5])
    reference = rng.normal(
        size=(time_grid.physical.size, grid.num_points),
    )
    perturbation = rng.normal(size=reference.shape)
    dual = BurgersDefect(
        initial=rng.normal(size=grid.num_points),
        interior=rng.normal(
            size=(time_grid.physical.size - 1, grid.num_points),
        ),
    )

    jacobian_perturbation = burgers_jacobian_action(
        reference,
        perturbation,
        viscosity=0.03,
        time_grid=time_grid,
        grid=grid,
    ).as_vector()
    transpose_dual = burgers_jacobian_transpose_action(
        reference,
        dual,
        viscosity=0.03,
        time_grid=time_grid,
        grid=grid,
    )
    left = float(np.dot(jacobian_perturbation, dual.as_vector()))
    right = float(np.dot(perturbation.reshape(-1), transpose_dual.reshape(-1)))
    scale = max(1.0, abs(left), abs(right))

    assert abs(left - right) / scale < 2.0e-14
    np.testing.assert_allclose(
        burgers_jacobian_transpose_action(
            reference,
            dual.as_vector(),
            viscosity=0.03,
            time_grid=time_grid,
            grid=grid,
        ),
        transpose_dual,
        rtol=0.0,
        atol=0.0,
    )


def test_small_grid_primal_and_adjoint_corrections_agree() -> None:
    grid = PeriodicFourierGrid(num_points=8)
    time_grid = TimeGrid.from_physical([0.0, 0.04, 0.13, 0.25])
    reference = _smooth_trajectory(time_grid, grid)
    initial = reference[0] - 0.03 * np.cos(3.0 * grid.physical_points)
    viscosity = 0.04
    trajectory_shape = reference.shape
    state_size = reference.size

    jacobian = np.empty((state_size, state_size), dtype=np.float64)
    for column in range(state_size):
        basis_vector = np.zeros(state_size, dtype=np.float64)
        basis_vector[column] = 1.0
        jacobian[:, column] = burgers_jacobian_action(
            reference,
            basis_vector.reshape(trajectory_shape),
            viscosity=viscosity,
            time_grid=time_grid,
            grid=grid,
        ).as_vector()

    defect_vector = burgers_defect(
        reference,
        initial_state=initial,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
    ).as_vector()
    correction = solve_linearized_correction(
        reference,
        initial_state=initial,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
        relative_tolerance=1.0e-13,
    )

    task_test_function = np.cos(2.0 * grid.physical_points)
    task_gradient = np.zeros(state_size, dtype=np.float64)
    task_gradient[-grid.num_points :] = (
        grid.physical_spacing * task_test_function
    )
    adjoint = np.linalg.solve(jacobian.T, task_gradient)
    primal_coordinate = float(
        np.dot(task_gradient, correction.trajectory.reshape(-1))
    )
    adjoint_coordinate = float(-np.dot(adjoint, defect_vector))
    coordinate_scale = max(1.0, abs(primal_coordinate), abs(adjoint_coordinate))

    assert abs(primal_coordinate - adjoint_coordinate) / coordinate_scale < 2.0e-12
    transpose_action = burgers_jacobian_transpose_action(
        reference,
        adjoint,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=grid,
    )
    np.testing.assert_allclose(
        transpose_action.reshape(-1),
        task_gradient,
        rtol=2.0e-12,
        atol=2.0e-12,
    )


def test_linearized_correction_has_correct_initial_block_and_small_residual() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.uniform(
        physical_final_time=0.3,
        num_physical_steps=6,
    )
    reference = _smooth_trajectory(time_grid, grid)
    initial = reference[0] - 0.025 * np.cos(3.0 * grid.physical_points)
    defect = burgers_defect(
        reference,
        initial_state=initial,
        viscosity=0.05,
        time_grid=time_grid,
        grid=grid,
    )

    correction = solve_linearized_correction(
        reference,
        initial_state=initial,
        viscosity=0.05,
        time_grid=time_grid,
        grid=grid,
        relative_tolerance=1.0e-12,
    )

    assert np.max(np.abs(correction.trajectory[0] + defect.initial)) < 1.0e-15
    assert correction.relative_linear_residual < 2.0e-11
    assert len(correction.iterations_per_step) == time_grid.physical.size - 1
    assert all(iterations > 0 for iterations in correction.iterations_per_step)


def test_gmres_maximum_iterations_is_a_hard_inner_iteration_limit() -> None:
    grid = PeriodicFourierGrid(num_points=24)
    time_grid = TimeGrid.uniform(
        physical_final_time=0.1,
        num_physical_steps=1,
    )
    x = grid.physical_points
    reference = np.stack(
        [
            0.8 * np.sin(x) + 0.3 * np.cos(5.0 * x),
            1.2 * np.sin(2.0 * x) - 0.2 * np.cos(7.0 * x),
        ],
        axis=0,
    )
    system = build_linearized_correction_system(
        reference,
        initial_state=np.zeros(grid.num_points, dtype=np.float64),
        viscosity=0.001,
        time_grid=time_grid,
        grid=grid,
    )

    with pytest.raises(RuntimeError, match="inner-iteration limit=1"):
        solve_built_linearized_correction(
            system,
            relative_tolerance=1.0e-12,
            maximum_iterations=1,
        )

    correction = solve_built_linearized_correction(
        system,
        relative_tolerance=1.0e-12,
        maximum_iterations=20,
    )
    assert correction.iterations_per_step == (7,)
    assert correction.relative_linear_residual < 1.0e-12


def test_missing_initial_defect_negative_control_is_detected() -> None:
    grid = PeriodicFourierGrid(num_points=16)
    time_grid = TimeGrid.uniform(
        physical_final_time=0.5,
        num_physical_steps=5,
    )
    required_initial = np.zeros(grid.num_points, dtype=np.float64)
    wrong_constant = np.full(grid.num_points, 0.75, dtype=np.float64)
    candidate = np.broadcast_to(
        wrong_constant,
        (time_grid.physical.size, grid.num_points),
    ).copy()

    defect = burgers_defect(
        candidate,
        initial_state=required_initial,
        viscosity=0.03,
        time_grid=time_grid,
        grid=grid,
    )

    # An interior-only residual falsely accepts this trajectory.  The complete
    # contract rejects it through the initial-condition block.
    assert defect.euclidean_norm(include_initial=False) < 1.0e-14
    assert defect.euclidean_norm(include_initial=True) == pytest.approx(
        np.sqrt(grid.num_points) * 0.75
    )
    with pytest.raises(AssertionError):
        assert defect.euclidean_norm(include_initial=True) < 1.0e-14


def test_profile_reports_refinement_split_timings_and_sampled_rss() -> None:
    result = run_profile(
        {
            "seed": 17,
            "space": {
                "num_points": 16,
                "physical_length": 2.0 * np.pi,
            },
            "physical_time": {
                "start": 0.0,
                "final": 0.2,
                "num_steps": 4,
            },
            "pde": {
                "viscosity": 0.03,
                "initial_mode_1_amplitude": 0.45,
                "initial_mode_2_amplitude": 0.15,
            },
            "truth_solver": {
                "max_internal_physical_step": 0.04,
                "refinement_factor": 2.0,
                "cfl_safety": 0.25,
            },
            "candidate": {"perturbation_amplitude": 0.015},
            "linear_solver": {
                "relative_tolerance": 1.0e-11,
                "maximum_iterations": 50,
            },
            "jvp_check": {"finite_difference_step": 1.0e-4},
            "profiling": {"rss_sample_interval_seconds": 5.0e-4},
        }
    )

    assert result["contract"]["primary_task_output"] == "terminal state u(T)"
    assert result["contract"]["primary_task_metric"] == "dx-weighted periodic L2"
    assert result["truth_discretization"]["terminal_periodic_l2_difference"] > 0.0
    assert result["tangent_build"]["num_diagonal_operators"] == 4
    assert result["tangent_build"]["wall_seconds"] >= 0.0
    assert result["tangent_solve"]["wall_seconds"] >= 0.0
    assert result["tangent_total_wall_seconds"] == pytest.approx(
        result["tangent_build"]["wall_seconds"]
        + result["tangent_solve"]["wall_seconds"]
    )
    for stage in (
        "truth_solve",
        "truth_refinement_solve",
        "tangent_build",
        "tangent_solve",
    ):
        assert "peak_rss_mb" not in result[stage]
        assert result[stage]["rss_sample_count"] >= 3
        assert result[stage]["sampled_peak_rss_mb"] >= result[stage]["rss_before_mb"]
        assert (
            result[stage]["sampled_peak_rss_increase_mb"]
            == pytest.approx(
                result[stage]["sampled_peak_rss_mb"]
                - result[stage]["rss_before_mb"]
            )
        )
