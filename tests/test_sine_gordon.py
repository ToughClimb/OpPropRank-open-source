from __future__ import annotations

import numpy as np
import pytest

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon import (
    SineGordonTrajectory,
    sine_gordon_defect,
    sine_gordon_energy,
    sine_gordon_jacobian_finite_difference_relative_error,
    sine_gordon_terminal_inner_product,
    solve_sine_gordon_linearized_correction,
    solve_sine_gordon_linearized_correction_batched,
    solve_sine_gordon_terminal_batched,
    solve_sine_gordon_truth,
    solve_sine_gordon_truth_batched,
)


def _time_grid(step_count: int, *, final_time: float = 1.0) -> TimeGrid:
    return TimeGrid.uniform(
        physical_final_time=final_time,
        num_physical_steps=step_count,
    )


def test_zero_state_is_an_exact_discrete_trajectory() -> None:
    grid = PeriodicFourierGrid(32)
    time_grid = _time_grid(20)
    zeros = np.zeros(grid.num_points)
    trajectory = solve_sine_gordon_truth(
        zeros,
        zeros,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    )
    defect = sine_gordon_defect(
        trajectory,
        initial_displacement=zeros,
        initial_velocity=zeros,
        wave_speed=1.1,
        time_grid=time_grid,
        grid=grid,
    )
    assert np.array_equal(trajectory.as_array(), np.zeros((*trajectory.shape, 2)))
    assert defect.euclidean_norm() == 0.0


def test_velocity_verlet_has_second_order_manufactured_convergence() -> None:
    grid = PeriodicFourierGrid(48)
    wave_speed = 0.9
    amplitude = 0.2
    mode = 3
    frequency = 1.7
    spatial = grid.physical_points

    def exact(time: float) -> tuple[np.ndarray, np.ndarray]:
        displacement = amplitude * np.cos(mode * spatial) * np.cos(frequency * time)
        velocity = (
            -amplitude
            * frequency
            * np.cos(mode * spatial)
            * np.sin(frequency * time)
        )
        return displacement, velocity

    def forcing(time: float, points: np.ndarray) -> np.ndarray:
        displacement = amplitude * np.cos(mode * points) * np.cos(frequency * time)
        return (
            (-frequency**2 + wave_speed**2 * mode**2) * displacement
            + np.sin(displacement)
        )

    initial_displacement, initial_velocity = exact(0.0)
    errors = []
    for step_count in (20, 40, 80):
        time_grid = _time_grid(step_count)
        trajectory = solve_sine_gordon_truth(
            initial_displacement,
            initial_velocity,
            wave_speed=wave_speed,
            time_grid=time_grid,
            grid=grid,
            forcing=forcing,
        )
        exact_displacement, exact_velocity = exact(1.0)
        error = np.sqrt(
            grid.physical_spacing
            * (
                np.sum((trajectory.displacement[-1] - exact_displacement) ** 2)
                + np.sum((trajectory.velocity[-1] - exact_velocity) ** 2)
            )
        )
        errors.append(float(error))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.all(orders > 1.95)
    assert np.all(orders < 2.05)


def test_unforced_energy_drift_decreases_quadratically() -> None:
    grid = PeriodicFourierGrid(48)
    wave_speed = 1.0
    initial_displacement = 0.35 * np.cos(2.0 * grid.physical_points)
    initial_velocity = 0.15 * np.sin(grid.physical_points)
    drifts = []
    for step_count in (40, 80, 160):
        time_grid = _time_grid(step_count, final_time=2.0)
        trajectory = solve_sine_gordon_truth(
            initial_displacement,
            initial_velocity,
            wave_speed=wave_speed,
            time_grid=time_grid,
            grid=grid,
        )
        energies = np.asarray(
            [
                sine_gordon_energy(
                    displacement,
                    velocity,
                    wave_speed=wave_speed,
                    grid=grid,
                )
                for displacement, velocity in zip(
                    trajectory.displacement,
                    trajectory.velocity,
                    strict=True,
                )
            ]
        )
        drifts.append(float(np.max(np.abs(energies - energies[0])) / energies[0]))
    observed_orders = np.log2(np.asarray(drifts[:-1]) / np.asarray(drifts[1:]))
    assert np.all(observed_orders > 1.8)
    assert drifts[-1] < 2.0e-4


def test_discrete_jacobian_matches_centered_finite_difference() -> None:
    rng = np.random.default_rng(20260802)
    grid = PeriodicFourierGrid(24)
    time_grid = _time_grid(12, final_time=0.6)
    reference = SineGordonTrajectory(
        0.2 * rng.standard_normal((13, 24)),
        0.2 * rng.standard_normal((13, 24)),
    )
    perturbation = SineGordonTrajectory(
        rng.standard_normal((13, 24)),
        rng.standard_normal((13, 24)),
    )
    error = sine_gordon_jacobian_finite_difference_relative_error(
        reference,
        perturbation,
        initial_displacement=np.zeros(24),
        initial_velocity=np.zeros(24),
        wave_speed=1.2,
        time_grid=time_grid,
        grid=grid,
        finite_difference_step=1.0e-6,
    )
    assert error < 2.0e-10


def test_forward_correction_solves_complete_linearized_system() -> None:
    grid = PeriodicFourierGrid(32)
    time_grid = _time_grid(20)
    spatial = grid.physical_points
    initial_displacement = 0.2 * np.cos(2.0 * spatial)
    initial_velocity = 0.1 * np.sin(spatial)
    truth = solve_sine_gordon_truth(
        initial_displacement,
        initial_velocity,
        wave_speed=1.0,
        time_grid=time_grid,
        grid=grid,
    )
    phase = truth.as_array()
    candidate = phase.copy()
    candidate[..., 0] += 0.03 * np.sin(spatial)[None, :] * time_grid.normalized[:, None]
    candidate[..., 1] -= 0.02 * np.cos(spatial)[None, :] * time_grid.normalized[:, None]
    correction = solve_sine_gordon_linearized_correction(
        candidate,
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=1.0,
        time_grid=time_grid,
        grid=grid,
    )
    assert correction.residual_norm < 2.0e-12

    before = sine_gordon_defect(
        candidate,
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=1.0,
        time_grid=time_grid,
        grid=grid,
    ).euclidean_norm()
    after = sine_gordon_defect(
        candidate + correction.trajectory.as_array(),
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=1.0,
        time_grid=time_grid,
        grid=grid,
    ).euclidean_norm()
    assert after < 0.03 * before


def test_terminal_inner_product_uses_both_phase_components() -> None:
    grid = PeriodicFourierGrid(16)
    time_grid = _time_grid(2)
    displacement = np.ones((3, 16))
    velocity = 2.0 * np.ones((3, 16))
    trajectory = SineGordonTrajectory(displacement, velocity)
    observed = sine_gordon_terminal_inner_product(
        trajectory,
        trajectory,
        time_grid=time_grid,
        grid=grid,
        velocity_weight=0.5,
    )
    assert np.isclose(observed, 3.0 * grid.physical_length)


def test_batched_truth_matches_individual_verlet_solves() -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = _time_grid(20, final_time=0.5)
    x = grid.physical_points
    initial_u = np.stack((0.2 * np.cos(x), 0.15 * np.sin(2.0 * x)))
    initial_v = np.stack((0.1 * np.sin(x), -0.05 * np.cos(3.0 * x)))
    wave_speeds = np.asarray((0.8, 1.1))
    forcing = np.stack(
        [
            np.stack(
                [
                    0.03 * np.cos(1.4 * time) * np.sin(x),
                    0.02 * np.sin(0.9 * time) * np.cos(2.0 * x),
                ]
            )
            for time in time_grid.physical
        ],
        axis=1,
    )

    batched = solve_sine_gordon_truth_batched(
        initial_u,
        initial_v,
        wave_speeds=wave_speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    for index in range(2):
        individual = solve_sine_gordon_truth(
            initial_u[index],
            initial_v[index],
            wave_speed=float(wave_speeds[index]),
            time_grid=time_grid,
            grid=grid,
            forcing=lambda time, _points, sample=index: np.asarray(
                [
                    np.interp(time, time_grid.physical, forcing[sample, :, point])
                    for point in range(grid.num_points)
                ]
            ),
        )
        np.testing.assert_allclose(
            batched[index],
            individual.as_array(),
            rtol=0.0,
            atol=2.0e-14,
        )

    terminal = solve_sine_gordon_terminal_batched(
        initial_u,
        initial_v,
        wave_speeds=wave_speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    assert terminal.shape == (2, grid.num_points, 2)
    np.testing.assert_array_equal(terminal, batched[:, -1])


def test_batched_truth_rejects_grid_that_requires_scalar_substeps() -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = _time_grid(4, final_time=0.6)
    zeros = np.zeros((1, grid.num_points))
    forcing = np.zeros((1, time_grid.physical.size, grid.num_points))

    with pytest.raises(ValueError, match="requires velocity-Verlet substepping"):
        solve_sine_gordon_truth_batched(
            zeros,
            zeros,
            wave_speeds=np.ones(1),
            forcing_trajectories=forcing,
            time_grid=time_grid,
            grid=grid,
        )

    scalar = solve_sine_gordon_truth(
        zeros[0],
        zeros[0],
        wave_speed=1.0,
        time_grid=time_grid,
        grid=grid,
    )
    assert np.all(np.isfinite(scalar.as_array()))


def test_batched_correction_matches_individual_forward_sweeps() -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = _time_grid(16, final_time=0.4)
    descriptors_u = np.stack(
        (
            0.2 * np.cos(grid.physical_points),
            0.15 * np.sin(2.0 * grid.physical_points),
        )
    )
    descriptors_v = np.stack(
        (
            0.05 * np.sin(grid.physical_points),
            -0.08 * np.cos(3.0 * grid.physical_points),
        )
    )
    speeds = np.asarray((0.9, 1.1))
    forcing = np.zeros((2, 17, 24))
    truth = solve_sine_gordon_truth_batched(
        descriptors_u,
        descriptors_v,
        wave_speeds=speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    references = truth.copy()
    references[..., 0] += (
        0.03
        * time_grid.normalized[None, :, None]
        * np.sin(grid.physical_points)[None, None, :]
    )
    references[..., 1] -= (
        0.02
        * time_grid.normalized[None, :, None]
        * np.cos(2.0 * grid.physical_points)[None, None, :]
    )
    batched = solve_sine_gordon_linearized_correction_batched(
        references,
        initial_displacements=descriptors_u,
        initial_velocities=descriptors_v,
        wave_speeds=speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    assert np.max(batched.residual_norms) < 2.0e-13
    for index in range(2):
        individual = solve_sine_gordon_linearized_correction(
            references[index],
            initial_displacement=descriptors_u[index],
            initial_velocity=descriptors_v[index],
            wave_speed=float(speeds[index]),
            time_grid=time_grid,
            grid=grid,
            forcing=forcing[index],
        )
        np.testing.assert_allclose(
            batched.trajectory[index],
            individual.trajectory.as_array(),
            rtol=0.0,
            atol=3.0e-14,
        )
