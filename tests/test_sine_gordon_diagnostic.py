from __future__ import annotations

import numpy as np

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon_data import (
    generate_sine_gordon_inputs,
    materialize_sine_gordon_truth,
)
from opproprank.sine_gordon_diagnostic import (
    compute_sine_gordon_diagnostics,
    full_state_geometric_medoid_indices,
    lift_sine_gordon_terminal_states,
    sine_gordon_terminal_truth_losses,
    sine_gordon_truth_losses,
)


def _truth_batch():
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32)
    arrays = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92023001,
            split="instance",
            stratum_counts={"frequency": 3},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    return grid, time_grid, arrays


def test_full_state_medoid_returns_actual_central_candidate() -> None:
    grid, time_grid, arrays = _truth_batch()
    truth = arrays.trajectory
    direction = np.zeros_like(truth)
    direction[..., 0] = np.sin(grid.physical_points)[None, None, :]
    candidates = np.stack(
        (
            truth - 3.0 * direction,
            truth,
            truth + direction,
        ),
        axis=1,
    )
    indices = full_state_geometric_medoid_indices(
        candidates,
        time_grid=time_grid,
        grid=grid,
    )
    assert np.array_equal(indices, np.ones(3, dtype=np.int64))


def test_propagated_scores_equal_truth_losses_when_medoid_is_truth() -> None:
    grid, time_grid, arrays = _truth_batch()
    truth = arrays.trajectory
    direction = np.zeros_like(truth)
    direction[..., 0] = (
        time_grid.normalized[None, :, None]
        * np.sin(grid.physical_points)[None, None, :]
    )
    direction[..., 1] = (
        time_grid.normalized[None, :, None]
        * np.cos(2.0 * grid.physical_points)[None, None, :]
    )
    candidates = np.stack(
        (
            truth - 0.05 * direction,
            truth,
            truth + 0.02 * direction,
        ),
        axis=1,
    )
    diagnostics = compute_sine_gordon_diagnostics(
        candidates,
        initial_displacements=arrays.initial_displacement,
        initial_velocities=arrays.initial_velocity,
        wave_speeds=arrays.wave_speed,
        forcing_trajectories=arrays.forcing,
        time_grid=time_grid,
        grid=grid,
        reference_policy="geometric_medoid",
    )
    truth_losses = sine_gordon_truth_losses(candidates, truth, grid=grid)
    terminal_truth_losses = sine_gordon_terminal_truth_losses(
        candidates[:, :, -1],
        truth[:, -1],
        grid=grid,
    )

    assert np.array_equal(
        diagnostics.reference_candidate_indices,
        np.ones(3, dtype=np.int64),
    )
    np.testing.assert_allclose(
        diagnostics.propagated_state,
        truth,
        rtol=0.0,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        diagnostics.propagated_scores,
        truth_losses,
        rtol=0.0,
        atol=2.0e-14,
    )
    np.testing.assert_array_equal(terminal_truth_losses, truth_losses)
    assert np.max(diagnostics.correction_residual_norms) < 2.0e-13
    assert np.max(diagnostics.raw_residual_scores[:, 1]) < 2.0e-26


def test_arithmetic_reference_uses_no_candidate_index_sentinel() -> None:
    grid, time_grid, arrays = _truth_batch()
    candidates = np.stack(
        (
            arrays.trajectory,
            arrays.trajectory + 0.01,
        ),
        axis=1,
    )
    diagnostics = compute_sine_gordon_diagnostics(
        candidates,
        initial_displacements=arrays.initial_displacement,
        initial_velocities=arrays.initial_velocity,
        wave_speeds=arrays.wave_speed,
        forcing_trajectories=arrays.forcing,
        time_grid=time_grid,
        grid=grid,
        reference_policy="arithmetic_mean",
    )
    assert np.array_equal(
        diagnostics.reference_candidate_indices,
        -np.ones(3, dtype=np.int64),
    )
    assert diagnostics.propagated_scores.shape == (3, 2)
    assert diagnostics.raw_residual_scores.shape == (3, 2)


def test_terminal_phase_lift_preserves_bandlimited_fields() -> None:
    coarse = PeriodicFourierGrid(24)
    fine = PeriodicFourierGrid(96)
    coarse_phase = np.stack(
        (
            np.cos(3.0 * coarse.physical_points),
            0.25 * np.sin(5.0 * coarse.physical_points),
        ),
        axis=-1,
    )[None, None]
    expected = np.stack(
        (
            np.cos(3.0 * fine.physical_points),
            0.25 * np.sin(5.0 * fine.physical_points),
        ),
        axis=-1,
    )[None, None]

    lifted = lift_sine_gordon_terminal_states(
        coarse_phase,
        target_points=fine.num_points,
    )

    assert lifted.shape == expected.shape
    np.testing.assert_allclose(lifted, expected, rtol=0.0, atol=2.0e-14)
