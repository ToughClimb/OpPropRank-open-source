from __future__ import annotations

import numpy as np

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon import sine_gordon_defect
from opproprank.sine_gordon_data import (
    SineGordonTrajectoryDataset,
    generate_sine_gordon_inputs,
    make_sine_gordon_features,
    materialize_sine_gordon_inputs,
    materialize_sine_gordon_terminal_truth,
    materialize_sine_gordon_truth,
)


def test_input_generation_is_deterministic_and_semantically_unique() -> None:
    counts = {"id": 5, "frequency": 3, "parameter": 2, "combined": 4}
    first = generate_sine_gordon_inputs(
        root_seed=92021001,
        split="instance",
        stratum_counts=counts,
    )
    second = generate_sine_gordon_inputs(
        root_seed=92021001,
        split="instance",
        stratum_counts=counts,
    )

    assert first == second
    assert len(first) == sum(counts.values())
    assert len({record.sample_id for record in first}) == len(first)
    assert len({record.semantic_sha256 for record in first}) == len(first)
    assert {
        stratum: sum(record.stratum == stratum for record in first)
        for stratum in counts
    } == counts


def test_semantic_hash_does_not_depend_on_sample_or_split_metadata() -> None:
    first = generate_sine_gordon_inputs(
        root_seed=92021002,
        split="train",
        stratum_counts={"id": 1},
    )[0]
    record = first.__class__(
        **{
                **first.__dict__,
                "sample_id": "different-id",
                "split": "id_validation",
            }
        )
    assert first.semantic_sha256 == record.semantic_sha256


def test_materialized_truth_features_and_dataset_have_frozen_shapes() -> None:
    descriptors = generate_sine_gordon_inputs(
        root_seed=92021003,
        split="train",
        stratum_counts={"id": 12},
    )
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=1.0, num_physical_steps=32)
    arrays = materialize_sine_gordon_truth(
        descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    features = make_sine_gordon_features(arrays, grid=grid, time_grid=time_grid)
    dataset = SineGordonTrajectoryDataset(arrays, grid=grid, time_grid=time_grid)

    assert arrays.trajectory.shape == (12, 33, 32, 2)
    assert arrays.forcing.shape == (12, 33, 32)
    assert features.shape == (12, 33, 32, 6)
    assert dataset.features.shape == (12, 33, 32, 6)
    assert dataset.targets.shape == (12, 33, 32, 2)
    np.testing.assert_allclose(features[:, 0, :, 0], arrays.initial_displacement)
    np.testing.assert_allclose(features[:, 0, :, 1], arrays.initial_velocity)


def test_batched_truth_closes_the_discrete_defect() -> None:
    descriptors = generate_sine_gordon_inputs(
        root_seed=92021004,
        split="id_validation",
        stratum_counts={"id": 4},
    )
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32)
    arrays = materialize_sine_gordon_truth(
        descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    for index in range(len(descriptors)):
        defect = sine_gordon_defect(
            arrays.trajectory[index],
            initial_displacement=arrays.initial_displacement[index],
            initial_velocity=arrays.initial_velocity[index],
            wave_speed=float(arrays.wave_speed[index]),
            time_grid=time_grid,
            grid=grid,
            forcing=arrays.forcing[index],
        )
        assert defect.euclidean_norm() < 2.0e-13


def test_terminal_truth_matches_full_truth_across_descriptor_batches() -> None:
    descriptors = generate_sine_gordon_inputs(
        root_seed=92021006,
        split="audit",
        stratum_counts={"frequency": 3, "parameter": 2, "combined": 2},
    )
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32)
    full = materialize_sine_gordon_truth(
        descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    terminal = materialize_sine_gordon_terminal_truth(
        descriptors,
        grid=grid,
        time_grid=time_grid,
        batch_size=3,
    )

    assert terminal.shape == (7, grid.num_points, 2)
    np.testing.assert_array_equal(terminal, full.trajectory[:, -1])


def test_terminal_truth_requires_positive_batch_size() -> None:
    descriptors = generate_sine_gordon_inputs(
        root_seed=92021007,
        split="audit",
        stratum_counts={"frequency": 1},
    )
    with np.testing.assert_raises_regex(ValueError, "batch_size must be positive"):
        materialize_sine_gordon_terminal_truth(
            descriptors,
            grid=PeriodicFourierGrid(32),
            time_grid=TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32),
            batch_size=0,
        )


def test_pretruth_input_materialization_does_not_call_truth_solver(
    monkeypatch,
) -> None:
    descriptors = generate_sine_gordon_inputs(
        root_seed=92021005,
        split="audit",
        stratum_counts={"frequency": 2, "parameter": 2, "combined": 2},
    )
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.8, num_physical_steps=32)

    def forbidden_truth(*args, **kwargs):
        raise AssertionError("pretruth input materialization must not solve truth")

    monkeypatch.setattr(
        "opproprank.sine_gordon_data.solve_sine_gordon_truth_batched",
        forbidden_truth,
    )
    arrays = materialize_sine_gordon_inputs(
        descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    features = make_sine_gordon_features(arrays, grid=grid, time_grid=time_grid)
    assert features.shape == (6, 33, 32, 6)
    assert not hasattr(arrays, "trajectory")
