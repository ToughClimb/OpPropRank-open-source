from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import opproprank.sine_gordon_training as sine_gordon_training

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon_data import (
    SineGordonTruthArrays,
    generate_sine_gordon_inputs,
    materialize_sine_gordon_inputs,
    materialize_sine_gordon_truth,
)
from opproprank.sine_gordon_training import (
    SineGordonEvaluationMetrics,
    SineGordonTrainingConfig,
    build_sine_gordon_model,
    predict_sine_gordon_checkpoints,
    sine_gordon_capacity_contract,
    train_sine_gordon_seed,
)


class _SentinelTrajectoryModel(nn.Module):
    """Small differentiable model used to exercise fail-closed branches."""

    def __init__(
        self,
        *,
        nonfinite_forward: bool = False,
        nonfinite_state: bool = False,
    ) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.nonfinite_forward = nonfinite_forward
        self.nonfinite_state = nonfinite_state
        self.config = SimpleNamespace(to_dict=lambda: {"sentinel": True})

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output = features[..., :2] * self.scale
        if self.nonfinite_forward:
            output = output * torch.full((), float("nan"), device=output.device)
        return output

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        if self.nonfinite_state:
            state["scale"] = torch.full_like(state["scale"], float("nan"))
        return state


@pytest.fixture(scope="module")
def tiny_training_case():
    grid = PeriodicFourierGrid(16)
    time_grid = TimeGrid.uniform(physical_final_time=0.1, num_physical_steps=4)
    train = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022501,
            split="train",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    validation = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022502,
            split="id_validation",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    return grid, time_grid, train, validation


def test_default_fno_and_cno_capacity_gap_is_below_two_percent() -> None:
    contract = sine_gordon_capacity_contract(spatial_size=48)
    assert contract["passed"] is True
    assert contract["relative_real_scalar_dof_gap"] < 0.02


def test_two_component_model_configs_round_trip() -> None:
    for architecture in ("fno", "cno"):
        first = build_sine_gordon_model(architecture, spatial_size=48)
        config = first.config.to_dict()
        assert config["output_channels"] == 2
        assert tuple(config["initial_condition_channels"]) == (0, 1)


def test_tiny_cpu_training_persists_frozen_checkpoint(tmp_path: Path) -> None:
    grid = PeriodicFourierGrid(32)
    time_grid = TimeGrid.uniform(physical_final_time=0.4, num_physical_steps=12)
    train = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022001,
            split="train",
            stratum_counts={"id": 8},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    validation = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022002,
            split="id_validation",
            stratum_counts={"id": 4},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    result = train_sine_gordon_seed(
        train,
        validation,
        grid=grid,
        time_grid=time_grid,
        config=SineGordonTrainingConfig(
            architecture="fno",
            seed=92022003,
            epochs=1,
            checkpoint_epochs=(1,),
            batch_size=4,
            evaluation_batch_size=4,
        ),
        artifact_directory=tmp_path / "training",
        device="cpu",
    )
    checkpoint = result["checkpoints"][0]
    payload = torch.load(checkpoint["path"], map_location="cpu", weights_only=False)

    assert result["fresh_ood_truth_accessed"] is False
    assert result["training_data_boundary"]["passed"] is True
    assert result["peak_cuda_memory_bytes"] == 0
    assert len(checkpoint["state_dict_sha256"]) == 64
    assert len(result["history"]) == 1
    assert payload["epoch"] == 1
    assert payload["id_metrics"]["finite"] is True
    assert payload["id_metrics"]["exact_initial_condition"] is True
    assert Path(result["result_path"]).is_file()

    truth_free_validation = materialize_sine_gordon_inputs(
        validation.descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    predictions = predict_sine_gordon_checkpoints(
        [Path(checkpoint["path"])],
        truth_free_validation,
        grid=grid,
        time_grid=time_grid,
        device="cpu",
        batch_size=2,
    )
    assert predictions.shape == (4, 1, 13, 32, 2)
    assert torch.isfinite(torch.from_numpy(predictions)).all()
    try:
        predict_sine_gordon_checkpoints(
            [Path(checkpoint["path"])],
            validation,
            grid=grid,
            time_grid=time_grid,
            device="cpu",
        )
    except TypeError as error:
        assert "truth-bearing arrays are forbidden" in str(error)
    else:
        raise AssertionError("pre-reveal inference accepted truth-bearing arrays")


def test_training_rejects_ood_or_overlapping_truth(tmp_path: Path) -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = TimeGrid.uniform(physical_final_time=0.2, num_physical_steps=8)
    train = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022101,
            split="train",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    ood = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022102,
            split="deployment",
            stratum_counts={"combined": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    config = SineGordonTrainingConfig(
        architecture="fno",
        seed=92022103,
        epochs=1,
        checkpoint_epochs=(1,),
        batch_size=2,
    )
    try:
        train_sine_gordon_seed(
            train,
            ood,
            grid=grid,
            time_grid=time_grid,
            config=config,
            artifact_directory=tmp_path / "ood",
            device="cpu",
        )
    except ValueError as error:
        assert "id_validation" in str(error)
    else:
        raise AssertionError("training accepted OOD truth as ID validation")

    duplicated_validation = SineGordonTruthArrays(
        sample_ids=train.sample_ids,
        semantic_sha256=train.semantic_sha256,
        strata=train.strata,
        initial_displacement=train.initial_displacement,
        initial_velocity=train.initial_velocity,
        wave_speed=train.wave_speed,
        forcing=train.forcing,
        descriptors=tuple(
            type(record)(
                **{
                    **record.__dict__,
                    "split": "id_validation",
                }
            )
            for record in train.descriptors
        ),
        trajectory=train.trajectory,
    )
    try:
        train_sine_gordon_seed(
            train,
            duplicated_validation,
            grid=grid,
            time_grid=time_grid,
            config=config,
            artifact_directory=tmp_path / "overlap",
            device="cpu",
        )
    except ValueError as error:
        assert "semantic hashes" in str(error) or "disjoint" in str(error)
    else:
        raise AssertionError("training accepted overlapping supervised inputs")


def test_descriptor_rejects_combined_input_relabelled_as_id() -> None:
    combined = generate_sine_gordon_inputs(
        root_seed=92022201,
        split="deployment",
        stratum_counts={"combined": 1},
    )[0]
    try:
        replace(combined, split="train", stratum="id")
    except ValueError as error:
        assert "declared stratum" in str(error)
    else:
        raise AssertionError("combined OOD descriptor was relabelled as ID")


def test_training_rejects_numeric_payload_not_bound_to_descriptor(
    tmp_path: Path,
) -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = TimeGrid.uniform(physical_final_time=0.2, num_physical_steps=8)
    train = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022301,
            split="train",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    validation = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022302,
            split="id_validation",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    forged = SineGordonTruthArrays(
        sample_ids=train.sample_ids,
        semantic_sha256=train.semantic_sha256,
        strata=train.strata,
        initial_displacement=train.initial_displacement + 0.125,
        initial_velocity=train.initial_velocity,
        wave_speed=train.wave_speed,
        forcing=train.forcing,
        descriptors=train.descriptors,
        trajectory=train.trajectory,
    )
    config = SineGordonTrainingConfig(
        architecture="fno",
        seed=92022303,
        epochs=1,
        checkpoint_epochs=(1,),
        batch_size=2,
    )
    try:
        train_sine_gordon_seed(
            forged,
            validation,
            grid=grid,
            time_grid=time_grid,
            config=config,
            artifact_directory=tmp_path / "forged",
            device="cpu",
        )
    except ValueError as error:
        assert "not bound to its descriptors" in str(error)
    else:
        raise AssertionError("training accepted a forged numerical payload")


def test_training_rejects_trajectory_not_bound_to_solver_truth(
    tmp_path: Path,
) -> None:
    grid = PeriodicFourierGrid(24)
    time_grid = TimeGrid.uniform(physical_final_time=0.2, num_physical_steps=8)
    train = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022401,
            split="train",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    validation = materialize_sine_gordon_truth(
        generate_sine_gordon_inputs(
            root_seed=92022402,
            split="id_validation",
            stratum_counts={"id": 2},
        ),
        grid=grid,
        time_grid=time_grid,
    )
    tampered_trajectory = train.trajectory.copy()
    tampered_trajectory[0, -1, 0, 0] += 1.0e-8
    forged = SineGordonTruthArrays(
        sample_ids=train.sample_ids,
        semantic_sha256=train.semantic_sha256,
        strata=train.strata,
        initial_displacement=train.initial_displacement,
        initial_velocity=train.initial_velocity,
        wave_speed=train.wave_speed,
        forcing=train.forcing,
        descriptors=train.descriptors,
        trajectory=tampered_trajectory,
    )
    config = SineGordonTrainingConfig(
        architecture="fno",
        seed=92022403,
        epochs=1,
        checkpoint_epochs=(1,),
        batch_size=2,
    )
    try:
        train_sine_gordon_seed(
            forged,
            validation,
            grid=grid,
            time_grid=time_grid,
            config=config,
            artifact_directory=tmp_path / "forged_truth",
            device="cpu",
        )
    except ValueError as error:
        assert "not the solver truth" in str(error)
    else:
        raise AssertionError("training accepted a forged truth trajectory")


def _sentinel_training_config(seed: int) -> SineGordonTrainingConfig:
    return SineGordonTrainingConfig(
        architecture="fno",
        seed=seed,
        epochs=1,
        checkpoint_epochs=(1,),
        batch_size=2,
        evaluation_batch_size=2,
    )


def test_training_fails_closed_on_nonfinite_epoch_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_training_case,
) -> None:
    grid, time_grid, train, validation = tiny_training_case
    monkeypatch.setattr(
        sine_gordon_training,
        "build_sine_gordon_model",
        lambda *args, **kwargs: _SentinelTrajectoryModel(nonfinite_forward=True),
    )

    with pytest.raises(FloatingPointError, match="non-finite sine-Gordon training loss"):
        train_sine_gordon_seed(
            train,
            validation,
            grid=grid,
            time_grid=time_grid,
            config=_sentinel_training_config(92022503),
            artifact_directory=tmp_path / "nonfinite_loss",
            device="cpu",
        )


@pytest.mark.parametrize(
    ("finite", "exact_initial_condition"),
    ((False, True), (True, False)),
)
def test_training_fails_closed_on_invalid_checkpoint_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_training_case,
    finite: bool,
    exact_initial_condition: bool,
) -> None:
    grid, time_grid, train, validation = tiny_training_case
    monkeypatch.setattr(
        sine_gordon_training,
        "build_sine_gordon_model",
        lambda *args, **kwargs: _SentinelTrajectoryModel(),
    )
    monkeypatch.setattr(
        sine_gordon_training,
        "_evaluate",
        lambda *args, **kwargs: SineGordonEvaluationMetrics(
            sample_count=2,
            finite=finite,
            mse=0.0 if finite else float("inf"),
            relative_phase_l2=0.0 if finite else float("inf"),
            terminal_relative_phase_l2=0.0 if finite else float("inf"),
            exact_initial_condition=exact_initial_condition,
            inference_seconds=0.0,
        ),
    )

    with pytest.raises(FloatingPointError, match="finite/exact-constraint"):
        train_sine_gordon_seed(
            train,
            validation,
            grid=grid,
            time_grid=time_grid,
            config=_sentinel_training_config(92022504),
            artifact_directory=(
                tmp_path / f"invalid_metrics_{finite}_{exact_initial_condition}"
            ),
            device="cpu",
        )


def test_training_fails_closed_on_nonfinite_checkpoint_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_training_case,
) -> None:
    grid, time_grid, train, validation = tiny_training_case
    monkeypatch.setattr(
        sine_gordon_training,
        "build_sine_gordon_model",
        lambda *args, **kwargs: _SentinelTrajectoryModel(nonfinite_state=True),
    )
    monkeypatch.setattr(
        sine_gordon_training,
        "_evaluate",
        lambda *args, **kwargs: SineGordonEvaluationMetrics(
            sample_count=2,
            finite=True,
            mse=0.0,
            relative_phase_l2=0.0,
            terminal_relative_phase_l2=0.0,
            exact_initial_condition=True,
            inference_seconds=0.0,
        ),
    )

    with pytest.raises(FloatingPointError, match="non-finite sine-Gordon model state"):
        train_sine_gordon_seed(
            train,
            validation,
            grid=grid,
            time_grid=time_grid,
            config=_sentinel_training_config(92022505),
            artifact_directory=tmp_path / "nonfinite_state",
            device="cpu",
        )
