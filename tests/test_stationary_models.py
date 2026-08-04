from __future__ import annotations

import pytest
import torch

from opproprank.models import (
    CNO1dConfig,
    build_cno1d_trajectory,
    retarget_cno1d_trajectory,
    trainable_parameter_capacity,
)
from opproprank.stationary_models import (
    StationaryCNO2dConfig,
    StationaryFNO2dConfig,
    build_stationary_cno2d,
    build_stationary_fno2d,
    retarget_stationary_cno2d,
)


def _states_equal(
    first: torch.nn.Module,
    second: torch.nn.Module,
) -> bool:
    first_state = first.state_dict()
    second_state = second.state_dict()
    return set(first_state) == set(second_state) and all(
        torch.equal(first_state[name], second_state[name])
        for name in first_state
    )


def test_stationary_fno_has_complete_shape_and_exact_zero_boundary() -> None:
    model = build_stationary_fno2d(
        StationaryFNO2dConfig(
            width=4,
            modes_x=3,
            modes_y=3,
            num_layers=2,
            projection_width=8,
        )
    )
    features = torch.randn(2, 10, 10, 6)
    output = model(features)

    assert output.shape == (2, 10, 10)
    assert torch.count_nonzero(output[:, [0, -1], :]) == 0
    assert torch.count_nonzero(output[:, :, [0, -1]]) == 0
    assert torch.all(torch.isfinite(output))


def test_stationary_fno_same_module_accepts_multiple_grid_sizes() -> None:
    model = build_stationary_fno2d(
        StationaryFNO2dConfig(
            width=4,
            modes_x=3,
            modes_y=3,
            num_layers=1,
            projection_width=8,
        )
    )
    coarse = model(torch.randn(1, 10, 10, 6))
    fine = model(torch.randn(1, 18, 18, 6))

    assert coarse.shape == (1, 10, 10)
    assert fine.shape == (1, 18, 18)


def test_stationary_cno_retargets_grid_with_exact_same_checkpoint() -> None:
    torch.manual_seed(7)
    model = build_stationary_cno2d(
        StationaryCNO2dConfig(
            native_interior_size=8,
            layer_count=2,
            residual_blocks=1,
            neck_blocks=1,
            channel_multiplier=4,
        )
    ).double().eval()
    target = retarget_stationary_cno2d(model, interior_size=16)

    assert _states_equal(model, target)
    assert next(target.parameters()).dtype == torch.float64
    assert next(target.parameters()).device == next(model.parameters()).device
    assert target.training is False
    assert trainable_parameter_capacity(model) == trainable_parameter_capacity(
        target
    )
    coarse = model(torch.randn(1, 10, 10, 6, dtype=torch.float64))
    fine = target(torch.randn(1, 18, 18, 6, dtype=torch.float64))
    assert coarse.shape == (1, 10, 10)
    assert fine.shape == (1, 18, 18)
    assert torch.count_nonzero(coarse[:, [0, -1], :]) == 0
    assert torch.count_nonzero(fine[:, :, [0, -1]]) == 0


def test_burgers_cno_retarget_is_strict_and_capacity_invariant() -> None:
    torch.manual_seed(11)
    model = build_cno1d_trajectory(
        CNO1dConfig(
            spatial_size=16,
            layer_count=2,
            residual_blocks=1,
            neck_blocks=1,
            channel_multiplier=4,
        )
    ).double().eval()
    target = retarget_cno1d_trajectory(model, spatial_size=32)

    assert _states_equal(model, target)
    assert next(target.parameters()).dtype == torch.float64
    assert next(target.parameters()).device == next(model.parameters()).device
    assert target.training is False
    assert trainable_parameter_capacity(model) == trainable_parameter_capacity(
        target
    )
    assert model(
        torch.randn(1, 5, 16, 5, dtype=torch.float64)
    ).shape == (1, 5, 16)
    assert target(
        torch.randn(1, 5, 32, 5, dtype=torch.float64)
    ).shape == (1, 5, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cno_retarget_preserves_nondefault_cuda_device() -> None:
    burgers = build_cno1d_trajectory(
        CNO1dConfig(
            spatial_size=16,
            layer_count=1,
            residual_blocks=0,
            neck_blocks=0,
            channel_multiplier=4,
        )
    ).to(device="cuda", dtype=torch.float64).eval()
    stationary = build_stationary_cno2d(
        StationaryCNO2dConfig(
            native_interior_size=8,
            layer_count=1,
            residual_blocks=0,
            neck_blocks=0,
            channel_multiplier=4,
        )
    ).to(device="cuda", dtype=torch.float64).eval()

    burgers_target = retarget_cno1d_trajectory(burgers, spatial_size=32)
    stationary_target = retarget_stationary_cno2d(
        stationary,
        interior_size=16,
    )

    for source, target in (
        (burgers, burgers_target),
        (stationary, stationary_target),
    ):
        assert _states_equal(source, target)
        assert next(target.parameters()).device.type == "cuda"
        assert next(target.parameters()).dtype == torch.float64
        assert target.training is False


def test_protocol_scale_stationary_fno_cno_capacities_match_within_two_percent() -> None:
    fno = build_stationary_fno2d(StationaryFNO2dConfig())
    cno = build_stationary_cno2d(StationaryCNO2dConfig(channel_multiplier=40))
    fno_capacity = trainable_parameter_capacity(fno)["real_scalar_dof"]
    cno_capacity = trainable_parameter_capacity(cno)["real_scalar_dof"]

    assert abs(cno_capacity - fno_capacity) / fno_capacity < 0.02
