from __future__ import annotations

import pytest
import torch

from opproprank.models import (
    CNO1dConfig,
    FNO2dConfig,
    SpectralConv2d,
    _periodic_fourier_resample_1d,
    build_cno1d_trajectory,
    build_fno2d,
    count_trainable_parameters,
    trainable_parameter_capacity,
)


def test_legacy_config_positional_constructor_abi_is_preserved() -> None:
    fno = FNO2dConfig(5, 8, 3, 4, 2, 12, False)
    assert fno.enforce_initial_condition is False
    assert fno.output_channels == 1
    assert fno.initial_condition_channels == (0,)

    cno = CNO1dConfig(5, 16, 2, 1, 1, 8, "circular", False, False)
    assert cno.padding_mode == "circular"
    assert cno.use_batch_norm is False
    assert cno.enforce_initial_condition is False
    assert cno.output_channels == 1
    assert cno.initial_condition_channels == (0,)


def test_spectral_convolution_preserves_grid_and_backpropagates() -> None:
    layer = SpectralConv2d(
        in_channels=3,
        out_channels=5,
        modes_time=3,
        modes_space=4,
    )
    values = torch.randn(2, 3, 8, 12, requires_grad=True)
    output = layer(values)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == (2, 5, 8, 12)
    assert torch.isfinite(output).all()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()
    assert layer.positive_time_weights.grad is not None


def test_fno_outputs_complete_trajectory_and_enforces_initial_state() -> None:
    config = FNO2dConfig(
        input_channels=5,
        width=8,
        modes_time=3,
        modes_space=4,
        num_layers=2,
        projection_width=12,
        enforce_initial_condition=True,
    )
    model = build_fno2d(config)
    features = torch.randn(3, 8, 12, 5)
    initial = torch.linspace(-0.5, 0.5, 12)
    features[:, :, :, 0] = initial[None, None, :]
    features[:, :, :, 1] = 0.05
    features[:, :, :, 3] = torch.arange(12)[None, None, :] / 12.0
    features[:, :, :, 4] = torch.linspace(0.0, 1.0, 8)[None, :, None]

    trajectory = model(features)

    assert trajectory.shape == (3, 8, 12)
    assert torch.equal(trajectory[:, 0], initial.expand(3, -1))
    assert torch.isfinite(trajectory).all()
    assert count_trainable_parameters(model) > 0


def test_fno_supports_two_component_phase_space_trajectory() -> None:
    model = build_fno2d(
        FNO2dConfig(
            input_channels=6,
            width=8,
            modes_time=3,
            modes_space=4,
            num_layers=2,
            projection_width=12,
            output_channels=2,
            initial_condition_channels=(0, 1),
        )
    )
    features = torch.randn(2, 6, 12, 6)
    initial_displacement = torch.linspace(-0.4, 0.6, 12)
    initial_velocity = torch.linspace(0.3, -0.2, 12)
    features[:, :, :, 0] = initial_displacement[None, None, :]
    features[:, :, :, 1] = initial_velocity[None, None, :]

    trajectory = model(features)

    assert trajectory.shape == (2, 6, 12, 2)
    assert torch.equal(
        trajectory[:, 0, :, 0],
        initial_displacement.expand(2, -1),
    )
    assert torch.equal(
        trajectory[:, 0, :, 1],
        initial_velocity.expand(2, -1),
    )


def test_fno_config_round_trip_loads_identical_state() -> None:
    torch.manual_seed(12)
    config = FNO2dConfig(
        width=6,
        modes_time=2,
        modes_space=3,
        num_layers=1,
        projection_width=9,
    )
    first = build_fno2d(config)
    second = build_fno2d(config.to_dict())
    second.load_state_dict(first.state_dict())
    features = torch.randn(2, 6, 10, 5)
    features[:, :, :, 0] = features[:, :1, :, 0]

    with torch.no_grad():
        first_output = first(features)
        second_output = second(features)
    assert torch.equal(first_output, second_output)


def test_single_output_configs_preserve_legacy_serialized_keys() -> None:
    for config in (FNO2dConfig(), CNO1dConfig()):
        serialized = config.to_dict()
        assert "output_channels" not in serialized
        assert "initial_condition_channels" not in serialized


def test_capacity_counts_complex_parameters_as_two_real_dofs() -> None:
    fno = build_fno2d(
        FNO2dConfig(
            width=24,
            modes_time=6,
            modes_space=12,
            num_layers=4,
            projection_width=48,
        )
    )
    cno = build_cno1d_trajectory(
        CNO1dConfig(
            spatial_size=48,
            layer_count=3,
            residual_blocks=2,
            neck_blocks=3,
            channel_multiplier=37,
        )
    )

    assert trainable_parameter_capacity(fno) == {
        "torch_numel": 335_569,
        "real_scalar_dof": 667_345,
        "parameter_bytes": 2_669_380,
    }
    assert trainable_parameter_capacity(cno) == {
        "torch_numel": 677_603,
        "real_scalar_dof": 677_603,
        "parameter_bytes": 2_710_412,
    }


def _small_cno_config(**overrides: object) -> CNO1dConfig:
    values: dict[str, object] = {
        "input_channels": 5,
        "spatial_size": 8,
        "layer_count": 1,
        "residual_blocks": 1,
        "neck_blocks": 1,
        "channel_multiplier": 2,
        "padding_mode": "circular",
        "use_batch_norm": False,
        "enforce_initial_condition": True,
    }
    values.update(overrides)
    return CNO1dConfig(**values)


def test_cno_outputs_finite_trajectory_and_backpropagates() -> None:
    model = build_cno1d_trajectory(_small_cno_config())
    features = torch.randn(1, 2, 8, 5, requires_grad=True)

    trajectory = model(features)
    trajectory.square().mean().backward()

    assert trajectory.shape == (1, 2, 8)
    assert torch.isfinite(trajectory).all()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    parameter_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert parameter_gradients
    assert all(torch.isfinite(gradient).all() for gradient in parameter_gradients)
    assert count_trainable_parameters(model) > 0


def test_cno_supports_two_component_phase_space_trajectory() -> None:
    model = build_cno1d_trajectory(
        _small_cno_config(
            input_channels=6,
            output_channels=2,
            initial_condition_channels=(0, 1),
        )
    )
    features = torch.randn(2, 3, 8, 6)
    initial_displacement = torch.linspace(-0.5, 0.5, 8)
    initial_velocity = torch.linspace(0.25, -0.25, 8)
    features[:, :, :, 0] = initial_displacement[None, None, :]
    features[:, :, :, 1] = initial_velocity[None, None, :]

    trajectory = model(features)

    assert trajectory.shape == (2, 3, 8, 2)
    assert torch.equal(
        trajectory[:, 0, :, 0],
        initial_displacement.expand(2, -1),
    )
    assert torch.equal(
        trajectory[:, 0, :, 1],
        initial_velocity.expand(2, -1),
    )


def test_periodic_fourier_resampling_preserves_resolved_mode() -> None:
    input_size = 8
    output_size = 16
    input_points = torch.arange(input_size, dtype=torch.float64)
    output_points = torch.arange(output_size, dtype=torch.float64)
    values = torch.sin(2.0 * torch.pi * 2.0 * input_points / input_size)

    upsampled = _periodic_fourier_resample_1d(values, output_size)
    expected = torch.sin(
        2.0 * torch.pi * 2.0 * output_points / output_size
    )
    restored = _periodic_fourier_resample_1d(upsampled, input_size)

    torch.testing.assert_close(upsampled, expected, rtol=0.0, atol=1.0e-12)
    torch.testing.assert_close(restored, values, rtol=0.0, atol=1.0e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cno_cuda_backward_obeys_deterministic_algorithm_gate() -> None:
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        model = build_cno1d_trajectory(_small_cno_config()).cuda()
        features = torch.randn(1, 2, 8, 5, device="cuda", requires_grad=True)

        model(features).square().mean().backward()
        torch.cuda.synchronize()

        assert features.grad is not None
        assert torch.isfinite(features.grad).all()
    finally:
        torch.use_deterministic_algorithms(previous)


def test_cno_enforces_exact_initial_state() -> None:
    model = build_cno1d_trajectory(_small_cno_config())
    features = torch.randn(2, 3, 8, 5)
    initial = torch.linspace(-0.75, 0.5, 8)
    features[:, :, :, 0] = initial[None, None, :]

    trajectory = model(features)

    assert torch.equal(trajectory[:, 0], initial.expand(2, -1))


def test_cno_config_round_trip_loads_identical_state() -> None:
    torch.manual_seed(27)
    config = _small_cno_config(
        layer_count=2,
        residual_blocks=0,
        neck_blocks=0,
    )
    restored_config = CNO1dConfig.from_mapping(config.to_dict())
    first = build_cno1d_trajectory(config).eval()
    second = build_cno1d_trajectory(restored_config).eval()
    second.load_state_dict(first.state_dict())
    features = torch.randn(1, 2, 8, 5)
    features[:, :, :, 0] = features[:, :1, :, 0]

    with torch.no_grad():
        first_output = first(features)
        second_output = second(features)

    assert restored_config == config
    assert restored_config.to_dict() == config.to_dict()
    torch.testing.assert_close(first_output, second_output, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_channels": 4},
        {"spatial_size": 0},
        {"spatial_size": 10},
        {"layer_count": 0},
        {"residual_blocks": -1},
        {"neck_blocks": -1},
        {"channel_multiplier": 1},
        {"padding_mode": "zeros"},
        {"use_batch_norm": 1},
        {"enforce_initial_condition": 0},
    ],
)
def test_cno_rejects_invalid_config(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CNO1dConfig(**overrides)


def test_cno_convolutions_wrap_across_periodic_boundary() -> None:
    model = build_cno1d_trajectory(
        _small_cno_config(residual_blocks=0, neck_blocks=0)
    )
    convolutions = [
        module for module in model.modules() if isinstance(module, torch.nn.Conv1d)
    ]

    assert convolutions
    assert all(convolution.padding_mode == "circular" for convolution in convolutions)

    convolution = convolutions[0]
    values = torch.zeros(1, convolution.in_channels, 8)
    values[0, 0, -1] = 2.0
    with torch.no_grad():
        convolution.weight.zero_()
        assert convolution.bias is not None
        convolution.bias.zero_()
        convolution.weight[0, 0, 0] = 1.0

    output = convolution(values)

    assert output[0, 0, 0].item() == pytest.approx(2.0)
