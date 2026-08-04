"""PyTorch neural-operator models used by the Burgers smoke pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FNO2dConfig:
    """Serializable architecture contract for a time-space FNO."""

    input_channels: int = 5
    width: int = 24
    modes_time: int = 6
    modes_space: int = 12
    num_layers: int = 4
    projection_width: int = 48
    enforce_initial_condition: bool = True
    output_channels: int = 1
    initial_condition_channels: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        integer_fields = (
            self.input_channels,
            self.width,
            self.modes_time,
            self.modes_space,
            self.num_layers,
            self.projection_width,
            self.output_channels,
        )
        if any(value < 1 or int(value) != value for value in integer_fields):
            raise ValueError("all FNO dimensions and mode counts must be positive integers")
        if self.input_channels < 5:
            raise ValueError(
                "input_channels must include u0, viscosity, forcing, x, and t"
            )
        if len(self.initial_condition_channels) != self.output_channels:
            raise ValueError(
                "initial_condition_channels must contain one index per output channel"
            )
        if len(set(self.initial_condition_channels)) != len(
            self.initial_condition_channels
        ):
            raise ValueError("initial_condition_channels must be unique")
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= self.input_channels
            for index in self.initial_condition_channels
        ):
            raise ValueError(
                "initial_condition_channels must index available input channels"
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FNO2dConfig":
        return cls(
            input_channels=int(values.get("input_channels", 5)),
            width=int(values["width"]),
            modes_time=int(values["modes_time"]),
            modes_space=int(values["modes_space"]),
            num_layers=int(values["num_layers"]),
            projection_width=int(values["projection_width"]),
            output_channels=int(values.get("output_channels", 1)),
            initial_condition_channels=tuple(
                int(index)
                for index in values.get("initial_condition_channels", (0,))
            ),
            enforce_initial_condition=bool(
                values.get("enforce_initial_condition", True)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        # Preserve the byte-level legacy Burgers contract.  Multi-output
        # phase-space models opt into the two new fields explicitly, while
        # every existing single-output manifest remains schema-identical.
        if self.output_channels == 1 and self.initial_condition_channels == (0,):
            values.pop("output_channels")
            values.pop("initial_condition_channels")
        return values


@dataclass(frozen=True)
class CNO1dConfig:
    """Serializable architecture contract for a periodic spatial CNO."""

    input_channels: int = 5
    spatial_size: int = 48
    layer_count: int = 3
    residual_blocks: int = 2
    neck_blocks: int = 3
    channel_multiplier: int = 24
    padding_mode: str = "circular"
    use_batch_norm: bool = False
    enforce_initial_condition: bool = True
    output_channels: int = 1
    initial_condition_channels: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        positive_integer_fields = {
            "input_channels": self.input_channels,
            "spatial_size": self.spatial_size,
            "layer_count": self.layer_count,
            "channel_multiplier": self.channel_multiplier,
            "output_channels": self.output_channels,
        }
        for name, value in positive_integer_fields.items():
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        nonnegative_integer_fields = {
            "residual_blocks": self.residual_blocks,
            "neck_blocks": self.neck_blocks,
        }
        for name, value in nonnegative_integer_fields.items():
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.input_channels < 5:
            raise ValueError(
                "input_channels must include u0, viscosity, forcing, x, and t"
            )
        if len(self.initial_condition_channels) != self.output_channels:
            raise ValueError(
                "initial_condition_channels must contain one index per output channel"
            )
        if len(set(self.initial_condition_channels)) != len(
            self.initial_condition_channels
        ):
            raise ValueError("initial_condition_channels must be unique")
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= self.input_channels
            for index in self.initial_condition_channels
        ):
            raise ValueError(
                "initial_condition_channels must index available input channels"
            )
        if self.channel_multiplier < 2:
            raise ValueError("channel_multiplier must be at least 2")
        required_divisor = 2**self.layer_count
        if self.spatial_size % required_divisor:
            raise ValueError(
                "spatial_size must be divisible by "
                f"2 ** layer_count ({required_divisor})"
            )
        if self.padding_mode != "circular":
            raise ValueError(
                "padding_mode must be 'circular' for periodic spatial convolutions"
            )
        if not isinstance(self.use_batch_norm, bool):
            raise ValueError("use_batch_norm must be a boolean")
        if not isinstance(self.enforce_initial_condition, bool):
            raise ValueError("enforce_initial_condition must be a boolean")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "CNO1dConfig":
        return cls(
            input_channels=values.get("input_channels", 5),
            spatial_size=values.get("spatial_size", 48),
            layer_count=values.get("layer_count", 3),
            residual_blocks=values.get("residual_blocks", 2),
            neck_blocks=values.get("neck_blocks", 3),
            channel_multiplier=values.get("channel_multiplier", 24),
            output_channels=values.get("output_channels", 1),
            initial_condition_channels=tuple(
                int(index)
                for index in values.get("initial_condition_channels", (0,))
            ),
            padding_mode=values.get("padding_mode", "circular"),
            use_batch_norm=values.get("use_batch_norm", False),
            enforce_initial_condition=values.get(
                "enforce_initial_condition",
                True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if self.output_channels == 1 and self.initial_condition_channels == (0,):
            values.pop("output_channels")
            values.pop("initial_condition_channels")
        return values


class SpectralConv2d(nn.Module):
    """Low-mode complex Fourier convolution over time and periodic space."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_time: int,
        modes_space: int,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, modes_time, modes_space) < 1:
            raise ValueError("spectral convolution dimensions must be positive")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes_time = int(modes_time)
        self.modes_space = int(modes_space)
        scale = 1.0 / (self.in_channels * self.out_channels) ** 0.5
        shape = (
            self.in_channels,
            self.out_channels,
            self.modes_time,
            self.modes_space,
        )
        self.positive_time_weights = nn.Parameter(
            scale * torch.randn(*shape, dtype=torch.cfloat)
        )
        self.negative_time_weights = nn.Parameter(
            scale * torch.randn(*shape, dtype=torch.cfloat)
        )

    @staticmethod
    def _multiply_modes(inputs: Tensor, weights: Tensor) -> Tensor:
        return torch.einsum("bctk,cotk->botk", inputs, weights)

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                "spectral input must have shape "
                f"(batch, {self.in_channels}, time, space)"
            )
        _, _, num_time, num_space = values.shape
        if 2 * self.modes_time > num_time:
            raise ValueError(
                "time grid is too short for disjoint positive/negative FNO modes"
            )
        available_space_modes = num_space // 2 + 1
        if self.modes_space > available_space_modes:
            raise ValueError("space grid has fewer rFFT modes than requested")

        transformed = torch.fft.rfft2(values, dim=(-2, -1), norm="ortho")
        output = torch.zeros(
            values.shape[0],
            self.out_channels,
            num_time,
            available_space_modes,
            device=values.device,
            dtype=transformed.dtype,
        )
        mt = self.modes_time
        mx = self.modes_space
        output[:, :, :mt, :mx] = self._multiply_modes(
            transformed[:, :, :mt, :mx],
            self.positive_time_weights,
        )
        output[:, :, -mt:, :mx] = self._multiply_modes(
            transformed[:, :, -mt:, :mx],
            self.negative_time_weights,
        )
        return torch.fft.irfft2(
            output,
            s=(num_time, num_space),
            dim=(-2, -1),
            norm="ortho",
        )


class FNO2dTrajectory(nn.Module):
    """Map Burgers input fields on a time-space grid to a full trajectory.

    Input shape is ``(batch, time, space, channels)`` with the first five
    channels ordered as ``u0, viscosity, forcing, x_normalized, t_normalized``.
    The returned tensor has shape ``(batch, time, space)``.
    """

    required_input_channels = (
        "initial_state",
        "viscosity",
        "forcing",
        "x_normalized",
        "t_normalized",
    )

    def __init__(self, config: FNO2dConfig) -> None:
        super().__init__()
        self.config = config
        self.lift = nn.Linear(config.input_channels, config.width)
        self.spectral_layers = nn.ModuleList(
            [
                SpectralConv2d(
                    config.width,
                    config.width,
                    config.modes_time,
                    config.modes_space,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.local_layers = nn.ModuleList(
            [nn.Conv2d(config.width, config.width, kernel_size=1) for _ in range(config.num_layers)]
        )
        self.project_hidden = nn.Linear(config.width, config.projection_width)
        self.project_output = nn.Linear(
            config.projection_width,
            config.output_channels,
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4:
            raise ValueError("features must have shape (batch, time, space, channels)")
        if features.shape[-1] != self.config.input_channels:
            raise ValueError(
                f"features must contain {self.config.input_channels} channels"
            )
        if not features.is_floating_point():
            raise ValueError("features must use a floating-point dtype")

        values = self.lift(features).permute(0, 3, 1, 2)
        for spectral, local in zip(
            self.spectral_layers,
            self.local_layers,
            strict=True,
        ):
            values = F.gelu(spectral(values) + local(values))
        values = values.permute(0, 2, 3, 1)
        prediction = self.project_output(F.gelu(self.project_hidden(values)))
        if self.config.output_channels == 1:
            initial_state = features[
                :, 0, :, self.config.initial_condition_channels[0]
            ]
            trajectory = prediction.squeeze(-1) + initial_state[:, None, :]
            if self.config.enforce_initial_condition:
                trajectory = torch.cat(
                    (initial_state[:, None, :], trajectory[:, 1:, :]),
                    dim=1,
                )
            return trajectory

        initial_state = features[
            :,
            0,
            :,
            list(self.config.initial_condition_channels),
        ]
        trajectory = prediction + initial_state[:, None, :, :]
        if self.config.enforce_initial_condition:
            trajectory = torch.cat(
                (initial_state[:, None, :, :], trajectory[:, 1:, :, :]),
                dim=1,
            )
        return trajectory


class CNOLeakyReLU1d(nn.Module):
    """Continuous-discrete activation used by the simplified CNO1d.

    The feature field is first oversampled by a factor of two, transformed by
    a LeakyReLU, and spectrally antialiased onto the requested periodic grid.
    Fourier resampling is used instead of the upstream bicubic kernel because
    the latter has no deterministic CUDA backward in PyTorch 2.10.
    """

    def __init__(self, in_size: int, out_size: int) -> None:
        super().__init__()
        self.in_size = int(in_size)
        self.out_size = int(out_size)
        self.activation = nn.LeakyReLU()

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 3 or values.shape[-1] != self.in_size:
            raise ValueError(
                "CNO activation input must have shape "
                f"(batch, channels, {self.in_size})"
            )
        oversampled = _periodic_fourier_resample_1d(
            values,
            2 * self.in_size,
        )
        activated = self.activation(oversampled)
        return _periodic_fourier_resample_1d(
            activated,
            self.out_size,
        )


def _periodic_fourier_resample_1d(
    values: Tensor,
    output_size: int,
) -> Tensor:
    """Band-limited periodic resampling with correct even-grid Nyquist weight.

    The ``norm="forward"`` convention makes Fourier coefficients independent
    of grid size. The Nyquist adjustment matches real-valued Fourier
    resampling: a unique Nyquist coefficient is split when upsampling and a
    conjugate pair is joined when downsampling.
    """

    if values.ndim < 1 or not values.is_floating_point():
        raise ValueError("periodic resampling expects a real floating tensor")
    input_size = values.shape[-1]
    if (
        isinstance(output_size, bool)
        or not isinstance(output_size, int)
        or output_size < 1
    ):
        raise ValueError("output_size must be a positive integer")
    if input_size == output_size:
        return values

    input_spectrum = torch.fft.rfft(
        values,
        dim=-1,
        norm="forward",
    )
    output_spectrum = torch.zeros(
        *values.shape[:-1],
        output_size // 2 + 1,
        dtype=input_spectrum.dtype,
        device=values.device,
    )
    shared_size = min(input_size, output_size)
    shared_frequency_count = shared_size // 2 + 1
    output_spectrum[..., :shared_frequency_count] = input_spectrum[
        ..., :shared_frequency_count
    ]
    if shared_size % 2 == 0:
        nyquist_index = shared_size // 2
        if output_size < input_size:
            output_spectrum[..., nyquist_index] *= 2.0
        else:
            output_spectrum[..., nyquist_index] *= 0.5
    return torch.fft.irfft(
        output_spectrum,
        n=output_size,
        dim=-1,
        norm="forward",
    )


class CNOBlock1d(nn.Module):
    """Periodic convolution, optional normalization, and CNO activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        in_size: int,
        out_size: int,
        *,
        padding_mode: str,
        use_batch_norm: bool,
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.batch_norm = (
            nn.BatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
        )
        self.activation = CNOLeakyReLU1d(in_size, out_size)

    def forward(self, values: Tensor) -> Tensor:
        return self.activation(self.batch_norm(self.convolution(values)))


class LiftProjectBlock1d(nn.Module):
    """CNO lifting/projection block from the simplified reference model."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        size: int,
        *,
        padding_mode: str,
        latent_channels: int = 64,
    ) -> None:
        super().__init__()
        self.intermediate = CNOBlock1d(
            in_channels,
            latent_channels,
            size,
            size,
            padding_mode=padding_mode,
            use_batch_norm=False,
        )
        self.convolution = nn.Conv1d(
            latent_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.convolution(self.intermediate(values))


class ResidualBlock1d(nn.Module):
    """Two periodic convolutions with a continuous-discrete activation."""

    def __init__(
        self,
        channels: int,
        size: int,
        *,
        padding_mode: str,
        use_batch_norm: bool,
    ) -> None:
        super().__init__()
        self.convolution1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.convolution2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        if use_batch_norm:
            self.batch_norm1: nn.Module = nn.BatchNorm1d(channels)
            self.batch_norm2: nn.Module = nn.BatchNorm1d(channels)
        else:
            self.batch_norm1 = nn.Identity()
            self.batch_norm2 = nn.Identity()
        self.activation = CNOLeakyReLU1d(size, size)

    def forward(self, values: Tensor) -> Tensor:
        transformed = self.convolution1(values)
        transformed = self.batch_norm1(transformed)
        transformed = self.activation(transformed)
        transformed = self.convolution2(transformed)
        transformed = self.batch_norm2(transformed)
        return values + transformed


class ResidualNetwork1d(nn.Module):
    """Stack of same-resolution residual blocks."""

    def __init__(
        self,
        channels: int,
        size: int,
        block_count: int,
        *,
        padding_mode: str,
        use_batch_norm: bool,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                ResidualBlock1d(
                    channels,
                    size,
                    padding_mode=padding_mode,
                    use_batch_norm=use_batch_norm,
                )
                for _ in range(block_count)
            ]
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.blocks(values)


class CNO1d(nn.Module):
    """Simplified CNO1d U-net with periodic spatial convolutions.

    The module follows ``CNO1d_simplified/CNO1d.py`` from the pinned upstream
    source recorded in ``LICENSES/CNO-MIT.txt``. Its input and output use
    channel-first one-dimensional grids.
    """

    def __init__(self, config: CNO1dConfig) -> None:
        super().__init__()
        self.config = config
        layer_count = config.layer_count
        lift_channels = config.channel_multiplier // 2

        encoder_channels = [lift_channels]
        encoder_channels.extend(
            (2**level) * config.channel_multiplier
            for level in range(layer_count)
        )
        decoder_input_channels = list(reversed(encoder_channels[1:]))
        decoder_output_channels = list(reversed(encoder_channels[:-1]))
        for level in range(1, layer_count):
            decoder_input_channels[level] *= 2

        encoder_sizes = [
            config.spatial_size // (2**level)
            for level in range(layer_count + 1)
        ]
        decoder_sizes = [
            config.spatial_size // (2 ** (layer_count - level))
            for level in range(layer_count + 1)
        ]

        self.lift = LiftProjectBlock1d(
            config.input_channels,
            encoder_channels[0],
            config.spatial_size,
            padding_mode=config.padding_mode,
        )
        self.project = LiftProjectBlock1d(
            encoder_channels[0] + decoder_output_channels[-1],
            config.output_channels,
            config.spatial_size,
            padding_mode=config.padding_mode,
        )
        self.encoder = nn.ModuleList(
            [
                CNOBlock1d(
                    encoder_channels[level],
                    encoder_channels[level + 1],
                    encoder_sizes[level],
                    encoder_sizes[level + 1],
                    padding_mode=config.padding_mode,
                    use_batch_norm=config.use_batch_norm,
                )
                for level in range(layer_count)
            ]
        )
        self.skip_expansion = nn.ModuleList(
            [
                CNOBlock1d(
                    encoder_channels[level],
                    encoder_channels[level],
                    encoder_sizes[level],
                    decoder_sizes[layer_count - level],
                    padding_mode=config.padding_mode,
                    use_batch_norm=config.use_batch_norm,
                )
                for level in range(layer_count + 1)
            ]
        )
        self.decoder = nn.ModuleList(
            [
                CNOBlock1d(
                    decoder_input_channels[level],
                    decoder_output_channels[level],
                    decoder_sizes[level],
                    decoder_sizes[level + 1],
                    padding_mode=config.padding_mode,
                    use_batch_norm=config.use_batch_norm,
                )
                for level in range(layer_count)
            ]
        )
        self.residual_networks = nn.ModuleList(
            [
                ResidualNetwork1d(
                    encoder_channels[level],
                    encoder_sizes[level],
                    config.residual_blocks,
                    padding_mode=config.padding_mode,
                    use_batch_norm=config.use_batch_norm,
                )
                for level in range(layer_count)
            ]
        )
        self.neck = ResidualNetwork1d(
            encoder_channels[layer_count],
            encoder_sizes[layer_count],
            config.neck_blocks,
            padding_mode=config.padding_mode,
            use_batch_norm=config.use_batch_norm,
        )

    def forward(self, values: Tensor) -> Tensor:
        if (
            values.ndim != 3
            or values.shape[1] != self.config.input_channels
            or values.shape[2] != self.config.spatial_size
        ):
            raise ValueError(
                "CNO1d input must have shape "
                f"(batch, {self.config.input_channels}, "
                f"{self.config.spatial_size})"
            )

        values = self.lift(values)
        skip_values = []
        for residual_network, encoder_block in zip(
            self.residual_networks,
            self.encoder,
            strict=True,
        ):
            skip_values.append(residual_network(values))
            values = encoder_block(values)

        values = self.neck(values)
        for level, decoder_block in enumerate(self.decoder):
            expansion_index = self.config.layer_count - level
            if level == 0:
                values = self.skip_expansion[expansion_index](values)
            else:
                expanded_skip = self.skip_expansion[expansion_index](
                    skip_values[-level]
                )
                values = torch.cat((values, expanded_skip), dim=1)
            values = decoder_block(values)

        values = torch.cat(
            (values, self.skip_expansion[0](skip_values[0])),
            dim=1,
        )
        return self.project(values)


class CNO1dTrajectory(nn.Module):
    """Apply a periodic spatial CNO independently at every query time.

    Input channels follow the same ``(batch, time, space, channels)`` contract
    as :class:`FNO2dTrajectory`. Time is folded into the batch dimension, so no
    convolution or periodic padding is ever applied across query times.
    """

    required_input_channels = FNO2dTrajectory.required_input_channels

    def __init__(self, config: CNO1dConfig) -> None:
        super().__init__()
        self.config = config
        self.operator = CNO1d(config)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4:
            raise ValueError("features must have shape (batch, time, space, channels)")
        if features.shape[1] < 1:
            raise ValueError("features must contain at least one query time")
        if features.shape[2] != self.config.spatial_size:
            raise ValueError(
                f"features must contain {self.config.spatial_size} spatial points"
            )
        if features.shape[3] != self.config.input_channels:
            raise ValueError(
                f"features must contain {self.config.input_channels} channels"
            )
        if not features.is_floating_point():
            raise ValueError("features must use a floating-point dtype")

        batch_size, time_count, spatial_size, channel_count = features.shape
        time_as_batch = (
            features.permute(0, 1, 3, 2)
            .reshape(batch_size * time_count, channel_count, spatial_size)
        )
        prediction = self.operator(time_as_batch)
        if self.config.output_channels == 1:
            prediction = prediction[:, 0].reshape(
                batch_size,
                time_count,
                spatial_size,
            )
            initial_state = features[
                :, 0, :, self.config.initial_condition_channels[0]
            ]
            trajectory = prediction + initial_state[:, None, :]
            if self.config.enforce_initial_condition:
                trajectory = torch.cat(
                    (initial_state[:, None, :], trajectory[:, 1:, :]),
                    dim=1,
                )
            return trajectory

        prediction = prediction.reshape(
            batch_size,
            time_count,
            self.config.output_channels,
            spatial_size,
        ).permute(0, 1, 3, 2)
        initial_state = features[
            :,
            0,
            :,
            list(self.config.initial_condition_channels),
        ]
        trajectory = prediction + initial_state[:, None, :, :]
        if self.config.enforce_initial_condition:
            trajectory = torch.cat(
                (initial_state[:, None, :, :], trajectory[:, 1:, :, :]),
                dim=1,
            )
        return trajectory


def build_fno2d(config: FNO2dConfig | Mapping[str, Any]) -> FNO2dTrajectory:
    """Build an FNO from a dataclass or serialized mapping."""

    resolved = (
        config if isinstance(config, FNO2dConfig) else FNO2dConfig.from_mapping(config)
    )
    return FNO2dTrajectory(resolved)


def build_cno1d_trajectory(
    config: CNO1dConfig | Mapping[str, Any],
) -> CNO1dTrajectory:
    """Build a periodic CNO trajectory model from a config or mapping."""

    resolved = (
        config
        if isinstance(config, CNO1dConfig)
        else CNO1dConfig.from_mapping(config)
    )
    return CNO1dTrajectory(resolved)


def retarget_cno1d_trajectory(
    model: CNO1dTrajectory,
    *,
    spatial_size: int,
) -> CNO1dTrajectory:
    """Change only the runtime grid and strictly reuse all learned weights."""

    if not isinstance(model, CNO1dTrajectory):
        raise TypeError("model must be a CNO1dTrajectory")
    target_config = replace(model.config, spatial_size=spatial_size)
    target = CNO1dTrajectory(target_config)
    reference = next(model.parameters())
    target.to(device=reference.device, dtype=reference.dtype)
    target.load_state_dict(model.state_dict(), strict=True)
    target.train(model.training)
    return target


def count_trainable_parameters(model: nn.Module) -> int:
    """Count PyTorch parameter elements (one element per complex value)."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def trainable_parameter_capacity(model: nn.Module) -> dict[str, int]:
    """Report framework elements, real scalar degrees of freedom, and bytes."""

    parameters = tuple(
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "torch_numel": sum(parameter.numel() for parameter in parameters),
        "real_scalar_dof": sum(
            parameter.numel() * (2 if parameter.is_complex() else 1)
            for parameter in parameters
        ),
        "parameter_bytes": sum(
            parameter.numel() * parameter.element_size()
            for parameter in parameters
        ),
    }


__all__ = [
    "CNO1d",
    "CNO1dConfig",
    "CNO1dTrajectory",
    "FNO2dConfig",
    "FNO2dTrajectory",
    "SpectralConv2d",
    "build_cno1d_trajectory",
    "build_fno2d",
    "count_trainable_parameters",
    "retarget_cno1d_trajectory",
    "trainable_parameter_capacity",
]
