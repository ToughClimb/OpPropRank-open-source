"""Resolution-portable neural operators for stationary 2D fields.

Both models consume complete arrays with an explicit one-node Dirichlet
boundary.  They return complete arrays and hard-set the boundary to zero.
Changing the runtime grid creates a new module with identical parameter
shapes; strict state-dict loading therefore represents same-checkpoint
cross-resolution inference rather than interpolation of learned weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from opproprank.models import SpectralConv2d, _periodic_fourier_resample_1d


@dataclass(frozen=True)
class StationaryFNO2dConfig:
    input_channels: int = 6
    width: int = 32
    modes_x: int = 12
    modes_y: int = 12
    num_layers: int = 4
    projection_width: int = 64
    enforce_zero_boundary: bool = True

    def __post_init__(self) -> None:
        for name in (
            "input_channels",
            "width",
            "modes_x",
            "modes_y",
            "num_layers",
            "projection_width",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.input_channels < 6:
            raise ValueError(
                "stationary inputs require coefficient, forcing, x, y, "
                "linear reaction, and cubic reaction channels"
            )
        if type(self.enforce_zero_boundary) is not bool:
            raise ValueError("enforce_zero_boundary must be an exact Boolean")

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
    ) -> "StationaryFNO2dConfig":
        expected = {
            "input_channels",
            "width",
            "modes_x",
            "modes_y",
            "num_layers",
            "projection_width",
            "enforce_zero_boundary",
        }
        if set(values) != expected:
            raise ValueError("stationary FNO config keys mismatch")
        return cls(**dict(values))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StationaryCNO2dConfig:
    input_channels: int = 6
    native_interior_size: int = 32
    layer_count: int = 3
    residual_blocks: int = 2
    neck_blocks: int = 3
    channel_multiplier: int = 20
    padding_mode: str = "zeros"
    use_batch_norm: bool = False
    enforce_zero_boundary: bool = True

    def __post_init__(self) -> None:
        for name in (
            "input_channels",
            "native_interior_size",
            "layer_count",
            "channel_multiplier",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("residual_blocks", "neck_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.input_channels < 6:
            raise ValueError("stationary CNO requires at least six input channels")
        if self.channel_multiplier < 2:
            raise ValueError("channel_multiplier must be at least two")
        divisor = 2**self.layer_count
        if self.native_interior_size % divisor:
            raise ValueError(
                "native_interior_size must be divisible by 2 ** layer_count"
            )
        if self.padding_mode != "zeros":
            raise ValueError("Dirichlet stationary CNO must use zero padding")
        if type(self.use_batch_norm) is not bool:
            raise ValueError("use_batch_norm must be an exact Boolean")
        if type(self.enforce_zero_boundary) is not bool:
            raise ValueError("enforce_zero_boundary must be an exact Boolean")

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
    ) -> "StationaryCNO2dConfig":
        expected = {
            "input_channels",
            "native_interior_size",
            "layer_count",
            "residual_blocks",
            "neck_blocks",
            "channel_multiplier",
            "padding_mode",
            "use_batch_norm",
            "enforce_zero_boundary",
        }
        if set(values) != expected:
            raise ValueError("stationary CNO config keys mismatch")
        return cls(**dict(values))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _complete_zero_boundary(interior: Tensor) -> Tensor:
    if interior.ndim != 3:
        raise ValueError("interior field must have shape (batch, x, y)")
    return F.pad(interior, (1, 1, 1, 1), mode="constant", value=0.0)


class StationaryFNO2d(nn.Module):
    """FNO mapping complete coefficient/forcing arrays to a Dirichlet field."""

    def __init__(self, config: StationaryFNO2dConfig) -> None:
        super().__init__()
        self.config = config
        self.lift = nn.Linear(config.input_channels, config.width)
        self.spectral_layers = nn.ModuleList(
            [
                SpectralConv2d(
                    config.width,
                    config.width,
                    config.modes_x,
                    config.modes_y,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.local_layers = nn.ModuleList(
            [
                nn.Conv2d(config.width, config.width, kernel_size=1)
                for _ in range(config.num_layers)
            ]
        )
        self.project_hidden = nn.Linear(config.width, config.projection_width)
        self.project_output = nn.Linear(config.projection_width, 1)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4:
            raise ValueError("features must have shape (batch, x, y, channels)")
        if features.shape[-1] != self.config.input_channels:
            raise ValueError(
                f"features must contain {self.config.input_channels} channels"
            )
        if min(features.shape[1], features.shape[2]) < 3:
            raise ValueError("complete arrays need an interior and one-node boundary")
        if not features.is_floating_point():
            raise ValueError("features must have floating dtype")
        values = self.lift(features).permute(0, 3, 1, 2)
        for spectral, local in zip(
            self.spectral_layers,
            self.local_layers,
            strict=True,
        ):
            values = F.gelu(spectral(values) + local(values))
        values = values.permute(0, 2, 3, 1)
        prediction = self.project_output(
            F.gelu(self.project_hidden(values))
        ).squeeze(-1)
        if not self.config.enforce_zero_boundary:
            return prediction
        return _complete_zero_boundary(prediction[:, 1:-1, 1:-1])


def _dirichlet_sine_resample_1d(
    values: Tensor,
    output_size: int,
) -> Tensor:
    """Band-limited resampling via an odd extension with zero endpoints."""

    if not values.is_floating_point() or values.shape[-1] < 1:
        raise ValueError("Dirichlet resampling expects a nonempty real field")
    if type(output_size) is not int or output_size < 1:
        raise ValueError("output_size must be a positive integer")
    input_size = values.shape[-1]
    extension = torch.zeros(
        *values.shape[:-1],
        2 * (input_size + 1),
        dtype=values.dtype,
        device=values.device,
    )
    extension[..., 1 : input_size + 1] = values
    extension[..., input_size + 2 :] = -torch.flip(values, dims=(-1,))
    resized = _periodic_fourier_resample_1d(
        extension,
        2 * (output_size + 1),
    )
    return resized[..., 1 : output_size + 1]


def _dirichlet_sine_resample_2d(
    values: Tensor,
    output_size: int,
) -> Tensor:
    if values.ndim != 4:
        raise ValueError("2D resampling expects (batch, channels, x, y)")
    if type(output_size) is not int or output_size < 1:
        raise ValueError("output_size must be a positive integer")
    if values.shape[-2] != values.shape[-1]:
        raise ValueError("2D CNO resampling currently requires square fields")
    resized_y = _dirichlet_sine_resample_1d(values, output_size)
    resized_x = _dirichlet_sine_resample_1d(
        resized_y.transpose(-2, -1),
        output_size,
    ).transpose(-2, -1)
    return resized_x


class CNOLeakyReLU2d(nn.Module):
    """Oversample, activate, and sine-band-limit a Dirichlet feature field."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.activation = nn.LeakyReLU()

    def forward(self, values: Tensor) -> Tensor:
        if (
            values.ndim != 4
            or values.shape[-2:] != (self.input_size, self.input_size)
        ):
            raise ValueError(
                "CNO activation input has the wrong square spatial size"
            )
        oversampled = _dirichlet_sine_resample_2d(
            values,
            2 * self.input_size,
        )
        return _dirichlet_sine_resample_2d(
            self.activation(oversampled),
            self.output_size,
        )


class CNOBlock2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        input_size: int,
        output_size: int,
        *,
        padding_mode: str,
        use_batch_norm: bool,
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.batch_norm = (
            nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
        )
        self.activation = CNOLeakyReLU2d(input_size, output_size)

    def forward(self, values: Tensor) -> Tensor:
        return self.activation(self.batch_norm(self.convolution(values)))


class LiftProjectBlock2d(nn.Module):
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
        self.intermediate = CNOBlock2d(
            in_channels,
            latent_channels,
            size,
            size,
            padding_mode=padding_mode,
            use_batch_norm=False,
        )
        self.convolution = nn.Conv2d(
            latent_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.convolution(self.intermediate(values))


class ResidualBlock2d(nn.Module):
    def __init__(
        self,
        channels: int,
        size: int,
        *,
        padding_mode: str,
        use_batch_norm: bool,
    ) -> None:
        super().__init__()
        self.convolution1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.convolution2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )
        self.batch_norm1: nn.Module = (
            nn.BatchNorm2d(channels) if use_batch_norm else nn.Identity()
        )
        self.batch_norm2: nn.Module = (
            nn.BatchNorm2d(channels) if use_batch_norm else nn.Identity()
        )
        self.activation = CNOLeakyReLU2d(size, size)

    def forward(self, values: Tensor) -> Tensor:
        transformed = self.activation(
            self.batch_norm1(self.convolution1(values))
        )
        transformed = self.batch_norm2(self.convolution2(transformed))
        return values + transformed


class ResidualNetwork2d(nn.Module):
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
                ResidualBlock2d(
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


class CNO2d(nn.Module):
    """CNO U-net acting on one square interior grid."""

    def __init__(self, config: StationaryCNO2dConfig) -> None:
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
            config.native_interior_size // (2**level)
            for level in range(layer_count + 1)
        ]
        decoder_sizes = [
            config.native_interior_size // (2 ** (layer_count - level))
            for level in range(layer_count + 1)
        ]
        self.lift = LiftProjectBlock2d(
            config.input_channels,
            encoder_channels[0],
            config.native_interior_size,
            padding_mode=config.padding_mode,
        )
        self.project = LiftProjectBlock2d(
            encoder_channels[0] + decoder_output_channels[-1],
            1,
            config.native_interior_size,
            padding_mode=config.padding_mode,
        )
        self.encoder = nn.ModuleList(
            [
                CNOBlock2d(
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
                CNOBlock2d(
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
                CNOBlock2d(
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
                ResidualNetwork2d(
                    encoder_channels[level],
                    encoder_sizes[level],
                    config.residual_blocks,
                    padding_mode=config.padding_mode,
                    use_batch_norm=config.use_batch_norm,
                )
                for level in range(layer_count)
            ]
        )
        self.neck = ResidualNetwork2d(
            encoder_channels[layer_count],
            encoder_sizes[layer_count],
            config.neck_blocks,
            padding_mode=config.padding_mode,
            use_batch_norm=config.use_batch_norm,
        )

    def forward(self, values: Tensor) -> Tensor:
        expected_size = self.config.native_interior_size
        if (
            values.ndim != 4
            or values.shape[1] != self.config.input_channels
            or values.shape[-2:] != (expected_size, expected_size)
        ):
            raise ValueError("CNO2d input shape violates its runtime grid contract")
        values = self.lift(values)
        skips: list[Tensor] = []
        for residual, encoder in zip(
            self.residual_networks,
            self.encoder,
            strict=True,
        ):
            skips.append(residual(values))
            values = encoder(values)
        values = self.neck(values)
        for level, decoder in enumerate(self.decoder):
            expansion_index = self.config.layer_count - level
            if level == 0:
                values = self.skip_expansion[expansion_index](values)
            else:
                skip = self.skip_expansion[expansion_index](skips[-level])
                values = torch.cat((values, skip), dim=1)
            values = decoder(values)
        values = torch.cat(
            (values, self.skip_expansion[0](skips[0])),
            dim=1,
        )
        return self.project(values)


class StationaryCNO2d(nn.Module):
    """Complete-array wrapper around an interior-grid CNO."""

    def __init__(self, config: StationaryCNO2dConfig) -> None:
        super().__init__()
        self.config = config
        self.operator = CNO2d(config)

    def forward(self, features: Tensor) -> Tensor:
        complete_size = self.config.native_interior_size + 2
        if (
            features.ndim != 4
            or features.shape[1:3] != (complete_size, complete_size)
            or features.shape[3] != self.config.input_channels
        ):
            raise ValueError(
                "stationary CNO features violate the complete-array contract"
            )
        if not features.is_floating_point():
            raise ValueError("features must have floating dtype")
        interior = features[:, 1:-1, 1:-1, :].permute(0, 3, 1, 2)
        prediction = self.operator(interior)[:, 0]
        if not self.config.enforce_zero_boundary:
            return prediction
        return _complete_zero_boundary(prediction)


def build_stationary_fno2d(
    config: StationaryFNO2dConfig | Mapping[str, Any],
) -> StationaryFNO2d:
    resolved = (
        config
        if isinstance(config, StationaryFNO2dConfig)
        else StationaryFNO2dConfig.from_mapping(config)
    )
    return StationaryFNO2d(resolved)


def build_stationary_cno2d(
    config: StationaryCNO2dConfig | Mapping[str, Any],
) -> StationaryCNO2d:
    resolved = (
        config
        if isinstance(config, StationaryCNO2dConfig)
        else StationaryCNO2dConfig.from_mapping(config)
    )
    return StationaryCNO2d(resolved)


def retarget_stationary_cno2d(
    model: StationaryCNO2d,
    *,
    interior_size: int,
) -> StationaryCNO2d:
    """Build a new runtime grid and strictly reuse every learned parameter."""

    if not isinstance(model, StationaryCNO2d):
        raise TypeError("model must be a StationaryCNO2d")
    target_config = replace(
        model.config,
        native_interior_size=interior_size,
    )
    target = StationaryCNO2d(target_config)
    reference = next(model.parameters())
    target.to(device=reference.device, dtype=reference.dtype)
    target.load_state_dict(model.state_dict(), strict=True)
    target.train(model.training)
    return target


__all__ = [
    "CNO2d",
    "CNOBlock2d",
    "CNOLeakyReLU2d",
    "StationaryCNO2d",
    "StationaryCNO2dConfig",
    "StationaryFNO2d",
    "StationaryFNO2dConfig",
    "build_stationary_cno2d",
    "build_stationary_fno2d",
    "retarget_stationary_cno2d",
]
