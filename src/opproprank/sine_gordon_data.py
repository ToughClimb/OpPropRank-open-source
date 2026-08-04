"""Deterministic sine--Gordon inputs, batched truth, and PyTorch datasets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.sine_gordon import (
    solve_sine_gordon_terminal_batched,
    solve_sine_gordon_truth_batched,
)


FloatArray = NDArray[np.float64]


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SineGordonInputDescriptor:
    """Resolution-independent coefficient description of one PDE input."""

    sample_id: str
    split: str
    stratum: str
    wave_speed: float
    forcing_frequency: float
    forcing_phase: float
    initial_displacement_cos: tuple[float, ...]
    initial_displacement_sin: tuple[float, ...]
    initial_velocity_cos: tuple[float, ...]
    initial_velocity_sin: tuple[float, ...]
    forcing_cos: tuple[float, ...]
    forcing_sin: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must be nonempty")
        if self.split not in {"train", "id_validation", "instance", "audit", "deployment"}:
            raise ValueError("unsupported split")
        if self.stratum not in {"id", "frequency", "parameter", "combined"}:
            raise ValueError("unsupported stratum")
        if not np.isfinite(self.wave_speed) or self.wave_speed <= 0.0:
            raise ValueError("wave_speed must be finite and positive")
        if not np.isfinite(self.forcing_frequency) or self.forcing_frequency <= 0.0:
            raise ValueError("forcing_frequency must be finite and positive")
        if not np.isfinite(self.forcing_phase):
            raise ValueError("forcing_phase must be finite")
        coefficient_groups = (
            self.initial_displacement_cos,
            self.initial_displacement_sin,
            self.initial_velocity_cos,
            self.initial_velocity_sin,
            self.forcing_cos,
            self.forcing_sin,
        )
        lengths = {len(group) for group in coefficient_groups}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
            raise ValueError("all coefficient groups must share a positive length")
        if not all(np.all(np.isfinite(group)) for group in coefficient_groups):
            raise ValueError("coefficients must be finite")
        active_modes, speed_range, temporal_range = _stratum_ranges(self.stratum)
        if not speed_range[0] <= self.wave_speed <= speed_range[1]:
            raise ValueError("wave_speed is outside the declared stratum support")
        if not temporal_range[0] <= self.forcing_frequency <= temporal_range[1]:
            raise ValueError(
                "forcing_frequency is outside the declared stratum support"
            )
        active_mode_indices = {mode - 1 for mode in active_modes}
        forcing_mode_indices = {mode - 1 for mode in active_modes[:3]}
        for name, group, permitted in (
            ("initial_displacement_cos", self.initial_displacement_cos, active_mode_indices),
            ("initial_displacement_sin", self.initial_displacement_sin, active_mode_indices),
            ("initial_velocity_cos", self.initial_velocity_cos, active_mode_indices),
            ("initial_velocity_sin", self.initial_velocity_sin, active_mode_indices),
            ("forcing_cos", self.forcing_cos, forcing_mode_indices),
            ("forcing_sin", self.forcing_sin, forcing_mode_indices),
        ):
            if any(value != 0.0 for index, value in enumerate(group) if index not in permitted):
                raise ValueError(f"{name} contains a mode outside the declared stratum")

    @property
    def maximum_mode(self) -> int:
        return len(self.initial_displacement_cos)

    def semantic_record(self) -> dict[str, Any]:
        record = asdict(self)
        for metadata_key in ("sample_id", "split", "stratum"):
            record.pop(metadata_key)
        return record

    @property
    def semantic_sha256(self) -> str:
        return canonical_sha256(self.semantic_record())


def _mode_coefficients(
    rng: np.random.Generator,
    *,
    maximum_mode: int,
    active_modes: Sequence[int],
    amplitude: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    cosine = np.zeros(maximum_mode, dtype=np.float64)
    sine = np.zeros(maximum_mode, dtype=np.float64)
    for mode in active_modes:
        scale = amplitude / np.sqrt(float(mode))
        cosine[mode - 1] = rng.normal(scale=scale)
        sine[mode - 1] = rng.normal(scale=scale)
    return tuple(float(value) for value in cosine), tuple(float(value) for value in sine)


def _stratum_ranges(stratum: str) -> tuple[tuple[int, ...], tuple[float, float], tuple[float, float]]:
    if stratum == "id":
        return (1, 2, 3, 4), (0.8, 1.2), (0.6, 1.5)
    if stratum == "frequency":
        return (5, 6, 7, 8), (0.8, 1.2), (0.6, 1.5)
    if stratum == "parameter":
        return (1, 2, 3, 4), (1.3, 1.55), (1.8, 2.6)
    if stratum == "combined":
        return (5, 6, 7, 8), (1.3, 1.55), (1.8, 2.6)
    raise ValueError(f"unsupported stratum {stratum!r}")


def generate_sine_gordon_inputs(
    *,
    root_seed: int,
    split: str,
    stratum_counts: Mapping[str, int],
    maximum_mode: int = 8,
) -> tuple[SineGordonInputDescriptor, ...]:
    """Generate deterministic, balanced ID/OOD input descriptors."""

    if root_seed < 0:
        raise ValueError("root_seed must be nonnegative")
    if maximum_mode < 8:
        raise ValueError("maximum_mode must be at least 8")
    if not stratum_counts:
        raise ValueError("stratum_counts must be nonempty")
    rng = np.random.default_rng(root_seed)
    descriptors: list[SineGordonInputDescriptor] = []
    for stratum in ("id", "frequency", "parameter", "combined"):
        count = int(stratum_counts.get(stratum, 0))
        if count < 0:
            raise ValueError("stratum counts must be nonnegative")
        active_modes, speed_range, temporal_range = _stratum_ranges(stratum)
        for stratum_index in range(count):
            u_cos, u_sin = _mode_coefficients(
                rng,
                maximum_mode=maximum_mode,
                active_modes=active_modes,
                amplitude=0.22,
            )
            v_cos, v_sin = _mode_coefficients(
                rng,
                maximum_mode=maximum_mode,
                active_modes=active_modes,
                amplitude=0.16,
            )
            forcing_modes = active_modes[: min(3, len(active_modes))]
            f_cos, f_sin = _mode_coefficients(
                rng,
                maximum_mode=maximum_mode,
                active_modes=forcing_modes,
                amplitude=0.05,
            )
            sample_id = f"sg-{split}-{root_seed}-{stratum}-{stratum_index:06d}"
            descriptors.append(
                SineGordonInputDescriptor(
                    sample_id=sample_id,
                    split=split,
                    stratum=stratum,
                    wave_speed=float(rng.uniform(*speed_range)),
                    forcing_frequency=float(rng.uniform(*temporal_range)),
                    forcing_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                    initial_displacement_cos=u_cos,
                    initial_displacement_sin=u_sin,
                    initial_velocity_cos=v_cos,
                    initial_velocity_sin=v_sin,
                    forcing_cos=f_cos,
                    forcing_sin=f_sin,
                )
            )
    expected_count = sum(int(value) for value in stratum_counts.values())
    if len(descriptors) != expected_count:
        raise RuntimeError("generated descriptor count differs from request")
    semantic_hashes = [descriptor.semantic_sha256 for descriptor in descriptors]
    if len(set(semantic_hashes)) != len(semantic_hashes):
        raise RuntimeError("generated duplicate sine-Gordon semantic descriptors")
    return tuple(descriptors)


def _evaluate_series(
    cosine: Sequence[float],
    sine: Sequence[float],
    points: FloatArray,
) -> FloatArray:
    result = np.zeros_like(points, dtype=np.float64)
    for mode, (cosine_value, sine_value) in enumerate(
        zip(cosine, sine, strict=True),
        start=1,
    ):
        result += cosine_value * np.cos(mode * points)
        result += sine_value * np.sin(mode * points)
    return result


@dataclass(frozen=True)
class SineGordonInputArrays:
    """Materialized PDE inputs with no trajectory truth attached."""

    sample_ids: tuple[str, ...]
    semantic_sha256: tuple[str, ...]
    strata: tuple[str, ...]
    initial_displacement: FloatArray
    initial_velocity: FloatArray
    wave_speed: FloatArray
    forcing: FloatArray
    descriptors: tuple[SineGordonInputDescriptor, ...]

    def __post_init__(self) -> None:
        sample_count = len(self.sample_ids)
        if sample_count < 1:
            raise ValueError("input arrays must contain at least one sample")
        if not (
            len(self.semantic_sha256)
            == len(self.strata)
            == len(self.descriptors)
            == sample_count
        ):
            raise ValueError("input-array metadata lengths differ")
        if tuple(record.sample_id for record in self.descriptors) != self.sample_ids:
            raise ValueError("descriptor/sample IDs are inconsistent")
        if (
            tuple(record.semantic_sha256 for record in self.descriptors)
            != self.semantic_sha256
        ):
            raise ValueError("descriptor semantic hashes are inconsistent")
        if tuple(record.stratum for record in self.descriptors) != self.strata:
            raise ValueError("descriptor/input strata are inconsistent")
        initial_u = np.asarray(self.initial_displacement, dtype=np.float64)
        initial_v = np.asarray(self.initial_velocity, dtype=np.float64)
        speed = np.asarray(self.wave_speed, dtype=np.float64)
        forcing = np.asarray(self.forcing, dtype=np.float64)
        if initial_u.ndim != 2 or initial_v.shape != initial_u.shape:
            raise ValueError("initial phase fields must have shape (sample, space)")
        if initial_u.shape[0] != sample_count or speed.shape != (sample_count,):
            raise ValueError("initial fields or wave speeds have the wrong sample count")
        if forcing.ndim != 3 or forcing.shape[0] != sample_count:
            raise ValueError("forcing must have shape (sample, time, space)")
        if forcing.shape[2] != initial_u.shape[1]:
            raise ValueError("forcing and initial fields use different spatial grids")
        if not all(
            np.all(np.isfinite(array))
            for array in (initial_u, initial_v, speed, forcing)
        ):
            raise ValueError("input arrays must be finite")
        object.__setattr__(self, "initial_displacement", initial_u.copy())
        object.__setattr__(self, "initial_velocity", initial_v.copy())
        object.__setattr__(self, "wave_speed", speed.copy())
        object.__setattr__(self, "forcing", forcing.copy())


@dataclass(frozen=True)
class SineGordonTruthArrays(SineGordonInputArrays):
    """Input arrays plus numerical trajectory truth."""

    trajectory: FloatArray

    def __post_init__(self) -> None:
        super().__post_init__()
        trajectory = np.asarray(self.trajectory, dtype=np.float64)
        if trajectory.shape != (*self.forcing.shape, 2):
            raise ValueError("trajectory must have shape (sample, time, space, 2)")
        if not np.all(np.isfinite(trajectory)):
            raise ValueError("trajectory must be finite")
        object.__setattr__(self, "trajectory", trajectory.copy())


def materialize_sine_gordon_inputs(
    descriptors: Iterable[SineGordonInputDescriptor],
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> SineGordonInputArrays:
    """Materialize model/PDE inputs without solving or accessing truth."""

    records = tuple(descriptors)
    if not records:
        raise ValueError("descriptors must be nonempty")
    points = grid.physical_points
    initial_u = np.stack(
        [
            _evaluate_series(
                descriptor.initial_displacement_cos,
                descriptor.initial_displacement_sin,
                points,
            )
            for descriptor in records
        ]
    )
    initial_v = np.stack(
        [
            _evaluate_series(
                descriptor.initial_velocity_cos,
                descriptor.initial_velocity_sin,
                points,
            )
            for descriptor in records
        ]
    )
    spatial_forcing = np.stack(
        [
            _evaluate_series(
                descriptor.forcing_cos,
                descriptor.forcing_sin,
                points,
            )
            for descriptor in records
        ]
    )
    frequencies = np.asarray(
        [descriptor.forcing_frequency for descriptor in records],
        dtype=np.float64,
    )
    phases = np.asarray(
        [descriptor.forcing_phase for descriptor in records],
        dtype=np.float64,
    )
    temporal_forcing = np.cos(
        frequencies[:, None] * time_grid.physical[None, :] + phases[:, None]
    )
    forcing = temporal_forcing[:, :, None] * spatial_forcing[:, None, :]
    speeds = np.asarray(
        [descriptor.wave_speed for descriptor in records],
        dtype=np.float64,
    )
    return SineGordonInputArrays(
        sample_ids=tuple(descriptor.sample_id for descriptor in records),
        semantic_sha256=tuple(descriptor.semantic_sha256 for descriptor in records),
        strata=tuple(descriptor.stratum for descriptor in records),
        initial_displacement=initial_u,
        initial_velocity=initial_v,
        wave_speed=speeds,
        forcing=forcing,
        descriptors=records,
    )


def materialize_sine_gordon_truth(
    descriptors: Iterable[SineGordonInputDescriptor],
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> SineGordonTruthArrays:
    """Materialize input fields and attach vectorized numerical truth."""

    inputs = materialize_sine_gordon_inputs(
        descriptors,
        grid=grid,
        time_grid=time_grid,
    )
    trajectory = solve_sine_gordon_truth_batched(
        inputs.initial_displacement,
        inputs.initial_velocity,
        wave_speeds=inputs.wave_speed,
        forcing_trajectories=inputs.forcing,
        time_grid=time_grid,
        grid=grid,
    )
    return SineGordonTruthArrays(
        sample_ids=inputs.sample_ids,
        semantic_sha256=inputs.semantic_sha256,
        strata=inputs.strata,
        initial_displacement=inputs.initial_displacement,
        initial_velocity=inputs.initial_velocity,
        wave_speed=inputs.wave_speed,
        forcing=inputs.forcing,
        descriptors=inputs.descriptors,
        trajectory=trajectory,
    )


def materialize_sine_gordon_terminal_truth(
    descriptors: Iterable[SineGordonInputDescriptor],
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
    batch_size: int = 16,
    cfl_safety: float = 0.8,
) -> FloatArray:
    """Materialize terminal truth in bounded-memory descriptor batches.

    This reveal-only path never constructs a full truth trajectory.  The
    forcing and integration work arrays are bounded by ``batch_size``.  The
    returned terminal array itself remains linear in the total sample count.
    """

    records = tuple(descriptors)
    if not records:
        raise ValueError("descriptors must be nonempty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    terminal_batches = []
    for start in range(0, len(records), batch_size):
        inputs = materialize_sine_gordon_inputs(
            records[start : start + batch_size],
            grid=grid,
            time_grid=time_grid,
        )
        terminal_batches.append(
            solve_sine_gordon_terminal_batched(
                inputs.initial_displacement,
                inputs.initial_velocity,
                wave_speeds=inputs.wave_speed,
                forcing_trajectories=inputs.forcing,
                time_grid=time_grid,
                grid=grid,
                cfl_safety=cfl_safety,
            )
        )
    return np.concatenate(terminal_batches, axis=0)


def make_sine_gordon_features(
    arrays: SineGordonInputArrays,
    *,
    grid: PeriodicFourierGrid,
    time_grid: TimeGrid,
) -> NDArray[np.float32]:
    """Build ``u0,v0,c,f,x,t`` model features."""

    sample_count, time_count, space_count = arrays.forcing.shape
    if (time_count, space_count) != (time_grid.physical.size, grid.num_points):
        raise ValueError("input arrays do not match the requested time-space grid")
    target_shape = (sample_count, time_count, space_count, 1)
    initial_u = np.broadcast_to(
        arrays.initial_displacement[:, None, :, None],
        target_shape,
    )
    initial_v = np.broadcast_to(
        arrays.initial_velocity[:, None, :, None],
        target_shape,
    )
    speed = np.broadcast_to(
        arrays.wave_speed[:, None, None, None],
        target_shape,
    )
    forcing = arrays.forcing[..., None]
    x_normalized = np.broadcast_to(
        (grid.physical_points / grid.physical_length)[None, None, :, None],
        target_shape,
    )
    t_normalized = np.broadcast_to(
        time_grid.normalized[None, :, None, None],
        target_shape,
    )
    return np.asarray(
        np.concatenate(
            (initial_u, initial_v, speed, forcing, x_normalized, t_normalized),
            axis=-1,
        ),
        dtype=np.float32,
    )


class SineGordonTrajectoryDataset(Dataset[tuple[Tensor, Tensor]]):
    """In-memory dataset for two-component trajectory operators."""

    def __init__(
        self,
        arrays: SineGordonTruthArrays,
        *,
        grid: PeriodicFourierGrid,
        time_grid: TimeGrid,
    ) -> None:
        self.features = torch.from_numpy(
            make_sine_gordon_features(arrays, grid=grid, time_grid=time_grid)
        )
        self.targets = torch.from_numpy(
            np.asarray(arrays.trajectory, dtype=np.float32)
        )
        self.sample_ids = arrays.sample_ids
        self.semantic_sha256 = arrays.semantic_sha256
        self.strata = arrays.strata

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.features[index], self.targets[index]


__all__ = [
    "SineGordonInputDescriptor",
    "SineGordonInputArrays",
    "SineGordonTrajectoryDataset",
    "SineGordonTruthArrays",
    "canonical_sha256",
    "generate_sine_gordon_inputs",
    "make_sine_gordon_features",
    "materialize_sine_gordon_inputs",
    "materialize_sine_gordon_terminal_truth",
    "materialize_sine_gordon_truth",
]
