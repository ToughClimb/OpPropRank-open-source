"""Deterministic Burgers input protocol.

This module generates compact input *descriptors*, not truth trajectories.
Truth solves and model outputs are intentionally downstream artifacts so that
the train/ID/OOD split can be frozen before any OOD labels are revealed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
import yaml


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BurgersInputSpec:
    """One compact PDE input descriptor on a fixed Fourier support."""

    sample_id: str
    split: str
    viscosity: float
    initial_sine: tuple[float, ...]
    initial_cosine: tuple[float, ...]
    forcing_sine: tuple[float, ...]
    forcing_cosine: tuple[float, ...]
    forcing_temporal_modulation: float
    forcing_temporal_cycles: int
    forcing_temporal_phase: float

    def __post_init__(self) -> None:
        if not self.sample_id or not self.split:
            raise ValueError("sample_id and split must be nonempty")
        if not np.isfinite(self.viscosity) or self.viscosity <= 0.0:
            raise ValueError("viscosity must be finite and strictly positive")
        coefficient_groups = (
            self.initial_sine,
            self.initial_cosine,
            self.forcing_sine,
            self.forcing_cosine,
        )
        lengths = {len(group) for group in coefficient_groups}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
            raise ValueError("all Fourier coefficient groups must have equal length")
        if not all(
            np.all(np.isfinite(np.asarray(group, dtype=np.float64)))
            for group in coefficient_groups
        ):
            raise ValueError("Fourier coefficients must be finite")
        if (
            not np.isfinite(self.forcing_temporal_modulation)
            or not 0.0 <= self.forcing_temporal_modulation <= 1.0
        ):
            raise ValueError("forcing temporal modulation must lie in [0, 1]")
        _strict_integer(
            self.forcing_temporal_cycles,
            "forcing_temporal_cycles",
            minimum=1,
        )
        if not np.isfinite(self.forcing_temporal_phase):
            raise ValueError("forcing temporal phase must be finite")

    @property
    def max_mode(self) -> int:
        return len(self.initial_sine)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def initial_state(self, spatial_points: ArrayLike) -> FloatArray:
        x = np.asarray(spatial_points, dtype=np.float64)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("spatial_points must be a finite vector")
        result = np.zeros_like(x)
        for index, (sine, cosine) in enumerate(
            zip(self.initial_sine, self.initial_cosine, strict=True),
            start=1,
        ):
            result += sine * np.sin(index * x) + cosine * np.cos(index * x)
        return result

    def forcing(
        self,
        physical_times: ArrayLike,
        spatial_points: ArrayLike,
        *,
        physical_final_time: float,
    ) -> FloatArray:
        times = np.asarray(physical_times, dtype=np.float64)
        x = np.asarray(spatial_points, dtype=np.float64)
        if (
            times.ndim != 1
            or x.ndim != 1
            or not np.all(np.isfinite(times))
            or not np.all(np.isfinite(x))
        ):
            raise ValueError(
                "physical_times and spatial_points must be finite vectors"
            )
        if not np.isfinite(physical_final_time) or not physical_final_time > 0.0:
            raise ValueError("physical_final_time must be finite and positive")
        spatial = np.zeros_like(x)
        for index, (sine, cosine) in enumerate(
            zip(self.forcing_sine, self.forcing_cosine, strict=True),
            start=1,
        ):
            spatial += sine * np.sin(index * x) + cosine * np.cos(index * x)
        envelope = 1.0 + self.forcing_temporal_modulation * np.cos(
            2.0
            * np.pi
            * self.forcing_temporal_cycles
            * times
            / physical_final_time
            + self.forcing_temporal_phase
        )
        return envelope[:, None] * spatial[None, :]


@dataclass(frozen=True)
class BurgersProtocolManifest:
    """Serializable frozen collection of split descriptors."""

    protocol_version: str
    root_seed: int
    config_sha256: str
    samples: tuple[BurgersInputSpec, ...]

    def split(self, name: str) -> tuple[BurgersInputSpec, ...]:
        return tuple(sample for sample in self.samples if sample.split == name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "root_seed": self.root_seed,
            "config_sha256": self.config_sha256,
            "samples": [sample.to_dict() for sample in self.samples],
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _strict_integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return parsed


def _finite_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return parsed


def _split_seed(root_seed: int, split_name: str) -> int:
    digest = hashlib.sha256(f"{root_seed}:{split_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _validate_interval(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element list")
    lower, upper = float(value[0]), float(value[1])
    if (
        not np.isfinite(lower)
        or not np.isfinite(upper)
        or lower <= 0.0
        or not lower < upper
    ):
        raise ValueError(
            f"{name} must be a finite, positive, increasing interval"
        )
    return lower, upper


def _draw_viscosity(
    rng: np.random.Generator,
    intervals: list[Any],
) -> float:
    if not intervals:
        raise ValueError("viscosity_intervals must be nonempty")
    validated = [
        _validate_interval(interval, "viscosity interval") for interval in intervals
    ]
    selected = validated[int(rng.integers(0, len(validated)))]
    return float(rng.uniform(*selected))


def _draw_coefficients(
    rng: np.random.Generator,
    *,
    max_mode: int,
    active_modes: tuple[int, int],
    scale: float,
    decay_power: float,
) -> tuple[FloatArray, FloatArray]:
    first, last = active_modes
    if not 1 <= first <= last <= max_mode:
        raise ValueError("active mode interval lies outside Fourier support")
    coefficient_scale = _finite_float(scale, "coefficient scale", minimum=0.0)
    decay = _finite_float(decay_power, "decay power", minimum=0.0)
    sine = np.zeros(max_mode, dtype=np.float64)
    cosine = np.zeros(max_mode, dtype=np.float64)
    indices = np.arange(first, last + 1)
    weights = coefficient_scale / indices.astype(np.float64) ** decay
    sine[indices - 1] = rng.normal(size=indices.size) * weights
    cosine[indices - 1] = rng.normal(size=indices.size) * weights
    return sine, cosine


def _mode_interval(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element list")
    first = _strict_integer(value[0], f"{name}[0]", minimum=1)
    last = _strict_integer(value[1], f"{name}[1]", minimum=1)
    if first < 1 or last < first:
        raise ValueError(f"{name} must contain positive increasing modes")
    return first, last


def _sample_split(
    *,
    root_seed: int,
    split_name: str,
    count: int,
    max_mode: int,
    split_config: Mapping[str, Any],
) -> list[BurgersInputSpec]:
    rng = np.random.default_rng(_split_seed(root_seed, split_name))
    initial_low_modes = _mode_interval(
        split_config["initial_low_modes"], "initial_low_modes"
    )
    forcing_modes = _mode_interval(split_config["forcing_modes"], "forcing_modes")
    high_modes_value = split_config.get("initial_high_modes")
    high_modes = (
        _mode_interval(high_modes_value, "initial_high_modes")
        if high_modes_value is not None
        else None
    )
    samples: list[BurgersInputSpec] = []
    for index in range(count):
        initial_sine, initial_cosine = _draw_coefficients(
            rng,
            max_mode=max_mode,
            active_modes=initial_low_modes,
            scale=_finite_float(
                split_config["initial_low_scale"],
                "initial_low_scale",
                minimum=0.0,
            ),
            decay_power=_finite_float(
                split_config["initial_decay_power"],
                "initial_decay_power",
                minimum=0.0,
            ),
        )
        if high_modes is not None:
            high_sine, high_cosine = _draw_coefficients(
                rng,
                max_mode=max_mode,
                active_modes=high_modes,
                scale=_finite_float(
                    split_config["initial_high_scale"],
                    "initial_high_scale",
                    minimum=0.0,
                ),
                decay_power=_finite_float(
                    split_config["initial_high_decay_power"],
                    "initial_high_decay_power",
                    minimum=0.0,
                ),
            )
            initial_sine += high_sine
            initial_cosine += high_cosine
        forcing_sine, forcing_cosine = _draw_coefficients(
            rng,
            max_mode=max_mode,
            active_modes=forcing_modes,
            scale=_finite_float(
                split_config["forcing_scale"],
                "forcing_scale",
                minimum=0.0,
            ),
            decay_power=_finite_float(
                split_config["forcing_decay_power"],
                "forcing_decay_power",
                minimum=0.0,
            ),
        )
        payload = {
            "split": split_name,
            "index": index,
            "viscosity": _draw_viscosity(
                rng, list(split_config["viscosity_intervals"])
            ),
            "initial_sine": initial_sine.tolist(),
            "initial_cosine": initial_cosine.tolist(),
            "forcing_sine": forcing_sine.tolist(),
            "forcing_cosine": forcing_cosine.tolist(),
            "forcing_temporal_modulation": float(
                rng.uniform(
                    0.0,
                    _finite_float(
                        split_config["forcing_max_modulation"],
                        "forcing_max_modulation",
                        minimum=0.0,
                        maximum=1.0,
                    ),
                )
            ),
            "forcing_temporal_cycles": int(
                rng.integers(
                    1,
                    _strict_integer(
                        split_config["forcing_max_temporal_cycles"],
                        "forcing_max_temporal_cycles",
                        minimum=1,
                    )
                    + 1,
                )
            ),
            "forcing_temporal_phase": float(rng.uniform(0.0, 2.0 * np.pi)),
        }
        fingerprint = _canonical_sha256(payload)[:12]
        samples.append(
            BurgersInputSpec(
                sample_id=f"{split_name}-{index:05d}-{fingerprint}",
                split=split_name,
                viscosity=payload["viscosity"],
                initial_sine=tuple(payload["initial_sine"]),
                initial_cosine=tuple(payload["initial_cosine"]),
                forcing_sine=tuple(payload["forcing_sine"]),
                forcing_cosine=tuple(payload["forcing_cosine"]),
                forcing_temporal_modulation=payload[
                    "forcing_temporal_modulation"
                ],
                forcing_temporal_cycles=payload["forcing_temporal_cycles"],
                forcing_temporal_phase=payload["forcing_temporal_phase"],
            )
        )
    return samples


def _materialize_burgers_protocol(
    raw: Any,
) -> BurgersProtocolManifest:
    """Validate one parsed config and deterministically build its manifest."""

    if not isinstance(raw, dict):
        raise ValueError("protocol config must contain a mapping")
    root_seed = _strict_integer(raw["root_seed"], "root_seed", minimum=0)
    max_mode = _strict_integer(raw["max_mode"], "max_mode", minimum=1)
    counts = raw["counts"]
    split_configs = raw["splits"]
    if not isinstance(counts, dict) or not isinstance(split_configs, dict):
        raise ValueError("counts and splits must be mappings")
    if set(counts) != set(split_configs):
        raise ValueError("counts and splits must have exactly the same keys")
    samples: list[BurgersInputSpec] = []
    for split_name in counts:
        count = _strict_integer(
            counts[split_name],
            f"count[{split_name}]",
            minimum=1,
        )
        samples.extend(
            _sample_split(
                root_seed=root_seed,
                split_name=str(split_name),
                count=count,
                max_mode=max_mode,
                split_config=split_configs[split_name],
            )
        )
    sample_ids = [sample.sample_id for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("generated sample IDs are not unique")
    return BurgersProtocolManifest(
        protocol_version=str(raw["protocol_version"]),
        root_seed=root_seed,
        config_sha256=_canonical_sha256(raw),
        samples=tuple(samples),
    )


def load_burgers_protocol_bytes(data: bytes) -> BurgersProtocolManifest:
    """Parse one immutable UTF-8 YAML byte snapshot into a manifest."""

    if type(data) is not bytes:
        raise TypeError("protocol config snapshot must be bytes")
    raw = yaml.safe_load(data.decode("utf-8"))
    return _materialize_burgers_protocol(raw)


def load_burgers_protocol(path: Path) -> BurgersProtocolManifest:
    """Load a YAML protocol and deterministically materialize its descriptors."""

    with path.open("rb") as stream:
        return load_burgers_protocol_bytes(stream.read())
