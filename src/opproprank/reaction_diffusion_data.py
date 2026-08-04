"""Deterministic, grid-independent inputs for cubic reaction--diffusion.

The descriptors in this module contain coefficient and forcing basis
coefficients, not numerical truth solutions.  They can therefore be frozen
before any confirmatory oracle solve and materialized on every audit grid
without changing the underlying PDE input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
import yaml


FloatArray = NDArray[np.float64]
Mode2D = tuple[int, int]
CONFIG_KEYS = frozenset(
    {
        "protocol_version",
        "root_seed",
        "physical_length",
        "coefficient_floor",
        "coefficient_log_baseline",
        "coefficient_modes",
        "forcing_modes",
        "counts",
        "splits",
    }
)
SPLIT_KEYS = frozenset(
    {
        "active_coefficient_modes",
        "coefficient_scale",
        "active_forcing_modes",
        "forcing_scale",
        "reaction_linear_intervals",
        "reaction_cubic_intervals",
    }
)


@dataclass(frozen=True)
class ReactionDiffusionInputSpec:
    """One elliptic PDE input represented in fixed analytic bases."""

    sample_id: str
    split: str
    physical_length: float
    coefficient_floor: float
    coefficient_log_baseline: float
    coefficient_modes: tuple[Mode2D, ...]
    coefficient_cosine: tuple[float, ...]
    coefficient_sine: tuple[float, ...]
    forcing_modes: tuple[Mode2D, ...]
    forcing_coefficients: tuple[float, ...]
    reaction_linear: float
    reaction_cubic: float

    def __post_init__(self) -> None:
        if type(self.sample_id) is not str or not self.sample_id:
            raise ValueError("sample_id must be a nonempty string")
        if type(self.split) is not str or not self.split:
            raise ValueError("split must be a nonempty string")
        finite_positive = {
            "physical_length": self.physical_length,
            "coefficient_floor": self.coefficient_floor,
            "reaction_linear": self.reaction_linear,
            "reaction_cubic": self.reaction_cubic,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.coefficient_log_baseline):
            raise ValueError("coefficient_log_baseline must be finite")
        _validate_modes(self.coefficient_modes, name="coefficient_modes")
        _validate_modes(self.forcing_modes, name="forcing_modes")
        if (
            len(self.coefficient_cosine) != len(self.coefficient_modes)
            or len(self.coefficient_sine) != len(self.coefficient_modes)
            or len(self.forcing_coefficients) != len(self.forcing_modes)
        ):
            raise ValueError("basis coefficient lengths do not match their modes")
        for name, values in (
            ("coefficient_cosine", self.coefficient_cosine),
            ("coefficient_sine", self.coefficient_sine),
            ("forcing_coefficients", self.forcing_coefficients),
        ):
            array = np.asarray(values, dtype=np.float64)
            if array.ndim != 1 or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be a finite vector")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def coefficient(
        self,
        x_coordinates: ArrayLike,
        y_coordinates: ArrayLike,
    ) -> FloatArray:
        """Evaluate the strictly positive diffusion coefficient on a grid."""

        x, y = _coordinate_mesh(
            x_coordinates,
            y_coordinates,
            physical_length=self.physical_length,
        )
        log_field = np.full_like(x, self.coefficient_log_baseline)
        scale = 2.0 * np.pi / self.physical_length
        for (mode_x, mode_y), cosine, sine in zip(
            self.coefficient_modes,
            self.coefficient_cosine,
            self.coefficient_sine,
            strict=True,
        ):
            phase = scale * (mode_x * x + mode_y * y)
            log_field += cosine * np.cos(phase) + sine * np.sin(phase)
        values = self.coefficient_floor + np.exp(log_field)
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("coefficient materialization is non-finite")
        if float(np.min(values)) <= self.coefficient_floor:
            raise FloatingPointError("coefficient positivity contract failed")
        return values

    def forcing(
        self,
        x_coordinates: ArrayLike,
        y_coordinates: ArrayLike,
    ) -> FloatArray:
        """Evaluate a zero-boundary-compatible sine-basis forcing field."""

        x, y = _coordinate_mesh(
            x_coordinates,
            y_coordinates,
            physical_length=self.physical_length,
        )
        values = np.zeros_like(x)
        scale = np.pi / self.physical_length
        for (mode_x, mode_y), coefficient in zip(
            self.forcing_modes,
            self.forcing_coefficients,
            strict=True,
        ):
            values += coefficient * np.sin(scale * mode_x * x) * np.sin(
                scale * mode_y * y
            )
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("forcing materialization is non-finite")
        return values


@dataclass(frozen=True)
class ReactionDiffusionProtocolManifest:
    """Serializable collection of deterministic PDE input descriptors."""

    protocol_version: str
    root_seed: int
    config_sha256: str
    samples: tuple[ReactionDiffusionInputSpec, ...]

    def split(self, name: str) -> tuple[ReactionDiffusionInputSpec, ...]:
        return tuple(sample for sample in self.samples if sample.split == name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "root_seed": self.root_seed,
            "config_sha256": self.config_sha256,
            "samples": [sample.to_dict() for sample in self.samples],
        }


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def semantic_descriptor_sha256(value: Mapping[str, Any]) -> str:
    """Hash PDE semantics while ignoring bookkeeping-only sample labels."""

    semantic = dict(value)
    semantic.pop("sample_id", None)
    semantic.pop("split", None)
    return canonical_sha256(semantic)


def _coordinate_mesh(
    x_coordinates: ArrayLike,
    y_coordinates: ArrayLike,
    *,
    physical_length: float,
) -> tuple[FloatArray, FloatArray]:
    x_values = np.asarray(x_coordinates, dtype=np.float64)
    y_values = np.asarray(y_coordinates, dtype=np.float64)
    if (
        x_values.ndim != 1
        or y_values.ndim != 1
        or x_values.size < 1
        or y_values.size < 1
        or not np.all(np.isfinite(x_values))
        or not np.all(np.isfinite(y_values))
    ):
        raise ValueError("coordinates must be finite nonempty vectors")
    tolerance = 64.0 * np.finfo(np.float64).eps * max(physical_length, 1.0)
    if (
        float(np.min(x_values)) < -tolerance
        or float(np.max(x_values)) > physical_length + tolerance
        or float(np.min(y_values)) < -tolerance
        or float(np.max(y_values)) > physical_length + tolerance
    ):
        raise ValueError("coordinates lie outside the physical domain")
    return np.meshgrid(x_values, y_values, indexing="ij")


def _require_exact_keys(
    value: Any,
    expected: frozenset[str],
    *,
    name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    observed = set(value)
    if observed != set(expected):
        raise ValueError(
            f"{name} keys mismatch; "
            f"missing={sorted(set(expected)-observed)}, "
            f"extra={sorted(observed-set(expected))}"
        )
    return value


def _strict_integer(value: Any, *, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"{name} must be an integer")
    resolved = int(value)
    if resolved < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return resolved


def _finite_float(value: Any, *, name: str, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"{name} must be numeric")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    if positive and resolved <= 0.0:
        raise ValueError(f"{name} must be positive")
    return resolved


def _mode(value: Any, *, name: str, allow_zero: bool) -> Mode2D:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element mode")
    minimum = 0 if allow_zero else 1
    first = _strict_integer(value[0], name=f"{name}[0]", minimum=minimum)
    second = _strict_integer(value[1], name=f"{name}[1]", minimum=minimum)
    if allow_zero and first == second == 0:
        raise ValueError(f"{name} cannot be the zero mode")
    return first, second


def _validate_modes(values: Sequence[Mode2D], *, name: str) -> None:
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must be nonempty")
    resolved = tuple(
        _mode(value, name=f"{name}[{index}]", allow_zero=name == "coefficient_modes")
        for index, value in enumerate(values)
    )
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must not contain duplicates")


def _intervals(value: Any, *, name: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty interval list")
    result: list[tuple[float, float]] = []
    for index, interval in enumerate(value):
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(f"{name}[{index}] must contain two endpoints")
        lower = _finite_float(
            interval[0],
            name=f"{name}[{index}][0]",
            positive=True,
        )
        upper = _finite_float(
            interval[1],
            name=f"{name}[{index}][1]",
            positive=True,
        )
        if lower >= upper:
            raise ValueError(f"{name}[{index}] must increase strictly")
        result.append((lower, upper))
    return tuple(result)


def _indices(value: Any, *, name: str, upper_bound: int) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    resolved = tuple(
        _strict_integer(item, name=f"{name}[{index}]", minimum=0)
        for index, item in enumerate(value)
    )
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must not contain duplicates")
    if max(resolved) >= upper_bound:
        raise ValueError(f"{name} contains an out-of-range basis index")
    return resolved


def _split_seed(root_seed: int, split_name: str) -> int:
    digest = hashlib.sha256(f"{root_seed}:{split_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _draw_from_intervals(
    rng: np.random.Generator,
    intervals: Sequence[tuple[float, float]],
) -> float:
    selected = intervals[int(rng.integers(0, len(intervals)))]
    return float(rng.uniform(*selected))


def _draw_basis_coefficients(
    rng: np.random.Generator,
    *,
    count: int,
    active: tuple[int, ...],
    scale: float,
) -> FloatArray:
    result = np.zeros(count, dtype=np.float64)
    active_array = np.asarray(active, dtype=np.int64)
    result[active_array] = rng.normal(size=active_array.size) * scale
    return result


def _materialize_protocol(raw: Any) -> ReactionDiffusionProtocolManifest:
    config = _require_exact_keys(raw, CONFIG_KEYS, name="reaction-diffusion config")
    if config["protocol_version"] != "reaction-diffusion-fresh-validation-input-v1":
        raise ValueError("reaction-diffusion protocol version mismatch")
    root_seed = _strict_integer(config["root_seed"], name="root_seed", minimum=1)
    physical_length = _finite_float(
        config["physical_length"],
        name="physical_length",
        positive=True,
    )
    coefficient_floor = _finite_float(
        config["coefficient_floor"],
        name="coefficient_floor",
        positive=True,
    )
    coefficient_log_baseline = _finite_float(
        config["coefficient_log_baseline"],
        name="coefficient_log_baseline",
    )
    if not isinstance(config["coefficient_modes"], list):
        raise ValueError("coefficient_modes must be a list")
    if not isinstance(config["forcing_modes"], list):
        raise ValueError("forcing_modes must be a list")
    coefficient_modes = tuple(
        _mode(value, name=f"coefficient_modes[{index}]", allow_zero=True)
        for index, value in enumerate(config["coefficient_modes"])
    )
    forcing_modes = tuple(
        _mode(value, name=f"forcing_modes[{index}]", allow_zero=False)
        for index, value in enumerate(config["forcing_modes"])
    )
    _validate_modes(coefficient_modes, name="coefficient_modes")
    _validate_modes(forcing_modes, name="forcing_modes")

    counts = config["counts"]
    splits = config["splits"]
    if not isinstance(counts, dict) or not isinstance(splits, dict):
        raise ValueError("counts and splits must be mappings")
    if set(counts) != set(splits):
        raise ValueError("counts and splits must have exactly the same keys")

    samples: list[ReactionDiffusionInputSpec] = []
    for split_name, count_value in counts.items():
        if type(split_name) is not str or not split_name:
            raise ValueError("split names must be nonempty strings")
        count = _strict_integer(
            count_value,
            name=f"counts.{split_name}",
            minimum=1,
        )
        split = _require_exact_keys(
            splits[split_name],
            SPLIT_KEYS,
            name=f"splits.{split_name}",
        )
        coefficient_active = _indices(
            split["active_coefficient_modes"],
            name=f"splits.{split_name}.active_coefficient_modes",
            upper_bound=len(coefficient_modes),
        )
        forcing_active = _indices(
            split["active_forcing_modes"],
            name=f"splits.{split_name}.active_forcing_modes",
            upper_bound=len(forcing_modes),
        )
        coefficient_scale = _finite_float(
            split["coefficient_scale"],
            name=f"splits.{split_name}.coefficient_scale",
            positive=True,
        )
        forcing_scale = _finite_float(
            split["forcing_scale"],
            name=f"splits.{split_name}.forcing_scale",
            positive=True,
        )
        linear_intervals = _intervals(
            split["reaction_linear_intervals"],
            name=f"splits.{split_name}.reaction_linear_intervals",
        )
        cubic_intervals = _intervals(
            split["reaction_cubic_intervals"],
            name=f"splits.{split_name}.reaction_cubic_intervals",
        )
        rng = np.random.default_rng(_split_seed(root_seed, split_name))
        for index in range(count):
            coefficient_cosine = _draw_basis_coefficients(
                rng,
                count=len(coefficient_modes),
                active=coefficient_active,
                scale=coefficient_scale,
            )
            coefficient_sine = _draw_basis_coefficients(
                rng,
                count=len(coefficient_modes),
                active=coefficient_active,
                scale=coefficient_scale,
            )
            forcing_coefficients = _draw_basis_coefficients(
                rng,
                count=len(forcing_modes),
                active=forcing_active,
                scale=forcing_scale,
            )
            payload = {
                "split": split_name,
                "index": index,
                "physical_length": physical_length,
                "coefficient_floor": coefficient_floor,
                "coefficient_log_baseline": coefficient_log_baseline,
                "coefficient_modes": coefficient_modes,
                "coefficient_cosine": coefficient_cosine.tolist(),
                "coefficient_sine": coefficient_sine.tolist(),
                "forcing_modes": forcing_modes,
                "forcing_coefficients": forcing_coefficients.tolist(),
                "reaction_linear": _draw_from_intervals(rng, linear_intervals),
                "reaction_cubic": _draw_from_intervals(rng, cubic_intervals),
            }
            fingerprint = canonical_sha256(payload)[:12]
            samples.append(
                ReactionDiffusionInputSpec(
                    sample_id=f"{split_name}-{index:05d}-{fingerprint}",
                    split=split_name,
                    physical_length=physical_length,
                    coefficient_floor=coefficient_floor,
                    coefficient_log_baseline=coefficient_log_baseline,
                    coefficient_modes=coefficient_modes,
                    coefficient_cosine=tuple(coefficient_cosine.tolist()),
                    coefficient_sine=tuple(coefficient_sine.tolist()),
                    forcing_modes=forcing_modes,
                    forcing_coefficients=tuple(forcing_coefficients.tolist()),
                    reaction_linear=payload["reaction_linear"],
                    reaction_cubic=payload["reaction_cubic"],
                )
            )
    sample_ids = tuple(sample.sample_id for sample in samples)
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("generated reaction-diffusion sample IDs are not unique")
    semantic_hashes = tuple(
        semantic_descriptor_sha256(sample.to_dict()) for sample in samples
    )
    if len(semantic_hashes) != len(set(semantic_hashes)):
        raise RuntimeError("generated reaction-diffusion inputs are not semantically unique")
    return ReactionDiffusionProtocolManifest(
        protocol_version=config["protocol_version"],
        root_seed=root_seed,
        config_sha256=canonical_sha256(config),
        samples=tuple(samples),
    )


def load_reaction_diffusion_protocol_bytes(
    data: bytes,
) -> ReactionDiffusionProtocolManifest:
    if type(data) is not bytes:
        raise TypeError("reaction-diffusion config snapshot must be bytes")
    raw = yaml.safe_load(data.decode("utf-8"))
    return _materialize_protocol(raw)


def load_reaction_diffusion_protocol(
    path: Path,
) -> ReactionDiffusionProtocolManifest:
    with path.open("rb") as stream:
        return load_reaction_diffusion_protocol_bytes(stream.read())


__all__ = [
    "ReactionDiffusionInputSpec",
    "ReactionDiffusionProtocolManifest",
    "canonical_sha256",
    "load_reaction_diffusion_protocol",
    "load_reaction_diffusion_protocol_bytes",
    "semantic_descriptor_sha256",
]
