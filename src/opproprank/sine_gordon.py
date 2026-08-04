"""Periodic sine--Gordon truth, defect, and tangent-correction operators.

The module implements the first-order phase-space system

``u_t = v`` and ``v_t = c**2 u_xx - sin(u) + f``

on a periodic Fourier grid.  Truth trajectories and the discrete diagnostic
use the same velocity-Verlet map.  Consequently the complete discrete
Jacobian is block lower triangular and its Newton correction is obtained by
an exact forward sweep, without a Krylov solve.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    fourier_derivative,
    periodic_l2_inner_product,
)


FloatArray = NDArray[np.float64]
Forcing = Callable[[float, FloatArray], ArrayLike]


def _as_float64(value: ArrayLike, *, name: str) -> FloatArray:
    values = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _validate_spatial_field(
    values: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    name: str,
) -> FloatArray:
    field = _as_float64(values, name=name)
    if field.shape != (grid.num_points,):
        raise ValueError(f"{name} must have shape ({grid.num_points},)")
    return field


def _evaluate_forcing(
    forcing: Forcing | None,
    *,
    physical_time: float,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    if forcing is None:
        return np.zeros(grid.num_points, dtype=np.float64)
    values = _as_float64(
        forcing(float(physical_time), grid.physical_points),
        name="forcing",
    )
    if values.ndim == 0:
        return np.full(grid.num_points, float(values), dtype=np.float64)
    if values.shape != (grid.num_points,):
        raise ValueError(f"forcing must return a scalar or ({grid.num_points},) field")
    return values


@dataclass(frozen=True)
class SineGordonTrajectory:
    """Displacement and velocity sampled on a common time--space grid."""

    displacement: FloatArray
    velocity: FloatArray

    def __post_init__(self) -> None:
        displacement = _as_float64(self.displacement, name="displacement")
        velocity = _as_float64(self.velocity, name="velocity")
        if displacement.ndim != 2 or velocity.shape != displacement.shape:
            raise ValueError(
                "displacement and velocity must have identical (time, space) shapes"
            )
        object.__setattr__(self, "displacement", displacement.copy())
        object.__setattr__(self, "velocity", velocity.copy())

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.displacement.shape)

    def as_array(self) -> FloatArray:
        """Return ``(time, space, phase)`` with phase order ``u, v``."""

        return np.stack((self.displacement, self.velocity), axis=-1)


def _validate_trajectory(
    trajectory: SineGordonTrajectory | ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    name: str,
) -> SineGordonTrajectory:
    if isinstance(trajectory, SineGordonTrajectory):
        values = trajectory
    else:
        array = _as_float64(trajectory, name=name)
        expected = (time_grid.physical.size, grid.num_points, 2)
        if array.shape != expected:
            raise ValueError(f"{name} must have shape {expected}")
        values = SineGordonTrajectory(array[..., 0], array[..., 1])
    expected_state = (time_grid.physical.size, grid.num_points)
    if values.shape != expected_state:
        raise ValueError(f"{name} phase fields must have shape {expected_state}")
    return values


def sine_gordon_acceleration(
    displacement: ArrayLike,
    *,
    wave_speed: float,
    physical_time: float,
    grid: PeriodicFourierGrid,
    forcing: Forcing | None = None,
) -> FloatArray:
    """Evaluate ``c^2 u_xx - sin(u) + f`` on the periodic grid."""

    values = _validate_spatial_field(displacement, grid=grid, name="displacement")
    if not np.isfinite(wave_speed) or wave_speed <= 0.0:
        raise ValueError("wave_speed must be finite and positive")
    return (
        wave_speed**2 * fourier_derivative(values, grid, order=2)
        - np.sin(values)
        + _evaluate_forcing(
            forcing,
            physical_time=physical_time,
            grid=grid,
        )
    )


def sine_gordon_acceleration_jacobian_action(
    reference_displacement: ArrayLike,
    perturbation_displacement: ArrayLike,
    *,
    wave_speed: float,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    """Apply the displacement derivative of the acceleration map."""

    reference = _validate_spatial_field(
        reference_displacement,
        grid=grid,
        name="reference_displacement",
    )
    perturbation = _validate_spatial_field(
        perturbation_displacement,
        grid=grid,
        name="perturbation_displacement",
    )
    if not np.isfinite(wave_speed) or wave_speed <= 0.0:
        raise ValueError("wave_speed must be finite and positive")
    return (
        wave_speed**2 * fourier_derivative(perturbation, grid, order=2)
        - np.cos(reference) * perturbation
    )


def _verlet_step(
    displacement: FloatArray,
    velocity: FloatArray,
    *,
    physical_time: float,
    physical_step: float,
    wave_speed: float,
    grid: PeriodicFourierGrid,
    forcing: Forcing | None,
) -> tuple[FloatArray, FloatArray]:
    acceleration_now = sine_gordon_acceleration(
        displacement,
        wave_speed=wave_speed,
        physical_time=physical_time,
        grid=grid,
        forcing=forcing,
    )
    half_velocity = velocity + 0.5 * physical_step * acceleration_now
    next_displacement = displacement + physical_step * half_velocity
    acceleration_next = sine_gordon_acceleration(
        next_displacement,
        wave_speed=wave_speed,
        physical_time=physical_time + physical_step,
        grid=grid,
        forcing=forcing,
    )
    next_velocity = half_velocity + 0.5 * physical_step * acceleration_next
    return next_displacement, next_velocity


def _stable_verlet_step(
    *,
    wave_speed: float,
    grid: PeriodicFourierGrid,
    cfl_safety: float,
) -> float:
    maximum_wavenumber = float(np.max(np.abs(grid.angular_wavenumbers)))
    maximum_frequency = float(
        np.sqrt((wave_speed * maximum_wavenumber) ** 2 + 1.0)
    )
    if maximum_frequency <= np.finfo(float).tiny:
        return float("inf")
    # Störmer--Verlet is linearly stable for dt*omega < 2.  Keeping the
    # explicit factor visible makes the numerical contract auditable.
    return float(2.0 * cfl_safety / maximum_frequency)


def solve_sine_gordon_truth(
    initial_displacement: ArrayLike,
    initial_velocity: ArrayLike,
    *,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: Forcing | None = None,
    max_internal_physical_step: float | None = None,
    cfl_safety: float = 0.8,
) -> SineGordonTrajectory:
    """Integrate a smooth periodic sine--Gordon trajectory with Verlet."""

    displacement = _validate_spatial_field(
        initial_displacement,
        grid=grid,
        name="initial_displacement",
    ).copy()
    velocity = _validate_spatial_field(
        initial_velocity,
        grid=grid,
        name="initial_velocity",
    ).copy()
    if max_internal_physical_step is not None and max_internal_physical_step <= 0.0:
        raise ValueError("max_internal_physical_step must be positive")
    if not 0.0 < cfl_safety < 1.0:
        raise ValueError("cfl_safety must lie in (0, 1)")

    shape = (time_grid.physical.size, grid.num_points)
    displacement_trajectory = np.empty(shape, dtype=np.float64)
    velocity_trajectory = np.empty(shape, dtype=np.float64)
    displacement_trajectory[0] = displacement
    velocity_trajectory[0] = velocity
    current_time = float(time_grid.physical[0])
    stable_step = _stable_verlet_step(
        wave_speed=wave_speed,
        grid=grid,
        cfl_safety=cfl_safety,
    )

    for output_index, target_time in enumerate(time_grid.physical[1:], start=1):
        target = float(target_time)
        while current_time < target:
            step = min(target - current_time, stable_step)
            if max_internal_physical_step is not None:
                step = min(step, max_internal_physical_step)
            if not np.isfinite(step) or step <= 0.0:
                raise FloatingPointError("invalid sine-Gordon internal time step")
            displacement, velocity = _verlet_step(
                displacement,
                velocity,
                physical_time=current_time,
                physical_step=step,
                wave_speed=wave_speed,
                grid=grid,
                forcing=forcing,
            )
            if not (
                np.all(np.isfinite(displacement))
                and np.all(np.isfinite(velocity))
            ):
                raise FloatingPointError("sine-Gordon truth trajectory became non-finite")
            current_time += step
            tolerance = 32.0 * np.finfo(float).eps * max(1.0, abs(target))
            if target - current_time <= tolerance:
                current_time = target
        displacement_trajectory[output_index] = displacement
        velocity_trajectory[output_index] = velocity
    return SineGordonTrajectory(displacement_trajectory, velocity_trajectory)


def _solve_sine_gordon_truth_batched_impl(
    initial_displacements: ArrayLike,
    initial_velocities: ArrayLike,
    *,
    wave_speeds: ArrayLike,
    forcing_trajectories: ArrayLike,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    cfl_safety: float = 0.8,
    store_trajectory: bool,
) -> FloatArray:
    displacement = _as_float64(
        initial_displacements,
        name="initial_displacements",
    )
    velocity = _as_float64(initial_velocities, name="initial_velocities")
    if displacement.ndim != 2 or displacement.shape[1] != grid.num_points:
        raise ValueError(
            "initial_displacements must have shape (batch, grid.num_points)"
        )
    if velocity.shape != displacement.shape:
        raise ValueError("initial_velocities must match initial_displacements")
    if not 0.0 < cfl_safety < 1.0:
        raise ValueError("cfl_safety must lie in (0, 1)")
    speeds = _as_float64(wave_speeds, name="wave_speeds")
    if speeds.shape != (displacement.shape[0],) or np.any(speeds <= 0.0):
        raise ValueError("wave_speeds must be a positive vector with one value per sample")
    forcing = _as_float64(
        forcing_trajectories,
        name="forcing_trajectories",
    )
    expected_forcing = (
        displacement.shape[0],
        time_grid.physical.size,
        grid.num_points,
    )
    if forcing.shape != expected_forcing:
        raise ValueError(f"forcing_trajectories must have shape {expected_forcing}")

    maximum_wavenumber = float(np.max(np.abs(grid.angular_wavenumbers)))
    maximum_frequency = np.sqrt(
        (speeds[:, None] * maximum_wavenumber) ** 2 + 1.0
    )[:, 0]
    stability_limit = 2.0 * cfl_safety / maximum_frequency
    if np.any(time_grid.physical_steps[:, None] > stability_limit[None, :]):
        raise ValueError(
            "output time step requires velocity-Verlet substepping; "
            "the optimized batched truth path only accepts grids on which the "
            "scalar solver also takes exactly one internal step"
        )

    batch_size = displacement.shape[0]
    trajectory = (
        np.empty(
            (batch_size, time_grid.physical.size, grid.num_points, 2),
            dtype=np.float64,
        )
        if store_trajectory
        else None
    )
    current_u = displacement.copy()
    current_v = velocity.copy()
    if trajectory is not None:
        trajectory[:, 0, :, 0] = current_u
        trajectory[:, 0, :, 1] = current_v
    squared_wavenumbers = grid.angular_wavenumbers**2
    speed_squared = speeds[:, None] ** 2

    def acceleration(values: FloatArray, forcing_values: FloatArray) -> FloatArray:
        transformed = np.fft.fft(values, axis=-1)
        second_derivative = np.fft.ifft(
            -squared_wavenumbers[None, :] * transformed,
            axis=-1,
        ).real
        return speed_squared * second_derivative - np.sin(values) + forcing_values

    for index, physical_step in enumerate(time_grid.physical_steps):
        step = float(physical_step)
        acceleration_now = acceleration(current_u, forcing[:, index])
        half_v = current_v + 0.5 * step * acceleration_now
        next_u = current_u + step * half_v
        acceleration_next = acceleration(next_u, forcing[:, index + 1])
        next_v = half_v + 0.5 * step * acceleration_next
        if trajectory is not None:
            trajectory[:, index + 1, :, 0] = next_u
            trajectory[:, index + 1, :, 1] = next_v
        current_u = next_u
        current_v = next_v
    result = (
        trajectory
        if trajectory is not None
        else np.stack((current_u, current_v), axis=-1)
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("batched sine-Gordon trajectory became non-finite")
    return result


def solve_sine_gordon_truth_batched(
    initial_displacements: ArrayLike,
    initial_velocities: ArrayLike,
    *,
    wave_speeds: ArrayLike,
    forcing_trajectories: ArrayLike,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    cfl_safety: float = 0.8,
) -> FloatArray:
    """Vectorized velocity-Verlet solve for supervised data generation.

    The returned array has shape ``(batch, time, space, 2)``.  This optimized
    path deliberately requires every requested output step to satisfy the
    Verlet stability contract, so no hidden sample-dependent substepping can
    change the frozen target grid.
    """

    return _solve_sine_gordon_truth_batched_impl(
        initial_displacements,
        initial_velocities,
        wave_speeds=wave_speeds,
        forcing_trajectories=forcing_trajectories,
        time_grid=time_grid,
        grid=grid,
        cfl_safety=cfl_safety,
        store_trajectory=True,
    )


def solve_sine_gordon_terminal_batched(
    initial_displacements: ArrayLike,
    initial_velocities: ArrayLike,
    *,
    wave_speeds: ArrayLike,
    forcing_trajectories: ArrayLike,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    cfl_safety: float = 0.8,
) -> FloatArray:
    """Return only the terminal phase state from a batched Verlet solve.

    The output has shape ``(batch, space, 2)``.  Only the current phase state
    is retained during integration, avoiding the full ``batch × time × space``
    trajectory allocation used for supervised training targets.
    """

    return _solve_sine_gordon_truth_batched_impl(
        initial_displacements,
        initial_velocities,
        wave_speeds=wave_speeds,
        forcing_trajectories=forcing_trajectories,
        time_grid=time_grid,
        grid=grid,
        cfl_safety=cfl_safety,
        store_trajectory=False,
    )


def sine_gordon_energy(
    displacement: ArrayLike,
    velocity: ArrayLike,
    *,
    wave_speed: float,
    grid: PeriodicFourierGrid,
) -> float:
    """Return the periodic Hamiltonian for the unforced equation."""

    u = _validate_spatial_field(displacement, grid=grid, name="displacement")
    v = _validate_spatial_field(velocity, grid=grid, name="velocity")
    second_derivative = fourier_derivative(u, grid, order=2)
    # The integration-by-parts form remains the exact Fourier-collocation
    # quadratic energy even when an even grid contains the Nyquist mode.
    density = (
        0.5 * v**2
        - 0.5 * wave_speed**2 * u * second_derivative
        + 1.0
        - np.cos(u)
    )
    return float(grid.physical_spacing * np.sum(density))


def sine_gordon_terminal_inner_product(
    left: SineGordonTrajectory | ArrayLike,
    right: SineGordonTrajectory | ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    velocity_weight: float = 1.0,
) -> float:
    """Fixed phase-space ``L2`` task metric at terminal time."""

    if velocity_weight <= 0.0 or not np.isfinite(velocity_weight):
        raise ValueError("velocity_weight must be finite and positive")
    lhs = _validate_trajectory(left, time_grid=time_grid, grid=grid, name="left")
    rhs = _validate_trajectory(right, time_grid=time_grid, grid=grid, name="right")
    return periodic_l2_inner_product(
        lhs.displacement[-1], rhs.displacement[-1], grid
    ) + velocity_weight * periodic_l2_inner_product(
        lhs.velocity[-1], rhs.velocity[-1], grid
    )


@dataclass(frozen=True)
class SineGordonDefect:
    """Initial-state and velocity-Verlet step defects."""

    initial_displacement: FloatArray
    initial_velocity: FloatArray
    displacement_step: FloatArray
    velocity_step: FloatArray

    def __post_init__(self) -> None:
        initial_displacement = _as_float64(
            self.initial_displacement,
            name="initial_displacement defect",
        )
        initial_velocity = _as_float64(
            self.initial_velocity,
            name="initial_velocity defect",
        )
        displacement_step = _as_float64(
            self.displacement_step,
            name="displacement_step defect",
        )
        velocity_step = _as_float64(
            self.velocity_step,
            name="velocity_step defect",
        )
        if initial_displacement.ndim != 1 or initial_velocity.shape != initial_displacement.shape:
            raise ValueError("initial defect blocks must be matching vectors")
        if (
            displacement_step.ndim != 2
            or displacement_step.shape[1] != initial_displacement.size
        ):
            raise ValueError("displacement_step defect must be a time-space array")
        if velocity_step.shape != displacement_step.shape:
            raise ValueError("velocity_step defect must match displacement_step")
        object.__setattr__(self, "initial_displacement", initial_displacement.copy())
        object.__setattr__(self, "initial_velocity", initial_velocity.copy())
        object.__setattr__(self, "displacement_step", displacement_step.copy())
        object.__setattr__(self, "velocity_step", velocity_step.copy())

    def as_vector(self) -> FloatArray:
        return np.concatenate(
            (
                self.initial_displacement,
                self.initial_velocity,
                self.displacement_step.reshape(-1),
                self.velocity_step.reshape(-1),
            )
        )

    def euclidean_norm(self) -> float:
        return float(np.linalg.norm(self.as_vector()))


def _forcing_trajectory(
    forcing: Forcing | ArrayLike | None,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    expected = (time_grid.physical.size, grid.num_points)
    if forcing is None or callable(forcing):
        callable_forcing = forcing if callable(forcing) else None
        return np.stack(
            [
                _evaluate_forcing(
                    callable_forcing,
                    physical_time=float(time),
                    grid=grid,
                )
                for time in time_grid.physical
            ],
            axis=0,
        )
    values = _as_float64(forcing, name="forcing trajectory")
    if values.shape != expected:
        raise ValueError(f"forcing trajectory must have shape {expected}")
    return values


def _acceleration_trajectory(
    displacement: FloatArray,
    *,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: Forcing | ArrayLike | None,
) -> FloatArray:
    forcing_values = _forcing_trajectory(forcing, time_grid=time_grid, grid=grid)
    return (
        wave_speed**2 * fourier_derivative(displacement, grid, order=2)
        - np.sin(displacement)
        + forcing_values
    )


def sine_gordon_defect(
    trajectory: SineGordonTrajectory | ArrayLike,
    *,
    initial_displacement: ArrayLike,
    initial_velocity: ArrayLike,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: Forcing | ArrayLike | None = None,
) -> SineGordonDefect:
    """Evaluate the complete discrete velocity-Verlet defect."""

    values = _validate_trajectory(
        trajectory,
        time_grid=time_grid,
        grid=grid,
        name="trajectory",
    )
    u0 = _validate_spatial_field(
        initial_displacement,
        grid=grid,
        name="initial_displacement",
    )
    v0 = _validate_spatial_field(
        initial_velocity,
        grid=grid,
        name="initial_velocity",
    )
    acceleration = _acceleration_trajectory(
        values.displacement,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
    )
    steps = time_grid.physical_steps[:, None]
    displacement_step = (
        values.displacement[1:]
        - values.displacement[:-1]
        - steps * values.velocity[:-1]
        - 0.5 * steps**2 * acceleration[:-1]
    )
    velocity_step = (
        values.velocity[1:]
        - values.velocity[:-1]
        - 0.5 * steps * (acceleration[:-1] + acceleration[1:])
    )
    return SineGordonDefect(
        initial_displacement=values.displacement[0] - u0,
        initial_velocity=values.velocity[0] - v0,
        displacement_step=displacement_step,
        velocity_step=velocity_step,
    )


def sine_gordon_jacobian_action(
    reference_trajectory: SineGordonTrajectory | ArrayLike,
    perturbation_trajectory: SineGordonTrajectory | ArrayLike,
    *,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> SineGordonDefect:
    """Apply the exact Jacobian of :func:`sine_gordon_defect`."""

    reference = _validate_trajectory(
        reference_trajectory,
        time_grid=time_grid,
        grid=grid,
        name="reference_trajectory",
    )
    perturbation = _validate_trajectory(
        perturbation_trajectory,
        time_grid=time_grid,
        grid=grid,
        name="perturbation_trajectory",
    )
    acceleration_action = (
        wave_speed**2
        * fourier_derivative(perturbation.displacement, grid, order=2)
        - np.cos(reference.displacement) * perturbation.displacement
    )
    steps = time_grid.physical_steps[:, None]
    displacement_step = (
        perturbation.displacement[1:]
        - perturbation.displacement[:-1]
        - steps * perturbation.velocity[:-1]
        - 0.5 * steps**2 * acceleration_action[:-1]
    )
    velocity_step = (
        perturbation.velocity[1:]
        - perturbation.velocity[:-1]
        - 0.5 * steps * (acceleration_action[:-1] + acceleration_action[1:])
    )
    return SineGordonDefect(
        initial_displacement=perturbation.displacement[0],
        initial_velocity=perturbation.velocity[0],
        displacement_step=displacement_step,
        velocity_step=velocity_step,
    )


def sine_gordon_jacobian_finite_difference_relative_error(
    reference_trajectory: SineGordonTrajectory | ArrayLike,
    perturbation_trajectory: SineGordonTrajectory | ArrayLike,
    *,
    initial_displacement: ArrayLike,
    initial_velocity: ArrayLike,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: Forcing | ArrayLike | None = None,
    finite_difference_step: float = 1.0e-5,
) -> float:
    """Check the analytic JVP against a centered finite difference."""

    if finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be positive")
    reference = _validate_trajectory(
        reference_trajectory,
        time_grid=time_grid,
        grid=grid,
        name="reference_trajectory",
    )
    perturbation = _validate_trajectory(
        perturbation_trajectory,
        time_grid=time_grid,
        grid=grid,
        name="perturbation_trajectory",
    )
    reference_array = reference.as_array()
    perturbation_array = perturbation.as_array()
    plus = sine_gordon_defect(
        reference_array + finite_difference_step * perturbation_array,
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
    ).as_vector()
    minus = sine_gordon_defect(
        reference_array - finite_difference_step * perturbation_array,
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
    ).as_vector()
    finite_difference = (plus - minus) / (2.0 * finite_difference_step)
    analytic = sine_gordon_jacobian_action(
        reference,
        perturbation,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
    ).as_vector()
    scale = max(float(np.linalg.norm(analytic)), np.finfo(float).tiny)
    return float(np.linalg.norm(finite_difference - analytic) / scale)


@dataclass(frozen=True)
class SineGordonCorrection:
    """Exact forward-substitution solution of ``J_reference delta=-defect``."""

    trajectory: SineGordonTrajectory
    residual_norm: float


@dataclass(frozen=True)
class BatchedSineGordonCorrection:
    """Vectorized corrections with per-sample linear closure norms."""

    trajectory: FloatArray
    residual_norms: FloatArray

    def __post_init__(self) -> None:
        trajectory = _as_float64(self.trajectory, name="batched correction trajectory")
        residual_norms = _as_float64(self.residual_norms, name="residual_norms")
        if trajectory.ndim != 4 or trajectory.shape[-1] != 2:
            raise ValueError("trajectory must have shape (batch, time, space, 2)")
        if residual_norms.shape != (trajectory.shape[0],):
            raise ValueError("residual_norms must contain one value per sample")
        object.__setattr__(self, "trajectory", trajectory.copy())
        object.__setattr__(self, "residual_norms", residual_norms.copy())


def solve_sine_gordon_linearized_correction(
    reference_trajectory: SineGordonTrajectory | ArrayLike,
    *,
    initial_displacement: ArrayLike,
    initial_velocity: ArrayLike,
    wave_speed: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: Forcing | ArrayLike | None = None,
) -> SineGordonCorrection:
    """Solve the complete candidate-Jacobian correction in linear time."""

    reference = _validate_trajectory(
        reference_trajectory,
        time_grid=time_grid,
        grid=grid,
        name="reference_trajectory",
    )
    defect = sine_gordon_defect(
        reference,
        initial_displacement=initial_displacement,
        initial_velocity=initial_velocity,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
        forcing=forcing,
    )
    correction_u = np.empty_like(reference.displacement)
    correction_v = np.empty_like(reference.velocity)
    correction_u[0] = -defect.initial_displacement
    correction_v[0] = -defect.initial_velocity

    for index, physical_step in enumerate(time_grid.physical_steps):
        step = float(physical_step)
        acceleration_action_now = sine_gordon_acceleration_jacobian_action(
            reference.displacement[index],
            correction_u[index],
            wave_speed=wave_speed,
            grid=grid,
        )
        correction_u[index + 1] = (
            correction_u[index]
            + step * correction_v[index]
            + 0.5 * step**2 * acceleration_action_now
            - defect.displacement_step[index]
        )
        acceleration_action_next = sine_gordon_acceleration_jacobian_action(
            reference.displacement[index + 1],
            correction_u[index + 1],
            wave_speed=wave_speed,
            grid=grid,
        )
        correction_v[index + 1] = (
            correction_v[index]
            + 0.5 * step * (acceleration_action_now + acceleration_action_next)
            - defect.velocity_step[index]
        )

    correction = SineGordonTrajectory(correction_u, correction_v)
    linear_residual = sine_gordon_jacobian_action(
        reference,
        correction,
        wave_speed=wave_speed,
        time_grid=time_grid,
        grid=grid,
    ).as_vector() + defect.as_vector()
    return SineGordonCorrection(
        trajectory=correction,
        residual_norm=float(np.linalg.norm(linear_residual)),
    )


def solve_sine_gordon_linearized_correction_batched(
    reference_trajectories: ArrayLike,
    *,
    initial_displacements: ArrayLike,
    initial_velocities: ArrayLike,
    wave_speeds: ArrayLike,
    forcing_trajectories: ArrayLike,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> BatchedSineGordonCorrection:
    """Vectorized exact correction sweep over independent inputs."""

    reference = _as_float64(reference_trajectories, name="reference_trajectories")
    expected_reference_tail = (
        time_grid.physical.size,
        grid.num_points,
        2,
    )
    if reference.ndim != 4 or reference.shape[1:] != expected_reference_tail:
        raise ValueError(
            "reference_trajectories must have shape "
            f"(batch, {expected_reference_tail[0]}, {expected_reference_tail[1]}, 2)"
        )
    batch_size = reference.shape[0]
    initial_u = _as_float64(initial_displacements, name="initial_displacements")
    initial_v = _as_float64(initial_velocities, name="initial_velocities")
    expected_initial = (batch_size, grid.num_points)
    if initial_u.shape != expected_initial or initial_v.shape != expected_initial:
        raise ValueError(f"initial phase fields must have shape {expected_initial}")
    speeds = _as_float64(wave_speeds, name="wave_speeds")
    if speeds.shape != (batch_size,) or np.any(speeds <= 0.0):
        raise ValueError("wave_speeds must be a positive batch vector")
    forcing = _as_float64(forcing_trajectories, name="forcing_trajectories")
    expected_forcing = (batch_size, time_grid.physical.size, grid.num_points)
    if forcing.shape != expected_forcing:
        raise ValueError(f"forcing_trajectories must have shape {expected_forcing}")

    reference_u = reference[..., 0]
    reference_v = reference[..., 1]
    squared_wavenumbers = grid.angular_wavenumbers**2
    speed_squared = speeds[:, None, None] ** 2

    def second_derivative(values: FloatArray) -> FloatArray:
        return np.fft.ifft(
            -squared_wavenumbers[None, None, :] * np.fft.fft(values, axis=-1),
            axis=-1,
        ).real

    reference_acceleration = (
        speed_squared * second_derivative(reference_u)
        - np.sin(reference_u)
        + forcing
    )
    steps = time_grid.physical_steps[None, :, None]
    defect_u0 = reference_u[:, 0] - initial_u
    defect_v0 = reference_v[:, 0] - initial_v
    defect_u = (
        reference_u[:, 1:]
        - reference_u[:, :-1]
        - steps * reference_v[:, :-1]
        - 0.5 * steps**2 * reference_acceleration[:, :-1]
    )
    defect_v = (
        reference_v[:, 1:]
        - reference_v[:, :-1]
        - 0.5
        * steps
        * (reference_acceleration[:, :-1] + reference_acceleration[:, 1:])
    )

    correction_u = np.empty_like(reference_u)
    correction_v = np.empty_like(reference_v)
    correction_u[:, 0] = -defect_u0
    correction_v[:, 0] = -defect_v0

    def acceleration_action(
        reference_values: FloatArray,
        perturbation_values: FloatArray,
    ) -> FloatArray:
        derivative = np.fft.ifft(
            -squared_wavenumbers[None, :]
            * np.fft.fft(perturbation_values, axis=-1),
            axis=-1,
        ).real
        return speeds[:, None] ** 2 * derivative - np.cos(reference_values) * perturbation_values

    for index, physical_step in enumerate(time_grid.physical_steps):
        step = float(physical_step)
        action_now = acceleration_action(
            reference_u[:, index],
            correction_u[:, index],
        )
        correction_u[:, index + 1] = (
            correction_u[:, index]
            + step * correction_v[:, index]
            + 0.5 * step**2 * action_now
            - defect_u[:, index]
        )
        action_next = acceleration_action(
            reference_u[:, index + 1],
            correction_u[:, index + 1],
        )
        correction_v[:, index + 1] = (
            correction_v[:, index]
            + 0.5 * step * (action_now + action_next)
            - defect_v[:, index]
        )

    action = (
        speed_squared * second_derivative(correction_u)
        - np.cos(reference_u) * correction_u
    )
    linear_u0 = correction_u[:, 0] + defect_u0
    linear_v0 = correction_v[:, 0] + defect_v0
    linear_u = (
        correction_u[:, 1:]
        - correction_u[:, :-1]
        - steps * correction_v[:, :-1]
        - 0.5 * steps**2 * action[:, :-1]
        + defect_u
    )
    linear_v = (
        correction_v[:, 1:]
        - correction_v[:, :-1]
        - 0.5 * steps * (action[:, :-1] + action[:, 1:])
        + defect_v
    )
    residual_norms = np.sqrt(
        np.sum(linear_u0**2, axis=1)
        + np.sum(linear_v0**2, axis=1)
        + np.sum(linear_u**2, axis=(1, 2))
        + np.sum(linear_v**2, axis=(1, 2))
    )
    return BatchedSineGordonCorrection(
        trajectory=np.stack((correction_u, correction_v), axis=-1),
        residual_norms=residual_norms,
    )


__all__ = [
    "SineGordonCorrection",
    "BatchedSineGordonCorrection",
    "SineGordonDefect",
    "SineGordonTrajectory",
    "sine_gordon_acceleration",
    "sine_gordon_acceleration_jacobian_action",
    "sine_gordon_defect",
    "sine_gordon_energy",
    "sine_gordon_jacobian_action",
    "sine_gordon_jacobian_finite_difference_relative_error",
    "sine_gordon_terminal_inner_product",
    "solve_sine_gordon_linearized_correction",
    "solve_sine_gordon_linearized_correction_batched",
    "solve_sine_gordon_terminal_batched",
    "solve_sine_gordon_truth",
    "solve_sine_gordon_truth_batched",
]
