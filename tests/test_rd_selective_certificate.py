from __future__ import annotations

import hashlib
import json
import numpy as np
import pytest

from opproprank.rd_selective_certificate import (
    AuditedSPDInverse,
    analytic_coercivity_lower_bound,
    build_selective_certificate,
    energy_norm,
    interior_vector,
    operator_aligned_matrix,
)
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    reaction_diffusion_jacobian_matrix,
    reaction_diffusion_residual,
)
from scripts.run_r102_rd_certificate import _load_pretruth_binding


def _zero_boundary_mode(grid: DirichletGrid2D, x_mode: int, y_mode: int) -> np.ndarray:
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    field = np.sin(np.pi * x_mode * x) * np.sin(np.pi * y_mode * y)
    field[grid.boundary_mask] = 0.0
    return field


def _manufactured_problem() -> tuple[
    DirichletGrid2D, np.ndarray, np.ndarray, np.ndarray, float, float
]:
    grid = DirichletGrid2D(interior_points=6, physical_length=1.0)
    truth = 0.35 * _zero_boundary_mode(grid, 1, 1)
    coefficient = np.full_like(truth, 1.2)
    linear = 0.8
    cubic = 0.6
    zero_forcing = np.zeros_like(truth)
    forcing = reaction_diffusion_residual(
        truth,
        coefficient=coefficient,
        forcing=zero_forcing,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    forcing[grid.boundary_mask] = 0.0
    assert np.max(
        np.abs(
            reaction_diffusion_residual(
                truth,
                coefficient=coefficient,
                forcing=forcing,
                reaction_linear=linear,
                reaction_cubic=cubic,
                grid=grid,
            )
        )
    ) < 1.0e-12
    return grid, truth, coefficient, forcing, linear, cubic


def test_interior_vector_rejects_nonzero_boundary() -> None:
    grid = DirichletGrid2D(interior_points=4)
    field = np.zeros((grid.total_points, grid.total_points), dtype=np.float64)
    field[0, 2] = 1.0e-8
    with pytest.raises(ValueError, match="zero-boundary"):
        interior_vector(field, grid=grid, name="field")


def test_reveal_binding_authenticates_protocol_manifest_and_counts(tmp_path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    protocol = repository / "protocol.json"
    protocol.write_text('{"schema":"test"}\n', encoding="utf-8")
    protocol_sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    pretruth = tmp_path / "pretruth"
    pretruth.mkdir()
    summary = {
        "case_count": 24,
        "pair_count": 672,
        "certified_pair_count": 672,
        "strict_top1_certified_count": 24,
        "tolerant_top1_certified_count": 24,
    }
    (pretruth / "pretruth_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    manifest = {
        "schema": "r102-rd-certificate-pretruth-manifest-v1",
        "truth_accessed": False,
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": "frozen-aggregate",
        "files": [],
    }
    manifest_path = pretruth / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    binding = {
        "schema": "r102-rd-certificate-pretruth-binding-v1",
        "status": "AUTHORIZED_FOR_RETROSPECTIVE_REVEAL",
        "protocol_path": "protocol.json",
        "protocol_sha256": protocol_sha,
        "pretruth_directory": str(pretruth),
        "pretruth_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "pretruth_aggregate_sha256": "frozen-aggregate",
        "truth_accessed": False,
        **summary,
    }
    binding_path = repository / "binding.json"
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    observed_pretruth, observed_manifest, observed_binding = (
        _load_pretruth_binding(repository, binding_path, protocol)
    )
    assert observed_pretruth == pretruth
    assert observed_manifest == manifest
    assert observed_binding == binding

    binding["pair_count"] = 671
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pair_count"):
        _load_pretruth_binding(repository, binding_path, protocol)


def test_operator_aligned_matrix_is_jacobian_at_half_proxy() -> None:
    grid, truth, coefficient, _, linear, cubic = _manufactured_problem()
    proxy = truth + 0.03 * _zero_boundary_mode(grid, 2, 1)
    observed = operator_aligned_matrix(
        proxy,
        coefficient=coefficient,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    complete = reaction_diffusion_jacobian_matrix(
        0.5 * proxy,
        coefficient=coefficient,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    indices = np.arange(grid.total_points**2).reshape(
        grid.total_points, grid.total_points
    )[1:-1, 1:-1].reshape(-1)
    expected = complete[indices][:, indices]
    difference = observed - expected
    assert difference.nnz == 0 or np.max(np.abs(difference.data)) == 0.0
    asymmetry = observed - observed.T
    assert asymmetry.nnz == 0 or np.max(np.abs(asymmetry.data)) < 1.0e-13


def test_solve_defect_upper_bound_contains_exact_dual_norm() -> None:
    grid, truth, coefficient, _, linear, cubic = _manufactured_problem()
    matrix = operator_aligned_matrix(
        truth,
        coefficient=coefficient,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    inverse = AuditedSPDInverse(
        matrix,
        spacing=grid.physical_spacing,
        coercivity_lower_bound=linear,
        relative_tolerance=1.0e-12,
        maximum_iterations=200,
        preconditioner="jacobi",
        float_inflation_epsilon_factor=128.0,
    )
    rhs = _zero_boundary_mode(grid, 2, 1)[1:-1, 1:-1].reshape(-1)
    _, audit = inverse.solve(rhs)
    exact = np.linalg.solve(matrix.toarray(), rhs)
    exact_norm = energy_norm(exact, matrix, spacing=grid.physical_spacing)
    assert exact_norm <= audit.upper_bound
    assert audit.relative_euclidean_residual < 1.0e-10


def test_analytic_coercivity_bound_with_variable_coefficient() -> None:
    grid, truth, _, _, linear, cubic = _manufactured_problem()
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    coefficient = 0.9 + 0.2 * x + 0.1 * y
    proxy = truth + 0.04 * _zero_boundary_mode(grid, 2, 1)
    matrix = operator_aligned_matrix(
        proxy,
        coefficient=coefficient,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    lower = analytic_coercivity_lower_bound(
        coefficient_minimum=float(np.min(coefficient)),
        reaction_linear=linear,
        reaction_cubic=cubic,
        proxy_interior=proxy[1:-1, 1:-1],
        grid=grid,
    )
    smallest = float(np.min(np.linalg.eigvalsh(matrix.toarray())))
    assert 0.0 < lower <= smallest * (1.0 + 1.0e-12)


def test_solve_defect_bound_contains_exact_norm_from_bad_approximation() -> None:
    grid, truth, coefficient, _, linear, cubic = _manufactured_problem()
    matrix = operator_aligned_matrix(
        truth,
        coefficient=coefficient,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
    )
    lower = analytic_coercivity_lower_bound(
        coefficient_minimum=float(np.min(coefficient)),
        reaction_linear=linear,
        reaction_cubic=cubic,
        proxy_interior=truth[1:-1, 1:-1],
        grid=grid,
    )
    inverse = AuditedSPDInverse(
        matrix,
        spacing=grid.physical_spacing,
        coercivity_lower_bound=lower,
        relative_tolerance=1.0e-12,
        maximum_iterations=200,
        preconditioner="jacobi",
        float_inflation_epsilon_factor=128.0,
    )
    rhs = _zero_boundary_mode(grid, 2, 1)[1:-1, 1:-1].reshape(-1)
    audit = inverse.audit_from_approximation(
        rhs,
        np.zeros_like(rhs),
        iterations=0,
    )
    exact = np.linalg.solve(matrix.toarray(), rhs)
    exact_norm = energy_norm(exact, matrix, spacing=grid.physical_spacing)
    assert exact_norm <= audit.upper_bound
    assert audit.solve_defect_bound > 0.0


def test_selective_certificate_contains_state_and_certified_decisions() -> None:
    grid, truth, coefficient, forcing, linear, cubic = _manufactured_problem()
    perturbation = _zero_boundary_mode(grid, 2, 1)
    proxy = truth + 2.0e-5 * perturbation
    candidates = np.stack(
        (
            truth + 0.04 * perturbation,
            truth - 0.09 * perturbation,
            truth + 0.16 * _zero_boundary_mode(grid, 1, 2),
        )
    )
    case = build_selective_certificate(
        candidates,
        proxy,
        np.mean(candidates, axis=0),
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
        truth_loss_tolerance=1.0e-6,
        relative_tolerance=1.0e-12,
        maximum_iterations=300,
        preconditioner="jacobi",
        float_inflation_epsilon_factor=128.0,
    )
    error = (proxy - truth)[1:-1, 1:-1].reshape(-1)
    assert energy_norm(
        error, case.matrix, spacing=grid.physical_spacing
    ) <= case.residual_dual.upper_bound
    truth_interior = truth[1:-1, 1:-1].reshape(-1)
    candidate_interior = candidates[:, 1:-1, 1:-1].reshape(3, -1)
    truth_losses = grid.physical_spacing**2 * np.sum(
        (candidate_interior - truth_interior[None, :]) ** 2, axis=1
    )
    for row in case.pair_rows:
        if not row["pair_certified"]:
            continue
        left = int(row["left_index"])
        right = int(row["right_index"])
        assert np.sign(row["proxy_gap_left_minus_right"]) == np.sign(
            truth_losses[left] - truth_losses[right]
        )
    if case.strict_top1_certified:
        assert case.selected_index == int(np.argmin(truth_losses))
    assert case.comparison_gram.shape == (2, 2)


def test_dependent_comparison_directions_and_proxy_ties_abstain() -> None:
    grid, truth, coefficient, forcing, linear, cubic = _manufactured_problem()
    direction = _zero_boundary_mode(grid, 2, 1)
    duplicate = truth + 0.05 * direction
    candidates = np.stack((duplicate, duplicate, truth + 0.10 * direction))
    case = build_selective_certificate(
        candidates,
        truth,
        truth,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=linear,
        reaction_cubic=cubic,
        grid=grid,
        truth_loss_tolerance=1.0e-6,
        relative_tolerance=1.0e-12,
        maximum_iterations=300,
        preconditioner="jacobi",
        float_inflation_epsilon_factor=128.0,
    )
    assert np.linalg.matrix_rank(case.comparison_gram, tol=1.0e-12) < 2
    tied = next(
        row
        for row in case.pair_rows
        if row["left_index"] == 0 and row["right_index"] == 1
    )
    assert tied["proxy_gap_left_minus_right"] == 0.0
    assert not tied["pair_certified"]
    assert not case.strict_top1_certified
    assert case.tolerant_top1_certified
