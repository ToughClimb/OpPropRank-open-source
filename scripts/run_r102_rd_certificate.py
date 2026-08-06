#!/usr/bin/env python3
"""Run the truth-free and retrospective phases of the R102 RD audit."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from opproprank.rd_selective_certificate import (
    build_selective_certificate,
    energy_norm,
    interior_h_norm,
    interior_vector,
    operator_aligned_matrix,
)
from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    reaction_diffusion_residual,
    solve_linearized_reaction_diffusion,
    solve_reaction_diffusion_truth,
)
from opproprank.reaction_diffusion_data import ReactionDiffusionInputSpec


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not rows:
        raise ValueError(f"cannot infer columns for empty table: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value in {"True", "False"}:
        return value == "True"
    raise ValueError(f"value is not a serialized boolean: {value!r}")


def _git_state(repository: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    porcelain = subprocess.run(
        ["git", "status", "--short"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(porcelain), "porcelain": porcelain}


def _resolve(repository: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve(strict=True) if path.is_absolute() else (
        repository / path
    ).resolve(strict=True)


def _load_protocol(repository: Path, path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "r102-rd-selective-certificate-protocol-v1":
        raise ValueError("R102 protocol schema mismatch")
    if protocol.get("numerical_status") != "REAL_ARITHMETIC_THEOREM_FLOAT_AUDIT":
        raise ValueError("R102 numerical status changed")
    assets = protocol["source_assets"]
    for key in ("input_manifest", "diagnostic_config"):
        source = _resolve(repository, str(assets[key]["path"]))
        if _sha256(source) != str(assets[key]["sha256"]):
            raise RuntimeError(f"source hash mismatch: {key}")
    root = Path(str(assets["prediction_root"])).resolve(strict=True)
    for record in assets["predictions"].values():
        source = (root / str(record["filename"])).resolve(strict=True)
        if _sha256(source) != str(record["sha256"]):
            raise RuntimeError(f"prediction hash mismatch: {source.name}")
    return protocol


def _reaction_spec(value: Mapping[str, Any]) -> ReactionDiffusionInputSpec:
    return ReactionDiffusionInputSpec(
        sample_id=str(value["sample_id"]),
        split=str(value["split"]),
        physical_length=float(value["physical_length"]),
        coefficient_floor=float(value["coefficient_floor"]),
        coefficient_log_baseline=float(value["coefficient_log_baseline"]),
        coefficient_modes=tuple(
            (int(item[0]), int(item[1])) for item in value["coefficient_modes"]
        ),
        coefficient_cosine=tuple(
            float(item) for item in value["coefficient_cosine"]
        ),
        coefficient_sine=tuple(float(item) for item in value["coefficient_sine"]),
        forcing_modes=tuple(
            (int(item[0]), int(item[1])) for item in value["forcing_modes"]
        ),
        forcing_coefficients=tuple(
            float(item) for item in value["forcing_coefficients"]
        ),
        reaction_linear=float(value["reaction_linear"]),
        reaction_cubic=float(value["reaction_cubic"]),
    )


def _selected_specs(
    repository: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[int, ReactionDiffusionInputSpec], dict[int, str]]:
    record = protocol["source_assets"]["input_manifest"]
    manifest_path = _resolve(repository, str(record["path"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("fresh_truth_accessed") is not False
        or manifest.get("fresh_truth_materialized") is not False
    ):
        raise RuntimeError("input manifest crosses the pretruth boundary")
    rows = manifest["pdes"]["reaction_diffusion"]
    indices = tuple(
        int(value) for value in protocol["selection_rule"]["selected_manifest_indices"]
    )
    expected_ids = tuple(protocol["selection_rule"]["selected_input_ids"])
    selected: dict[int, ReactionDiffusionInputSpec] = {}
    strata: dict[int, str] = {}
    for index, expected_id in zip(indices, expected_ids, strict=True):
        row = rows[index]
        if str(row["sample_id"]) != str(expected_id):
            raise RuntimeError("selected input binding changed")
        spec = _reaction_spec(row["descriptor"])
        if spec.sample_id != expected_id:
            raise RuntimeError("input descriptor reconstruction changed")
        selected[index] = spec
        strata[index] = str(row["input_stratum"])
    counts = {stratum: list(strata.values()).count(stratum) for stratum in set(strata.values())}
    if any(value != int(protocol["selection_rule"]["inputs_per_stratum"]) for value in counts.values()):
        raise RuntimeError("selected inputs are not balanced by stratum")
    return selected, strata


def _prediction_payload(
    path: Path,
    *,
    expected_cell: str,
) -> tuple[tuple[str, ...], np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"].item()) != "fresh-validation-reinference-predictions-v1":
            raise RuntimeError("prediction schema mismatch")
        if str(archive["cell_id"].item()) != expected_cell:
            raise RuntimeError("prediction cell mismatch")
        candidate_ids = tuple(str(value) for value in archive["candidate_ids"])
        values = np.asarray(archive["grid_128"], dtype=np.float64)
    if values.shape != (240, 8, 130, 130) or len(candidate_ids) != 8:
        raise RuntimeError("prediction array shape changed")
    return candidate_ids, values


def _manifest(directory: Path, names: Iterable[str], *, schema: str) -> dict[str, Any]:
    files = [
        {
            "path": name,
            "bytes": (directory / name).stat().st_size,
            "sha256": _sha256(directory / name),
        }
        for name in names
    ]
    return {"schema": schema, "files": files, "aggregate_sha256": _canonical_sha256(files)}


def run_pretruth(repository: Path, protocol_path: Path, output: Path) -> dict[str, Any]:
    protocol = _load_protocol(repository, protocol_path)
    git = _git_state(repository)
    if git["dirty"]:
        raise RuntimeError(f"R102 pretruth requires a clean worktree: {git['porcelain']}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.perf_counter()
    specs, strata = _selected_specs(repository, protocol)
    diagnostic_path = _resolve(
        repository, str(protocol["source_assets"]["diagnostic_config"]["path"])
    )
    diagnostic = yaml.safe_load(diagnostic_path.read_text(encoding="utf-8"))
    grid_config = protocol["common_grid"]
    grid = DirichletGrid2D(
        interior_points=int(grid_config["interior_points"]),
        physical_length=float(grid_config["physical_length"]),
    )
    certificate_config = protocol["certificate"]
    original_solver = diagnostic["solvers"]["reaction_diffusion_diagnostic"]
    prediction_root = Path(
        str(protocol["source_assets"]["prediction_root"])
    ).resolve(strict=True)
    case_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    gram_rows: list[dict[str, Any]] = []
    case_keys: list[str] = []
    proxies: list[np.ndarray] = []
    common_states: list[np.ndarray] = []
    candidate_losses: list[np.ndarray] = []
    selected_indices: list[int] = []
    candidate_id_rows: list[tuple[str, ...]] = []
    for cell_id in protocol["cells"]:
        source_record = protocol["source_assets"]["predictions"][cell_id]
        candidate_ids, all_predictions = _prediction_payload(
            prediction_root / str(source_record["filename"]),
            expected_cell=cell_id,
        )
        architecture = str(cell_id).split(":")[1]
        ensemble = str(cell_id).split(":")[2]
        for manifest_index, spec in specs.items():
            candidates = all_predictions[manifest_index]
            coefficient = spec.coefficient(grid.physical_points, grid.physical_points)
            forcing = spec.forcing(grid.physical_points, grid.physical_points)
            common_state = np.mean(candidates, axis=0)
            correction = solve_linearized_reaction_diffusion(
                common_state,
                coefficient=coefficient,
                forcing=forcing,
                reaction_linear=spec.reaction_linear,
                reaction_cubic=spec.reaction_cubic,
                grid=grid,
                relative_tolerance=float(original_solver["linear_relative_tolerance"]),
                maximum_iterations=int(original_solver["maximum_linear_iterations"]),
                linear_preconditioner="jacobi",
            )
            proxy = common_state + correction.state
            certificate = build_selective_certificate(
                candidates,
                proxy,
                common_state,
                coefficient=coefficient,
                forcing=forcing,
                reaction_linear=spec.reaction_linear,
                reaction_cubic=spec.reaction_cubic,
                grid=grid,
                truth_loss_tolerance=float(certificate_config["truth_loss_tolerance"]),
                relative_tolerance=float(certificate_config["linear_relative_tolerance"]),
                maximum_iterations=int(certificate_config["maximum_linear_iterations"]),
                preconditioner=str(certificate_config["preconditioner"]),
                float_inflation_epsilon_factor=float(
                    certificate_config["float_inflation_epsilon_factor"]
                ),
            )
            case_key = f"{cell_id}|{spec.sample_id}"
            pair_start = len(pair_rows)
            for row in certificate.pair_rows:
                left = int(row["left_index"])
                right = int(row["right_index"])
                pair_rows.append(
                    {
                        "case_key": case_key,
                        "cell_id": cell_id,
                        "architecture": architecture,
                        "ensemble": ensemble,
                        "input_id": spec.sample_id,
                        "input_stratum": strata[manifest_index],
                        "manifest_index": manifest_index,
                        "left_candidate_id": candidate_ids[left],
                        "right_candidate_id": candidate_ids[right],
                        **row,
                    }
                )
            for left in range(certificate.comparison_gram.shape[0]):
                for right in range(certificate.comparison_gram.shape[1]):
                    gram_rows.append(
                        {
                            "case_key": case_key,
                            "cell_id": cell_id,
                            "input_id": spec.sample_id,
                            "basis_left": left + 1,
                            "basis_right": right + 1,
                            "gram_value": float(
                                certificate.comparison_gram[left, right]
                            ),
                        }
                    )
            pair_subset = pair_rows[pair_start:]
            case_rows.append(
                {
                    "case_key": case_key,
                    "cell_id": cell_id,
                    "architecture": architecture,
                    "ensemble": ensemble,
                    "input_id": spec.sample_id,
                    "input_stratum": strata[manifest_index],
                    "manifest_index": manifest_index,
                    "candidate_count": len(candidate_ids),
                    "selected_index": certificate.selected_index,
                    "selected_candidate_id": candidate_ids[certificate.selected_index],
                    "pair_count": len(pair_subset),
                    "certified_pair_count": sum(
                        bool(row["pair_certified"]) for row in pair_subset
                    ),
                    "pair_coverage": float(
                        np.mean([bool(row["pair_certified"]) for row in pair_subset])
                    ),
                    "strict_top1_certified": certificate.strict_top1_certified,
                    "tolerant_top1_certified": certificate.tolerant_top1_certified,
                    "coercivity_lower_bound": certificate.coercivity_lower_bound,
                    "matrix_symmetry_max_abs": certificate.matrix_symmetry_max_abs,
                    "matrix_minimum_diagonal": certificate.matrix_minimum_diagonal,
                    "proxy_residual_dual_upper": (
                        certificate.residual_dual.upper_bound
                    ),
                    "proxy_residual_dual_approximate": (
                        certificate.residual_dual.approximate_energy_norm
                    ),
                    "proxy_residual_solve_defect_bound": (
                        certificate.residual_dual.solve_defect_bound
                    ),
                    "proxy_residual_inverse_relative_residual": (
                        certificate.residual_dual.relative_euclidean_residual
                    ),
                    "proxy_residual_inverse_iterations": (
                        certificate.residual_dual.iterations
                    ),
                    "shared_correction_relative_residual": (
                        correction.relative_linear_residual
                    ),
                    "shared_correction_iterations": correction.iterations,
                    "proxy_sha256": hashlib.sha256(
                        np.ascontiguousarray(proxy).tobytes()
                    ).hexdigest(),
                }
            )
            case_keys.append(case_key)
            proxies.append(proxy)
            common_states.append(common_state)
            candidate_losses.append(certificate.candidate_losses)
            selected_indices.append(certificate.selected_index)
            candidate_id_rows.append(candidate_ids)
            print(
                json.dumps(
                    {
                        "case": case_key,
                        "pair_coverage": case_rows[-1]["pair_coverage"],
                        "strict_top1": certificate.strict_top1_certified,
                        "tolerant_top1": certificate.tolerant_top1_certified,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        del all_predictions
    _write_csv(output / "case_certificates.csv", case_rows)
    _write_csv(output / "pair_certificates.csv", pair_rows)
    _write_csv(output / "comparison_gram.csv", gram_rows)
    np.savez_compressed(
        output / "pretruth_arrays.npz",
        case_key=np.asarray(case_keys, dtype=np.str_),
        proxy=np.asarray(proxies, dtype=np.float64),
        common_state=np.asarray(common_states, dtype=np.float64),
        candidate_losses=np.asarray(candidate_losses, dtype=np.float64),
        selected_index=np.asarray(selected_indices, dtype=np.int64),
        candidate_ids=np.asarray(candidate_id_rows, dtype=np.str_),
    )
    summary = {
        "schema": "r102-rd-certificate-pretruth-v1",
        "status": "PRETRUTH_CERTIFICATES_FROZEN",
        "numerical_status": protocol["numerical_status"],
        "created_at_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "git": git,
        "protocol_path": str(protocol_path.resolve(strict=True)),
        "protocol_sha256": _sha256(protocol_path),
        "truth_accessed": False,
        "case_count": len(case_rows),
        "pair_count": len(pair_rows),
        "certified_pair_count": sum(
            str(row["pair_certified"]) == "True" for row in pair_rows
        ),
        "pair_coverage": float(
            np.mean([bool(row["pair_certified"]) for row in pair_rows])
        ),
        "strict_top1_certified_count": sum(
            bool(row["strict_top1_certified"]) for row in case_rows
        ),
        "tolerant_top1_certified_count": sum(
            bool(row["tolerant_top1_certified"]) for row in case_rows
        ),
        "matrix_contract_pass": all(
            float(row["matrix_symmetry_max_abs"]) <= 1.0e-12
            and float(row["matrix_minimum_diagonal"]) > 0.0
            and float(row["coercivity_lower_bound"]) > 0.0
            for row in case_rows
        ),
    }
    _write_json(output / "pretruth_summary.json", summary)
    names = (
        "case_certificates.csv",
        "pair_certificates.csv",
        "comparison_gram.csv",
        "pretruth_arrays.npz",
        "pretruth_summary.json",
    )
    manifest = _manifest(output, names, schema="r102-rd-certificate-pretruth-manifest-v1")
    manifest.update(
        {
            "truth_accessed": False,
            "protocol_sha256": summary["protocol_sha256"],
            "git_commit": git["commit"],
        }
    )
    _write_json(output / "artifact_manifest.json", manifest)
    return summary


def _verify_pretruth(pretruth: Path, protocol_path: Path) -> dict[str, Any]:
    manifest = json.loads((pretruth / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "r102-rd-certificate-pretruth-manifest-v1":
        raise RuntimeError("pretruth manifest schema mismatch")
    if manifest.get("truth_accessed") is not False:
        raise RuntimeError("pretruth truth boundary changed")
    if manifest.get("protocol_sha256") != _sha256(protocol_path):
        raise RuntimeError("pretruth protocol binding changed")
    for record in manifest["files"]:
        path = pretruth / str(record["path"])
        if path.stat().st_size != int(record["bytes"]) or _sha256(path) != str(
            record["sha256"]
        ):
            raise RuntimeError(f"pretruth artifact changed: {path.name}")
    return manifest


def _load_pretruth_binding(
    repository: Path,
    binding_path: Path,
    protocol_path: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    if binding.get("schema") != "r102-rd-certificate-pretruth-binding-v1":
        raise RuntimeError("pretruth binding schema mismatch")
    if binding.get("status") != "AUTHORIZED_FOR_RETROSPECTIVE_REVEAL":
        raise RuntimeError("pretruth binding is not authorized for reveal")
    bound_protocol = _resolve(repository, str(binding["protocol_path"]))
    if bound_protocol != protocol_path.resolve(strict=True):
        raise RuntimeError("binding points to a different protocol")
    if str(binding["protocol_sha256"]) != _sha256(protocol_path):
        raise RuntimeError("binding protocol hash mismatch")
    pretruth = Path(str(binding["pretruth_directory"])).resolve(strict=True)
    manifest = _verify_pretruth(pretruth, protocol_path)
    manifest_path = pretruth / "artifact_manifest.json"
    if str(binding["pretruth_manifest_sha256"]) != _sha256(manifest_path):
        raise RuntimeError("binding pretruth manifest hash mismatch")
    if str(binding["pretruth_aggregate_sha256"]) != str(
        manifest["aggregate_sha256"]
    ):
        raise RuntimeError("binding pretruth aggregate hash mismatch")
    summary = json.loads((pretruth / "pretruth_summary.json").read_text("utf-8"))
    for key in (
        "case_count",
        "pair_count",
        "certified_pair_count",
        "strict_top1_certified_count",
        "tolerant_top1_certified_count",
    ):
        if int(binding[key]) != int(summary[key]):
            raise RuntimeError(f"binding pretruth count mismatch: {key}")
    if binding.get("truth_accessed") is not False:
        raise RuntimeError("binding does not preserve the truth boundary")
    return pretruth, manifest, binding


def run_reveal(
    repository: Path,
    protocol_path: Path,
    binding_path: Path,
    output: Path,
) -> dict[str, Any]:
    protocol = _load_protocol(repository, protocol_path)
    git = _git_state(repository)
    if git["dirty"]:
        raise RuntimeError(f"R102 reveal requires a clean worktree: {git['porcelain']}")
    pretruth, pretruth_manifest, _ = _load_pretruth_binding(
        repository,
        binding_path,
        protocol_path,
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.perf_counter()
    specs, strata = _selected_specs(repository, protocol)
    grid = DirichletGrid2D(
        interior_points=int(protocol["common_grid"]["interior_points"]),
        physical_length=float(protocol["common_grid"]["physical_length"]),
    )
    truth_config = protocol["retrospective_common_grid_truth_solver"]
    common_truth: dict[int, np.ndarray] = {}
    truth_solver_rows: list[dict[str, Any]] = []
    for manifest_index, spec in specs.items():
        coefficient = spec.coefficient(grid.physical_points, grid.physical_points)
        forcing = spec.forcing(grid.physical_points, grid.physical_points)
        truth = solve_reaction_diffusion_truth(
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=spec.reaction_linear,
            reaction_cubic=spec.reaction_cubic,
            grid=grid,
            nonlinear_relative_tolerance=float(
                truth_config["nonlinear_relative_tolerance"]
            ),
            nonlinear_absolute_tolerance=float(
                truth_config["nonlinear_absolute_tolerance"]
            ),
            maximum_newton_iterations=int(
                truth_config["maximum_newton_iterations"]
            ),
            linear_relative_tolerance=float(truth_config["linear_relative_tolerance"]),
            maximum_linear_iterations=int(truth_config["maximum_linear_iterations"]),
            linear_preconditioner=str(truth_config["linear_preconditioner"]),
            linear_postcheck_roundoff_factor=float(
                truth_config["linear_postcheck_roundoff_factor"]
            ),
        )
        common_truth[manifest_index] = truth.state
        truth_solver_rows.append(
            {
                "manifest_index": manifest_index,
                "input_id": spec.sample_id,
                "input_stratum": strata[manifest_index],
                "newton_iterations": truth.newton_iterations,
                "total_linear_iterations": truth.total_linear_iterations,
                "residual_norm": truth.residual_norm,
                "relative_nonlinear_residual": truth.relative_nonlinear_residual,
            }
        )
    truth_source = (
        Path(str(protocol["source_assets"]["prediction_root"]))
        / str(protocol["source_assets"]["retrospective_truth"]["filename"])
    ).resolve(strict=True)
    truth_expected = str(protocol["source_assets"]["retrospective_truth"]["sha256"])
    if _sha256(truth_source) != truth_expected:
        raise RuntimeError("retrospective fine truth hash mismatch")
    with np.load(truth_source, allow_pickle=False) as archive:
        fine_ids = tuple(str(value) for value in archive["reaction_diffusion_input_id"])
        projected_fine = np.asarray(
            archive["reaction_diffusion_fine_common"], dtype=np.float64
        )
    case_rows = _read_csv(pretruth / "case_certificates.csv")
    pair_rows = _read_csv(pretruth / "pair_certificates.csv")
    with np.load(pretruth / "pretruth_arrays.npz", allow_pickle=False) as archive:
        case_keys = tuple(str(value) for value in archive["case_key"])
        proxies = np.asarray(archive["proxy"], dtype=np.float64)
        selected_indices = np.asarray(archive["selected_index"], dtype=np.int64)
    array_index = {key: index for index, key in enumerate(case_keys)}
    case_source = {row["case_key"]: row for row in case_rows}
    pair_source: dict[str, list[dict[str, str]]] = {}
    for row in pair_rows:
        pair_source.setdefault(row["case_key"], []).append(row)
    prediction_root = Path(str(protocol["source_assets"]["prediction_root"])).resolve(
        strict=True
    )
    validation_cases: list[dict[str, Any]] = []
    validation_pairs: list[dict[str, Any]] = []
    candidate_cache: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for cell_id in protocol["cells"]:
        record = protocol["source_assets"]["predictions"][cell_id]
        candidate_cache[cell_id] = _prediction_payload(
            prediction_root / str(record["filename"]), expected_cell=cell_id
        )
    tolerance = float(protocol["certificate"]["truth_loss_tolerance"])
    for key in case_keys:
        row = case_source[key]
        cell_id = row["cell_id"]
        manifest_index = int(row["manifest_index"])
        spec = specs[manifest_index]
        candidate_ids, all_predictions = candidate_cache[cell_id]
        candidates = all_predictions[manifest_index]
        proxy = proxies[array_index[key]]
        selected = int(selected_indices[array_index[key]])
        coefficient = spec.coefficient(grid.physical_points, grid.physical_points)
        forcing = spec.forcing(grid.physical_points, grid.physical_points)
        matrix = operator_aligned_matrix(
            proxy,
            coefficient=coefficient,
            reaction_linear=spec.reaction_linear,
            reaction_cubic=spec.reaction_cubic,
            grid=grid,
        )
        discrete_truth = common_truth[manifest_index]
        error = interior_vector(
            proxy - discrete_truth,
            grid=grid,
            name="retrospective proxy error",
            boundary_tolerance=1.0e-13,
        )
        state_energy_error = energy_norm(error, matrix, spacing=grid.physical_spacing)
        residual_upper = float(row["proxy_residual_dual_upper"])
        state_l2_error = interior_h_norm(error, spacing=grid.physical_spacing)
        state_l2_bound = residual_upper / np.sqrt(
            float(row["coercivity_lower_bound"])
        )
        fine_index = fine_ids.index(spec.sample_id)
        fine_truth = projected_fine[fine_index]
        discrete_interior = discrete_truth[1:-1, 1:-1].reshape(-1)
        fine_interior = fine_truth[1:-1, 1:-1].reshape(-1)
        candidate_interior = candidates[:, 1:-1, 1:-1].reshape(8, -1)
        common_losses = grid.physical_spacing**2 * np.sum(
            (candidate_interior - discrete_interior[None, :]) ** 2, axis=1
        )
        fine_losses = grid.physical_spacing**2 * np.sum(
            (candidate_interior - fine_interior[None, :]) ** 2, axis=1
        )
        common_best = int(np.argmin(common_losses))
        fine_best = int(np.argmin(fine_losses))
        projected_fine_defect = reaction_diffusion_residual(
            fine_truth,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=spec.reaction_linear,
            reaction_cubic=spec.reaction_cubic,
            grid=grid,
        )
        fine_defect_norm = interior_h_norm(
            projected_fine_defect[1:-1, 1:-1].reshape(-1),
            spacing=grid.physical_spacing,
        )
        validation_cases.append(
            {
                **row,
                "common_truth_best_index": common_best,
                "common_truth_best_candidate_id": candidate_ids[common_best],
                "fine_truth_best_index": fine_best,
                "fine_truth_best_candidate_id": candidate_ids[fine_best],
                "selected_is_common_truth_top1": selected == common_best,
                "selected_is_common_truth_tolerant_top1": (
                    common_losses[selected] <= float(np.min(common_losses)) + tolerance
                ),
                "selected_is_fine_truth_top1": selected == fine_best,
                "selected_is_fine_truth_tolerant_top1": (
                    fine_losses[selected] <= float(np.min(fine_losses)) + tolerance
                ),
                "strict_top1_certificate_valid_common_truth": (
                    str(row["strict_top1_certified"]) != "True"
                    or selected == common_best
                ),
                "tolerant_top1_certificate_valid_common_truth": (
                    str(row["tolerant_top1_certified"]) != "True"
                    or common_losses[selected]
                    <= float(np.min(common_losses)) + tolerance
                ),
                "state_energy_error": state_energy_error,
                "state_energy_bound": residual_upper,
                "state_energy_bound_ratio": residual_upper
                / max(state_energy_error, np.finfo(np.float64).tiny),
                "state_energy_contained": (
                    state_energy_error <= residual_upper * (1.0 + 1.0e-10) + 1.0e-13
                ),
                "state_l2_error": state_l2_error,
                "state_l2_bound": state_l2_bound,
                "state_l2_contained": (
                    state_l2_error <= state_l2_bound * (1.0 + 1.0e-10) + 1.0e-13
                ),
                "common_to_projected_fine_truth_l2": interior_h_norm(
                    discrete_interior - fine_interior, spacing=grid.physical_spacing
                ),
                "projected_fine_truth_operator_defect_l2": fine_defect_norm,
            }
        )
        for pair in pair_source[key]:
            left = int(pair["left_index"])
            right = int(pair["right_index"])
            common_gap = float(common_losses[left] - common_losses[right])
            fine_gap = float(fine_losses[left] - fine_losses[right])
            proxy_gap = float(pair["proxy_gap_left_minus_right"])
            pair_bound = float(pair["pair_gap_error_bound"])
            common_gap_drift = abs(common_gap - proxy_gap)
            certified = pair["pair_certified"] == "True"
            common_correct = np.sign(proxy_gap) == np.sign(common_gap)
            fine_correct = np.sign(proxy_gap) == np.sign(fine_gap)
            validation_pairs.append(
                {
                    **pair,
                    "common_truth_gap_left_minus_right": common_gap,
                    "fine_truth_gap_left_minus_right": fine_gap,
                    "common_truth_gap_drift": common_gap_drift,
                    "pair_bound_contains_common_gap_drift": (
                        common_gap_drift
                        <= pair_bound * (1.0 + 1.0e-10) + 1.0e-13
                    ),
                    "pair_bound_to_actual_drift_ratio": pair_bound
                    / max(common_gap_drift, np.finfo(np.float64).tiny),
                    "proxy_pair_correct_common_truth": common_correct,
                    "proxy_pair_correct_fine_truth": fine_correct,
                    "certified_pair_valid_common_truth": (
                        (not certified) or common_correct
                    ),
                    "certified_pair_agrees_fine_truth": (
                        (not certified) or fine_correct
                    ),
                }
            )
    _write_csv(output / "truth_solver.csv", truth_solver_rows)
    _write_csv(output / "case_validation.csv", validation_cases)
    _write_csv(output / "pair_validation.csv", validation_pairs)
    summary_groups: list[dict[str, Any]] = []
    group_specs = [("overall", "all", validation_cases)]
    for field in ("cell_id", "architecture", "ensemble", "input_stratum"):
        for value in sorted({row[field] for row in validation_cases}):
            group_specs.append(
                (field, value, [row for row in validation_cases if row[field] == value])
            )
    for group_type, group_value, selected_cases in group_specs:
        keys = {row["case_key"] for row in selected_cases}
        selected_pairs = [row for row in validation_pairs if row["case_key"] in keys]
        certified_pairs = [
            row for row in selected_pairs if _as_bool(row["pair_certified"])
        ]
        strict_cases = [
            row for row in selected_cases if _as_bool(row["strict_top1_certified"])
        ]
        tolerant_cases = [
            row
            for row in selected_cases
            if _as_bool(row["tolerant_top1_certified"])
        ]
        summary_groups.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "case_count": len(selected_cases),
                "pair_count": len(selected_pairs),
                "certified_pair_count": len(certified_pairs),
                "pair_coverage": len(certified_pairs) / len(selected_pairs),
                "certified_pair_error_count_common_truth": sum(
                    not _as_bool(row["certified_pair_valid_common_truth"])
                    for row in certified_pairs
                ),
                "pair_gap_drift_containment_count": sum(
                    _as_bool(row["pair_bound_contains_common_gap_drift"])
                    for row in selected_pairs
                ),
                "pair_gap_drift_containment_error_count": sum(
                    not _as_bool(row["pair_bound_contains_common_gap_drift"])
                    for row in selected_pairs
                ),
                "certified_pair_disagreement_count_fine_truth": sum(
                    not _as_bool(row["certified_pair_agrees_fine_truth"])
                    for row in certified_pairs
                ),
                "strict_top1_certified_count": len(strict_cases),
                "strict_top1_coverage": len(strict_cases) / len(selected_cases),
                "strict_top1_certificate_error_count_common_truth": sum(
                    not _as_bool(row["strict_top1_certificate_valid_common_truth"])
                    for row in strict_cases
                ),
                "tolerant_top1_certified_count": len(tolerant_cases),
                "tolerant_top1_coverage": len(tolerant_cases) / len(selected_cases),
                "tolerant_top1_certificate_error_count_common_truth": sum(
                    not _as_bool(row["tolerant_top1_certificate_valid_common_truth"])
                    for row in tolerant_cases
                ),
                "state_energy_containment_count": sum(
                    _as_bool(row["state_energy_contained"])
                    for row in selected_cases
                ),
                "median_state_bound_ratio": float(
                    np.median(
                        [float(row["state_energy_bound_ratio"]) for row in selected_cases]
                    )
                ),
            }
        )
    _write_csv(output / "group_summary.csv", summary_groups)
    overall = next(row for row in summary_groups if row["group_type"] == "overall")
    if (
        int(overall["pair_gap_drift_containment_error_count"]) > 0
        or int(overall["certified_pair_error_count_common_truth"]) > 0
        or int(overall["strict_top1_certificate_error_count_common_truth"]) > 0
        or int(overall["tolerant_top1_certificate_error_count_common_truth"]) > 0
        or int(overall["state_energy_containment_count"])
        != int(overall["case_count"])
    ):
        verdict = "WITHDRAW_OPERATIONAL_CLAIM"
    elif int(overall["certified_pair_count"]) == 0:
        verdict = "THEOREM_VALID_BUT_DECISION_VACUOUS"
    elif int(overall["strict_top1_certified_count"]) > 0:
        verdict = "OPERATIONAL_SELECTIVE_CERTIFICATE_SUPPORTED"
    else:
        verdict = "PAIRWISE_CERTIFICATE_ONLY"
    summary = {
        "schema": "r102-rd-certificate-reveal-v2",
        "status": "COMPLETE",
        "evidence_class": protocol["evidence_class"],
        "numerical_status": protocol["numerical_status"],
        "verdict": verdict,
        "created_at_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "git": git,
        "protocol_sha256": _sha256(protocol_path),
        "pretruth_binding_path": str(binding_path.resolve(strict=True)),
        "pretruth_binding_sha256": _sha256(binding_path),
        "pretruth_manifest_sha256": _sha256(pretruth / "artifact_manifest.json"),
        "pretruth_aggregate_sha256": pretruth_manifest["aggregate_sha256"],
        "truth_accessed_only_after_pretruth_verification": True,
        "common_grid_truth_target": "exact_same_grid_discrete_operator_zero",
        "retrospective_reference": "numerically_solved_same_grid_zero",
        "truth_solver_min_residual_norm": float(
            min(row["residual_norm"] for row in truth_solver_rows)
        ),
        "truth_solver_max_residual_norm": float(
            max(row["residual_norm"] for row in truth_solver_rows)
        ),
        "truth_solver_uncertainty_propagated_into_validation": False,
        "projected_fine_truth_used_for_certificate": False,
        "overall": overall,
    }
    _write_json(output / "reveal_summary.json", summary)
    names = (
        "truth_solver.csv",
        "case_validation.csv",
        "pair_validation.csv",
        "group_summary.csv",
        "reveal_summary.json",
    )
    manifest = _manifest(output, names, schema="r102-rd-certificate-reveal-manifest-v2")
    manifest.update(
        {
            "truth_accessed": True,
            "protocol_sha256": summary["protocol_sha256"],
            "pretruth_manifest_sha256": summary["pretruth_manifest_sha256"],
            "pretruth_binding_sha256": summary["pretruth_binding_sha256"],
            "git_commit": git["commit"],
        }
    )
    _write_json(output / "artifact_manifest.json", manifest)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pretruth", "reveal"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretruth-binding", type=Path)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    protocol_path = args.protocol.resolve(strict=True)
    output = args.output.resolve()
    if args.phase == "pretruth":
        result = run_pretruth(repository, protocol_path, output)
    else:
        if args.pretruth_binding is None:
            parser.error("--pretruth-binding is required for reveal")
        result = run_reveal(
            repository,
            protocol_path,
            args.pretruth_binding.resolve(strict=True),
            output,
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
