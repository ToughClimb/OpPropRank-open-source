#!/usr/bin/env python3
"""Run the two-phase development-only PDEBench external-model feasibility test."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import torch

from opproprank.pdebench_diffusion_reaction import (
    PDEBenchDiffusionReactionParameters,
    compute_pdebench_diffusion_reaction_diagnostics,
    terminal_truth_losses,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "r097-pdebench-external-feasibility-v1":
        raise ValueError("unexpected R097 config schema")
    if payload.get("status") != "DEVELOPMENT_ONLY":
        raise ValueError("R097 feasibility config must remain DEVELOPMENT_ONLY")
    if payload.get("evidence_class") != (
        "development_only_truth_visible_external_model_feasibility"
    ):
        raise ValueError("unexpected R097 evidence class")
    return payload


def _official_unet_module(source_root: Path) -> ModuleType:
    source_file = source_root / "pdebench" / "models" / "unet" / "unet.py"
    if not source_file.is_file():
        raise FileNotFoundError(f"official U-Net source is missing: {source_file}")
    specification = importlib.util.spec_from_file_location(
        "r097_official_pdebench_unet",
        source_file,
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load the official PDEBench U-Net module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _rollout_candidate(
    model: torch.nn.Module,
    initial_history: np.ndarray,
    *,
    total_steps: int,
    device: torch.device,
) -> np.ndarray:
    if initial_history.ndim != 4 or initial_history.shape[-1] != 2:
        raise ValueError("initial_history must have shape (time,y,x,2)")
    initial_steps, points_y, points_x, fields = initial_history.shape
    if total_steps <= initial_steps:
        raise ValueError("total_steps must exceed the observed history length")
    trajectory = np.empty(
        (total_steps, points_y, points_x, fields),
        dtype=np.float32,
    )
    trajectory[:initial_steps] = initial_history
    history = (
        torch.from_numpy(initial_history)
        .permute(1, 2, 0, 3)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )
    with torch.inference_mode():
        for index in range(initial_steps, total_steps):
            model_input = history.reshape(1, points_y, points_x, -1).permute(
                0,
                3,
                1,
                2,
            )
            prediction = model(model_input).permute(0, 2, 3, 1)
            if prediction.shape != (1, points_y, points_x, fields):
                raise RuntimeError(
                    f"unexpected official U-Net output shape {tuple(prediction.shape)}"
                )
            if not bool(torch.isfinite(prediction).all()):
                raise RuntimeError(f"non-finite rollout at output step {index}")
            trajectory[index] = prediction[0].cpu().numpy()
            history = torch.cat((history[..., 1:, :], prediction.unsqueeze(-2)), dim=-2)
    return trajectory


def _model_checkpoint_metadata(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {
        "epoch": int(checkpoint["epoch"]),
        "loss": float(checkpoint["loss"]),
        "checkpoint_keys": sorted(checkpoint),
        "state_tensor_count": len(checkpoint["model_state_dict"]),
    }


def _pairwise_accuracy(diagnostic: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    rows = []
    correct = 0
    for left in range(diagnostic.size):
        for right in range(left + 1, diagnostic.size):
            diagnostic_gap = float(diagnostic[right] - diagnostic[left])
            truth_gap = float(truth[right] - truth[left])
            agrees = bool(
                diagnostic_gap != 0.0
                and truth_gap != 0.0
                and np.sign(diagnostic_gap) == np.sign(truth_gap)
            )
            correct += int(agrees)
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "diagnostic_gap": diagnostic_gap,
                    "truth_gap": truth_gap,
                    "correct": agrees,
                }
            )
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "pairs": rows,
    }


def _pretruth(config_path: Path, config: dict[str, Any], run_id: str) -> Path:
    assets = config["assets"]
    asset_root = Path(assets["root"])
    source_root = Path(assets["official_source_root"])
    output_directory = Path(config["output_root"]) / run_id
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output_directory}")
    output_directory.mkdir(parents=True)

    observed_commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if observed_commit != assets["official_source_commit"]:
        raise RuntimeError("official PDEBench source commit does not match the config")

    sample_spec = assets["development_sample"]
    sample_path = Path(sample_spec["path"])
    sample_sha256 = _sha256(sample_path)
    if sample_sha256 != sample_spec["sha256"]:
        raise RuntimeError("development sample SHA-256 mismatch")
    if not sample_spec.get("confirmatory_exclusion"):
        raise RuntimeError("development sample must be excluded from confirmation")

    model_contract = config["model_contract"]
    initial_steps = int(model_contract["initial_history_steps"])
    total_steps = int(model_contract["autoregressive_total_steps"])
    sample_id = str(sample_spec["sample_id"])
    with h5py.File(sample_path, "r") as handle:
        if str(handle.attrs["evidence_class"]) != "development_only_truth_visible":
            raise RuntimeError("development sample evidence class is missing")
        if not bool(handle.attrs["excluded_from_future_confirmatory"]):
            raise RuntimeError("development sample confirmatory exclusion is missing")
        group = handle[sample_id]
        data = group["data"]
        if data.shape != (total_steps, 128, 128, 2):
            raise RuntimeError(f"unexpected PDEBench sample shape {data.shape}")
        initial_history = np.asarray(data[:initial_steps], dtype=np.float32)
        grid_x = np.asarray(group["grid/x"], dtype=np.float64)
        grid_y = np.asarray(group["grid/y"], dtype=np.float64)
        time_values = np.asarray(group["grid/t"], dtype=np.float64)

    spacing_x_values = np.diff(grid_x)
    spacing_y_values = np.diff(grid_y)
    spacing_x = float(np.mean(spacing_x_values))
    spacing_y = float(np.mean(spacing_y_values))
    if np.max(np.abs(spacing_x_values - spacing_x)) > 1.0e-7:
        raise RuntimeError("PDEBench x grid is not uniform within tolerance")
    if np.max(np.abs(spacing_y_values - spacing_y)) > 1.0e-7:
        raise RuntimeError("PDEBench y grid is not uniform within tolerance")
    if time_values.shape != (total_steps,) or np.any(np.diff(time_values) <= 0.0):
        raise RuntimeError("unexpected PDEBench time grid")

    requested_uuid = str(config["compute"]["gpu_uuid"]).removeprefix("GPU-")
    device = torch.device(str(config["compute"]["device"]))
    observed_uuid = str(torch.cuda.get_device_properties(device).uuid)
    if observed_uuid != requested_uuid:
        raise RuntimeError(
            f"GPU UUID mismatch: requested {requested_uuid}, observed {observed_uuid}"
        )
    seed = int(config["compute"]["deterministic_seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    official_module = _official_unet_module(source_root)
    candidate_trajectories = []
    model_rows = []
    for model_spec in assets["models"]:
        candidate_id = str(model_spec["candidate_id"])
        checkpoint_path = asset_root / "models" / str(model_spec["filename"])
        observed_sha256 = _sha256(checkpoint_path)
        if observed_sha256 != model_spec["sha256"]:
            raise RuntimeError(f"checkpoint SHA-256 mismatch for {candidate_id}")
        started = time.perf_counter()
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        model = official_module.UNet2d(
            in_channels=int(model_contract["model_input_channels"]),
            out_channels=int(model_contract["output_fields"]),
        )
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"strict checkpoint loading failed for {candidate_id}")
        metadata = _model_checkpoint_metadata(checkpoint)
        del checkpoint
        model.eval().to(device)
        torch.cuda.reset_peak_memory_stats(device)
        trajectory = _rollout_candidate(
            model,
            initial_history,
            total_steps=total_steps,
            device=device,
        )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        trajectory_sha256 = _array_sha256(trajectory)
        model_rows.append(
            {
                "candidate_id": candidate_id,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": observed_sha256,
                "checkpoint": metadata,
                "trajectory_sha256": trajectory_sha256,
                "trajectory_minimum": float(np.min(trajectory)),
                "trajectory_maximum": float(np.max(trajectory)),
                "trajectory_finite": bool(np.all(np.isfinite(trajectory))),
                "rollout_seconds": elapsed,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            }
        )
        candidate_trajectories.append(trajectory)
        print(
            "ROLLOUT_COMPLETE",
            candidate_id,
            f"seconds={elapsed:.3f}",
            f"range=[{np.min(trajectory):.6g},{np.max(trajectory):.6g}]",
            flush=True,
        )
        del trajectory, model
        gc.collect()
        torch.cuda.empty_cache()

    candidates = np.stack(candidate_trajectories)
    audit_start = int(model_contract["audit_start_index"])
    audit_candidates = candidates[:, audit_start:]
    audit_time = time_values[audit_start:]
    physics = config["physics_contract"]
    parameters = PDEBenchDiffusionReactionParameters(
        diffusion_u=float(physics["diffusion_u"]),
        diffusion_v=float(physics["diffusion_v"]),
        reaction_offset=float(physics["reaction_offset"]),
    )
    solver = config["linear_solver"]
    correction_started = time.perf_counter()

    def report_progress(step: int, total: int, iterations: int, residual: float) -> None:
        if step == 1 or step % 10 == 0 or step == total:
            print(
                "CORRECTION_PROGRESS",
                f"step={step}/{total}",
                f"gmres_iterations={iterations}",
                f"relative_residual={residual:.3e}",
                flush=True,
            )

    diagnostics = compute_pdebench_diffusion_reaction_diagnostics(
        audit_candidates,
        initial_state=initial_history[audit_start],
        time_values=audit_time,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
        relative_tolerance=float(solver["relative_tolerance"]),
        absolute_tolerance=float(solver["absolute_tolerance"]),
        maximum_iterations=int(solver["maximum_iterations"]),
        progress_callback=report_progress,
    )
    correction_seconds = time.perf_counter() - correction_started

    arrays_path = output_directory / "pretruth_arrays.npz"
    _atomic_npz(
        arrays_path,
        candidate_ids=np.asarray(
            [item["candidate_id"] for item in assets["models"]],
            dtype="U32",
        ),
        candidate_trajectories=candidates,
        propagated_terminal_state=diagnostics.propagated_terminal_state,
        propagated_scores=diagnostics.propagated_scores,
        raw_residual_scores=diagnostics.raw_residual_scores,
        grid_x=grid_x,
        grid_y=grid_y,
        time_values=time_values,
    )
    pretruth_payload = {
        "schema": "r097-pdebench-external-pretruth-v1",
        "status": "PRETRUTH_COMPLETE",
        "evidence_class": config["evidence_class"],
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "config_canonical_sha256": _canonical_sha256(config),
        "official_source_commit": observed_commit,
        "sample": {
            "sample_id": sample_id,
            "sample_path": str(sample_path),
            "sample_sha256": sample_sha256,
            "official_split": sample_spec["official_split"],
            "future_truth_states_read": False,
            "confirmatory_exclusion": True,
            "known_history_sha256": _array_sha256(initial_history),
        },
        "grid": {
            "points_y": int(grid_y.size),
            "points_x": int(grid_x.size),
            "time_points": int(time_values.size),
            "spacing_y": spacing_y,
            "spacing_x": spacing_x,
            "audit_start_index": audit_start,
            "audit_time_points": int(audit_time.size),
        },
        "models": model_rows,
        "diagnostic": {
            "candidate_ids": [item["candidate_id"] for item in assets["models"]],
            "reference_candidate_index": diagnostics.reference_candidate_index,
            "reference_candidate_id": assets["models"][
                diagnostics.reference_candidate_index
            ]["candidate_id"],
            "propagated_scores": diagnostics.propagated_scores.tolist(),
            "raw_residual_scores": diagnostics.raw_residual_scores.tolist(),
            "propagated_selected_index": int(
                np.argmin(diagnostics.propagated_scores)
            ),
            "raw_selected_index": int(np.argmin(diagnostics.raw_residual_scores)),
            "correction_relative_closure_norm": (
                diagnostics.correction_relative_closure_norm
            ),
            "correction_maximum_step_relative_residual": (
                diagnostics.correction_maximum_step_relative_residual
            ),
            "correction_gmres_iterations": list(
                diagnostics.correction_gmres_iterations
            ),
            "correction_seconds": correction_seconds,
            "propagated_terminal_state_sha256": _array_sha256(
                diagnostics.propagated_terminal_state
            ),
        },
        "arrays": {
            "path": str(arrays_path),
            "sha256": _sha256(arrays_path),
            "candidate_trajectories_sha256": _array_sha256(candidates),
        },
    }
    pretruth_path = output_directory / "pretruth.json"
    _atomic_json(pretruth_path, pretruth_payload)
    manifest = {
        "schema": "r097-pdebench-external-manifest-v1",
        "run_id": run_id,
        "evidence_class": config["evidence_class"],
        "files": {
            pretruth_path.name: _sha256(pretruth_path),
            arrays_path.name: _sha256(arrays_path),
        },
    }
    _atomic_json(output_directory / "pretruth_manifest.json", manifest)
    print("PRETRUTH_COMPLETE", str(output_directory), flush=True)
    return output_directory


def _reveal(config_path: Path, config: dict[str, Any], run_id: str) -> Path:
    output_directory = Path(config["output_root"]) / run_id
    pretruth_path = output_directory / "pretruth.json"
    arrays_path = output_directory / "pretruth_arrays.npz"
    manifest_path = output_directory / "pretruth_manifest.json"
    if not pretruth_path.is_file() or not arrays_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("pretruth bundle is incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["files"][pretruth_path.name] != _sha256(pretruth_path):
        raise RuntimeError("pretruth JSON changed after freeze")
    if manifest["files"][arrays_path.name] != _sha256(arrays_path):
        raise RuntimeError("pretruth arrays changed after freeze")
    pretruth = json.loads(pretruth_path.read_text(encoding="utf-8"))
    if pretruth["config_sha256"] != _sha256(config_path):
        raise RuntimeError("config changed between pretruth and reveal")
    if pretruth["sample"]["future_truth_states_read"]:
        raise RuntimeError("pretruth bundle claims prior future-truth access")

    with np.load(arrays_path, allow_pickle=False) as arrays:
        candidate_ids = arrays["candidate_ids"].astype(str)
        candidates = np.asarray(arrays["candidate_trajectories"], dtype=np.float64)
        propagated_terminal = np.asarray(
            arrays["propagated_terminal_state"],
            dtype=np.float64,
        )
        propagated_scores = np.asarray(arrays["propagated_scores"], dtype=np.float64)
        raw_scores = np.asarray(arrays["raw_residual_scores"], dtype=np.float64)
        grid_x = np.asarray(arrays["grid_x"], dtype=np.float64)
        grid_y = np.asarray(arrays["grid_y"], dtype=np.float64)

    sample_spec = config["assets"]["development_sample"]
    sample_path = Path(sample_spec["path"])
    with h5py.File(sample_path, "r") as handle:
        truth = np.asarray(
            handle[str(sample_spec["sample_id"])]["data"],
            dtype=np.float64,
        )
    initial_steps = int(config["model_contract"]["initial_history_steps"])
    for candidate in candidates:
        np.testing.assert_array_equal(
            candidate[:initial_steps].astype(np.float32),
            truth[:initial_steps].astype(np.float32),
        )
    spacing_x = float(np.mean(np.diff(grid_x)))
    spacing_y = float(np.mean(np.diff(grid_y)))
    truth_losses = terminal_truth_losses(
        candidates[:, -1],
        truth[-1],
        spacing_y=spacing_y,
        spacing_x=spacing_x,
    )
    propagated_truth_loss = float(
        terminal_truth_losses(
            propagated_terminal[None, ...],
            truth[-1],
            spacing_y=spacing_y,
            spacing_x=spacing_x,
        )[0]
    )
    medoid_index = int(pretruth["diagnostic"]["reference_candidate_index"])
    cell_area = spacing_x * spacing_y
    medoid_scores = cell_area * np.sum(
        (candidates[:, -1] - candidates[medoid_index, -1][None, ...]) ** 2,
        axis=(1, 2, 3),
    )
    selections = {
        "truth_best": int(np.argmin(truth_losses)),
        "propagated": int(np.argmin(propagated_scores)),
        "raw_residual": int(np.argmin(raw_scores)),
        "terminal_medoid_centrality": int(np.argmin(medoid_scores)),
    }
    reveal_payload = {
        "schema": "r097-pdebench-external-development-reveal-v1",
        "status": "DEVELOPMENT_REVEAL_COMPLETE",
        "evidence_class": config["evidence_class"],
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": sample_spec["sample_id"],
        "confirmatory_exclusion": True,
        "candidate_ids": candidate_ids.tolist(),
        "terminal_truth_losses": truth_losses.tolist(),
        "propagated_terminal_truth_loss": propagated_truth_loss,
        "propagated_scores": propagated_scores.tolist(),
        "raw_residual_scores": raw_scores.tolist(),
        "terminal_medoid_centrality_scores": medoid_scores.tolist(),
        "selections": {
            key: {
                "index": value,
                "candidate_id": str(candidate_ids[value]),
            }
            for key, value in selections.items()
        },
        "top1": {
            "propagated_correct": selections["propagated"] == selections["truth_best"],
            "raw_residual_correct": (
                selections["raw_residual"] == selections["truth_best"]
            ),
            "terminal_medoid_centrality_correct": (
                selections["terminal_medoid_centrality"] == selections["truth_best"]
            ),
        },
        "strict_pairwise": {
            "propagated": _pairwise_accuracy(propagated_scores, truth_losses),
            "raw_residual": _pairwise_accuracy(raw_scores, truth_losses),
            "terminal_medoid_centrality": _pairwise_accuracy(
                medoid_scores,
                truth_losses,
            ),
        },
        "truth_terminal_sha256": _array_sha256(truth[-1]),
        "pretruth_manifest_sha256": _sha256(manifest_path),
    }
    reveal_path = output_directory / "development_reveal.json"
    _atomic_json(reveal_path, reveal_payload)
    reveal_manifest = {
        "schema": "r097-pdebench-external-reveal-manifest-v1",
        "run_id": run_id,
        "evidence_class": config["evidence_class"],
        "files": {
            reveal_path.name: _sha256(reveal_path),
            pretruth_path.name: _sha256(pretruth_path),
            arrays_path.name: _sha256(arrays_path),
            manifest_path.name: _sha256(manifest_path),
        },
    }
    _atomic_json(output_directory / "development_reveal_manifest.json", reveal_manifest)
    print("DEVELOPMENT_REVEAL_COMPLETE", str(reveal_path), flush=True)
    return reveal_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/r097_pdebench_external_feasibility.json"),
    )
    parser.add_argument("--phase", choices=("pretruth", "development-reveal"), required=True)
    parser.add_argument("--run-id", required=True)
    arguments = parser.parse_args()
    config = _load_config(arguments.config)
    if arguments.phase == "pretruth":
        _pretruth(arguments.config, config, arguments.run_id)
    else:
        _reveal(arguments.config, config, arguments.run_id)


if __name__ == "__main__":
    main()
