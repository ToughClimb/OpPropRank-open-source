#!/usr/bin/env python3
"""Run frozen pretruth and terminal-truth reveal phases for R097."""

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
    if payload.get("schema") != "r097-pdebench-external-confirmatory-v1":
        raise ValueError("unexpected R097 confirmatory config schema")
    if payload.get("status") != "CONFIRMATORY_PRETRUTH_FROZEN":
        raise ValueError("R097 confirmatory protocol is not frozen")
    if payload.get("evidence_class") != (
        "confirmatory_external_public_model_library"
    ):
        raise ValueError("unexpected R097 confirmatory evidence class")
    return payload


def _official_unet_module(source_root: Path) -> ModuleType:
    source_file = source_root / "pdebench" / "models" / "unet" / "unet.py"
    if not source_file.is_file():
        raise FileNotFoundError(f"official U-Net source is missing: {source_file}")
    specification = importlib.util.spec_from_file_location(
        "r097_confirmatory_official_pdebench_unet",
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
            history = torch.cat(
                (history[..., 1:, :], prediction.unsqueeze(-2)),
                dim=-2,
            )
    return trajectory


def _decode_ids(values: np.ndarray) -> list[str]:
    return [
        value.decode("ascii") if isinstance(value, bytes) else str(value)
        for value in values.tolist()
    ]


def _model_metadata(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {
        "epoch": int(checkpoint["epoch"]),
        "loss": float(checkpoint["loss"]),
        "checkpoint_keys": sorted(checkpoint),
        "state_tensor_count": len(checkpoint["model_state_dict"]),
    }


def _load_models(
    config: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[list[str], list[torch.nn.Module], list[dict[str, Any]]]:
    assets = config["assets"]
    asset_root = Path(assets["root"])
    source_root = Path(assets["official_source_root"])
    observed_commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if observed_commit != assets["official_source_commit"]:
        raise RuntimeError("official PDEBench source commit does not match config")
    official_module = _official_unet_module(source_root)
    contract = config["model_contract"]
    candidate_ids: list[str] = []
    models: list[torch.nn.Module] = []
    rows: list[dict[str, Any]] = []
    for specification in assets["models"]:
        candidate_id = str(specification["candidate_id"])
        checkpoint_path = asset_root / "models" / str(specification["filename"])
        observed_hash = _sha256(checkpoint_path)
        if observed_hash != specification["sha256"]:
            raise RuntimeError(f"checkpoint SHA-256 mismatch for {candidate_id}")
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        model = official_module.UNet2d(
            in_channels=int(contract["model_input_channels"]),
            out_channels=int(contract["output_fields"]),
        )
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"strict checkpoint loading failed for {candidate_id}")
        rows.append(
            {
                "candidate_id": candidate_id,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": observed_hash,
                "checkpoint": _model_metadata(checkpoint),
            }
        )
        candidate_ids.append(candidate_id)
        models.append(model.eval().to(device))
        del checkpoint
    return candidate_ids, models, rows


def _implementation_hashes(config_path: Path) -> dict[str, str]:
    repository = Path(__file__).resolve().parents[1]
    paths = {
        "config": config_path.resolve(),
        "runner": Path(__file__).resolve(),
        "physics_module": (
            repository / "src" / "opproprank" / "pdebench_diffusion_reaction.py"
        ),
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _pretruth(config_path: Path, config: dict[str, Any], run_id: str) -> Path:
    output_directory = Path(config["output_root"]) / run_id
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite existing run {output_directory}")
    output_directory.mkdir(parents=True)

    input_specification = config["assets"]["truth_blind_inputs"]
    input_path = Path(input_specification["path"])
    if _sha256(input_path) != input_specification["sha256"]:
        raise RuntimeError("truth-blind input bundle SHA-256 mismatch")
    expected_ids = [
        f"{index:04d}"
        for index in range(
            int(config["population"]["included_first_id"]),
            int(config["population"]["included_last_id"]) + 1,
        )
    ]
    with h5py.File(input_path, "r") as handle:
        if handle.attrs["schema"] != "r097-pdebench-confirmatory-inputs-v1":
            raise RuntimeError("unexpected truth-blind input schema")
        if handle.attrs["evidence_class"] != "confirmatory_truth_blind_inputs":
            raise RuntimeError("unexpected truth-blind input evidence class")
        if bool(handle.attrs["future_truth_states_included"]):
            raise RuntimeError("input bundle contains forbidden future truth")
        sample_ids = _decode_ids(np.asarray(handle["sample_ids"]))
        if sample_ids != expected_ids or "0900" in sample_ids:
            raise RuntimeError("confirmatory sample population changed")
        histories = np.asarray(handle["initial_history"], dtype=np.float32)
        grid_x = np.asarray(handle["grid_x"], dtype=np.float64)
        grid_y = np.asarray(handle["grid_y"], dtype=np.float64)
        time_values = np.asarray(handle["time_values"], dtype=np.float64)

    contract = config["model_contract"]
    sample_count = int(config["population"]["sample_count"])
    initial_steps = int(contract["initial_history_steps"])
    total_steps = int(contract["autoregressive_total_steps"])
    if histories.shape != (sample_count, initial_steps, 128, 128, 2):
        raise RuntimeError(f"unexpected initial-history shape {histories.shape}")
    if time_values.shape != (total_steps,) or np.any(np.diff(time_values) <= 0.0):
        raise RuntimeError("unexpected time grid")
    spacing_x = float(np.mean(np.diff(grid_x)))
    spacing_y = float(np.mean(np.diff(grid_y)))
    if np.max(np.abs(np.diff(grid_x) - spacing_x)) > 1.0e-7:
        raise RuntimeError("x grid is not uniform")
    if np.max(np.abs(np.diff(grid_y) - spacing_y)) > 1.0e-7:
        raise RuntimeError("y grid is not uniform")

    device = torch.device(str(config["compute"]["device"]))
    requested_uuid = str(config["compute"]["gpu_uuid"]).removeprefix("GPU-")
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
    candidate_ids, models, model_rows = _load_models(config, device=device)
    candidate_count = len(candidate_ids)

    candidate_terminal = np.empty(
        (sample_count, candidate_count, 128, 128, 2),
        dtype=np.float32,
    )
    propagated_terminal = np.empty(
        (sample_count, 128, 128, 2),
        dtype=np.float64,
    )
    propagated_scores = np.empty((sample_count, candidate_count), dtype=np.float64)
    raw_scores = np.empty_like(propagated_scores)
    centrality_scores = np.empty_like(propagated_scores)
    reference_indices = np.empty(sample_count, dtype=np.int16)
    correction_closure = np.empty(sample_count, dtype=np.float64)
    correction_maximum_residual = np.empty(sample_count, dtype=np.float64)
    correction_iterations = np.empty((sample_count, total_steps - 10), dtype=np.int16)
    correction_seconds = np.empty(sample_count, dtype=np.float64)
    rollout_seconds = np.empty((sample_count, candidate_count), dtype=np.float64)
    trajectory_hashes: list[list[str]] = []

    audit_start = int(contract["audit_start_index"])
    audit_time = time_values[audit_start:]
    physics = config["physics_contract"]
    parameters = PDEBenchDiffusionReactionParameters(
        diffusion_u=float(physics["diffusion_u"]),
        diffusion_v=float(physics["diffusion_v"]),
        reaction_offset=float(physics["reaction_offset"]),
    )
    solver = config["linear_solver"]
    run_started = time.perf_counter()
    for sample_index, (sample_id, initial_history) in enumerate(
        zip(sample_ids, histories, strict=True)
    ):
        candidate_trajectories = []
        sample_hashes = []
        for candidate_index, model in enumerate(models):
            rollout_started = time.perf_counter()
            trajectory = _rollout_candidate(
                model,
                initial_history,
                total_steps=total_steps,
                device=device,
            )
            torch.cuda.synchronize(device)
            rollout_seconds[sample_index, candidate_index] = (
                time.perf_counter() - rollout_started
            )
            candidate_terminal[sample_index, candidate_index] = trajectory[-1]
            sample_hashes.append(_array_sha256(trajectory))
            candidate_trajectories.append(trajectory)
        candidates = np.stack(candidate_trajectories)
        correction_started = time.perf_counter()
        diagnostics = compute_pdebench_diffusion_reaction_diagnostics(
            candidates[:, audit_start:],
            initial_state=initial_history[audit_start],
            time_values=audit_time,
            spacing_y=spacing_y,
            spacing_x=spacing_x,
            parameters=parameters,
            relative_tolerance=float(solver["relative_tolerance"]),
            absolute_tolerance=float(solver["absolute_tolerance"]),
            maximum_iterations=int(solver["maximum_iterations"]),
        )
        correction_seconds[sample_index] = time.perf_counter() - correction_started
        propagated_terminal[sample_index] = diagnostics.propagated_terminal_state
        propagated_scores[sample_index] = diagnostics.propagated_scores
        raw_scores[sample_index] = diagnostics.raw_residual_scores
        reference_indices[sample_index] = diagnostics.reference_candidate_index
        correction_closure[sample_index] = diagnostics.correction_relative_closure_norm
        correction_maximum_residual[sample_index] = (
            diagnostics.correction_maximum_step_relative_residual
        )
        correction_iterations[sample_index] = diagnostics.correction_gmres_iterations
        reference_terminal = candidates[
            diagnostics.reference_candidate_index,
            -1,
        ]
        centrality_scores[sample_index] = spacing_x * spacing_y * np.sum(
            (candidates[:, -1] - reference_terminal[None, ...]) ** 2,
            axis=(1, 2, 3),
        )
        trajectory_hashes.append(sample_hashes)
        sample_payload = {
            "schema": "r097-pdebench-external-pretruth-sample-v1",
            "sample_id": sample_id,
            "candidate_ids": candidate_ids,
            "trajectory_sha256": sample_hashes,
            "reference_candidate_index": int(reference_indices[sample_index]),
            "propagated_scores": propagated_scores[sample_index].tolist(),
            "raw_residual_scores": raw_scores[sample_index].tolist(),
            "centrality_scores": centrality_scores[sample_index].tolist(),
            "correction_relative_closure_norm": float(
                correction_closure[sample_index]
            ),
            "correction_maximum_step_relative_residual": float(
                correction_maximum_residual[sample_index]
            ),
            "correction_gmres_iterations": correction_iterations[
                sample_index
            ].tolist(),
            "future_truth_states_read": False,
        }
        _atomic_json(output_directory / f"pretruth_sample_{sample_id}.json", sample_payload)
        print(
            "PRETRUTH_SAMPLE_COMPLETE",
            f"{sample_index + 1}/{sample_count}",
            f"sample={sample_id}",
            f"selected={candidate_ids[int(np.argmin(propagated_scores[sample_index]))]}",
            f"raw_selected={candidate_ids[int(np.argmin(raw_scores[sample_index]))]}",
            f"correction_seconds={correction_seconds[sample_index]:.3f}",
            flush=True,
        )
        del candidates, candidate_trajectories, diagnostics
        gc.collect()

    arrays_path = output_directory / "pretruth_arrays.npz"
    _atomic_npz(
        arrays_path,
        sample_ids=np.asarray(sample_ids, dtype="U4"),
        candidate_ids=np.asarray(candidate_ids, dtype="U32"),
        candidate_terminal_states=candidate_terminal,
        propagated_terminal_states=propagated_terminal,
        propagated_scores=propagated_scores,
        raw_residual_scores=raw_scores,
        centrality_scores=centrality_scores,
        reference_candidate_indices=reference_indices,
        correction_relative_closure_norms=correction_closure,
        correction_maximum_step_relative_residuals=correction_maximum_residual,
        correction_gmres_iterations=correction_iterations,
        correction_seconds=correction_seconds,
        rollout_seconds=rollout_seconds,
        grid_x=grid_x,
        grid_y=grid_y,
        time_values=time_values,
    )
    pretruth_payload = {
        "schema": "r097-pdebench-external-confirmatory-pretruth-v1",
        "status": "PRETRUTH_COMPLETE",
        "evidence_class": config["evidence_class"],
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "config_canonical_sha256": _canonical_sha256(config),
        "implementation_sha256": _implementation_hashes(config_path),
        "official_source_commit": config["assets"]["official_source_commit"],
        "input_bundle": {
            "path": str(input_path),
            "sha256": input_specification["sha256"],
            "future_truth_states_read": False,
        },
        "sealed_terminal_truth": config["assets"]["sealed_terminal_truth"],
        "development_exclusion": config["development_exclusion"],
        "sample_ids": sample_ids,
        "candidate_ids": candidate_ids,
        "models": model_rows,
        "truth_free_summary": {
            "propagated_selection_counts": {
                candidate_id: int(np.sum(np.argmin(propagated_scores, axis=1) == index))
                for index, candidate_id in enumerate(candidate_ids)
            },
            "raw_selection_counts": {
                candidate_id: int(np.sum(np.argmin(raw_scores, axis=1) == index))
                for index, candidate_id in enumerate(candidate_ids)
            },
            "medoid_reference_counts": {
                candidate_id: int(np.sum(reference_indices == index))
                for index, candidate_id in enumerate(candidate_ids)
            },
            "maximum_correction_relative_closure_norm": float(
                np.max(correction_closure)
            ),
            "maximum_correction_step_relative_residual": float(
                np.max(correction_maximum_residual)
            ),
            "mean_correction_seconds": float(np.mean(correction_seconds)),
            "total_run_seconds": time.perf_counter() - run_started,
        },
        "trajectory_sha256": trajectory_hashes,
        "arrays": {
            "path": str(arrays_path),
            "sha256": _sha256(arrays_path),
        },
    }
    pretruth_path = output_directory / "pretruth.json"
    _atomic_json(pretruth_path, pretruth_payload)
    sample_files = sorted(output_directory.glob("pretruth_sample_*.json"))
    manifest = {
        "schema": "r097-pdebench-external-confirmatory-pretruth-manifest-v1",
        "run_id": run_id,
        "evidence_class": config["evidence_class"],
        "files": {
            pretruth_path.name: _sha256(pretruth_path),
            arrays_path.name: _sha256(arrays_path),
            **{path.name: _sha256(path) for path in sample_files},
        },
    }
    _atomic_json(output_directory / "pretruth_manifest.json", manifest)
    print("CONFIRMATORY_PRETRUTH_COMPLETE", str(output_directory), flush=True)
    return output_directory


def _strict_pairwise(
    scores: np.ndarray,
    truth_losses: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    if scores.shape != truth_losses.shape or scores.ndim != 2:
        raise ValueError("scores and truth losses must be matching matrices")
    pairs = [
        (left, right)
        for left in range(scores.shape[1])
        for right in range(left + 1, scores.shape[1])
    ]
    correct = np.empty((scores.shape[0], len(pairs)), dtype=bool)
    for pair_index, (left, right) in enumerate(pairs):
        score_gap = scores[:, right] - scores[:, left]
        truth_gap = truth_losses[:, right] - truth_losses[:, left]
        correct[:, pair_index] = (
            (score_gap != 0.0)
            & (truth_gap != 0.0)
            & (np.sign(score_gap) == np.sign(truth_gap))
        )
    return correct, pairs


def _percentile_interval(values: np.ndarray, confidence: float) -> list[float]:
    alpha = 0.5 * (1.0 - confidence)
    return [
        float(np.quantile(values, alpha, method="linear")),
        float(np.quantile(values, 1.0 - alpha, method="linear")),
    ]


def _bootstrap_metrics(
    per_sample: dict[str, np.ndarray],
    *,
    replicates: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    sample_count = next(iter(per_sample.values())).size
    if sample_count < 2 or any(values.shape != (sample_count,) for values in per_sample.values()):
        raise ValueError("bootstrap inputs must be equal nontrivial sample vectors")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, sample_count, size=(replicates, sample_count))
    distributions = {
        name: np.mean(values[indices], axis=1)
        for name, values in per_sample.items()
    }
    return {
        name: {
            "point": float(np.mean(per_sample[name])),
            "interval": _percentile_interval(distribution, confidence),
        }
        for name, distribution in distributions.items()
    }


def _reveal(
    config_path: Path,
    config: dict[str, Any],
    run_id: str,
    truth_path: Path,
) -> Path:
    output_directory = Path(config["output_root"]) / run_id
    pretruth_path = output_directory / "pretruth.json"
    arrays_path = output_directory / "pretruth_arrays.npz"
    manifest_path = output_directory / "pretruth_manifest.json"
    reveal_path = output_directory / "confirmatory_reveal.json"
    if reveal_path.exists():
        raise FileExistsError("refusing to overwrite an existing reveal")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, expected_hash in manifest["files"].items():
        path = output_directory / filename
        if _sha256(path) != expected_hash:
            raise RuntimeError(f"pretruth file changed after freeze: {filename}")
    pretruth = json.loads(pretruth_path.read_text(encoding="utf-8"))
    if pretruth["status"] != "PRETRUTH_COMPLETE":
        raise RuntimeError("pretruth run is incomplete")
    if pretruth["config_sha256"] != _sha256(config_path):
        raise RuntimeError("config changed between pretruth and reveal")
    if pretruth["input_bundle"]["future_truth_states_read"]:
        raise RuntimeError("pretruth bundle claims prior future-truth access")
    truth_specification = config["assets"]["sealed_terminal_truth"]
    if _sha256(truth_path) != truth_specification["sha256"]:
        raise RuntimeError("sealed terminal truth SHA-256 mismatch")

    with np.load(arrays_path, allow_pickle=False) as arrays:
        sample_ids = arrays["sample_ids"].astype(str).tolist()
        candidate_ids = arrays["candidate_ids"].astype(str).tolist()
        candidate_terminal = np.asarray(
            arrays["candidate_terminal_states"],
            dtype=np.float64,
        )
        propagated_terminal = np.asarray(
            arrays["propagated_terminal_states"],
            dtype=np.float64,
        )
        propagated_scores = np.asarray(arrays["propagated_scores"], dtype=np.float64)
        raw_scores = np.asarray(arrays["raw_residual_scores"], dtype=np.float64)
        centrality_scores = np.asarray(arrays["centrality_scores"], dtype=np.float64)
        grid_x = np.asarray(arrays["grid_x"], dtype=np.float64)
        grid_y = np.asarray(arrays["grid_y"], dtype=np.float64)
    with h5py.File(truth_path, "r") as handle:
        if handle.attrs["schema"] != (
            "r097-pdebench-confirmatory-terminal-truth-v1"
        ):
            raise RuntimeError("unexpected sealed truth schema")
        if handle.attrs["evidence_class"] != (
            "sealed_confirmatory_terminal_truth"
        ):
            raise RuntimeError("unexpected sealed truth evidence class")
        truth_ids = _decode_ids(np.asarray(handle["sample_ids"]))
        if truth_ids != sample_ids:
            raise RuntimeError("sealed truth sample order does not match pretruth")
        terminal_truth = np.asarray(handle["terminal_truth"], dtype=np.float64)

    spacing_x = float(np.mean(np.diff(grid_x)))
    spacing_y = float(np.mean(np.diff(grid_y)))
    truth_losses = np.stack(
        [
            terminal_truth_losses(
                candidate_terminal[index],
                terminal_truth[index],
                spacing_y=spacing_y,
                spacing_x=spacing_x,
            )
            for index in range(len(sample_ids))
        ]
    )
    propagated_task_losses = np.asarray(
        [
            terminal_truth_losses(
                propagated_terminal[index][None, ...],
                terminal_truth[index],
                spacing_y=spacing_y,
                spacing_x=spacing_x,
            )[0]
            for index in range(len(sample_ids))
        ]
    )
    method_scores = {
        "propagated": propagated_scores,
        "raw_residual": raw_scores,
        "medoid_centrality": centrality_scores,
    }
    pairwise = {}
    per_sample_pairwise = {}
    pairs: list[tuple[int, int]] | None = None
    for name, scores in method_scores.items():
        correct, observed_pairs = _strict_pairwise(scores, truth_losses)
        if pairs is None:
            pairs = observed_pairs
        elif pairs != observed_pairs:
            raise RuntimeError("pair ordering changed across methods")
        per_sample_pairwise[name] = np.mean(correct, axis=1)
        pairwise[name] = {
            "correct": int(np.sum(correct)),
            "total": int(correct.size),
            "accuracy": float(np.mean(correct)),
        }
    assert pairs is not None

    truth_best = np.argmin(truth_losses, axis=1)
    selections = {
        name: np.argmin(scores, axis=1)
        for name, scores in method_scores.items()
    }
    top1 = {
        name: (selection == truth_best).astype(np.float64)
        for name, selection in selections.items()
    }
    oracle_losses = np.min(truth_losses, axis=1)
    regrets = {
        name: truth_losses[np.arange(len(sample_ids)), selection] - oracle_losses
        for name, selection in selections.items()
    }
    bootstrap_specification = config["evaluation"]["bootstrap"]
    pairwise_bootstrap_inputs = {
        "propagated_accuracy": per_sample_pairwise["propagated"],
        "raw_accuracy": per_sample_pairwise["raw_residual"],
        "medoid_accuracy": per_sample_pairwise["medoid_centrality"],
        "propagated_minus_raw": (
            per_sample_pairwise["propagated"]
            - per_sample_pairwise["raw_residual"]
        ),
        "propagated_minus_medoid": (
            per_sample_pairwise["propagated"]
            - per_sample_pairwise["medoid_centrality"]
        ),
    }
    bootstrap = _bootstrap_metrics(
        pairwise_bootstrap_inputs,
        replicates=int(bootstrap_specification["replicates"]),
        seed=int(bootstrap_specification["seed"]),
        confidence=float(bootstrap_specification["confidence"]),
    )
    gates = config["evaluation"]["gates"]
    gate_results = {
        "minimum_propagated_pairwise_accuracy": (
            pairwise["propagated"]["accuracy"]
            >= float(gates["minimum_propagated_pairwise_accuracy"])
        ),
        "minimum_propagated_top1_accuracy": (
            float(np.mean(top1["propagated"]))
            >= float(gates["minimum_propagated_top1_accuracy"])
        ),
        "propagated_minus_raw_pairwise_bootstrap_lower": (
            bootstrap["propagated_minus_raw"]["interval"][0]
            > float(
                gates[
                    "propagated_minus_raw_pairwise_bootstrap_lower_must_exceed"
                ]
            )
        ),
        "propagated_top1_not_below_raw": (
            float(np.mean(top1["propagated"]))
            >= float(np.mean(top1["raw_residual"]))
        ),
    }
    sample_rows = []
    for index, sample_id in enumerate(sample_ids):
        sample_rows.append(
            {
                "sample_id": sample_id,
                "truth_losses": truth_losses[index].tolist(),
                "truth_best": candidate_ids[int(truth_best[index])],
                "propagated_selected": candidate_ids[int(selections["propagated"][index])],
                "raw_selected": candidate_ids[int(selections["raw_residual"][index])],
                "medoid_selected": candidate_ids[
                    int(selections["medoid_centrality"][index])
                ],
                "propagated_pairwise_correct": int(
                    round(3.0 * per_sample_pairwise["propagated"][index])
                ),
                "raw_pairwise_correct": int(
                    round(3.0 * per_sample_pairwise["raw_residual"][index])
                ),
                "medoid_pairwise_correct": int(
                    round(3.0 * per_sample_pairwise["medoid_centrality"][index])
                ),
                "propagated_task_estimate_truth_loss": float(
                    propagated_task_losses[index]
                ),
            }
        )

    reveal_arrays_path = output_directory / "confirmatory_reveal_arrays.npz"
    _atomic_npz(
        reveal_arrays_path,
        terminal_truth_losses=truth_losses,
        propagated_task_estimate_truth_losses=propagated_task_losses,
        truth_best_indices=truth_best,
        propagated_selected_indices=selections["propagated"],
        raw_selected_indices=selections["raw_residual"],
        medoid_selected_indices=selections["medoid_centrality"],
    )
    reveal_payload = {
        "schema": "r097-pdebench-external-confirmatory-reveal-v1",
        "status": "CONFIRMATORY_REVEAL_COMPLETE",
        "evidence_class": config["evidence_class"],
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(sample_ids),
        "candidate_ids": candidate_ids,
        "development_exclusion": config["development_exclusion"],
        "truth_sha256": _sha256(truth_path),
        "pretruth_manifest_sha256": _sha256(manifest_path),
        "strict_pairwise": pairwise,
        "top1": {
            name: {
                "correct": int(np.sum(values)),
                "total": int(values.size),
                "accuracy": float(np.mean(values)),
            }
            for name, values in top1.items()
        },
        "regret": {
            name: {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "maximum": float(np.max(values)),
            }
            for name, values in regrets.items()
        },
        "propagated_task_estimate": {
            "mean_terminal_truth_loss": float(np.mean(propagated_task_losses)),
            "median_terminal_truth_loss": float(np.median(propagated_task_losses)),
            "better_than_or_equal_to_oracle_checkpoint_count": int(
                np.sum(propagated_task_losses <= oracle_losses)
            ),
        },
        "truth_best_counts": {
            candidate_id: int(np.sum(truth_best == index))
            for index, candidate_id in enumerate(candidate_ids)
        },
        "bootstrap": {
            "contract": bootstrap_specification,
            "metrics": bootstrap,
        },
        "gates": {
            "results": gate_results,
            "all_pass": bool(all(gate_results.values())),
        },
        "pair_order": [
            [candidate_ids[left], candidate_ids[right]] for left, right in pairs
        ],
        "sample_rows": sample_rows,
        "arrays": {
            "path": str(reveal_arrays_path),
            "sha256": _sha256(reveal_arrays_path),
        },
    }
    _atomic_json(reveal_path, reveal_payload)
    reveal_manifest = {
        "schema": "r097-pdebench-external-confirmatory-reveal-manifest-v1",
        "run_id": run_id,
        "evidence_class": config["evidence_class"],
        "files": {
            reveal_path.name: _sha256(reveal_path),
            reveal_arrays_path.name: _sha256(reveal_arrays_path),
            pretruth_path.name: _sha256(pretruth_path),
            arrays_path.name: _sha256(arrays_path),
            manifest_path.name: _sha256(manifest_path),
        },
    }
    _atomic_json(output_directory / "confirmatory_reveal_manifest.json", reveal_manifest)
    print(
        "CONFIRMATORY_REVEAL_COMPLETE",
        f"all_gates_pass={all(gate_results.values())}",
        str(reveal_path),
        flush=True,
    )
    return reveal_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/r097_pdebench_external_confirmatory.json"),
    )
    parser.add_argument("--phase", choices=("pretruth", "reveal"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--truth", type=Path)
    arguments = parser.parse_args()
    config = _load_config(arguments.config)
    if arguments.phase == "pretruth":
        if arguments.truth is not None:
            raise ValueError("pretruth phase must not receive a truth path")
        _pretruth(arguments.config, config, arguments.run_id)
    else:
        if arguments.truth is None:
            raise ValueError("reveal phase requires --truth")
        _reveal(arguments.config, config, arguments.run_id, arguments.truth)


if __name__ == "__main__":
    main()
