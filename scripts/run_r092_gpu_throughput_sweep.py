#!/usr/bin/env python3
"""Select R092 GPU settings from a frozen, ID-only throughput protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROTOCOL_SCHEMA = "r092-gpu-throughput-sweep-protocol-v2"
RESULT_SCHEMA = "r092-gpu-throughput-sweep-result-v2"
MANIFEST_SCHEMA = "r092-gpu-throughput-sweep-manifest-v2"
EXPECTED_PROTOCOL_SHA256 = (
    "b20eb5b421fa33b5b88d00b20bfcbe05005d6e42c9248ae95084d18bfbd307f8"
)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_records(root: Path) -> list[dict[str, Any]]:
    paths = sorted(
        candidate for candidate in root.rglob("*") if candidate.is_file()
    )
    records = []
    for path in paths:
        if path == root / "manifest.json":
            continue
        records.append(
            {
                "path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    return records


def _git_state(repository: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "commit": commit,
        "worktree_clean": not bool(status.strip()),
        "status_porcelain": status.splitlines(),
    }


def _source_label(path: Path, repository: Path) -> str:
    try:
        return str(path.resolve().relative_to(repository.resolve()))
    except ValueError:
        return str(path.resolve())


def _load_protocol(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        protocol = json.load(stream)
    if protocol.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("unsupported R092 GPU sweep protocol schema")
    if protocol.get("development_only") is not True:
        raise ValueError("R092 GPU sweep must remain development-only")
    if protocol.get("fresh_ood_inputs_used") is not False:
        raise ValueError("R092 GPU sweep protocol permits fresh OOD inputs")
    if protocol.get("fresh_ood_truth_accessed") is not False:
        raise ValueError("R092 GPU sweep protocol permits fresh OOD truth")
    workload = protocol.get("workload", {})
    required_positive = (
        "train_samples",
        "id_samples",
        "epochs",
        "evaluation_batch_size",
        "replicates",
    )
    if any(int(workload.get(name, 0)) < 1 for name in required_positive):
        raise ValueError("R092 GPU sweep workload counts must be positive")
    batches = protocol.get("batch_candidates", {})
    if set(batches) != {"fno", "cno"}:
        raise ValueError("R092 GPU sweep requires FNO and CNO batch candidates")
    if any(
        not values or any(type(value) is not int or value < 1 for value in values)
        for values in batches.values()
    ):
        raise ValueError("R092 batch candidates must be positive integers")
    concurrency = protocol.get("concurrency_candidates", [])
    if not concurrency or any(
        type(value) is not int or value < 1 for value in concurrency
    ):
        raise ValueError("R092 concurrency candidates must be positive integers")
    gpu = protocol.get("gpu", {})
    fractions = (
        float(gpu.get("minimum_device_headroom_fraction", -1.0)),
        float(gpu.get("maximum_idle_memory_fraction", -1.0)),
        float(gpu.get("minimum_monitor_coverage_fraction", -1.0)),
    )
    if any(not 0.0 <= value < 1.0 for value in fractions):
        raise ValueError("R092 GPU fraction gates must lie in [0,1)")
    if not str(gpu.get("physical_gpu_selector", "")):
        raise ValueError("R092 physical GPU selector must be explicit")
    if int(gpu.get("idle_samples", 0)) < 2:
        raise ValueError("R092 idle gate requires at least two samples")
    if float(gpu.get("idle_interval_seconds", 0.0)) <= 0.0:
        raise ValueError("R092 idle interval must be positive")
    if float(gpu.get("monitor_poll_seconds", 0.0)) <= 0.0:
        raise ValueError("R092 monitor poll interval must be positive")
    if not 0.0 <= float(gpu.get("maximum_idle_utilization_percent", -1.0)) < 100.0:
        raise ValueError("R092 idle utilization gate must lie in [0,100)")
    if gpu.get("require_zero_compute_processes") is not True:
        raise ValueError("R092 v2 must require zero CUDA compute processes")
    amendment = protocol.get("infrastructure_amendment", {})
    if (
        amendment.get("scientific_inputs_or_truth_used") is not False
        or amendment.get("failed_v1_manifest_sha256")
        != "800026436c262a842972434cc577cec213e736459863b46fcc56313dfd8cb816"
        or not str(amendment.get("reason", ""))
    ):
        raise ValueError("R092 WSL idle-baseline amendment changed")
    selection = protocol.get("selection", {})
    if selection.get("primary_metric") != "end_to_end_completed_samples_per_second":
        raise ValueError("R092 throughput selection metric changed")
    if selection.get("tie_break") != "smaller_resource_setting":
        raise ValueError("R092 throughput tie-break changed")
    replay = protocol.get("replay", {})
    if replay != {
        "same_seed_and_workload": True,
        "selected_batch_and_concurrency": True,
        "exact_epoch_loss_match": True,
        "exact_state_dict_hash_match": True,
    }:
        raise ValueError("R092 selected-setting replay contract changed")
    return protocol


def _gpu_sample(selector: str) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            (
                "--query-gpu=index,uuid,name,memory.used,memory.total,"
                "utilization.gpu,power.draw"
            ),
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError("physical GPU selector did not resolve to exactly one device")
    fields = [value.strip() for value in lines[0].split(",")]
    if len(fields) != 7:
        raise RuntimeError("unexpected nvidia-smi GPU sample format")
    return {
        "physical_index": int(fields[0]),
        "uuid": fields[1],
        "name": fields[2],
        "memory_used_mib": float(fields[3]),
        "memory_total_mib": float(fields[4]),
        "utilization_percent": float(fields[5]),
        "power_watts": float(fields[6]),
    }


def _compute_processes(selector: str) -> list[dict[str, Any]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    records = []
    for line in completed.stdout.splitlines():
        normalized = line.strip()
        if not normalized or "No running processes found" in normalized:
            continue
        fields = [value.strip() for value in normalized.split(",")]
        if len(fields) != 2:
            raise RuntimeError("unexpected nvidia-smi compute-process format")
        records.append({"pid": int(fields[0]), "used_gpu_memory_mib": float(fields[1])})
    return records


def _idle_gate(protocol: Mapping[str, Any]) -> dict[str, Any]:
    gpu = protocol["gpu"]
    selector = str(gpu["physical_gpu_selector"])
    sample_count = int(gpu["idle_samples"])
    interval = float(gpu["idle_interval_seconds"])
    samples = []
    for index in range(sample_count):
        samples.append(_gpu_sample(selector))
        if index + 1 < sample_count:
            time.sleep(interval)
    identities = {(row["physical_index"], row["uuid"]) for row in samples}
    if len(identities) != 1:
        raise RuntimeError("GPU identity changed during idle gate")
    maximum_memory_fraction = max(
        row["memory_used_mib"] / row["memory_total_mib"] for row in samples
    )
    maximum_utilization = max(row["utilization_percent"] for row in samples)
    compute_processes = _compute_processes(selector)
    require_zero_compute_processes = bool(gpu["require_zero_compute_processes"])
    passed = bool(
        maximum_memory_fraction
        <= float(gpu["maximum_idle_memory_fraction"])
        and maximum_utilization
        <= float(gpu["maximum_idle_utilization_percent"])
        and (not require_zero_compute_processes or not compute_processes)
    )
    return {
        "passed": passed,
        "samples": samples,
        "maximum_memory_fraction": maximum_memory_fraction,
        "maximum_utilization_percent": maximum_utilization,
        "compute_processes": compute_processes,
        "require_zero_compute_processes": require_zero_compute_processes,
        "memory_threshold": float(gpu["maximum_idle_memory_fraction"]),
        "utilization_threshold_percent": float(
            gpu["maximum_idle_utilization_percent"]
        ),
    }


def _parse_last_json_line(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("subprocess stdout contained no JSON object")


def _known_configuration_failure(text: str) -> bool:
    normalized = text.lower()
    return any(
        marker in normalized
        for marker in (
            "cuda out of memory",
            "outofmemoryerror",
            "floatingpointerror",
            "non-finite",
        )
    )


def _run_profiled(
    command: Sequence[str],
    *,
    cwd: Path,
    log_prefix: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    stdout_path = log_prefix.with_suffix(".stdout.log")
    stderr_path = log_prefix.with_suffix(".stderr.log")
    profile_path = log_prefix.with_suffix(".profile.json")
    profile: dict[str, Any] = {
        "command": list(command),
        "status": "started",
        "returncode": None,
        "payload": None,
        "parse_error": None,
        "launch_error": None,
        "stdout_path": str(stdout_path.resolve()),
        "stderr_path": str(stderr_path.resolve()),
    }
    stdout = ""
    stderr = ""
    try:
        idle = _idle_gate(protocol)
        profile["idle_gate"] = idle
        if not idle["passed"]:
            profile["status"] = "blocked_gpu_not_idle"
            profile["observation_class"] = "infrastructure_invalid"
            return profile
        identity = idle["samples"][0]
        selector = str(protocol["gpu"]["physical_gpu_selector"])
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = selector
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["PYTHONPATH"] = "src:."
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            environment[name] = "1"
        poll_seconds = float(protocol["gpu"]["monitor_poll_seconds"])
        minimum_coverage = float(
            protocol["gpu"]["minimum_monitor_coverage_fraction"]
        )
        samples: list[dict[str, Any]] = []
        monitor_errors: list[str] = []
        stop = threading.Event()

        def monitor() -> None:
            while not stop.is_set():
                try:
                    sample = _gpu_sample(selector)
                    if sample["uuid"] != identity["uuid"]:
                        raise RuntimeError("monitored GPU UUID changed")
                    sample["elapsed_monotonic_seconds"] = time.perf_counter()
                    samples.append(sample)
                except BaseException as error:
                    monitor_errors.append(f"{type(error).__name__}: {error}")
                stop.wait(poll_seconds)

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        began = time.perf_counter()
        monitor_thread.start()
        try:
            completed = subprocess.run(
                list(command),
                cwd=cwd,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            stdout = completed.stdout
            stderr = completed.stderr
            profile["returncode"] = completed.returncode
        except BaseException as error:
            profile["launch_error"] = f"{type(error).__name__}: {error}"
        elapsed = time.perf_counter() - began
        stop.set()
        monitor_thread.join(timeout=max(1.0, poll_seconds * 4.0))
        expected_samples = max(1.0, elapsed / poll_seconds)
        coverage = min(1.0, len(samples) / expected_samples)
        monitoring_passed = bool(
            not monitor_errors
            and len(samples) >= 2
            and coverage >= minimum_coverage
        )
        profile.update(
            {
                "elapsed_seconds": elapsed,
                "gpu_selector": selector,
                "gpu_identity": {
                    "physical_index": identity["physical_index"],
                    "uuid": identity["uuid"],
                    "name": identity["name"],
                },
                "monitor_sample_count": len(samples),
                "monitor_expected_sample_count": expected_samples,
                "monitor_coverage_fraction": coverage,
                "monitor_minimum_coverage_fraction": minimum_coverage,
                "monitor_errors": monitor_errors,
                "monitoring_passed": monitoring_passed,
                "sampled_peak_memory_used_mib": (
                    max(row["memory_used_mib"] for row in samples)
                    if samples
                    else None
                ),
                "sampled_mean_utilization_percent": (
                    sum(row["utilization_percent"] for row in samples)
                    / len(samples)
                    if samples
                    else None
                ),
                "sampled_peak_utilization_percent": (
                    max(row["utilization_percent"] for row in samples)
                    if samples
                    else None
                ),
            }
        )
        if profile["returncode"] is not None:
            try:
                profile["payload"] = _parse_last_json_line(stdout)
            except ValueError as error:
                profile["parse_error"] = str(error)
        profile["status"] = (
            "completed"
            if profile["returncode"] == 0
            and profile["payload"] is not None
            and monitoring_passed
            else "failed"
        )
        if profile["status"] == "completed":
            profile["observation_class"] = "valid_observation"
        elif (
            profile["returncode"] not in (None, 0)
            and monitoring_passed
            and profile["launch_error"] is None
            and _known_configuration_failure(stdout + "\n" + stderr)
        ):
            profile["observation_class"] = "configuration_failure"
        else:
            profile["observation_class"] = "infrastructure_invalid"
        return profile
    except BaseException as error:
        profile["status"] = "failed"
        profile["observation_class"] = "infrastructure_invalid"
        profile["launch_error"] = f"{type(error).__name__}: {error}"
        profile["traceback"] = traceback.format_exc()
        return profile
    finally:
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")
        _write_json(profile_path, profile)


def _conservative_headroom(
    profile: Mapping[str, Any],
    *,
    reserved_accounting_mib: float,
    minimum_headroom_fraction: float,
) -> dict[str, Any]:
    idle_samples = profile.get("idle_gate", {}).get("samples", [])
    if not idle_samples or not profile.get("monitoring_passed", False):
        return {
            "passed": False,
            "reason": "missing_idle_or_monitoring_evidence",
            "headroom_fraction": 0.0,
        }
    baseline_mib = max(row["memory_used_mib"] for row in idle_samples)
    total_mib = float(idle_samples[0]["memory_total_mib"])
    sampled_peak = profile.get("sampled_peak_memory_used_mib")
    if sampled_peak is None:
        return {
            "passed": False,
            "reason": "missing_sampled_peak",
            "headroom_fraction": 0.0,
        }
    allocator_accounted_peak = baseline_mib + reserved_accounting_mib
    conservative_peak = max(float(sampled_peak), allocator_accounted_peak)
    headroom = max(0.0, 1.0 - conservative_peak / total_mib)
    return {
        "passed": bool(headroom >= minimum_headroom_fraction),
        "reason": "max_of_sampled_peak_and_allocator_accounting",
        "baseline_memory_used_mib": baseline_mib,
        "sampled_peak_memory_used_mib": float(sampled_peak),
        "reserved_accounting_mib": reserved_accounting_mib,
        "allocator_accounted_peak_mib": allocator_accounted_peak,
        "conservative_peak_memory_used_mib": conservative_peak,
        "memory_total_mib": total_mib,
        "headroom_fraction": headroom,
        "minimum_headroom_fraction": minimum_headroom_fraction,
    }


def _select_best(
    records: Sequence[Mapping[str, Any]],
    *,
    throughput_field: str,
    resource_field: str,
    expected_count: int,
) -> dict[str, Any]:
    if len(records) != expected_count:
        raise RuntimeError("frozen throughput sweep record count is incomplete")
    infrastructure_invalid = [
        record
        for record in records
        if record.get("observation_class") == "infrastructure_invalid"
    ]
    if infrastructure_invalid:
        raise RuntimeError(
            "frozen throughput sweep contains infrastructure-invalid observations"
        )
    eligible = [
        dict(record)
        for record in records
        if record.get("observation_class") == "valid_observation"
        and record.get("status") == "completed"
        and bool(record.get("finite", False))
        and bool(record.get("headroom", {}).get("passed", False))
    ]
    if not eligible:
        raise RuntimeError("no finite throughput configuration met the headroom gate")
    return max(
        eligible,
        key=lambda record: (
            float(record[throughput_field]),
            -int(record[resource_field]),
        ),
    )


def _candidate_summary(profile: Mapping[str, Any]) -> dict[str, Any] | None:
    payload = profile.get("payload")
    if not isinstance(payload, Mapping) or not payload.get("artifact_directory"):
        return None
    path = Path(str(payload["artifact_directory"])) / "summary.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _candidate_profile_fingerprint(profile: Mapping[str, Any]) -> dict[str, Any]:
    payload = profile.get("payload")
    if not isinstance(payload, Mapping) or not payload.get("artifact_directory"):
        raise ValueError("candidate profile has no artifact directory")
    root = Path(str(payload["artifact_directory"]))
    rows = []
    for result_path in sorted(root.glob("*/seed_*/result.json")):
        with result_path.open("r", encoding="utf-8") as stream:
            result = json.load(stream)
        rows.append(
            {
                "library": result_path.parents[1].name,
                "seed_directory": result_path.parent.name,
                "history": [
                    {
                        "epoch": row["epoch"],
                        "train_mse": row["train_mse"],
                    }
                    for row in result["history"]
                ],
                "checkpoints": [
                    {
                        "epoch": row["epoch"],
                        "state_dict_sha256": row["state_dict_sha256"],
                    }
                    for row in result["checkpoints"]
                ],
            }
        )
    if not rows:
        raise ValueError("candidate profile contains no seed results")
    return {"rows": rows}


def _candidate_command(
    *,
    python: str,
    architecture: str,
    batch_size: int,
    concurrency: int,
    protocol: Mapping[str, Any],
    output: Path,
) -> list[str]:
    workload = protocol["workload"]
    return [
        python,
        "scripts/run_r092_candidate_pilot.py",
        "--replicates",
        str(workload["replicates"]),
        "--architectures",
        architecture,
        "--seeds-per-library",
        "1",
        "--epochs",
        str(workload["epochs"]),
        "--train-samples",
        str(workload["train_samples"]),
        "--id-samples",
        str(workload["id_samples"]),
        "--parallel-libraries",
        str(concurrency),
        "--batch-size",
        str(batch_size),
        "--evaluation-batch-size",
        str(workload["evaluation_batch_size"]),
        "--artifacts-root",
        str(output / "runs"),
    ]


def _candidate_record(
    profile: Mapping[str, Any],
    *,
    architecture: str,
    batch_size: int,
    concurrency: int,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    summary = _candidate_summary(profile)
    workload = protocol["workload"]
    completed = int(summary.get("completed_libraries", 0)) if summary else 0
    failed = int(summary.get("failed_libraries", 1)) if summary else 1
    maximum_reserved_bytes = 0
    if summary:
        maximum_reserved_bytes = max(
            (
                int(result.get("maximum_peak_cuda_memory_reserved_bytes", 0))
                for result in summary.get("results", [])
                if result.get("status") == "completed"
            ),
            default=0,
        )
    reserve_upper_mib = (
        concurrency * maximum_reserved_bytes / (1024**2)
    )
    headroom = _conservative_headroom(
        profile,
        reserved_accounting_mib=reserve_upper_mib,
        minimum_headroom_fraction=float(
            protocol["gpu"]["minimum_device_headroom_fraction"]
        ),
    )
    aggregate_samples = (
        completed * int(workload["train_samples"]) * int(workload["epochs"])
    )
    elapsed = float(profile.get("elapsed_seconds", 0.0))
    finite = bool(
        profile.get("status") == "completed"
        and summary
        and completed == int(workload["replicates"])
        and failed == 0
        and all(
            result.get("status") == "completed"
            for result in summary.get("results", [])
        )
    )
    observation_class = str(
        profile.get("observation_class", "infrastructure_invalid")
    )
    if observation_class == "infrastructure_invalid" and summary:
        failed_results = [
            result
            for result in summary.get("results", [])
            if result.get("status") != "completed"
        ]
        failure_text = "\n".join(
            " ".join(
                str(result.get(field, ""))
                for field in ("error_type", "error", "traceback")
            )
            for result in failed_results
        )
        if (
            profile.get("monitoring_passed") is True
            and profile.get("launch_error") is None
            and failed_results
            and _known_configuration_failure(failure_text)
        ):
            observation_class = "configuration_failure"
    return {
        "phase": "concurrency",
        "architecture": architecture,
        "batch_size": batch_size,
        "parallel_libraries": concurrency,
        "status": "completed" if finite else "failed",
        "observation_class": (
            "valid_observation" if finite else observation_class
        ),
        "finite": finite,
        "completed_libraries": completed,
        "failed_libraries": failed,
        "end_to_end_completed_samples_per_second": (
            aggregate_samples / elapsed if elapsed > 0.0 else 0.0
        ),
        "headroom": headroom,
        "profile": dict(profile),
    }


def _finalize(
    *,
    output: Path,
    result: dict[str, Any],
    repository: Path,
    source_paths: Sequence[Path],
) -> dict[str, Any]:
    try:
        result["git_end"] = _git_state(repository)
    except BaseException as error:
        result["git_end_error"] = f"{type(error).__name__}: {error}"
        result["git_end"] = None
    result["source_sha256_end"] = {
        _source_label(path, repository): _file_sha256(path)
        for path in source_paths
        if path.is_file()
    }
    start_git = result.get("git_start")
    end_git = result.get("git_end")
    provenance_passed = bool(
        isinstance(start_git, Mapping)
        and isinstance(end_git, Mapping)
        and start_git.get("worktree_clean") is True
        and end_git.get("worktree_clean") is True
        and start_git.get("commit") == end_git.get("commit")
        and result.get("source_sha256_start") == result.get("source_sha256_end")
        and result.get("frozen_protocol_matched") is True
    )
    result["provenance_passed"] = provenance_passed
    result["formal_gate_eligible"] = bool(
        result.get("status") == "completed"
        and provenance_passed
        and result.get("complete_frozen_sweep") is True
        and result.get("all_selected_concurrency_replays_passed") is True
    )
    result_path = output / "result.json"
    _write_json(result_path, result)
    records = _artifact_records(output)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "result_path": str(result_path.resolve()),
        "result_sha256": _file_sha256(result_path),
        "file_count": len(records),
        "files": records,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/r092_gpu_throughput_protocol.json"),
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/sine_gordon"),
    )
    arguments = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    protocol_path = (
        arguments.protocol
        if arguments.protocol.is_absolute()
        else repository / arguments.protocol
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = arguments.artifacts_root / f"r092_gpu_sweep_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    if not protocol_path.resolve().is_relative_to(repository.resolve()):
        protocol_location_error = (
            "GPU sweep protocol must be a tracked file inside the repository"
        )
    else:
        protocol_location_error = None
    source_paths = (
        Path(__file__).resolve(),
        protocol_path,
        repository / "scripts/run_r092_training_pilot.py",
        repository / "scripts/run_r092_candidate_pilot.py",
        repository / "src/opproprank/sine_gordon_training.py",
    )
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "status": "started",
        "development_only": True,
        "fresh_ood_inputs_used": False,
        "fresh_ood_truth_accessed": False,
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": None,
        "expected_protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "frozen_protocol_matched": False,
        "artifact_directory": str(output.resolve()),
        "batch_records": [],
        "concurrency_records": [],
        "selected_setting_replays": [],
        "software_versions": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
        },
    }
    exit_code = 1
    try:
        if protocol_location_error is not None:
            raise ValueError(protocol_location_error)
        protocol_sha256 = _file_sha256(protocol_path)
        result["protocol_sha256"] = protocol_sha256
        if protocol_sha256 != EXPECTED_PROTOCOL_SHA256:
            raise ValueError("R092 frozen GPU throughput protocol digest changed")
        protocol = _load_protocol(protocol_path)
        result["frozen_protocol_matched"] = True
        result["resolved_protocol"] = protocol
        result["git_start"] = _git_state(repository)
        result["source_sha256_start"] = {
            _source_label(path, repository): _file_sha256(path)
            for path in source_paths
        }
        if not result["git_start"]["worktree_clean"]:
            raise RuntimeError("throughput sweep requires a clean worktree")
        python = sys.executable
        workload = protocol["workload"]
        selected_batches: dict[str, int] = {}
        for architecture in ("fno", "cno"):
            architecture_records = []
            for batch_size in protocol["batch_candidates"][architecture]:
                profile = _run_profiled(
                    [
                        python,
                        "scripts/run_r092_training_pilot.py",
                        "--architecture",
                        architecture,
                        "--seed",
                        str(
                            workload["batch_sweep_seed_fno"]
                            if architecture == "fno"
                            else workload["batch_sweep_seed_cno"]
                        ),
                        "--train-samples",
                        str(workload["train_samples"]),
                        "--id-samples",
                        str(workload["id_samples"]),
                        "--epochs",
                        str(workload["epochs"]),
                        "--batch-size",
                        str(batch_size),
                        "--evaluation-batch-size",
                        str(workload["evaluation_batch_size"]),
                        "--no-deterministic-replay",
                        "--artifacts-root",
                        str(output / "runs"),
                    ],
                    cwd=repository,
                    log_prefix=output / f"batch_{architecture}_{batch_size}",
                    protocol=protocol,
                )
                payload = profile.get("payload") or {}
                reserved_mib = float(
                    payload.get("peak_cuda_memory_reserved_bytes", 0)
                ) / (1024**2)
                headroom = _conservative_headroom(
                    profile,
                    reserved_accounting_mib=reserved_mib,
                    minimum_headroom_fraction=float(
                        protocol["gpu"]["minimum_device_headroom_fraction"]
                    ),
                )
                elapsed = float(profile.get("elapsed_seconds", 0.0))
                primary_safety = (
                    payload.get("deterministic_replay", {})
                    .get("primary_run_safety", {})
                )
                finite = bool(
                    profile.get("status") == "completed"
                    and primary_safety
                    and all(primary_safety.values())
                )
                record = {
                    "phase": "batch",
                    "architecture": architecture,
                    "batch_size": int(batch_size),
                    "status": "completed" if finite else "failed",
                    "observation_class": (
                        "valid_observation"
                        if finite
                        else profile.get(
                            "observation_class", "infrastructure_invalid"
                        )
                    ),
                    "finite": finite,
                    "end_to_end_completed_samples_per_second": (
                        int(workload["train_samples"])
                        * int(workload["epochs"])
                        / elapsed
                        if elapsed > 0.0
                        else 0.0
                    ),
                    "training_loop_samples_per_second_auxiliary": float(
                        payload.get("samples_per_second", 0.0)
                    ),
                    "headroom": headroom,
                    "profile": profile,
                }
                architecture_records.append(record)
                result["batch_records"].append(record)
            selected = _select_best(
                architecture_records,
                throughput_field="end_to_end_completed_samples_per_second",
                resource_field="batch_size",
                expected_count=len(protocol["batch_candidates"][architecture]),
            )
            selected_batches[architecture] = int(selected["batch_size"])
        result["selected_batches"] = selected_batches

        selected_concurrency_records: dict[str, dict[str, Any]] = {}
        selected_concurrency: dict[str, int] = {}
        for architecture in ("fno", "cno"):
            architecture_records = []
            for concurrency in protocol["concurrency_candidates"]:
                profile = _run_profiled(
                    _candidate_command(
                        python=python,
                        architecture=architecture,
                        batch_size=selected_batches[architecture],
                        concurrency=int(concurrency),
                        protocol=protocol,
                        output=output,
                    ),
                    cwd=repository,
                    log_prefix=(
                        output / f"concurrency_{architecture}_{concurrency}"
                    ),
                    protocol=protocol,
                )
                record = _candidate_record(
                    profile,
                    architecture=architecture,
                    batch_size=selected_batches[architecture],
                    concurrency=int(concurrency),
                    protocol=protocol,
                )
                architecture_records.append(record)
                result["concurrency_records"].append(record)
            selected = _select_best(
                architecture_records,
                throughput_field="end_to_end_completed_samples_per_second",
                resource_field="parallel_libraries",
                expected_count=len(protocol["concurrency_candidates"]),
            )
            selected_concurrency[architecture] = int(
                selected["parallel_libraries"]
            )
            selected_concurrency_records[architecture] = selected
        result["selected_parallel_libraries"] = selected_concurrency

        replay_passes = []
        for architecture in ("fno", "cno"):
            primary = selected_concurrency_records[architecture]
            concurrency = selected_concurrency[architecture]
            replay_profile = _run_profiled(
                _candidate_command(
                    python=python,
                    architecture=architecture,
                    batch_size=selected_batches[architecture],
                    concurrency=concurrency,
                    protocol=protocol,
                    output=output,
                ),
                cwd=repository,
                log_prefix=output / f"selected_replay_{architecture}",
                protocol=protocol,
            )
            replay_record = _candidate_record(
                replay_profile,
                architecture=architecture,
                batch_size=selected_batches[architecture],
                concurrency=concurrency,
                protocol=protocol,
            )
            primary_fingerprint = _candidate_profile_fingerprint(
                primary["profile"]
            )
            replay_fingerprint = (
                _candidate_profile_fingerprint(replay_profile)
                if replay_record["status"] == "completed"
                else None
            )
            exact_match = bool(primary_fingerprint == replay_fingerprint)
            replay_passed = bool(
                replay_record["status"] == "completed"
                and replay_record["headroom"]["passed"]
                and exact_match
            )
            replay_passes.append(replay_passed)
            result["selected_setting_replays"].append(
                {
                    "architecture": architecture,
                    "batch_size": selected_batches[architecture],
                    "parallel_libraries": concurrency,
                    "primary_artifact_directory": primary["profile"][
                        "payload"
                    ]["artifact_directory"],
                    "replay_artifact_directory": replay_profile.get(
                        "payload", {}
                    ).get("artifact_directory"),
                    "exact_epoch_loss_and_state_hash_match": exact_match,
                    "replay_headroom": replay_record["headroom"],
                    "replay_profile": replay_profile,
                    "passed": replay_passed,
                }
            )
        result["all_selected_concurrency_replays_passed"] = all(replay_passes)
        result["complete_frozen_sweep"] = bool(
            len(result["batch_records"])
            == sum(
                len(protocol["batch_candidates"][architecture])
                for architecture in ("fno", "cno")
            )
            and len(result["concurrency_records"])
            == 2 * len(protocol["concurrency_candidates"])
            and all(
                row.get("observation_class") != "infrastructure_invalid"
                for row in result["batch_records"]
                + result["concurrency_records"]
            )
        )
        if not result["complete_frozen_sweep"]:
            raise RuntimeError("R092 frozen throughput sweep is incomplete")
        result["status"] = "completed"
        exit_code = 0
    except BaseException as error:
        result["status"] = "failed"
        result["failure"] = {
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        manifest = _finalize(
            output=output,
            result=result,
            repository=repository,
            source_paths=source_paths,
        )
        print(
            json.dumps(
                {
                    "artifact_directory": str(output.resolve()),
                    "manifest_sha256": _file_sha256(output / "manifest.json"),
                    "result_sha256": manifest["result_sha256"],
                    "status": result["status"],
                    "formal_gate_eligible": result["formal_gate_eligible"],
                    "selected_batches": result.get("selected_batches"),
                    "selected_parallel_libraries": result.get(
                        "selected_parallel_libraries"
                    ),
                },
                sort_keys=True,
            )
        )
    if exit_code != 0 or not result["formal_gate_eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
