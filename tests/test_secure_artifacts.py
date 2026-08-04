from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from opproprank.secure_artifacts import (
    publish_cache_bundle,
    quarantine_cache_entries,
    read_regular_file_bytes,
    reconcile_cache_quarantine,
    strict_json_loads,
    verify_cache_completion,
    verify_quarantine_manifest,
)


def test_strict_json_rejects_duplicate_keys_and_nonfinite_constants() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        strict_json_loads('{"value": 1, "value": 2}', name="test")
    with pytest.raises(ValueError, match="non-finite"):
        strict_json_loads('{"value": NaN}', name="test")


def test_regular_file_reader_rejects_symbolic_link(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_bytes(b"payload")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(RuntimeError, match="symlink"):
        read_regular_file_bytes(link, name="test")


def test_cache_bundle_completion_marker_binds_both_members(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache.npz"
    metadata = tmp_path / "cache.json"
    publish_cache_bundle(
        cache_path=cache,
        cache_bytes=b"npz-bytes",
        metadata_path=metadata,
        metadata={"schema": "test"},
        cache_key_sha256="a" * 64,
    )
    marker = verify_cache_completion(
        cache_path=cache,
        metadata_path=metadata,
        cache_key_sha256="a" * 64,
    )
    assert [record["path"] for record in marker["files"]] == [
        "cache.npz",
        "cache.json",
    ]
    metadata.write_text('{"schema":"tampered"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="file digest"):
        verify_cache_completion(
            cache_path=cache,
            metadata_path=metadata,
            cache_key_sha256="a" * 64,
        )


@pytest.mark.parametrize(
    ("failure_stage", "failure_index"),
    [
        ("after_transaction_directory_fsync", None),
        ("after_journal_published", None),
        ("after_member_rename", 0),
        ("after_member_fsync", 0),
        ("after_member_rename", 1),
        ("after_member_fsync", 1),
        ("before_manifest_publish", None),
        ("after_manifest_publish", None),
    ],
)
def test_quarantine_reconciles_every_interruption_boundary(
    tmp_path: Path,
    failure_stage: str,
    failure_index: int | None,
) -> None:
    cache_key = "b" * 64
    payloads = {
        tmp_path / "cache.npz": b"partial npz bytes",
        tmp_path / "cache.json": b"partial sidecar bytes",
    }
    for path, data in payloads.items():
        path.write_bytes(data)

    def inject(stage: str, index: int | None) -> None:
        if stage == failure_stage and index == failure_index:
            raise RuntimeError(f"injected crash at {stage}:{index}")

    with pytest.raises(RuntimeError, match="injected crash"):
        quarantine_cache_entries(
            cache_directory=tmp_path,
            cache_key_sha256=cache_key,
            entries=tuple(payloads),
            reason="failure_injection",
            failure_injector=inject,
        )
    reconcile_cache_quarantine(
        cache_directory=tmp_path,
        cache_key_sha256=cache_key,
    )
    if any(path.exists() for path in payloads):
        quarantine_cache_entries(
            cache_directory=tmp_path,
            cache_key_sha256=cache_key,
            entries=tuple(payloads),
            reason="failure_injection",
        )
    directories = tuple(
        path
        for path in (tmp_path / "quarantine").iterdir()
        if path.is_dir()
    )
    assert len(directories) == 1
    manifest = verify_quarantine_manifest(
        directories[0],
        expected_cache_key_sha256=cache_key,
    )
    assert manifest["reason"] == "failure_injection"
    assert len(manifest["files"]) == 2
    for record in manifest["files"]:
        original = tmp_path / record["original_path"]
        destination = directories[0] / record["quarantined_path"]
        expected = payloads[original]
        assert not original.exists()
        assert destination.read_bytes() == expected
        assert record["bytes"] == len(expected)
        assert record["sha256"] == hashlib.sha256(expected).hexdigest()

    # A later cache generation may reuse the original basenames. Completed
    # quarantine history must remain independently verifiable and idempotent.
    for path in payloads:
        path.write_bytes(b"new completed cache generation")
    assert reconcile_cache_quarantine(
        cache_directory=tmp_path,
        cache_key_sha256=cache_key,
    ) == ()
    verify_quarantine_manifest(
        directories[0],
        expected_cache_key_sha256=cache_key,
    )


def test_quarantine_reconcile_cleans_orphan_manifest_temporary(
    tmp_path: Path,
) -> None:
    cache_key = "c" * 64
    paths = (tmp_path / "cache.npz", tmp_path / "cache.json")
    for index, path in enumerate(paths):
        path.write_bytes(f"partial-{index}".encode())

    def inject(stage: str, index: int | None) -> None:
        if stage == "before_manifest_publish":
            raise RuntimeError("injected pre-manifest crash")

    with pytest.raises(RuntimeError, match="pre-manifest"):
        quarantine_cache_entries(
            cache_directory=tmp_path,
            cache_key_sha256=cache_key,
            entries=paths,
            reason="orphan_manifest_temporary",
            failure_injector=inject,
        )
    directory = next((tmp_path / "quarantine").iterdir())
    temporary = directory / ".quarantine_manifest.json.deadbeef.tmp"
    temporary.write_bytes(b"fsynced but unpublished manifest temporary")
    reconciled = reconcile_cache_quarantine(
        cache_directory=tmp_path,
        cache_key_sha256=cache_key,
    )
    assert len(reconciled) == 1
    assert not temporary.exists()
    verify_quarantine_manifest(
        directory,
        expected_cache_key_sha256=cache_key,
    )


@pytest.mark.parametrize(
    "mutation",
    ["append_whitespace", "reformat_json", "add_uncommitted_field"],
)
def test_completed_quarantine_manifest_rejects_any_byte_or_field_tampering(
    tmp_path: Path,
    mutation: str,
) -> None:
    cache_key = "d" * 64
    paths = (tmp_path / "cache.npz", tmp_path / "cache.json")
    for index, path in enumerate(paths):
        path.write_bytes(f"partial-{index}".encode())
    quarantine_cache_entries(
        cache_directory=tmp_path,
        cache_key_sha256=cache_key,
        entries=paths,
        reason="manifest_tamper_test",
    )
    directory = next((tmp_path / "quarantine").iterdir())
    manifest_path = directory / "quarantine_manifest.json"
    original = manifest_path.read_bytes()
    if mutation == "append_whitespace":
        changed = original + b" "
    else:
        value = json.loads(original)
        if mutation == "add_uncommitted_field":
            value["completed_utc"] = "2099-01-01T00:00:00+00:00"
        changed = json.dumps(value, sort_keys=True).encode()
    manifest_path.write_bytes(changed)
    with pytest.raises(
        RuntimeError,
        match="keys mismatch|byte-canonical",
    ):
        reconcile_cache_quarantine(
            cache_directory=tmp_path,
            cache_key_sha256=cache_key,
        )
