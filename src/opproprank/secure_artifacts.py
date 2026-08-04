"""Small fail-closed primitives for immutable research artifacts.

The helpers in this module deliberately avoid importing NumPy or PyTorch so
they can be used by data-generation code without introducing import cycles.
They reject symbolic links, publish files without overwriting, fsync both file
and directory contents, and use advisory file locks to serialize cache
producers.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
from time import time_ns
from typing import Any, Callable, Iterator, Mapping


CACHE_COMPLETION_SCHEMA = "opproprank-cache-completion-v1"
CACHE_QUARANTINE_JOURNAL_SCHEMA = (
    "opproprank-cache-quarantine-journal-v1"
)
CACHE_QUARANTINE_SCHEMA = "opproprank-cache-quarantine-v3"
QUARANTINE_JOURNAL_NAME = "quarantine_journal.json"
QUARANTINE_MANIFEST_NAME = "quarantine_manifest.json"


def path_lexists(path: Path) -> bool:
    """Return whether a directory entry exists without following links."""

    return os.path.lexists(os.fspath(path))


def reject_symlink_components(path: Path) -> None:
    """Reject ``..`` and every extant symbolic-link path component."""

    if ".." in path.parts:
        raise ValueError(f"parent-directory references are forbidden: {path}")
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise RuntimeError(
                f"symlink path component is forbidden: {component}"
            )


def ensure_real_directory(path: Path, *, create: bool) -> Path:
    """Resolve a real directory after checking it without following links."""

    reject_symlink_components(path)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    reject_symlink_components(path)
    return path.resolve(strict=True)


def read_regular_file_bytes(path: Path, *, name: str) -> bytes:
    """Read a regular file through ``O_NOFOLLOW`` and a stable descriptor."""

    reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise RuntimeError(f"{name} cannot be opened safely: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"{name} must be a regular file: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        after = os.fstat(descriptor)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, key) != getattr(after, key) for key in stable_fields):
            raise RuntimeError(f"{name} changed during read: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def file_sha256_safe(path: Path, *, name: str = "file") -> str:
    return hashlib.sha256(read_regular_file_bytes(path, name=name)).hexdigest()


def _json_pairs_no_duplicates(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def strict_json_loads(data: str | bytes, *, name: str) -> Any:
    """Decode strict JSON (no duplicate keys or non-finite constants)."""

    try:
        return json.loads(
            data,
            object_pairs_hook=_json_pairs_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{name} is not strict JSON: {error}") from error


def read_json_mapping(path: Path, *, name: str) -> tuple[dict[str, Any], str]:
    data = read_regular_file_bytes(path, name=name)
    value = strict_json_loads(data, name=name)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return value, hashlib.sha256(data).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _published_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Return the single accepted on-disk encoding for JSON artifacts."""

    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def publish_new_bytes(path: Path, data: bytes) -> None:
    """Atomically publish a new immutable file without following links."""

    parent = ensure_real_directory(path.parent, create=True)
    if Path(path.name).name != path.name or path.name in {"", ".", ".."}:
        raise ValueError(f"invalid published filename: {path.name!r}")
    destination = parent / path.name
    if path_lexists(destination):
        raise FileExistsError(destination)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        directory_flags |= os.O_NOFOLLOW
    directory_descriptor = os.open(parent, directory_flags)
    temporary_name = f".{path.name}.{secrets.token_hex(16)}.tmp"
    temporary_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        temporary_flags |= os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        opened = os.fstat(directory_descriptor)
        current = os.stat(parent, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise RuntimeError("publication directory changed during validation")
        descriptor = os.open(
            temporary_name,
            temporary_flags,
            0o600,
            dir_fd=directory_descriptor,
        )
        stream = os.fdopen(descriptor, "wb")
        descriptor = None
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(
            temporary_name,
            path.name,
            src_dir_fd=directory_descriptor,
            dst_dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
        os.fsync(directory_descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary_name, dir_fd=directory_descriptor)
        except FileNotFoundError:
            pass
        os.close(directory_descriptor)


def exclusive_json_write(path: Path, value: Mapping[str, Any]) -> None:
    publish_new_bytes(path, _published_json_bytes(value))


@contextmanager
def cache_lock(lock_path: Path) -> Iterator[None]:
    """Hold an interprocess advisory lock for one cache identity."""

    parent = ensure_real_directory(lock_path.parent, create=True)
    if Path(lock_path.name).name != lock_path.name:
        raise ValueError("cache lock must be a basename")
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(parent / lock_path.name, flags, 0o600)
    except OSError as error:
        raise RuntimeError(f"cache lock cannot be opened safely: {lock_path}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"cache lock must be a regular file: {lock_path}")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def cache_completion_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".complete.json")


def cache_file_record(path: Path) -> dict[str, Any]:
    data = read_regular_file_bytes(path, name="cache payload")
    return {
        "path": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def publish_cache_bundle(
    *,
    cache_path: Path,
    cache_bytes: bytes,
    metadata_path: Path,
    metadata: Mapping[str, Any],
    cache_key_sha256: str,
) -> Path:
    """Publish cache and sidecar, then an authenticated completion marker."""

    marker_path = cache_completion_path(cache_path)
    for path in (cache_path, metadata_path, marker_path):
        if path_lexists(path):
            raise FileExistsError(path)
    metadata_bytes = (
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    publish_new_bytes(cache_path, cache_bytes)
    publish_new_bytes(metadata_path, metadata_bytes)
    publish_cache_completion_marker(
        cache_path=cache_path,
        metadata_path=metadata_path,
        cache_key_sha256=cache_key_sha256,
        publication_mode="new_bundle",
    )
    return marker_path


def publish_cache_completion_marker(
    *,
    cache_path: Path,
    metadata_path: Path,
    cache_key_sha256: str,
    publication_mode: str,
) -> Path:
    """Publish the last transaction member after validating both data files."""

    if publication_mode not in {"new_bundle", "validated_pair_recovery"}:
        raise ValueError("unsupported cache completion publication mode")
    marker_path = cache_completion_path(cache_path)
    if path_lexists(marker_path):
        raise FileExistsError(marker_path)
    marker = {
        "schema": CACHE_COMPLETION_SCHEMA,
        "cache_key_sha256": cache_key_sha256,
        "files": [
            cache_file_record(cache_path),
            cache_file_record(metadata_path),
        ],
        "publication_mode": publication_mode,
        "publication_rule": "completion marker published last",
    }
    exclusive_json_write(marker_path, marker)
    return marker_path


def verify_cache_completion(
    *,
    cache_path: Path,
    metadata_path: Path,
    cache_key_sha256: str,
) -> dict[str, Any]:
    """Verify the marker and both immutable cache members."""

    marker_path = cache_completion_path(cache_path)
    marker, _ = read_json_mapping(marker_path, name="cache completion marker")
    if set(marker) != {
        "schema",
        "cache_key_sha256",
        "files",
        "publication_mode",
        "publication_rule",
    }:
        raise RuntimeError("cache completion marker keys mismatch")
    if (
        marker["schema"] != CACHE_COMPLETION_SCHEMA
        or marker["cache_key_sha256"] != cache_key_sha256
        or marker["publication_mode"]
        not in {"new_bundle", "validated_pair_recovery"}
        or marker["publication_rule"] != "completion marker published last"
    ):
        raise RuntimeError("cache completion marker identity mismatch")
    observed = [cache_file_record(cache_path), cache_file_record(metadata_path)]
    if marker["files"] != observed:
        raise RuntimeError("cache completion marker file digest mismatch")
    return marker


def orphan_cache_temporaries(
    *,
    cache_path: Path,
    metadata_path: Path,
) -> tuple[Path, ...]:
    """Return unique publication temporaries left by process termination."""

    parent = ensure_real_directory(cache_path.parent, create=False)
    names = (cache_path.name, metadata_path.name, cache_completion_path(cache_path).name)
    values: list[Path] = []
    for name in names:
        values.extend(sorted(parent.glob(f".{name}.*.tmp")))
    return tuple(dict.fromkeys(values))


def _validate_quarantine_journal(
    journal_path: Path,
    *,
    expected_cache_key_sha256: str,
) -> tuple[dict[str, Any], str]:
    journal, journal_sha256 = read_json_mapping(
        journal_path,
        name="cache quarantine journal",
    )
    if set(journal) != {
        "schema",
        "cache_key_sha256",
        "reason",
        "created_utc",
        "files",
        "publication_rule",
    }:
        raise RuntimeError("cache quarantine journal keys mismatch")
    if (
        journal["schema"] != CACHE_QUARANTINE_JOURNAL_SCHEMA
        or journal["cache_key_sha256"] != expected_cache_key_sha256
        or not isinstance(journal["reason"], str)
        or not journal["reason"]
        or not isinstance(journal["created_utc"], str)
        or not journal["created_utc"]
        or journal["publication_rule"]
        != "journal published before the first cache-member move"
    ):
        raise RuntimeError("cache quarantine journal identity mismatch")
    files = journal["files"]
    if not isinstance(files, list) or not files:
        raise RuntimeError("cache quarantine journal files are invalid")
    originals: set[str] = set()
    destinations: set[str] = set()
    for record in files:
        if not isinstance(record, dict) or set(record) != {
            "original_path",
            "quarantined_path",
            "bytes",
            "sha256",
        }:
            raise RuntimeError("cache quarantine journal file record mismatch")
        original = record["original_path"]
        destination = record["quarantined_path"]
        if (
            not isinstance(original, str)
            or Path(original).name != original
            or original in {"", ".", ".."}
            or not isinstance(destination, str)
            or Path(destination).name != destination
            or destination in {"", ".", ".."}
            or original in originals
            or destination in destinations
            or type(record["bytes"]) is not int
            or record["bytes"] < 0
            or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in record["sha256"]
            )
        ):
            raise RuntimeError("cache quarantine journal file identity mismatch")
        originals.add(original)
        destinations.add(destination)
    return journal, journal_sha256


def _quarantine_temporary_paths(
    quarantine_directory: Path,
) -> tuple[Path, ...]:
    values: list[Path] = []
    for name in (QUARANTINE_JOURNAL_NAME, QUARANTINE_MANIFEST_NAME):
        values.extend(
            sorted(quarantine_directory.glob(f".{name}.*.tmp"))
        )
    return tuple(dict.fromkeys(values))


def _remove_quarantine_temporaries(
    quarantine_directory: Path,
) -> None:
    temporaries = _quarantine_temporary_paths(quarantine_directory)
    if not temporaries:
        return
    descriptor = os.open(
        quarantine_directory,
        os.O_RDONLY | os.O_DIRECTORY,
    )
    try:
        for path in temporaries:
            reject_symlink_components(path)
            if not stat.S_ISREG(path.lstat().st_mode):
                raise RuntimeError(
                    f"quarantine temporary is not regular: {path}"
                )
            os.unlink(path.name, dir_fd=descriptor)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _assert_quarantine_directory_members(
    quarantine_directory: Path,
    *,
    journal: Mapping[str, Any],
    allow_manifest: bool,
) -> None:
    allowed = {
        QUARANTINE_JOURNAL_NAME,
        *(
            record["quarantined_path"]
            for record in journal["files"]
        ),
    }
    if allow_manifest:
        allowed.add(QUARANTINE_MANIFEST_NAME)
    allowed.update(path.name for path in _quarantine_temporary_paths(
        quarantine_directory
    ))
    observed = {path.name for path in quarantine_directory.iterdir()}
    unexpected = observed - allowed
    if unexpected:
        raise RuntimeError(
            "unexpected cache quarantine transaction members: "
            f"{sorted(unexpected)}"
        )


def _move_quarantine_members(
    *,
    root: Path,
    quarantine_directory: Path,
    journal: Mapping[str, Any],
    failure_injector: Callable[[str, int | None], None] | None = None,
) -> None:
    root_descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    quarantine_descriptor = os.open(
        quarantine_directory,
        os.O_RDONLY | os.O_DIRECTORY,
    )
    try:
        for index, record in enumerate(journal["files"]):
            source = root / record["original_path"]
            destination = (
                quarantine_directory / record["quarantined_path"]
            )
            source_exists = path_lexists(source)
            destination_exists = path_lexists(destination)
            if source_exists == destination_exists:
                raise RuntimeError(
                    "cache quarantine member must exist in exactly one "
                    "transaction location"
                )
            if source_exists:
                observed = cache_file_record(source)
                if (
                    observed["bytes"] != record["bytes"]
                    or observed["sha256"] != record["sha256"]
                ):
                    raise RuntimeError(
                        "cache quarantine source digest mismatch"
                    )
                os.rename(
                    source.name,
                    destination.name,
                    src_dir_fd=root_descriptor,
                    dst_dir_fd=quarantine_descriptor,
                )
                if failure_injector is not None:
                    failure_injector("after_member_rename", index)
                os.fsync(root_descriptor)
                os.fsync(quarantine_descriptor)
                if failure_injector is not None:
                    failure_injector("after_member_fsync", index)
            observed = cache_file_record(destination)
            if (
                observed["bytes"] != record["bytes"]
                or observed["sha256"] != record["sha256"]
            ):
                raise RuntimeError(
                    "cache quarantine destination digest mismatch"
                )
    finally:
        os.close(quarantine_descriptor)
        os.close(root_descriptor)


def verify_quarantine_manifest(
    quarantine_directory: Path,
    *,
    expected_cache_key_sha256: str,
) -> dict[str, Any]:
    """Verify a journal-bound, completion-marker-last quarantine record."""

    directory = ensure_real_directory(quarantine_directory, create=False)
    journal_path = directory / QUARANTINE_JOURNAL_NAME
    manifest_path = directory / QUARANTINE_MANIFEST_NAME
    journal, journal_sha256 = _validate_quarantine_journal(
        journal_path,
        expected_cache_key_sha256=expected_cache_key_sha256,
    )
    manifest_bytes = read_regular_file_bytes(
        manifest_path,
        name="cache quarantine manifest",
    )
    manifest = strict_json_loads(
        manifest_bytes,
        name="cache quarantine manifest",
    )
    if not isinstance(manifest, dict):
        raise RuntimeError("cache quarantine manifest must be a JSON object")
    expected_manifest = {
        "schema": CACHE_QUARANTINE_SCHEMA,
        "cache_key_sha256": expected_cache_key_sha256,
        "reason": journal["reason"],
        "journal": cache_file_record(journal_path),
        "files": journal["files"],
        "publication_rule": (
            "manifest published after all journaled members were fsynced"
        ),
    }
    if set(manifest) != {
        "schema",
        "cache_key_sha256",
        "reason",
        "journal",
        "files",
        "publication_rule",
    }:
        raise RuntimeError("cache quarantine manifest keys mismatch")
    if manifest != expected_manifest:
        raise RuntimeError("cache quarantine manifest identity mismatch")
    if manifest["journal"]["sha256"] != journal_sha256:
        raise RuntimeError("cache quarantine manifest journal digest mismatch")
    if manifest_bytes != _published_json_bytes(expected_manifest):
        raise RuntimeError(
            "cache quarantine manifest is not byte-canonical"
        )
    _assert_quarantine_directory_members(
        directory,
        journal=journal,
        allow_manifest=True,
    )
    for record in journal["files"]:
        destination = directory / record["quarantined_path"]
        observed = cache_file_record(destination)
        if (
            observed["bytes"] != record["bytes"]
            or observed["sha256"] != record["sha256"]
        ):
            raise RuntimeError(
                "completed quarantine member digest mismatch"
            )
    return manifest


def _finalize_quarantine_transaction(
    *,
    quarantine_directory: Path,
    expected_cache_key_sha256: str,
    failure_injector: Callable[[str, int | None], None] | None = None,
) -> dict[str, Any]:
    journal_path = quarantine_directory / QUARANTINE_JOURNAL_NAME
    manifest_path = quarantine_directory / QUARANTINE_MANIFEST_NAME
    journal, _ = _validate_quarantine_journal(
        journal_path,
        expected_cache_key_sha256=expected_cache_key_sha256,
    )
    _remove_quarantine_temporaries(quarantine_directory)
    _assert_quarantine_directory_members(
        quarantine_directory,
        journal=journal,
        allow_manifest=True,
    )
    if path_lexists(manifest_path):
        verify_quarantine_manifest(
            quarantine_directory,
            expected_cache_key_sha256=expected_cache_key_sha256,
        )
    else:
        if failure_injector is not None:
            failure_injector("before_manifest_publish", None)
        manifest = {
            "schema": CACHE_QUARANTINE_SCHEMA,
            "cache_key_sha256": expected_cache_key_sha256,
            "reason": journal["reason"],
            "journal": cache_file_record(journal_path),
            "files": journal["files"],
            "publication_rule": (
                "manifest published after all journaled members were fsynced"
            ),
        }
        exclusive_json_write(manifest_path, manifest)
        if failure_injector is not None:
            failure_injector("after_manifest_publish", None)
        verify_quarantine_manifest(
            quarantine_directory,
            expected_cache_key_sha256=expected_cache_key_sha256,
        )
    return {
        "directory": str(quarantine_directory),
        "journal_path": str(journal_path),
        "journal_sha256": file_sha256_safe(
            journal_path,
            name="cache quarantine journal",
        ),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256_safe(
            manifest_path,
            name="cache quarantine manifest",
        ),
        "reason": journal["reason"],
        "file_count": len(journal["files"]),
    }


def reconcile_cache_quarantine(
    *,
    cache_directory: Path,
    cache_key_sha256: str,
) -> tuple[dict[str, Any], ...]:
    """Finish journaled quarantine moves after process interruption."""

    root = ensure_real_directory(cache_directory, create=False)
    quarantine_root_path = root / "quarantine"
    if not path_lexists(quarantine_root_path):
        return ()
    quarantine_root = ensure_real_directory(
        quarantine_root_path,
        create=False,
    )
    reconciled: list[dict[str, Any]] = []
    prefix = f"{cache_key_sha256}_"
    for directory in sorted(quarantine_root.iterdir()):
        reject_symlink_components(directory)
        if not directory.name.startswith(prefix):
            continue
        if not directory.is_dir():
            raise RuntimeError(
                f"cache quarantine transaction is not a directory: {directory}"
            )
        journal_path = directory / QUARANTINE_JOURNAL_NAME
        manifest_path = directory / QUARANTINE_MANIFEST_NAME
        if not path_lexists(journal_path):
            members = tuple(directory.iterdir())
            unexpected = tuple(
                path
                for path in members
                if path not in _quarantine_temporary_paths(directory)
            )
            if unexpected:
                raise RuntimeError(
                    "cache quarantine directory has bytes but no durable journal"
                )
            _remove_quarantine_temporaries(directory)
            directory.rmdir()
            descriptor = os.open(
                quarantine_root,
                os.O_RDONLY | os.O_DIRECTORY,
            )
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            continue
        journal, _ = _validate_quarantine_journal(
            journal_path,
            expected_cache_key_sha256=cache_key_sha256,
        )
        _assert_quarantine_directory_members(
            directory,
            journal=journal,
            allow_manifest=True,
        )
        manifest_preexisted = path_lexists(manifest_path)
        if not manifest_preexisted:
            _move_quarantine_members(
                root=root,
                quarantine_directory=directory,
                journal=journal,
            )
        record = _finalize_quarantine_transaction(
            quarantine_directory=directory,
            expected_cache_key_sha256=cache_key_sha256,
        )
        if not manifest_preexisted:
            reconciled.append(record)
    return tuple(reconciled)


def quarantine_cache_entries(
    *,
    cache_directory: Path,
    cache_key_sha256: str,
    entries: tuple[Path, ...],
    reason: str,
    failure_injector: Callable[[str, int | None], None] | None = None,
) -> dict[str, Any] | None:
    """Journal, move, fsync, and authenticate incomplete cache members."""

    startup_reconciliations = reconcile_cache_quarantine(
        cache_directory=cache_directory,
        cache_key_sha256=cache_key_sha256,
    )
    existing = tuple(path for path in entries if path_lexists(path))
    if not existing:
        return None
    root = ensure_real_directory(cache_directory, create=False)
    for path in existing:
        reject_symlink_components(path)
        if path.parent.resolve(strict=True) != root:
            raise RuntimeError("partial cache entry escapes cache directory")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"partial cache entry is not regular: {path}")
    quarantine_root = ensure_real_directory(root / "quarantine", create=True)
    quarantine_directory = quarantine_root / (
        f"{cache_key_sha256}_{time_ns()}_{secrets.token_hex(8)}"
    )
    quarantine_directory.mkdir(mode=0o700, exist_ok=False)
    quarantine_root_descriptor = os.open(
        quarantine_root,
        os.O_RDONLY | os.O_DIRECTORY,
    )
    try:
        os.fsync(quarantine_root_descriptor)
    finally:
        os.close(quarantine_root_descriptor)
    if failure_injector is not None:
        failure_injector("after_transaction_directory_fsync", None)
    planned: list[dict[str, Any]] = []
    for index, source in enumerate(existing):
        record = cache_file_record(source)
        planned.append(
            {
                "original_path": source.name,
                "quarantined_path": f"{index:03d}_{source.name}",
                "bytes": record["bytes"],
                "sha256": record["sha256"],
            }
        )
    journal = {
        "schema": CACHE_QUARANTINE_JOURNAL_SCHEMA,
        "cache_key_sha256": cache_key_sha256,
        "reason": reason,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": planned,
        "publication_rule": (
            "journal published before the first cache-member move"
        ),
    }
    exclusive_json_write(
        quarantine_directory / QUARANTINE_JOURNAL_NAME,
        journal,
    )
    if failure_injector is not None:
        failure_injector("after_journal_published", None)
    _move_quarantine_members(
        root=root,
        quarantine_directory=quarantine_directory,
        journal=journal,
        failure_injector=failure_injector,
    )
    record = _finalize_quarantine_transaction(
        quarantine_directory=quarantine_directory,
        expected_cache_key_sha256=cache_key_sha256,
        failure_injector=failure_injector,
    )
    if startup_reconciliations:
        record["startup_reconciliations"] = list(startup_reconciliations)
    return record


def source_snapshot(
    paths: tuple[Path, ...],
    *,
    repository_root: Path,
) -> dict[str, Any]:
    """Capture content and inode metadata for a fixed source set."""

    root = ensure_real_directory(repository_root, create=False)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = raw_path.absolute()
        reject_symlink_components(path)
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as error:
            raise RuntimeError(f"source path escapes repository: {path}") from error
        if relative in seen:
            raise RuntimeError(f"duplicate source path: {relative}")
        seen.add(relative)
        data = read_regular_file_bytes(path, name=f"source {relative}")
        info = path.stat(follow_symlinks=False)
        records.append(
            {
                "path": relative,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "device": info.st_dev,
                "inode": info.st_ino,
                "mtime_ns": info.st_mtime_ns,
                "ctime_ns": info.st_ctime_ns,
            }
        )
    records.sort(key=lambda item: item["path"])
    return {
        "files": records,
        "aggregate_sha256": hashlib.sha256(
            canonical_json_bytes(records)
        ).hexdigest(),
    }


__all__ = [
    "CACHE_COMPLETION_SCHEMA",
    "CACHE_QUARANTINE_JOURNAL_SCHEMA",
    "CACHE_QUARANTINE_SCHEMA",
    "cache_completion_path",
    "cache_lock",
    "canonical_json_bytes",
    "ensure_real_directory",
    "exclusive_json_write",
    "file_sha256_safe",
    "path_lexists",
    "orphan_cache_temporaries",
    "publish_cache_bundle",
    "publish_cache_completion_marker",
    "publish_new_bytes",
    "read_json_mapping",
    "read_regular_file_bytes",
    "reject_symlink_components",
    "quarantine_cache_entries",
    "reconcile_cache_quarantine",
    "source_snapshot",
    "strict_json_loads",
    "verify_cache_completion",
    "verify_quarantine_manifest",
]
