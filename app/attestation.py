"""Read-only evidence helpers for a model snapshot and its loaded objects.

This module deliberately never imports model frameworks or touches CUDA.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

SCHEMA_VERSION = 1


def _mount_evidence(path: Path) -> dict:
    """Return the kernel mount identity and read-only flag for ``path``."""
    resolved = path.resolve(strict=True)
    candidates = []
    with open("/proc/self/mountinfo", "r", encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\n").split(" ")
            if len(fields) < 7:
                continue
            mountpoint = fields[4]
            for encoded, decoded in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
                mountpoint = mountpoint.replace(encoded, decoded)
            try:
                if os.path.commonpath((str(resolved), mountpoint)) == mountpoint:
                    candidates.append((len(mountpoint), fields[0], fields[5].split(","), mountpoint))
            except ValueError:
                continue
    if not candidates:
        raise RuntimeError("snapshot_mount_not_found")
    _, mount_id, options, _mountpoint = max(candidates)
    return {"mount_id": mount_id, "read_only": "ro" in options}


def snapshot_manifest(root: str | Path) -> dict:
    """Hash every regular file below root and detect observed tree mutation."""
    supplied = Path(root)
    if supplied.is_symlink():
        raise RuntimeError("snapshot_root_is_symlink")
    root_path = supplied.resolve(strict=True)
    if not root_path.is_dir():
        raise RuntimeError("snapshot_root_is_not_directory")
    files = []
    directory_state = {}
    tree_state = []
    def raise_walk_error(error):
        raise error

    for current, dirs, names in os.walk(root_path, topdown=True, onerror=raise_walk_error, followlinks=False):
        current_path = Path(current)
        current_stat = current_path.stat(follow_symlinks=False)
        directory_rel = current_path.relative_to(root_path).as_posix() or "."
        directory_state[directory_rel] = (
            current_stat.st_dev, current_stat.st_ino, current_stat.st_mtime_ns, current_stat.st_ctime_ns
        )
        tree_state.append(["dir", directory_rel, current_stat.st_dev, current_stat.st_ino, current_stat.st_mtime_ns, current_stat.st_ctime_ns])
        dirs.sort()
        names.sort()
        for name in dirs:
            item = current_path / name
            if item.is_symlink():
                raise RuntimeError("snapshot_contains_symlink")
        for name in names:
            item = current_path / name
            before = item.stat(follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode):
                raise RuntimeError("snapshot_contains_non_regular_file")
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
            after = item.stat(follow_symlinks=False)
            before_tuple = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            after_tuple = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            if before_tuple != after_tuple:
                raise RuntimeError("snapshot_file_changed_while_hashing")
            files.append({
                "relative_path": item.relative_to(root_path).as_posix(),
                "size_bytes": before.st_size,
                "sha256": digest.hexdigest(),
            })
            tree_state.append(["file", item.relative_to(root_path).as_posix(), before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns])
    for rel, original in directory_state.items():
        item = root_path if rel == "." else root_path / rel
        now = item.stat(follow_symlinks=False)
        if original != (now.st_dev, now.st_ino, now.st_mtime_ns, now.st_ctime_ns):
            raise RuntimeError("snapshot_directory_changed_while_hashing")
    manifest_json = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    state_json = json.dumps(sorted(tree_state), ensure_ascii=False, separators=(",", ":"))
    return {
        "file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "manifest_sha256": hashlib.sha256(manifest_json.encode("utf-8")).hexdigest(),
        "tree_state_sha256": hashlib.sha256(state_json.encode("utf-8")).hexdigest(),
        "files": files,
    }


def snapshot_tree_state(root: str | Path) -> str:
    """Check snapshot path/inode/size/time metadata without rereading weights."""
    supplied = Path(root)
    if supplied.is_symlink():
        raise RuntimeError("snapshot_root_is_symlink")
    root_path = supplied.resolve(strict=True)
    root_info = root_path.stat(follow_symlinks=False)
    records = []
    records.append(["dir", ".", root_info.st_dev, root_info.st_ino, root_info.st_mtime_ns, root_info.st_ctime_ns])
    def raise_walk_error(error):
        raise error
    for current, dirs, names in os.walk(root_path, topdown=True, onerror=raise_walk_error, followlinks=False):
        current_path = Path(current)
        for name in sorted(dirs):
            item = current_path / name
            info = item.stat(follow_symlinks=False)
            if item.is_symlink() or not stat.S_ISDIR(info.st_mode):
                raise RuntimeError("snapshot_contains_non_directory")
            records.append(["dir", item.relative_to(root_path).as_posix(), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns])
        for name in sorted(names):
            item = current_path / name
            info = item.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError("snapshot_contains_non_regular_file")
            records.append(["file", item.relative_to(root_path).as_posix(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns])
    encoded = json.dumps(sorted(records), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_first(obj, sources):
    for owner_name, owner, attr_name in sources:
        try:
            value = owner.get(attr_name) if isinstance(owner, dict) else getattr(owner, attr_name)
        except Exception:
            continue
        if isinstance(value, (str, Path)) and str(value):
            return str(value), f"{owner_name}.{attr_name}"
    return None, None


def object_readback(obj, snapshot_root: str | Path) -> dict:
    """Read identity hints from an already-loaded object without mutating it."""
    root = Path(snapshot_root).resolve(strict=True)
    config = getattr(obj, "config", None)
    init_kwargs = getattr(obj, "init_kwargs", None)
    source, source_field = _read_first(obj, [
        ("object", obj, "name_or_path"), ("object", obj, "_name_or_path"),
        ("config", config, "_name_or_path"), ("config", config, "name_or_path"),
        ("init_kwargs", init_kwargs, "name_or_path"),
    ])
    revision, revision_field = _read_first(obj, [
        ("object", obj, "_commit_hash"), ("config", config, "_commit_hash"),
        ("config", config, "commit_hash"), ("init_kwargs", init_kwargs, "_commit_hash"),
    ])
    source_path = Path(source).resolve() if source else None
    source_matches = bool(source_path and (source_path == root or root in source_path.parents))
    return {
        "class": f"{type(obj).__module__}.{type(obj).__qualname__}",
        "source_readback_field": source_field,
        "source_matches_snapshot": source_matches,
        "source_model_id": root.name if source_path == root else None,
        "revision_readback_field": revision_field,
        "revision_readback": revision,
    }


def make_attestation(*, engine: str, model_id: str, revision: str, backend: str,
                     snapshot_root: str | Path, manifest_before: dict | None,
                     manifest_after: dict | None, mount_before: dict | None,
                     mount_after: dict | None, objects: dict, worker_pid: int,
                     worker_instance_id: str, loaded_at: float,
                     extra_failures: list | tuple = (), state_after: str | None = None,
                     load_started_at: float | None = None) -> dict:
    """Create a fail-closed loaded-object/snapshot attestation record."""
    failures = list(extra_failures)
    root_name = Path(snapshot_root).name
    if root_name != model_id:
        failures.append("configured_model_id_does_not_match_snapshot_directory")
    if not manifest_before:
        failures.append("complete_snapshot_manifest_unavailable")
    elif manifest_after and manifest_before["manifest_sha256"] != manifest_after["manifest_sha256"]:
        failures.append("snapshot_manifest_changed_during_load")
    elif not manifest_after and (not state_after or manifest_before.get("tree_state_sha256") != state_after):
        failures.append("snapshot_tree_state_changed_or_unavailable_during_load")
    if not mount_before or not mount_after or mount_before.get("mount_id") != mount_after.get("mount_id"):
        failures.append("snapshot_mount_identity_unstable_or_unknown")
    if not mount_before or not mount_after or not mount_before.get("read_only") or not mount_after.get("read_only"):
        failures.append("snapshot_not_proven_read_only_during_load")
    if not objects:
        failures.append("loaded_object_readback_unavailable")
    for name, evidence in objects.items():
        if not evidence.get("source_matches_snapshot"):
            failures.append(f"{name}_source_not_read_back_from_snapshot")
        if evidence.get("source_model_id") != model_id:
            failures.append(f"{name}_model_id_not_read_back")
        if evidence.get("revision_readback") != revision:
            failures.append(f"{name}_revision_not_read_back_or_mismatched")
    classes = [item.get("class", "").lower() for item in objects.values()]
    if engine == "hidream":
        class_evidence = any("qwen3vlforconditionalgeneration" in item for item in classes)
    elif backend == "diffusers":
        class_evidence = any("kandinsky6ti2vapipeline" in item for item in classes)
    else:
        class_evidence = any("kandinsky" in item and "pipeline" in item for item in classes)
    if not class_evidence:
        failures.append("loaded_object_class_does_not_identify_engine_and_backend")
    snapshot = manifest_after or manifest_before
    unchanged = bool(manifest_before and (
        manifest_before.get("manifest_sha256") == manifest_after.get("manifest_sha256")
        if manifest_after else state_after and manifest_before.get("tree_state_sha256") == state_after
    ))
    return {
        "schema_version": SCHEMA_VERSION,
        "state": "verified" if not failures else "unverified",
        "identity": {"engine": engine, "model_id": model_id, "revision": revision, "backend": backend},
        "identity_evidence": {
            "engine_and_backend": "loaded_object_class_and_worker_loader_slot",
            "model_id": "loaded_object_source_path_basename",
            "revision": "loaded_object_commit_metadata",
            "snapshot": "complete_sha256_manifest_and_read_only_mount_identity",
        },
        "worker": {"pid": worker_pid, "instance_id": worker_instance_id},
        "load_started_at": load_started_at,
        "loaded_at": loaded_at,
        "objects": objects,
        "snapshot": {
            **(snapshot or {"file_count": 0, "total_size_bytes": 0, "manifest_sha256": None, "files": []}),
            "tree_metadata_unchanged_during_load": unchanged,
            "read_only_mount": bool(mount_before and mount_after and mount_before.get("read_only") and mount_after.get("read_only")),
            "mount_identity_stable": bool(mount_before and mount_after and mount_before.get("mount_id") == mount_after.get("mount_id")),
        },
        "failure_reasons": failures,
    }


def unloaded_attestation(worker_pid: int, worker_instance_id: str, timestamp: float) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "state": "unloaded",
        "worker": {"pid": worker_pid, "instance_id": worker_instance_id},
        "unloaded_at": timestamp,
        "failure_reasons": [],
    }
