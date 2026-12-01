"""Immutable embedding-cache manifests binding both bytes and scientific inputs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import config_digest, file_sha256

CACHE_SCHEMA = "typiclust-embedding-cache-v1"


def embedding_cache_inputs(
    *,
    representation: dict[str, Any],
    split: str,
    dataloader_seed: int,
    dataset_manifest: dict[str, Any],
    representation_support_files: list[dict[str, Any]],
    code_revision: str,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Describe the frozen inputs required for a reusable embedding matrix."""
    return {
        "representation": representation,
        "representation_support_files": representation_support_files,
        "split": split,
        "dataloader_seed": dataloader_seed,
        "dataset_manifest_sha256": config_digest(dataset_manifest),
        "code_revision": code_revision,
        "runtime": runtime,
    }


def attest_representation_support_files(
    representation: dict[str, Any], *, repository_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Hash non-weight files read by the representation loader."""
    root = (repository_root or Path.cwd()).resolve()
    checkpoint = Path(representation["checkpoint_path"])
    checkpoint = checkpoint if checkpoint.is_absolute() else root / checkpoint
    if representation["backend"] == "simclr":
        paths = [checkpoint.with_suffix(f"{checkpoint.suffix}.manifest.json")]
    elif representation["backend"] == "dinov2":
        paths = [checkpoint.parent / "config.json"]
    else:
        raise ValueError("unsupported representation support-file backend")
    records = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"required representation support file is missing: {path}")
        resolved = path.resolve()
        name = resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)
        records.append({"path": name, "sha256": file_sha256(path)})
    return records


def embedding_manifest_path(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.manifest.json")


def _read_manifest(path: Path, expected_inputs: dict[str, Any]) -> dict[str, Any]:
    manifest_path = embedding_manifest_path(path)
    if not manifest_path.is_file():
        raise ValueError(
            f"embedding cache has no integrity manifest: {path}; use a fresh output root "
            "or explicitly remove the incomplete cache before recomputing"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid embedding integrity manifest: {manifest_path}") from exc
    fields = {"schema", "inputs", "inputs_sha256", "npy_sha256", "size_bytes", "shape", "dtype"}
    if (
        not isinstance(manifest, dict)
        or set(manifest) != fields
        or manifest["schema"] != CACHE_SCHEMA
        or manifest["inputs"] != expected_inputs
        or manifest["inputs_sha256"] != config_digest(expected_inputs)
    ):
        raise ValueError(f"embedding cache input provenance mismatch: {path}")
    return manifest


def verify_embedding_cache(path: Path, expected_inputs: dict[str, Any]) -> dict[str, Any]:
    """Check a produced cache during study verification without allocating its array."""
    manifest = _read_manifest(path, expected_inputs)
    if path.stat().st_size != manifest["size_bytes"] or file_sha256(path) != manifest["npy_sha256"]:
        raise ValueError(f"embedding cache content hash mismatch: {path}")
    return manifest


def load_embedding_cache(path: Path, expected_inputs: dict[str, Any]) -> np.ndarray:
    """Load only the same bytes that passed the cryptographic integrity check."""
    manifest = _read_manifest(path, expected_inputs)
    encoded = path.read_bytes()
    if len(encoded) != manifest["size_bytes"] or hashlib.sha256(encoded).hexdigest() != manifest["npy_sha256"]:
        raise ValueError(f"embedding cache content hash mismatch: {path}")
    try:
        array = np.load(io.BytesIO(encoded), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid embedding cache matrix: {path}") from exc
    if (
        array.ndim != 2
        or list(array.shape) != manifest["shape"]
        or str(array.dtype) != manifest["dtype"]
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"embedding cache matrix metadata mismatch: {path}")
    return array


def publish_embedding_cache(path: Path, array: np.ndarray, inputs: dict[str, Any]) -> None:
    """Publish data plus its commit manifest exclusively; refuse to bless old caches."""
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != 2
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
    ):
        raise ValueError("embedding cache must be a finite numeric matrix")
    manifest_path = embedding_manifest_path(path)
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"immutable embedding cache already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    manifest_temporary: Path | None = None
    data_published = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        manifest = {
            "schema": CACHE_SCHEMA,
            "inputs": inputs,
            "inputs_sha256": config_digest(inputs),
            "npy_sha256": file_sha256(temporary),
            "size_bytes": temporary.stat().st_size,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        manifest_descriptor, manifest_name = tempfile.mkstemp(
            prefix=f".{manifest_path.name}.", suffix=".tmp", dir=path.parent
        )
        manifest_temporary = Path(manifest_name)
        with os.fdopen(manifest_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        data_published = True
        os.link(manifest_temporary, manifest_path)
    except Exception:
        if data_published and not manifest_path.exists():
            path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
        if manifest_temporary is not None:
            manifest_temporary.unlink(missing_ok=True)
