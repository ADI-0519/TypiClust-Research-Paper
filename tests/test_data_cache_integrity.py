from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import src.cache_integrity as cache_module
import src.data_integrity as data_module
from src.cache_integrity import (
    embedding_manifest_path,
    load_embedding_cache,
    publish_embedding_cache,
    verify_embedding_cache,
)
from src.data_integrity import attest_cifar10_files


@pytest.fixture
def tiny_cifar(monkeypatch, tmp_path):
    folder = tmp_path / "tiny-cifar"
    folder.mkdir()
    contents = {"train": b"training bytes", "test": b"test bytes", "meta": b"metadata bytes"}
    for name, value in contents.items():
        (folder / name).write_bytes(value)
    def digest(name):
        return hashlib.md5(contents[name], usedforsecurity=False).hexdigest()
    monkeypatch.setattr(data_module.CIFAR10, "base_folder", "tiny-cifar")
    monkeypatch.setattr(data_module.CIFAR10, "train_list", [["train", digest("train")]])
    monkeypatch.setattr(data_module.CIFAR10, "test_list", [["test", digest("test")]])
    monkeypatch.setattr(data_module.CIFAR10, "meta", {"filename": "meta", "md5": digest("meta")})
    return tmp_path


def test_data_attestation_hashes_consumed_files_and_checks_official_digests(tiny_cifar) -> None:
    manifest = attest_cifar10_files(tiny_cifar)
    assert manifest["schema"] == "cifar10-consumed-files-v1"
    assert len(manifest["files"]) == 3
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"])
    assert {entry["path"] for entry in manifest["files"]} == {
        "tiny-cifar/train", "tiny-cifar/test", "tiny-cifar/meta"
    }
    (tiny_cifar / "tiny-cifar" / "test").write_bytes(b"corrupt test data")
    with pytest.raises(ValueError, match="official checksum mismatch"):
        attest_cifar10_files(tiny_cifar)


def test_data_attestation_fails_missing_files_without_downloading(tiny_cifar) -> None:
    (tiny_cifar / "tiny-cifar" / "meta").unlink()
    with pytest.raises(FileNotFoundError, match="required extracted"):
        attest_cifar10_files(tiny_cifar)


def test_cache_roundtrip_and_all_inputs_are_bound(tmp_path) -> None:
    path = tmp_path / "embeddings.npy"
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    inputs = {"checkpoint": "frozen", "split": "train", "data": "digest"}
    publish_embedding_cache(path, array, inputs)
    np.testing.assert_array_equal(load_embedding_cache(path, inputs), array)
    assert verify_embedding_cache(path, inputs)["shape"] == [3, 4]
    with pytest.raises(ValueError, match="input provenance mismatch"):
        load_embedding_cache(path, {**inputs, "split": "test"})
    with pytest.raises(FileExistsError):
        publish_embedding_cache(path, array + 1, inputs)
    np.testing.assert_array_equal(load_embedding_cache(path, inputs), array)
    assert list(tmp_path.glob(".*.tmp")) == []


def test_cache_detects_byte_corruption_and_never_blesses_unmanifested_cache(tmp_path) -> None:
    path = tmp_path / "legacy.npy"
    array = np.ones((2, 3), dtype=np.float32)
    np.save(path, array)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="no integrity manifest"):
        load_embedding_cache(path, {})
    assert path.read_bytes() == before
    assert not embedding_manifest_path(path).exists()
    path = tmp_path / "new.npy"
    publish_embedding_cache(path, array, {})
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_embedding_cache(path, {})
    with pytest.raises(ValueError, match="content hash mismatch"):
        verify_embedding_cache(path, {})


def test_cache_rejects_forged_matrix_metadata(tmp_path) -> None:
    path = tmp_path / "new.npy"
    publish_embedding_cache(path, np.ones((2, 3), dtype=np.float32), {})
    manifest_path = embedding_manifest_path(path)
    manifest = json.loads(manifest_path.read_text())
    manifest["shape"] = [3, 2]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matrix metadata mismatch"):
        load_embedding_cache(path, {})


def test_cache_publication_failure_cleans_owned_partial_outputs(monkeypatch, tmp_path) -> None:
    path = tmp_path / "new.npy"
    original_link = cache_module.os.link

    def fail_manifest(source, target):
        if str(target).endswith("manifest.json"):
            raise OSError("manifest publication failure")
        return original_link(source, target)

    monkeypatch.setattr(cache_module.os, "link", fail_manifest)
    with pytest.raises(OSError, match="publication failure"):
        publish_embedding_cache(path, np.ones((2, 3), dtype=np.float32), {})
    assert list(tmp_path.iterdir()) == []
