"""Attest the exact CIFAR-10 files consumed by torchvision, without downloading."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from torchvision.datasets import CIFAR10


def attest_cifar10_files(root: str | Path) -> dict[str, Any]:
    """Check official MD5 values and record SHA-256 in one pass per consumed file.

    The archive is deliberately excluded: the loader consumes the extracted
    training batches, test batch and metadata, whose known checksums are checked
    before any pickle is read. Missing/corrupt data fails without network access.
    """
    folder = Path(root) / CIFAR10.base_folder
    expected = [*CIFAR10.train_list, *CIFAR10.test_list]
    expected.append([CIFAR10.meta["filename"], CIFAR10.meta["md5"]])
    files = []
    for filename, expected_md5 in sorted(expected):
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"required extracted CIFAR-10 file is missing: {path}")
        md5 = hashlib.md5(usedforsecurity=False)
        sha256 = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                md5.update(chunk)
                sha256.update(chunk)
                size += len(chunk)
        actual_md5 = md5.hexdigest()
        if actual_md5 != expected_md5:
            raise ValueError(f"CIFAR-10 official checksum mismatch: {path}")
        files.append(
            {
                "path": (Path(CIFAR10.base_folder) / filename).as_posix(),
                "size_bytes": size,
                "official_md5": actual_md5,
                "sha256": sha256.hexdigest(),
            }
        )
    return {"schema": "cifar10-consumed-files-v1", "files": files}
