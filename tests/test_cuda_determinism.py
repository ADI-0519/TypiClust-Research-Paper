from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

from src.seed import configure_deterministic_environment, set_seed


def test_default_cublas_configuration_is_set_before_cuda_seeding(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    observed = []
    monkeypatch.setattr(
        torch.cuda, "manual_seed_all",
        lambda _seed: observed.append(os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
    )
    set_seed(987654)
    assert observed and all(value == ":4096:8" for value in observed)


@pytest.mark.parametrize("value", [":4096:8", ":16:8"])
def test_valid_user_cublas_configuration_is_preserved(monkeypatch, value):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
    assert configure_deterministic_environment() == value
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == value


@pytest.mark.parametrize("value", ["", "4096:8", ":4096:2", "invalid"])
def test_invalid_cublas_configuration_is_rejected_before_rng_changes(monkeypatch, value):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)

    def forbidden_seed(_seed):
        raise AssertionError("invalid deterministic environment changed RNG state")

    monkeypatch.setattr("src.seed.random.seed", forbidden_seed)
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG must be"):
        set_seed(987654)


def test_unconfigured_already_initialized_cuda_requires_restart(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before initializing CUDA"):
        configure_deterministic_environment()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="synthetic CUDA regression requires GPU")
def test_fresh_process_deterministic_cuda_linear_head_without_preset_environment():
    environment = os.environ.copy()
    environment.pop("CUBLAS_WORKSPACE_CONFIG", None)
    code = """
import json
import numpy as np
import torch
from src.seed import set_seed
from src.experiment import _train_eval_ssl_embedding

generator = np.random.default_rng(987654)
train = generator.normal(size=(12, 4)).astype(np.float32)
test = generator.normal(size=(6, 4)).astype(np.float32)
train_labels = np.arange(12, dtype=np.int64) % 2
test_labels = np.arange(6, dtype=np.int64) % 2
outputs = []
for _ in range(2):
    set_seed(987654)
    outcome = _train_eval_ssl_embedding(
        train, test, train_labels, test_labels, np.arange(8), 3,
        {"ssl_embedding_dropout_p": 0.2, "ssl_embedding_lr": 0.1,
         "momentum": 0.9, "weight_decay": 0.0005},
        torch.device("cuda"), num_classes=2,
    )
    outputs.append([parameter.detach().cpu().numpy() for parameter in outcome.model.parameters()])
assert all(np.array_equal(left, right) for left, right in zip(*outputs, strict=True))
print(json.dumps({"synthetic_gpu_head": "repeatable", "device": torch.cuda.get_device_name(0)}))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=environment, check=True, capture_output=True, text=True, timeout=120,
    )
    assert json.loads(result.stdout.strip())["synthetic_gpu_head"] == "repeatable"
