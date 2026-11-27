import os
import random

import numpy as np
import torch


def configure_deterministic_environment() -> str:
    """Configure cuBLAS before CUDA initialization, retaining valid user choices."""
    name = "CUBLAS_WORKSPACE_CONFIG"
    value = os.environ.get(name)
    if value is None:
        if torch.cuda.is_initialized():
            raise RuntimeError(
                "configure CUBLAS_WORKSPACE_CONFIG before initializing CUDA; restart this "
                "process with :4096:8 or :16:8"
            )
        value = os.environ.setdefault(name, ":4096:8")
    if value not in {":4096:8", ":16:8"}:
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic runs")
    return value


# Importing the experiment module happens before its first CUDA allocation.
# Configure now; setting this after a CUDA BLAS handle exists can be too late.
configure_deterministic_environment()


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed supported RNGs and optionally require deterministic PyTorch operations."""
    if deterministic:
        configure_deterministic_environment()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic, warn_only=False)


def seed_worker(_worker_id: int) -> None:
    """Seed Python and NumPy from the worker seed assigned by PyTorch."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create an explicitly seeded generator for a DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
