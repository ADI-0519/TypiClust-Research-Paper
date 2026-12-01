"""Freeze and verify a local study before execution; not external preregistration."""

from __future__ import annotations

import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from .artifacts import collect_git_state, config_digest, file_sha256
from .cache_integrity import (
    attest_representation_support_files,
    embedding_cache_inputs,
    embedding_manifest_path,
    verify_embedding_cache,
)
from .config import load_configurations, validate_protocol_config
from .data_integrity import attest_cifar10_files
from .representations import representation_cache_path
from .seed import configure_deterministic_environment
from .study import KNOWN_EXPOSED_SEEDS, seed_cohort_audit, validate_seed_cohort

PLAN_SCHEMA = "typiclust-independent-confirmation-v1"
REGISTRATION_SCHEMA = "typiclust-local-study-registration-v1"
PLAN_FIELDS = {
    "schema",
    "study_id",
    "status",
    "configs",
    "prior_exposed_seeds",
    "replicate_seeds",
    "expected_replicates",
    "primary",
    "stopping_rule",
    "uncertainty_scope",
}
PRIMARY_FIELDS = {
    "representation", "method_a", "method_b", "cumulative_budget", "metric"
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read study JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"study JSON must contain an object: {path}")
    return value


def _repository_path(root: Path, value: str, *, context: str) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{context} must be a relative path within the repository")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{context} resolves outside the repository")
    return resolved


def _clean_code_revision() -> str:
    state = collect_git_state()
    if state["git_dirty"] is not False:
        raise ValueError("local study registration requires a clean Git worktree")
    revision = state["git_commit"]
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("study code revision must be a lowercase 40-character Git SHA")
    return revision


def runtime_fingerprint(*, device: torch.device | None = None) -> dict[str, Any]:
    """Capture stable runtime identity without training-mode side effects."""
    cublas_workspace_config = configure_deterministic_environment()
    package_names = (
        "huggingface-hub", "numpy", "pandas", "pillow", "safetensors", "scikit-learn",
        "scipy", "torch", "torchvision", "transformers", "truststore",
    )
    try:
        packages = {name: metadata.version(name) for name in package_names}
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"cannot freeze missing runtime dependency: {exc.name}") from exc
    packages["torch"] = str(torch.__version__)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or "cpu"
    )
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "device": f"{device.type}:{device_name}",
        "cuda_runtime": torch.version.cuda,
        "cublas_workspace_config": cublas_workspace_config,
    }


def _study_snapshot(
    study_path: Path,
    *,
    repository_root: Path,
    refuse_existing_runs: bool,
) -> dict[str, Any]:
    root = repository_root.resolve()
    plan_path = study_path.resolve()
    if not plan_path.is_relative_to(root):
        raise ValueError("study plan must be within the repository")
    plan = _read_json(plan_path)
    code_revision = _clean_code_revision()
    runtime = runtime_fingerprint()
    if PLAN_FIELDS - plan.keys():
        raise ValueError(f"study plan is missing fields: {sorted(PLAN_FIELDS - plan.keys())}")
    if plan["schema"] != PLAN_SCHEMA:
        raise ValueError("unsupported study plan schema")
    if plan["status"] != "prepared_not_executed":
        raise ValueError("study plan status must be prepared_not_executed")
    if not isinstance(plan["study_id"], str) or not plan["study_id"].strip():
        raise ValueError("study_id must be a non-empty string")
    if plan["stopping_rule"] != "complete_fixed_grid":
        raise ValueError("study stopping_rule must be complete_fixed_grid")
    if not isinstance(plan["uncertainty_scope"], str) or not plan["uncertainty_scope"].strip():
        raise ValueError("uncertainty_scope must be a non-empty string")
    seeds = validate_seed_cohort(plan["replicate_seeds"], context="study replicate_seeds")
    prior = validate_seed_cohort(plan["prior_exposed_seeds"], context="study prior_exposed_seeds")
    if not set(KNOWN_EXPOSED_SEEDS).issubset(prior):
        raise ValueError("study prior exposure must include all known exposed seeds")
    cohort = seed_cohort_audit(seeds, prior_exposed_seeds=prior)
    if not cohort["independent_seed_cohort"]:
        raise ValueError(f"study reuses previously exposed seeds: {cohort['overlapping_seeds']}")
    count = plan["expected_replicates"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 2 or count != len(seeds):
        raise ValueError("expected_replicates must match the complete study seed cohort")
    primary = plan["primary"]
    if not isinstance(primary, dict) or set(primary) != PRIMARY_FIELDS:
        raise ValueError("study primary must contain exactly the supported endpoint fields")
    if not isinstance(primary["representation"], str) or not primary["representation"]:
        raise ValueError("primary representation must be a non-empty string")
    config_names = plan["configs"]
    if (
        not isinstance(config_names, list)
        or not config_names
        or any(not isinstance(name, str) or not name for name in config_names)
        or len(config_names) != len(set(config_names))
    ):
        raise ValueError("study configs must contain unique non-empty relative paths")

    configs = []
    primary_matches = 0
    reference_methods = None
    reference_schedule = None
    reference_dataset = None
    reference_framework = None
    output_roots: set[Path] = set()
    dataset_manifests: dict[Path, dict[str, Any]] = {}
    expected_comparison = {key: value for key, value in primary.items() if key != "representation"}
    for name in config_names:
        config_path = _repository_path(root, name, context="study config")
        config = load_configurations(config_path)
        validate_protocol_config(config)
        config_seeds = validate_seed_cohort(
            config["experiment"]["replicate_seeds"], context="config replicate_seeds"
        )
        if config_seeds != seeds:
            raise ValueError(f"config {name} seeds disagree with the complete study cohort")
        comparison = config["experiment"]["primary_comparison"]
        if comparison != expected_comparison:
            raise ValueError(f"config {name} primary comparison disagrees with the study plan")
        methods = config["experiment"]["methods"]
        schedule = config["selection"]["round_query_sizes"]
        dataset = config["data"]["name"]
        framework = config["evaluation"]["framework"]
        if reference_methods is None:
            reference_methods, reference_schedule = methods, schedule
            reference_dataset, reference_framework = dataset, framework
        elif (
            methods != reference_methods
            or schedule != reference_schedule
            or dataset != reference_dataset
            or framework != reference_framework
        ):
            raise ValueError("study configs must use the same methods, budgets, dataset and framework")
        if config["representation"]["backend"] == primary["representation"]:
            primary_matches += 1
        output_root = _repository_path(root, config["output"]["root"], context="scientific output")
        if output_root in output_roots:
            raise ValueError("study configs must use distinct scientific output roots")
        output_roots.add(output_root)
        if refuse_existing_runs:
            for directory in (output_root / "runs", output_root / "reports"):
                if directory.exists() and any(path.is_file() for path in directory.rglob("*")):
                    raise ValueError(f"scientific run artifacts already exist under {directory}")
        representation = config["representation"]
        data_root = Path(config["data"]["root"])
        data_root = (data_root if data_root.is_absolute() else root / data_root).resolve()
        if data_root not in dataset_manifests:
            dataset_manifests[data_root] = attest_cifar10_files(data_root)
        dataset_manifest = dataset_manifests[data_root]
        checkpoint_name = representation["checkpoint_path"]
        checkpoint = Path(checkpoint_name)
        checkpoint = checkpoint if checkpoint.is_absolute() else root / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f"frozen study checkpoint is missing: {checkpoint}")
        actual_checkpoint_digest = file_sha256(checkpoint)
        if actual_checkpoint_digest != representation["weights_sha256"]:
            raise ValueError(f"actual checkpoint hash disagrees with config {name}")
        support_files = attest_representation_support_files(representation, repository_root=root)
        for split in ("train", "test"):
            cache_path = representation_cache_path(
                output_root / "cache" / "embeddings",
                dataset=dataset,
                split=split,
                representation=representation,
                checkpoint_sha256=actual_checkpoint_digest,
            )
            if cache_path.exists() or embedding_manifest_path(cache_path).exists():
                if refuse_existing_runs:
                    raise ValueError(f"embedding cache already exists before study registration: {cache_path}")
                if not cache_path.is_file():
                    raise ValueError(f"orphan embedding cache manifest: {cache_path}")
                inputs = embedding_cache_inputs(
                    representation=representation,
                    split=split,
                    dataloader_seed=representation["embedding_seed"],
                    dataset_manifest=dataset_manifest,
                    representation_support_files=support_files,
                    code_revision=code_revision,
                    runtime=runtime,
                )
                verify_embedding_cache(cache_path, inputs)
        configs.append(
            {
                "config_path": config_path.relative_to(root).as_posix(),
                "config_sha256": config_digest(config),
                "checkpoint_path": checkpoint_name,
                "checkpoint_sha256": actual_checkpoint_digest,
                "representation_support_files": support_files,
                "dataset_manifest_sha256": config_digest(dataset_manifest),
                "output_root": config["output"]["root"],
            }
        )
    if primary_matches != 1:
        raise ValueError("study must identify exactly one primary representation config")
    if _clean_code_revision() != code_revision:
        raise ValueError("study code revision changed during input attestation")
    return {
        "study_id": plan["study_id"],
        "code_revision": code_revision,
        "runtime": runtime,
        "datasets": [
            {
                "root": path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path),
                "manifest": manifest,
            }
            for path, manifest in dataset_manifests.items()
        ],
        "study_plan_path": plan_path.relative_to(root).as_posix(),
        "study_plan_sha256": file_sha256(plan_path),
        "configs": configs,
        "prior_exposed_seeds": prior,
        "replicate_seeds": seeds,
        "expected_replicates": count,
        "primary": primary,
        "stopping_rule": plan["stopping_rule"],
        "uncertainty_scope": plan["uncertainty_scope"],
    }


def _write_exclusive_json(payload: dict[str, Any], output_path: Path) -> None:
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def register_study(
    study_path: Path,
    output_path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Create an immutable local freeze from clean, unexecuted study inputs."""
    if output_path.exists():
        raise FileExistsError(f"study registration already exists: {output_path}")
    initial_revision = _clean_code_revision()
    snapshot = _study_snapshot(
        study_path,
        repository_root=repository_root or Path.cwd(),
        refuse_existing_runs=True,
    )
    if snapshot["code_revision"] != initial_revision:
        raise ValueError("study code revision changed during local registration")
    registration = {
        "schema": REGISTRATION_SCHEMA,
        "local_freeze_only": True,
        "qualification": (
            "Local pre-execution freeze. This file is not an externally registered "
            "preregistration and is not proof of independent third-party timestamping."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **snapshot,
    }
    _write_exclusive_json(registration, output_path)
    return registration


def verify_registration(
    study_path: Path,
    registration_path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Check frozen inputs and code while permitting ignored scientific outputs."""
    registration = _read_json(registration_path)
    if registration.get("schema") != REGISTRATION_SCHEMA:
        raise ValueError("unsupported study registration schema")
    if registration.get("local_freeze_only") is not True:
        raise ValueError("study registration must be labelled a local freeze")
    snapshot = _study_snapshot(
        study_path,
        repository_root=repository_root or Path.cwd(),
        refuse_existing_runs=False,
    )
    for field, current in snapshot.items():
        if registration.get(field) != current:
            raise ValueError(f"study registration verification failed: {field} changed")
    return registration
