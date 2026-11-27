"""Run every registered method/seed, verifying the local seal before each job."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from scripts.run_experiments import run_experiment_grid
from src.artifacts import (
    artifact_path_for,
    build_effective_config,
    build_run_id,
    config_digest,
    read_artifact,
)
from src.config import load_configurations, validate_protocol_config


def _verify_registration(study: Path, registration: Path, repository_root: Path) -> None:
    """Use the registration utility's CLI without depending on its internal API."""
    command = [
        sys.executable, "-B", "-m", "scripts.register_study",
        "--study", str(study), "--output", str(registration), "--verify",
    ]
    try:
        subprocess.run(
            command, cwd=repository_root, check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "verification subprocess failed").strip()
        raise RuntimeError(f"registered study seal verification failed: {detail}") from exc


def _validate_job_artifact(
    job: dict[str, Any], registration: dict[str, Any], *, required: bool,
) -> None:
    path = Path(job["artifact_path"])
    if not path.exists():
        if required:
            raise FileNotFoundError(f"registered completed artifact is missing: {path}")
        return
    artifact = read_artifact(path)
    if artifact["run_id"] != job["run_id"] or artifact["config_digest"] != job["config_digest"]:
        raise ValueError(f"registered artifact identity disagrees with its frozen job: {path}")
    environment = artifact["environment"]
    if environment["git_dirty"] is not False:
        raise ValueError(f"registered artifact records a dirty worktree: {path}")
    if environment["git_commit"] != registration["code_revision"]:
        raise ValueError(f"registered artifact code revision disagrees with its seal: {path}")
    if environment["checkpoint_sha256"] != job["sealed_checkpoint_sha256"]:
        raise ValueError(f"registered artifact checkpoint disagrees with its seal: {path}")
    runtime = registration["runtime"]
    for field in ("python_version", "platform", "device", "cuda_runtime", "cublas_workspace_config"):
        if environment[field] != runtime[field]:
            raise ValueError(f"registered artifact runtime {field} disagrees with its seal: {path}")
    if any(environment["packages"].get(name) != version for name, version in runtime["packages"].items()):
        raise ValueError(f"registered artifact packages disagree with its seal: {path}")


def _plan_jobs(
    study_path: Path, repository_root: Path, registration: dict[str, Any],
) -> list[dict[str, Any]]:
    study = json.loads(study_path.read_text(encoding="utf-8"))
    if not isinstance(study, dict):
        raise ValueError("study plan must contain a JSON object")
    config_paths = study.get("configs")
    if (
        not isinstance(config_paths, list)
        or not config_paths
        or any(not isinstance(path, str) or not path for path in config_paths)
    ):
        raise ValueError("study configs must be a non-empty list of repository-relative paths")
    seen_paths: set[Path] = set()
    seen_run_ids: set[str] = set()
    jobs: list[dict[str, Any]] = []
    sealed_configs = {record["config_path"]: record for record in registration["configs"]}
    for configured_path in config_paths:
        relative_path = Path(configured_path)
        config_path = (repository_root / relative_path).resolve()
        if relative_path.is_absolute() or not config_path.is_relative_to(repository_root):
            raise ValueError("registered config paths must remain inside the repository")
        if config_path in seen_paths:
            raise ValueError(f"duplicate registered config path: {configured_path}")
        seen_paths.add(config_path)
        config = load_configurations(config_path)
        validate_protocol_config(config)
        config_name = config_path.relative_to(repository_root).as_posix()
        if config_name not in sealed_configs:
            raise ValueError(f"configured job is missing from registration: {configured_path}")
        sealed_config = sealed_configs[config_name]
        if config_digest(config) != sealed_config["config_sha256"]:
            raise ValueError(f"configured job digest disagrees with registration: {configured_path}")
        records = run_experiment_grid(config_path=config_path, dry_run=True)
        expected = [
            (method, seed, build_run_id(build_effective_config(
                config, method=method, replicate_seed=seed,
                framework=config["evaluation"]["framework"],
            )))
            for seed in config["experiment"]["replicate_seeds"]
            for method in config["experiment"]["methods"]
        ]
        observed = [(record["method"], record["seed"], record["run_id"]) for record in records]
        if observed != expected:
            raise ValueError(f"runner plan disagrees with configured job grid: {configured_path}")
        for record in records:
            if record["status"] not in {"planned", "skipped"}:
                raise ValueError("planning must return only planned or validated skipped jobs")
            if record["run_id"] in seen_run_ids:
                raise ValueError(f"duplicate registered run ID: {record['run_id']}")
            seen_run_ids.add(record["run_id"])
            effective_config = build_effective_config(
                config, method=record["method"], replicate_seed=record["seed"],
                framework=config["evaluation"]["framework"],
            )
            expected_path = artifact_path_for(config["output"]["root"], record["run_id"])
            if Path(record["artifact_path"]).resolve() != expected_path.resolve():
                raise ValueError("runner artifact path disagrees with its configured output root")
            job = {
                **record, "config_path": str(config_path),
                "config_digest": config_digest(effective_config),
                "sealed_checkpoint_sha256": sealed_config["checkpoint_sha256"],
            }
            _validate_job_artifact(job, registration, required=False)
            jobs.append(job)
    return jobs


def run_registered_study(
    *,
    study_path: str | Path,
    registration_path: str | Path,
    dry_run: bool = False,
    repository_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Validate the frozen grid, then execute/resume its jobs without filtering.

    Stop on any seal, configuration, CUDA, model, or persistence error. Resuming
    this same command delegates immutable completed-run checks to the existing
    protocol runner; no result values influence subsequent job selection.
    """
    root = Path(repository_root or Path(__file__).resolve().parents[1]).resolve()
    if Path.cwd().resolve() != root:
        raise RuntimeError(f"run the registered study from the repository root: {root}")
    study = Path(study_path).resolve()
    registration = Path(registration_path).resolve()
    _verify_registration(study, registration, root)
    registration_bytes = registration.read_bytes()
    registration_data = json.loads(registration_bytes)
    if not isinstance(registration_data.get("runtime"), dict):
        raise ValueError("registered study execution requires a sealed runtime fingerprint")
    if not dry_run and not torch.cuda.is_available():
        raise RuntimeError("registered study execution requires CUDA; use --dry-run to plan only")
    jobs = _plan_jobs(study, root, registration_data)
    print(f"Registered grid: {len(jobs)} jobs; mode={'dry-run' if dry_run else 'CUDA'}", flush=True)
    outcomes = []
    for number, job in enumerate(jobs, 1):
        description = (
            f"{number}/{len(jobs)} {job['run_id']} "
            f"method={job['method']} seed={job['seed']} config={job['config_path']}"
        )
        if dry_run:
            print(f"[{job['status']}] {description}", flush=True)
            outcomes.append(job)
            continue
        print(f"[starting] {description}", flush=True)
        try:
            if registration.read_bytes() != registration_bytes:
                raise RuntimeError("registered study seal bytes changed during execution")
            _verify_registration(study, registration, root)
            _validate_job_artifact(job, registration_data, required=False)
            records = run_experiment_grid(
                config_path=job["config_path"], method=job["method"], seed=job["seed"],
            )
            if len(records) != 1:
                raise ValueError("single registered job returned an unexpected number of records")
            record = records[0]
            if (
                record["run_id"] != job["run_id"]
                or record["method"] != job["method"]
                or record["seed"] != job["seed"]
                or record["status"] not in {"completed", "skipped"}
            ):
                raise ValueError("completed job identity or status disagrees with its registered plan")
            if registration.read_bytes() != registration_bytes:
                raise RuntimeError("registered study seal bytes changed during execution")
            _verify_registration(study, registration, root)
            _validate_job_artifact(job, registration_data, required=True)
        except Exception:
            print(f"[failed] {description}; stop and resume the same registered grid", flush=True)
            raise
        print(f"[{record['status']}] {description}", flush=True)
        outcomes.append({**record, "config_path": job["config_path"]})
    return outcomes


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    run_registered_study(
        study_path=args.study, registration_path=args.registration, dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
