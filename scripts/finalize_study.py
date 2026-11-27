"""Generate reports only for a complete, locally sealed study; never run training."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.aggregate_results import load_validated_artifacts, require_uniform_environment
from src.artifacts import atomic_write_json, config_digest, file_sha256
from src.config import load_configurations, validate_protocol_config


def _run_module(
    module: str, arguments: list[str], *, root: Path, phase: str,
) -> None:
    command = [sys.executable, "-B", "-m", module, *arguments]
    print(f"[finalize:{phase}] {module}", flush=True)
    try:
        subprocess.run(command, cwd=root, check=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"study finalization failed during {phase}: {module} exited {exc.returncode}; "
            "completed report phases are retained and will not be overwritten"
        ) from exc


def _verify_seal(study: Path, registration: Path, *, root: Path) -> None:
    _run_module(
        "scripts.register_study",
        ["--study", str(study), "--output", str(registration), "--verify"],
        root=root,
        phase="seal verification",
    )


def _inside_repository(root: Path, name: str, *, context: str) -> Path:
    relative = Path(name)
    resolved = (root / relative).resolve()
    if not name or relative.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"{context} must remain inside the repository")
    return resolved


def _manifest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted((root / "runs").glob("*.json"))
    }


def _preflight(
    *, study: dict[str, Any], seal: dict[str, Any], root: Path,
) -> list[dict[str, Any]]:
    """Validate every representation before creating any report directory."""
    names = study["configs"]
    records = seal["configs"]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(names) != len(set(names))
        or not isinstance(records, list)
        or len(records) != len(names)
    ):
        raise ValueError("study finalization requires a unique, sealed configuration list")
    sealed = {record["config_path"]: record for record in records}
    if len(sealed) != len(records) or set(names) != set(sealed):
        raise ValueError("study configuration list disagrees with its seal")
    runtime = seal.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("study finalization requires a sealed runtime fingerprint")

    jobs: list[dict[str, Any]] = []
    roots: set[Path] = set()
    for name in names:
        path = _inside_repository(root, name, context="study configuration")
        config = load_configurations(path)
        validate_protocol_config(config)
        record = sealed[name]
        digest = config_digest(config)
        if digest != record["config_sha256"]:
            raise ValueError(f"configuration digest disagrees with seal: {name}")
        if config["output"]["root"] != record["output_root"]:
            raise ValueError(f"output root disagrees with seal: {name}")
        if config["representation"]["weights_sha256"] != record["checkpoint_sha256"]:
            raise ValueError(f"checkpoint digest disagrees with seal: {name}")
        output_root = _inside_repository(root, record["output_root"], context="study output")
        if output_root in roots:
            raise ValueError("study finalization requires distinct output roots")
        roots.add(output_root)
        snapshot = _manifest(output_root)
        artifacts, source_config = load_validated_artifacts(output_root)
        if config_digest(source_config) != digest:
            raise ValueError(f"canonical artifacts disagree with sealed configuration: {name}")
        seeds = config["experiment"]["replicate_seeds"]
        if sorted(seeds) != sorted(study["replicate_seeds"]):
            raise ValueError(f"configured seeds disagree with the study cohort: {name}")
        expected = {
            (method, seed)
            for method in config["experiment"]["methods"]
            for seed in seeds
        }
        observed = {
            (artifact["effective_config"]["run"]["method"],
             artifact["effective_config"]["run"]["replicate_seed"])
            for artifact in artifacts
        }
        if observed != expected or len(artifacts) != len(expected):
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise ValueError(
                f"study requires the complete configured method/seed grid for {name}; "
                f"missing={missing}, extra={extra}, observed_runs={len(artifacts)}, "
                f"expected_runs={len(expected)}"
            )
        environment = require_uniform_environment(artifacts, context=f"finalization of {name}")
        if environment["git_dirty"] is not False:
            raise ValueError(f"artifact environment is not clean: {name}")
        if environment["git_commit"] != seal["code_revision"]:
            raise ValueError(f"artifact code revision disagrees with seal: {name}")
        if environment["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError(f"artifact checkpoint disagrees with seal: {name}")
        for field in (
            "python_version", "platform", "device", "cuda_runtime", "packages",
            "cublas_workspace_config",
        ):
            if environment[field] != runtime[field]:
                raise ValueError(f"artifact runtime {field} disagrees with seal: {name}")
        if _manifest(output_root) != snapshot:
            raise ValueError(f"canonical artifact bytes changed during validation: {name}")
        if set(snapshot) != {f"runs/{artifact['run_id']}.json" for artifact in artifacts}:
            raise ValueError(f"canonical artifact files changed during validation: {name}")
        jobs.append({
            "config_path": name,
            "source_config_sha256": digest,
            "output_root": output_root,
            "artifact_sha256_manifest": snapshot,
            "expected_runs": len(expected),
        })

    for job in jobs:
        reports = job["output_root"] / "reports"
        if reports.exists():
            raise FileExistsError(
                f"refusing to overwrite existing finalization/report phase at {reports}; "
                "retain the existing files and inspect finalization_state.json if present"
            )
    return jobs


def _commands(output_root: Path) -> list[tuple[str, list[str]]]:
    root_args = ["--root", str(output_root)]
    reports = output_root / "reports"
    audit = reports / "independence_audit.json"
    return [
        ("scripts.aggregate_results", root_args),
        ("scripts.run_stats", root_args),
        ("scripts.make_plots", root_args),
        ("scripts.generate_cv_evidence", root_args),
        ("scripts.audit_confirmation", [*root_args, "--output", str(audit)]),
        ("scripts.analyze_mechanism", [*root_args, "--output", str(reports / "mechanism.json")]),
        ("scripts.export_clearml", [
            *root_args, "--manifest", str(reports / "tracking_manifest.json"),
            "--integrity-audit", str(audit),
        ]),
    ]


def finalize_study(
    *, study_path: str | Path, registration_path: str | Path,
    repository_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Report a complete fixed grid, refusing existing or partial report outputs.

    All scientific inputs are validated before any reports are created. The
    state journal is process bookkeeping; it is never a scientific input.
    Failure retains previous phases and does not certify a completed study.
    """
    root = Path(repository_root or Path(__file__).resolve().parents[1]).resolve()
    if Path.cwd().resolve() != root:
        raise RuntimeError(f"run study finalization from the repository root: {root}")
    study_path, registration_path = Path(study_path).resolve(), Path(registration_path).resolve()
    if not study_path.is_relative_to(root):
        raise ValueError("study plan must remain inside the repository")
    _verify_seal(study_path, registration_path, root=root)
    registration_bytes = registration_path.read_bytes()
    seal_digest = file_sha256(registration_path)
    study_bytes = study_path.read_bytes()
    study = json.loads(study_bytes)
    seal = json.loads(registration_bytes)
    jobs = _preflight(study=study, seal=seal, root=root)
    states: list[dict[str, Any]] = []

    def verify_inputs() -> None:
        if registration_path.read_bytes() != registration_bytes:
            raise ValueError("study seal bytes changed during finalization")
        if study_path.read_bytes() != study_bytes:
            raise ValueError("study plan bytes changed during finalization")
        for job in jobs:
            if _manifest(job["output_root"]) != job["artifact_sha256_manifest"]:
                raise ValueError(f"canonical artifacts changed during finalization: {job['output_root']}")

    verify_inputs()
    active: dict[str, Any] | None = None
    try:
        for job in jobs:
            reports = job["output_root"] / "reports"
            reports.mkdir(exist_ok=False)
            state = {
                "finalization_schema": "typiclust-study-finalization-v1",
                "study_id": seal["study_id"],
                "registration_sha256": seal_digest,
                "code_revision": seal["code_revision"],
                "source_config_sha256": job["source_config_sha256"],
                "artifact_sha256_manifest": job["artifact_sha256_manifest"],
                "expected_runs": job["expected_runs"],
                "status": "running",
                "phase": "prepared",
                "completed_modules": [],
            }
            active = {"state": state, "path": reports / "finalization_state.json"}
            states.append(active)
            atomic_write_json(active["path"], state)
            for module, arguments in _commands(job["output_root"]):
                verify_inputs()
                state["phase"] = module
                atomic_write_json(active["path"], state)
                _run_module(module, arguments, root=root, phase=module)
                verify_inputs()
                state["completed_modules"].append(module)
                atomic_write_json(active["path"], state)
            state["status"] = "awaiting_final_seal_verification"
            atomic_write_json(active["path"], state)
        verify_inputs()
        _verify_seal(study_path, registration_path, root=root)
        verify_inputs()
        for entry in states:
            entry["state"].update(status="completed", phase="final_seal_verified")
            atomic_write_json(entry["path"], entry["state"])
    except Exception as exc:
        if active is not None:
            active["state"].update(status="failed", failure=str(exc))
            atomic_write_json(active["path"], active["state"])
        raise
    return [{"reports": str(entry["path"].parent), **entry["state"]} for entry in states]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args(argv)
    records = finalize_study(study_path=args.study, registration_path=args.registration)
    print(f"Finalized {len(records)} complete sealed representation grids", flush=True)


if __name__ == "__main__":
    main()
