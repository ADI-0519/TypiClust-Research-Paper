"""Optional, post-run ClearML export of canonical protocol artifacts.

This module is deliberately absent from the experiment runner. The immutable
JSON remains authoritative; ClearML is an offline viewing copy of completed
runs, never an input to selection, training, checkpointing, or inference.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SavedArtifact:
    """Exact bytes validated at snapshot time, independent of subsequent edits."""

    relative_path: str
    content: bytes


@dataclass(frozen=True)
class ExportSnapshot:
    """Immutable export inputs; no SDK objects or mutable dictionaries are held."""

    source_root: Path
    manifest_json: bytes
    artifacts: tuple[SavedArtifact, ...]


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def build_export_snapshot(
    root: str | Path, *, integrity_audit: str | Path | None = None,
) -> ExportSnapshot:
    """Validate all discovered runs, bind their bytes, and describe grid coverage.

    An incomplete grid is explicitly labelled incomplete. Schema validation is
    not evidence that a study is preregistered, unbiased, or claim-ready.
    Checkpoint hashes and source commits are recorded provenance from the run;
    this function does not assert those external files are still available.
    """
    from .artifacts import config_digest, validate_artifact

    root = Path(root).resolve()
    paths = sorted((root / "runs").glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no canonical run artifacts under {root / 'runs'}")

    saved: list[SavedArtifact] = []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_digest: str | None = None
    source_config: dict[str, Any] = {}
    for path in paths:
        content = path.read_bytes()
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError(f"artifact root must be an object: {path}")
        validate_artifact(payload)
        run_id = payload["run_id"]
        if path.stem != run_id:
            raise ValueError(f"artifact filename disagrees with run ID: {path.name}")
        if run_id in seen:
            raise ValueError(f"duplicate run ID: {run_id}")
        seen.add(run_id)
        config = dict(payload["effective_config"])
        run = config.pop("run")
        current_digest = config_digest(config)
        if source_digest is not None and current_digest != source_digest:
            raise ValueError("cannot export mixed source configurations as one grid")
        source_digest, source_config = current_digest, config
        relative = path.relative_to(root).as_posix()
        saved.append(SavedArtifact(relative, content))
        records.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(content).hexdigest(),
                "run_id": run_id,
                "config_digest": payload["config_digest"],
                "dataset": config["data"]["name"],
                "representation": config["representation"]["backend"],
                **run,
                "git_commit": payload["environment"]["git_commit"],
                "git_dirty": payload["environment"]["git_dirty"],
                "checkpoint_sha256": payload["environment"]["checkpoint_sha256"],
                "timings": payload["timings"],
                "rounds": [
                    {
                        key: record[key]
                        for key in (
                            "round", "query_size", "cumulative_budget", "seeds",
                            "trained_epochs", "test_loss", "test_accuracy",
                            "selection_diagnostics",
                        )
                    }
                    for record in payload["rounds"]
                ],
            }
        )
    expected = {
        (method, seed)
        for method in source_config["experiment"]["methods"]
        for seed in source_config["experiment"]["replicate_seeds"]
    }
    observed = {(record["method"], record["replicate_seed"]) for record in records}
    if len(observed) != len(records):
        raise ValueError("duplicate method/replicate result in export grid")
    manifest = {
        "export_schema_version": "1.0",
        "mode": "offline-post-run-copy",
        "canonical_source": "immutable protocol JSON artifacts",
        "source_config_digest": source_digest,
        "source_config": source_config,
        "grid_complete": observed == expected,
        "expected_runs": len(expected),
        "exported_runs": len(records),
        "missing_runs": [
            {"method": method, "replicate_seed": seed}
            for method, seed in sorted(expected - observed)
        ],
        "claim_readiness_assessed": False,
        "runs": records,
    }
    if integrity_audit is not None:
        audit_content = Path(integrity_audit).read_bytes()
        audit = json.loads(audit_content)
        if not isinstance(audit, dict):
            raise ValueError("integrity audit JSON must contain an object")
        manifest["supplied_integrity_audit"] = {
            "sha256": hashlib.sha256(audit_content).hexdigest(),
            "report": audit,
        }
    return ExportSnapshot(root, _json_bytes(manifest), tuple(saved))


def verify_export_sources(snapshot: ExportSnapshot) -> None:
    """Fail if any source file differs from the bytes validated for export."""
    for saved in snapshot.artifacts:
        if (snapshot.source_root / saved.relative_path).read_bytes() != saved.content:
            raise ValueError(f"canonical source changed after validation: {saved.relative_path}")


def write_export_manifest(snapshot: ExportSnapshot, path: str | Path) -> None:
    """Write a reviewable manifest without requiring or importing ClearML."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() == snapshot.manifest_json:
            return
        raise FileExistsError(f"refusing to replace a different export manifest: {target}")
    with target.open("xb") as handle:
        handle.write(snapshot.manifest_json)


@contextmanager
def _offline_environment(cache_dir: Path) -> Iterator[None]:
    """Use a dedicated local SDK config/cache, without looking for credentials."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path = cache_dir / "offline.conf"
    config_content = 'sdk { development { store_uncommitted_code_diff = false } }\n'
    if config_path.exists() and config_path.read_text(encoding="utf-8") != config_content:
        raise FileExistsError(f"refusing to replace SDK configuration: {config_path}")
    if not config_path.exists():
        config_path.write_text(config_content, encoding="utf-8")
    settings = {
        "CLEARML_OFFLINE_MODE": "1",
        "CLEARML_CACHE_DIR": str(cache_dir.resolve()),
        "CLEARML_CONFIG_FILE": str(config_path.resolve()),
        "CLEARML_IGNORE_MISSING_CONFIG": "1",
        "CLEARML_SUPPRESS_UPDATE_MESSAGE": "1",
        "CLEARML_LOG_ENVIRONMENT": "",
    }
    previous = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def export_clearml_offline(
    snapshot: ExportSnapshot,
    *,
    cache_dir: str | Path,
    project_name: str = "TypiClust research",
    task_class: Any = None,
) -> list[dict[str, str]]:
    """Export exact saved JSON and budget-axis metrics to local offline tasks.

    Invoke from a separate CLI process, after runs finish. No cloud import or
    online export API is provided. ``task_class`` is a test seam for a fake SDK.
    A real-SDK smoke check is separate from those contract tests.
    """
    if not project_name.strip():
        raise ValueError("project name must not be empty")
    manifest = json.loads(snapshot.manifest_json)
    verify_export_sources(snapshot)
    if len(manifest["runs"]) != len(snapshot.artifacts):
        raise ValueError("export snapshot cardinality mismatch")
    for saved, record in zip(snapshot.artifacts, manifest["runs"], strict=True):
        if (
            saved.relative_path != record["path"]
            or hashlib.sha256(saved.content).hexdigest() != record["sha256"]
        ):
            raise ValueError("export snapshot hash mismatch")

    exports: list[dict[str, str]] = []
    with _offline_environment(Path(cache_dir)):
        if task_class is None:
            try:
                task_class = importlib.import_module("clearml").Task
            except ModuleNotFoundError as exc:
                if exc.name != "clearml":
                    raise
                raise RuntimeError("install the optional tracking extra to export to ClearML") from exc
        if task_class.current_task() is not None:
            raise RuntimeError("offline export requires a separate process with no active Task")
        task_class.set_offline(offline_mode=True)
        task_class.set_random_seed(None)
        if not task_class.is_offline():
            raise RuntimeError("ClearML did not enter offline mode; refusing to initialize")
        for saved, record in zip(snapshot.artifacts, manifest["runs"], strict=True):
            task = task_class.init(
                project_name=project_name,
                task_name=f"post-run/{record['run_id']}",
                task_type=task_class.TaskTypes.data_processing,
                tags=["post-run-copy", "offline", record["method"], record["representation"]],
                reuse_last_task_id=False,
                continue_last_task=False,
                output_uri=False,
                auto_connect_arg_parser=False,
                auto_connect_frameworks=False,
                auto_resource_monitoring=False,
                auto_connect_streams=False,
                deferred_init=False,
            )
            try:
                task.set_comment(
                    "Post-run viewing copy of completed canonical JSON. Task execution/code "
                    "metadata describes this exporter; original experiment provenance is in "
                    "recorded_run and canonical-run-json. No training was performed by this task."
                )
                task.set_parameters_as_dict(
                    {
                        "recorded_run": {key: record[key] for key in (
                            "run_id", "method", "framework", "replicate_seed", "dataset",
                            "representation", "git_commit", "git_dirty", "checkpoint_sha256",
                        )},
                        "export": {
                            "source_config_digest": manifest["source_config_digest"],
                            "grid_complete": manifest["grid_complete"],
                            "canonical_sha256": record["sha256"],
                        },
                        "round_seeds": {
                            str(round_record["round"]): round_record["seeds"]
                            for round_record in record["rounds"]
                        },
                    }
                )
                for name, content in (
                    ("canonical-run-json", saved.content),
                    ("export-manifest-json", snapshot.manifest_json),
                ):
                    uploaded = task.upload_artifact(
                        name=name,
                        artifact_object=content,
                        serialization_function=lambda value: value,
                        extension_name=".json",
                        auto_pickle=False,
                        wait_on_upload=True,
                        metadata={"sha256": hashlib.sha256(content).hexdigest()},
                    )
                    if not uploaded:
                        raise RuntimeError(f"offline artifact export failed: {name}")
                logger = task.get_logger()
                for index, round_record in enumerate(record["rounds"]):
                    budget = round_record["cumulative_budget"]
                    for metric in ("test_accuracy", "test_loss"):
                        logger.report_scalar(
                            title="final fixed-epoch evaluation", series=metric,
                            value=round_record[metric], iteration=budget,
                        )
                    for metric in ("round_seconds", "selector_seconds"):
                        logger.report_scalar(
                            title="recorded runtime (seconds)", series=metric,
                            value=record["timings"][metric][index], iteration=budget,
                        )
                    for metric, value in round_record["selection_diagnostics"].items():
                        logger.report_scalar(
                            title="recorded selection diagnostics", series=metric,
                            value=value, iteration=budget,
                        )
                folder = str(task.get_offline_mode_folder())
            except Exception:
                task.mark_failed(status_reason="post-run offline export failed")
                raise
            finally:
                task.close()
            exports.append({"run_id": record["run_id"], "offline_folder": folder})
    verify_export_sources(snapshot)
    return exports
