from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from scripts.export_clearml import main
from src.artifacts import build_effective_config, build_run_artifact
from src.protocol import SeedBundle
from src.tracking import (
    build_export_snapshot,
    export_clearml_offline,
    verify_export_sources,
    write_export_manifest,
)


@pytest.fixture
def canonical_root(tmp_path: Path) -> Path:
    """Two complete synthetic runs; no datasets, checkpoints, or model training."""
    config_path = Path(__file__).parents[1] / "configs" / "protocol_v2_pilot.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["experiment"]["methods"] = ["random", "tpcrp"]
    config["experiment"]["replicate_seeds"] = [42]
    config["experiment"]["primary_comparison"]["method_a"] = "tpcrp"
    root = tmp_path / "canonical"
    (root / "runs").mkdir(parents=True)
    for method in config["experiment"]["methods"]:
        rounds = []
        indices = []
        for round_id, query_size in enumerate(config["selection"]["round_query_sizes"], 1):
            new = list(range(len(indices), len(indices) + query_size))
            indices.extend(new)
            seeds = SeedBundle.for_round(
                replicate=42, dataset="cifar10", framework="ssl_embedding",
                method=method, round_id=round_id,
            )
            rounds.append({
                "round": round_id, "query_size": query_size,
                "cumulative_budget": len(indices), "new_indices": new,
                "selected_indices": indices.copy(),
                "seeds": {name: getattr(seeds, name) for name in (
                    "replicate", "clustering", "selector", "training", "dataloader",
                )},
                "trained_epochs": config["evaluation"]["epochs"],
                "test_loss": 0.9, "test_accuracy": 0.3 + 0.1 * round_id,
                "selection_diagnostics": {
                    "nearest_distance_mean": 1.0, "nearest_distance_p95": 2.0,
                    "nearest_distance_max": 3.0, "selected_pairwise_cosine_mean": 0.2,
                    "selected_typicality_mean": 2.0,
                },
                "method_metadata": {},
            })
        payload = build_run_artifact(
            effective_config=build_effective_config(
                config, method=method, replicate_seed=42, framework="ssl_embedding",
            ),
            environment={
                "git_commit": "a" * 40, "git_dirty": False, "python_version": "3.11.9",
                "platform": "synthetic-test", "packages": {"torch": "test"},
                "device": "cpu", "cuda_runtime": None, "deterministic_algorithms": True,
                "cublas_workspace_config": None,
                "checkpoint_path": str(Path(config["representation"]["checkpoint_path"]).resolve()),
                "checkpoint_sha256": config["representation"]["weights_sha256"],
            },
            rounds=rounds,
            timings={"total_seconds": 3.0, "round_seconds": [1.0, 1.0],
                     "selector_seconds": [0.1, 0.2]},
        )
        (root / "runs" / f"{payload['run_id']}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8",
        )
    return root


class FakeTask:
    TaskTypes = SimpleNamespace(data_processing="data_processing")
    events: list = []
    failure = False
    active = None
    offline = False

    @classmethod
    def current_task(cls):
        return cls.active

    @classmethod
    def set_offline(cls, *, offline_mode):
        cls.offline = offline_mode
        cls.events.append(("offline", offline_mode))

    @classmethod
    def set_random_seed(cls, value):
        cls.events.append(("random_seed", value))

    @classmethod
    def is_offline(cls):
        return cls.offline

    @classmethod
    def init(cls, **kwargs):
        cls.events.append(("init", copy.deepcopy(kwargs)))
        assert os.environ["CLEARML_OFFLINE_MODE"] == "1"
        cls.active = cls()
        return cls.active

    def set_parameters_as_dict(self, parameters):
        self.events.append(("parameters", copy.deepcopy(parameters)))

    def set_comment(self, comment):
        self.events.append(("comment", comment))

    def upload_artifact(self, **kwargs):
        content = kwargs["serialization_function"](kwargs["artifact_object"])
        self.events.append(("artifact", kwargs["name"], content, kwargs["metadata"]))
        assert kwargs["wait_on_upload"] is True
        assert kwargs["auto_pickle"] is False
        return not self.failure

    def get_logger(self):
        return self

    def report_scalar(self, **kwargs):
        self.events.append(("scalar", kwargs))

    def get_offline_mode_folder(self):
        return Path(os.environ["CLEARML_CACHE_DIR"]) / "offline" / "fake-session"

    def mark_failed(self, **kwargs):
        self.events.append(("failed", kwargs))

    def close(self):
        self.events.append(("close",))
        type(self).active = None


@pytest.fixture(autouse=True)
def reset_fake_sdk():
    FakeTask.events = []
    FakeTask.failure = False
    FakeTask.active = None
    FakeTask.offline = False


def test_manifest_binds_exact_bytes_and_marks_partial_grid(canonical_root):
    snapshot = build_export_snapshot(canonical_root)
    assert snapshot == build_export_snapshot(canonical_root)
    manifest = json.loads(snapshot.manifest_json)
    assert manifest["grid_complete"] is True
    assert manifest["expected_runs"] == manifest["exported_runs"] == 2
    assert manifest["claim_readiness_assessed"] is False
    for saved, record in zip(snapshot.artifacts, manifest["runs"], strict=True):
        assert record["sha256"] == hashlib.sha256(saved.content).hexdigest()
        assert saved.content == (canonical_root / saved.relative_path).read_bytes()
        assert record["rounds"][0]["seeds"]["replicate"] == 42
    next((canonical_root / "runs").glob("*.json")).unlink()
    partial = json.loads(build_export_snapshot(canonical_root).manifest_json)
    assert partial["grid_complete"] is False
    assert partial["exported_runs"] == 1
    assert len(partial["missing_runs"]) == 1


def test_snapshot_rejects_invalid_schema_before_sdk_use(canonical_root):
    path = next((canonical_root / "runs").glob("*.json"))
    payload = json.loads(path.read_bytes())
    payload["rounds"][0]["test_accuracy"] = 1.1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="test_accuracy exceeds one"):
        build_export_snapshot(canonical_root)
    assert FakeTask.events == []


def test_manifest_only_never_imports_clearml(canonical_root, tmp_path, monkeypatch):
    def forbid_sdk_import(*_args, **_kwargs):
        raise AssertionError("manifest-only path must not import SDK")

    monkeypatch.setattr("src.tracking.importlib.import_module", forbid_sdk_import)
    output = tmp_path / "export.json"
    main(["--root", str(canonical_root), "--manifest", str(output)])
    assert json.loads(output.read_bytes())["grid_complete"] is True
    assert FakeTask.events == []
    before = output.read_bytes()
    main(["--root", str(canonical_root), "--manifest", str(output)])
    assert output.read_bytes() == before


def test_manifest_preserves_supplied_audit_without_claiming_readiness(canonical_root, tmp_path):
    audit = tmp_path / "audit.json"
    audit.write_text('{"inferential_status": "exploratory"}', encoding="utf-8")
    snapshot = build_export_snapshot(canonical_root, integrity_audit=audit)
    manifest = json.loads(snapshot.manifest_json)
    assert manifest["supplied_integrity_audit"]["report"]["inferential_status"] == "exploratory"
    assert manifest["supplied_integrity_audit"]["sha256"] == hashlib.sha256(audit.read_bytes()).hexdigest()
    assert manifest["claim_readiness_assessed"] is False


def test_offline_export_preserves_rng_and_sources(canonical_root, tmp_path, monkeypatch):
    snapshot = build_export_snapshot(canonical_root)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state().clone()
    monkeypatch.setenv("CLEARML_OFFLINE_MODE", "original")
    exported = export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)
    assert len(exported) == 2
    assert FakeTask.events[:2] == [("offline", True), ("random_seed", None)]
    assert os.environ["CLEARML_OFFLINE_MODE"] == "original"
    assert random.getstate() == python_rng
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_rng[0]
    assert np.array_equal(after_numpy[1], numpy_rng[1])
    assert after_numpy[2:] == numpy_rng[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    verify_export_sources(snapshot)
    init_options = [event[1] for event in FakeTask.events if event[0] == "init"]
    for options in init_options:
        for key in ("auto_connect_arg_parser", "auto_connect_frameworks", "auto_connect_streams",
                    "auto_resource_monitoring", "reuse_last_task_id", "continue_last_task",
                    "output_uri", "deferred_init"):
            assert options[key] is False
        assert "post-run-copy" in options["tags"]
    artifacts = [event for event in FakeTask.events if event[0] == "artifact"]
    assert len(artifacts) == 4
    assert artifacts[0][2] == snapshot.artifacts[0].content
    scalar_steps = {event[1]["iteration"] for event in FakeTask.events if event[0] == "scalar"}
    assert scalar_steps == {10, 20}


def test_source_mutation_fails_before_initializing_sdk(canonical_root, tmp_path):
    snapshot = build_export_snapshot(canonical_root)
    (canonical_root / snapshot.artifacts[0].relative_path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)
    assert FakeTask.events == []


def test_sdk_failure_marks_failed_closes_and_keeps_sources(canonical_root, tmp_path):
    snapshot = build_export_snapshot(canonical_root)
    FakeTask.failure = True
    with pytest.raises(RuntimeError, match="artifact export failed"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)
    assert any(event[0] == "failed" for event in FakeTask.events)
    assert FakeTask.events[-1] == ("close",)
    verify_export_sources(snapshot)


def test_active_task_is_rejected(canonical_root, tmp_path):
    snapshot = build_export_snapshot(canonical_root)
    FakeTask.active = object()
    with pytest.raises(RuntimeError, match="separate process"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)
    assert FakeTask.events == []


def test_absent_optional_sdk_has_clear_error(canonical_root, tmp_path, monkeypatch):
    snapshot = build_export_snapshot(canonical_root)

    def missing_sdk(_name):
        raise ModuleNotFoundError("clearml is absent", name="clearml")

    monkeypatch.setattr("src.tracking.importlib.import_module", missing_sdk)
    with pytest.raises(RuntimeError, match="optional tracking extra"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk")


def test_sdk_must_confirm_offline_before_init(canonical_root, tmp_path, monkeypatch):
    snapshot = build_export_snapshot(canonical_root)
    monkeypatch.setattr(FakeTask, "is_offline", lambda: False)
    with pytest.raises(RuntimeError, match="did not enter offline mode"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)
    assert not any(event[0] == "init" for event in FakeTask.events)


def test_source_mutation_during_export_is_detected(canonical_root, tmp_path, monkeypatch):
    snapshot = build_export_snapshot(canonical_root)
    original_close = FakeTask.close

    def close_and_mutate(self):
        original_close(self)
        (canonical_root / snapshot.artifacts[0].relative_path).write_bytes(b"changed")

    monkeypatch.setattr(FakeTask, "close", close_and_mutate)
    with pytest.raises(ValueError, match="source changed"):
        export_clearml_offline(snapshot, cache_dir=tmp_path / "sdk", task_class=FakeTask)


def test_changed_manifest_is_never_overwritten(canonical_root, tmp_path):
    snapshot = build_export_snapshot(canonical_root)
    output = tmp_path / "manifest.json"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to replace"):
        write_export_manifest(snapshot, output)
    assert output.read_bytes() == b"existing"


def test_offline_cli_requires_explicit_cache_and_protects_runs(canonical_root, tmp_path):
    with pytest.raises(SystemExit) as missing_cache:
        main(["--root", str(canonical_root), "--manifest", str(tmp_path / "m.json"), "--offline"])
    assert missing_cache.value.code == 2
    with pytest.raises(SystemExit) as unsafe_manifest:
        main(["--root", str(canonical_root), "--manifest", str(canonical_root / "runs" / "m.json")])
    assert unsafe_manifest.value.code == 2
