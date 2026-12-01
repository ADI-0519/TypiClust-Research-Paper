"""Mocked report orchestration; no models, GPU, SDK or cloud connections."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import finalize_study as finalizer
from src.artifacts import config_digest
from src.config import load_configurations


@pytest.fixture
def campaign(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    template = load_configurations(
        Path(__file__).resolve().parents[1] / "configs/protocol_v2_confirmation.yaml"
    )
    runtime = {
        "python_version": "3.12.0", "platform": "test-platform", "device": "cpu:test",
        "cuda_runtime": None, "packages": {"numpy": "test-version"},
        "cublas_workspace_config": None,
    }
    configs = {}
    artifact_sets = {}
    sealed_configs = []
    output_roots = []
    for index in range(2):
        config = copy.deepcopy(template)
        config["output"]["root"] = f"results/grid{index}"
        config["experiment"]["replicate_seeds"] = [52, 53]
        config["experiment"]["methods"] = [
            "tpcrp", "tpcrp_ccfl", "ccfl_unweighted", "tpc_centroid",
        ]
        config["representation"]["weights_sha256"] = f"{index + 1:064x}"
        config_name = f"config{index}.yaml"
        (tmp_path / config_name).write_text(json.dumps(config), encoding="utf-8")
        configs[config_name] = config
        output_root = tmp_path / config["output"]["root"]
        output_roots.append(output_root)
        (output_root / "runs").mkdir(parents=True)
        environment = {
            **runtime, "git_dirty": False, "git_commit": "a" * 40,
            "checkpoint_sha256": config["representation"]["weights_sha256"],
        }
        artifacts = []
        for method in config["experiment"]["methods"]:
            for seed in config["experiment"]["replicate_seeds"]:
                run_id = f"fixture-{method}-{seed}"
                artifact = {
                    "run_id": run_id,
                    "effective_config": {"run": {"method": method, "replicate_seed": seed}},
                    "environment": copy.deepcopy(environment),
                }
                artifacts.append(artifact)
                (output_root / "runs" / f"{run_id}.json").write_text(
                    json.dumps(artifact), encoding="utf-8",
                )
        artifact_sets[output_root] = artifacts
        sealed_configs.append({
            "config_path": config_name, "config_sha256": config_digest(config),
            "output_root": config["output"]["root"],
            "checkpoint_sha256": config["representation"]["weights_sha256"],
        })
    study_path, registration_path = tmp_path / "study.json", tmp_path / "seal.json"
    study_path.write_text(
        json.dumps({"configs": list(configs), "replicate_seeds": [52, 53]}), encoding="utf-8",
    )
    registration_path.write_text(json.dumps({
        "configs": sealed_configs, "runtime": runtime, "code_revision": "a" * 40,
        "study_id": "mocked-complete-grid",
    }), encoding="utf-8")

    def load_artifacts(path: Path):
        config = next(value for value in configs.values() if tmp_path / value["output"]["root"] == path)
        return artifact_sets[path], config

    calls = []

    def run(command, **kwargs):
        calls.append((list(command), kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(finalizer, "load_validated_artifacts", load_artifacts)
    monkeypatch.setattr(finalizer.subprocess, "run", run)
    return {
        "root": tmp_path, "study": study_path, "seal": registration_path,
        "configs": configs, "artifacts": artifact_sets, "outputs": output_roots,
        "calls": calls, "run": run,
    }


def _finish(campaign):
    return finalizer.finalize_study(
        study_path=campaign["study"], registration_path=campaign["seal"],
        repository_root=campaign["root"],
    )


def _modules(campaign):
    return [command[3] for command, _kwargs in campaign["calls"]]


def test_complete_grid_invokes_every_report_once_per_root_and_verifies_seal_twice(campaign):
    records = _finish(campaign)
    report_modules = [
        "scripts.aggregate_results", "scripts.run_stats", "scripts.make_plots",
        "scripts.generate_cv_evidence", "scripts.audit_confirmation",
        "scripts.analyze_mechanism", "scripts.export_clearml",
    ]
    assert _modules(campaign) == ["scripts.register_study", *report_modules, *report_modules,
                                  "scripts.register_study"]
    assert len(records) == 2
    for output_root, record in zip(campaign["outputs"], records, strict=True):
        assert record["status"] == "completed"
        assert record["phase"] == "final_seal_verified"
        assert record["completed_modules"] == report_modules
        journal = json.loads((output_root / "reports/finalization_state.json").read_text())
        assert journal["status"] == "completed"
        assert journal["expected_runs"] == 8
        assert len(journal["artifact_sha256_manifest"]) == 8
    for command, kwargs in campaign["calls"]:
        assert kwargs["cwd"] == campaign["root"]
        assert kwargs["check"] is True
        assert command[1:3] == ["-B", "-m"]
        assert "--offline" not in command
        if command[3] == "scripts.export_clearml":
            assert "--manifest" in command and "--integrity-audit" in command


@pytest.mark.parametrize("missing_method", [None, "tpc_centroid"])
def test_any_incomplete_grid_prevents_reports_for_both_roots(campaign, missing_method):
    second = campaign["outputs"][1]
    if missing_method is None:
        campaign["artifacts"][second].pop()
    else:
        campaign["artifacts"][second][:] = [
            artifact for artifact in campaign["artifacts"][second]
            if artifact["effective_config"]["run"]["method"] != missing_method
        ]
    with pytest.raises(ValueError, match="complete configured method/seed grid"):
        _finish(campaign)
    assert _modules(campaign) == ["scripts.register_study"]
    assert not any((root / "reports").exists() for root in campaign["outputs"])


def test_initial_seal_cli_mismatch_prevents_all_report_calls(campaign, monkeypatch):
    def reject(command, **kwargs):
        campaign["run"](command, **kwargs)
        raise subprocess.CalledProcessError(17, command)

    monkeypatch.setattr(finalizer.subprocess, "run", reject)
    with pytest.raises(RuntimeError, match="seal verification"):
        _finish(campaign)
    assert _modules(campaign) == ["scripts.register_study"]
    assert not any((root / "reports").exists() for root in campaign["outputs"])


@pytest.mark.parametrize("field,value", [
    ("git_commit", "c" * 40), ("checkpoint_sha256", "f" * 64),
    ("git_dirty", True), ("device", "unexpected-device"),
    ("cublas_workspace_config", ":4096:8"),
])
def test_artifact_provenance_must_match_seal_before_reporting(campaign, field, value):
    for artifact in campaign["artifacts"][campaign["outputs"][0]]:
        artifact["environment"][field] = value
    with pytest.raises(ValueError):
        _finish(campaign)
    assert _modules(campaign) == ["scripts.register_study"]
    assert not any((root / "reports").exists() for root in campaign["outputs"])


def test_report_failure_stops_and_retains_failed_phase_without_overwriting(campaign, monkeypatch):
    def fail_statistics(command, **kwargs):
        result = campaign["run"](command, **kwargs)
        if command[3] == "scripts.aggregate_results":
            (campaign["outputs"][0] / "reports/retained.csv").write_text("original-output")
        if command[3] == "scripts.run_stats":
            raise subprocess.CalledProcessError(8, command)
        return result

    monkeypatch.setattr(finalizer.subprocess, "run", fail_statistics)
    with pytest.raises(RuntimeError, match="scripts.run_stats exited 8"):
        _finish(campaign)
    assert _modules(campaign) == [
        "scripts.register_study", "scripts.aggregate_results", "scripts.run_stats",
    ]
    first_reports = campaign["outputs"][0] / "reports"
    journal = json.loads((first_reports / "finalization_state.json").read_text())
    assert journal["status"] == "failed" and journal["phase"] == "scripts.run_stats"
    assert journal["completed_modules"] == ["scripts.aggregate_results"]
    assert (first_reports / "retained.csv").read_text() == "original-output"
    assert not (campaign["outputs"][1] / "reports").exists()

    monkeypatch.setattr(finalizer.subprocess, "run", campaign["run"])
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _finish(campaign)
    assert (first_reports / "retained.csv").read_text() == "original-output"


def test_final_seal_mismatch_never_certifies_completion(campaign, monkeypatch):
    verifications = 0

    def reject_final_verification(command, **kwargs):
        nonlocal verifications
        result = campaign["run"](command, **kwargs)
        if command[3] == "scripts.register_study":
            verifications += 1
            if verifications == 2:
                raise subprocess.CalledProcessError(9, command)
        return result

    monkeypatch.setattr(finalizer.subprocess, "run", reject_final_verification)
    with pytest.raises(RuntimeError, match="seal verification"):
        _finish(campaign)
    assert verifications == 2
    for root in campaign["outputs"]:
        journal = json.loads((root / "reports/finalization_state.json").read_text())
        assert journal["status"] != "completed"


def test_canonical_mutation_during_reporting_stops_finalization(campaign, monkeypatch):
    def mutate(command, **kwargs):
        result = campaign["run"](command, **kwargs)
        if command[3] == "scripts.aggregate_results":
            artifact_file = next((campaign["outputs"][0] / "runs").glob("*.json"))
            artifact_file.write_text("modified-during-reporting")
        return result

    monkeypatch.setattr(finalizer.subprocess, "run", mutate)
    with pytest.raises(ValueError, match="canonical artifacts changed"):
        _finish(campaign)
    assert _modules(campaign) == ["scripts.register_study", "scripts.aggregate_results"]
    journal = json.loads(
        (campaign["outputs"][0] / "reports/finalization_state.json").read_text()
    )
    assert journal["status"] == "failed"
