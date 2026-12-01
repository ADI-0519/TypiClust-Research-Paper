from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

import scripts.run_registered_study as runner
from src.artifacts import build_effective_config, build_run_id, config_digest
from src.config import load_configurations


@pytest.fixture
def study_files(tmp_path, monkeypatch):
    original = Path(__file__).parents[1] / "configs" / "protocol_v2_pilot.yaml"
    config = yaml.safe_load(original.read_text(encoding="utf-8"))
    config["experiment"]["methods"] = ["random", "tpcrp"]
    config["experiment"]["replicate_seeds"] = [700, 701]
    config["experiment"]["primary_comparison"] = {
        "method_a": "tpcrp", "method_b": "random", "cumulative_budget": 10,
        "metric": "test_accuracy",
    }
    config["output"]["root"] = str(tmp_path / "output")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"configs": ["config.yaml"]}), encoding="utf-8")
    seal = tmp_path / "registration.json"
    seal.write_text(json.dumps({
        "code_revision": "a" * 40,
        "configs": [{
            "config_path": "config.yaml", "config_sha256": config_digest(config),
            "checkpoint_sha256": config["representation"]["weights_sha256"],
        }],
        "runtime": {
            "python_version": "test-python", "platform": "test-platform",
            "device": "cuda:test-device", "cuda_runtime": "test-cuda",
            "cublas_workspace_config": ":4096:8",
            "packages": {"torch": "test-version"},
        },
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return {"study_path": study, "registration_path": seal, "repository_root": tmp_path}


@pytest.fixture
def fake_execution(monkeypatch):
    events = []
    state = {
        "fail_verify": None, "fail_run": None, "skip": set(), "plan_mutation": None,
        "artifact_payloads": {}, "provenance_overrides": {}, "after_run": None,
    }

    def verify(command, **kwargs):
        count = 1 + sum(event[0] == "verify" for event in events)
        events.append(("verify", count, command, kwargs))
        assert command[1:4] == ["-B", "-m", "scripts.register_study"]
        assert command[-1] == "--verify"
        assert kwargs["check"] is True
        if count == state["fail_verify"]:
            raise subprocess.CalledProcessError(1, command, stderr="seal changed")
        return subprocess.CompletedProcess(command, 0, stdout="verified", stderr="")

    def grid(*, config_path, method=None, seed=None, dry_run=False):
        config = load_configurations(config_path)
        pairs = [
            (candidate_method, candidate_seed)
            for candidate_seed in config["experiment"]["replicate_seeds"]
            for candidate_method in config["experiment"]["methods"]
            if (method is None or method == candidate_method)
            and (seed is None or seed == candidate_seed)
        ]
        records = []
        for candidate_method, candidate_seed in pairs:
            run_id = build_run_id(build_effective_config(
                config, method=candidate_method, replicate_seed=candidate_seed,
                framework=config["evaluation"]["framework"],
            ))
            status = "skipped" if (candidate_method, candidate_seed) in state["skip"] else (
                "planned" if dry_run else "completed"
            )
            artifact_path = Path(config["output"]["root"]) / "runs" / f"{run_id}.json"
            records.append({
                "run_id": run_id, "method": candidate_method, "seed": candidate_seed,
                "framework": config["evaluation"]["framework"],
                "artifact_path": str(artifact_path),
                "status": status,
            })
            if status != "planned":
                environment = {
                    "git_commit": "a" * 40, "git_dirty": False,
                    "checkpoint_sha256": config["representation"]["weights_sha256"],
                    "python_version": "test-python", "platform": "test-platform",
                    "device": "cuda:test-device", "cuda_runtime": "test-cuda",
                    "cublas_workspace_config": ":4096:8",
                    "packages": {"torch": "test-version"},
                    **state["provenance_overrides"].get((candidate_method, candidate_seed), {}),
                }
                state["artifact_payloads"][str(artifact_path)] = {
                    "run_id": run_id,
                    "config_digest": config_digest(build_effective_config(
                        config, method=candidate_method, replicate_seed=candidate_seed,
                        framework=config["evaluation"]["framework"],
                    )),
                    "environment": environment,
                }
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                artifact_path.write_text("synthetic artifact", encoding="utf-8")
        events.append(("plan" if dry_run else "run", pairs))
        if not dry_run and pairs[0] == state["fail_run"]:
            raise RuntimeError("synthetic model failure")
        if dry_run and state["plan_mutation"]:
            state["plan_mutation"](records)
        if not dry_run and state["after_run"]:
            state["after_run"]()
        return records

    monkeypatch.setattr(runner.subprocess, "run", verify)
    monkeypatch.setattr(runner, "run_experiment_grid", grid)
    monkeypatch.setattr(runner, "read_artifact", lambda path: state["artifact_payloads"][str(path)])
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    return events, state


def test_seal_failure_blocks_planning(study_files, fake_execution):
    events, state = fake_execution
    state["fail_verify"] = 1
    with pytest.raises(RuntimeError, match="seal verification failed.*seal changed"):
        runner.run_registered_study(**study_files)
    assert [event[0] for event in events] == ["verify"]


def test_dry_run_plans_all_jobs_without_cuda_or_model(study_files, fake_execution, monkeypatch):
    events, _state = fake_execution

    def forbidden_cuda():
        raise AssertionError("dry-run queried CUDA")

    monkeypatch.setattr(runner.torch.cuda, "is_available", forbidden_cuda)
    records = runner.run_registered_study(**study_files, dry_run=True)
    assert [(record["method"], record["seed"]) for record in records] == [
        ("random", 700), ("tpcrp", 700), ("random", 701), ("tpcrp", 701),
    ]
    assert all(record["status"] == "planned" for record in records)
    assert [event[0] for event in events] == ["verify", "plan"]


def test_real_run_requires_cuda_before_planning(study_files, fake_execution, monkeypatch):
    events, _state = fake_execution
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        runner.run_registered_study(**study_files)
    assert [event[0] for event in events] == ["verify"]


def test_verifies_each_job_and_reports_completed_and_skipped(
    study_files, fake_execution, capsys,
):
    events, state = fake_execution
    state["skip"] = {("random", 700)}
    records = runner.run_registered_study(**study_files)
    assert [record["status"] for record in records] == [
        "skipped", "completed", "completed", "completed",
    ]
    assert [event[0] for event in events] == ["verify", "plan"] + ["verify", "run", "verify"] * 4
    output = capsys.readouterr().out
    assert output.index("[starting] 1/4") < output.index("[skipped] 1/4")
    assert "[completed] 4/4" in output


def test_model_failure_stops_without_outcome_based_job_selection(study_files, fake_execution, capsys):
    events, state = fake_execution
    state["fail_run"] = ("tpcrp", 700)
    with pytest.raises(RuntimeError, match="synthetic model failure"):
        runner.run_registered_study(**study_files)
    assert [event[1] for event in events if event[0] == "run"] == [
        [("random", 700)], [("tpcrp", 700)],
    ]
    assert "[failed] 2/4" in capsys.readouterr().out
    assert json.loads(study_files["study_path"].read_text())["configs"] == ["config.yaml"]


def test_changed_seal_before_next_job_blocks_that_job(study_files, fake_execution):
    events, state = fake_execution
    state["fail_verify"] = 4
    with pytest.raises(RuntimeError, match="seal verification failed"):
        runner.run_registered_study(**study_files)
    assert [event[1] for event in events if event[0] == "run"] == [[("random", 700)]]


@pytest.mark.parametrize("override,message", [
    ({"git_commit": "b" * 40}, "code revision"),
    ({"git_dirty": True}, "dirty worktree"),
    ({"checkpoint_sha256": "b" * 64}, "checkpoint"),
    ({"device": "cuda:another-device"}, "runtime device"),
    ({"packages": {"torch": "different-version"}}, "packages"),
    ({"cublas_workspace_config": ":16:8"}, "cublas_workspace_config"),
])
def test_invalid_resumed_provenance_blocks_all_new_execution(
    study_files, fake_execution, override, message,
):
    events, state = fake_execution
    state["skip"] = {("tpcrp", 701)}
    state["provenance_overrides"][("tpcrp", 701)] = override
    with pytest.raises(ValueError, match=message):
        runner.run_registered_study(**study_files)
    assert not any(event[0] == "run" for event in events)


def test_newly_completed_artifact_provenance_is_checked(study_files, fake_execution):
    events, state = fake_execution
    state["provenance_overrides"][("random", 700)] = {"git_dirty": True}
    with pytest.raises(ValueError, match="dirty worktree"):
        runner.run_registered_study(**study_files)
    assert [event[1] for event in events if event[0] == "run"] == [[("random", 700)]]


@pytest.mark.parametrize("failed_verification,completed_before_failure", [(3, 0), (9, 3)])
def test_mid_job_and_final_job_seal_mutation_blocks_completion_output(
    study_files, fake_execution, capsys, failed_verification, completed_before_failure,
):
    _events, state = fake_execution
    state["fail_verify"] = failed_verification
    with pytest.raises(RuntimeError, match="seal verification failed"):
        runner.run_registered_study(**study_files)
    output = capsys.readouterr().out
    assert output.count("[completed]") == completed_before_failure
    assert "[failed]" in output


def test_replacement_of_registration_bytes_is_detected(study_files, fake_execution):
    _events, state = fake_execution
    state["after_run"] = lambda: study_files["registration_path"].write_bytes(b"replaced seal")
    with pytest.raises(RuntimeError, match="seal bytes changed"):
        runner.run_registered_study(**study_files)


def test_invalid_runner_plan_is_rejected(study_files, fake_execution):
    events, state = fake_execution
    state["plan_mutation"] = lambda records: records.pop()
    with pytest.raises(ValueError, match="runner plan disagrees"):
        runner.run_registered_study(**study_files, dry_run=True)
    assert not any(event[0] == "run" for event in events)


def test_duplicate_configs_are_rejected(study_files, fake_execution):
    study_files["study_path"].write_text(
        json.dumps({"configs": ["config.yaml", "config.yaml"]}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate registered config"):
        runner.run_registered_study(**study_files, dry_run=True)


def test_rejects_execution_from_another_working_directory(study_files, fake_execution, monkeypatch):
    events, _state = fake_execution
    monkeypatch.chdir(study_files["repository_root"].parent)
    with pytest.raises(RuntimeError, match="repository root"):
        runner.run_registered_study(**study_files)
    assert events == []
