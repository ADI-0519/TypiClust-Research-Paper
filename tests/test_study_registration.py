from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import src.study_registration as registration_module
from src.artifacts import config_digest, file_sha256
from src.cache_integrity import embedding_cache_inputs, publish_embedding_cache
from src.representations import representation_cache_path
from src.study_registration import register_study, verify_registration


@pytest.fixture
def study_inputs(monkeypatch, tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    names = []
    for backend, template in (
        ("simclr", "protocol_v2_confirmation.yaml"),
        ("dinov2", "protocol_v2_dinov2.yaml"),
    ):
        config = yaml.safe_load((project_root / "configs" / template).read_text(encoding="utf-8"))
        config["experiment"]["methods"] = ["tpcrp", "tpcrp_ccfl"]
        config["experiment"]["replicate_seeds"] = [52, 53]
        config["output"]["root"] = f"results/fresh_{backend}"
        checkpoint = tmp_path / "checkpoints" / f"{backend}.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(f"frozen-{backend}-weights".encode())
        support = (
            checkpoint.with_suffix(".pt.manifest.json")
            if backend == "simclr"
            else checkpoint.parent / "config.json"
        )
        support.write_text("{}", encoding="utf-8")
        config["representation"]["checkpoint_path"] = checkpoint.relative_to(tmp_path).as_posix()
        config["representation"]["weights_sha256"] = file_sha256(checkpoint)
        name = f"configs/{backend}.yaml"
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_text(yaml.safe_dump(config), encoding="utf-8")
        names.append(name)
    plan = {
        "schema": "typiclust-independent-confirmation-v1",
        "study_id": "fresh-study-test",
        "status": "prepared_not_executed",
        "configs": names,
        "prior_exposed_seeds": list(range(42, 52)),
        "replicate_seeds": [52, 53],
        "expected_replicates": 2,
        "primary": {
            "representation": "simclr",
            "method_a": "tpcrp_ccfl",
            "method_b": "tpcrp",
            "cumulative_budget": 10,
            "metric": "test_accuracy",
        },
        "stopping_rule": "complete_fixed_grid",
        "uncertainty_scope": "Conditional on fixed data and representation.",
    }
    plan_path = tmp_path / "specs" / "study.json"
    plan_path.parent.mkdir()
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    monkeypatch.setattr(
        registration_module,
        "attest_cifar10_files",
        lambda _root: {"schema": "cifar10-consumed-files-v1", "files": [{"sha256": "c" * 64}]},
    )
    monkeypatch.setattr(
        registration_module,
        "collect_git_state",
        lambda: {"git_commit": "a" * 40, "git_dirty": False},
    )
    monkeypatch.setattr(
        registration_module,
        "runtime_fingerprint",
        lambda: {
            "python_version": "3.11.9",
            "platform": "test-platform",
            "packages": {"torch": "2.8.0+cu128"},
            "device": "cuda:test-gpu",
            "cuda_runtime": "12.8",
            "cublas_workspace_config": ":4096:8",
        },
    )
    return {
        "root": tmp_path,
        "plan": plan_path,
        "output": tmp_path / "results" / "study_fresh" / "registration.json",
    }


def _register(inputs):
    return register_study(inputs["plan"], inputs["output"], repository_root=inputs["root"])


def _verify(inputs):
    return verify_registration(inputs["plan"], inputs["output"], repository_root=inputs["root"])


def _change_plan(inputs, mutate) -> None:
    plan = json.loads(inputs["plan"].read_text(encoding="utf-8"))
    mutate(plan)
    inputs["plan"].write_text(json.dumps(plan), encoding="utf-8")


def _change_config(inputs, mutate, *, backend="simclr") -> None:
    path = inputs["root"] / "configs" / f"{backend}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(config)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def test_local_freeze_records_actual_inputs_and_verifies(study_inputs) -> None:
    seal = _register(study_inputs)
    assert seal["local_freeze_only"] is True
    assert "not an externally registered" in seal["qualification"]
    assert seal["code_revision"] == "a" * 40
    assert seal["study_plan_sha256"] == file_sha256(study_inputs["plan"])
    assert seal["replicate_seeds"] == [52, 53]
    for config_record in seal["configs"]:
        config = yaml.safe_load(
            (study_inputs["root"] / config_record["config_path"]).read_text(encoding="utf-8")
        )
        assert config_record["config_sha256"] == config_digest(config)
        assert config_record["checkpoint_sha256"] == file_sha256(
            study_inputs["root"] / config_record["checkpoint_path"]
        )
    assert _verify(study_inputs) == seal


def test_registration_refuses_dirty_code_and_never_creates_seal(monkeypatch, study_inputs) -> None:
    monkeypatch.setattr(
        registration_module,
        "collect_git_state",
        lambda: {"git_commit": "a" * 40, "git_dirty": True},
    )
    with pytest.raises(ValueError, match="clean Git worktree"):
        _register(study_inputs)
    assert not study_inputs["output"].exists()


def test_local_registration_refuses_overwrite(study_inputs) -> None:
    _register(study_inputs)
    before = study_inputs["output"].read_bytes()
    with pytest.raises(FileExistsError):
        _register(study_inputs)
    assert study_inputs["output"].read_bytes() == before


@pytest.mark.parametrize("directory", ["runs", "reports"])
def test_local_registration_refuses_preexisting_scientific_outputs(study_inputs, directory) -> None:
    output = study_inputs["root"] / "results" / "fresh_simclr" / directory
    output.mkdir(parents=True)
    (output / "exposed.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="scientific run artifacts already exist"):
        _register(study_inputs)


def test_registration_rejects_reused_and_unrecorded_prior_seeds(study_inputs) -> None:
    _change_plan(study_inputs, lambda plan: plan.__setitem__("replicate_seeds", [42, 53]))
    with pytest.raises(ValueError, match="previously exposed"):
        _register(study_inputs)
    _change_plan(study_inputs, lambda plan: plan.__setitem__("prior_exposed_seeds", [42]))
    with pytest.raises(ValueError, match="all known exposed"):
        _register(study_inputs)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda plan: plan.__setitem__("expected_replicates", 3), "expected_replicates"),
        (lambda plan: plan.__setitem__("stopping_rule", "stop_when_significant"), "stopping_rule"),
        (lambda plan: plan["primary"].__setitem__("representation", "absent"), "exactly one primary"),
        (lambda plan: plan.__setitem__("configs", ["../external.yaml"]), "relative path"),
    ],
)
def test_registration_rejects_invalid_plan(study_inputs, mutate, message) -> None:
    _change_plan(study_inputs, mutate)
    with pytest.raises(ValueError, match=message):
        _register(study_inputs)


def test_registration_requires_complete_seed_equality(study_inputs) -> None:
    _change_config(
        study_inputs, lambda config: config["experiment"].__setitem__("replicate_seeds", [52])
    )
    with pytest.raises(ValueError, match="complete study cohort"):
        _register(study_inputs)


def test_registration_requires_same_methods_and_budget_schedule(study_inputs) -> None:
    _change_config(
        study_inputs,
        lambda config: config["experiment"]["methods"].append("random"),
        backend="dinov2",
    )
    with pytest.raises(ValueError, match="same methods, budgets"):
        _register(study_inputs)


def test_registration_rejects_different_acquisition_schedule(study_inputs) -> None:
    _change_config(
        study_inputs,
        lambda config: config["selection"].__setitem__("round_query_sizes", [10, 10]),
        backend="dinov2",
    )
    with pytest.raises(ValueError, match="same methods, budgets"):
        _register(study_inputs)


def test_registration_requires_checkpoint_bytes_to_match_config(study_inputs) -> None:
    (study_inputs["root"] / "checkpoints" / "simclr.pt").write_bytes(b"modified weights")
    with pytest.raises(ValueError, match="actual checkpoint hash"):
        _register(study_inputs)


def test_verify_allows_ignored_scientific_outputs_without_rewriting(study_inputs) -> None:
    _register(study_inputs)
    before = study_inputs["output"].read_bytes()
    output = study_inputs["root"] / "results" / "fresh_simclr" / "runs"
    output.mkdir(parents=True)
    (output / "new-result.json").write_text("{}", encoding="utf-8")
    _verify(study_inputs)
    assert study_inputs["output"].read_bytes() == before


def test_verify_rejects_code_revision_change(monkeypatch, study_inputs) -> None:
    _register(study_inputs)
    monkeypatch.setattr(
        registration_module,
        "collect_git_state",
        lambda: {"git_commit": "b" * 40, "git_dirty": False},
    )
    with pytest.raises(ValueError, match="code_revision changed"):
        _verify(study_inputs)


def test_verify_rejects_dirty_worktree(monkeypatch, study_inputs) -> None:
    _register(study_inputs)
    monkeypatch.setattr(
        registration_module,
        "collect_git_state",
        lambda: {"git_commit": "a" * 40, "git_dirty": True},
    )
    with pytest.raises(ValueError, match="clean Git worktree"):
        _verify(study_inputs)


def test_verify_rejects_runtime_drift(monkeypatch, study_inputs) -> None:
    _register(study_inputs)
    current = registration_module.runtime_fingerprint()
    current["packages"]["torch"] = "different-build"
    monkeypatch.setattr(registration_module, "runtime_fingerprint", lambda: current)
    with pytest.raises(ValueError, match="runtime changed"):
        _verify(study_inputs)


def test_verify_rejects_plan_byte_change(study_inputs) -> None:
    _register(study_inputs)
    with study_inputs["plan"].open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="study_plan_sha256 changed"):
        _verify(study_inputs)


def test_verify_rejects_config_semantics_change(study_inputs) -> None:
    _register(study_inputs)
    _change_config(study_inputs, lambda config: config["evaluation"].__setitem__("epochs", 61))
    with pytest.raises(ValueError, match="configs changed"):
        _verify(study_inputs)


def test_verify_rejects_changed_checkpoint_bytes(study_inputs) -> None:
    _register(study_inputs)
    (study_inputs["root"] / "checkpoints" / "simclr.pt").write_bytes(b"new weights")
    with pytest.raises(ValueError, match="actual checkpoint hash"):
        _verify(study_inputs)


def test_verify_rejects_changed_representation_support_file(study_inputs) -> None:
    _register(study_inputs)
    (study_inputs["root"] / "checkpoints" / "config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="configs changed"):
        _verify(study_inputs)


def test_verify_rejects_changed_dataset_manifest(monkeypatch, study_inputs) -> None:
    _register(study_inputs)
    monkeypatch.setattr(
        registration_module,
        "attest_cifar10_files",
        lambda _root: {"schema": "cifar10-consumed-files-v1", "files": [{"sha256": "d" * 64}]},
    )
    with pytest.raises(ValueError, match="configs changed|datasets changed"):
        _verify(study_inputs)


def test_verify_checks_new_embedding_cache_bytes(study_inputs) -> None:
    import numpy as np

    seal = _register(study_inputs)
    config = yaml.safe_load(
        (study_inputs["root"] / "configs" / "simclr.yaml").read_text(encoding="utf-8")
    )
    representation = config["representation"]
    path = representation_cache_path(
        study_inputs["root"] / config["output"]["root"] / "cache" / "embeddings",
        dataset="cifar10", split="train", representation=representation,
        checkpoint_sha256=representation["weights_sha256"],
    )
    inputs = embedding_cache_inputs(
        representation=representation, split="train", dataloader_seed=representation["embedding_seed"],
        dataset_manifest=seal["datasets"][0]["manifest"],
        representation_support_files=seal["configs"][0]["representation_support_files"],
        code_revision=seal["code_revision"], runtime=seal["runtime"],
    )
    publish_embedding_cache(path, np.ones((3, 4), dtype=np.float32), inputs)
    _verify(study_inputs)
    encoded = bytearray(path.read_bytes())
    encoded[-1] ^= 1
    path.write_bytes(encoded)
    with pytest.raises(ValueError, match="content hash mismatch"):
        _verify(study_inputs)


def test_registration_rejects_duplicate_json_fields(study_inputs) -> None:
    text = study_inputs["plan"].read_text(encoding="utf-8")
    study_inputs["plan"].write_text(text[:-1] + ', "study_id": "ambiguous"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        _register(study_inputs)


def test_real_registration_cli_rejects_dirty_code_without_a_seal(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    output = tmp_path / "must-not-exist.json"
    invocation = (
        "from unittest.mock import patch\n"
        "from scripts.register_study import main\n"
        "with patch('src.study_registration.collect_git_state', "
        "return_value={'git_commit': 'a' * 40, 'git_dirty': True}):\n"
        "    main()\n"
    )
    result = subprocess.run(
        [
            sys.executable, "-B", "-c", invocation,
            "--study", "specs/002-independent-confirmation/study.json",
            "--output", str(output),
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "clean Git worktree" in result.stderr
    assert not output.exists()


def test_real_registration_cli_rejects_an_unrelated_working_tree(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    output = tmp_path / "must-not-exist.json"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(project_root)
    result = subprocess.run(
        [
            sys.executable, "-B", "-m", "scripts.register_study",
            "--study", str(project_root / "specs/002-independent-confirmation/study.json"),
            "--output", str(output),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "repository root" in result.stderr
    assert not output.exists()
