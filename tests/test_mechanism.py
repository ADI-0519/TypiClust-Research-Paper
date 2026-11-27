from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml

import scripts.analyze_mechanism as analysis
from src.artifacts import build_effective_config, build_run_artifact
from src.protocol import SeedBundle


@pytest.fixture
def mechanism_root(tmp_path):
    config_path = Path(__file__).parents[1] / "configs" / "protocol_v2_pilot.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    methods = ["tpcrp_ccfl", "tpc_centroid", "ccfl_unweighted"]
    config["experiment"]["methods"] = methods
    config["experiment"]["replicate_seeds"] = [100, 101]
    config["selection"]["round_query_sizes"] = [2, 2]
    config["evaluation"]["framework"] = "fully_supervised"
    config["experiment"]["primary_comparison"] = {
        "method_a": "tpcrp_ccfl", "method_b": "tpc_centroid",
        "cumulative_budget": 2, "metric": "test_accuracy",
    }
    root = tmp_path / "artifacts"
    (root / "runs").mkdir(parents=True)
    for seed in [100, 101]:
        for method in methods:
            if method == "tpc_centroid":
                new_indices = [[1, 0], [2, 4]] if seed == 100 else [[0, 2], [1, 4]]
            else:
                new_indices = [[0, 1], [2, 3]]
            rounds, selected = [], []
            for round_id, new in enumerate(new_indices, 1):
                selected.extend(new)
                seeds = SeedBundle.for_round(
                    replicate=seed, dataset="cifar10", framework="fully_supervised",
                    method=method, round_id=round_id,
                )
                accuracy = 0.5 + 0.1 * round_id
                if method == "tpc_centroid":
                    accuracy -= 0.05 if seed == 100 else 0.02
                rounds.append({
                    "round": round_id, "query_size": 2,
                    "cumulative_budget": len(selected), "new_indices": new,
                    "selected_indices": selected.copy(),
                    "seeds": {key: getattr(seeds, key) for key in (
                        "replicate", "clustering", "selector", "training", "dataloader",
                    )},
                    "trained_epochs": config["evaluation"]["epochs"],
                    "test_loss": 0.9, "test_accuracy": accuracy,
                    "selection_diagnostics": {
                        "nearest_distance_mean": 1.0, "nearest_distance_p95": 2.0,
                        "nearest_distance_max": 3.0, "selected_pairwise_cosine_mean": 0.2,
                        "selected_typicality_mean": 2.0,
                    },
                    "method_metadata": {} if method == "tpc_centroid" else {
                        "ccfl_variant": method, **config["ccfl_variants"][method],
                    },
                })
            payload = build_run_artifact(
                effective_config=build_effective_config(
                    config, method=method, replicate_seed=seed, framework="fully_supervised",
                ),
                environment={
                    "git_commit": "a" * 40, "git_dirty": False,
                    "python_version": "3.11.9", "platform": "synthetic-test",
                    "packages": {"torch": "test"}, "device": "cpu", "cuda_runtime": None,
                    "deterministic_algorithms": True, "cublas_workspace_config": None,
                    "checkpoint_path": None, "checkpoint_sha256": None,
                },
                rounds=rounds, timings={
                    "total_seconds": 3.0, "round_seconds": [1.0, 1.0],
                    "selector_seconds": [0.1, 0.2],
                },
            )
            (root / "runs" / f"{payload['run_id']}.json").write_text(
                json.dumps(payload), encoding="utf-8",
            )
    return root


def test_exact_set_pairing_jaccard_accuracy_and_dependence(mechanism_root, tmp_path):
    output = tmp_path / "mechanism.json"
    report = analysis.analyze_mechanism(root=mechanism_root, output_path=output)
    assert report["analysis_status"] == "secondary_descriptive"
    assert report == json.loads(output.read_text())
    centroid, weighting = report["comparisons"]
    assert centroid["independent_seed_trajectories"] == 2
    assert centroid["dependent_seed_budget_pairs"] == 4
    low_budget, high_budget = centroid["by_budget"]
    assert low_budget["exact_selected_set_agreement_count"] == 1
    assert low_budget["exact_selected_set_agreement_fraction"] == 0.5
    assert low_budget["ordered_selection_agreement_count"] == 0
    assert low_budget["mean_jaccard"] == pytest.approx((1 + 1 / 3) / 2)
    assert high_budget["mean_jaccard"] == pytest.approx(3 / 5)
    assert low_budget["mean_paired_accuracy_difference_pp"] == pytest.approx(3.5)
    assert [row["mean_paired_accuracy_difference_pp"] for row in centroid["by_seed"]] == pytest.approx([5, 2])
    assert all(row["exact_selected_set_agreement_fraction"] == 1 for row in weighting["by_budget"])
    assert all(pair["accuracy_difference_pp"] == 0 for pair in weighting["pairs"])
    assert "dependent" in report["dependence_note"]
    assert "pvalue" not in output.read_text()


def test_hash_manifest_and_sources_unchanged_without_model_loading(mechanism_root, tmp_path, monkeypatch):
    paths = sorted((mechanism_root / "runs").glob("*.json"))
    originals = {path: path.read_bytes() for path in paths}

    def forbidden_load(*_args, **_kwargs):
        raise AssertionError("descriptive analysis loaded a model")

    monkeypatch.setattr(torch, "load", forbidden_load)
    report = analysis.analyze_mechanism(root=mechanism_root, output_path=tmp_path / "report.json")
    for path, content in originals.items():
        assert path.read_bytes() == content
        assert report["artifact_sha256_manifest"][path.relative_to(mechanism_root).as_posix()] == hashlib.sha256(content).hexdigest()


def test_requires_complete_method_partner_grid(mechanism_root, tmp_path):
    next((mechanism_root / "runs").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="complete configured method/seed grid"):
        analysis.analyze_mechanism(root=mechanism_root, output_path=tmp_path / "report.json")


def test_requires_all_configured_seeds_even_if_remaining_pairs_complete(mechanism_root, tmp_path):
    for path in (mechanism_root / "runs").glob("*.json"):
        payload = json.loads(path.read_bytes())
        if payload["effective_config"]["run"]["replicate_seed"] == 101:
            path.unlink()
    with pytest.raises(ValueError, match="complete configured method/seed grid"):
        analysis.analyze_mechanism(root=mechanism_root, output_path=tmp_path / "report.json")


def test_requires_uniform_environment(mechanism_root, tmp_path):
    path = next((mechanism_root / "runs").glob("*.json"))
    payload = json.loads(path.read_bytes())
    payload["environment"]["device"] = "different-device"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="identical execution environment"):
        analysis.analyze_mechanism(root=mechanism_root, output_path=tmp_path / "report.json")


def test_refuses_to_replace_existing_output(mechanism_root, tmp_path):
    output = tmp_path / "report.json"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        analysis.analyze_mechanism(root=mechanism_root, output_path=output)
    assert output.read_bytes() == b"existing"


def test_source_mutation_during_analysis_is_detected(mechanism_root, tmp_path, monkeypatch):
    original_builder = analysis.build_round_metrics

    def mutate_after_build(artifacts):
        rows = original_builder(artifacts)
        path = next((mechanism_root / "runs").glob("*.json"))
        path.write_bytes(path.read_bytes() + b" ")
        return rows

    monkeypatch.setattr(analysis, "build_round_metrics", mutate_after_build)
    output = tmp_path / "report.json"
    with pytest.raises(ValueError, match="artifacts changed"):
        analysis.analyze_mechanism(root=mechanism_root, output_path=output)
    assert not output.exists()
