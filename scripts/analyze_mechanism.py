"""Describe selected-set agreement for the frozen CCFL mechanism controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.aggregate_results import (
    build_round_metrics,
    load_validated_artifacts,
    require_uniform_environment,
)
from src.artifacts import config_digest, file_sha256
from src.statistics import pair_method_rows

COMPARISONS = (("tpcrp_ccfl", "tpc_centroid"), ("tpcrp_ccfl", "ccfl_unweighted"))


def _artifact_manifest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted((root / "runs").glob("*.json"))
    }


def _summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(pairs)
    agreements = sum(pair["selected_set_equal"] for pair in pairs)
    return {
        "paired_count": count,
        "exact_selected_set_agreement_count": agreements,
        "exact_selected_set_agreement_fraction": agreements / count,
        "ordered_selection_agreement_count": sum(pair["selected_order_equal"] for pair in pairs),
        "mean_jaccard": sum(pair["selected_set_jaccard"] for pair in pairs) / count,
        "minimum_jaccard": min(pair["selected_set_jaccard"] for pair in pairs),
        "maximum_jaccard": max(pair["selected_set_jaccard"] for pair in pairs),
        "mean_paired_accuracy_difference_pp": sum(
            pair["accuracy_difference_pp"] for pair in pairs
        ) / count,
        "positive_accuracy_differences": sum(pair["accuracy_difference_pp"] > 0 for pair in pairs),
        "zero_accuracy_differences": sum(pair["accuracy_difference_pp"] == 0 for pair in pairs),
        "negative_accuracy_differences": sum(pair["accuracy_difference_pp"] < 0 for pair in pairs),
    }


def analyze_mechanism(*, root: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Pair complete fixed grids and write descriptive diagnostics exclusively.

    Budget observations in a seed's acquisition trajectory are dependent. Seed
    summaries average those observations descriptively; no pooled hypothesis
    test, confidence interval, cluster-assignment claim, or geometric optimality
    claim is computed. Checkpoint and embedding files are never opened.
    """
    root, output = Path(root).resolve(), Path(output_path).resolve()
    if output.is_relative_to(root / "runs"):
        raise ValueError("analysis output must remain outside canonical runs")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite mechanism analysis: {output}")
    manifest = _artifact_manifest(root)
    artifacts, config = load_validated_artifacts(root)
    environment = require_uniform_environment(artifacts, context="secondary mechanism analysis")
    configured_methods = config["experiment"]["methods"]
    seeds = sorted(config["experiment"]["replicate_seeds"])
    required_methods = {method for comparison in COMPARISONS for method in comparison}
    if not required_methods.issubset(configured_methods):
        raise ValueError("mechanism analysis requires CCFL, centroid and unweighted controls")
    expected_grid = {(method, seed) for method in configured_methods for seed in seeds}
    observed_grid = {
        (artifact["effective_config"]["run"]["method"],
         artifact["effective_config"]["run"]["replicate_seed"])
        for artifact in artifacts
    }
    if observed_grid != expected_grid or len(artifacts) != len(expected_grid):
        raise ValueError("mechanism analysis requires the complete configured method/seed grid")
    rows = build_round_metrics(artifacts)
    budgets = []
    cumulative = 0
    for query_size in config["selection"]["round_query_sizes"]:
        cumulative += query_size
        budgets.append(cumulative)
    comparisons = []
    for method_a, method_b in COMPARISONS:
        paired = pair_method_rows(rows, method_a=method_a, method_b=method_b)
        observed_keys = list(zip(paired["replicate_seed"], paired["cumulative_budget"], strict=True))
        expected_keys = {(seed, budget) for seed in seeds for budget in budgets}
        if set(observed_keys) != expected_keys or len(observed_keys) != len(expected_keys):
            raise ValueError("mechanism comparison lacks an exact configured seed/budget partner")
        pairs = []
        for record in paired.to_dict(orient="records"):
            selected_a = json.loads(record["selected_indices_json_a"])
            selected_b = json.loads(record["selected_indices_json_b"])
            set_a, set_b = set(selected_a), set(selected_b)
            intersection, union = len(set_a & set_b), len(set_a | set_b)
            pairs.append({
                "replicate_seed": int(record["replicate_seed"]),
                "cumulative_budget": int(record["cumulative_budget"]),
                "run_id_a": record["run_id_a"], "run_id_b": record["run_id_b"],
                "selected_set_equal": set_a == set_b,
                "selected_order_equal": selected_a == selected_b,
                "intersection_count": intersection, "union_count": union,
                "selected_set_jaccard": intersection / union,
                "test_accuracy_a": record["test_accuracy_a"],
                "test_accuracy_b": record["test_accuracy_b"],
                "accuracy_difference_pp": 100.0 * (
                    record["test_accuracy_a"] - record["test_accuracy_b"]
                ),
            })
        comparisons.append({
            "method_a": method_a, "method_b": method_b,
            "independent_seed_trajectories": len(seeds),
            "dependent_seed_budget_pairs": len(pairs),
            "by_budget": [
                {"cumulative_budget": budget, **_summary([
                    pair for pair in pairs if pair["cumulative_budget"] == budget
                ])} for budget in budgets
            ],
            "by_seed": [
                {"replicate_seed": seed, **_summary([
                    pair for pair in pairs if pair["replicate_seed"] == seed
                ])} for seed in seeds
            ],
            "pairs": pairs,
        })
    report = {
        "analysis_schema": "typiclust-mechanism-descriptive-v1",
        "analysis_status": "secondary_descriptive",
        "source_config_digest": config_digest(config),
        "dataset": config["data"]["name"],
        "representation": config["representation"]["backend"],
        "framework": config["evaluation"]["framework"],
        "environment": environment,
        "replicate_seeds": seeds, "cumulative_budgets": budgets,
        "dependence_note": (
            "Budgets within a seed trajectory are dependent; by-seed averages are "
            "descriptive summaries, not independent budget replicates. No pooled inference."
        ),
        "interpretation_boundary": (
            "Selected-set agreement and Jaccard describe recorded selected indices only. "
            "They do not establish centroid assignment, global coverage or optimality."
        ),
        "artifact_sha256_manifest": manifest,
        "comparisons": comparisons,
    }
    if _artifact_manifest(root) != manifest:
        raise ValueError("canonical artifacts changed during mechanism analysis")
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze_mechanism(root=args.root, output_path=args.output)
    print(f"Wrote secondary descriptive mechanism analysis: {args.output}")
    for comparison in report["comparisons"]:
        print(
            f"{comparison['method_a']} vs {comparison['method_b']}: "
            f"{comparison['independent_seed_trajectories']} seed trajectories, "
            f"{comparison['dependent_seed_budget_pairs']} dependent seed/budget pairs"
        )


if __name__ == "__main__":
    main()
