"""Audit confirmation independence without changing historical configurations or results."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from scripts.aggregate_results import (
    build_round_metrics,
    load_validated_artifacts,
    require_uniform_environment,
)
from src.artifacts import config_digest, file_sha256
from src.statistics import pair_method_rows
from src.study import (
    HISTORICAL_PILOT_SEEDS,
    KNOWN_EXPOSED_SEEDS,
    descriptive_paired_summary,
    require_complete_paired_cohort,
    seed_cohort_audit,
)


def audit_confirmation(
    root: Path,
    *,
    prior_exposed_seeds: list[int] | tuple[int, ...] = KNOWN_EXPOSED_SEEDS,
) -> dict[str, Any]:
    """Return an auditable descriptive split and independence qualification."""
    artifacts, config = load_validated_artifacts(root)
    environment = require_uniform_environment(artifacts, context="confirmation audit")
    comparison = config["experiment"]["primary_comparison"]
    if comparison["metric"] != "test_accuracy":
        raise ValueError("confirmation audit supports test_accuracy only")
    paired = pair_method_rows(
        build_round_metrics(artifacts),
        method_a=comparison["method_a"],
        method_b=comparison["method_b"],
    )
    require_complete_paired_cohort(
        paired, expected_seeds=config["experiment"]["replicate_seeds"]
    )
    expected_budgets = []
    running_budget = 0
    for query_size in config["selection"]["round_query_sizes"]:
        running_budget += query_size
        expected_budgets.append(running_budget)
    if sorted(paired["cumulative_budget"].unique()) != expected_budgets:
        raise ValueError("paired cohort must contain every configured acquisition budget")
    primary = paired.loc[paired["cumulative_budget"] == comparison["cumulative_budget"]]
    if len(primary[["dataset", "framework"]].drop_duplicates()) != 1:
        raise ValueError("confirmation audit requires exactly one dataset and framework")
    cohort = seed_cohort_audit(
        config["experiment"]["replicate_seeds"], prior_exposed_seeds=prior_exposed_seeds
    )
    prior = cohort["prior_exposed_seeds"]
    pilot = list(HISTORICAL_PILOT_SEEDS)
    return {
        "audit_schema_version": "1.0",
        "protocol_version": config["protocol"]["version"],
        "artifact_root": str(root),
        "source_config_sha256": config_digest(config),
        "environment": environment,
        "primary_comparison": comparison,
        "cohort": cohort,
        "analysis_status": "descriptive_audit",
        "independent_confirmation_ready": cohort["independent_seed_cohort"],
        "readiness_scope": (
            "Checks complete paired artifacts, uniform clean recorded environment, and "
            "seed disjointness from the supplied exposure history. Does not verify "
            "prospective registration or scientific success."
        ),
        "uncertainty_scope": (
            "Descriptive paired percentile bootstrap over algorithm seeds, conditional on "
            "the fixed dataset split and representation checkpoint. Does not include "
            "test-set, representation-training or dataset-to-dataset uncertainty."
        ),
        "summaries": {
            "all_configured_seeds": descriptive_paired_summary(primary),
            "previously_exposed": descriptive_paired_summary(
                primary.loc[primary["replicate_seed"].isin(prior)]
            ),
            "unexposed_relative_to_recorded_history": descriptive_paired_summary(
                primary.loc[~primary["replicate_seed"].isin(prior)]
            ),
            "historical_pilot_seeds": descriptive_paired_summary(
                primary.loc[primary["replicate_seed"].isin(pilot)]
            ),
            "outside_historical_pilot": descriptive_paired_summary(
                primary.loc[~primary["replicate_seed"].isin(pilot)]
            ),
        },
        "artifact_manifest": [
            {
                "run_id": artifact["run_id"],
                "sha256": file_sha256(root / "runs" / f"{artifact['run_id']}.json"),
            }
            for artifact in artifacts
        ],
    }


def write_audit_report(report: dict[str, Any], output_path: Path) -> None:
    """Publish a complete report atomically, refusing to replace any existing file."""
    serialized = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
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
        # An exclusive hard link exposes complete bytes and cannot overwrite an
        # existing target, including when two audit processes race.
        os.link(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/protocol_v2_confirmation_simclr"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--additional-exposed-seeds",
        type=int,
        nargs="+",
        default=[],
        help="Extend known prior exposure (42-51); never erase known exposure.",
    )
    args = parser.parse_args()
    prior = sorted(set(KNOWN_EXPOSED_SEEDS).union(args.additional_exposed_seeds))
    report = audit_confirmation(args.root, prior_exposed_seeds=prior)
    output = args.output or Path("results") / f"{args.root.name}_integrity_audit.json"
    write_audit_report(report, output)
    print(
        f"Wrote {output}; independent_confirmation_ready="
        f"{report['independent_confirmation_ready']}"
    )


if __name__ == "__main__":
    main()
