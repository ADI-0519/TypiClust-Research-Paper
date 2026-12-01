"""Seed-cohort integrity checks, separate from scientific effect-size thresholds."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .statistics import paired_bootstrap_ci

# These seeds have already informed the project's decisions. Further exposed
# cohorts must be added to this registry or passed explicitly to an audit.
KNOWN_EXPOSED_SEEDS = tuple(range(42, 52))
HISTORICAL_PILOT_SEEDS = tuple(range(42, 47))


def validate_seed_cohort(values: Iterable[object], *, context: str) -> list[int]:
    """Return a sorted, nonempty cohort without silently deduplicating it."""
    try:
        seeds = list(values)
    except TypeError as exc:
        raise ValueError(f"{context} must contain unique non-negative integers") from exc
    if not seeds or any(
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, Integral)
        or seed < 0
        for seed in seeds
    ):
        raise ValueError(f"{context} must contain unique non-negative integers")
    validated = [int(seed) for seed in seeds]
    if len(validated) != len(set(validated)):
        raise ValueError(f"{context} must contain unique non-negative integers")
    return sorted(validated)


def seed_cohort_audit(
    replicate_seeds: Iterable[object],
    *,
    prior_exposed_seeds: Iterable[object] = KNOWN_EXPOSED_SEEDS,
) -> dict[str, Any]:
    """Check independence from known exposure without inferring preregistration."""
    seeds = validate_seed_cohort(replicate_seeds, context="replicate_seeds")
    supplied_prior = validate_seed_cohort(prior_exposed_seeds, context="prior_exposed_seeds")
    # A caller may extend the known history, but cannot erase it with an override.
    prior = sorted(set(KNOWN_EXPOSED_SEEDS).union(supplied_prior))
    overlap = sorted(set(seeds).intersection(prior))
    return {
        "replicate_seeds": seeds,
        "prior_exposed_seeds": prior,
        "overlapping_seeds": overlap,
        "unexposed_seeds": sorted(set(seeds).difference(prior)),
        "independent_seed_cohort": not overlap,
        "inference_status": (
            "historical_descriptive" if overlap else "seed_disjointness_verified"
        ),
        "qualification": (
            "Seed disjointness is necessary but does not establish prospective "
            "registration, independence of datasets or representations, or generalisation. "
            "All previously inspected outcomes must be recorded as prior exposure."
        ),
    }


def require_complete_paired_cohort(
    paired: pd.DataFrame,
    *,
    expected_seeds: Iterable[object],
) -> None:
    """Reject incomplete budgets even when both missing partners were dropped."""
    seeds = validate_seed_cohort(expected_seeds, context="expected_seeds")
    group_keys = ["dataset", "framework", "cumulative_budget"]
    required = {*group_keys, "replicate_seed", "test_accuracy_a", "test_accuracy_b"}
    if not isinstance(paired, pd.DataFrame) or not required.issubset(paired.columns):
        raise ValueError("paired cohort is missing required columns")
    if paired.empty:
        raise ValueError("paired cohort must contain completed comparisons")
    if paired[list(required)].isna().any().any():
        raise ValueError("paired cohort cannot contain missing keys or accuracy values")
    for group_key, group in paired.groupby(group_keys, sort=True, dropna=False):
        actual = validate_seed_cohort(group["replicate_seed"], context="paired replicate seeds")
        if actual != seeds:
            raise ValueError(
                f"paired cohort seeds do not match the complete configured set at {group_key}: "
                f"expected {seeds}, found {actual}"
            )
    for column in ("test_accuracy_a", "test_accuracy_b"):
        raw = paired[column].to_numpy()
        if (
            not np.issubdtype(raw.dtype, np.number)
            or np.issubdtype(raw.dtype, np.bool_)
            or not np.isfinite(raw).all()
            or not ((raw >= 0.0) & (raw <= 1.0)).all()
        ):
            raise ValueError("paired accuracy values must be finite numbers in [0, 1]")


def descriptive_paired_summary(paired: pd.DataFrame) -> dict[str, Any]:
    """Summarise one endpoint; empty and single-seed cohorts have no interval."""
    seeds = [int(seed) for seed in paired["replicate_seed"]]
    if not seeds:
        return {
            "replicate_count": 0,
            "replicate_seeds": [],
            "paired_improvement_pp": None,
            "median_paired_improvement_pp": None,
            "paired_ci95_pp": None,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "per_seed_improvement_pp": [],
        }
    require_complete_paired_cohort(paired, expected_seeds=seeds)
    if len(paired[["dataset", "framework", "cumulative_budget"]].drop_duplicates()) != 1:
        raise ValueError("descriptive summary must contain exactly one endpoint")
    ordered = paired.sort_values("replicate_seed")
    differences = (
        ordered["test_accuracy_a"].to_numpy(dtype=float)
        - ordered["test_accuracy_b"].to_numpy(dtype=float)
    )
    interval = paired_bootstrap_ci(differences) if len(differences) >= 2 else None
    return {
        "replicate_count": len(differences),
        "replicate_seeds": ordered["replicate_seed"].astype(int).tolist(),
        "paired_improvement_pp": float(np.mean(differences) * 100.0),
        "median_paired_improvement_pp": float(np.median(differences) * 100.0),
        "paired_ci95_pp": [float(value * 100.0) for value in interval] if interval else None,
        "wins": int(np.count_nonzero(differences > 0.0)),
        "ties": int(np.count_nonzero(differences == 0.0)),
        "losses": int(np.count_nonzero(differences < 0.0)),
        "per_seed_improvement_pp": [
            {"seed": int(seed), "improvement_pp": float(difference * 100.0)}
            for seed, difference in zip(ordered["replicate_seed"], differences, strict=True)
        ],
    }
