from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.audit_confirmation import write_audit_report
from src.study import (
    KNOWN_EXPOSED_SEEDS,
    descriptive_paired_summary,
    require_complete_paired_cohort,
    seed_cohort_audit,
    validate_seed_cohort,
)


def _paired(seeds=(52, 53), budgets=(10,)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": "cifar10",
                "framework": "ssl_embedding",
                "cumulative_budget": budget,
                "replicate_seed": seed,
                "test_accuracy_a": 0.6 + index * 0.01,
                "test_accuracy_b": 0.5,
            }
            for budget in budgets
            for index, seed in enumerate(seeds)
        ]
    )


@pytest.mark.parametrize("values", [[], [1, 1], [-1], [True], [np.bool_(False)], [1.5], None])
def test_seed_cohort_rejects_invalid_values(values) -> None:
    with pytest.raises(ValueError, match="unique non-negative integers"):
        validate_seed_cohort(values, context="test seeds")


def test_exposure_registry_includes_pilot_and_exposed_confirmation() -> None:
    audit = seed_cohort_audit(range(42, 52))
    assert audit["prior_exposed_seeds"] == list(range(42, 52))
    assert audit["overlapping_seeds"] == list(range(42, 52))
    assert audit["unexposed_seeds"] == []
    assert audit["independent_seed_cohort"] is False
    assert audit["inference_status"] == "historical_descriptive"


def test_fresh_cohort_and_extension_cannot_hide_known_exposure() -> None:
    assert seed_cohort_audit(range(52, 72))["independent_seed_cohort"] is True
    audit = seed_cohort_audit([47, 52], prior_exposed_seeds=[52])
    assert audit["overlapping_seeds"] == [47, 52]
    assert set(KNOWN_EXPOSED_SEEDS).issubset(audit["prior_exposed_seeds"])


def test_complete_pairing_requires_all_seeds_at_each_budget() -> None:
    rows = _paired(budgets=(10, 20))
    require_complete_paired_cohort(rows, expected_seeds=[52, 53])
    with pytest.raises(ValueError, match="complete configured set"):
        require_complete_paired_cohort(rows.iloc[:-1], expected_seeds=[52, 53])


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1, True, "0.6"])
def test_complete_pairing_rejects_non_finite_or_invalid_accuracy(value) -> None:
    rows = _paired()
    rows["test_accuracy_a"] = pd.Series([value, value])
    with pytest.raises(ValueError, match="accuracy|missing"):
        require_complete_paired_cohort(rows, expected_seeds=[52, 53])


def test_complete_pairing_rejects_duplicates_and_missing_keys() -> None:
    rows = _paired()
    with pytest.raises(ValueError, match="unique non-negative integers"):
        require_complete_paired_cohort(pd.concat([rows, rows.iloc[[0]]]), expected_seeds=[52, 53])
    rows.loc[0, "dataset"] = None
    with pytest.raises(ValueError, match="missing keys"):
        require_complete_paired_cohort(rows, expected_seeds=[52, 53])


def test_descriptive_summary_is_paired_and_explicit_about_small_cohorts() -> None:
    rows = _paired()
    summary = descriptive_paired_summary(rows.iloc[::-1])
    assert summary["replicate_seeds"] == [52, 53]
    assert summary["paired_improvement_pp"] == pytest.approx(10.5)
    assert summary["paired_ci95_pp"] == pytest.approx([10.0, 11.0])
    assert summary["wins"] == 2
    assert summary["per_seed_improvement_pp"][0]["seed"] == 52
    assert descriptive_paired_summary(rows.iloc[:1])["paired_ci95_pp"] is None
    empty = descriptive_paired_summary(rows.iloc[:0])
    assert empty["replicate_count"] == 0
    assert empty["paired_improvement_pp"] is None
    assert empty["paired_ci95_pp"] is None


def test_audit_report_is_exclusive_and_rejects_non_finite_json(tmp_path) -> None:
    output = tmp_path / "audit.json"
    write_audit_report({"independent_confirmation_ready": False}, output)
    saved = output.read_bytes()
    assert json.loads(saved) == {"independent_confirmation_ready": False}
    with pytest.raises(FileExistsError):
        write_audit_report({"replacement": True}, output)
    assert output.read_bytes() == saved
    assert list(tmp_path.glob("*.tmp")) == []
    with pytest.raises(ValueError):
        write_audit_report({"bad": float("nan")}, tmp_path / "invalid.json")
    assert not (tmp_path / "invalid.json").exists()


def test_summary_retains_mixed_results_and_distinguishes_median_from_mean() -> None:
    rows = _paired(seeds=(52, 53, 54))
    rows["test_accuracy_a"] = [0.4, 0.5, 0.9]
    summary = descriptive_paired_summary(rows)
    assert summary["paired_improvement_pp"] == pytest.approx(10.0)
    assert summary["median_paired_improvement_pp"] == pytest.approx(0.0)
    assert (summary["wins"], summary["ties"], summary["losses"]) == (1, 1, 1)
    assert [entry["improvement_pp"] for entry in summary["per_seed_improvement_pp"]] == (
        pytest.approx([-10.0, 0.0, 40.0])
    )
