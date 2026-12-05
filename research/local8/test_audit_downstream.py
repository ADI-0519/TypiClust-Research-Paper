"""Focused independent audit checks on invented arrays and synthetic labels."""
import copy
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location("independent_downstream_audit", Path(__file__).with_name("audit_downstream.py"))
AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(AUDIT)


def primary_rows(deficit=4):
    rows = []
    for name, seeds in (("cifar10", (122, 123, 124)), ("cifar100", (125, 126, 127))):
        for budget in (20, 60):
            for seed in seeds:
                for draw in range(3):
                    both, own, ref = 400, max(0, -deficit), max(0, deficit)
                    rows.append({"dataset": name, "arm": "local8_mass", "total_budget": budget,
                                 "seed": seed, "draw": draw, "count": 2000,
                                 "both_correct": both, "method_only_correct": own,
                                 "reference_only_correct": ref, "both_wrong": 2000-both-own-ref,
                                 "correct": both+own, "reference_correct": both+ref,
                                 "deficit_correct": deficit})
    return rows


def test_independent_nearest_ties_use_smallest_global_id():
    x = np.array([[0., 1.], [1., 0.], [1., 0.], [1., 1.]])
    actual = AUDIT.nearest_ids(x, np.array([1, 2]), np.array([0, 3]))
    np.testing.assert_array_equal(actual, [1, 1])
    with pytest.raises(AUDIT.AuditError, match="sorted"):
        AUDIT.nearest_ids(x, np.array([2, 1]), np.array([0]))


def test_normalization_is_independent_finite_and_input_preserving():
    x = np.array([[3., 4.], [0., 0.]], dtype=np.float32)
    original = x.copy()
    normalized = AUDIT.normalize(x)
    np.testing.assert_allclose(normalized, [[.6, .8], [0., 0.]], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(x, original)
    assert normalized.dtype == np.float64
    with pytest.raises(AUDIT.AuditError, match="invalid"):
        AUDIT.normalize(np.array([[np.nan, 0.]]))


def test_development_split_is_next_sorted_disjoint_rows():
    pool, query = AUDIT.split_ids(122)
    permutation = np.random.default_rng(122).permutation(50000)
    np.testing.assert_array_equal(pool, np.sort(permutation[:5000]))
    np.testing.assert_array_equal(query, np.sort(permutation[5000:7000]))
    assert len(np.intersect1d(pool, query)) == 0


@pytest.mark.parametrize("bad", [[1., 2.], [-1, 2], [1, 1], [1, 50000]])
def test_malformed_global_ids_are_rejected(bad):
    with pytest.raises(AUDIT.AuditError):
        AUDIT.integer_ids(bad, 2)


def test_repeated_nearest_ids_are_allowed_but_selected_ids_are_not():
    np.testing.assert_array_equal(AUDIT.integer_ids([3, 3], 2, unique=False), [3, 3])
    with pytest.raises(AUDIT.AuditError, match="duplicate"):
        AUDIT.integer_ids([3, 3], 2)


def test_exact_integer_boundary_and_negative_deficits():
    passing = AUDIT.decision_from_rows(primary_rows(20))
    assert passing["descriptive_preservation_pass"]
    assert passing["by_dataset"]["cifar10"]["by_total_budget"]["20"]["mean_accuracy_deficit"] == .01
    assert not AUDIT.decision_from_rows(primary_rows(21))["descriptive_preservation_pass"]
    negative = AUDIT.decision_from_rows(primary_rows(-4))
    assert negative["by_dataset"]["cifar100"]["by_total_budget"]["60"]["mean_accuracy_deficit"] == -.002


def test_single_bad_tail_fails_even_with_passing_mean():
    rows = primary_rows(0)
    row = rows[0]
    row.update(reference_only_correct=61, both_wrong=1539, reference_correct=461, deficit_correct=61)
    decision = AUDIT.decision_from_rows(rows)
    block = decision["by_dataset"]["cifar10"]["by_total_budget"]["20"]
    assert block["mean_pass"] and not block["worst_record_pass"]
    assert not decision["descriptive_preservation_pass"]


def test_duplicate_nested_draw_does_not_inflate_replication():
    rows = primary_rows()
    rows[1] = copy.deepcopy(rows[0])
    with pytest.raises(AUDIT.AuditError, match="duplicated"):
        AUDIT.decision_from_rows(rows)


def test_negative_contingency_and_wrong_deficit_are_rejected():
    row = primary_rows()[0]
    row["method_only_correct"] = -1
    row["both_wrong"] += 1
    with pytest.raises(AUDIT.AuditError, match="cells"):
        AUDIT.verify_contingency(row)
    row = primary_rows()[0]
    row["deficit_correct"] += 1
    with pytest.raises(AUDIT.AuditError, match="arithmetic"):
        AUDIT.verify_contingency(row)


def test_paired_count_math_preserves_signed_difference():
    actual = AUDIT.paired_counts(np.array([0, 1, 2, 3]), np.array([0, 0, 0, 3]),
                                np.array([0, 1, 0, 3]), np.array([1, 1, 2]))
    assert actual["correct"] == actual["reference_correct"] == 3
    assert actual["method_only_correct"] == actual["reference_only_correct"] == 1
    assert actual["selected_class_count"] == 2
    AUDIT.verify_contingency(actual)


def test_snapshot_detects_hash_drift_and_unexpected_new_files(tmp_path):
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    before = AUDIT.snapshot(tmp_path)
    (tmp_path / "result.json").write_text('{"changed":true}', encoding="utf-8")
    assert AUDIT.snapshot(tmp_path) != before
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    (tmp_path / "unplanned.txt").write_text("new", encoding="utf-8")
    assert AUDIT.snapshot(tmp_path) != before


def test_pool_means_do_not_treat_nested_draws_as_pool_replicates():
    rows = primary_rows(4)
    for row in list(rows):
        control = copy.deepcopy(row)
        control["arm"] = "costmatched_raw_mass" if row["dataset"] == "cifar10" else "costmatched_self_mass"
        rows.append(control)
    summaries = AUDIT.pool_summaries_from_rows(rows)
    assert len(summaries) == 24
    assert all(row["nested_target_draws"] == 3 for row in summaries)
    assert summaries[0]["mean_accuracy_deficit"] == .002
    rows[1]["draw"] = rows[0]["draw"]
    with pytest.raises(AUDIT.AuditError, match="distinct nested"):
        AUDIT.pool_summaries_from_rows(rows)


@pytest.mark.parametrize("value", ["../bad.npz", "a/../bad.npz", "C:/bad.npz", "a\\bad.npz", "/bad.npz"])
def test_unsafe_sealed_path_rejected(tmp_path, value):
    with pytest.raises(AUDIT.AuditError):
        AUDIT.relative_file(tmp_path, value)


def test_training_label_formats_without_real_dataset_access(tmp_path):
    paths = []
    for index in range(1, 6):
        path = tmp_path / f"data_batch_{index}"
        path.write_bytes(pickle.dumps({b"labels": [index-1]*10000}))
        paths.append({"path": str(path)})
    labels = AUDIT.load_training_labels("cifar10", paths)
    np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 10000))
    train = tmp_path / "train"
    train.write_bytes(pickle.dumps({"fine_labels": list(np.arange(50000) % 100)}))
    np.testing.assert_array_equal(AUDIT.load_training_labels("cifar100", [{"path": str(train)}]),
                                  np.arange(50000) % 100)
    with pytest.raises(AUDIT.AuditError, match="ordered"):
        AUDIT.load_training_labels("cifar10", paths[::-1])
    with pytest.raises(AUDIT.AuditError, match="training pickle"):
        AUDIT.load_training_labels("cifar100", [{"path": str(tmp_path / "test")}])
