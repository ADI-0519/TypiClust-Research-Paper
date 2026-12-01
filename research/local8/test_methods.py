"""Invented-population tests; no cached pool, labels or pilot run."""
from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.spatial.distance import cdist


_SPEC = importlib.util.spec_from_file_location("local_exact_under_test", Path(__file__).with_name("methods.py"))
methods = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(methods)


def _rows(seed, n, d):
    x = np.random.default_rng(seed).normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _kernel(x):
    return np.exp(-cdist(x, x, "sqeuclidean"))


def test_exhaustive_stratified_fixed_state_unbiasedness_and_variance():
    x = _rows(17, 8, 3)
    ids = np.array([80, 13, 52, 7, 44, 21, 64, 36])
    groups = np.repeat(np.arange(4), 2)
    candidates = np.array([0, 2, 4, 6])
    geometry = methods.build_neighborhood(x, ids, candidates, groups, local_count=1)
    sorted_candidates = geometry["candidate_local_ids"]
    f = _kernel(x)[sorted_candidates]
    near_mask = np.array([np.isin(groups, selected) for selected in geometry["selected_group_ids"]])
    near_mask[np.arange(len(sorted_candidates)), sorted_candidates] = True
    residual = np.where(near_mask, 0.0, f)
    expected_variance = np.zeros(len(candidates))
    uncorrected_variance = np.zeros(len(candidates))
    for j in range(4):
        expected_variance += (2 / 8) ** 2 * (1 - 1 / 2) * residual[:, groups == j].var(axis=1, ddof=1)
        uncorrected_variance += (2 / 8) ** 2 * (1 - 1 / 2) * f[:, groups == j].var(axis=1, ddof=1)
    assert np.all(expected_variance <= uncorrected_variance + 1e-18)
    estimates = []
    for sample in itertools.product([0, 1], [2, 3], [4, 5], [6, 7]):
        result = methods.select(x, ids, candidates, np.array([], dtype=np.int64),
                                np.array(sample), np.full(4, 0.25), 1, groups, local_count=1)
        estimates.append(result["initial_gains"])
    estimates = np.asarray(estimates)
    np.testing.assert_allclose(estimates.mean(axis=0), f.mean(axis=1), rtol=0, atol=3e-16)
    np.testing.assert_allclose(estimates.var(axis=0), expected_variance, rtol=1e-13, atol=1e-18)


def test_census_and_each_own_q_update_agree_with_direct_full_matrix():
    x = _rows(19, 9, 4)
    ids = np.array([90, 15, 77, 6, 42, 22, 61, 38, 54])
    groups = np.repeat(np.arange(3), 3)
    candidates = np.arange(9)
    prior = np.array([8])
    targets = np.arange(8, -1, -1)
    result = methods.select(x, ids, candidates, prior, targets, np.full(9, 1 / 9),
                            3, groups, local_count=1)
    full = _kernel(x)
    eligible = np.array(sorted(set(candidates) - set(prior), key=lambda row: ids[row]))
    current = prior.tolist()
    selected, gains = [], []
    for _ in range(3):
        q = full[current].max(axis=0)
        values = np.maximum(full[eligible] - q, 0).mean(axis=1)
        available = np.flatnonzero(~np.isin(eligible, current))
        row = int(available[np.argmax(values[available])])
        selected.append(int(eligible[row]))
        gains.append(float(values[row]))
        current.append(int(eligible[row]))
    assert result["selected_local_ids"] == selected
    assert result["selected_ids"] == ids[selected].tolist()
    np.testing.assert_allclose(result["gains"], gains, rtol=0, atol=3e-16)
    np.testing.assert_allclose(result["final_population_coverage"], full[current].max(axis=0),
                               rtol=0, atol=2e-16)
    np.testing.assert_allclose(result["sampled_q_initial"], full[prior].max(axis=0)[result["target_local_ids"]],
                               rtol=0, atol=2e-16)


def test_sparse_cache_matches_direct_near_and_accounts_only_group_batches():
    x = _rows(23, 12, 5)
    ids = np.array([120, 11, 52, 8, 44, 24, 61, 39, 73, 94, 102, 86])
    groups = np.repeat(np.arange(4), 3)
    candidates = np.array([0, 3, 6, 9])
    geometry = methods.build_neighborhood(x, ids, candidates, groups, local_count=2)
    cache = methods._materialize_near(x, geometry, None)
    pairs = list(zip(cache["rows"].tolist(), cache["columns"].tolist()))
    assert len(pairs) == len(set(pairs))
    expected = set()
    for row, (candidate, selected_groups) in enumerate(zip(geometry["candidate_local_ids"],
                                                           geometry["selected_group_ids"])):
        expected.update((row, int(target)) for target in np.flatnonzero(np.isin(groups, selected_groups)))
        expected.add((row, int(candidate)))
    assert set(pairs) == expected
    full = _kernel(x)
    np.testing.assert_array_equal(cache["kernel"],
                                  full[geometry["candidate_local_ids"][cache["rows"]], cache["columns"]])
    assert cache["computed_kernel_entries"] == geometry["near_kernel_entries"]
    result = methods.select(x, ids, candidates, np.array([1]), np.array([2, 5, 8, 11]),
                            np.full(4, 0.25), 2, groups, local_count=2)
    assert result["computed_kernel_entries"] == 12 + geometry["near_kernel_entries"] + 4 * 4 + 2 * 12
    assert result["distance_equivalent_work_proxy"] == result["computed_kernel_entries"] + 4 * 4 + 12


def test_mandatory_own_whole_stratum_overrides_affinity_ties_and_is_fully_charged():
    x = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (8, 1))
    ids = np.arange(8)
    groups = np.repeat(np.arange(4), 2)
    geometry = methods.build_neighborhood(x, ids, np.array([6]), groups, local_count=1)
    np.testing.assert_array_equal(geometry["selected_group_ids"], [[3]])
    assert geometry["known_self_atom_count"] == 0
    cache = methods._materialize_near(x, geometry, None)
    assert cache["computed_kernel_entries"] == 2
    assert set(cache["columns"].tolist()) == {6, 7}
    assert len(cache["kernel"]) == 2 and np.all(cache["kernel"] == 1.0)
    expanded = methods.build_neighborhood(x, ids, np.array([6]), groups, local_count=3)
    np.testing.assert_array_equal(expanded["selected_group_ids"], [[3, 0, 1]])


def test_global_id_ties_no_mutation_and_paid_last_own_update():
    x = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (8, 1))
    ids = np.array([80, 11, 55, 7, 44, 29, 65, 36])
    groups = np.repeat(np.arange(4), 2)
    candidates, prior = np.array([6, 0, 3, 2]), np.array([7])
    targets, weights = np.array([5, 1, 3, 7]), np.full(4, 0.25)
    originals = [value.copy() for value in (x, ids, groups, candidates, prior, targets, weights)]
    result = methods.select(x, ids, candidates, prior, targets, weights, 2, groups, local_count=1)
    assert result["selected_ids"] == [7, 55]
    assert result["kernel_entries_by_stage"]["own_selected_to_population"] == 16
    for actual, before in zip((x, ids, groups, candidates, prior, targets, weights), originals):
        np.testing.assert_array_equal(actual, before)


def test_invalid_shapes_and_expired_deadline_fail_before_kernel_work():
    x = np.eye(8, dtype=np.float64)
    groups = np.repeat(np.arange(4), 2)
    with pytest.raises(ValueError):
        methods.build_neighborhood(x, np.arange(8), np.array([0]), groups, local_count=5)
    with pytest.raises(ValueError):
        methods.select(x, np.arange(8), np.array([0, 1]), np.array([], dtype=np.int64),
                        np.array([0, 2]), np.array([0.7, 0.7]), 1, groups, local_count=1)
    with pytest.raises(TimeoutError):
        methods.build_neighborhood(x, np.arange(8), np.array([0]), groups, local_count=1,
                                    deadline=time.monotonic() - 1)
