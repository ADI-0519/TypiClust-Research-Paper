"""Exact purity-policy regression and bounded radius-query output size."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

import src.selectors as selectors


def _historical_all_rows_purity(values, labels, radii):
    """The pre-batching query path, retained as a numerical regression oracle."""
    neighbors = NearestNeighbors(radius=float(radii[-1]), metric="euclidean").fit(values)
    distances, indices = neighbors.radius_neighbors(
        values, return_distance=True, sort_results=True,
    )
    first_impure = np.full(len(values), np.inf, dtype=np.float64)
    for center, (row_distances, row_indices) in enumerate(zip(distances, indices, strict=True)):
        different = labels[row_indices] != labels[center]
        if np.any(different):
            first_impure[center] = float(row_distances[np.flatnonzero(different)[0]])
    return np.asarray([np.mean(first_impure > radius) for radius in radii])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_purity_preserves_dense_ties_and_exact_boundary_policy(dtype, monkeypatch):
    # Dyadic coordinates make the radius boundaries exactly representable.
    # Duplicate points at 1.0 carry conflicting pseudo-labels, testing zero
    # distance impurity as well as equality to positive candidate radii.
    values = np.array([[0.0], [0.25], [0.5], [1.0], [1.0]], dtype=dtype)
    labels = np.array([0, 0, 1, 1, 0])
    radii = np.array([0.125, 0.25, 0.5, 1.0, 2.0])
    monkeypatch.setattr(selectors, "_PROBCOVER_QUERY_BATCH_SIZE", 2)
    actual = selectors.probcover_purity(values, pseudo_labels=labels, candidates=radii)
    expected = []
    for radius in radii:
        pure = []
        for center in range(len(values)):
            in_ball = np.linalg.norm(values - values[center], axis=1) <= radius
            pure.append(np.all(labels[in_ball] == labels[center]))
        expected.append(np.mean(pure))
    np.testing.assert_array_equal(actual, np.asarray(expected))
    np.testing.assert_array_equal(actual, _historical_all_rows_purity(values, labels, radii))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dimension", [2, 32])
def test_batched_purity_is_identical_to_original_tree_and_brute_paths(dtype, dimension, monkeypatch):
    generator = np.random.default_rng(819)
    values = generator.normal(scale=0.1, size=(37, dimension)).astype(dtype)
    labels = generator.integers(0, 3, size=len(values))
    radii = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 3.0])
    expected = _historical_all_rows_purity(values, labels, radii)
    monkeypatch.setattr(selectors, "_PROBCOVER_QUERY_BATCH_SIZE", 7)
    actual = selectors.probcover_purity(values, pseudo_labels=labels, candidates=radii)
    np.testing.assert_array_equal(actual, expected)


def test_purity_fits_once_and_limits_even_dense_queries_to_fixed_rows(monkeypatch):
    count = selectors._PROBCOVER_QUERY_BATCH_SIZE * 2 + 3
    values = np.zeros((count, 2), dtype=np.float64)
    labels = np.arange(count) % 2
    query_rows = []
    fit_calls = []
    original_fit = NearestNeighbors.fit
    original_query = NearestNeighbors.radius_neighbors

    def fit(self, data, *args, **kwargs):
        fit_calls.append(len(data))
        return original_fit(self, data, *args, **kwargs)

    def query(self, data, *args, **kwargs):
        query_rows.append(len(data))
        distances, indices = original_query(self, data, *args, **kwargs)
        # Every row covers the full pool, making this a worst-case neighbourhood.
        assert all(len(row) == count for row in indices)
        return distances, indices

    monkeypatch.setattr(NearestNeighbors, "fit", fit)
    monkeypatch.setattr(NearestNeighbors, "radius_neighbors", query)
    actual = selectors.probcover_purity(
        values, pseudo_labels=labels, candidates=np.array([0.1, 1.5]),
    )
    assert fit_calls == [count]
    assert query_rows == [128, 128, 3]
    np.testing.assert_array_equal(actual, np.zeros(2))


def test_single_pseudo_class_stays_pure_for_all_candidates(monkeypatch):
    monkeypatch.setattr(selectors, "_PROBCOVER_QUERY_BATCH_SIZE", 2)
    actual = selectors.probcover_purity(
        np.array([[0.0], [0.25], [0.5], [1.0]]),
        pseudo_labels=np.zeros(4, dtype=int),
        candidates=np.array([0.125, 0.25, 1.0]),
    )
    np.testing.assert_array_equal(actual, np.ones(3))
