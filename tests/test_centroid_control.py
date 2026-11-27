"""Scientific controls for local centrality versus cross-cluster coverage."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from src.config import load_configurations, validate_protocol_config
from src.experiment import _select_protocol_round
from src.selectors import tpc_centroid_selector, tpcrp_ccfl_selector


def _arguments(embeddings: np.ndarray, centroids: np.ndarray) -> dict:
    return {
        "embeddings": embeddings,
        "cluster_labels": np.array([0, 0, 1, 1]),
        "centroids": centroids,
        "selected_cluster_ids": [0, 1],
        "pool_indices": np.arange(4),
        "knn_k": 1,
        "candidates_per_cluster": 2,
        "min_cluster_size": 1,
    }


def _fixed_typicality(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.selectors.compute_typicality_scores",
        lambda _embeddings, _knn_k: np.array([2.0, 1.0]),
    )


def test_centroid_matches_ccfl_when_centroids_have_own_cluster_winners(monkeypatch) -> None:
    _fixed_typicality(monkeypatch)
    kwargs = _arguments(
        np.array([[0.8, 0.2], [1.0, 0.0], [0.2, 0.8], [0.0, 1.0]]),
        np.eye(2),
    )
    local = tpc_centroid_selector(**kwargs, rng=np.random.default_rng(7))
    global_selection = tpcrp_ccfl_selector(
        **kwargs,
        refine_steps=1,
        use_cluster_weights=True,
        cluster_sizes=np.array([100, 1]),
        rng=np.random.default_rng(7),
    )
    assert local.tolist() == global_selection.tolist() == [1, 3]


def test_centroid_differs_when_ccfl_exchanges_coverage_between_clusters(monkeypatch) -> None:
    _fixed_typicality(monkeypatch)
    angles = np.deg2rad([0.0, 40.0, 180.0, 170.0])
    embeddings = np.column_stack([np.cos(angles), np.sin(angles)])
    centroid_angles = np.deg2rad([0.0, 60.0])
    centroids = np.column_stack([np.cos(centroid_angles), np.sin(centroid_angles)])
    kwargs = _arguments(embeddings, centroids)

    local = tpc_centroid_selector(**kwargs, rng=np.random.default_rng(7))
    global_selection = tpcrp_ccfl_selector(
        **kwargs,
        refine_steps=1,
        use_cluster_weights=False,
        cluster_sizes=None,
        rng=np.random.default_rng(7),
    )
    # CCFL trades some similarity to centroid 0 for better coverage of centroid 1
    # by cluster 0's facility. Independent centrality cannot make that exchange.
    assert local.tolist() == [0, 3]
    assert global_selection.tolist() == [1, 2]


def test_centroid_ties_keep_stable_typicality_order_and_pool_only(monkeypatch) -> None:
    kwargs = _arguments(
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        np.eye(2),
    )
    monkeypatch.setattr(
        "src.selectors.compute_typicality_scores",
        lambda _embeddings, _knn_k: np.array([1.0, 2.0]),
    )
    assert tpc_centroid_selector(
        **kwargs, rng=np.random.default_rng(7)
    ).tolist() == [1, 3]
    kwargs["pool_indices"] = np.array([0, 2])
    assert tpc_centroid_selector(
        **kwargs, rng=np.random.default_rng(7)
    ).tolist() == [0, 2]


def test_centroid_preserves_ccfl_small_cluster_random_fallback() -> None:
    kwargs = _arguments(
        np.array([[0.8, 0.2], [1.0, 0.0], [0.2, 0.8], [0.0, 1.0]]),
        np.eye(2),
    )
    kwargs["min_cluster_size"] = 3
    local_rng = np.random.default_rng(91)
    ccfl_rng = np.random.default_rng(91)
    local = tpc_centroid_selector(**kwargs, rng=local_rng)
    candidate_only = tpcrp_ccfl_selector(
        **kwargs,
        refine_steps=0,
        use_cluster_weights=False,
        cluster_sizes=None,
        rng=ccfl_rng,
    )
    np.testing.assert_array_equal(local, candidate_only)
    assert local_rng.bit_generator.state == ccfl_rng.bit_generator.state


def test_centroid_cannot_escape_top_typical_candidate_set(monkeypatch) -> None:
    _fixed_typicality(monkeypatch)
    kwargs = _arguments(
        np.array([[0.8, 0.2], [1.0, 0.0], [0.2, 0.8], [0.0, 1.0]]),
        np.eye(2),
    )
    kwargs["candidates_per_cluster"] = 1
    assert tpc_centroid_selector(
        **kwargs, rng=np.random.default_rng(7)
    ).tolist() == [0, 2]


def test_centroid_protocol_dispatch_excludes_labeled_points(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.experiment.cluster_embeddings",
        lambda **_kwargs: (np.array([0, 0, 1, 1]), np.eye(2)),
    )
    selected = _select_protocol_round(
        method="tpc_centroid",
        full_embeddings=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]),
        pool_indices=np.array([1, 2, 3]),
        labeled_indices=np.array([0]),
        query_size=1,
        knn_k=1,
        rng=np.random.default_rng(7),
        max_clusters=500,
        min_cluster_size=1,
        ccfl_variant={"candidates_per_cluster": 2, "refine_steps": 1, "use_cluster_weights": True},
        probcover_delta=None,
        clustering_seed=7,
    )
    assert selected.tolist() == [2]


def test_centroid_method_is_accepted_without_changing_historical_config_schema() -> None:
    config = copy.deepcopy(
        load_configurations(Path(__file__).parents[1] / "configs/protocol_v2_confirmation.yaml")
    )
    config["experiment"]["methods"].append("tpc_centroid")
    validate_protocol_config(config)


@pytest.mark.parametrize("field", ["knn_k", "candidates_per_cluster", "min_cluster_size"])
def test_centroid_rejects_nonpositive_parameters(field: str) -> None:
    kwargs = _arguments(np.eye(2).repeat(2, axis=0), np.eye(2))
    kwargs[field] = 0
    with pytest.raises(ValueError, match=field):
        tpc_centroid_selector(**kwargs, rng=np.random.default_rng(7))
