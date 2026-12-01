"""Developmental conditional-coverage target quadrature, with paid preprocessing.

Known ingredients: finite-population stratified sampling, Neyman allocation,
facility-location greedy and lazy greedy.  This module is a context-specific
adaptation, not a new approximation theorem.  No labels, data loading or audit
kernel can enter its constructors.  Features and a frozen bank/partition/prior
are supplied inputs; their original construction is outside the cost scope.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import time

import numpy as np
from scipy.spatial.distance import cdist


METHODS = (
    "global_uniform_256", "mass_stratified_256", "residual_variance_256",
    "contrast_variance_256", "cost_matched_global_uniform",
    "cost_matched_mass_stratified",
)


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("conditional-compression deadline exceeded")


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _ids(values, name, n=None):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    array = array.astype(np.int64, copy=False)
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} contains duplicates")
    if np.any(array < 0) or (n is not None and np.any(array >= n)):
        raise ValueError(f"{name} outside its index universe")
    return array


def _features(values):
    array = np.asarray(values)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError("features must be a nonempty row matrix")
    if array.dtype != np.float64 or not np.isfinite(array).all():
        raise ValueError("features must be finite float64")
    if not np.allclose(np.sum(array * array, axis=1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("features must already have unit row norm within 1e-12")
    return array


def _seed(seed, namespace, context):
    payload = json.dumps([int(seed), namespace, context], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "big")


def _kernel(features, facility_ids, target_ids, deadline=None):
    _check(deadline)
    result = cdist(features[facility_ids], features[target_ids], "sqeuclidean")
    np.negative(result, out=result)
    np.exp(result, out=result)
    _check(deadline)
    return result


def _prior_q(features, prior_ids, targets, deadline):
    if not len(prior_ids):
        return np.zeros(len(targets), dtype=np.float64)
    return _kernel(features, prior_ids, targets, deadline).max(axis=0)


def allocate_targets(group_sizes, variances, budget):
    """Integer Neyman proxy minimizer under one-per-group and capacity bounds.

    Each extra slot has decrease n_j^2 v_j / (m_j (m_j+1)).
    The finite-population correction subtracts a quota-independent constant.
    Ties follow group ID.  If all available variances are zero, the remaining
    slots use the equal-variance mass allocation, rather than one-group dumping.
    """
    sizes = _ids_group_sizes(group_sizes)
    variances = np.asarray(variances, dtype=np.float64)
    if variances.shape != sizes.shape or not np.isfinite(variances).all() or np.any(variances < 0):
        raise ValueError("variances must be finite nonnegative, one per group")
    budget = _integer(budget, "budget", len(sizes))
    if budget > int(sizes.sum()):
        raise ValueError("budget exceeds target population")
    allocation = np.ones(len(sizes), dtype=np.int64)
    for _ in range(budget - len(sizes)):
        eligible = allocation < sizes
        proxy = variances if np.any(variances[eligible] > 0) else np.ones(len(sizes))
        benefits = sizes.astype(np.float64) ** 2 * proxy / (allocation * (allocation + 1))
        benefits[~eligible] = -np.inf
        allocation[int(np.argmax(benefits))] += 1
    return allocation


def _ids_group_sizes(values):
    array = np.asarray(values)
    if array.ndim != 1 or not len(array) or array.dtype.kind not in "iu" or np.any(array < 1):
        raise ValueError("group_sizes must contain positive integers")
    return array.astype(np.int64, copy=False)


def _sample(groups, allocation, permutations):
    target_ids = np.concatenate([p[:int(m)] for p, m in zip(permutations, allocation)])
    weights = np.concatenate([
        np.full(int(m), len(g) / (sum(map(len, groups)) * int(m)), dtype=np.float64)
        for g, m in zip(groups, allocation)
    ])
    order = np.argsort(target_ids, kind="stable")
    return target_ids[order], weights[order]


def construct_coresets(features, pool_ids, candidate_local_ids, prior_local_ids,
                       target_groups, settings, deadline=None):
    """Construct six frozen quadrature schemes; return ndarrays for NPZ sealing.

    Record ``counted_work`` is cold per-record preprocessing, even where this
    invocation shares paid full-q/landmark computation between records.  Static
    controls intentionally have sampled_q=None until materialization: they do
    not receive free full-population prior coverage.  No production candidate
    matrix is built or provided here.
    """
    started = time.monotonic()
    x = _features(features)
    n = len(x)
    pool_ids = _ids(pool_ids, "pool_ids")
    if len(pool_ids) != n:
        raise ValueError("pool_ids must map every target row")
    candidates = _ids(candidate_local_ids, "candidate_local_ids", n)
    prior = _ids(prior_local_ids, "prior_local_ids", n)
    if not np.isin(prior, candidates).all():
        raise ValueError("the fixed prior must be a subset of the frozen bank")
    candidates = candidates[~np.isin(candidates, prior)]
    candidates = candidates[np.argsort(pool_ids[candidates], kind="stable")]
    if not len(candidates):
        raise ValueError("no remaining candidate")
    raw_groups = np.asarray(target_groups)
    if raw_groups.shape != (n,) or raw_groups.dtype.kind not in "iu":
        raise ValueError("target_groups must be an integer vector over all targets")
    group_ids = np.unique(raw_groups)
    if not np.array_equal(group_ids, np.arange(len(group_ids))):
        raise ValueError("target_groups must be complete contiguous IDs from zero")
    groups = [np.flatnonzero(raw_groups == j) for j in group_ids]
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    budget = _integer(settings.get("target_budget", 256), "target_budget", len(groups))
    if budget > n:
        raise ValueError("target_budget exceeds population")
    landmark_count = min(len(candidates), _integer(settings.get("landmark_count", 16), "landmark_count", 2))
    draws = _integer(settings.get("draws", 3), "draws", 1)
    seed = _integer(settings["seed"], "seed")
    if settings.get("bandwidth", 1.0) != 1.0 or settings.get("features_are_unit_normalized") is not True:
        raise ValueError("this frozen prototype requires h=1 and supplied unit features")
    context_key = [pool_ids.tolist(), pool_ids[prior].tolist()]
    common_context_seconds = time.monotonic() - started
    landmark_selection_start = time.monotonic()
    landmark_seed = _seed(seed, "landmarks", context_key)
    landmarks = np.random.default_rng(landmark_seed).choice(candidates, landmark_count, replace=False)
    landmarks = landmarks[np.argsort(pool_ids[landmarks], kind="stable")]
    landmark_selection_seconds = time.monotonic() - landmark_selection_start
    all_targets = np.arange(n, dtype=np.int64)
    prep_start = time.monotonic()
    q = _prior_q(x, prior, all_targets, deadline)
    q_seconds = time.monotonic() - prep_start
    landmark_start = time.monotonic()
    landmark_kernel = _kernel(x, landmarks, all_targets, deadline)
    residuals = np.maximum(landmark_kernel - q[None, :], 0.0)
    landmark_seconds = time.monotonic() - landmark_start
    # Sorted landmark rows make np.argmax's first exact float tie a global-ID tie.
    anchor_row = int(np.argmax(residuals.mean(axis=1, dtype=np.float64)))
    anchor = int(landmarks[anchor_row])
    allocation_start = time.monotonic()
    residual_variances = np.array([
        float(np.var(residuals[:, g], axis=1, ddof=1).mean()) if len(g) > 1 else 0.0
        for g in groups
    ])
    contrasts = np.delete(residuals - residuals[anchor_row], anchor_row, axis=0)
    contrast_variances = np.array([
        float(np.var(contrasts[:, g], axis=1, ddof=1).mean())
        if len(g) > 1 and len(contrasts) else 0.0 for g in groups
    ])
    variance_seconds = time.monotonic() - allocation_start
    allocations, allocation_times = {}, {}
    for name, proxy in (("mass_stratified_256", np.ones(len(groups))),
                        ("residual_variance_256", residual_variances),
                        ("contrast_variance_256", contrast_variances)):
        allocation_start = time.monotonic()
        allocations[name] = allocate_targets(sizes, proxy, budget)
        allocation_times[name] = time.monotonic() - allocation_start
    adaptive_work = n * len(prior) + n * landmark_count + budget * len(candidates)
    equivalent_budget = min(n, adaptive_work // (len(candidates) + len(prior)))
    if equivalent_budget < len(groups):
        raise ValueError("cost-matched target budget cannot retain all strata")
    allocation_start = time.monotonic()
    allocations["cost_matched_mass_stratified"] = allocate_targets(sizes, np.ones(len(groups)), equivalent_budget)
    allocation_times["cost_matched_mass_stratified"] = time.monotonic() - allocation_start
    methods = {name: [] for name in METHODS}
    adaptive_names = {"residual_variance_256", "contrast_variance_256"}
    for draw in range(draws):
        _check(deadline)
        sample_seed = _seed(seed, "target_samples", [context_key, draw])
        # Independent stream from landmarks; common permutations give paired,
        # nested samples across different quotas without changing marginals.
        permutation_start = time.monotonic()
        rng = np.random.default_rng(sample_seed)
        permutations = [rng.permutation(g) for g in groups]
        global_seed = _seed(seed, "global_targets", [context_key, draw])
        global_permutation = np.random.default_rng(global_seed).permutation(n)
        permutation_seconds = time.monotonic() - permutation_start
        for name in METHODS:
            sample_start = time.monotonic()
            m = equivalent_budget if name.startswith("cost_matched_") else budget
            allocation = allocations.get(name)
            if allocation is None:
                targets = np.sort(global_permutation[:m])
                weights = np.full(m, 1.0 / m, dtype=np.float64)
            else:
                targets, weights = _sample(groups, allocation, permutations)
            is_adaptive = name in adaptive_names
            # Both adaptive allocations pay all actual shared variance work;
            # this is conservative cold accounting, never a free audit slice.
            cold_times = {"common_context": common_context_seconds,
                          "landmark_selection": landmark_selection_seconds if is_adaptive else 0.0,
                          "full_prior_q": q_seconds if is_adaptive else 0.0,
                          "landmarks": landmark_seconds if is_adaptive else 0.0,
                          "variance_statistics": variance_seconds if is_adaptive else 0.0,
                          "allocation": allocation_times.get(name, 0.0),
                          "sampling_permutations": permutation_seconds,
                          "sampling": time.monotonic() - sample_start}
            work = {"full_prior_q": n * len(prior) if is_adaptive else 0,
                    "landmarks": n * landmark_count if is_adaptive else 0,
                    "sampled_prior_q": 0, "sampled_candidates": 0}
            methods[name].append({
                "method": name, "draw": draw,
                "sample_seed": global_seed if allocation is None else sample_seed,
                "sample_namespace": "global_targets" if allocation is None else "target_samples",
                "sampling_timing_scope": "conservative: both paired global and group permutations charged",
                "variance_timing_scope": "adaptive methods each pay both variance summaries; no free shared work",
                "target_local_ids": targets, "target_ids": pool_ids[targets],
                "weights": weights, "sampled_q": q[targets].copy() if is_adaptive else None,
                "allocations": None if allocation is None else allocation.copy(),
                "sample_count": int(m), "population_size": n,
                "candidate_count": len(candidates), "prior_count": len(prior),
                "landmark_count": landmark_count if is_adaptive else 0,
                "landmark_local_ids": landmarks.copy() if is_adaptive else np.array([], dtype=np.int64),
                "counted_work": work, "stage_seconds": cold_times,
            })
    return {
        "context": {"candidate_local_ids": candidates, "candidate_ids": pool_ids[candidates],
                    "prior_local_ids": prior, "prior_ids": pool_ids[prior],
                    "landmark_local_ids": landmarks, "landmark_ids": pool_ids[landmarks],
                    "anchor_local_id": anchor, "anchor_id": int(pool_ids[anchor]),
                    "landmark_seed": landmark_seed, "group_sizes": sizes,
                    "nonlandmark_candidate_ids": pool_ids[candidates[~np.isin(candidates, landmarks)]],
                    "residual_variances": residual_variances,
                    "contrast_variances": contrast_variances,
                    "equivalent_budget": int(equivalent_budget),
                    "adaptive_cold_kernel_entries": int(adaptive_work)},
        "methods": methods,
        "shared_preprocessing": {"full_prior_q_entries": n * len(prior),
                                 "landmark_entries": n * landmark_count,
                                 "seconds": time.monotonic() - started,
                                 "scope": "invocation sharing; not per-method cold cost"},
    }


def materialize_coreset(features, candidate_local_ids, prior_local_ids, record, deadline=None):
    """Fresh production matrix, never a slice from an external audit matrix."""
    operation_start = time.monotonic()
    x = _features(features)
    candidates = _ids(candidate_local_ids, "candidate_local_ids", len(x))
    prior = _ids(prior_local_ids, "prior_local_ids", len(x))
    targets = _ids(record["target_local_ids"], "target_local_ids", len(x))
    work = dict(record["counted_work"])
    times = dict(record["stage_seconds"])
    times["materialize_validation"] = time.monotonic() - operation_start
    start = time.monotonic()
    kernel = _kernel(x, candidates, targets, deadline)
    work["sampled_candidates"] = len(candidates) * len(targets)
    times["sampled_candidates"] = time.monotonic() - start
    start = time.monotonic()
    if record["sampled_q"] is None:
        q = _prior_q(x, prior, targets, deadline)
        work["sampled_prior_q"] = len(prior) * len(targets)
    else:
        q = np.asarray(record["sampled_q"], dtype=np.float64).copy()
    times["sampled_prior_q"] = time.monotonic() - start
    # Actual repeated A-by-sample entries are counted above even though their
    # values existed in paid landmark columns.  Unique ordered pair count is
    # reported separately; it is not substituted for actual work.
    adaptive = record["sampled_q"] is not None
    unique_pairs = (record["population_size"] * (len(prior) + record["landmark_count"])
                    + (len(candidates) - record["landmark_count"]) * len(targets)
                    if adaptive else (len(candidates) + len(prior)) * len(targets))
    return {"kernel": kernel, "weights": np.asarray(record["weights"]).copy(), "q": q,
            "counted_work": work, "stage_seconds": times,
            "cold_kernel_entries": int(sum(work.values())),
            "cold_unique_ordered_pairs": int(unique_pairs),
            "cold_seconds_before_greedy": float(sum(times.values())),
            "retained_array_bytes": int(kernel.nbytes + q.nbytes + np.asarray(record["weights"]).nbytes)}


def weighted_greedy(kernel_candidates_by_targets, weights, target_q, candidate_ids,
                    budget, deadline=None, lazy=False, target_chunk_size=128):
    """Same-engine dense/lazy conditional FL; exact float ties use global IDs.

    Scores sum fixed target chunks in float64.  Stale lazy gains are ordinary
    submodular upper bounds in real arithmetic; this prototype is a numerical
    implementation, not an interval-certified floating-point algorithm.
    """
    start = time.monotonic()
    kernel = np.asarray(kernel_candidates_by_targets)
    weights = np.asarray(weights)
    q = np.asarray(target_q)
    ids = _ids(candidate_ids, "candidate_ids")
    if kernel.ndim != 2 or kernel.dtype != np.float64 or not np.isfinite(kernel).all():
        raise ValueError("kernel must be a finite float64 matrix")
    if np.any(kernel < 0) or np.any(kernel > 1):
        raise ValueError("kernel entries must be in [0,1]")
    if kernel.shape[0] != len(ids) or not kernel.shape[1]:
        raise ValueError("candidate IDs and nonempty target matrix must agree")
    if weights.shape != (kernel.shape[1],) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("weights must be finite strictly positive target weights")
    if q.shape != weights.shape or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1):
        raise ValueError("q must be finite target coverage in [0,1]")
    budget = _integer(budget, "budget")
    if budget > len(ids):
        raise ValueError("budget exceeds eligible candidates")
    chunk = _integer(target_chunk_size, "target_chunk_size", 1)
    order = np.argsort(ids, kind="stable")
    kernel, ids = kernel[order], ids[order]
    covered = q.astype(np.float64, copy=True)
    baseline = covered.copy()
    selected, gain_trace, objective_trace = [], [], []
    score_evaluations = 0
    kernel_entries_scored = 0

    def scores(rows):
        nonlocal score_evaluations, kernel_entries_scored
        _check(deadline)
        values = np.zeros(len(rows), dtype=np.float64)
        for first in range(0, kernel.shape[1], chunk):
            stop = first + chunk
            values += (np.maximum(kernel[rows, first:stop] - covered[first:stop], 0.0)
                       * weights[first:stop]).sum(axis=1, dtype=np.float64)
        score_evaluations += len(rows)
        kernel_entries_scored += len(rows) * kernel.shape[1]
        return values

    initial = scores(np.arange(len(ids))) if budget else np.zeros(len(ids), dtype=np.float64)
    heap = [(-float(gain), int(ids[row]), row, 0) for row, gain in enumerate(initial)]
    heapq.heapify(heap)
    active = np.ones(len(ids), dtype=bool)
    for step in range(budget):
        _check(deadline)
        if lazy:
            while True:
                negative, _, row, stamp = heapq.heappop(heap)
                if stamp == step:
                    gain = -negative
                    break
                gain = float(scores(np.array([row]))[0])
                heapq.heappush(heap, (-gain, int(ids[row]), row, step))
        else:
            rows = np.flatnonzero(active)
            values = initial if step == 0 else scores(rows)
            pick = int(np.argmax(values))
            row, gain = int(rows[pick]), float(values[pick])
        active[row] = False
        covered = np.maximum(covered, kernel[row])
        selected.append(int(ids[row]))
        gain_trace.append(gain)
        objective_trace.append(float(np.sum((covered - baseline) * weights, dtype=np.float64)))
    return {"selected_ids": selected, "gains": gain_trace,
            "conditional_objectives": objective_trace,
            "initial_candidate_ids": ids.copy(), "initial_gains": initial,
            "score_evaluations": score_evaluations,
            "kernel_entries_scored": kernel_entries_scored,
            "seconds": time.monotonic() - start, "lazy": bool(lazy),
            "sum_contract": f"float64 target chunks of {chunk}; exact score ties lowest global ID"}
