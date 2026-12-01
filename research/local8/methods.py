"""Exact local target blocks and sampled far-field conditional coverage.

For each candidate its own stratum and the next highest-affinity raw-mean strata
are integrated exactly; remaining population contributions are estimated using
supplied probability-sample weights. Fixed-state design unbiasedness is not a guarantee
for an adaptively selected batch or a fixed sampled submodular objective. This
is an attributed near/far difference-estimator adaptation, not new theory.
No labels, file loading, audit table, encoder inference or fitted clustering.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.distance import cdist


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Exact-local conditional selector deadline expired")


def _ids(values, name, n=None):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds signed 64-bit IDs")
    array = array.astype(np.int64, copy=False)
    if len(np.unique(array)) != len(array) or np.any(array < 0):
        raise ValueError(f"{name} must contain distinct nonnegative IDs")
    if n is not None and np.any(array >= n):
        raise ValueError(f"{name} contains an out-of-range local ID")
    return array


def _features(values):
    array = np.asarray(values)
    if (array.ndim != 2 or not array.shape[0] or not array.shape[1]
            or array.dtype != np.float64 or not np.isfinite(array).all()):
        raise ValueError("features must be a nonempty finite float64 row matrix")
    if not np.allclose(np.sum(array * array, axis=1, dtype=np.float64),
                       1.0, rtol=0, atol=1e-12):
        raise ValueError("features must already have unit row norms")
    return array


def _groups(values, n):
    groups = np.asarray(values)
    if (groups.shape != (n,) or groups.dtype.kind not in "iu"
            or not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))):
        raise ValueError("groups must completely partition rows with IDs 0 through J-1")
    return groups.astype(np.int64, copy=False)


def _count(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _kernel(x, facilities, targets, deadline):
    _check(deadline)
    values = cdist(x[facilities], x[targets], "sqeuclidean")
    np.negative(values, out=values)
    np.exp(values, out=values)
    _check(deadline)
    return values


def _geometry(x, ids, candidates, groups, local_count, deadline):
    """Geometry-only setup; no candidate-to-target kernel evaluations."""
    _check(deadline)
    count = _count(local_count, "local_count", 1)
    group_count = int(groups.max()) + 1
    if count > group_count or not len(candidates):
        raise ValueError("local_count exceeds groups or candidate bank is empty")
    candidates = candidates[np.argsort(ids[candidates], kind="stable")]
    members = [np.flatnonzero(groups == j) for j in range(group_count)]
    means = np.stack([x[index].mean(axis=0, dtype=np.float64) for index in members])
    prototype = np.exp(-2.0 + 2.0 * (x[candidates] @ means.T))
    # Integrate exactly r WHOLE certainty strata, always including the own
    # stratum. This removes entire nonnegative per-stratum variance terms;
    # a singleton diagonal correction would not have that same property.
    own_groups = groups[candidates]
    ordered_groups = np.argsort(-prototype, axis=1, kind="stable")
    selected_groups = np.empty((len(candidates), count), dtype=np.int64)
    selected_groups[:, 0] = own_groups
    if count > 1:
        other_groups = ordered_groups[ordered_groups != own_groups[:, None]].reshape(len(candidates), group_count - 1)
        selected_groups[:, 1:] = other_groups[:, :count - 1]
    sizes = np.array([len(index) for index in members], dtype=np.int64)
    near_pairs = int(sizes[selected_groups].sum())
    own_inside = np.any(selected_groups == groups[candidates, None], axis=1)
    if not np.all(own_inside):
        raise AssertionError("own stratum must be included in every certainty block")
    _check(deadline)
    return {"candidate_local_ids": candidates.copy(), "candidate_ids": ids[candidates].copy(),
            "selected_group_ids": selected_groups.copy(), "group_sizes": sizes,
            "group_members": members, "raw_member_means": means,
            "own_row_inside_groups": own_inside,
            "known_self_atom_count": 0,
            "near_kernel_entries": near_pairs,
            "prototype_dot_queries": len(candidates) * group_count,
            "mean_coordinates": int(x.size), "population_size": len(x),
            "local_count": count,
            "geometry_contract": ("exactly r whole certainty strata: own stratum, then r-1 other "
                                  "groups ranked by exp(-2+2*c dot raw_mu); computed ties by group ID")}


def build_neighborhood(features, pool_ids, candidate_local_ids, groups,
                       local_count=8, deadline=None):
    """Describe near geometry and its exact pair budget without any outcomes.

    Supplied candidates must already be eligible. This helper constructs no
    candidate-to-population kernel or prior coverage. A production select call
    repeats and pays its own geometry; external descriptions are not accepted.
    """
    started = time.monotonic()
    _check(deadline)
    x = _features(features)
    ids = _ids(pool_ids, "pool_ids")
    if len(ids) != len(x):
        raise ValueError("pool_ids must map every feature row")
    candidates = _ids(candidate_local_ids, "candidate_local_ids", len(x))
    group_ids = _groups(groups, len(x))
    result = _geometry(x, ids, candidates, group_ids, local_count, deadline)
    result["seconds"] = time.monotonic() - started
    return result


def _materialize_near(x, neighborhood, deadline):
    """Sparse row/column/value arrays; group batching avoids dense C-by-N storage."""
    candidates = neighborhood["candidate_local_ids"]
    selected = neighborhood["selected_group_ids"]
    row_parts, column_parts, kernel_parts = [], [], []
    computed = 0
    for group, members in enumerate(neighborhood["group_members"]):
        _check(deadline)
        rows = np.flatnonzero(np.any(selected == group, axis=1))
        if not len(rows):
            continue
        values = _kernel(x, candidates[rows], members, deadline)
        row_parts.append(np.repeat(rows, len(members)))
        column_parts.append(np.tile(members, len(rows)))
        kernel_parts.append(values.ravel())
        computed += values.size
    if computed != neighborhood["near_kernel_entries"]:
        raise AssertionError("actual group-batch pair count differs from geometry")
    _check(deadline)
    return {"rows": np.concatenate(row_parts).astype(np.int64, copy=False),
            "columns": np.concatenate(column_parts).astype(np.int64, copy=False),
            "kernel": np.concatenate(kernel_parts),
            "computed_kernel_entries": int(computed),
            "known_self_atom_count": 0}


def select(features, pool_ids, candidate_local_ids, prior_local_ids,
           target_local_ids, weights, batch_size, groups, local_count=8,
           deadline=None):
    """Select with paid exact near sums plus weighted sampled far residuals.

    Kernel exp(-squared Euclidean distance), bandwidth one. Candidates/targets
    are canonicalized by original global ID; weights move with sampled targets.
    Already-selected prior candidates are excluded, all other supplied candidates
    remain eligible. Each method computes its own full q and updates q with its
    own chosen row after every selection, including the last. No estimated gain
    is clipped. Deadline is absolute time.monotonic, or None.
    """
    started = time.monotonic()
    _check(deadline)
    x = _features(features)
    n = len(x)
    ids = _ids(pool_ids, "pool_ids")
    if len(ids) != n:
        raise ValueError("pool_ids must map every feature row")
    candidates = _ids(candidate_local_ids, "candidate_local_ids", n)
    prior = _ids(prior_local_ids, "prior_local_ids", n)
    targets = _ids(target_local_ids, "target_local_ids", n)
    group_ids = _groups(groups, n)
    mass = np.asarray(weights)
    if (not len(targets) or mass.shape != targets.shape or mass.dtype != np.float64
            or not np.isfinite(mass).all() or np.any(mass <= 0)
            or not np.isclose(mass.sum(dtype=np.float64), 1.0, atol=1e-12, rtol=0)):
        raise ValueError("nonempty positive float64 design weights summing to one required")
    batch = _count(batch_size, "batch_size")
    candidates = candidates[~np.isin(candidates, prior)]
    if not len(candidates) or batch > len(candidates):
        raise ValueError("batch exceeds the nonempty eligible candidate bank")
    prior = prior[np.argsort(ids[prior], kind="stable")]
    target_order = np.argsort(ids[targets], kind="stable")
    targets, mass = targets[target_order].copy(), mass[target_order].copy()
    stage = {"validation": time.monotonic() - started}

    tick = time.monotonic()
    neighborhood = _geometry(x, ids, candidates, group_ids, local_count, deadline)
    candidates = neighborhood["candidate_local_ids"]
    candidate_ids = neighborhood["candidate_ids"]
    stage["neighborhood_geometry"] = time.monotonic() - tick
    tick = time.monotonic()
    near = _materialize_near(x, neighborhood, deadline)
    stage["exact_near_kernel"] = time.monotonic() - tick
    tick = time.monotonic()
    q = (_kernel(x, prior, np.arange(n), deadline).max(axis=0)
         if len(prior) else np.zeros(n, dtype=np.float64))
    stage["full_prior_q"] = time.monotonic() - tick
    sampled_q_initial = q[targets].copy()
    tick = time.monotonic()
    sampled_kernel = _kernel(x, candidates, targets, deadline)
    sampled_near = candidates[:, None] == targets[None, :]
    for slot in range(neighborhood["local_count"]):
        sampled_near |= (neighborhood["selected_group_ids"][:, slot, None]
                         == group_ids[targets][None, :])
    stage["sample_kernel_and_mask"] = time.monotonic() - tick
    stage.update(known_means=0.0, far_scores=0.0, own_q_updates=0.0)
    work = {"full_prior_q": n * len(prior),
            "exact_near_kernel": int(near["computed_kernel_entries"]),
            "sampled_candidates": len(candidates) * len(targets),
            "own_selected_to_population": 0}
    active = np.ones(len(candidates), dtype=bool)
    chosen, chosen_local, gains = [], [], []
    initial = initial_known = initial_far = None
    overlap = []
    iterations = max(1, batch)
    for step in range(iterations):
        _check(deadline)
        tick = time.monotonic()
        near_gain = np.maximum(near["kernel"] - q[near["columns"]], 0.0)
        known = np.bincount(near["rows"], weights=near_gain,
                            minlength=len(candidates)) / n
        stage["known_means"] += time.monotonic() - tick
        tick = time.monotonic()
        scores = np.zeros(len(candidates), dtype=np.float64)
        for first in range(0, len(targets), 128):
            _check(deadline)
            stop = first + 128
            far = np.maximum(sampled_kernel[:, first:stop] - q[targets[first:stop]][None, :], 0.0)
            far[sampled_near[:, first:stop]] = 0.0
            scores += (far * mass[None, first:stop]).sum(axis=1, dtype=np.float64)
        if initial is None:
            initial_known, initial_far = known.copy(), scores.copy()
        scores += known
        # No clipping of estimated scores and no rounded/epsilon tie policy.
        stage["far_scores"] += time.monotonic() - tick
        if initial is None:
            initial = scores.copy()
        if not batch:
            break
        eligible = np.flatnonzero(active)
        winner = int(eligible[np.argmax(scores[eligible])])
        chosen.append(int(candidate_ids[winner]))
        chosen_local.append(int(candidates[winner]))
        gains.append(float(scores[winner]))
        overlap.append(bool(np.any(targets == candidates[winner])))
        active[winner] = False
        tick = time.monotonic()
        q = np.maximum(q, _kernel(x, candidates[winner:winner + 1], np.arange(n), deadline)[0])
        work["own_selected_to_population"] += n
        stage["own_q_updates"] += time.monotonic() - tick
    _check(deadline)
    elapsed = time.monotonic() - started
    total_kernel = int(sum(work.values()))
    prototype_queries = int(neighborhood["prototype_dot_queries"])
    mean_coordinates = int(neighborhood["mean_coordinates"])
    return {"selected_ids": chosen, "selected_local_ids": chosen_local,
            "gains": gains, "per_step_estimated_gains": gains.copy(),
            "initial_candidate_ids": candidate_ids.copy(),
            "candidate_local_ids": candidates.copy(),
            "initial_gains": initial, "initial_known_means": initial_known,
            "initial_sampled_far_gains": initial_far,
            "target_local_ids": targets, "target_ids": ids[targets].copy(), "weights": mass,
            "sampled_q_initial": sampled_q_initial,
            "final_population_coverage": q.copy(),
            "selected_target_sample_overlap": overlap,
            "selected_target_sample_overlap_count": int(sum(overlap)),
            "computed_kernel_entries": total_kernel, "kernel_entries_by_stage": work,
            "near_kernel_entries": int(near["computed_kernel_entries"]),
            "near_cache_entries": len(near["rows"]),
            "known_self_atom_count": int(near["known_self_atom_count"]),
            "prototype_dot_queries": prototype_queries, "mean_coordinates": mean_coordinates,
            "distance_equivalent_work_proxy": total_kernel + prototype_queries + n,
            "selected_group_ids": neighborhood["selected_group_ids"].copy(),
            "group_sizes": neighborhood["group_sizes"].copy(),
            "local_count": neighborhood["local_count"],
            "population_size": n, "candidate_count": len(candidates),
            "prior_count": len(prior), "sample_count": len(targets),
            "stage_seconds": stage, "cold_seconds": elapsed,
            "cold_production_seconds": elapsed,
            "retained_kernel_and_index_bytes": int(
                near["rows"].nbytes + near["columns"].nbytes + near["kernel"].nbytes
                + sampled_kernel.nbytes + sampled_near.nbytes + q.nbytes),
            "sum_contract": "float64 sparse near bincount; float64 far target chunks of 128; exact computed global-ID ties",
            "scope": "Sequential exact-near plus sampled-far heuristic; fixed-current-set design unbiasedness only"}
