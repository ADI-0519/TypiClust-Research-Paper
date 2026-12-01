"""Sequential sampled conditional coverage with exact candidate self mass.

This pure numerical module accepts a fixed sampling design; it never loads data,
labels or an audit matrix.  For a fixed current set and candidate, the correction
is a coefficient-one difference estimator with known self-atom population mean.
It preserves design unbiasedness when the supplied stratified quadrature is
unbiased.  Adaptive selected prefixes are not independent of the fixed sample:
this sequential heuristic is not a new fixed sampled submodular objective and
has no claimed inherited greedy approximation or accuracy guarantee.

The caller owns deadlines and sampling.  Features must already be float64 unit
rows.  The kernel is exp(-squared Euclidean distance), with bandwidth one.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial.distance import cdist


TARGET_CHUNK_SIZE = 128


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("self-correction acquisition deadline exceeded")


def _ids(values, name, n=None):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds signed 64-bit IDs")
    array = array.astype(np.int64, copy=False)
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} contains duplicate IDs")
    if np.any(array < 0) or (n is not None and np.any(array >= n)):
        raise ValueError(f"{name} contains an out-of-range ID")
    return array


def _features(values):
    array = np.asarray(values)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError("features must be a nonempty row matrix")
    if array.dtype != np.float64 or not np.isfinite(array).all():
        raise ValueError("features must be finite float64")
    if not np.allclose(np.sum(array * array, axis=1, dtype=np.float64),
                       1.0, rtol=0, atol=1e-12):
        raise ValueError("features must already have unit row norm within 1e-12")
    return array


def _kernel(features, facility_ids, target_ids, deadline):
    _check(deadline)
    matrix = cdist(features[facility_ids], features[target_ids], "sqeuclidean")
    np.negative(matrix, out=matrix)
    np.exp(matrix, out=matrix)
    _check(deadline)
    return matrix


def select(features, pool_ids, candidate_local_ids, prior_local_ids,
           target_local_ids, weights, batch_size, correct_self: bool,
           deadline=None):
    """Return a deterministic selected batch and charged numerical metadata.

    ``pool_ids[i]`` maps feature row i to an original nonnegative global ID.
    Supplied candidates are all retained except an already selected prior ID.
    Targets are distinct sampled pool rows with positive float64 design weights
    summing to one; sorting carries their weights with them.  Candidate and
    target orders are canonicalized by original global ID without mutation.

    At each step, sampled coverage q_S is exact on sampled target rows.  The
    uncorrected score is sum_i w_i [K(i,c)-q_S(i)]_+.  Corrected mode additionally
    computes exact candidate coverage q_C, then adds
    (1/N - sampled_weight_of_c) * (1-q_C(c)).  No score is clipped.  All computed
    score ties use the smallest global candidate ID.  Corrected mode computes
    a new selected-to-candidate kernel row after EVERY choice, including the last;
    repeated/overlapping entries are charged again rather than deducted.

    ``deadline`` is an absolute time.monotonic deadline, or None.  This routine
    does not sample targets, fit clustering, infer embeddings or read labels.
    """
    started = time.monotonic()
    _check(deadline)
    x = _features(features)
    n = len(x)
    global_ids = _ids(pool_ids, "pool_ids")
    if len(global_ids) != n:
        raise ValueError("pool_ids must map every feature row")
    candidates = _ids(candidate_local_ids, "candidate_local_ids", n)
    prior = _ids(prior_local_ids, "prior_local_ids", n)
    targets = _ids(target_local_ids, "target_local_ids", n)
    if not len(targets):
        raise ValueError("target_local_ids must be nonempty")
    target_weights = np.asarray(weights)
    if (target_weights.shape != targets.shape or target_weights.dtype != np.float64
            or not np.isfinite(target_weights).all() or np.any(target_weights <= 0)):
        raise ValueError("weights must be finite positive float64, one per target")
    if not np.isclose(target_weights.sum(dtype=np.float64), 1.0, rtol=0, atol=1e-12):
        raise ValueError("stratified design weights must sum to one")
    if (isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 0):
        raise ValueError("batch_size must be a nonnegative integer")
    if type(correct_self) is not bool:
        raise ValueError("correct_self must be a Python boolean")
    batch_size = int(batch_size)
    candidates = candidates[~np.isin(candidates, prior)]
    candidates = candidates[np.argsort(global_ids[candidates], kind="stable")]
    if not len(candidates) or batch_size > len(candidates):
        raise ValueError("batch_size exceeds the nonempty eligible candidate bank")
    prior = prior[np.argsort(global_ids[prior], kind="stable")]
    target_order = np.argsort(global_ids[targets], kind="stable")
    targets = targets[target_order].copy()
    target_weights = target_weights[target_order].copy()
    candidate_ids = global_ids[candidates].copy()
    target_position = {int(row): index for index, row in enumerate(targets)}
    self_weights = np.array([
        target_weights[target_position[int(row)]] if int(row) in target_position else 0.0
        for row in candidates
    ], dtype=np.float64)
    stage_seconds = {"validation": time.monotonic() - started,
                     "candidate_targets": 0.0, "prior_targets": 0.0,
                     "prior_candidates": 0.0, "greedy_scoring": 0.0,
                     "target_updates": 0.0, "candidate_updates": 0.0}
    kernel_entries = {"candidate_targets": 0, "prior_targets": 0,
                      "prior_candidates": 0, "selected_to_candidates": 0}

    stage_started = time.monotonic()
    candidate_kernel = _kernel(x, candidates, targets, deadline)
    kernel_entries["candidate_targets"] = len(candidates) * len(targets)
    stage_seconds["candidate_targets"] = time.monotonic() - stage_started

    stage_started = time.monotonic()
    if len(prior):
        sampled_q = _kernel(x, prior, targets, deadline).max(axis=0)
        kernel_entries["prior_targets"] = len(prior) * len(targets)
    else:
        sampled_q = np.zeros(len(targets), dtype=np.float64)
    stage_seconds["prior_targets"] = time.monotonic() - stage_started
    sampled_q_initial = sampled_q.copy()

    candidate_q = None
    stage_started = time.monotonic()
    if correct_self:
        if len(prior):
            candidate_q = _kernel(x, prior, candidates, deadline).max(axis=0)
            kernel_entries["prior_candidates"] = len(prior) * len(candidates)
        else:
            candidate_q = np.zeros(len(candidates), dtype=np.float64)
    stage_seconds["prior_candidates"] = time.monotonic() - stage_started
    candidate_q_initial = None if candidate_q is None else candidate_q.copy()

    score_evaluations = 0

    def scores():
        nonlocal score_evaluations
        score_start = time.monotonic()
        _check(deadline)
        values = np.zeros(len(candidates), dtype=np.float64)
        for first in range(0, len(targets), TARGET_CHUNK_SIZE):
            _check(deadline)
            stop = first + TARGET_CHUNK_SIZE
            values += (np.maximum(candidate_kernel[:, first:stop]
                                  - sampled_q[None, first:stop], 0.0)
                       * target_weights[None, first:stop]).sum(axis=1, dtype=np.float64)
        if correct_self:
            values += (1.0 / n - self_weights) * (1.0 - candidate_q)
        # Do not clip corrected scores or insert an epsilon/rounded tie policy.
        score_evaluations += len(candidates)
        stage_seconds["greedy_scoring"] += time.monotonic() - score_start
        return values

    initial = scores()
    active = np.ones(len(candidates), dtype=bool)
    selected_ids, selected_local, gain_trace, sampled_overlap = [], [], [], []
    for step in range(batch_size):
        _check(deadline)
        values = initial if step == 0 else scores()
        eligible = np.flatnonzero(active)
        row = int(eligible[int(np.argmax(values[eligible]))])
        selected_ids.append(int(candidate_ids[row]))
        selected_local.append(int(candidates[row]))
        gain_trace.append(float(values[row]))
        sampled_overlap.append(bool(self_weights[row] > 0.0))
        active[row] = False
        stage_started = time.monotonic()
        sampled_q = np.maximum(sampled_q, candidate_kernel[row])
        stage_seconds["target_updates"] += time.monotonic() - stage_started
        if correct_self:
            stage_started = time.monotonic()
            new_row = _kernel(x, candidates[row:row + 1], candidates, deadline)[0]
            kernel_entries["selected_to_candidates"] += len(candidates)
            candidate_q = np.maximum(candidate_q, new_row)
            stage_seconds["candidate_updates"] += time.monotonic() - stage_started
    _check(deadline)
    elapsed = time.monotonic() - started
    return {
        "selected_ids": selected_ids,
        "selected_local_ids": selected_local,
        "initial_candidate_ids": candidate_ids,
        "candidate_local_ids": candidates.copy(),
        "prior_local_ids": prior.copy(),
        "initial_gains": initial.copy(),
        "gains": gain_trace,
        "per_step_estimated_gains": gain_trace.copy(),
        "sampled_q_initial": sampled_q_initial,
        "final_target_coverage": sampled_q.copy(),
        "candidate_q_initial": candidate_q_initial,
        "final_candidate_coverage": None if candidate_q is None else candidate_q.copy(),
        "target_local_ids": targets,
        "target_ids": global_ids[targets].copy(),
        "weights": target_weights,
        "candidate_sample_weights": self_weights,
        "selected_target_sample_overlap": sampled_overlap,
        "selected_target_sample_overlap_count": int(sum(sampled_overlap)),
        "computed_kernel_entries": int(sum(kernel_entries.values())),
        "kernel_entries_by_stage": kernel_entries,
        "score_evaluations": int(score_evaluations),
        "kernel_entries_scored": int(score_evaluations * len(targets)),
        "stage_seconds": stage_seconds,
        "cold_seconds": elapsed,
        "seconds": elapsed,
        "correct_self": correct_self,
        "population_size": n,
        "candidate_count": len(candidates),
        "prior_count": len(prior),
        "sample_count": len(targets),
        "retained_array_bytes": int(candidate_kernel.nbytes + sampled_q.nbytes
                                    + (0 if candidate_q is None else candidate_q.nbytes)
                                    + target_weights.nbytes + self_weights.nbytes),
        "sum_contract": "float64 target chunks of 128; exact computed ties lowest global ID",
        "scope": ("Sequential corrected-gain heuristic; fixed-current-set design unbiasedness "
                  "only, not an inherited sampled-submodular or accuracy guarantee"),
    }
