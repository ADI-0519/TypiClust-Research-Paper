"""Frozen 1-NN development replay of sealed Local8 selections.

The complete prediction geometry for both feature packages is written and checked
before any training-label file is decoded. This module never runs acquisition,
extracts embeddings, fits a representation, or accesses official test data.
Preservation margins are descriptive screens, not statistical noninferiority.
Only the explicitly hash-attested CIFAR training pickles are deserialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

SCHEMA = "local8-m512-downstream-replay-v1"
PRIMARY = "local8_mass"
EXACT = "full_bank_exact"
DATASETS = {
    "cifar10": ([122, 123, 124], "costmatched_raw_mass", 512, 10),
    "cifar100": ([125, 126, 127], "costmatched_self_mass", 384, 100),
}
ALL_ARMS = {PRIMARY, "costmatched_raw_mass", "costmatched_self_mass"}
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Frozen replay deadline expired; no automatic retry")


def sha256(path: Path, deadline: float | None = None) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            check_deadline(deadline)
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_keys)


def serial(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    """Publish a complete JSON file atomically; never expose an empty binding."""
    path = Path(path)
    temporary = path.with_name(path.name + ".temporary")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(serial(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _integer_ids(values: Any, name: str, *, maximum: int | None = None) -> np.ndarray:
    raw = np.asarray(values)
    require(raw.ndim == 1 and raw.dtype.kind in "iu", f"{name} must be an integer vector")
    require(not np.any(raw < 0) and all(int(v) <= np.iinfo(np.int64).max for v in raw),
            f"{name} contains invalid IDs")
    result = raw.astype(np.int64, copy=False)
    require(len(np.unique(result)) == len(result), f"{name} contains duplicate IDs")
    if maximum is not None:
        require(not np.any(result >= maximum), f"{name} contains out-of-range IDs")
    return result


def normalized_rows(values: Any) -> np.ndarray:
    raw = np.asarray(values)
    require(raw.ndim == 2 and raw.shape[1] > 0 and raw.dtype.kind in "iuf"
            and np.isfinite(raw).all(), "Features must be finite real rows")
    rows = raw.astype(np.float64, copy=False)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    require(np.isfinite(rows).all() and np.isfinite(norms).all(), "Feature normalization overflow")
    return rows / np.maximum(norms, 1e-12)


def nearest_reference_ids(query_features: Any, reference_features: Any,
                          reference_ids: Any, *, query_chunk_size: int = 256,
                          reference_chunk_size: int = 1024,
                          deadline: float | None = None) -> np.ndarray:
    """Float64 normalized squared Euclidean 1-NN; exact ties use global ID.

    Reference rows are globally sorted, and strict improvement across blocks
    preserves the smallest ID on exact ties, independently of either chunk size.
    No labels are accepted by this geometry-only function.
    """
    for value in (query_chunk_size, reference_chunk_size):
        require(type(value) is int and value > 0, "Chunk sizes must be positive integers")
    queries, references = normalized_rows(query_features), normalized_rows(reference_features)
    ids = _integer_ids(reference_ids, "reference_ids")
    require(len(ids) == len(references) > 0, "Reference IDs must match nonempty reference rows")
    require(queries.shape[1] == references.shape[1], "Query/reference feature widths differ")
    order = np.argsort(ids, kind="stable")
    references, ids = references[order], ids[order]
    nearest = np.empty(len(queries), dtype=np.int64)
    for start in range(0, len(queries), query_chunk_size):
        check_deadline(deadline)
        block = queries[start:start + query_chunk_size]
        best_distance = np.full(len(block), np.inf, dtype=np.float64)
        best_ids = np.full(len(block), -1, dtype=np.int64)
        for ref_start in range(0, len(references), reference_chunk_size):
            check_deadline(deadline)
            distances = cdist(block, references[ref_start:ref_start + reference_chunk_size],
                              metric="sqeuclidean")
            require(np.isfinite(distances).all(), "Distance computation overflowed")
            positions = np.argmin(distances, axis=1)
            values = distances[np.arange(len(block)), positions]
            improve = values < best_distance
            best_distance[improve] = values[improve]
            best_ids[improve] = ids[ref_start + positions[improve]]
        nearest[start:start + len(block)] = best_ids
    return nearest


def development_split(seed: int, *, training_count: int = 50000,
                      pool_size: int = 5000, development_size: int = 2000
                      ) -> tuple[np.ndarray, np.ndarray]:
    require(type(seed) is int and seed >= 0, "Seed must be a nonnegative integer")
    require(all(type(v) is int and v > 0 for v in (training_count, pool_size, development_size))
            and pool_size + development_size <= training_count, "Invalid split sizes")
    permutation = np.random.default_rng(seed).permutation(training_count)
    return (np.sort(permutation[:pool_size]),
            np.sort(permutation[pool_size:pool_size + development_size]))


def combined_references(prior: Any, added: Any, pool: Any, queries: Any) -> np.ndarray:
    prior_ids = _integer_ids(prior, "prior")
    added_ids = _integer_ids(added, "added")
    require(len(added_ids) == 10, "A saved batch must add exactly ten references")
    combined = np.sort(np.concatenate((prior_ids, added_ids)))
    require(len(np.unique(combined)) == len(combined), "Prior and own additions overlap")
    require(np.isin(combined, pool).all(), "Selected references are outside the acquisition pool")
    require(not np.intersect1d(combined, queries).size, "Selected references overlap queries")
    return combined


def validate_plan(plan: dict[str, Any]) -> None:
    require(plan.get("schema") == SCHEMA, "Unsupported replay plan schema")
    for key, expected in (("training_count", 50000), ("pool_size", 5000),
                          ("development_size", 2000), ("prefix_lengths", [10, 50]),
                          ("draws", 3), ("batch_size", 10), ("target_budget", 512)):
        require(plan.get(key) == expected, f"The frozen {key} contract changed")
    require(plan.get("decision") == {"mean_deficit_margin": "1/100",
                                    "worst_record_deficit_margin": "3/100"},
            "The prospective descriptive margins changed")
    resources = plan.get("resources", {})
    require(resources.get("cpu_threads") == 8 and type(resources.get("max_seconds")) is int
            and 1 <= resources["max_seconds"] <= 120, "Invalid bounded resource contract")
    require(bool(SHA_PATTERN.fullmatch(plan.get("worker_sha256", ""))), "Worker SHA256 missing")
    packages = plan.get("datasets", [])
    require(isinstance(packages, list) and [p.get("name") for p in packages] == list(DATASETS),
            "Both fixed feature packages are required in their declared order")
    for package in packages:
        name = package["name"]
        seeds, control, width, _ = DATASETS[name]
        require(package.get("seeds") == seeds and package.get("control_arm") == control,
                "Fixed seeds or preselected coverage control changed")
        require(package.get("feature_input", {}).get("shape") == [50000, width],
                "Unexpected feature cache shape")
        require(set(package.get("banks", {})) == {str(s) for s in seeds}, "Incomplete bank grid")
        labels = package.get("label_inputs", [])
        expected_names = ([f"data_batch_{i}" for i in range(1, 6)] if name == "cifar10"
                          else ["train"])
        require([Path(spec.get("path", "")).name for spec in labels] == expected_names,
                "Only the ordered CIFAR training label files may be decoded")
        specs = [package.get(key, {}) for key in
                 ("feature_input", "selection_input", "selection_audit", "history_input")]
        specs.extend(package["banks"].values())
        specs.extend(labels)
        for spec in specs:
            require(isinstance(spec.get("path"), str) and bool(spec["path"])
                    and bool(SHA_PATTERN.fullmatch(spec.get("sha256", ""))),
                    "Every input must have an explicit path and SHA256")


def input_specs(plan: dict[str, Any]) -> dict[str, dict[str, str]]:
    specs = {}
    for package in plan["datasets"]:
        prefix = package["name"] + "/"
        for key in ("feature_input", "selection_input", "selection_audit", "history_input"):
            specs[prefix + key] = package[key]
        specs.update({prefix + "bank/" + seed: spec for seed, spec in package["banks"].items()})
        specs.update({prefix + f"labels/{i}": spec for i, spec in enumerate(package["label_inputs"])})
    return specs


def verify_inputs(specs: dict[str, dict[str, str]], deadline: float) -> dict[str, str]:
    hashes = {}
    for key, spec in specs.items():
        digest = sha256(Path(spec["path"]), deadline)
        require(digest == spec["sha256"], f"Input SHA256 mismatch: {key}")
        hashes[key] = digest
    return hashes


def paired_counts(predicted: Any, reference: Any, targets: Any) -> dict[str, int | float]:
    a, b, truth = (np.asarray(values) for values in (predicted, reference, targets))
    require(a.ndim == 1 and len(a) > 0 and a.shape == b.shape == truth.shape,
            "Paired prediction and target vectors must match")
    own, exact = a == truth, b == truth
    result = {"count": len(a), "correct": int(own.sum()), "reference_correct": int(exact.sum()),
              "both_correct": int(np.sum(own & exact)),
              "method_only_correct": int(np.sum(own & ~exact)),
              "reference_only_correct": int(np.sum(~own & exact)),
              "both_wrong": int(np.sum(~own & ~exact))}
    result["deficit_correct"] = result["reference_correct"] - result["correct"]
    result.update(accuracy=result["correct"] / result["count"],
                  reference_accuracy=result["reference_correct"] / result["count"],
                  accuracy_deficit=result["deficit_correct"] / result["count"])
    return result


def preservation_decision(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the fixed four descriptive screens using integer/Fraction arithmetic."""
    by_dataset = {}
    passed = True
    for name, (seeds, _, _, _) in DATASETS.items():
        by_budget = {}
        for budget in (20, 60):
            rows = [r for r in records if r["dataset"] == name and r["arm"] == PRIMARY
                    and r["total_budget"] == budget]
            require(len(rows) == 9 and {(r["seed"], r["draw"]) for r in rows}
                    == {(s, d) for s in seeds for d in range(3)}, "Incomplete primary replay grid")
            require(all(type(r["count"]) is int and r["count"] == 2000
                        and type(r["deficit_correct"]) is int
                        and -2000 <= r["deficit_correct"] <= 2000 for r in rows),
                    "Invalid paired counts")
            count = sum(r["count"] for r in rows)
            deficit = sum(r["deficit_correct"] for r in rows)
            mean = Fraction(deficit, count)
            worst = max(Fraction(r["deficit_correct"], r["count"]) for r in rows)
            mean_ok, worst_ok = mean <= Fraction(1, 100), worst <= Fraction(3, 100)
            by_budget[str(budget)] = {
                "records": len(rows), "count_sum": count, "summed_correct_deficit": deficit,
                "mean_accuracy_deficit": float(mean), "worst_record_accuracy_deficit": float(worst),
                "mean_pass": mean_ok, "worst_record_pass": worst_ok,
            }
            passed = passed and mean_ok and worst_ok
        by_dataset[name] = {"by_total_budget": by_budget,
                            "descriptive_preservation_pass": all(
                                r["mean_pass"] and r["worst_record_pass"] for r in by_budget.values())}
    return {"descriptive_preservation_pass": passed, "by_dataset": by_dataset,
            "mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100",
            "formal_noninferiority_claimed": False}


def verify_label_barrier(output: Path, seal: dict[str, Any]) -> None:
    """Re-read every saved nearest-ID vector before allowing semantic label decoding."""
    require(seal.get("status") == "all_nearest_reference_vectors_sealed"
            and seal.get("labels_decoded") is False, "Prediction seal is incomplete")
    vectors = seal.get("vectors", [])
    require(len(vectors) == 84 and len({v.get("record_id") for v in vectors}) == 84
            and len({v.get("path") for v in vectors}) == 84,
            "All 84 prediction vectors must precede label decoding")
    expected = {(name, seed, prefix, arm, draw)
                for name, (seeds, control, _, _) in DATASETS.items()
                for seed in seeds for prefix in (10, 50)
                for arm, draws in ((PRIMARY, range(3)), (control, range(3)), (EXACT, [None]))
                for draw in draws}
    actual = {(v["dataset"], v["seed"], v["prefix_length"], v["arm"], v["draw"])
              for v in vectors}
    require(actual == expected, "Prediction seal does not match the fixed two-package grid")
    for vector in vectors:
        relative = Path(vector["path"])
        require(not relative.is_absolute() and ".." not in relative.parts,
                "Prediction paths must remain inside the output directory")
        path = output / relative
        require(sha256(path) == vector["sha256"], "A prediction vector changed before label decoding")
        with np.load(path, allow_pickle=False) as saved:
            selected = _integer_ids(saved["selected_global_ids"], "sealed selected IDs", maximum=50000)
            queries = _integer_ids(saved["query_global_ids"], "sealed query IDs", maximum=50000)
            nearest = saved["nearest_reference_ids"]
            require(len(selected) == vector["total_budget"] and len(queries) == 2000
                    and nearest.shape == (2000,) and nearest.dtype.kind in "iu"
                    and np.isin(nearest, selected).all()
                    and not np.intersect1d(selected, queries).size,
                    "Invalid saved nearest-ID geometry")


def decode_training_labels(package: dict[str, Any], output: Path,
                           seal: dict[str, Any]) -> np.ndarray:
    """Decode attested, trusted CIFAR training pickles only after the global seal.

    Pickle is not a safe format for untrusted files. The CLI verifies the complete
    plan and every training-file byte hash before this function is reachable.
    """
    verify_label_barrier(output, seal)
    name = package["name"]
    classes = DATASETS[name][3]
    expected_names = ([f"data_batch_{i}" for i in range(1, 6)] if name == "cifar10" else ["train"])
    require([Path(s["path"]).name for s in package["label_inputs"]] == expected_names,
            "Only ordered training label files are permitted")
    chunks = []
    field = "labels" if name == "cifar10" else "fine_labels"
    for spec in package["label_inputs"]:
        path = Path(spec["path"])
        require(sha256(path) == spec["sha256"], "Label file changed after input attestation")
        with path.open("rb") as stream:
            payload = pickle.load(stream, encoding="latin1")
        require(isinstance(payload, dict), "Attested training pickle must contain a dictionary")
        values = payload.get(field, payload.get(field.encode()))
        raw = np.asarray(values)
        expected_size = 10000 if name == "cifar10" else 50000
        require(raw.shape == (expected_size,) and raw.dtype.kind in "iu"
                and np.all(raw >= 0) and np.all(raw < classes), "Training-label layout differs")
        chunks.append(raw.astype(np.int64, copy=True))
        del payload
    return np.concatenate(chunks)


def _source_jobs(package: dict[str, Any], source: dict[str, Any], audit: dict[str, Any],
                 history: dict[str, Any], deadline: float):
    require(source.get("status") == "complete_exact_local8_fidelity"
            and source.get("engineering_go") is True and audit.get("status") == "passed"
            and audit.get("errors") == [] and audit.get("engineering_go") is True,
            "The source acquisition or independent audit is incomplete")
    require(source["decision"]["primary_budget"] == 512
            and source["decision"]["best_gap_control"] == package["control_arm"],
            "Final preset or preselected strongest coverage control differs")
    originals = audit["original_artifact_sha256"]
    require(originals["results.json"] == package["selection_input"]["sha256"],
            "Independent audit is not bound to these acquisition results")
    run = Path(package["selection_input"]["path"]).parent
    for relative, expected in originals.items():
        require(sha256(run / relative, deadline) == expected, "Original acquisition evidence drift")
    require([(c["seed"], c["prefix_length"]) for c in source["contexts"]]
            == [(seed, prefix) for seed in package["seeds"] for prefix in (10, 50)],
            "Source acquisition context grid differs")
    for seed in package["seeds"]:
        pool, queries = development_split(seed)
        with np.load(package["banks"][str(seed)]["path"], allow_pickle=False) as bank:
            require(np.array_equal(bank["pool_global_ids"], pool) and bank["partition"].shape == (5000,),
                    "Prepared bank pool or partition differs")
            candidate_ids = pool[bank["candidate_local_ids"]]
        saved_history = next(r for r in history["seeds"] if r["seed"] == seed)
        for prefix in (10, 50):
            context = next(c for c in source["contexts"]
                           if c["seed"] == seed and c["prefix_length"] == prefix)
            prior = np.asarray(saved_history["methods"]["full_unconstrained"]["selected_global_ids"][:prefix],
                               dtype=np.int64)
            require(np.array_equal(context["prior_ids"], prior) and np.isin(prior, candidate_ids).all(),
                    "Common prior differs from frozen history")
            records = context["records"]
            require(len(records) == 9 and {(r["arm"], r["draw"]) for r in records}
                    == {(arm, draw) for arm in ALL_ARMS for draw in range(3)}, "Source batch grid differs")
            require(context["reference"]["dense"]["selected_ids"]
                    == context["reference"]["lazy"]["selected_ids"], "Exact references disagree")
            for record in records:
                if record["arm"] == PRIMARY:
                    require(record["sample_count"] == record["batch"]["sample_count"] == 512,
                            "The final Local8 source did not use 512 sampled targets")
                if record["arm"] not in (PRIMARY, package["control_arm"]):
                    continue
                relative = f"seed_{seed}_prefix_{prefix}/local8_{record['arm']}_draw_{record['draw']}.npz"
                require(originals[relative] == record["sample_archive_sha256"], "Saved batch pin differs")
                with np.load(run / relative, allow_pickle=False) as saved:
                    added = saved["selected_ids"].copy()
                require(np.array_equal(added, record["batch"]["selected_ids"])
                        and np.isin(added, candidate_ids).all(), "Saved own batch differs")
                yield seed, prefix, record["arm"], record["draw"], prior, added, pool, queries, relative, originals[relative]
            added = np.asarray(context["reference"]["dense"]["selected_ids"], dtype=np.int64)
            require(np.isin(added, candidate_ids).all(), "Exact batch is outside the supplied bank")
            yield seed, prefix, EXACT, None, prior, added, pool, queries, "results.json", originals["results.json"]


def _pool_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for name, (seeds, control, _, _) in DATASETS.items():
        for seed in seeds:
            for budget in (20, 60):
                for arm in (PRIMARY, control):
                    rows = [r for r in records if (r["dataset"], r["seed"], r["total_budget"], r["arm"])
                            == (name, seed, budget, arm)]
                    require(len(rows) == 3, "Incomplete nested pool summary")
                    result.append({"dataset": name, "seed": seed, "total_budget": budget,
                                   "arm": arm, "nested_target_draws": 3,
                                   "mean_accuracy": sum(r["correct"] for r in rows) / 6000,
                                   "mean_reference_accuracy": sum(r["reference_correct"] for r in rows) / 6000,
                                   "mean_accuracy_deficit": sum(r["deficit_correct"] for r in rows) / 6000})
    return result


def run_replay(plan_path: Path, output: Path, *, launch_nonce: str | None = None) -> dict[str, Any]:
    started = time.monotonic()
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = read_json(plan_path)
    validate_plan(plan)
    deadline = started + plan["resources"]["max_seconds"]
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in
                    ("results.json", "label_barrier.json", "predictions", "worker_identity.json")),
            "Output already contains a replay; use a new directory")
    worker_hash, plan_hash = sha256(Path(__file__)), sha256(plan_path)
    require(worker_hash == plan["worker_sha256"], "Worker source SHA256 does not match the plan")
    identity = {"pid": os.getpid(), "parent_pid": os.getppid(), "sys_executable": sys.executable,
                "sys_prefix": sys.prefix, "script": str(Path(__file__).resolve()),
                "worker_sha256": worker_hash, "plan_sha256": plan_hash, "launch_nonce": launch_nonce}
    write_json(output / "worker_identity.json", identity)
    if launch_nonce is not None:
        binding_deadline = min(deadline, started + 15)
        binding_path = output / "owner_binding.json"
        while not binding_path.exists():
            check_deadline(binding_deadline)
            time.sleep(.05)
        binding = read_json(binding_path)
        require(all(binding.get(key) == identity[key] for key in
                    ("pid", "launch_nonce", "worker_sha256", "plan_sha256"))
                and binding.get("affinity_mask") == 255, "Owned process binding differs")
    specs = input_specs(plan)
    before = verify_inputs(specs, deadline)
    result = {"schema": SCHEMA, "status": "running_frozen_m512_replay", "plan_sha256": plan_hash,
              "worker_sha256": worker_hash, "input_hashes_before": before,
              "labels_loaded": False, "official_test_inputs_loaded": False,
              "acquisition_calls": 0, "classifier_training_runs": 0,
              "formal_noninferiority_claimed": False, "vectors": [], "records": []}
    try:
        import scipy
        from threadpoolctl import threadpool_info, threadpool_limits
        splits = {}
        with threadpool_limits(limits=8):
            result["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                                     "scipy": scipy.__version__, "platform": platform.platform(),
                                     "threadpools": threadpool_info()}
            for package in plan["datasets"]:
                name = package["name"]
                source, audit, history = (read_json(Path(package[key]["path"])) for key in
                                         ("selection_input", "selection_audit", "history_input"))
                cache = np.load(package["feature_input"]["path"], mmap_mode="r", allow_pickle=False)
                require(list(cache.shape) == package["feature_input"]["shape"] and cache.dtype == np.float32,
                        "Feature cache dtype or shape differs")
                for seed in package["seeds"]:
                    pool, queries = development_split(seed)
                    splits.setdefault(name, {})[str(seed)] = {"pool_global_ids": pool,
                                                             "query_global_ids": queries}
                for seed, prefix, arm, draw, prior, added, pool, queries, origin, origin_hash in _source_jobs(
                        package, source, audit, history, deadline):
                    check_deadline(deadline)
                    selected = combined_references(prior, added, pool, queries)
                    nearest = nearest_reference_ids(cache[queries], cache[selected], selected, deadline=deadline)
                    identifier = f"{name}_seed{seed}_prior{prefix}_{arm}_draw{draw}"
                    relative = f"predictions/{identifier}.npz"
                    path = output / relative
                    path.parent.mkdir(exist_ok=True)
                    with path.open("xb") as stream:
                        np.savez_compressed(stream, selected_global_ids=selected, prior_global_ids=prior,
                                            added_global_ids=added, query_global_ids=queries,
                                            nearest_reference_ids=nearest)
                    result["vectors"].append({"record_id": identifier, "dataset": name, "seed": seed,
                                              "prefix_length": prefix, "total_budget": len(selected),
                                              "arm": arm, "draw": draw, "path": relative,
                                              "sha256": sha256(path), "source_archive": origin,
                                              "source_archive_sha256": origin_hash})
                del cache
        write_json(output / "splits_before_labels.json", splits)
        seal = {"status": "all_nearest_reference_vectors_sealed", "labels_decoded": False,
                "vectors": result["vectors"], "plan_sha256": plan_hash, "worker_sha256": worker_hash,
                "input_hashes": before, "split_manifest_sha256": sha256(output / "splits_before_labels.json"),
                "scheduled_vectors": 84, "scheduled_predictions": 168000}
        write_json(output / "label_barrier.json", seal)
        sealed = read_json(output / "label_barrier.json")
        verify_label_barrier(output, sealed)
        result["label_barrier_sha256"] = sha256(output / "label_barrier.json")
        result["label_barrier_passed"] = True
        check_deadline(deadline)
        labels = {p["name"]: decode_training_labels(p, output, sealed) for p in plan["datasets"]}
        result["labels_loaded"] = True
        predictions = {}
        for vector in result["vectors"]:
            with np.load(output / vector["path"], allow_pickle=False) as saved:
                predictions[vector["record_id"]] = labels[vector["dataset"]][saved["nearest_reference_ids"]]
        exact = {(v["dataset"], v["seed"], v["prefix_length"]): v for v in result["vectors"] if v["arm"] == EXACT}
        for vector in result["vectors"]:
            check_deadline(deadline)
            reference = exact[(vector["dataset"], vector["seed"], vector["prefix_length"])]
            with np.load(output / vector["path"], allow_pickle=False) as saved:
                counts = paired_counts(predictions[vector["record_id"]], predictions[reference["record_id"]],
                                       labels[vector["dataset"]][saved["query_global_ids"]])
            result["records"].append({**{key: vector[key] for key in
                                         ("record_id", "dataset", "seed", "prefix_length", "total_budget", "arm", "draw")},
                                      **counts})
        result["decision"] = preservation_decision(result["records"])
        result["pool_summaries"] = _pool_summaries(result["records"])
        result["scheduled_vectors"], result["scheduled_predictions"] = 84, 168000
        result["reference_vectors"], result["selected_batch_vectors"] = 12, 72
        result["unit_scope"] = "Three pool seeds per package; target draws share development rows and are nested, not independent datasets. Training-development evidence, not an untouched official test or formal noninferiority result."
        verify_label_barrier(output, read_json(output / "label_barrier.json"))
        require(sha256(output / "label_barrier.json") == result["label_barrier_sha256"], "Label barrier drift")
        result["input_hashes_after"] = verify_inputs(specs, deadline)
        require(result["input_hashes_after"] == before and sha256(plan_path) == plan_hash
                and sha256(Path(__file__)) == worker_hash, "Frozen input/source drift")
        result["status"] = "complete_m512_downstream_replay"
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(output / "results.json", result)
        return result
    except Exception as error:
        result.update(status="failed_or_incomplete_replay", error=str(error),
                      elapsed_seconds=time.monotonic() - started)
        write_json(output / "failure.json", result)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--launch-nonce")
    args = parser.parse_args(argv)
    try:
        result = run_replay(args.plan, args.output, launch_nonce=args.launch_nonce)
    except (ValueError, OSError, KeyError, StopIteration, TimeoutError) as error:
        print(json.dumps({"status": "failed_or_incomplete_replay", "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"status": result["status"], "elapsed_seconds": result["elapsed_seconds"],
                      "decision": result["decision"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
