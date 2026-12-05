"""Independent numerical audit of the sealed Local8 m512 downstream replay.

This module never imports the replay worker or selectors.  It recomputes full
query-by-reference distance matrices, verifies every saved nearest identity, and
only then decodes the pinned training labels.  It writes one exclusive receipt;
production files, scientific inputs and original selections remain read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


class AuditError(ValueError):
    """A saved result does not satisfy the independently checked contract."""


def require(condition, message):
    if not bool(condition):
        raise AuditError(message)


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_file(root, value):
    """Resolve an ordinary POSIX member beneath an explicit production root."""
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value,
            "ambiguous production-relative path")
    pure = PurePosixPath(value)
    require(not pure.is_absolute() and all(p not in ("", ".", "..") for p in value.split("/")),
            "unsafe production-relative path")
    root = Path(root).resolve()
    path = root.joinpath(*pure.parts)
    require(path.resolve().is_relative_to(root) and not path.is_symlink(),
            "production-relative path escapes output directory")
    return path


def snapshot(root, exclude=()):
    root = Path(root).resolve()
    excluded = {Path(path).resolve() for path in exclude}
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file() and path.resolve() not in excluded}


def normalize(raw):
    values = np.array(raw, dtype=np.float64, copy=True)
    require(values.ndim == 2 and values.shape[0] > 0 and values.shape[1] > 0
            and np.isfinite(values).all(), "invalid independent feature matrix")
    norms = np.sqrt(np.sum(values * values, axis=1, keepdims=True))
    require(np.isfinite(norms).all(), "nonfinite independent row norms")
    return values / np.maximum(norms, 1e-12)


def integer_ids(raw, count, upper=50000, unique=True):
    values = np.asarray(raw)
    require(values.shape == (count,) and values.dtype.kind in "iu"
            and np.all(values >= 0) and np.all(values < upper), "malformed global identities")
    if unique:
        require(len(np.unique(values)) == count, "duplicate global identities")
    return values.astype(np.int64, copy=False)


def same(actual, expected, description):
    require(np.array_equal(actual, expected), description)


def split_ids(seed, count=50000, pool_size=5000, query_size=2000):
    permutation = np.random.default_rng(seed).permutation(count)
    pool = np.sort(permutation[:pool_size])
    queries = np.sort(permutation[pool_size:pool_size + query_size])
    require(len(np.intersect1d(pool, queries)) == 0, "development/pool intersection")
    return pool, queries


def nearest_ids(cache, selected, queries):
    """Full matrix independent of the worker's query-block implementation."""
    selected = np.asarray(selected, dtype=np.int64)
    require(len(selected) > 0 and np.all(np.diff(selected) > 0),
            "nearest-reference IDs must be sorted and distinct")
    distances = cdist(normalize(cache[queries]), normalize(cache[selected]), "sqeuclidean")
    require(np.isfinite(distances).all(), "nonfinite independent distances")
    # np.argmin chooses the first exact minimum; references are globally sorted.
    return selected[np.argmin(distances, axis=1)]


def load_training_labels(name, specs):
    """Decode only the allowed official training-file arrangement."""
    paths = [Path(item["path"]) for item in specs]
    if name == "cifar10":
        require([p.name for p in paths] == [f"data_batch_{i}" for i in range(1, 6)],
                "CIFAR10 requires ordered five training batches")
        expected_length, classes, key = 10000, 10, "labels"
    else:
        require(name == "cifar100" and len(paths) == 1 and paths[0].name == "train",
                "CIFAR100 requires its training pickle")
        expected_length, classes, key = 50000, 100, "fine_labels"
    chunks = []
    for path in paths:
        with path.open("rb") as stream:
            payload = pickle.load(stream, encoding="latin1")
        require(isinstance(payload, dict), "training pickle must contain a dictionary")
        values = payload[key] if key in payload else payload[key.encode()]
        values = np.asarray(values)
        require(values.shape == (expected_length,) and values.dtype.kind in "iu"
                and np.all(values >= 0) and np.all(values < classes), "invalid training labels")
        chunks.append(values.astype(np.int64, copy=True))
    labels = np.concatenate(chunks)
    require(labels.shape == (50000,), "training-label length mismatch")
    return labels


def paired_counts(method, exact, targets, selected_labels):
    own_ok, ref_ok = method == targets, exact == targets
    both = int(np.count_nonzero(own_ok & ref_ok))
    own = int(np.count_nonzero(own_ok & ~ref_ok))
    ref = int(np.count_nonzero(~own_ok & ref_ok))
    neither = int(np.count_nonzero(~own_ok & ~ref_ok))
    count = len(targets)
    return {"count": count, "correct": both + own, "reference_correct": both + ref,
            "both_correct": both, "method_only_correct": own,
            "reference_only_correct": ref, "both_wrong": neither,
            "accuracy": (both + own)/count, "reference_accuracy": (both + ref)/count,
            "deficit_correct": ref-own, "accuracy_deficit": (ref-own)/count,
            "selected_class_count": int(len(np.unique(selected_labels)))}


def verify_contingency(row):
    keys = ("count", "correct", "reference_correct", "both_correct", "method_only_correct",
            "reference_only_correct", "both_wrong", "deficit_correct")
    require(all(type(row[k]) is int for k in keys), "paired counts must be integers")
    n = row["count"]
    cells = [row[k] for k in ("both_correct", "method_only_correct", "reference_only_correct", "both_wrong")]
    require(n > 0 and all(v >= 0 for v in cells) and sum(cells) == n,
            "invalid paired contingency cells")
    require(row["correct"] == cells[0] + cells[1]
            and row["reference_correct"] == cells[0] + cells[2]
            and row["deficit_correct"] == cells[2] - cells[1], "paired count arithmetic mismatch")


def decision_from_rows(rows):
    """Exact integer descriptive screen; no noninferiority inference."""
    by_dataset = {}
    overall = True
    for name, seeds in (("cifar10", (122, 123, 124)), ("cifar100", (125, 126, 127))):
        by_budget, dataset_pass = {}, True
        for budget in (20, 60):
            selected = [r for r in rows if r["dataset"] == name and r["arm"] == "local8_mass"
                        and r["total_budget"] == budget]
            require(len(selected) == 9 and {(r["seed"], r["draw"]) for r in selected}
                    == {(seed, draw) for seed in seeds for draw in range(3)},
                    "incomplete or duplicated primary nested grid")
            for row in selected:
                verify_contingency(row)
                require(row["count"] == 2000, "primary query count differs")
            numerator, denominator = sum(r["deficit_correct"] for r in selected), sum(r["count"] for r in selected)
            mean = Fraction(numerator, denominator)
            worst = max(Fraction(r["deficit_correct"], r["count"]) for r in selected)
            mean_pass, worst_pass = mean <= Fraction(1, 100), worst <= Fraction(3, 100)
            by_budget[str(budget)] = {
                "records": 9, "summed_correct_deficit": numerator, "count_sum": denominator,
                "mean_accuracy_deficit": float(mean), "worst_record_accuracy_deficit": float(worst),
                "mean_pass": mean_pass, "worst_record_pass": worst_pass,
            }
            dataset_pass = dataset_pass and mean_pass and worst_pass
        by_dataset[name] = {"by_total_budget": by_budget, "descriptive_preservation_pass": dataset_pass}
        overall = overall and dataset_pass
    return {"by_dataset": by_dataset, "descriptive_preservation_pass": overall,
            "mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100",
            "formal_noninferiority_claimed": False}


def pool_summaries_from_rows(rows):
    summaries = []
    for name, seeds, control in (("cifar10", (122, 123, 124), "costmatched_raw_mass"),
                                 ("cifar100", (125, 126, 127), "costmatched_self_mass")):
        for seed in seeds:
            for budget in (20, 60):
                for arm in ("local8_mass", control):
                    nested = [row for row in rows if (row["dataset"], row["seed"], row["total_budget"], row["arm"])
                              == (name, seed, budget, arm)]
                    require(len(nested) == 3 and {row["draw"] for row in nested} == {0, 1, 2},
                            "pool summary must contain three distinct nested draws")
                    count = sum(row["count"] for row in nested)
                    require(count == 6000, "pool summary query count differs")
                    summaries.append({"dataset": name, "seed": seed, "total_budget": budget, "arm": arm,
                                      "nested_target_draws": 3,
                                      "mean_accuracy": sum(row["correct"] for row in nested)/count,
                                      "mean_reference_accuracy": sum(row["reference_correct"] for row in nested)/count,
                                      "mean_accuracy_deficit": sum(row["deficit_correct"] for row in nested)/count})
    return summaries


def audit(plan_path, run_path, output_path=None):
    started = time.monotonic()
    deadline = started + 120
    plan_path, run = Path(plan_path).resolve(), Path(run_path).resolve()
    output = Path(output_path).resolve() if output_path else run / "independent_audit.json"
    require(not output.exists(), "independent audit output already exists")
    plan = read_json(plan_path)
    require(plan["schema"] == "local8-m512-downstream-replay-v1", "unexpected replay plan schema")
    require(plan["resources"]["cpu_threads"] == 8 and 0 < plan["resources"]["max_seconds"] <= 120,
            "unexpected resource contract")
    require((plan["training_count"], plan["pool_size"], plan["development_size"], plan["draws"],
             plan["batch_size"], plan["target_budget"]) == (50000, 5000, 2000, 3, 10, 512)
            and plan["prefix_lengths"] == [10, 50], "unexpected fixed study grid")
    require(plan["decision"] == {"mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100"},
            "prospective descriptive margins differ")
    plan_hash, checker_hash = sha256(plan_path), sha256(__file__)
    worker = Path(__file__).with_name("downstream.py")
    require(sha256(worker) == plan["worker_sha256"], "actual worker source does not match plan")
    if "audit_sha256" in plan:
        require(checker_hash == plan["audit_sha256"], "actual auditor source does not match plan")
    original = snapshot(run, (output,))
    result = read_json(run / "results.json")
    barrier = read_json(run / "label_barrier.json")
    splits = read_json(run / "splits_before_labels.json")
    require(result["status"] == "complete_m512_downstream_replay" and result["labels_loaded"] is True
            and result["label_barrier_passed"] is True and result["official_test_inputs_loaded"] is False
            and result["acquisition_calls"] == 0 and result["classifier_training_runs"] == 0
            and result["formal_noninferiority_claimed"] is False, "terminal replay scope differs")
    require(result["plan_sha256"] == barrier["plan_sha256"] == plan_hash
            and result["worker_sha256"] == barrier["worker_sha256"] == plan["worker_sha256"],
            "plan/worker result identity mismatch")
    require(barrier["status"] == "all_nearest_reference_vectors_sealed"
            and barrier["labels_decoded"] is False, "missing predecode barrier")
    require(barrier["scheduled_vectors"] == result["scheduled_vectors"] == 84
            and barrier["scheduled_predictions"] == result["scheduled_predictions"] == 168000,
            "scheduled downstream vectors/predictions differ")
    require(barrier["split_manifest_sha256"] == original["splits_before_labels.json"]
            and result["label_barrier_sha256"] == original["label_barrier.json"], "barrier file binding differs")
    require(barrier["vectors"] == result["vectors"], "result vectors differ from predecode seal")
    vectors = {r["record_id"]: r for r in result["vectors"]}
    records = {r["record_id"]: r for r in result["records"]}
    require(len(result["vectors"]) == len(vectors) == len(result["records"]) == len(records) == 84
            and set(vectors) == set(records)
            and len({v["path"] for v in vectors.values()}) == 84,
            "duplicated or incomplete vector/record identities or paths")
    input_paths, pins, dataset_maps = {}, {}, {}
    for spec in plan["datasets"]:
        name = spec["name"]
        require(name not in dataset_maps and name in ("cifar10", "cifar100"), "invalid dataset schedule")
        seeds = [122, 123, 124] if name == "cifar10" else [125, 126, 127]
        control = "costmatched_raw_mass" if name == "cifar10" else "costmatched_self_mass"
        require(spec["seeds"] == seeds and spec["control_arm"] == control, "fixed seeds/control differ")
        fields = {key: spec[key] for key in ("feature_input", "selection_input", "selection_audit", "history_input")}
        fields.update({"bank/"+str(seed): spec["banks"][str(seed)] for seed in seeds})
        fields.update({"labels/"+str(i): item for i, item in enumerate(spec["label_inputs"])})
        for key, item in fields.items():
            identity = name+"/"+key
            input_paths[identity], pins[identity] = Path(item["path"]).resolve(), item["sha256"]
        dataset_maps[name] = spec
    require(set(dataset_maps) == {"cifar10", "cifar100"}, "both feature packages required")
    require({k: sha256(p) for k, p in input_paths.items()} == pins, "pinned input bytes differ")
    # Input byte hashing is permissible here; semantic training-label decoding is not.
    require(barrier["input_hashes"] == result["input_hashes_before"] == result["input_hashes_after"] == pins,
            "worker input hash receipts differ")
    geometry, source_archives, source_originals, expected_schedule = {}, {}, {}, set()

    def check_deadline():
        require(time.monotonic() < deadline, "independent audit exceeded its 120-second cap")

    with threadpool_limits(limits=8):
        for name, spec in dataset_maps.items():
            check_deadline()
            source = read_json(input_paths[name+"/selection_input"])
            source_audit = read_json(input_paths[name+"/selection_audit"])
            history = read_json(input_paths[name+"/history_input"])
            require(source["status"] == "complete_exact_local8_fidelity" and source["engineering_go"] is True
                    and source["labels_loaded"] is False and source["official_test_inputs_loaded"] is False,
                    "source m512 selection completion differs")
            require(source_audit["status"] == "passed" and source_audit["errors"] == []
                    and source_audit["engineering_go"] is True
                    and source_audit["original_artifact_sha256"]["results.json"] == pins[name+"/selection_input"],
                    "source selection audit binding differs")
            source_root = input_paths[name+"/selection_input"].parent
            require(len(source_audit["original_artifact_sha256"]) == 67, "original acquisition whitelist differs")
            for relative, expected in source_audit["original_artifact_sha256"].items():
                path = relative_file(source_root, relative)
                require(sha256(path) == expected, "original acquisition artifact drift: "+relative)
                source_originals[path] = expected
            require(source["decision"]["primary_budget"] == 512
                    and source["decision"]["best_gap_control"] == spec["control_arm"],
                    "m512 or prior coverage-control selection differs")
            contexts = {(r["seed"], r["prefix_length"]): r for r in source["contexts"]}
            histories = {r["seed"]: r for r in history["seeds"]}
            require(history["status"] == "complete_label_free_confirmation_inputs"
                    and len(histories) == len(history["seeds"]) == 3
                    and set(histories) == set(spec["seeds"]), "source history grid differs")
            require(len(contexts) == len(source["contexts"]) == 6
                    and set(contexts) == {(s, p) for s in spec["seeds"] for p in (10, 50)}, "source context grid differs")
            cache = np.load(input_paths[name+"/feature_input"], mmap_mode="r", allow_pickle=False)
            require(cache.shape == tuple(spec["feature_input"]["shape"])
                    == (50000, 512 if name == "cifar10" else 384) and cache.dtype == np.float32,
                    "actual feature-cache layout differs")
            for seed in spec["seeds"]:
                pool, queries = split_ids(seed)
                with np.load(input_paths[name+"/bank/"+str(seed)], allow_pickle=False) as bank:
                    same(bank["pool_global_ids"], pool, "candidate bank pool differs")
                    candidate_local = integer_ids(bank["candidate_local_ids"], len(bank["candidate_local_ids"]), upper=5000)
                    candidate_global = pool[candidate_local]
                # The split file may group datasets then seed; it is label-free.
                saved_split = splits[name][str(seed)]
                same(saved_split["pool_global_ids"], pool, "saved pool identity differs")
                same(saved_split["query_global_ids"], queries, "saved development identities differ")
                for length in (10, 50):
                    context = contexts[seed, length]
                    prior = integer_ids(histories[seed]["methods"]["full_unconstrained"]["selected_global_ids"][:length], length)
                    same(context["prior_ids"], prior, "source history/prior differs")
                    source_rows = {(r["arm"], r["draw"]): r for r in context["records"]}
                    require(len(source_rows) == len(context["records"]) == 9
                            and set(source_rows) == {(a, d) for a in ("local8_mass", "costmatched_self_mass", "costmatched_raw_mass")
                                                     for d in range(3)}, "source arm/draw identity grid differs")
                    schedule = [(a, d) for a in ("local8_mass", spec["control_arm"]) for d in range(3)] + [("full_bank_exact", None)]
                    for arm, draw in schedule:
                        check_deadline()
                        candidates = [r for r in vectors.values() if r["dataset"] == name and r["seed"] == seed
                                      and r["prefix_length"] == length and r["arm"] == arm and r["draw"] == draw]
                        require(len(candidates) == 1, "saved schedule identity is absent or duplicated")
                        vector = candidates[0]
                        identifier = vector["record_id"]
                        expected_schedule.add(identifier)
                        require(vector["total_budget"] == length + 10, "saved total budget differs")
                        if draw is None:
                            added = integer_ids(context["reference"]["dense"]["selected_ids"], 10)
                            same(context["reference"]["lazy"]["selected_ids"], added, "exact references disagree")
                            require(vector["source_archive"] == "results.json"
                                    and vector["source_archive_sha256"] == pins[name+"/selection_input"], "exact reference provenance differs")
                        else:
                            relative = f"seed_{seed}_prefix_{length}/local8_{arm}_draw_{draw}.npz"
                            path = input_paths[name+"/selection_input"].parent / relative
                            digest = sha256(path)
                            require(vector["source_archive"] == relative and vector["source_archive_sha256"] == digest
                                    == source_rows[arm, draw]["sample_archive_sha256"]
                                    == source_audit["original_artifact_sha256"][relative], "frozen selection archive differs")
                            source_archives[path] = digest
                            if arm == "local8_mass":
                                require(source_rows[arm, draw]["sample_count"] == 512
                                        and source_rows[arm, draw]["batch"]["sample_count"] == 512,
                                        "saved Local8 sample preset differs")
                            with np.load(path, allow_pickle=False) as archive:
                                added = integer_ids(archive["selected_ids"], 10).copy()
                            same(source_rows[arm, draw]["batch"]["selected_ids"], added, "source JSON/NPZ batch differs")
                        selected = np.sort(np.concatenate((prior, added)))
                        require(len(np.unique(selected)) == length + 10 and np.isin(selected, pool).all(),
                                "invalid selected reference universe")
                        require(np.isin(selected, candidate_global).all(), "selected IDs outside supplied candidate bank")
                        vector_path = relative_file(run, vector["path"])
                        require(sha256(vector_path) == vector["sha256"], "sealed nearest-vector hash differs")
                        with np.load(vector_path, allow_pickle=False) as archive:
                            require(set(archive.files) == {"selected_global_ids", "prior_global_ids", "added_global_ids", "query_global_ids", "nearest_reference_ids"},
                                    "nearest-vector NPZ fields differ")
                            for key, expected in (("selected_global_ids", selected), ("prior_global_ids", prior),
                                                  ("added_global_ids", added), ("query_global_ids", queries)):
                                same(archive[key], expected, "nearest-vector membership differs: "+key)
                            nearest = integer_ids(archive["nearest_reference_ids"], 2000, unique=False)
                            require(np.isin(nearest, selected).all(), "nearest IDs outside selected set")
                            independent = nearest_ids(cache, selected, queries)
                            same(nearest, independent, "independent nearest-ID mismatch: "+identifier)
                        geometry[identifier] = (independent, selected, queries)
            del cache
        require(expected_schedule == set(vectors) and len(geometry) == 84
                and sum(len(item[0]) for item in geometry.values()) == 168000
                and len(source_archives) == 72, "incomplete independent geometry coverage")
        require(snapshot(run, (output,)) == original, "original production artifacts changed before audit label decode")
        # Every geometry check is finished before the independent audit opens labels.
        labels = {name: load_training_labels(name, spec["label_inputs"]) for name, spec in dataset_maps.items()}
        recomputed = []
        for identifier, vector in vectors.items():
            check_deadline()
            name = vector["dataset"]
            nearest, selected, queries = geometry[identifier]
            reference = [r for r in vectors.values() if r["dataset"] == name and r["seed"] == vector["seed"]
                         and r["prefix_length"] == vector["prefix_length"] and r["arm"] == "full_bank_exact"]
            require(len(reference) == 1, "missing exact comparison vector")
            exact_nearest = geometry[reference[0]["record_id"]][0]
            scores = paired_counts(labels[name][nearest], labels[name][exact_nearest], labels[name][queries], labels[name][selected])
            row = records[identifier]
            for key in ("dataset", "seed", "prefix_length", "total_budget", "arm", "draw"):
                require(row[key] == vector[key], "scoring identity differs: "+identifier)
            verify_contingency(row)
            for key, value in scores.items():
                if key == "selected_class_count" and key not in row:
                    continue  # Independent receipt-only descriptive enrichment.
                require(row[key] == value, "independent score differs: "+identifier+"/"+key)
            recomputed.append({"record_id": identifier, **{key: vector[key] for key in ("dataset", "seed", "prefix_length", "total_budget", "arm", "draw")}, **scores})
    decision = decision_from_rows(recomputed)
    require(result["decision"] == decision, "independent descriptive decision differs")
    pool_summaries = pool_summaries_from_rows(recomputed)
    require(result["pool_summaries"] == pool_summaries, "independent pool summaries differ")
    require(snapshot(run, (output,)) == original, "original production artifacts changed during audit")
    require({k: sha256(p) for k, p in input_paths.items()} == pins
            and all(sha256(p) == digest for p, digest in source_originals.items()), "scientific inputs changed during audit")
    require(sha256(plan_path) == plan_hash and sha256(worker) == plan["worker_sha256"]
            and sha256(__file__) == checker_hash, "plan or source changed during audit")
    receipt = {
        "schema": "local8-m512-downstream-independent-audit-v1", "status": "passed", "errors": [],
        "plan_sha256": plan_hash, "worker_sha256": plan["worker_sha256"], "checker_sha256": checker_hash,
        "original_artifact_sha256": original, "original_artifacts_unchanged": True,
        "input_sha256": pins, "inputs_unchanged": True, "source_archives_unchanged": True,
        "nearest_reference_vectors_checked": 84, "nearest_global_ids_checked": 168000,
        "source_batches_checked": len(source_archives), "exact_reference_contexts_checked": 12,
        "source_original_artifacts_checked": len(source_originals),
        "label_barrier_verified_before_audit_decode": True, "training_label_files_decoded": 6,
        "official_test_inputs_loaded": False, "selector_calls": 0, "training_runs": 0,
        "formal_noninferiority_claimed": False, "recomputed_records": recomputed,
        "recomputed_pool_summaries": pool_summaries,
        "decision": decision, "descriptive_preservation_pass": decision["descriptive_preservation_pass"],
        "elapsed_seconds": time.monotonic()-started,
    }
    check_deadline()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        receipt = audit(args.plan, args.run, args.output)
    except (AuditError, OSError, KeyError, ValueError, TypeError) as error:
        print(json.dumps({"status": "failed", "errors": [str(error)]}))
        return 1
    print(json.dumps({key: receipt[key] for key in ("status", "nearest_reference_vectors_checked",
                     "nearest_global_ids_checked", "decision", "elapsed_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
