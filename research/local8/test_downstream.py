"""Small synthetic tests; never load a production feature or label file."""
import copy
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

SPEC = importlib.util.spec_from_file_location("local8_downstream_under_test",
                                            Path(__file__).with_name("downstream.py"))
REPLAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPLAY)


def plan_fixture():
    def pin(name):
        return {"path": name, "sha256": "0" * 64}

    packages = []
    for name, (seeds, control, width, _) in REPLAY.DATASETS.items():
        labels = [pin(f"data_batch_{i}") for i in range(1, 6)] if name == "cifar10" else [pin("train")]
        packages.append({"name": name, "seeds": seeds.copy(), "control_arm": control,
                         "feature_input": {**pin("features.npy"), "shape": [50000, width]},
                         "selection_input": pin("results.json"), "selection_audit": pin("audit.json"),
                         "history_input": pin("history.json"),
                         "banks": {str(seed): pin(f"bank{seed}.npz") for seed in seeds},
                         "label_inputs": labels})
    return {"schema": REPLAY.SCHEMA, "resources": {"cpu_threads": 8, "max_seconds": 120},
            "worker_sha256": "0" * 64, "training_count": 50000, "pool_size": 5000,
            "development_size": 2000, "prefix_lengths": [10, 50], "draws": 3,
            "batch_size": 10, "target_budget": 512,
            "decision": {"mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100"},
            "datasets": packages}


def primary_records(deficit=20):
    return [{"dataset": name, "seed": seed, "draw": draw, "arm": REPLAY.PRIMARY,
             "total_budget": budget, "count": 2000, "deficit_correct": deficit}
            for name, (seeds, _, _, _) in REPLAY.DATASETS.items()
            for seed in seeds for budget in (20, 60) for draw in range(3)]


@pytest.fixture
def complete_seal(tmp_path):
    vectors = []
    queries = np.arange(10000, 12000, dtype=np.int64)
    for name, (seeds, control, _, _) in REPLAY.DATASETS.items():
        for seed in seeds:
            for prefix in (10, 50):
                for arm, draws in ((REPLAY.PRIMARY, range(3)), (control, range(3)), (REPLAY.EXACT, [None])):
                    for draw in draws:
                        identifier = f"{name}/{seed}/{prefix}/{arm}/{draw}"
                        path = tmp_path / (identifier.replace("/", "_") + ".npz")
                        np.savez_compressed(path, selected_global_ids=np.arange(prefix + 10, dtype=np.int64),
                                            query_global_ids=queries,
                                            nearest_reference_ids=np.zeros(2000, dtype=np.int64))
                        vectors.append({"record_id": identifier, "dataset": name, "seed": seed,
                                        "prefix_length": prefix, "total_budget": prefix + 10,
                                        "arm": arm, "draw": draw, "path": path.name,
                                        "sha256": REPLAY.sha256(path)})
    return {"status": "all_nearest_reference_vectors_sealed", "labels_decoded": False,
            "vectors": vectors}


def test_geometry_matches_direct_normalized_distances_and_global_ties():
    references = np.array([[2., 0.], [1., 0.], [0., 4.], [-3., 0.]])
    ids = np.array([90, 7, 31, 4], dtype=np.int64)
    queries = np.array([[5., 0.], [0., 2.], [-1., 0.], [0., 0.]])
    expected = np.array([7, 31, 4, 4])
    for query_chunk in (1, 256):
        for reference_chunk in (1, 2, 1024):
            actual = REPLAY.nearest_reference_ids(queries, references, ids,
                                                 query_chunk_size=query_chunk,
                                                 reference_chunk_size=reference_chunk)
            np.testing.assert_array_equal(actual, expected)
    order = np.argsort(ids)
    full = cdist(REPLAY.normalized_rows(queries), REPLAY.normalized_rows(references[order]),
                 "sqeuclidean")
    np.testing.assert_array_equal(ids[order][np.argmin(full, axis=1)], expected)


def test_geometry_does_not_mutate_inputs_and_accepts_empty_queries():
    x = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    before = x.copy()
    ids = np.array([10, 2])
    result = REPLAY.nearest_reference_ids(np.empty((0, 2)), x, ids)
    assert result.shape == (0,)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(ids, [10, 2])


@pytest.mark.parametrize("kind", ["nan", "duplicate_ids", "bad_chunk", "width", "overflow_id"])
def test_invalid_geometry_rejected(kind):
    x = np.eye(2)
    query = x.copy()
    ids = np.array([1, 2])
    kwargs = {}
    if kind == "nan":
        query[0, 0] = np.nan
    elif kind == "duplicate_ids":
        ids[:] = 1
    elif kind == "bad_chunk":
        kwargs["reference_chunk_size"] = True
    elif kind == "width":
        query = np.ones((2, 3))
    else:
        ids = np.array([1, 2**63], dtype=np.uint64)
    with pytest.raises(ValueError):
        REPLAY.nearest_reference_ids(query, x, ids, **kwargs)


def test_split_is_deterministic_and_disjoint():
    pool, queries = REPLAY.development_split(17, training_count=40, pool_size=12,
                                           development_size=8)
    again = REPLAY.development_split(17, training_count=40, pool_size=12, development_size=8)
    assert len(pool) == 12 and len(queries) == 8 and np.all(np.diff(pool) > 0)
    assert not np.intersect1d(pool, queries).size
    np.testing.assert_array_equal(pool, again[0])
    np.testing.assert_array_equal(queries, again[1])
    with pytest.raises(ValueError):
        REPLAY.development_split(17, training_count=15, pool_size=12, development_size=8)


def test_combined_references_use_only_prior_and_own_ten_additions():
    selected = REPLAY.combined_references(np.arange(10), np.arange(10, 20)[::-1],
                                         np.arange(25), np.arange(30, 40))
    np.testing.assert_array_equal(selected, np.arange(20))
    with pytest.raises(ValueError, match="overlap"):
        REPLAY.combined_references(np.arange(10), np.arange(9, 19), np.arange(25), np.arange(30, 40))
    with pytest.raises(ValueError, match="overlap queries"):
        REPLAY.combined_references(np.arange(10), np.arange(10, 20), np.arange(25), np.arange(19, 30))


def test_paired_counts_preserve_negative_accuracy_deficits():
    result = REPLAY.paired_counts([0, 1, 2, 3], [0, 0, 2, 0], [0, 1, 2, 1])
    assert result["count"] == 4 and result["correct"] == 3 and result["reference_correct"] == 2
    assert result["deficit_correct"] == -1 and result["accuracy_deficit"] == -.25
    assert result["method_only_correct"] == 1 and result["reference_only_correct"] == 0
    assert sum(result[k] for k in ("both_correct", "method_only_correct", "reference_only_correct", "both_wrong")) == 4


def test_exact_integer_margins_are_applied_separately_to_all_four_cells():
    rows = primary_records()
    assert REPLAY.preservation_decision(rows)["descriptive_preservation_pass"]
    rows[0]["deficit_correct"] = 21
    decision = REPLAY.preservation_decision(rows)
    assert not decision["by_dataset"]["cifar10"]["by_total_budget"]["20"]["mean_pass"]
    assert decision["by_dataset"]["cifar100"]["descriptive_preservation_pass"]
    rows = primary_records(-20)
    rows[0]["deficit_correct"] = 61
    decision = REPLAY.preservation_decision(rows)
    table = decision["by_dataset"]["cifar10"]["by_total_budget"]["20"]
    assert table["mean_pass"] and not table["worst_record_pass"]
    assert table["mean_accuracy_deficit"] < 0
    assert decision["formal_noninferiority_claimed"] is False


def test_duplicate_or_missing_nested_records_do_not_become_extra_replicates():
    rows = primary_records()
    rows[1] = copy.deepcopy(rows[0])
    with pytest.raises(ValueError, match="Incomplete primary replay grid"):
        REPLAY.preservation_decision(rows)


def test_valid_plan_and_fixed_control_selection():
    plan = plan_fixture()
    REPLAY.validate_plan(plan)
    assert len(REPLAY.input_specs(plan)) == 20
    plan["datasets"][0]["control_arm"] = "costmatched_self_mass"
    with pytest.raises(ValueError, match="preselected coverage control"):
        REPLAY.validate_plan(plan)


@pytest.mark.parametrize("kind", ["margin", "seeds", "test_labels", "feature_shape", "budget", "missing_pin"])
def test_plan_changes_are_rejected_before_input_access(kind):
    plan = plan_fixture()
    if kind == "margin":
        plan["decision"]["mean_deficit_margin"] = "2/100"
    elif kind == "seeds":
        plan["datasets"][1]["seeds"] = [125, 126, 128]
    elif kind == "test_labels":
        plan["datasets"][1]["label_inputs"][0]["path"] = "test"
    elif kind == "feature_shape":
        plan["datasets"][0]["feature_input"]["shape"] = [50000, 384]
    elif kind == "budget":
        plan["target_budget"] = 256
    else:
        del plan["datasets"][0]["feature_input"]["sha256"]
    with pytest.raises(ValueError):
        REPLAY.validate_plan(plan)


def test_label_barrier_covers_both_packages_and_detects_tampering(tmp_path, complete_seal):
    REPLAY.verify_label_barrier(tmp_path, complete_seal)
    missing = copy.deepcopy(complete_seal)
    missing["vectors"] = missing["vectors"][:42]
    with pytest.raises(ValueError, match="84"):
        REPLAY.verify_label_barrier(tmp_path, missing)
    (tmp_path / complete_seal["vectors"][0]["path"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        REPLAY.verify_label_barrier(tmp_path, complete_seal)


def test_incomplete_seal_prevents_any_pickle_decode(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(REPLAY.pickle, "load", lambda *args, **kwargs: opened.append(True))
    package = {"name": "cifar100", "label_inputs": [{"path": "never_open/train", "sha256": "0"*64}]}
    with pytest.raises(ValueError, match="incomplete"):
        REPLAY.decode_training_labels(package, tmp_path,
                                      {"status": "building", "labels_decoded": False, "vectors": []})
    assert opened == []


@pytest.mark.parametrize("bytes_key", [False, True])
def test_cifar100_training_label_layout_only(tmp_path, complete_seal, bytes_key):
    path = tmp_path / "train"
    key = b"fine_labels" if bytes_key else "fine_labels"
    with path.open("wb") as stream:
        pickle.dump({key: (np.arange(50000) % 100).tolist()}, stream)
    package = {"name": "cifar100", "label_inputs": [{"path": str(path), "sha256": REPLAY.sha256(path)}]}
    labels = REPLAY.decode_training_labels(package, tmp_path, complete_seal)
    assert labels.shape == (50000,) and labels.dtype == np.int64
    np.testing.assert_array_equal(labels[:102], np.arange(102) % 100)


def test_cifar10_training_batches_preserve_global_row_order(tmp_path, complete_seal):
    specs = []
    for index in range(1, 6):
        path = tmp_path / f"data_batch_{index}"
        with path.open("wb") as stream:
            pickle.dump({b"labels": [index-1]*10000}, stream)
        specs.append({"path": str(path), "sha256": REPLAY.sha256(path)})
    labels = REPLAY.decode_training_labels({"name": "cifar10", "label_inputs": specs},
                                          tmp_path, complete_seal)
    np.testing.assert_array_equal(labels[::10000], np.arange(5))
    specs.reverse()
    with pytest.raises(ValueError, match="ordered training"):
        REPLAY.decode_training_labels({"name": "cifar10", "label_inputs": specs}, tmp_path, complete_seal)


def test_attested_source_and_atomic_json_contracts(tmp_path):
    path = tmp_path / "input.bin"
    path.write_bytes(b"sealed bytes")
    specs = {"x": {"path": str(path), "sha256": REPLAY.sha256(path)}}
    assert REPLAY.verify_inputs(specs, float("inf"))["x"] == REPLAY.sha256(path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        REPLAY.verify_inputs(specs, float("inf"))
    output = tmp_path / "binding.json"
    REPLAY.write_json(output, {"array": np.array([1, 2]), "ok": True})
    assert REPLAY.read_json(output) == {"array": [1, 2], "ok": True}
    assert not output.with_name(output.name + ".temporary").exists()
    output.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        REPLAY.read_json(output)


def test_unbound_acquisition_source_is_rejected_without_loading_any_archive():
    with pytest.raises(ValueError, match="incomplete"):
        list(REPLAY._source_jobs({}, {"status": "running"}, {}, {}, float("inf")))
