"""Synthetic byte-integrity fixtures; no original predictions or labels."""
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("m512_offline_verifier",
                                            Path(__file__).with_name("verify_m512_release.py"))
VERIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFIER)


def encoded(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


class Fixture:
    """A complete small protocol with opaque fake prediction-file payloads."""

    def __init__(self, root, primary_deficit=2):
        self.root = Path(root)
        self.sources = {name: ("must never execute " + name).encode() for name in
                        ("downstream.py", "audit_downstream.py", "test_downstream.py", "test_audit_downstream.py")}
        self.members = {"sources/" + name: data for name, data in self.sources.items()}
        self.members["owned_guard.ps1"] = b"invented guard"
        def pin(path):
            return {"path": path, "sha256": "0" * 64}
        packages = []
        for name, (seeds, control) in VERIFIER.PACKAGES.items():
            labels = [pin(f"data_batch_{i}") for i in range(1, 6)] if name == "cifar10" else [pin("train")]
            packages.append({"name": name, "seeds": list(seeds), "control_arm": control,
                             **{key: pin(key) for key in ("feature_input", "selection_input", "selection_audit", "history_input")},
                             "banks": {str(seed): pin(f"bank_{seed}") for seed in seeds}, "label_inputs": labels})
        self.plan = {"schema": "local8-m512-downstream-replay-v1", "target_budget": 512,
                     "training_count": 50000, "pool_size": 5000, "development_size": 2000,
                     "prefix_lengths": [10, 50], "draws": 3, "batch_size": 10,
                     "decision": {"mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100"},
                     "worker_sha256": sha(self.sources["downstream.py"]),
                     "audit_sha256": sha(self.sources["audit_downstream.py"]), "datasets": packages,
                     "source_pins": {name: sha(data) for name, data in self.sources.items()}}
        self.plan["source_pins"]["owned_guard.ps1"] = sha(self.members["owned_guard.ps1"])
        self.members["plan.json"] = encoded(self.plan)
        plan_hash = sha(self.members["plan.json"])
        pins = {}
        for package in packages:
            name = package["name"]
            for key in ("feature_input", "selection_input", "selection_audit", "history_input"):
                pins[f"{name}/{key}"] = "0" * 64
            pins.update({f"{name}/bank/{seed}": "0" * 64 for seed in package["seeds"]})
            pins.update({f"{name}/labels/{i}": "0" * 64 for i in range(len(package["label_inputs"]))})
        vectors, rows, pools = [], [], []
        for name, (seeds, control) in VERIFIER.PACKAGES.items():
            for seed in seeds:
                for prefix in (10, 50):
                    for arm, draws in ((VERIFIER.PRIMARY, range(3)), (control, range(3)), (VERIFIER.EXACT, [None])):
                        deficit = primary_deficit if arm == VERIFIER.PRIMARY else (0 if arm == VERIFIER.EXACT else 6)
                        correct = 1000 - deficit
                        both = min(correct, 1000)
                        for draw in draws:
                            identifier = f"{name}_seed{seed}_prior{prefix}_{arm}_draw{draw}"
                            path = f"predictions/{identifier}.npz"
                            self.members["run/" + path] = ("opaque geometry " + identifier).encode()
                            identity = {"record_id": identifier, "dataset": name, "seed": seed,
                                        "prefix_length": prefix, "total_budget": prefix + 10,
                                        "arm": arm, "draw": draw}
                            vectors.append({**identity, "path": path, "sha256": sha(self.members["run/" + path])})
                            rows.append({**identity, "count": 2000, "correct": correct, "reference_correct": 1000,
                                         "both_correct": both, "method_only_correct": correct-both,
                                         "reference_only_correct": 1000-both, "both_wrong": 1000-correct+both,
                                         "deficit_correct": deficit, "accuracy": correct/2000,
                                         "reference_accuracy": .5, "accuracy_deficit": deficit/2000})
                        if arm != VERIFIER.EXACT:
                            pools.append({"dataset": name, "seed": seed, "total_budget": prefix + 10,
                                          "arm": arm, "nested_target_draws": 3, "mean_accuracy": correct/2000,
                                          "mean_reference_accuracy": .5, "mean_accuracy_deficit": deficit/2000})
        decision = {"mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100",
                    "formal_noninferiority_claimed": False, "by_dataset": {}}
        for name in VERIFIER.PACKAGES:
            table = {"records": 9, "count_sum": 18000, "summed_correct_deficit": 9*primary_deficit,
                     "mean_accuracy_deficit": float(Fraction(primary_deficit, 2000)),
                     "worst_record_accuracy_deficit": float(Fraction(primary_deficit, 2000)),
                     "mean_pass": primary_deficit <= 20, "worst_record_pass": primary_deficit <= 60}
            decision["by_dataset"][name] = {"by_total_budget": {"20": table.copy(), "60": table.copy()},
                                            "descriptive_preservation_pass": primary_deficit <= 20}
        decision["descriptive_preservation_pass"] = primary_deficit <= 20
        self.members["run/splits_before_labels.json"] = encoded({"synthetic": True})
        seal = {"status": "all_nearest_reference_vectors_sealed", "labels_decoded": False,
                "plan_sha256": plan_hash, "worker_sha256": self.plan["worker_sha256"],
                "input_hashes": pins, "vectors": vectors,
                "split_manifest_sha256": sha(self.members["run/splits_before_labels.json"]),
                "scheduled_vectors": 84, "scheduled_predictions": 168000}
        self.members["run/label_barrier.json"] = encoded(seal)
        result = {"status": "complete_m512_downstream_replay", "plan_sha256": plan_hash,
                  "worker_sha256": self.plan["worker_sha256"], "input_hashes_before": pins,
                  "input_hashes_after": pins, "vectors": vectors, "records": rows,
                  "decision": decision, "pool_summaries": pools,
                  "label_barrier_sha256": sha(self.members["run/label_barrier.json"]),
                  "label_barrier_passed": True, "labels_loaded": True,
                  "scheduled_vectors": 84, "scheduled_predictions": 168000,
                  "reference_vectors": 12, "selected_batch_vectors": 72,
                  "official_test_inputs_loaded": False, "acquisition_calls": 0,
                  "classifier_training_runs": 0, "formal_noninferiority_claimed": False}
        self.members["run/results.json"] = encoded(result)
        for name in ("owner_binding.json", "owner_receipt.json", "worker_identity.json"):
            self.members["run/" + name] = encoded({"synthetic": True})
        self.members["run/stdout.txt"] = self.members["run/stderr.txt"] = b""
        self.audit = {"status": "passed", "errors": [], "plan_sha256": plan_hash,
                      "worker_sha256": self.plan["worker_sha256"], "checker_sha256": self.plan["audit_sha256"],
                      "original_artifact_sha256": {}, "original_artifacts_unchanged": True,
                      "input_sha256": pins, "inputs_unchanged": True, "source_archives_unchanged": True,
                      "recomputed_records": copy.deepcopy(rows), "recomputed_pool_summaries": pools,
                      "decision": decision, "descriptive_preservation_pass": primary_deficit <= 20,
                      "nearest_reference_vectors_checked": 84, "nearest_global_ids_checked": 168000,
                      "source_batches_checked": 72, "exact_reference_contexts_checked": 12,
                      "label_barrier_verified_before_audit_decode": True, "training_label_files_decoded": 6,
                      "official_test_inputs_loaded": False, "selector_calls": 0, "training_runs": 0,
                      "formal_noninferiority_claimed": False}

    def change_result(self, callback):
        result = json.loads(self.members["run/results.json"])
        callback(result)
        self.members["run/results.json"] = encoded(result)

    def write(self, extra_zip=None):
        self.audit["original_artifact_sha256"] = {name[4:]: sha(data) for name, data in self.members.items()
                                                   if name.startswith("run/") and name != "run/independent_audit.json"}
        self.members["run/independent_audit.json"] = encoded(self.audit)
        for name, data in self.sources.items():
            (self.root / name).write_bytes(data)
        archive_path = self.root / "evidence/m512-downstream.zip"
        archive_path.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in self.members.items():
                archive.writestr(name, data)
            if extra_zip:
                archive.writestr(extra_zip, b"unlisted")
        archive_hash = sha(archive_path.read_bytes())
        manifest = {"schema": "local8-m512-public-addendum-v1", "protocol_commit": "c"*40,
                    "plan_sha256": sha(self.members["plan.json"]),
                    "archive": {"path": "evidence/m512-downstream.zip", "sha256": archive_hash,
                                "members": {name: sha(data) for name, data in self.members.items()}},
                    "files": {**{name: sha(data) for name, data in self.sources.items()},
                              "evidence/m512-downstream.zip": archive_hash}}
        path = self.root / "m512-evidence-manifest.json"
        path.write_bytes(encoded(manifest))
        return path


class VerifyM512ReleaseTests(unittest.TestCase):
    def fixture(self, primary_deficit=2):
        temporary = tempfile.TemporaryDirectory(prefix="local8-m512-verifier-")
        self.addCleanup(temporary.cleanup)
        return Fixture(temporary.name, primary_deficit)

    def test_valid_complete_package_is_checked_without_import_or_extraction(self):
        fixture = self.fixture()
        receipt = VERIFIER.verify_m512_release(fixture.write())
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["original_production_files_checked"], 92)
        self.assertEqual(receipt["saved_prediction_vectors_checked"], 84)
        self.assertEqual(receipt["pool_summaries_checked"], 24)
        self.assertFalse(receipt["numerical_geometry_replayed"])
        self.assertFalse(receipt["archive_extracted"])
        self.assertFalse((fixture.root / "run").exists())

    def test_negative_accuracy_deficits_remain_negative(self):
        receipt = VERIFIER.verify_m512_release(self.fixture(-2).write())
        table = receipt["decision"]["by_dataset"]["cifar10"]["by_total_budget"]["20"]
        self.assertEqual(table["mean_accuracy_deficit"], -.001)
        self.assertEqual(table["worst_record_accuracy_deficit"], -.001)

    def test_recorded_failure_is_distinct_from_integrity_failure(self):
        receipt = VERIFIER.verify_m512_release(self.fixture(21).write())
        self.assertEqual(receipt["status"], "passed")
        self.assertFalse(receipt["decision"]["descriptive_preservation_pass"])

    def test_public_source_tampering_is_rejected(self):
        fixture = self.fixture()
        path = fixture.write()
        (fixture.root / "downstream.py").write_bytes(b"changed")
        with self.assertRaises(VERIFIER.VerificationError):
            VERIFIER.verify_m512_release(path)

    def test_unlisted_extra_archive_member_is_rejected(self):
        fixture = self.fixture()
        with self.assertRaisesRegex(VERIFIER.VerificationError, "Archive members differ"):
            VERIFIER.verify_m512_release(fixture.write(extra_zip="extra.txt"))

    def test_unsafe_archive_path_is_rejected(self):
        fixture = self.fixture()
        fixture.members["../escaped"] = b"unsafe"
        with self.assertRaises(VERIFIER.VerificationError):
            VERIFIER.verify_m512_release(fixture.write())

    def test_contingency_cells_cannot_hide_inconsistent_counts(self):
        fixture = self.fixture()
        fixture.change_result(lambda result: result["records"][0].update(both_wrong=-1))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "contingency"):
            VERIFIER.verify_m512_release(fixture.write())

    def test_audit_and_result_count_disagreement_is_rejected(self):
        fixture = self.fixture()
        fixture.audit["recomputed_records"][0]["deficit_correct"] += 1
        with self.assertRaises(VERIFIER.VerificationError):
            VERIFIER.verify_m512_release(fixture.write())

    def test_duplicate_prediction_identity_is_rejected(self):
        fixture = self.fixture()
        fixture.change_result(lambda result: result["records"].__setitem__(1, copy.deepcopy(result["records"][0])))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "prediction schedule"):
            VERIFIER.verify_m512_release(fixture.write())

    def test_metadata_only_pass_flag_cannot_override_integer_margins(self):
        fixture = self.fixture()
        fixture.change_result(lambda result: result["decision"].update(descriptive_preservation_pass=False))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "descriptive decisions"):
            VERIFIER.verify_m512_release(fixture.write())

    def test_pool_means_are_recomputed_from_nested_records(self):
        fixture = self.fixture()
        fixture.change_result(lambda result: result["pool_summaries"][0].update(mean_accuracy=.99))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "pool summaries"):
            VERIFIER.verify_m512_release(fixture.write())

    def test_changed_archived_worker_cannot_keep_original_protocol_pin(self):
        fixture = self.fixture()
        fixture.sources["downstream.py"] = b"new numerical worker"
        fixture.members["sources/downstream.py"] = fixture.sources["downstream.py"]
        with self.assertRaisesRegex(VERIFIER.VerificationError, "source pin mismatch"):
            VERIFIER.verify_m512_release(fixture.write())

    def test_exact_reference_cannot_report_an_error_against_itself(self):
        fixture = self.fixture()
        def change(result):
            row = next(r for r in result["records"] if r["arm"] == VERIFIER.EXACT)
            row.update(correct=999, both_correct=999, reference_only_correct=1,
                       both_wrong=1000, deficit_correct=1, accuracy=.4995, accuracy_deficit=.0005)
        fixture.change_result(change)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "agree with itself|same exact reference"):
            VERIFIER.verify_m512_release(fixture.write())


if __name__ == "__main__":
    unittest.main()
