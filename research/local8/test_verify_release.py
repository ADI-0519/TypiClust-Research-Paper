"""Small synthetic integrity/decision fixtures; no original research data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location("local8_release_verifier", Path(__file__).with_name("verify_release.py"))
VERIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFIER)


def encoded(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def gate_fixture(passed=True):
    gap, maximum = (.02, .04) if passed else (.037, .1336)
    d = {
        "best_control_mean_contrast_mse": 2.0, "mean_primary_contrast_mse": 1.0,
        "mean_best_control_increment_relative_shortfall": .08,
        "mean_increment_relative_shortfall": gap, "max_increment_relative_shortfall": maximum,
        "mean_kernel_work_ratio": .25, "mean_distance_equivalent_work_proxy_ratio": .28,
        "mean_primary_cold_seconds": .1, "mean_reference_cold_dense_seconds": .2,
        "mean_reference_cold_lazy_seconds": .18,
        "control_mean_contrast_mse": {"self": 2.0, "raw": 3.0}, "best_control": "self",
        "control_mean_increment_relative_shortfall": {"self": .08, "raw": .09},
        "best_gap_control": "self", "fidelity_pass": True, "utility_pass": passed,
        "resources_pass": True, "selector_benefit_pass": True, "engineering_go": passed,
    }
    result = {"decision": d, "engineering_go": passed, "labels_loaded": False,
              "official_test_inputs_loaded": False, "training_runs": 0}
    audit = {"status": "passed", "errors": [], "engineering_go": passed,
             "gate_components": {key: d[key] for key in (
                 "fidelity_pass", "utility_pass", "resources_pass", "selector_benefit_pass")}}
    return result, audit


def nn_fixture():
    rows = []
    for seed in (116, 117, 118):
        for budget in (20, 60):
            for arm in ("local8_mass", "self", "raw", "full_bank_exact"):
                for draw in ([None] if arm == "full_bank_exact" else range(3)):
                    deficit = 0 if arm == "full_bank_exact" else 4
                    rows.append({"record_id": f"{seed}/{budget}/{arm}/{draw}", "seed": seed,
                                 "arm": arm, "draw": draw, "total_budget": budget,
                                 "count": 2000, "correct": 400-deficit, "reference_correct": 400,
                                 "deficit_correct": deficit, "both_correct": 400-deficit,
                                 "method_only_correct": 0, "reference_only_correct": deficit,
                                 "both_wrong": 1600})
    decision = {"descriptive_preservation_pass": True, "mean_deficit_margin": "1/100",
                "worst_record_deficit_margin": "3/100", "formal_noninferiority_claimed": False,
                "by_total_budget": {str(b): {"records": 9, "summed_correct_deficit": 36,
                                             "count_sum": 18000, "mean_pass": True,
                                             "worst_record_pass": True} for b in (20, 60)}}
    result = {"decision": decision, "records": rows, "label_barrier_passed": True,
              "formal_noninferiority_claimed": False, "official_test_inputs_loaded": False,
              "classifier_training_runs": 0, "acquisition_calls": 0}
    audit = {"status": "passed", "errors": [], "nearest_global_ids_checked": 120000,
             "nearest_reference_vectors_checked": 60, "label_barrier_verified_before_audit_decode": True,
             "formal_noninferiority_claimed": False, "recomputed_records": copy.deepcopy(rows),
             "decision": copy.deepcopy(decision), "descriptive_preservation_pass": True}
    return result, audit


class ReleaseFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.members = {}
        self.cohorts = []
        for i, passed in enumerate((True, True, False, True, True)):
            self.add_cohort(f"acquisition{i}", *gate_fixture(passed), passed)
        self.add_cohort("nearest", *nn_fixture(), True, count=69)
        self.add_cohort("walltime", {"comparison_report": {}, "earlier_gate_decisions_changed": False},
                        {"status": "passed", "errors": [], "descriptive_stress_panel_only": True,
                         "old_gate_decisions_changed": False}, None)
        self.cv = []
        for representation, improvement in (("simclr", 3.4855), ("dinov2", 3.4225)):
            name = f"original_cv/study_fresh_{representation}/cv_evidence.json"
            self.members[name] = encoded({"replicate_count": 20, "primary_budget": 10,
                                          "datasets": ["cifar10"], "methods": list("abcdefg"),
                                          "total_runs": 140, "paired_improvement_pp": improvement})
            self.cv.append(name)
        self.manifest = {"schema": "synthetic-release-v1", "files": {},
                         "archive": {"path": "evidence/raw-evidence.zip", "members": {}},
                         "cohorts": self.cohorts, "original_cv_evidence": self.cv}

    def add_cohort(self, name, result, audit, expected, count=67):
        base = "next_direction/" + name
        result_name, audit_name = base + "/results.json", base + "/independent_audit.json"
        self.members[result_name] = encoded(result)
        whitelist = {"results.json": sha(self.members[result_name])}
        for i in range(count-1):
            item = f"original_{i}.txt"
            value = f"fixed evidence {name}/{i}".encode()
            self.members[base + "/" + item] = value
            whitelist[item] = sha(value)
        audit["original_artifact_sha256"] = whitelist
        self.members[audit_name] = encoded(audit)
        self.cohorts.append({"id": name, "result": result_name, "audit": audit_name,
                             "expected_scientific_pass": expected})

    def replace_result(self, index, result):
        cohort = self.cohorts[index]
        self.members[cohort["result"]] = encoded(result)
        audit = json.loads(self.members[cohort["audit"]])
        audit["original_artifact_sha256"]["results.json"] = sha(self.members[cohort["result"]])
        self.members[cohort["audit"]] = encoded(audit)

    def write(self, extra=None, duplicate=False):
        archive = self.root / "evidence/raw-evidence.zip"
        archive.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name, value in self.members.items():
                zipped.writestr(name, value)
            if extra:
                zipped.writestr(extra, b"unlisted")
            if duplicate:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    name = next(iter(self.members))
                    zipped.writestr(name, self.members[name])
        self.manifest["archive"]["members"] = {name: sha(value) for name, value in self.members.items()}
        self.manifest["files"] = {"evidence/raw-evidence.zip": sha(archive.read_bytes())}
        (self.root / "release-manifest.json").write_bytes(encoded(self.manifest))
        return self.root / "release-manifest.json"


class VerifyReleaseTests(unittest.TestCase):
    def fixture(self):
        temporary = tempfile.TemporaryDirectory(prefix="local8-verifier-test-")
        self.addCleanup(temporary.cleanup)
        return ReleaseFixture(temporary.name)

    def test_valid_small_complete_release_preserves_failed_cohort(self):
        fixture = self.fixture()
        receipt = VERIFIER.verify_release(fixture.write())
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["original_whitelist_entries_checked"], 471)
        self.assertEqual([c["scientific_pass"] for c in receipt["cohorts"]],
                         [True, True, False, True, True, True, None])
        self.assertFalse(receipt["numerical_geometry_replayed"])

    def test_public_archive_tamper_is_detected(self):
        fixture = self.fixture()
        manifest = fixture.write()
        with (fixture.root / "evidence/raw-evidence.zip").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(VERIFIER.VerificationError, "public file hash"):
            VERIFIER.verify_release(manifest)

    def test_member_tamper_even_with_updated_archive_hash(self):
        fixture = self.fixture()
        manifest = fixture.write()
        name = next(iter(fixture.manifest["archive"]["members"]))
        fixture.manifest["archive"]["members"][name] = "0"*64
        manifest.write_bytes(encoded(fixture.manifest))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "archive member hash"):
            VERIFIER.verify_release(manifest)

    def test_unlisted_archive_member_rejected(self):
        with self.assertRaisesRegex(VERIFIER.VerificationError, "member set mismatch"):
            VERIFIER.verify_release(self.fixture().write(extra="extra.txt"))

    def test_duplicate_archive_member_rejected(self):
        with self.assertRaisesRegex(VERIFIER.VerificationError, "duplicate/case-colliding"):
            VERIFIER.verify_release(self.fixture().write(duplicate=True))

    def test_archive_traversal_rejected_without_extraction(self):
        with self.assertRaisesRegex(VERIFIER.VerificationError, "unsafe relative path"):
            VERIFIER.verify_release(self.fixture().write(extra="../escape.txt"))

    def test_false_positive_scientific_gate_rejected(self):
        fixture = self.fixture()
        result = json.loads(fixture.members[fixture.cohorts[2]["result"]])
        result["decision"]["utility_pass"] = True
        fixture.replace_result(2, result)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "four-rule mismatch"):
            VERIFIER.verify_release(fixture.write())

    def test_changed_expected_failure_rejected(self):
        fixture = self.fixture()
        fixture.cohorts[2]["expected_scientific_pass"] = True
        with self.assertRaisesRegex(VERIFIER.VerificationError, "expected scientific"):
            VERIFIER.verify_release(fixture.write())

    def test_duplicate_cohort_paths_cannot_replace_a_study(self):
        fixture = self.fixture()
        fixture.cohorts[1]["result"] = fixture.cohorts[0]["result"]
        fixture.cohorts[1]["audit"] = fixture.cohorts[0]["audit"]
        with self.assertRaisesRegex(VERIFIER.VerificationError, "result/audit paths must be unique"):
            VERIFIER.verify_release(fixture.write())

    def test_old_audit_whitelist_mismatch_rejected(self):
        fixture = self.fixture()
        name = fixture.cohorts[0]["audit"]
        audit = json.loads(fixture.members[name])
        audit["original_artifact_sha256"]["original_0.txt"] = "0"*64
        fixture.members[name] = encoded(audit)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "original audit whitelist mismatch"):
            VERIFIER.verify_release(fixture.write())

    def test_nn_integer_margin_not_just_stored_boolean(self):
        fixture = self.fixture()
        name = fixture.cohorts[5]["audit"]
        audit = json.loads(fixture.members[name])
        audit["decision"]["by_total_budget"]["20"]["summed_correct_deficit"] += 1
        fixture.members[name] = encoded(audit)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "budget summary count"):
            VERIFIER.verify_release(fixture.write())

    def test_cv_baseline_change_rejected(self):
        fixture = self.fixture()
        name = fixture.cv[0]
        record = json.loads(fixture.members[name])
        record["paired_improvement_pp"] = 5.0
        fixture.members[name] = encoded(record)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "CV improvement mismatch"):
            VERIFIER.verify_release(fixture.write())

    def test_nn_duplicate_control_audit_row_rejected(self):
        fixture = self.fixture()
        name = fixture.cohorts[5]["audit"]
        audit = json.loads(fixture.members[name])
        controls = [i for i, row in enumerate(audit["recomputed_records"]) if row["arm"] == "self"]
        audit["recomputed_records"][controls[1]] = copy.deepcopy(audit["recomputed_records"][controls[0]])
        fixture.members[name] = encoded(audit)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "ID set/uniqueness"):
            VERIFIER.verify_release(fixture.write())

    def test_nn_negative_contingency_cells_rejected(self):
        fixture = self.fixture()
        cohort = fixture.cohorts[5]
        result = json.loads(fixture.members[cohort["result"]])
        audit = json.loads(fixture.members[cohort["audit"]])
        for row in (result["records"][0], audit["recomputed_records"][0]):
            row["both_correct"] += 1
            row["method_only_correct"] -= 1
            row["reference_only_correct"] -= 1
            row["both_wrong"] += 1
        fixture.members[cohort["audit"]] = encoded(audit)
        fixture.replace_result(5, result)
        with self.assertRaisesRegex(VERIFIER.VerificationError, "negative NN contingency"):
            VERIFIER.verify_release(fixture.write())

    def test_public_traversal_path_rejected(self):
        fixture = self.fixture()
        path = fixture.write()
        fixture.manifest["files"]["../outside.txt"] = "0"*64
        path.write_bytes(encoded(fixture.manifest))
        with self.assertRaisesRegex(VERIFIER.VerificationError, "unsafe relative path"):
            VERIFIER.verify_release(path)

    def test_duplicate_json_keys_rejected(self):
        fixture = self.fixture()
        path = fixture.write()
        path.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
        with self.assertRaisesRegex(VERIFIER.VerificationError, "duplicate JSON key"):
            VERIFIER.verify_release(path)


if __name__ == "__main__":
    unittest.main()
