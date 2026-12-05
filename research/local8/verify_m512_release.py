"""Verify m512 addendum integrity and saved arithmetic, using only stdlib.

This is an offline, read-only check of the recorded evidence. It does not decode
labels, extract archives, import the numerical workers, replay nearest-neighbour
geometry, or establish statistical noninferiority.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import stat
import sys
import zipfile
from fractions import Fraction
from pathlib import Path, PurePosixPath

PACKAGES = {"cifar10": ((122, 123, 124), "costmatched_raw_mass"),
            "cifar100": ((125, 126, 127), "costmatched_self_mass")}
PRIMARY = "local8_mass"
EXACT = "full_bank_exact"
IDENTITY = ("record_id", "dataset", "seed", "prefix_length", "total_budget", "arm", "draw")
COUNTS = ("count", "correct", "reference_correct", "both_correct", "method_only_correct",
          "reference_only_correct", "both_wrong", "deficit_correct")


class VerificationError(ValueError):
    """The package is inconsistent with its declared evidence contract."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def relative_path(name):
    require(isinstance(name, str) and bool(name) and "\\" not in name and ":" not in name
            and "\x00" not in name, "Invalid relative evidence path")
    value = PurePosixPath(name)
    require(not value.is_absolute() and all(p not in ("", ".", "..") for p in name.split("/")),
            "Unsafe relative evidence path")
    return value


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return digest(stream)


def read_json(stream):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "Duplicate JSON key: " + key)
            value[key] = item
        return value

    def invalid(value):
        raise VerificationError("Nonfinite JSON number: " + value)

    return json.load(stream, object_pairs_hook=unique, parse_constant=invalid)


def hash_map(value):
    require(isinstance(value, dict) and bool(value), "A nonempty SHA256 map is required")
    folded = set()
    for name, expected in value.items():
        relative_path(name)
        require(name.casefold() not in folded, "Case-colliding evidence paths")
        folded.add(name.casefold())
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                "Invalid SHA256 value")


def schedule():
    return {(name, seed, prefix, arm, draw)
            for name, (seeds, control) in PACKAGES.items() for seed in seeds for prefix in (10, 50)
            for arm, draws in ((PRIMARY, range(3)), (control, range(3)), (EXACT, [None]))
            for draw in draws}


def record_key(row):
    return tuple(row[key] for key in ("dataset", "seed", "prefix_length", "arm", "draw"))


def indexed_rows(rows):
    require(isinstance(rows, list) and len(rows) == 84, "Exactly 84 saved rows are required")
    indexed = {row["record_id"]: row for row in rows}
    require(len(indexed) == 84 and {record_key(row) for row in rows} == schedule(),
            "Missing or duplicated frozen prediction schedule")
    for row in rows:
        name, seed, prefix, arm, draw = record_key(row)
        require(type(seed) is int and type(prefix) is int
                and (draw is None or type(draw) is int)
                and row["record_id"] == f"{name}_seed{seed}_prior{prefix}_{arm}_draw{draw}"
                and row["total_budget"] == prefix + 10, "Saved identity or label budget differs")
    return indexed


def check_counts(row):
    require(all(type(row[key]) is int for key in COUNTS), "Paired counts must be integers")
    n = row["count"]
    cells = [row[key] for key in ("both_correct", "method_only_correct", "reference_only_correct", "both_wrong")]
    require(n == 2000 and all(v >= 0 for v in cells) and sum(cells) == n,
            "Invalid paired contingency cells")
    require(row["correct"] == cells[0] + cells[1]
            and row["reference_correct"] == cells[0] + cells[2]
            and row["deficit_correct"] == cells[2] - cells[1], "Paired count arithmetic differs")
    if row["arm"] == EXACT:
        require(row["deficit_correct"] == cells[1] == cells[2] == 0,
                "An exact reference must agree with itself")
    for key, expected in (("accuracy", row["correct"] / n),
                          ("reference_accuracy", row["reference_correct"] / n),
                          ("accuracy_deficit", row["deficit_correct"] / n)):
        require(row[key] == expected, "Saved accuracy arithmetic differs: " + key)


def decision_from_rows(rows):
    by_dataset = {}
    for name in PACKAGES:
        by_budget = {}
        for budget in (20, 60):
            primary = [row for row in rows if row["dataset"] == name
                       and row["total_budget"] == budget and row["arm"] == PRIMARY]
            require(len(primary) == 9, "Nine nested primary records per budget are required")
            numerator = sum(row["deficit_correct"] for row in primary)
            denominator = sum(row["count"] for row in primary)
            mean = Fraction(numerator, denominator)
            worst = max(Fraction(row["deficit_correct"], row["count"]) for row in primary)
            by_budget[str(budget)] = {
                "records": 9, "count_sum": denominator, "summed_correct_deficit": numerator,
                "mean_accuracy_deficit": float(mean), "worst_record_accuracy_deficit": float(worst),
                "mean_pass": mean <= Fraction(1, 100), "worst_record_pass": worst <= Fraction(3, 100),
            }
        by_dataset[name] = {"by_total_budget": by_budget, "descriptive_preservation_pass":
                            all(row["mean_pass"] and row["worst_record_pass"] for row in by_budget.values())}
    return {"by_dataset": by_dataset, "descriptive_preservation_pass": all(
                row["descriptive_preservation_pass"] for row in by_dataset.values()),
            "mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100",
            "formal_noninferiority_claimed": False}


def pool_summaries_from_rows(rows):
    summaries = []
    for name, (seeds, control) in PACKAGES.items():
        for seed in seeds:
            for budget in (20, 60):
                for arm in (PRIMARY, control):
                    nested = [row for row in rows if (row["dataset"], row["seed"], row["total_budget"], row["arm"])
                              == (name, seed, budget, arm)]
                    require(len(nested) == 3 and {row["draw"] for row in nested} == {0, 1, 2},
                            "Pool summaries require three distinct nested draws")
                    summaries.append({"dataset": name, "seed": seed, "total_budget": budget,
                                      "arm": arm, "nested_target_draws": 3,
                                      "mean_accuracy": sum(row["correct"] for row in nested) / 6000,
                                      "mean_reference_accuracy": sum(row["reference_correct"] for row in nested) / 6000,
                                      "mean_accuracy_deficit": sum(row["deficit_correct"] for row in nested) / 6000})
    return summaries


def expected_input_pins(plan):
    pins = {}
    packages = plan["datasets"]
    require([p["name"] for p in packages] == list(PACKAGES), "Both feature packages are required")
    for package in packages:
        name = package["name"]
        seeds, control = PACKAGES[name]
        require(package["seeds"] == list(seeds) and package["control_arm"] == control,
                "The prospective seed/control choice changed")
        for field in ("feature_input", "selection_input", "selection_audit", "history_input"):
            pins[f"{name}/{field}"] = package[field]["sha256"]
        require(set(package["banks"]) == {str(seed) for seed in seeds}, "Incomplete bank pins")
        pins.update({f"{name}/bank/{seed}": spec["sha256"] for seed, spec in package["banks"].items()})
        require(len(package["label_inputs"]) == (5 if name == "cifar10" else 1),
                "Training-label input count differs")
        label_names = [PurePosixPath(spec["path"].replace("\\", "/")).name
                       for spec in package["label_inputs"]]
        require(label_names == ([f"data_batch_{i}" for i in range(1, 6)] if name == "cifar10" else ["train"]),
                "The archived protocol must identify only ordered training labels")
        pins.update({f"{name}/labels/{i}": spec["sha256"] for i, spec in enumerate(package["label_inputs"])})
    hash_map(pins)
    return pins


def verify_m512_release(manifest_path):
    manifest_path = Path(manifest_path).resolve(strict=True)
    root = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8-sig") as stream:
        manifest = read_json(stream)
    require(manifest["schema"] == "local8-m512-public-addendum-v1", "Unsupported addendum schema")
    require(bool(re.fullmatch(r"[0-9a-f]{40}", manifest["protocol_commit"])), "Protocol commit is invalid")
    files = manifest["files"]
    hash_map(files)
    for name, expected in files.items():
        path = root.joinpath(*relative_path(name).parts)
        require(path.resolve(strict=True).is_relative_to(root) and not path.is_symlink()
                and file_digest(path) == expected, "Public file hash mismatch: " + name)
    archive_spec = manifest["archive"]
    relative_path(archive_spec["path"])
    require(files.get(archive_spec["path"]) == archive_spec["sha256"], "Archive is not bound to the public file map")
    members = archive_spec["members"]
    hash_map(members)
    with zipfile.ZipFile(root / archive_spec["path"]) as archive:
        names, folded = set(), set()
        for info in archive.infolist():
            relative_path(info.filename)
            require(not info.is_dir() and not stat.S_ISLNK(info.external_attr >> 16)
                    and not info.flag_bits & 1, "Invalid ZIP evidence entry")
            require(info.filename not in names and info.filename.casefold() not in folded,
                    "Duplicate ZIP evidence entry")
            names.add(info.filename)
            folded.add(info.filename.casefold())
        require(names == set(members), "Archive members differ from the declared complete map")
        for name, expected in members.items():
            with archive.open(name) as stream:
                require(digest(stream) == expected, "Archived file hash mismatch: " + name)

        def archived_json(name):
            require(name in members, "Unbound archived JSON: " + name)
            with archive.open(name) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
                return read_json(stream)

        require(members.get("plan.json") == manifest["plan_sha256"], "Plan SHA256 mismatch")
        plan = archived_json("plan.json")
        require(plan["schema"] == "local8-m512-downstream-replay-v1" and plan["target_budget"] == 512
                and plan["decision"] == {"mean_deficit_margin": "1/100", "worst_record_deficit_margin": "3/100"},
                "Frozen preset or descriptive margins changed")
        require(all(plan[key] == expected for key, expected in (
            ("training_count", 50000), ("pool_size", 5000), ("development_size", 2000),
            ("prefix_lengths", [10, 50]), ("draws", 3), ("batch_size", 10))),
            "The archived split and batch contract changed")
        for name, expected in plan["source_pins"].items():
            archive_name = "owned_guard.ps1" if name == "owned_guard.ps1" else "sources/" + name
            require(members.get(archive_name) == expected, "Archived source pin mismatch: " + name)
            if name != "owned_guard.ps1":
                require(files.get(name) == expected, "Public numerical source differs from protocol: " + name)
        require(plan["source_pins"]["downstream.py"] == plan["worker_sha256"]
                and plan["source_pins"]["audit_downstream.py"] == plan["audit_sha256"],
                "Plan source/checker binding differs")
        result = archived_json("run/results.json")
        audit = archived_json("run/independent_audit.json")
        seal = archived_json("run/label_barrier.json")
        require(result["status"] == "complete_m512_downstream_replay"
                and audit["status"] == "passed" and audit["errors"] == [], "Replay or numerical audit did not complete")
        for record in (result, audit, seal):
            require(record["plan_sha256"] == manifest["plan_sha256"]
                    and record["worker_sha256"] == plan["worker_sha256"], "Plan/worker receipt binding differs")
        require(audit["checker_sha256"] == plan["audit_sha256"], "Independent checker binding differs")
        originals = audit["original_artifact_sha256"]
        hash_map(originals)
        require(len(originals) == 92, "Complete original production artifact whitelist is required")
        for name, expected in originals.items():
            require(members.get("run/" + name) == expected, "Original production artifact mismatch: " + name)
        require(audit["original_artifacts_unchanged"] is True and audit["inputs_unchanged"] is True
                and audit["source_archives_unchanged"] is True, "Numerical audit records input drift")
        pins = expected_input_pins(plan)
        require(result["input_hashes_before"] == result["input_hashes_after"] == audit["input_sha256"]
                == seal["input_hashes"] == pins, "Saved input receipt hashes differ")
        require(result["label_barrier_sha256"] == members["run/label_barrier.json"]
                and result["label_barrier_passed"] is True
                and seal["status"] == "all_nearest_reference_vectors_sealed"
                and seal["labels_decoded"] is False and seal["vectors"] == result["vectors"],
                "Global label barrier binding differs")
        require(seal["split_manifest_sha256"] == members["run/splits_before_labels.json"],
                "Development split manifest binding differs")
        vectors = indexed_rows(result["vectors"])
        require(len({v["path"] for v in vectors.values()}) == 84, "Prediction paths must be unique")
        for vector in vectors.values():
            relative_path(vector["path"])
            require(members.get("run/" + vector["path"]) == vector["sha256"], "Prediction-vector hash binding differs")
        rows, checked = indexed_rows(result["records"]), indexed_rows(audit["recomputed_records"])
        exact_rows = {(row["dataset"], row["seed"], row["prefix_length"]): row
                      for row in rows.values() if row["arm"] == EXACT}
        for identifier, row in rows.items():
            require(all(row[key] == vectors[identifier][key] == checked[identifier][key] for key in IDENTITY),
                    "Vector/result/audit identities differ")
            check_counts(row)
            check_counts(checked[identifier])
            require(all(row[key] == checked[identifier][key] for key in
                        COUNTS + ("accuracy", "reference_accuracy", "accuracy_deficit")),
                    "Result/audit paired counts differ")
            reference = exact_rows[(row["dataset"], row["seed"], row["prefix_length"])]
            require(row["reference_correct"] == reference["correct"],
                    "Paired rows do not share the same exact reference")
        decision = decision_from_rows(list(rows.values()))
        require(result["decision"] == audit["decision"] == decision
                and audit["descriptive_preservation_pass"] is decision["descriptive_preservation_pass"],
                "Exact four-cell descriptive decisions differ")
        pools = pool_summaries_from_rows(list(rows.values()))
        require(result["pool_summaries"] == audit["recomputed_pool_summaries"] == pools,
                "Nested pool summaries differ")
        require(result["scheduled_vectors"] == seal["scheduled_vectors"] == audit["nearest_reference_vectors_checked"] == 84
                and result["scheduled_predictions"] == seal["scheduled_predictions"] == audit["nearest_global_ids_checked"] == 168000
                and result["reference_vectors"] == audit["exact_reference_contexts_checked"] == 12
                and result["selected_batch_vectors"] == audit["source_batches_checked"] == 72,
                "Saved scheduled/recomputed cardinalities differ")
        require(result["official_test_inputs_loaded"] is False and audit["official_test_inputs_loaded"] is False
                and result["labels_loaded"] is True and audit["training_label_files_decoded"] == 6
                and result["acquisition_calls"] == audit["selector_calls"] == 0
                and result["classifier_training_runs"] == audit["training_runs"] == 0
                and result["formal_noninferiority_claimed"] is False
                and audit["formal_noninferiority_claimed"] is False
                and audit["label_barrier_verified_before_audit_decode"] is True,
                "Recorded evaluator/access scope differs")
    return {"status": "passed", "schema": "local8-m512-offline-integrity-v1",
            "manifest_sha256": file_digest(manifest_path), "archive_sha256": archive_spec["sha256"],
            "public_files_checked": len(files), "archive_members_checked": len(members),
            "original_production_files_checked": len(originals), "saved_prediction_vectors_checked": 84,
            "scheduled_predictions_in_saved_audit": 168000, "decision": decision,
            "pool_summaries_checked": len(pools), "archive_extracted": False,
            "numerical_geometry_replayed": False, "labels_decoded": False,
            "scope": "Offline streaming byte integrity and saved arithmetic/decision consistency; the earlier numerical audit is evidence, not repeated by this verifier."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).with_name("m512-evidence-manifest.json"))
    args = parser.parse_args(argv)
    try:
        receipt = verify_m512_release(args.manifest)
    except (VerificationError, OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as error:
        print(json.dumps({"status": "failed", "errors": [str(error)], "numerical_geometry_replayed": False}))
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
