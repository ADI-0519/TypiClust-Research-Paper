"""Verify packaged evidence and recorded decisions; never replay ML geometry.

This standard-library verifier reads files/ZIP streams without extraction.  A
passing result establishes integrity and recorded decision consistency, not a new
independent numerical replay, a signature, or a raw-data scientific reproduction.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile


class VerificationError(ValueError):
    """The release violates its declared evidence contract."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def safe_relative(value):
    require(isinstance(value, str) and value, "empty/non-string relative path")
    require("\\" not in value and ":" not in value and "\x00" not in value,
            "ambiguous relative path: " + value)
    path = PurePosixPath(value)
    require(not path.is_absolute() and all(p not in ("", ".", "..")
                                          for p in value.split("/")),
            "unsafe relative path: " + value)
    return path


def digest(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return digest(stream)


def no_duplicate_keys(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate JSON key: " + key)
        value[key] = item
    return value


def load_json(stream):
    def invalid_constant(value):
        raise VerificationError("nonfinite JSON constant: " + value)
    return json.load(stream, object_pairs_hook=no_duplicate_keys,
                     parse_constant=invalid_constant)


def hashes(mapping, label):
    require(isinstance(mapping, dict) and mapping, label + " must be nonempty")
    folded = set()
    for name, expected in mapping.items():
        safe_relative(name)
        require(name.casefold() not in folded, label + " has case-colliding paths")
        folded.add(name.casefold())
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                label + " has invalid SHA256: " + name)


def number(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), "invalid finite number: " + name)
    return value


def four_rules(result, audit):
    d = result["decision"]
    get = lambda key: number(d[key], key)
    mse = get("best_control_mean_contrast_mse")
    control_gap = get("mean_best_control_increment_relative_shortfall")
    gap = get("mean_increment_relative_shortfall")
    rules = {
        "fidelity_pass": mse > 0 and get("mean_primary_contrast_mse") <= .8 * mse,
        "utility_pass": gap <= .05 and get("max_increment_relative_shortfall") <= .10,
        "resources_pass": get("mean_kernel_work_ratio") <= .5
        and get("mean_distance_equivalent_work_proxy_ratio") <= .5
        and get("mean_primary_cold_seconds") < min(
            get("mean_reference_cold_dense_seconds"), get("mean_reference_cold_lazy_seconds")),
        "selector_benefit_pass": control_gap > 0 and control_gap - gap >= .005
        and gap <= .8 * control_gap,
    }
    for key, calculated in rules.items():
        require(d[key] is calculated, "recorded four-rule mismatch: " + key)
        require(audit["gate_components"][key] is calculated,
                "independent-audit rule mismatch: " + key)
    for table_key, best_key, value in (
        ("control_mean_contrast_mse", "best_control", mse),
        ("control_mean_increment_relative_shortfall", "best_gap_control", control_gap),
    ):
        table = d[table_key]
        require(isinstance(table, dict) and len(table) == 2, "both controls required")
        values = {key: number(v, table_key + "/" + key) for key, v in table.items()}
        require(d[best_key] in values and values[d[best_key]] == min(values.values()) == value,
                "best-control mismatch: " + table_key)
    passed = all(rules.values())
    require(result["engineering_go"] is passed and d["engineering_go"] is passed
            and audit["engineering_go"] is passed, "combined scientific decision mismatch")
    require(result["labels_loaded"] is False and result["official_test_inputs_loaded"] is False
            and result["training_runs"] == 0, "acquisition-only access contract mismatch")
    return passed, rules


def nn_decision(result, audit):
    require(audit["nearest_global_ids_checked"] == 120000
            and audit["nearest_reference_vectors_checked"] == 60,
            "NN audit must cover 120000 IDs / 60 vectors")
    require(audit["label_barrier_verified_before_audit_decode"] is True
            and result["label_barrier_passed"] is True, "NN label barrier not verified")
    require(audit["formal_noninferiority_claimed"] is False
            and result["formal_noninferiority_claimed"] is False,
            "formal noninferiority is outside this release")
    require(result["official_test_inputs_loaded"] is False
            and result["classifier_training_runs"] == 0
            and result["acquisition_calls"] == 0, "NN replay access contract mismatch")
    rows = audit["recomputed_records"]
    require(len(rows) == len(result["records"]) == 60, "NN recorded row count")
    by_id = {r["record_id"]: r for r in result["records"]}
    require(len(by_id) == 60, "duplicate NN record ID")
    audit_ids = [r["record_id"] for r in rows]
    require(len(set(audit_ids)) == 60 and set(audit_ids) == set(by_id),
            "NN audit record ID set/uniqueness mismatch")
    keys = ("arm", "count", "correct", "reference_correct", "deficit_correct",
            "both_correct", "method_only_correct", "reference_only_correct", "both_wrong",
            "total_budget", "seed", "draw")
    for row in rows:
        require(row["record_id"] in by_id, "NN record missing from result")
        require(all(row[key] == by_id[row["record_id"]][key] for key in keys),
                "NN result/audit count mismatch")
        n, own, ref = (row[key] for key in ("count", "correct", "reference_correct"))
        require(all(type(row[key]) is int for key in keys if key not in ("arm", "draw")),
                "NN counts/identities must be integers")
        require((row["arm"] == "full_bank_exact" and row["draw"] is None)
                or (type(row["draw"]) is int and 0 <= row["draw"] < 3),
                "NN draw identity mismatch")
        require(n == 2000 and 0 <= own <= n and 0 <= ref <= n,
                "invalid NN counts")
        require(all(row[key] >= 0 for key in (
            "both_correct", "method_only_correct", "reference_only_correct", "both_wrong")),
            "negative NN contingency cell")
        require(row["deficit_correct"] == ref - own
                and own == row["both_correct"] + row["method_only_correct"]
                and ref == row["both_correct"] + row["reference_only_correct"]
                and sum(row[k] for k in ("both_correct", "method_only_correct",
                                        "reference_only_correct", "both_wrong")) == n,
                "NN paired contingency arithmetic mismatch")
    passed = True
    for budget in (20, 60):
        primary = [r for r in rows if r["arm"] == "local8_mass" and r["total_budget"] == budget]
        require(len(primary) == 9, "NN primary nested grid count")
        count = sum(r["count"] for r in primary)
        deficit = sum(r["deficit_correct"] for r in primary)
        mean = Fraction(deficit, count)
        worst = max(Fraction(r["deficit_correct"], r["count"]) for r in primary)
        ok = mean <= Fraction(1, 100) and worst <= Fraction(3, 100)
        for decision in (result["decision"], audit["decision"]):
            require(decision["mean_deficit_margin"] == "1/100"
                    and decision["worst_record_deficit_margin"] == "3/100",
                    "NN prospective margins changed")
            table = decision["by_total_budget"][str(budget)]
            require(table["records"] == 9 and table["count_sum"] == count
                    and table["summed_correct_deficit"] == deficit,
                    "NN budget summary count mismatch")
            require(table["mean_pass"] is (mean <= Fraction(1, 100))
                    and table["worst_record_pass"] is (worst <= Fraction(3, 100)),
                    "NN integer margin decision mismatch")
        passed = passed and ok
    require(result["decision"]["descriptive_preservation_pass"] is passed
            and audit["decision"]["descriptive_preservation_pass"] is passed
            and audit["descriptive_preservation_pass"] is passed, "NN combined decision mismatch")
    return passed


def verify_release(manifest_path):
    manifest_path = Path(manifest_path).resolve(strict=True)
    root = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8-sig") as stream:
        manifest = load_json(stream)
    require(isinstance(manifest.get("schema"), str) and manifest["schema"], "manifest schema missing")
    files = manifest["files"]
    hashes(files, "public files")
    for relative, expected in files.items():
        path = root.joinpath(*safe_relative(relative).parts)
        resolved = path.resolve(strict=True)
        require(resolved.is_relative_to(root) and not path.is_symlink() and resolved.is_file(),
                "public path escapes release root: " + relative)
        require(file_digest(resolved) == expected, "public file hash mismatch: " + relative)
    archive = manifest["archive"]
    archive_name = archive["path"]
    safe_relative(archive_name)
    require(archive_name in files, "archive must be bound in public files")
    members = archive["members"]
    hashes(members, "archive members")
    cohorts = manifest["cohorts"]
    require(isinstance(cohorts, list) and len(cohorts) == 7, "seven final cohorts required")
    cohort_ids = set()
    cohort_results, cohort_audits = set(), set()
    summaries = []
    whitelist_checks = 0
    kinds = {"four_rule": 0, "nearest_neighbor": 0, "descriptive_walltime": 0}
    with zipfile.ZipFile(root / archive_name, "r") as zipped:
        infos = zipped.infolist()
        names, folded = set(), set()
        for info in infos:
            safe_relative(info.filename)
            require(not info.is_dir(), "directory entries are not release evidence")
            require(info.filename not in names and info.filename.casefold() not in folded,
                    "duplicate/case-colliding ZIP member")
            require(not stat.S_ISLNK(info.external_attr >> 16), "ZIP symlink rejected")
            require(not info.flag_bits & 1, "encrypted ZIP evidence rejected")
            names.add(info.filename)
            folded.add(info.filename.casefold())
        require(names == set(members), "archive member set mismatch (missing/extra entries)")
        for name, expected in members.items():
            with zipped.open(name) as stream:
                require(digest(stream) == expected, "archive member hash mismatch: " + name)

        def archived_json(name):
            safe_relative(name)
            require(name in members, "unbound JSON member: " + name)
            with zipped.open(name) as binary:
                import io
                with io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
                    return load_json(stream)

        for cohort in cohorts:
            identifier = cohort["id"]
            require(isinstance(identifier, str) and identifier and identifier not in cohort_ids,
                    "cohort IDs must be unique strings")
            cohort_ids.add(identifier)
            require(cohort["result"] not in cohort_results and cohort["audit"] not in cohort_audits,
                    "cohort result/audit paths must be unique")
            cohort_results.add(cohort["result"])
            cohort_audits.add(cohort["audit"])
            result = archived_json(cohort["result"])
            audit = archived_json(cohort["audit"])
            require(audit["status"] == "passed" and audit["errors"] == [],
                    "independent audit did not pass: " + identifier)
            whitelist = audit["original_artifact_sha256"]
            hashes(whitelist, "original audit whitelist")
            parent = safe_relative(cohort["audit"]).parent
            require(cohort["result"] == (parent / "results.json").as_posix()
                    and whitelist.get("results.json") == members.get(cohort["result"]),
                    "cohort result is not the audit-bound original result")
            for relative, expected in whitelist.items():
                name = (parent / safe_relative(relative)).as_posix()
                require(members.get(name) == expected,
                        "original audit whitelist mismatch: " + name)
                whitelist_checks += 1
            expected = cohort["expected_scientific_pass"]
            if "gate_components" in audit:
                require(type(expected) is bool, "four-rule expected decision must be boolean")
                passed, rules = four_rules(result, audit)
                kind = "four_rule"
            elif "nearest_global_ids_checked" in audit:
                require(type(expected) is bool, "NN expected decision must be boolean")
                passed, rules = nn_decision(result, audit), None
                kind = "nearest_neighbor"
            else:
                require(expected is None and audit["descriptive_stress_panel_only"] is True
                        and audit["old_gate_decisions_changed"] is False
                        and result["earlier_gate_decisions_changed"] is False
                        and "comparison_report" in result, "unrecognized descriptive-only cohort")
                passed, rules = None, None
                kind = "descriptive_walltime"
            require(passed is expected, "expected scientific decision mismatch: " + identifier)
            require(len(whitelist) == (69 if kind == "nearest_neighbor" else 67),
                    "original audit whitelist count mismatch: " + identifier)
            kinds[kind] += 1
            summaries.append({"id": identifier, "kind": kind, "scientific_pass": passed,
                              "gate_components": rules, "original_files_checked": len(whitelist)})
            del result, audit
        require(kinds == {"four_rule": 5, "nearest_neighbor": 1, "descriptive_walltime": 1},
                "final cohort kinds are incomplete")
        decisions = [v["scientific_pass"] for v in summaries if v["kind"] == "four_rule"]
        require(decisions.count(True) == 4 and decisions.count(False) == 1,
                "four positive cohorts and preserved portability failure required")
        cv_members = manifest["original_cv_evidence"]
        require(isinstance(cv_members, list) and len(cv_members) == 2
                and len(set(cv_members)) == 2, "two original CV records required")
        cv_summary = []
        for name in cv_members:
            record = archived_json(name)
            if "simclr" in name.lower():
                representation, improvement = "simclr", 3.4855
            elif "dinov2" in name.lower():
                representation, improvement = "dinov2", 3.4225
            else:
                raise VerificationError("CV record must identify its representation")
            require(record["replicate_count"] == 20 and record["primary_budget"] == 10
                    and record["datasets"] == ["cifar10"] and len(record["methods"]) == 7
                    and len(set(record["methods"])) == 7 and record["total_runs"] == 140,
                    "original CV protocol counts mismatch")
            require(math.isclose(number(record["paired_improvement_pp"], "CV improvement"),
                                 improvement, rel_tol=0, abs_tol=1e-9),
                    "original CV improvement mismatch")
            cv_summary.append({"representation": representation, "runs": record["total_runs"],
                               "replicate_count": 20, "paired_improvement_pp": improvement})
        require({v["representation"] for v in cv_summary} == {"simclr", "dinov2"},
                "both original feature packages required")
    return {
        "status": "passed", "schema": "local8-public-integrity-and-decisions-v1",
        "manifest_sha256": file_digest(manifest_path), "archive_sha256": files[archive_name],
        "public_files_checked": len(files), "archive_members_checked": len(members),
        "original_whitelist_entries_checked": whitelist_checks, "cohorts": summaries,
        "original_cv_evidence": cv_summary, "original_cv_total_runs": 280,
        "scope": "Streaming integrity and recorded arithmetic/decision consistency only; no numerical geometry replay, labels, acquisition, training, extraction, or raw-input reproduction.",
        "numerical_geometry_replayed": False, "archive_extracted": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).with_name("release-manifest.json"))
    args = parser.parse_args(argv)
    try:
        receipt = verify_release(args.manifest)
    except (VerificationError, OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as error:
        print(json.dumps({"status": "failed", "errors": [str(error)],
                          "numerical_geometry_replayed": False, "archive_extracted": False}))
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
