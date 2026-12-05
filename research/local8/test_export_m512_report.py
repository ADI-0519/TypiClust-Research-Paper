"""Regression checks for exact count-report alignment with auditor diagnostics."""
import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("m512_report_under_test", Path(__file__).with_name("export_m512_report.py"))
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def fixture():
    rows = [{"record_id": "first", "count": 2000, "correct": 400},
            {"record_id": "second", "count": 2000, "correct": 401}]
    original = {"decision": {"pass": True}, "records": rows}
    audit = {"decision": {"pass": True}, "recomputed_records": copy.deepcopy(rows)}
    for row in audit["recomputed_records"]:
        row["selected_class_count"] = 20
    return original, audit


def test_auditor_diagnostic_fields_and_reordering_are_preserved():
    original, audit = fixture()
    audit["recomputed_records"].reverse()
    REPORT.verify_saved_records(original, audit)
    assert audit["recomputed_records"][0]["selected_class_count"] == 20


def test_changed_correctness_count_cannot_enter_report():
    original, audit = fixture()
    audit["recomputed_records"][0]["correct"] += 1
    with pytest.raises(ValueError, match="paired record"):
        REPORT.verify_saved_records(original, audit)


def test_duplicate_recomputed_records_are_rejected():
    original, audit = fixture()
    audit["recomputed_records"] = [audit["recomputed_records"][0]]*2
    with pytest.raises(ValueError, match="Duplicate"):
        REPORT.verify_saved_records(original, audit)


def test_missing_recomputed_record_is_rejected():
    original, audit = fixture()
    audit["recomputed_records"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        REPORT.verify_saved_records(original, audit)
