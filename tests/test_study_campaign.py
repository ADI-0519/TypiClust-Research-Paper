"""Operational checks for sequential execution and fail-closed reporting."""

import json
import subprocess
from io import StringIO
from pathlib import Path

import pytest

from scripts import run_study_campaign as campaign


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = Path(campaign.__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    study = tmp_path / "study.json"
    registration = tmp_path / "registration.json"
    study.write_text("{}", encoding="utf-8")
    registration.write_text("{}", encoding="utf-8")
    return study, registration


def test_campaign_runs_reporting_only_after_execution(prepared, monkeypatch):
    study, registration = prepared
    commands = []
    monkeypatch.setattr(campaign, "_run", lambda command, **kwargs: commands.append(command))
    campaign.run_campaign(study=study, registration=registration)
    assert [command[4] for command in commands] == [
        "scripts.run_registered_study", "scripts.finalize_study",
    ]
    events = [json.loads(line) for line in
              (registration.parent / "campaign.events.jsonl").read_text().splitlines()]
    assert [(event["phase"], event["status"]) for event in events] == [
        ("execution", "started"), ("execution", "completed"),
        ("reporting", "started"), ("reporting", "completed"),
    ]
    assert not (registration.parent / "campaign.lock").exists()


def test_execution_failure_preserves_phase_and_never_reports(prepared, monkeypatch):
    study, registration = prepared
    commands = []

    def fail(command, **kwargs):
        commands.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(campaign, "_run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        campaign.run_campaign(study=study, registration=registration)
    assert len(commands) == 1
    events = [json.loads(line) for line in
              (registration.parent / "campaign.events.jsonl").read_text().splitlines()]
    assert events[-1]["phase"] == "execution"
    assert events[-1]["status"] == "failed"
    assert not (registration.parent / "campaign.lock").exists()


def test_existing_lock_refuses_before_execution(prepared, monkeypatch):
    study, registration = prepared
    lock = registration.parent / "campaign.lock"
    lock.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(campaign, "_run", lambda *args, **kwargs: pytest.fail("must not execute"))
    with pytest.raises(FileExistsError):
        campaign.run_campaign(study=study, registration=registration)
    assert lock.read_text() == "existing"


def test_interruption_terminates_and_waits_for_child(monkeypatch, tmp_path):
    calls = []

    class InterruptedOutput:
        def __iter__(self):
            raise KeyboardInterrupt

        def close(self):
            calls.append("stdout_closed")

    class Process:
        stdout = InterruptedOutput()
        pid = 123

        def poll(self):
            return None

        def terminate(self):
            calls.append("terminated")

        def wait(self, timeout=None):
            calls.append(("waited", timeout))
            return 0

    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(KeyboardInterrupt):
        campaign._run(["unused"], root=tmp_path, log=StringIO())
    assert calls == ["terminated", ("waited", 15), "stdout_closed"]


def test_uncertain_child_exit_retains_lock(prepared, monkeypatch):
    study, registration = prepared

    def fail(*args, **kwargs):
        raise campaign._UnconfirmedChildExit("inspect the child")

    monkeypatch.setattr(campaign, "_run", fail)
    with pytest.raises(campaign._UnconfirmedChildExit):
        campaign.run_campaign(study=study, registration=registration)
    assert (registration.parent / "campaign.lock").is_file()
