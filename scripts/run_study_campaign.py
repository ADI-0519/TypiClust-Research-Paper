"""Run a sealed study and its complete reporting pipeline, retaining local logs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


class _UnconfirmedChildExit(RuntimeError):
    """Keep the campaign lock when subprocess cleanup cannot be confirmed."""


def _event(handle: TextIO, phase: str, **fields: object) -> None:
    handle.write(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": phase, **fields,
    }, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _run(command: list[str], *, root: Path, log: TextIO) -> None:
    """Stream each subprocess to both the task terminal and an append-only log."""
    process = subprocess.Popen(
        command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        returncode = process.wait()
    except BaseException:
        if process.poll() is None:
            try:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
            except Exception as exc:
                raise _UnconfirmedChildExit(
                    f"child exit is unconfirmed for PID {process.pid}; retain the campaign "
                    "lock and inspect that process before resuming"
                ) from exc
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def run_campaign(*, study: Path, registration: Path) -> None:
    """Serialize local campaigns; stop at the first execution or reporting error.

    The runner and finalizer independently verify the seal. Logs and the phase
    journal describe orchestration only; canonical artifacts remain authoritative.
    A lock left by abrupt termination requires checking for a surviving process
    before manually removing that lock and resuming the same sealed grid.
    """
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        raise RuntimeError(f"run the campaign from the repository root: {root}")
    study, registration = study.resolve(), registration.resolve()
    if not study.is_file() or not registration.is_file():
        raise FileNotFoundError("the study and its pre-execution registration must already exist")
    output = registration.parent
    lock = output / "campaign.lock"
    # Exclusive creation prevents two ordinary campaign invocations sharing caches.
    with lock.open("x", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "registration": str(registration)}, handle)
    release_lock = True
    try:
        with (
            (output / "campaign.log").open("a", encoding="utf-8") as log,
            (output / "campaign.events.jsonl").open("a", encoding="utf-8") as journal,
        ):
            arguments = ["--study", str(study), "--registration", str(registration)]
            phase = "execution"
            try:
                _event(journal, phase, status="started", pid=os.getpid())
                _run([sys.executable, "-u", "-B", "-m", "scripts.run_registered_study",
                      *arguments], root=root, log=log)
                _event(journal, phase, status="completed")
                phase = "reporting"
                _event(journal, phase, status="started")
                _run([sys.executable, "-u", "-B", "-m", "scripts.finalize_study",
                      *arguments], root=root, log=log)
                _event(journal, phase, status="completed")
            except BaseException as exc:
                if isinstance(exc, _UnconfirmedChildExit):
                    release_lock = False
                _event(journal, phase, status="failed", error=type(exc).__name__)
                raise
    finally:
        if release_lock:
            lock.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args(argv)
    run_campaign(study=args.study, registration=args.registration)


if __name__ == "__main__":
    main()
