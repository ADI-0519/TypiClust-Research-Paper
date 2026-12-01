"""Validate canonical runs and optionally make passive, offline ClearML copies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tracking import (
    build_export_snapshot,
    export_clearml_offline,
    verify_export_sources,
    write_export_manifest,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root containing runs/*.json")
    parser.add_argument("--manifest", type=Path, required=True, help="New export manifest path")
    parser.add_argument("--offline", action="store_true", help="Also create local ClearML sessions")
    parser.add_argument("--cache-dir", type=Path, help="Dedicated SDK cache; required with --offline")
    parser.add_argument("--project", default="TypiClust research")
    parser.add_argument("--integrity-audit", type=Path, help="Attach a separately supplied audit JSON")
    args = parser.parse_args(argv)
    if args.offline and args.cache_dir is None:
        parser.error("--offline requires an explicit local --cache-dir")
    if not args.offline and args.cache_dir is not None:
        parser.error("--cache-dir requires --offline")
    if args.manifest.resolve().is_relative_to((args.root / "runs").resolve()):
        parser.error("the export manifest must be outside the canonical runs directory")
    if args.cache_dir and args.cache_dir.resolve().is_relative_to((args.root / "runs").resolve()):
        parser.error("the SDK cache must be outside the canonical runs directory")
    snapshot = build_export_snapshot(args.root, integrity_audit=args.integrity_audit)
    write_export_manifest(snapshot, args.manifest)
    verify_export_sources(snapshot)
    manifest = json.loads(snapshot.manifest_json)
    print(f"Validated {manifest['exported_runs']}/{manifest['expected_runs']} configured runs")
    print(f"Manifest: {args.manifest}")
    if args.offline:
        exports = export_clearml_offline(
            snapshot, cache_dir=args.cache_dir, project_name=args.project,
        )
        for record in exports:
            print(f"{record['run_id']}: {record['offline_folder']}")


if __name__ == "__main__":
    main()
