"""Create or verify a local pre-execution freeze; never external preregistration."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.study_registration import register_study, verify_registration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Repository study-plan JSON.")
    parser.add_argument(
        "--output", type=Path, default=Path("results/study_fresh/registration.json")
    )
    parser.add_argument("--verify", action="store_true", help="Verify existing freeze without rewriting.")
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != repository_root:
        parser.exit(
            status=1,
            message=f"Run local study registration from the repository root: {repository_root}\n",
        )
    try:
        if args.verify:
            registration = verify_registration(args.study, args.output)
            print(f"Verified local study freeze: {registration['study_id']}")
        else:
            registration = register_study(args.study, args.output)
            print(f"Created local pre-execution freeze: {registration['study_id']} at {args.output}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(status=1, message=f"Study freeze rejected: {exc}\n")


if __name__ == "__main__":
    main()
