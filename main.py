"""
heat1d — 1D transient heat conduction solver (FiPy-based)

Usage:
    python main.py input.yaml
    python main.py input.yaml --validate-only
"""

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1D transient heat conduction solver (FiPy)"
    )
    parser.add_argument("input", type=Path, help="YAML input file")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate input file and exit without solving",
    )
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Error: input file '{args.input}' not found.")

    from loader import load

    config, config_path = load(args.input)

    if args.validate_only:
        print(f"Input '{args.input}' is valid.")
        sys.exit(0)

    from solver import run

    run(config, config_path)


if __name__ == "__main__":
    main()
