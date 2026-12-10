"""Command-line utility for generating SylSeg configuration files."""

import argparse
from pathlib import Path
from importlib.resources import files


def main():
    parser = argparse.ArgumentParser(
        prog="sylseg-config",
        description="Generate editable SylSeg YAML configuration files.",
    )

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--offline",
        action="store_true",
        help="Generate offline inference configuration.",
    )

    group.add_argument(
        "--online",
        action="store_true",
        help="Generate online inference configuration.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Custom output YAML file path.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing configuration file.",
    )

    args = parser.parse_args()

    filename = "offline.yaml" if args.offline else "online.yaml"

    source = (
        files("sylseg")
        .joinpath("configs")
        .joinpath(filename)
    )

    destination = (
        args.output
        if args.output is not None
        else Path.cwd() / filename
    )

    destination = destination.expanduser().resolve()

    if destination.exists() and not args.force:
        parser.error(
            f"File already exists: {destination}. "
            "Use --force to overwrite it."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_bytes(source.read_bytes())

    print(f"Configuration created: {destination}")


if __name__ == "__main__":
    main()
