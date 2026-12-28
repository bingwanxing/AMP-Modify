"""Command-line interface for frozen candidate screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from filtering.config import MAIN_HEADS, ScreeningPaths
from filtering.model import instantiate_model, load_artifact
from filtering.service import ScreeningService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen = subparsers.add_parser("screen", help="screen a compiled candidate JSON")
    screen.add_argument("input", type=Path)
    screen.add_argument("--output", type=Path, required=True)
    screen.add_argument("--target-family", choices=MAIN_HEADS, required=True)
    screen.add_argument("--device", default="")
    screen.add_argument("--include-structure-duplicates", action="store_true")

    subparsers.add_parser(
        "validate-assets", help="load every checkpoint and verify strict state compatibility"
    )
    return parser


def validate_assets() -> dict[str, object]:
    import torch

    paths = ScreeningPaths.from_environment()
    paths.validate()
    results = []
    for checkpoint in paths.required_checkpoints():
        artifact = load_artifact(checkpoint)
        model = instantiate_model(artifact, torch.device("cpu"))
        results.append(
            {
                "checkpoint": checkpoint.name,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "fusion_type": artifact.config.get("fusion_type"),
                "pair_head_layers": artifact.config.get("pair_head_layers", 1),
            }
        )
    return {"status": "SUCCESS", "checkpoints": results}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-assets":
        print(json.dumps(validate_assets(), indent=2, sort_keys=True))
        return 0
    service = ScreeningService(device=args.device)
    report = service.screen_file(
        args.input,
        args.output,
        target_family=args.target_family,
        include_structure_duplicates=args.include_structure_duplicates,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "summary": report["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
