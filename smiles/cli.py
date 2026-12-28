"""Command-line interface for AMP candidate SMILES compilation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from smiles.compiler import CandidateStructureCompiler
from smiles.smi import export_smi_document, export_smi_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser(
        "compile",
        help="compile a generation JSON file to canonical isomeric SMILES",
    )
    compile_parser.add_argument("input", type=Path)
    compile_parser.add_argument("--output", type=Path, required=True)
    compile_parser.add_argument(
        "--smi-output",
        type=Path,
        help="also export successful candidates as SMILES<TAB>candidate_id",
    )

    export_parser = subparsers.add_parser(
        "export-smi",
        help="export a compiled structure JSON file as a two-column .smi file",
    )
    export_parser.add_argument("input", type=Path)
    export_parser.add_argument("--output", type=Path, required=True)

    subparsers.add_parser(
        "validate-templates",
        help="validate the structure template registry against generation rules",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate-templates":
            compiler = CandidateStructureCompiler()
            result = {"valid": True, "compiler": compiler.metadata}
        elif args.command == "export-smi":
            result = export_smi_file(args.input, args.output)
        else:
            compiler = CandidateStructureCompiler()
            compilation = compiler.compile_file(args.input, args.output)
            result = {
                "output_path": str(args.output.resolve()),
                "status": compilation["status"],
                "compiler": compilation["compiler"],
                "summary": compilation["summary"],
            }
            if args.smi_output is not None:
                result["smi_export"] = export_smi_document(
                    compilation,
                    args.smi_output,
                )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        if args.command == "compile" and result["status"] != "SUCCESS":
            return 1
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                {"valid": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
