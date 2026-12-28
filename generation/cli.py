"""Command-line interface for planning and generating AMP modification instructions."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from generation.batch import BatchCandidateGenerator
from generation.combiner import ScreenedCandidateCombiner
from generation.config import API_MODES, STAGE1_MODES, GenerationConfig
from generation.model_client import load_structured_output_schema
from generation.pipeline import CandidateGenerator, deterministic_stage1_plan
from generation.prompts import STAGE2_SYSTEM_PROMPT, build_stage2_prompt
from generation.validator import (
    STAGE2_SCHEMAS,
    ContractError,
    GenerationRuleValidator,
    load_json,
)
from generation.transport import create_model_client
from knowledge.evidence import RulesOnlyEvidenceProvider


def _add_runtime_options(parser: argparse.ArgumentParser, *, include_stage1: bool = True) -> None:
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-mode", choices=sorted(API_MODES), default=None)
    if include_stage1:
        parser.add_argument("--stage1-mode", choices=sorted(STAGE1_MODES), default=None)
    parser.add_argument("--knowledge-database", default=None)
    parser.add_argument(
        "--knowledge-required",
        action=argparse.BooleanOptionalAction,
        default=None,
    )


def _config(args: argparse.Namespace) -> GenerationConfig:
    config = GenerationConfig.from_env()
    updates = {
        key: value
        for key, value in {
            "model": getattr(args, "model", None),
            "api_mode": getattr(args, "api_mode", None),
            "stage1_mode": getattr(args, "stage1_mode", None),
            "knowledge_database": getattr(args, "knowledge_database", None),
            "knowledge_required": getattr(args, "knowledge_required", None),
        }.items()
        if value is not None
    }
    config = replace(config, **updates)
    config.validate()
    return config


def _write_json(value: Any, output: Path | None = None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="analyze a request and build deterministic Stage 1 tasks")
    plan.add_argument("request", type=Path)

    generate = subparsers.add_parser("generate", help="run the five-step generation pipeline")
    generate.add_argument("request", type=Path)
    generate.add_argument("--output", type=Path)
    _add_runtime_options(generate)

    batch = subparsers.add_parser(
        "batch-generate",
        help="generate an exact global candidate target from a CSV sequence source",
    )
    batch.add_argument("csv", type=Path)
    batch.add_argument("--output-dir", type=Path, required=True)
    batch.add_argument("--design-objective", type=Path, required=True)
    batch.add_argument("--target", type=int, default=10_000)
    batch.add_argument("--per-sequence-budget", type=int, default=20)
    batch.add_argument("--seed", type=int, default=20_260_731)
    batch.add_argument("--sequence-column", default="Sequence")
    batch.add_argument("--id-column", default="ID")
    batch.add_argument("--max-consecutive-failures", type=int, default=3)
    batch.add_argument("--snapshot-interval", type=int, default=10)
    _add_runtime_options(batch)

    combine = subparsers.add_parser(
        "combine-selected",
        help="combine caller-screened single-modification candidates",
    )
    combine.add_argument("input", type=Path)
    combine.add_argument("--output", type=Path, required=True)
    combine.add_argument("--target-operation-count", type=int, default=2)
    combine.add_argument("--max-combinations-per-parent", type=int, default=None)
    combine.add_argument("--max-operations-per-candidate", type=int, default=None)

    extend = subparsers.add_parser(
        "extend-selected",
        help="extend screened multi-operation seeds by exactly one screened operation",
    )
    extend.add_argument("input", type=Path, help="screened seed candidate JSON")
    extend.add_argument("--singles", type=Path, required=True)
    extend.add_argument("--output", type=Path, required=True)
    extend.add_argument("--target-operation-count", type=int, required=True)
    extend.add_argument("--max-combinations-per-parent", type=int, default=None)
    extend.add_argument("--max-operations-per-candidate", type=int, default=None)

    smoke = subparsers.add_parser("smoke-api", help="make exactly one schema-constrained model call")
    _add_runtime_options(smoke, include_stage1=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validator = GenerationRuleValidator()
        if args.command == "plan":
            request = load_json(args.request)
            context = validator.analyze_request(request)
            response = deterministic_stage1_plan(context)
            result = validator.validate_stage1(request, response)
            _write_json({"tasks": result["tasks"], "context": result["context"]})
            return 0

        if args.command == "combine-selected":
            result = ScreenedCandidateCombiner(validator).combine_document(
                load_json(args.input),
                input_path=args.input,
                max_combinations_per_parent=args.max_combinations_per_parent,
                target_operation_count=args.target_operation_count,
                max_operations_per_candidate=args.max_operations_per_candidate,
            )
            _write_json(result, args.output)
            return 0

        if args.command == "extend-selected":
            result = ScreenedCandidateCombiner(validator).extend_document(
                load_json(args.input),
                load_json(args.singles),
                input_path=args.input,
                singles_path=args.singles,
                target_operation_count=args.target_operation_count,
                max_combinations_per_parent=args.max_combinations_per_parent,
                max_operations_per_candidate=args.max_operations_per_candidate,
            )
            _write_json(result, args.output)
            return 0

        config = _config(args)
        if args.command == "generate":
            result = CandidateGenerator(config, validator=validator).generate(load_json(args.request))
            _write_json(result, args.output)
            return 0 if result["status"] not in {"INVALID_REQUEST", "GENERATION_FAILED"} else 1

        if args.command == "batch-generate":
            state = BatchCandidateGenerator(config, validator=validator).run(
                args.csv,
                args.output_dir,
                design_objective=load_json(args.design_objective),
                target_candidate_count=args.target,
                per_sequence_budget=args.per_sequence_budget,
                seed=args.seed,
                sequence_column=args.sequence_column,
                id_column=args.id_column or None,
                max_consecutive_failures=args.max_consecutive_failures,
                snapshot_interval=args.snapshot_interval,
            )
            _write_json(state)
            return 0 if state["status"] == "COMPLETE" else 1

        request = {
            "parent_sequence": "ACDEF",
            "allowed_modifications": ["C_TERMINAL_AMIDATION"],
            "candidate_budget": 1,
            "design_objective": {
                "target_family": "STAPHYLOCOCCACEAE",
                "relative_to": "PARENT",
                "objectives": [
                    {
                        "property": "ANTIMICROBIAL_ACTIVITY",
                        "desired_trend": "IMPROVE",
                        "priority": 1,
                    }
                ],
            },
        }
        context = validator.analyze_request(request)
        model_result = create_model_client(config).complete_json(
            system_prompt=STAGE2_SYSTEM_PROMPT,
            user_prompt=build_stage2_prompt(
                parent_sequence=request["parent_sequence"],
                modification_type="C_TERMINAL_AMIDATION",
                requested_count=1,
                legal_space=context["applicable_modifications"]["C_TERMINAL_AMIDATION"],
                design_objective=request["design_objective"],
                accepted=[],
                evidence_bundle=RulesOnlyEvidenceProvider().build_bundle({
                    "parent_sequence": request["parent_sequence"],
                    "modification_type": "C_TERMINAL_AMIDATION",
                    "target_family": request["design_objective"]["target_family"],
                    "target_species": None,
                    "assay_context": None,
                    "legal_space": context["applicable_modifications"]["C_TERMINAL_AMIDATION"],
                    "objectives": request["design_objective"]["objectives"],
                    "exclude_evidence_ids": [],
                    "knowledge_version": None,
                }),
            ),
            schema=load_structured_output_schema(
                STAGE2_SCHEMAS["C_TERMINAL_AMIDATION"]
            ),
            schema_name="amp_generation_smoke_test",
        )
        validated = validator.validate_stage2(
            request, "C_TERMINAL_AMIDATION", 1, model_result.payload
        )
        _write_json(
            {
                "valid": validated["valid"],
                "model": config.model,
                "api_mode": config.api_mode,
                "response_id": model_result.response_id,
                "operation": validated["accepted"][0]["operation"],
            }
        )
        return 0
    except (ContractError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        _write_json({"valid": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
