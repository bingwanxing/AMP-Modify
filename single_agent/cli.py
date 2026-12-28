"""Command-line access to single-agent state validation and planning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from single_agent.executor import AgentExecutor, AgentExecutorError
from single_agent.hybrid import HybridPlanner
from single_agent.planner import PlannerConfig
from single_agent.policy import PolicyController
from single_agent.reasoner import PlannerReasoningError
from single_agent.state import StateStore, StateValidationError
from single_agent.tools.jiayifilter import (
    MODEL_METHOD,
    JiayiFilterConfig,
    JiayiFilterError,
    requalify_stored_state,
)


def _add_planner_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--diversity-threshold", type=float, default=0.30)
    command.add_argument("--max-uncertainty", type=float, default=0.50)
    command.add_argument("--stagnation-limit", type=int, default=2)
    command.add_argument("--generate-budget", type=int, default=20)
    command.add_argument("--refine-budget", type=int, default=10)
    command.add_argument("--diversify-budget", type=int, default=15)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m single_agent.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-state", help="validate a complete state JSON")
    validate.add_argument("state", type=Path)
    requalify = subparsers.add_parser(
        "requalify-state",
        help="reapply Jiayifilter pair-argmax qualification to stored evaluations",
    )
    requalify.add_argument("state", type=Path)
    requalify.add_argument("--output", required=True, type=Path)
    subparsers.add_parser(
        "validate-screening-assets",
        help="validate the pinned Jiayifilter Ours-v8 weights and encoder directories",
    )

    for name, help_text in (
        ("plan", "call the LLM reasoner and emit the next fixed-schema planner decision"),
        ("policy", "show deterministic feasible actions and hard planner bounds"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("state", type=Path)
        command.add_argument("--output", type=Path)
        _add_planner_options(command)

    run = subparsers.add_parser(
        "run",
        help="plan and execute a bounded single-agent AMP design loop",
    )
    run.add_argument("state", type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--max-steps", type=int)
    run.add_argument(
        "--candidate-target",
        type=int,
        help="stop at this exact number of unique generated candidates",
    )
    _add_planner_options(run)
    return parser


def _write_json(value: object, output: Path | None) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output is None:
        sys.stdout.write(encoded)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate-screening-assets":
            config = JiayiFilterConfig.from_environment()
            config.validate()
            _write_json(
                {
                    "status": "READY",
                    "method": MODEL_METHOD,
                    "checkpoint_paths": [str(path) for path in config.checkpoint_paths],
                    "esm_model_path": str(config.esm_model_path),
                    "peptideclm_model_path": str(config.peptideclm_model_path),
                },
                None,
            )
            return 0

        state = StateStore.load(args.state)
        if args.command == "validate-state":
            _write_json(
                {
                    "status": "VALID",
                    "schema_version": state.schema_version,
                    "state_fingerprint": state.fingerprint(),
                },
                None,
            )
            return 0

        if args.command == "requalify-state":
            updated, summary = requalify_stored_state(state)
            StateStore.save(args.output, updated)
            _write_json(
                {
                    "status": "REQUALIFIED",
                    "state_fingerprint": updated.fingerprint(),
                    "output": str(args.output),
                    **summary,
                },
                None,
            )
            return 0

        config = PlannerConfig(
            diversity_threshold=args.diversity_threshold,
            max_uncertainty=args.max_uncertainty,
            stagnation_limit=args.stagnation_limit,
            generate_budget=args.generate_budget,
            refine_budget=args.refine_budget,
            diversify_budget=args.diversify_budget,
        )
        if args.command == "policy":
            _write_json(PolicyController(config).evaluate(state).to_dict(), args.output)
            return 0

        if args.command == "run":
            result = AgentExecutor().run(
                state,
                HybridPlanner.from_env(policy_config=config),
                max_steps=args.max_steps,
                candidate_target=args.candidate_target,
                checkpoint_path=args.output,
            )
            status = (
                "CANDIDATE_TARGET_REACHED"
                if result.candidate_target_reached
                else "STOPPED"
                if result.terminal
                else "STEP_LIMIT_REACHED"
            )
            _write_json(
                {
                    "status": status,
                    "step_count": len(result.steps),
                    "candidate_count": (
                        result.state.search.candidate_statistics.num_generated
                    ),
                    "candidate_target": args.candidate_target,
                    "state_fingerprint": result.state.fingerprint(),
                    "output": str(args.output),
                },
                None,
            )
            return 0

        decision = HybridPlanner.from_env(policy_config=config).plan(state)
        _write_json(decision.to_dict(), args.output)
        return 0
    except (
        AgentExecutorError,
        OSError,
        json.JSONDecodeError,
        StateValidationError,
        PlannerReasoningError,
        JiayiFilterError,
        ValueError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
