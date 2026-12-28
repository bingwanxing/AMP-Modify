"""Exercise both real encoders and all five Ours-v8 folds without an LLM call."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path

from single_agent.state import Candidate, CandidateStatus, ConstraintCheck, Edit, StateStore
from single_agent.tools.jiayifilter import JiayiFilterConfig, JiayiFilterScreeningBackend


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-planner", action="store_true", help="make one bounded live planner call and evaluate one generated candidate")
    parser.add_argument("--state", type=Path, default=ROOT / "single_agent/examples/toy_state.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/runtime_validation/screening-smoke.json")
    args = parser.parse_args()
    state = StateStore.load(args.state)
    if args.with_planner:
        return _agent_smoke(state, args.output)
    operation = {"type": "C_TERMINAL_AMIDATION"}
    candidate = Candidate(
        id="runtime-smoke-amidation", sequence=state.task.source_sequence,
        parent=state.task.source_sequence,
        edits=(Edit(edit_type=operation["type"], parameters=operation),),
        hypothesis_id=state.hypotheses[0].id if state.hypotheses else "runtime-smoke",
        rationale="Runtime verification using a single terminal modification.",
        constraint_check=ConstraintCheck(passed=True), tool_predictions={},
        external_evaluation=None, objective_delta=None, edit_distance=1,
        status=CandidateStatus.GENERATED, operations=(operation,),
    )
    config = JiayiFilterConfig.from_environment()
    predictions = JiayiFilterScreeningBackend(config).evaluate(state, [candidate])
    if len(predictions) != 1:
        raise RuntimeError("Expected one real screening prediction")
    # JSON forbids NaN/Infinity in an accepted smoke artifact.
    result = {
        "status": "PASSED", "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "state": str(args.state),
        "esm_model_path": str(config.esm_model_path),
        "peptideclm_model_path": str(config.peptideclm_model_path),
        "checkpoint_paths": [str(path) for path in config.checkpoint_paths],
        "predictions": predictions,
    }
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(json.dumps({"status": "PASSED", "output": str(args.output), "candidate_count": 1}))
    return 0


def _agent_smoke(state, output: Path) -> int:
    from single_agent.executor import AgentExecutor
    from single_agent.hybrid import HybridPlanner
    from single_agent.planner import PlannerConfig
    from single_agent.policy import PolicyController
    from single_agent.reasoner import LLMReasoner, LLMReasonerConfig

    state = replace(state, task=replace(
        state.task,
        hard_constraints=replace(state.task.hard_constraints,
                                 allowed_edit_types=("C_TERMINAL_AMIDATION",), max_edits=1),
        generation_requirement=replace(state.task.generation_requirement,
                                       desired_candidates=1, min_candidates=1),
    ))
    planner = HybridPlanner(
        LLMReasoner.from_env(config=LLMReasonerConfig(max_attempts=1)),
        policy_controller=PolicyController(PlannerConfig(generate_budget=1, refine_budget=1, diversify_budget=1)),
    )
    checkpoint = output.with_name("agent-smoke-state.json")
    result = AgentExecutor().run(state, planner, max_steps=1,
                                 candidate_target=1, checkpoint_path=checkpoint)
    candidates = result.state.candidates.candidates
    if len(candidates) != 1 or candidates[0].external_evaluation is None:
        raise RuntimeError("Live Agent smoke did not produce one evaluated candidate")
    report = {
        "status": "PASSED", "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "candidate_count": len(candidates),
        "step_count": len(result.steps), "state": str(checkpoint),
        "method": "one live planner decision, native generation and real Ours-v8 screening",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
