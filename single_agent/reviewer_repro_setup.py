"""Prepare an isolated reviewer-run state without changing the benchmark inputs."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from single_agent.case_recall import load_manifest
from single_agent.state import ObjectiveDirection, SearchBudget, StateStore


def prepare(case_id: str, source: Path, output: Path, seed: int,
            *, verify_existing: bool = False,
            objective_direction: ObjectiveDirection | None = None) -> dict[str, object]:
    case = next((item for item in load_manifest()["cases"] if item["case_id"] == case_id), None)
    if case is None:
        raise ValueError(f"unknown literature case: {case_id}")
    if output.exists() and not verify_existing:
        raise FileExistsError(f"refusing to overwrite experiment input: {output}")
    state = StateStore.load(source)
    if state.task.source_sequence != case["parent_sequence"]:
        raise ValueError(f"source sequence does not match {case_id} benchmark")
    if state.candidates.candidates or state.search.iteration:
        raise ValueError("experiment must start from an unused initial state")
    direction = objective_direction or (
        ObjectiveDirection.NEUTRAL if case_id == "C7" else ObjectiveDirection.IMPROVE
    )
    objective = replace(state.task.objective, direction=direction)
    state = replace(state, task=replace(state.task, objective=objective),
                    search=replace(state.search, budget=SearchBudget(
                        max_iterations=50, remaining_iterations=50, tool_calls_remaining=150)))
    info = {"case_id": case_id, "seed": seed, "initial_state": str(output),
            "initial_state_fingerprint": state.fingerprint(),
            "objective_direction": objective.direction.value,
            "max_iterations": 50, "tool_call_budget": 150,
            "candidate_target": 100, "source_state": str(source),
            "planner_model": os.environ.get("AMP_PLANNER_MODEL", "gpt-5.6-sol"),
            "generation_model": os.environ.get("AMP_GENERATION_MODEL", "gpt-5.6-sol"),
            "temperature": 1.0, "top_p": 1.0}
    if verify_existing:
        config_path = output.with_name("run-config.json")
        if not output.is_file() or not config_path.is_file():
            raise FileNotFoundError("existing run requires both initial-state.json and run-config.json")
        if StateStore.load(output).fingerprint() != state.fingerprint():
            raise ValueError(f"existing initial state differs from expected {case_id} seed {seed}")
        if json.loads(config_path.read_text(encoding="utf-8")) != info:
            raise ValueError(f"existing run configuration differs from expected {case_id} seed {seed}")
    else:
        StateStore.save(output, state)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--objective-direction", type=ObjectiveDirection,
                        choices=list(ObjectiveDirection))
    args = parser.parse_args()
    print(json.dumps(prepare(args.case, args.source, args.output, args.seed,
                             verify_existing=args.verify_existing,
                             objective_direction=args.objective_direction), indent=2))


if __name__ == "__main__":
    main()
