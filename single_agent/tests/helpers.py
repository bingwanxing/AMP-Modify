from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from single_agent.state import (
    Candidate,
    CandidateStatus,
    ConstraintCheck,
    DesignState,
    Edit,
    ExternalEvaluation,
    StateStore,
)


ROOT = Path(__file__).resolve().parents[2]
TOY_STATE = ROOT / "single_agent" / "examples" / "toy_state.json"


def toy_state() -> DesignState:
    return StateStore.load(TOY_STATE)


def evaluated_candidate(
    index: int,
    *,
    objective_delta: float,
    qualified: bool,
    hypothesis_id: str = "H1",
    effect_direction: str | None = None,
) -> Candidate:
    if effect_direction is None:
        effect_direction = (
            "improve" if qualified else "worsen" if objective_delta < 0 else "neutral"
        )
    probabilities = {
        "improve": (0.7, 0.2, 0.1),
        "neutral": (0.2, 0.7, 0.1),
        "worsen": (0.2, 0.1, 0.7),
    }[effect_direction]
    return Candidate(
        id=f"C{index}",
        sequence="KWLKKLAGVAKAL",
        parent="KWLKKLAGVAKAL",
        edits=(
            Edit(
                edit_type="C_TERMINAL_AMIDATION",
                position=13,
                parameters={"type": "C_TERMINAL_AMIDATION"},
            ),
        ),
        hypothesis_id=hypothesis_id,
        rationale="Test the active physicochemical hypothesis.",
        constraint_check=ConstraintCheck(passed=True),
        tool_predictions={
            "target": 0.61 + objective_delta,
            "screening": {
                "qualified": qualified,
                "effect_direction": effect_direction,
                "qualification_rule": "JIAYIFILTER_PAIR_ARGMAX_DIRECTION",
            },
        },
        external_evaluation=ExternalEvaluation(
            target_score=0.61 + objective_delta,
            secondary_scores={
                "pair_improve_probability": probabilities[0],
                "pair_neutral_probability": probabilities[1],
                "pair_worsen_probability": probabilities[2],
                "hemolysis": 0.2,
            },
            qualified=qualified,
            uncertainty=0.2,
        ),
        objective_delta=objective_delta,
        edit_distance=1,
        status=CandidateStatus.EVALUATED,
        operations=({"type": "C_TERMINAL_AMIDATION"},),
    )


def with_budget_exhausted(state: DesignState) -> DesignState:
    return replace(
        state,
        search=replace(
            state.search,
            budget=replace(state.search.budget, remaining_iterations=0),
        ),
    )
