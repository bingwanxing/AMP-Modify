from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from single_agent.executor import AgentExecutor, AgentExecutorError
from single_agent.planner import Planner, PlannerAction, PlannerOutput, RuleBasedPlanner
from single_agent.state import CandidateStatus, DesignState, ExternalEvaluation
from single_agent.tests.helpers import ROOT, toy_state
from single_agent.tools import build_amp_tool_registry
from single_agent.tools.jiayifilter import MODEL_METHOD, PAIR_QUALIFICATION_RULE


SCREENING_METHOD = MODEL_METHOD


class StopPlanner(Planner):
    def __init__(self, decision: PlannerOutput) -> None:
        self.decision = decision

    def plan(self, state: DesignState) -> PlannerOutput:
        del state
        return self.decision


class StubScreening:
    """Deterministic contract double for the full normalized-operation screening boundary."""

    def evaluate(self, state: DesignState, candidates):
        del state
        return [
            {
                "candidate_id": candidate.id,
                "target_score": 0.8,
                "objective_delta": 0.2,
                "secondary_scores": {
                    "pair_improve_probability": 0.2,
                    "pair_neutral_probability": 0.7,
                    "pair_worsen_probability": 0.1,
                    "hemolysis_toxic_probability": 0.2,
                },
                "uncertainty": 0.2,
                "qualified": False,
                "effect_direction": "neutral",
                "qualification_rule": PAIR_QUALIFICATION_RULE,
                "screening_method": SCREENING_METHOD,
            }
            for candidate in candidates
        ]


class AgentExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = AgentExecutor(
            tool_registry=build_amp_tool_registry(
                screening_backend=StubScreening(),
                knowledge_provider=StubEvidenceProvider(),
            )
        )

    def test_analysis_uses_native_tools_and_creates_hypothesis(self) -> None:
        state = DesignState.initial(toy_state().task, max_iterations=3, tool_call_budget=5)
        decision = RuleBasedPlanner().plan(state)
        self.assertEqual(decision.action, PlannerAction.ANALYZE)
        result = self.executor.execute(state, decision)

        self.assertEqual(
            [item.name for item in result.tool_results],
            ["analyze_sequence", "knowledge_retrieval"],
        )
        self.assertEqual(result.state.hypotheses[0].id, "H1")
        self.assertTrue(result.state.evidence.baseline_features)
        self.assertTrue(result.state.evidence.knowledge_evidence)
        self.assertEqual(result.state.search.budget.tool_calls_remaining, 3)
        self.assertEqual(result.state.search.budget.remaining_iterations, 2)

    def test_generation_constraints_and_full_screening_update_state(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        self.assertEqual(decision.action, PlannerAction.GENERATE)
        result = self.executor.execute(state, decision)

        self.assertEqual(
            [item.name for item in result.tool_results],
            ["generate_candidates", "check_constraints", "evaluate_candidates"],
        )
        self.assertGreater(result.state.search.candidate_statistics.num_generated, 0)
        self.assertEqual(
            result.state.search.candidate_statistics.num_valid,
            result.state.search.candidate_statistics.num_generated,
        )
        self.assertTrue(
            all(
                item.tool_predictions["screening"]["screening_method"]
                == SCREENING_METHOD
                for item in result.state.candidates.candidates
            )
        )
        self.assertEqual(result.state.search.budget.tool_calls_remaining, 44)
        self.assertEqual(result.state.search.budget.remaining_iterations, 8)
        self.assertEqual(
            result.state.memory.tool_history[-1].query["method"],
            SCREENING_METHOD,
        )

    def test_refine_extends_the_selected_candidate(self) -> None:
        state = toy_state()
        generated = self.executor.execute(state, RuleBasedPlanner().plan(state)).state
        source = generated.candidates.candidates[0]
        qualified_source = replace(
            source,
            external_evaluation=ExternalEvaluation(
                target_score=0.95,
                secondary_scores={"hemolysis_risk_proxy": 0.2},
                qualified=True,
                uncertainty=0.2,
            ),
            objective_delta=0.2,
            status=CandidateStatus.SELECTED,
        )
        generated = generated.with_candidates(
            [qualified_source, *generated.candidates.candidates[1:]],
            diversity=generated.search.candidate_statistics.diversity,
            uncertainty=generated.search.candidate_statistics.uncertainty,
        )
        decision = RuleBasedPlanner().plan(generated)
        self.assertEqual(decision.action, PlannerAction.REFINE)
        refined = self.executor.execute(generated, decision).state

        self.assertTrue(any(item.edit_distance == 2 for item in refined.candidates.candidates))
        self.assertGreater(refined.search.candidate_statistics.num_generated, generated.search.candidate_statistics.num_generated)

    def test_preflight_budget_has_no_side_effect(self) -> None:
        base = toy_state()
        state = replace(
            base,
            search=replace(
                base.search,
                budget=replace(base.search.budget, tool_calls_remaining=2),
            ),
        )
        with self.assertRaisesRegex(AgentExecutorError, "requires 3 tool calls"):
            self.executor.execute(state, RuleBasedPlanner().plan(state))

    def test_terminal_decision_records_checkpoint(self) -> None:
        state = toy_state()
        decision = terminal_decision(RuleBasedPlanner().plan(state))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            checkpoint = Path(directory) / "state.json"
            run = self.executor.run(
                state,
                StopPlanner(decision),
                max_steps=1,
                checkpoint_path=checkpoint,
            )
            self.assertTrue(checkpoint.is_file())
        self.assertTrue(run.terminal)
        self.assertEqual(run.steps[0].decision.action, PlannerAction.STOP)

    def test_candidate_target_caps_autonomous_generation_batch(self) -> None:
        state = toy_state()

        run = self.executor.run(
            state,
            RuleBasedPlanner(),
            max_steps=2,
            candidate_target=1,
        )

        self.assertTrue(run.terminal)
        self.assertTrue(run.candidate_target_reached)
        self.assertEqual(run.state.search.candidate_statistics.num_generated, 1)
        self.assertEqual(run.steps[-1].decision.generation_budget, 1)


def terminal_decision(decision: PlannerOutput) -> PlannerOutput:
    from single_agent.planner import EditStrategy, HypothesisUpdate, HypothesisUpdateKind

    return PlannerOutput(
        action=PlannerAction.STOP,
        diagnosis="Test stop.",
        reason="Test stop.",
        active_hypothesis_id=decision.active_hypothesis_id,
        new_hypothesis=None,
        information_need=(),
        tools_to_call=(),
        hypothesis_update=HypothesisUpdate(
            kind=HypothesisUpdateKind.NONE,
            hypothesis_id=None,
            rationale="Test stop.",
        ),
        edit_strategy=EditStrategy(edit_types=("ALL_EXECUTABLE_MODIFICATIONS",)),
        generation_budget=0,
        selection_policy=decision.selection_policy,
    )


class StubEvidenceProvider:
    def build_bundle(self, query):
        modification_type = query["modification_type"]
        return {
            "knowledge_version": "test-v1",
            "bundle_hash": f"{modification_type.lower():0<64}"[:64],
            "coverage": {"status": "HIGH_CONFIDENCE_AVAILABLE"},
            "modification_prior": {
                "median_delta_log2_mic": -1.0,
                "pair_effect_count": 2,
                "mean_direction_consistency": 0.8,
            },
            "examples": [],
        }


if __name__ == "__main__":
    unittest.main()
