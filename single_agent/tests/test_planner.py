from __future__ import annotations

import unittest
from dataclasses import replace

from single_agent.planner import (
    HypothesisUpdateKind,
    PlannerAction,
    PlannerOutput,
    RuleBasedPlanner,
)
from single_agent.state import DesignState, EvidenceState, ProgressState
from single_agent.tests.helpers import (
    evaluated_candidate,
    toy_state,
    with_budget_exhausted,
)


class RuleBasedPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = RuleBasedPlanner()

    def test_analyze_when_evidence_is_empty(self) -> None:
        base = toy_state()
        state = DesignState.initial(base.task)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.ANALYZE)
        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.CREATE)
        self.assertGreaterEqual(len(decision.tools_to_call), 2)

    def test_generate_when_hypothesis_exists_but_no_candidate_qualifies(self) -> None:
        decision = self.planner.plan(toy_state())
        self.assertEqual(decision.action, PlannerAction.GENERATE)
        self.assertEqual(decision.active_hypothesis_id, "H1")
        self.assertGreater(decision.generation_budget, 0)

    def test_reanalyze_when_observation_conflicts_with_hypothesis(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=-0.1, qualified=False)
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.2)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.REANALYZE)
        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.REVISE)

    def test_negative_delta_does_not_define_effect_direction(self) -> None:
        candidate = evaluated_candidate(
            1,
            objective_delta=-0.1,
            qualified=False,
            effect_direction="neutral",
        )
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.2)

        decision = self.planner.plan(state)

        self.assertEqual(decision.action, PlannerAction.GENERATE)

    def test_reanalyze_after_stagnation_without_qualified_candidates(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=0.0, qualified=False)
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.2)
        state = replace(
            state,
            search=replace(state.search, progress=ProgressState(0.0, 2)),
        )
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.REANALYZE)

    def test_refine_best_qualified_candidate(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=0.1, qualified=True)
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.2)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.REFINE)
        self.assertEqual(decision.edit_strategy.source_candidate_id, "C1")

    def test_diversify_when_qualified_pool_is_narrow(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=0.2, qualified=True)
        state = toy_state().with_candidates([candidate], diversity=0.1, uncertainty=0.2)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.DIVERSIFY)
        self.assertEqual(
            decision.hypothesis_update.kind,
            HypothesisUpdateKind.EXPLORE_ALTERNATIVE,
        )

    def test_verify_promising_high_uncertainty_candidate(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=0.2, qualified=True)
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.8)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.VERIFY)

    def test_stop_when_all_acceptance_criteria_pass(self) -> None:
        candidates = [
            evaluated_candidate(index, objective_delta=0.2 - index * 0.005, qualified=True)
            for index in range(1, 6)
        ]
        state = toy_state().with_candidates(candidates, diversity=0.5, uncertainty=0.2)
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.STOP)
        self.assertTrue(all(decision.selection_policy.criteria.values()))

    def test_low_objective_delta_does_not_block_pair_qualified_pool(self) -> None:
        candidates = [
            evaluated_candidate(index, objective_delta=0.001, qualified=True)
            for index in range(1, 6)
        ]
        state = toy_state().with_candidates(candidates, diversity=0.5, uncertainty=0.2)

        decision = self.planner.plan(state)

        self.assertEqual(decision.action, PlannerAction.STOP)
        self.assertNotIn("quality_threshold", decision.selection_policy.to_dict())
        self.assertNotIn("quality_sufficient", decision.selection_policy.criteria)

    def test_stop_reports_exhausted_budget(self) -> None:
        decision = self.planner.plan(with_budget_exhausted(toy_state()))
        self.assertEqual(decision.action, PlannerAction.STOP)
        self.assertIn("exhausted", decision.reason)

    def test_output_round_trip_preserves_fixed_contract(self) -> None:
        decision = self.planner.plan(toy_state())
        self.assertEqual(PlannerOutput.from_dict(decision.to_dict()), decision)

    def test_missing_active_hypothesis_requests_creation(self) -> None:
        state = toy_state().with_hypotheses(())
        decision = self.planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.ANALYZE)
        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.CREATE)


if __name__ == "__main__":
    unittest.main()
