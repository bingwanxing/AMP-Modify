from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from single_agent.ablation_benchmark import (
    METHODS,
    NoEvaluatorPolicyController,
    NoEvaluatorScreeningTool,
    _protocol,
)
from single_agent.model_client import PlannerModelConfig
from single_agent.planner import PlannerAction, RuleBasedPlanner
from single_agent.proposal_benchmark import _candidate_from_operations
from single_agent.proposal_metrics import _load_method_records
from single_agent.tests.helpers import toy_state
from single_agent.tools import ToolContext


class AblationBenchmarkTests(unittest.TestCase):
    def test_protocol_uses_main_eight_cases_and_three_arms(self) -> None:
        protocol = _protocol(PlannerModelConfig(model="test-model"))

        self.assertEqual(protocol["cases"], ["C2", "C3", "C4", "C5", "C6", "C8", "C9", "C10"])
        self.assertEqual(protocol["methods"], list(METHODS))
        self.assertEqual(protocol["proposal_slots_per_case_method"], 100)

    def test_no_evaluator_tool_returns_no_candidate_feedback(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        candidate = _candidate_from_operations(
            state,
            [{"type": "C_TERMINAL_AMIDATION"}],
            hypothesis_id="H1",
        )

        result = NoEvaluatorScreeningTool().run(
            ToolContext(state, decision, "H1", (candidate,))
        )

        self.assertEqual(result.status, "SUPPRESSED_FOR_ABLATION")
        self.assertEqual(result.payload["evaluations"], [])
        self.assertTrue(result.payload["feedback_suppressed"])

    def test_no_evaluator_policy_hides_verify_and_refine(self) -> None:
        state = toy_state()
        candidate = _candidate_from_operations(
            state,
            [{"type": "C_TERMINAL_AMIDATION"}],
            hypothesis_id="H1",
        )
        state = state.with_candidates((candidate,), diversity=0.0, uncertainty=1.0)

        policy = NoEvaluatorPolicyController().evaluate(state)

        self.assertNotIn(PlannerAction.VERIFY, policy.allowed_actions)
        self.assertNotIn(PlannerAction.REFINE, policy.allowed_actions)
        self.assertEqual(policy.refinable_candidate_ids, ())

    def test_no_evaluator_policy_ignores_scoreless_stagnation(self) -> None:
        state = toy_state()
        state = replace(
            state,
            search=replace(
                state.search,
                progress=replace(state.search.progress, stagnation_rounds=10),
            ),
        )

        policy = NoEvaluatorPolicyController().evaluate(state)

        self.assertNotIn(PlannerAction.REANALYZE, policy.allowed_actions)
        self.assertTrue(
            set(policy.allowed_actions)
            <= {PlannerAction.GENERATE, PlannerAction.DIVERSIFY}
        )

    def test_metrics_loader_accepts_named_ablation_method(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "cases" / "C2" / "no_llm"
            directory.mkdir(parents=True)
            proposals = [
                {
                    "proposal_index": index,
                    "status": "NO_CANDIDATE",
                    "candidate_id": None,
                    "normalized_operations": None,
                }
                for index in range(1, 101)
            ]
            (directory / "result.json").write_text(
                json.dumps(
                    {
                        "status": "COMPLETED",
                        "proposals": proposals,
                        "resource_usage": {},
                    }
                ),
                encoding="utf-8",
            )
            (directory / "evaluations.json").write_text(
                '{"evaluations": {}}', encoding="utf-8"
            )

            slots, candidates, usage = _load_method_records(
                Path(temporary), "C2", "no_llm"
            )

        self.assertEqual(len(slots), 100)
        self.assertEqual(candidates, [])
        self.assertEqual(usage, {})


if __name__ == "__main__":
    unittest.main()
