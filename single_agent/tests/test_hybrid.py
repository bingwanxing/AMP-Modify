from __future__ import annotations

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

from single_agent.hybrid import HybridPlanner
from single_agent.planner import HypothesisUpdateKind, PlannerAction, PlannerOutput
from single_agent.policy import PolicyController
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig, PlannerReasoningError
from single_agent.tests.helpers import evaluated_candidate, toy_state, with_budget_exhausted
from single_agent.state import ParentChemicalContext
from single_agent.state import StateStore
from smiles.compiler import CandidateStructureCompiler
from pathlib import Path


class FakeModelClient:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = list(payloads)
        self.calls: list[dict] = []

    def complete_json(self, **kwargs):
        self.calls.append(kwargs)
        if not self.payloads:
            raise AssertionError("fake model received more calls than configured")
        return SimpleNamespace(payload=self.payloads.pop(0))


def reasoner_payload(*, action: str = "DIVERSIFY", budget: int = 5) -> dict:
    return {
        "action": action,
        "diagnosis": "Current activity gains are concentrated in a narrow modification pattern.",
        "reason": "Explore an alternative mechanism while preserving the observed activity signal.",
        "active_hypothesis_id": "H1",
        "new_hypothesis": (
            "Alternative substitutions may preserve activity without further increasing hydrophobicity."
        ),
        "information_need": ["trade-off mechanism for hydrophobicity and hemolysis"],
        "tools_to_call": [
            {
                "name": "generate_candidates",
                "purpose": "Generate alternatives within the current hard constraints.",
                "arguments": {"hypothesis_id": "H1"},
            },
            {
                "name": "check_constraints",
                "purpose": "Validate generated operations against chemical constraints.",
                "arguments": {"hypothesis_id": "H1"},
            },
            {
                "name": "evaluate_candidates",
                "purpose": "Screen chemically valid candidates.",
                "arguments": {"hypothesis_id": "H1"},
            },
        ],
        "hypothesis_update": {
            "kind": "EXPLORE_ALTERNATIVE",
            "hypothesis_id": None,
            "rationale": "The current hypothesis needs an alternative mechanism.",
            "requested_status": None,
        },
        "edit_strategy": {
            "source_candidate_id": None,
            "regions": ["C_TERMINAL_HALF"],
            "edit_types": ["ALL_EXECUTABLE_MODIFICATIONS"],
            "property_direction": {
                "antimicrobial_activity": "improve",
                "hemolysis": "maintain",
            },
            "preserve_patterns": ["charge-related pattern"],
            "avoid_patterns": ["large hydrophobicity increase"],
            "explore": ["alternative residue positions"],
            "exclude_regions": [],
            "protected_positions": [],
        },
        "generation_budget": budget,
    }


class HybridPlannerTests(unittest.TestCase):
    def _planner(self, *payloads: dict) -> tuple[HybridPlanner, FakeModelClient]:
        client = FakeModelClient(list(payloads))
        reasoner = LLMReasoner(client, config=LLMReasonerConfig(max_attempts=2))
        return HybridPlanner(reasoner), client

    def test_policy_exposes_feasible_actions_without_selecting_one(self) -> None:
        policy = PolicyController().evaluate(toy_state())
        self.assertEqual(
            policy.allowed_actions,
            (PlannerAction.GENERATE, PlannerAction.DIVERSIFY),
        )
        self.assertIsNone(policy.terminal_reason)
        self.assertEqual(policy.eligible_hypothesis_ids, ("H1",))

    def test_llm_selects_policy_allowed_diversification_strategy(self) -> None:
        planner, client = self._planner(reasoner_payload())
        decision = planner.plan(toy_state())
        self.assertEqual(decision.action, PlannerAction.DIVERSIFY)
        self.assertEqual(decision.new_hypothesis[:11], "Alternative")
        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.EXPLORE_ALTERNATIVE)
        self.assertEqual(decision.edit_strategy.explore_patterns, ("alternative residue positions",))
        self.assertEqual(len(client.calls), 1)
        prompt = json.loads(client.calls[0]["user_prompt"])
        self.assertEqual(prompt["policy"]["allowed_actions"], ["GENERATE", "DIVERSIFY"])

    def test_hybrid_output_matches_public_json_schema(self) -> None:
        planner, _ = self._planner(reasoner_payload())
        decision = planner.plan(toy_state())
        self.assertEqual(PlannerOutput.from_dict(decision.to_dict()), decision)

    def test_invalid_action_is_corrected_by_a_second_llm_call(self) -> None:
        invalid = reasoner_payload(action="STOP", budget=0)
        planner, client = self._planner(invalid, reasoner_payload())
        decision = planner.plan(toy_state())
        self.assertEqual(decision.action, PlannerAction.DIVERSIFY)
        self.assertEqual(len(client.calls), 2)
        corrected_prompt = json.loads(client.calls[1]["user_prompt"])
        self.assertIn("previous_policy_errors", corrected_prompt)

    def test_open_model_schema_hint_retries_missing_fields_with_feedback(self) -> None:
        invalid = reasoner_payload()
        del invalid["edit_strategy"]["explore"]
        client = FakeModelClient([invalid, reasoner_payload()])
        planner = HybridPlanner(LLMReasoner(client, config=LLMReasonerConfig(schema_hint=True)))

        decision = planner.plan(toy_state())

        self.assertEqual(decision.action, PlannerAction.DIVERSIFY)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("tools_to_call is an array of objects", client.calls[0]["system_prompt"])
        errors = json.loads(client.calls[1]["user_prompt"])["previous_policy_errors"]
        self.assertIn("$.edit_strategy", errors[0])
        self.assertIn("explore", errors[0])

    def test_default_prompt_has_no_open_model_schema_hint(self) -> None:
        planner, client = self._planner(reasoner_payload())
        planner.plan(toy_state())
        self.assertNotIn("Output contract (all fields required", client.calls[0]["system_prompt"])

    def test_open_model_requires_new_hypothesis_after_analysis(self) -> None:
        source = Path(__file__).resolve().parents[1] / "examples" / "case2_r4f4_state.json"
        state = StateStore.load(source)
        state = replace(state, evidence=replace(
            state.evidence, baseline_features={"net_charge": 4},
            knowledge_evidence=(toy_state().evidence.knowledge_evidence[0],),
        ))
        first = reasoner_payload(action="ANALYZE", budget=0)
        first["active_hypothesis_id"] = None
        first["new_hypothesis"] = None
        first["tools_to_call"] = [
            {"name": name, "purpose": f"Run {name}", "arguments": {}}
            for name in ("analyze_sequence", "knowledge_retrieval")
        ]
        first["hypothesis_update"] = {
            "kind": "NONE", "hypothesis_id": None,
            "rationale": "No new hypothesis", "requested_status": None,
        }
        second = json.loads(json.dumps(first))
        second["new_hypothesis"] = "Evidence supports charge-preserving position changes."
        second["hypothesis_update"]["kind"] = "CREATE"
        client = FakeModelClient([first, second])
        planner = HybridPlanner(LLMReasoner(client, config=LLMReasonerConfig(schema_hint=True)))

        decision = planner.plan(state)

        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.CREATE)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("CREATE an evidence-grounded", client.calls[0]["user_prompt"])
        self.assertIn("no eligible hypothesis", client.calls[1]["user_prompt"])

    def test_none_update_discards_inert_requested_status(self) -> None:
        payload = reasoner_payload()
        payload["new_hypothesis"] = None
        payload["hypothesis_update"]["kind"] = "NONE"
        payload["hypothesis_update"]["requested_status"] = "active"
        planner, client = self._planner(payload)

        decision = planner.plan(toy_state())

        self.assertEqual(decision.action, PlannerAction.DIVERSIFY)
        self.assertEqual(decision.hypothesis_update.kind, HypothesisUpdateKind.NONE)
        self.assertIsNone(decision.hypothesis_update.requested_status)
        self.assertEqual(len(client.calls), 1)

    def test_no_silent_rule_fallback_after_repeated_invalid_llm_outputs(self) -> None:
        invalid = reasoner_payload(action="STOP", budget=0)
        planner, client = self._planner(invalid, invalid)
        with self.assertRaises(PlannerReasoningError):
            planner.plan(toy_state())
        self.assertEqual(len(client.calls), 2)

    def test_terminal_policy_stops_without_model_call(self) -> None:
        planner, client = self._planner(reasoner_payload())
        decision = planner.plan(with_budget_exhausted(toy_state()))
        self.assertEqual(decision.action, PlannerAction.STOP)
        self.assertEqual(client.calls, [])

    def test_external_only_parent_disables_all_generated_actions(self) -> None:
        base = toy_state()
        parent = CandidateStructureCompiler().compile_operation(
            base.task.source_sequence,
            {"type": "C_TERMINAL_AMIDATION"},
        )
        state = replace(
            base,
            task=replace(
                base.task,
                parent_chemical_context=ParentChemicalContext(
                    isomeric_smiles=parent.isomeric_smiles,
                    modification_events=(
                        {
                            "normalized_name": "C_TERMINAL_AMIDATION",
                            "macro_category": "TERMINAL_MODIFICATION",
                            "subtype_status": "SELECTED",
                            "position_scope": "C_TERMINUS",
                        },
                    ),
                    reconstruction_operations=None,
                ),
            ),
        )
        policy = PolicyController().evaluate(state)
        self.assertEqual(policy.allowed_actions, (PlannerAction.STOP,))
        self.assertIn("event-backed candidate", policy.terminal_reason)

    def test_refine_requires_qualified_source_candidate(self) -> None:
        state = toy_state().with_candidates(
            [evaluated_candidate(1, objective_delta=0.1, qualified=True)],
            diversity=0.5,
            uncertainty=0.2,
        )
        payload = reasoner_payload(action="REFINE", budget=3)
        payload["new_hypothesis"] = None
        payload["hypothesis_update"] = {
            "kind": "SUPPORT",
            "hypothesis_id": "H1",
            "rationale": "The candidate supports local refinement.",
            "requested_status": "active",
        }
        payload["edit_strategy"]["source_candidate_id"] = "C1"
        payload["edit_strategy"]["explore"] = []
        planner, _ = self._planner(payload)
        decision = planner.plan(state)
        self.assertEqual(decision.action, PlannerAction.REFINE)
        self.assertEqual(decision.edit_strategy.source_candidate_id, "C1")

    def test_refine_error_explains_candidate_at_edit_limit(self) -> None:
        base = toy_state()
        max_edits = base.task.hard_constraints.max_edits
        capped = replace(
            evaluated_candidate(1, objective_delta=0.1, qualified=True),
            id="CAPPED",
            operations=(
                evaluated_candidate(1, objective_delta=0.1, qualified=True).operations
                * max_edits
            ),
        )
        refinable = replace(
            evaluated_candidate(2, objective_delta=0.1, qualified=True),
            id="C2",
        )
        state = base.with_candidates([capped, refinable], diversity=0.5, uncertainty=0.2)

        invalid = reasoner_payload(action="REFINE", budget=3)
        invalid["new_hypothesis"] = None
        invalid["hypothesis_update"] = {
            "kind": "SUPPORT",
            "hypothesis_id": "H1",
            "rationale": "The candidate supports another local refinement.",
            "requested_status": "active",
        }
        invalid["edit_strategy"]["source_candidate_id"] = "CAPPED"
        corrected = json.loads(json.dumps(invalid))
        corrected["edit_strategy"]["source_candidate_id"] = "C2"
        client = FakeModelClient([invalid, corrected])
        planner = HybridPlanner(
            LLMReasoner(client, config=LLMReasonerConfig(max_attempts=2))
        )

        decision = planner.plan(state)

        self.assertEqual(decision.edit_strategy.source_candidate_id, "C2")
        errors = json.loads(client.calls[1]["user_prompt"])["previous_policy_errors"]
        self.assertIn(f"{max_edits}/{max_edits}", errors[0])
        self.assertIn("max_edits reached", errors[0])
        self.assertIn("policy.refinable_candidate_ids", errors[0])

    def test_unresolved_strategy_is_rejected_before_candidate_generation(self) -> None:
        base = toy_state()
        state = replace(
            base,
            task=replace(
                base.task,
                hard_constraints=replace(
                    base.task.hard_constraints,
                    allowed_edit_types=("ALL_SCREENING_MODIFICATIONS",),
                ),
            ),
        )
        invalid = reasoner_payload()
        invalid["edit_strategy"]["edit_types"] = ["UNKNOWN_OR_UNRESOLVED"]
        planner, client = self._planner(invalid, reasoner_payload())
        decision = planner.plan(state)
        self.assertEqual(decision.edit_strategy.edit_types, ("ALL_EXECUTABLE_MODIFICATIONS",))
        self.assertEqual(len(client.calls), 2)
        corrected_prompt = json.loads(client.calls[1]["user_prompt"])
        self.assertIn("cannot produce an executable candidate space", corrected_prompt["previous_policy_errors"][0])


if __name__ == "__main__":
    unittest.main()
