from __future__ import annotations

import unittest
from dataclasses import replace

from generation.combiner import candidate_id
from generation.modification_events import modification_event_from_operation
from single_agent.planner import PlannerAction, RuleBasedPlanner
from single_agent.state import ParentChemicalContext
from single_agent.tests.helpers import toy_state
from single_agent.tools import ToolContext, ToolExecutionError, build_amp_tool_registry
from single_agent.tools.amp import (
    FullModificationScreeningTool,
    MatchedPairKnowledgeTool,
    _screening_candidate,
)
from single_agent.tools.jiayifilter import MODEL_METHOD, PAIR_QUALIFICATION_RULE
from smiles.compiler import CandidateStructureCompiler


SCREENING_METHOD = MODEL_METHOD


class StubScreening:
    def evaluate(self, state, candidates):
        del state
        return [
            {
                "candidate_id": candidate.id,
                "target_score": 0.75,
                "objective_delta": 0.1,
                "secondary_scores": {
                    "pair_improve_probability": 0.7,
                    "pair_neutral_probability": 0.2,
                    "pair_worsen_probability": 0.1,
                },
                "uncertainty": 0.2,
                "qualified": True,
                "effect_direction": "improve",
                "qualification_rule": PAIR_QUALIFICATION_RULE,
                "screening_method": SCREENING_METHOD,
            }
            for candidate in candidates
        ]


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


class NativeAmpToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_amp_tool_registry(
            screening_backend=StubScreening(),
            knowledge_provider=StubEvidenceProvider(),
        )

    def test_analysis_and_knowledge_use_matched_pair_bundles(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        analysis = self.registry.execute("analyze_sequence", ToolContext(state, decision))
        knowledge = self.registry.execute("knowledge_retrieval", ToolContext(state, decision))

        self.assertEqual(analysis.status, "SUCCESS")
        self.assertIn("net_charge_ph7_approx", analysis.payload["descriptors"])
        self.assertEqual(knowledge.payload["knowledge_version"], "test-v1")
        self.assertTrue(knowledge.payload["evidence"])
        self.assertTrue(knowledge.payload["bundles"])

    def test_diversification_excludes_existing_operation_signature(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        generate = self.registry.execute("generate_candidates", ToolContext(state, decision, "H1"))
        candidate = generate.payload["candidates"][0]
        existing = state.with_candidates([type_from_dict(candidate)])
        diversify = replace(
            decision,
            action=PlannerAction.DIVERSIFY,
            generation_budget=1,
        )
        result = self.registry.execute("generate_candidates", ToolContext(existing, diversify, "H1"))
        self.assertNotEqual(result.payload["candidates"][0]["id"], candidate["id"])

    def test_repeated_generation_excludes_existing_operation_signature(self) -> None:
        state = toy_state()
        decision = replace(RuleBasedPlanner().plan(state), generation_budget=1)
        first = self.registry.execute("generate_candidates", ToolContext(state, decision, "H1"))
        candidate = first.payload["candidates"][0]
        existing = state.with_candidates([type_from_dict(candidate)])

        second = self.registry.execute(
            "generate_candidates", ToolContext(existing, decision, "H1")
        )

        self.assertNotEqual(second.payload["candidates"][0]["id"], candidate["id"])

    def test_strategy_compiles_type_and_region_to_candidate_space(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        strategy = replace(
            decision.edit_strategy,
            edit_types=("N_METHYLATION",),
            regions=("C_TERMINAL_HALF",),
            exclude_regions=(),
            protected_positions=(10,),
        )
        restricted = replace(decision, edit_strategy=strategy, generation_budget=4)
        generated = self.registry.execute(
            "generate_candidates", ToolContext(state, restricted, "H1")
        )
        candidates = generated.payload["candidates"]
        self.assertTrue(candidates)
        allocation = generated.query["dynamic_budget_allocation"]
        self.assertIn("N_METHYLATION", allocation["preferred_types"])
        self.assertGreater(len(allocation["available_types"]), 1)
        positioned = [item["operations"][0] for item in candidates if "position" in item["operations"][0]]
        self.assertTrue(positioned)
        self.assertTrue(
            all(
                item["position"] > len(state.task.source_sequence) // 2
                for item in positioned
            )
        )
        self.assertNotIn(10, [item["position"] for item in positioned])

    def test_generation_binds_candidates_to_reconstructible_parent_structure(self) -> None:
        base = toy_state()
        inherited = {"type": "C_TERMINAL_AMIDATION"}
        parent = CandidateStructureCompiler().compile_operation(
            base.task.source_sequence,
            inherited,
        )
        state = replace(
            base,
            task=replace(
                base.task,
                parent_chemical_context=ParentChemicalContext(
                    isomeric_smiles=parent.isomeric_smiles,
                    modification_events=(
                        modification_event_from_operation(inherited),
                    ),
                    reconstruction_operations=(inherited,),
                ),
            ),
        )
        decision = RuleBasedPlanner().plan(state)
        restricted = replace(
            decision,
            edit_strategy=replace(
                decision.edit_strategy,
                edit_types=("LIPIDATION",),
                regions=("N_TERMINUS",),
            ),
            generation_budget=1,
        )
        result = self.registry.execute(
            "generate_candidates",
            ToolContext(state, restricted, "H1"),
        )
        generated = result.payload["candidates"][0]
        operation = generated["operations"][0]
        self.assertEqual(
            generated["id"],
            candidate_id(
                state.task.source_sequence,
                operation,
                parent_structure_key=parent.structure_key,
            ),
        )
        self.assertNotEqual(
            generated["id"],
            candidate_id(state.task.source_sequence, operation),
        )

    def test_evaluation_requires_the_full_screening_contract(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        generated = self.registry.execute("generate_candidates", ToolContext(state, decision, "H1"))
        candidate = type_from_dict(generated.payload["candidates"][0])
        result = self.registry.execute(
            "evaluate_candidates", ToolContext(state, decision, "H1", (candidate,))
        )
        self.assertEqual(result.query["method"], SCREENING_METHOD)
        self.assertEqual(result.payload["evaluations"][0]["screening_method"], SCREENING_METHOD)

    def test_evaluation_ranks_by_continuous_objective_delta(self) -> None:
        class UnsortedScreening(StubScreening):
            def evaluate(self, state, candidates):
                results = super().evaluate(state, candidates)
                for index, item in enumerate(results):
                    item["objective_delta"] = (-0.2, 0.03, 0.01)[index]
                    item["qualified"] = index != 0
                    item["effect_direction"] = "neutral" if index == 0 else "improve"
                    if index == 0:
                        item["secondary_scores"].update(
                            {
                                "pair_improve_probability": 0.2,
                                "pair_neutral_probability": 0.7,
                                "pair_worsen_probability": 0.1,
                            }
                        )
                return results

        state = toy_state()
        decision = replace(RuleBasedPlanner().plan(state), generation_budget=3)
        generated = self.registry.execute(
            "generate_candidates", ToolContext(state, decision, "H1")
        )
        candidates = tuple(type_from_dict(item) for item in generated.payload["candidates"])

        result = FullModificationScreeningTool(UnsortedScreening()).run(
            ToolContext(state, decision, "H1", candidates)
        )

        self.assertEqual(
            [item["objective_delta"] for item in result.payload["evaluations"]],
            [0.03, 0.01, -0.2],
        )
        self.assertEqual(
            [item["rank"] for item in result.payload["evaluations"]],
            [1, 2, 3],
        )

    def test_evaluation_rejects_direction_inconsistent_with_pair_argmax(self) -> None:
        class InconsistentScreening(StubScreening):
            def evaluate(self, state, candidates):
                results = super().evaluate(state, candidates)
                results[0]["effect_direction"] = "neutral"
                return results

        state = toy_state()
        decision = replace(RuleBasedPlanner().plan(state), generation_budget=1)
        generated = self.registry.execute(
            "generate_candidates", ToolContext(state, decision, "H1")
        )
        candidate = type_from_dict(generated.payload["candidates"][0])

        with self.assertRaisesRegex(ToolExecutionError, "full pair-probability argmax"):
            FullModificationScreeningTool(InconsistentScreening()).run(
                ToolContext(state, decision, "H1", (candidate,))
            )

    def test_default_knowledge_tool_reads_the_matched_pair_database(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        restricted = replace(
            decision,
            edit_strategy=replace(decision.edit_strategy, edit_types=("N_METHYLATION",)),
        )
        result = MatchedPairKnowledgeTool().run(ToolContext(state, restricted))
        bundle = result.payload["bundles"]["N_METHYLATION"]
        self.assertIn("knowledge_version", bundle)
        self.assertIn("modification_prior", bundle)

    def test_event_backed_candidate_is_forwarded_to_the_screening_adapter(self) -> None:
        from single_agent.state import Candidate, CandidateStatus, ConstraintCheck, Edit

        state = toy_state()
        candidate = Candidate(
            id="external-peg",
            sequence=state.task.source_sequence,
            parent=state.task.source_sequence,
            edits=(Edit(edit_type="PEGYLATION", position=3),),
            hypothesis_id="H1",
            rationale="External PEG candidate.",
            constraint_check=ConstraintCheck(passed=True),
            tool_predictions={},
            external_evaluation=None,
            objective_delta=None,
            edit_distance=1,
            status=CandidateStatus.GENERATED,
            operations=(),
            event_backed_input={
                "display_sequence": "KWLKKLAGVAKAL-[PEG]",
                "isomeric_smiles": "CC",
                "modification_events": [
                    {"normalized_name": "PEGYLATION", "macro_category": "PENDANT_GROUP"}
                ],
            },
        )
        payload = _screening_candidate(candidate)
        self.assertEqual(payload["candidate_id"], "external-peg")
        self.assertIn("modification_events", payload)
        self.assertNotIn("operations", payload)


def type_from_dict(value: dict):
    from single_agent.state import Candidate

    return Candidate.from_dict(value)


if __name__ == "__main__":
    unittest.main()
