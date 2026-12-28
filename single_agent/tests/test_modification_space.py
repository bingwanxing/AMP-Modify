from __future__ import annotations

import unittest
from dataclasses import replace

from single_agent.modification_space import (
    ALL_SCREENING_MODIFICATIONS,
    compile_generation_constraints,
    enumerate_operations,
    expand_modification_terms,
    macro_categories,
    operation_types,
    screening_types,
)
from single_agent.state import ObjectiveDirection
from generation.validator import GenerationRuleValidator
from single_agent.planner import RuleBasedPlanner
from single_agent.tests.helpers import toy_state


class ModificationSpaceTests(unittest.TestCase):
    def test_catalog_uses_all_shared_executable_operation_types(self) -> None:
        expected = {
            "C_TERMINAL_AMIDATION",
            "N_TERMINAL_ACETYLATION",
            "D_AMINO_ACID_SUBSTITUTION",
            "LIPIDATION",
            "DISULFIDE_BOND",
            "HEAD_TO_TAIL_CYCLIZATION",
            "LACTAM_BRIDGE",
            "N_METHYLATION",
            "ORNITHINE",
            "D_ORNITHINE",
            "DIAMINOBUTYRIC_ACID",
            "D_DIAMINOBUTYRIC_ACID",
            "DIAMINOPROPIONIC_ACID",
            "NORLEUCINE",
            "HYDROCARBON_STAPLE",
            "NONCANONICAL_RESIDUE_SUBSTITUTION",
            "PEGYLATION",
            "GLYCOSYLATION",
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
            "BRANCHED_LIPIDATION",
        }
        self.assertEqual(set(operation_types()), expected)
        self.assertEqual(
            set(expand_modification_terms(("PENDANT_GROUP",))),
            {"LIPIDATION", "PEGYLATION", "GLYCOSYLATION", "BRANCHED_LIPIDATION"},
        )
        self.assertEqual(
            expand_modification_terms(("D_AMINO_ACID",)),
            ("D_AMINO_ACID_SUBSTITUTION",),
        )
        self.assertIn("TOPOLOGY", macro_categories())
        self.assertIn("COMBINED_MODIFICATION", macro_categories())

    def test_screening_catalog_includes_new_selected_and_custom_types(self) -> None:
        expected = {"PEGYLATION", "GLYCOSYLATION", "X_RESIDUE_PLACEHOLDER", "HYDROCARBON_STAPLE"}
        self.assertEqual(len(screening_types()), 19)
        self.assertTrue(expected.issubset(screening_types()))
        self.assertEqual(expand_modification_terms(("X_RESIDUE_PLACEHOLDER",)), ("NONCANONICAL_RESIDUE_SUBSTITUTION",))
        self.assertEqual(
            set(expand_modification_terms((ALL_SCREENING_MODIFICATIONS,))),
            set(operation_types()),
        )

    def test_strategy_constraints_change_the_enumerated_space(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)
        constrained = replace(
            decision.edit_strategy,
            edit_types=("N_METHYLATION",),
            regions=("C_TERMINAL_HALF",),
            exclude_regions=(),
            protected_positions=(10,),
        )
        constraints = compile_generation_constraints(state, constrained)
        operations = enumerate_operations(constraints)
        self.assertTrue(operations)
        self.assertTrue(all(item["type"] == "N_METHYLATION" for item in operations))
        self.assertTrue(
            all(item["position"] > len(state.task.source_sequence) // 2 for item in operations)
        )
        self.assertNotIn(10, [item["position"] for item in operations])

    def test_worsen_objective_compiles_and_validates_for_generation(self) -> None:
        state = toy_state()
        state = replace(state, task=replace(
            state.task,
            objective=replace(state.task.objective, direction=ObjectiveDirection.WORSEN),
        ))
        decision = RuleBasedPlanner().plan(state)
        constraints = compile_generation_constraints(state, decision.edit_strategy)
        request = constraints.request
        self.assertEqual(request["design_objective"]["objectives"][0]["desired_trend"], "WORSEN")
        self.assertTrue(enumerate_operations(constraints))
        validated = GenerationRuleValidator().analyze_request(dict(request))
        self.assertEqual(
            validated["normalized_request"]["design_objective"]["objectives"][0]["desired_trend"],
            "WORSEN",
        )

    def test_neutral_objective_compiles_to_preserve_or_improve(self) -> None:
        state = toy_state()
        state = replace(state, task=replace(
            state.task,
            objective=replace(state.task.objective, direction=ObjectiveDirection.NEUTRAL),
        ))
        decision = RuleBasedPlanner().plan(state)
        constraints = compile_generation_constraints(state, decision.edit_strategy)
        self.assertEqual(constraints.request["design_objective"]["objectives"][0]["desired_trend"],
                         "PRESERVE_OR_IMPROVE")
        self.assertTrue(enumerate_operations(constraints))
        GenerationRuleValidator().analyze_request(dict(constraints.request))


if __name__ == "__main__":
    unittest.main()
