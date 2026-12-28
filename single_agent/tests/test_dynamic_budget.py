from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import unittest

from generation.modification_events import MODIFICATION_METADATA
from single_agent.dynamic_budget import (
    DynamicBudgetAllocator,
    PHASE_COVERAGE,
    PHASE_CALIBRATION,
    PHASE_OPTIMIZATION,
)
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import PlannerAction, RuleBasedPlanner
from single_agent.policy import PolicyController
from single_agent.tests.helpers import evaluated_candidate, toy_state
from single_agent.tools import ToolContext
from single_agent.tools.amp import CandidateGenerationTool


class DynamicBudgetTests(unittest.TestCase):
    def _coverage_operations(self, base):
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        by_type = {}
        for operation in enumerate_operations(constraints):
            by_type.setdefault(operation["type"], operation)
        selected = []
        selected_macros = set()
        for operation_type in by_type:
            macro = MODIFICATION_METADATA[operation_type]["macro_category"]
            if macro not in selected_macros:
                selected.append(operation_type)
                selected_macros.add(macro)
            if len(selected_macros) == 4:
                break
        for operation_type in by_type:
            if operation_type not in selected:
                selected.append(operation_type)
            if len(selected) == 6:
                break
        return tuple(by_type[item] for item in selected)

    def test_coverage_phase_fills_type_and_macro_gaps_first(self) -> None:
        allocation = DynamicBudgetAllocator().allocate(toy_state(), requested_slots=20)

        self.assertEqual(allocation.phase, PHASE_COVERAGE)
        self.assertEqual(allocation.consumed_slots, 0)
        selected = [item for item, quota in allocation.type_quotas.items() if quota]
        macros = {MODIFICATION_METADATA[item]["macro_category"] for item in selected}
        self.assertGreaterEqual(len(selected), min(6, len(allocation.available_types)))
        self.assertGreaterEqual(len(macros), min(4, len(allocation.available_macros)))

    def test_type_at_share_cap_receives_no_new_quota_during_coverage(self) -> None:
        base = toy_state()
        candidates = [
            replace(evaluated_candidate(index, objective_delta=0.1, qualified=True), id=f"C{index}")
            for index in range(1, 51)
        ]
        state = base.with_candidates(candidates, diversity=0.4, uncertainty=0.2)

        allocation = DynamicBudgetAllocator().allocate(state, requested_slots=20)

        self.assertEqual(allocation.phase, PHASE_COVERAGE)
        self.assertEqual(allocation.type_quotas["C_TERMINAL_AMIDATION"], 0)
        self.assertNotIn("user_type_constraint", allocation.exceptions)

    def test_stable_evaluated_types_enter_optimization_phase(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        by_type = {}
        for operation in enumerate_operations(constraints):
            by_type.setdefault(operation["type"], operation)
        selected = []
        selected_macros = set()
        for operation_type in by_type:
            macro = MODIFICATION_METADATA[operation_type]["macro_category"]
            if macro not in selected_macros:
                selected.append(operation_type)
                selected_macros.add(macro)
            if len(selected_macros) == 4:
                break
        for operation_type in by_type:
            if operation_type not in selected:
                selected.append(operation_type)
            if len(selected) == 6:
                break
        self.assertEqual(len(selected), 6)
        candidates = []
        index = 1
        for operation_type in selected:
            operation = by_type[operation_type]
            for _ in range(3):
                candidate = evaluated_candidate(index, objective_delta=0.1, qualified=True)
                candidates.append(
                    replace(
                        candidate,
                        id=f"{operation_type}_{index}",
                        operations=(operation,),
                    )
                )
                index += 1
        state = base.with_candidates(candidates, diversity=0.5, uncertainty=0.2)

        allocation = DynamicBudgetAllocator().allocate(state, requested_slots=20)

        self.assertEqual(allocation.phase, PHASE_OPTIMIZATION)
        self.assertTrue(
            any(
                allocation.type_sample_counts[item] >= 3
                for item in allocation.available_types
            )
        )

    def test_policy_stops_when_the_global_slot_budget_is_exhausted(self) -> None:
        base = toy_state()
        candidates = [
            replace(evaluated_candidate(index, objective_delta=0.1, qualified=True), id=f"C{index}")
            for index in range(1, 101)
        ]
        state = base.with_candidates(candidates, diversity=0.4, uncertainty=0.2)

        policy = PolicyController().evaluate(state)

        self.assertEqual(policy.allowed_actions[0].value, "STOP")
        self.assertIn("slot budget", policy.terminal_reason)

    def test_generation_tool_reports_and_honors_type_quotas(self) -> None:
        state = toy_state()
        decision = RuleBasedPlanner().plan(state)

        result = CandidateGenerationTool().run(ToolContext(state, decision, "H1"))

        allocation = result.query["dynamic_budget_allocation"]
        delivered = Counter(
            item["operations"][0]["type"] for item in result.payload["candidates"]
        )
        self.assertEqual(allocation["phase"], PHASE_COVERAGE)
        self.assertEqual(dict(delivered), {
            item: count
            for item, count in result.query["type_quota_delivery"].items()
            if count
        })
        self.assertTrue(
            all(delivered[item] <= allocation["type_quotas"][item] for item in delivered)
        )


    def test_refine_excludes_capped_sources_and_preserves_slot_audit(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        operations = enumerate_operations(constraints)
        capped = replace(
            evaluated_candidate(1, objective_delta=0.1, qualified=True),
            id="CAPPED",
            operations=tuple(operations[: base.task.hard_constraints.max_edits]),
        )
        refinable = replace(
            evaluated_candidate(2, objective_delta=0.1, qualified=True),
            id="REFINABLE",
            operations=(operations[2],),
        )
        state = base.with_candidates([capped, refinable], diversity=0.4, uncertainty=0.2)

        policy = PolicyController().evaluate(state)
        self.assertNotIn(capped.id, policy.refinable_candidate_ids)
        self.assertIn(refinable.id, policy.refinable_candidate_ids)

        decision = RuleBasedPlanner().plan(state)
        blocked_refine = replace(
            decision,
            action=PlannerAction.REFINE,
            generation_budget=3,
            edit_strategy=replace(decision.edit_strategy, source_candidate_id=capped.id),
        )
        result = CandidateGenerationTool().run(ToolContext(state, blocked_refine, "H1"))

        self.assertEqual(result.status, "NO_CAPACITY")
        self.assertEqual(result.query["generation_budget"], 3)
        self.assertEqual(result.query["dynamic_budget_allocation"]["requested_slots"], 3)

    def test_type_preference_cannot_narrow_quota_space_or_break_cap(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        d_amino_operation = next(
            item for item in enumerate_operations(constraints) if item["type"] == "D_AMINO_ACID_SUBSTITUTION"
        )
        candidates = [
            replace(
                evaluated_candidate(index, objective_delta=0.1, qualified=True),
                id=f"D_AA_{index}",
                operations=(d_amino_operation,),
            )
            for index in range(1, 51)
        ]
        state = base.with_candidates(candidates, diversity=0.4, uncertainty=0.2)
        strategy = SimpleNamespace(
            edit_types=("D_AMINO_ACID_SUBSTITUTION",),
            regions=(),
            exclude_regions=(),
            protected_positions=(),
        )

        allocation = DynamicBudgetAllocator().allocate(state, requested_slots=20, strategy=strategy)

        self.assertGreater(len(allocation.available_types), 1)
        self.assertNotIn("other_types_exhausted", allocation.exceptions)
        self.assertEqual(allocation.type_quotas["D_AMINO_ACID_SUBSTITUTION"], 0)

        decision = RuleBasedPlanner().plan(base)
        narrowed_decision = replace(
            decision,
            edit_strategy=replace(decision.edit_strategy, edit_types=("D_AMINO_ACID_SUBSTITUTION",)),
        )
        result = CandidateGenerationTool().run(ToolContext(base, narrowed_decision, "H1"))
        delivered_types = {item["operations"][0]["type"] for item in result.payload["candidates"]}
        self.assertGreater(len(result.query["dynamic_budget_allocation"]["available_types"]), 1)
        self.assertGreater(len(delivered_types), 1)


    def test_one_comparable_type_remains_in_calibration(self) -> None:
        base = toy_state()
        operations = self._coverage_operations(base)
        candidates = []
        index = 1
        for operation_index, operation in enumerate(operations):
            copies = 3 if operation_index == 0 else 1
            for _ in range(copies):
                candidate = evaluated_candidate(index, objective_delta=0.1, qualified=True)
                candidates.append(
                    replace(
                        candidate,
                        id=f"{operation['type']}_{index}",
                        operations=(operation,),
                    )
                )
                index += 1
        state = base.with_candidates(candidates, diversity=0.5, uncertainty=0.2)
        allocation = DynamicBudgetAllocator().allocate(state, requested_slots=20)

        self.assertEqual(allocation.phase, PHASE_CALIBRATION)
        self.assertEqual(allocation.type_sample_counts[operations[0]["type"]], 3)
        self.assertEqual(allocation.type_sample_counts[operations[1]["type"]], 1)

    def test_unmatched_combination_does_not_become_type_evidence(self) -> None:
        operations = self._coverage_operations(toy_state())
        singles = [
            replace(
                evaluated_candidate(index, objective_delta=0.1, qualified=True),
                id=f"SINGLE_{index}",
                operations=(operation,),
                edit_distance=1,
            )
            for index, operation in enumerate(operations[:3], start=1)
        ]
        raw_combination = replace(
            evaluated_candidate(4, objective_delta=0.4, qualified=True),
            id="RAW_COMBINATION",
            operations=tuple(operations[:3]),
            edit_distance=3,
        )
        samples, _, combination_samples, _ = DynamicBudgetAllocator()._evidence_scores(
            [*singles, raw_combination],
            tuple(operation["type"] for operation in operations),
        )

        for operation in operations[:3]:
            self.assertEqual(samples[operation["type"]], 1)
            self.assertEqual(combination_samples[operation["type"]], 1)

    def test_matched_background_addition_is_type_evidence(self) -> None:
        operations = self._coverage_operations(toy_state())
        added_operation, background_operation = operations[:2]
        background = replace(
            evaluated_candidate(1, objective_delta=0.1, qualified=True),
            id="BACKGROUND",
            operations=(background_operation,),
        )
        matched = replace(
            evaluated_candidate(2, objective_delta=0.3, qualified=True),
            id="MATCHED_ADDITION",
            operations=(added_operation, background_operation),
            edit_distance=2,
        )
        samples, scores, _, _ = DynamicBudgetAllocator()._evidence_scores(
            [background, matched],
            (added_operation["type"], background_operation["type"]),
        )

        self.assertEqual(samples[added_operation["type"]], 1)
        self.assertGreater(scores[added_operation["type"]], 0.0)
        self.assertEqual(samples[background_operation["type"]], 1)

    def test_positioned_operations_are_sampled_across_structure_strata(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        all_operations = enumerate_operations(constraints)
        allocator = DynamicBudgetAllocator()
        d_amino = [item for item in all_operations if item["type"] == "D_AMINO_ACID_SUBSTITUTION"]
        d_order = allocator.order_operations_within_type(base, d_amino, ("D_AMINO_ACID_SUBSTITUTION",))
        d_profiles = [allocator._operation_sampling_profile(item, base.task.source_sequence, ()) for item in d_order[:6]]
        self.assertTrue({"1_site", "2_site"}.issubset({profile[0] for profile in d_profiles}))
        self.assertTrue({"N", "MIDDLE", "C"}.issubset({profile[1] for profile in d_profiles}))
        n_methyl = [item for item in all_operations if item["type"] == "N_METHYLATION"]
        methyl_order = allocator.order_operations_within_type(base, n_methyl, ("N_METHYLATION",))
        methyl_regions = {
            allocator._operation_sampling_profile(item, base.task.source_sequence, ())[1]
            for item in methyl_order[:3]
        }
        self.assertTrue({"N", "MIDDLE", "C"}.issubset(methyl_regions))

    def test_refine_cannot_reuse_a_type_at_the_share_cap(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        d_amino_operation = next(
            item for item in enumerate_operations(constraints) if item["type"] == "D_AMINO_ACID_SUBSTITUTION"
        )
        candidates = [
            replace(
                evaluated_candidate(index, objective_delta=0.1, qualified=True),
                id=f"D_AA_{index}",
                operations=(d_amino_operation,),
            )
            for index in range(1, 51)
        ]
        state = base.with_candidates(candidates, diversity=0.4, uncertainty=0.2)
        decision = RuleBasedPlanner().plan(state)
        capped_refine = replace(
            decision,
            action=PlannerAction.REFINE,
            generation_budget=1,
            edit_strategy=replace(decision.edit_strategy, source_candidate_id="D_AA_1"),
        )
        result = CandidateGenerationTool().run(
            ToolContext(state, capped_refine, "H1")
        )

        self.assertEqual(result.status, "NO_CANDIDATES")
        self.assertEqual(result.query["candidate_type_delivery"]["D_AMINO_ACID_SUBSTITUTION"], 0)

    def test_refine_falls_back_from_a_capped_source_type(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            SimpleNamespace(
                edit_types=base.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            ),
        )
        all_operations = enumerate_operations(constraints)
        d_amino_operation = next(
            item for item in all_operations if item["type"] == "D_AMINO_ACID_SUBSTITUTION"
        )
        ornithine_operation = next(
            item for item in all_operations if item["type"] == "ORNITHINE"
        )
        candidates = [
            replace(
                evaluated_candidate(index, objective_delta=0.1, qualified=True),
                id=f"D_AA_{index}",
                operations=(d_amino_operation,),
            )
            for index in range(1, 51)
        ]
        candidates.append(
            replace(
                evaluated_candidate(51, objective_delta=0.2, qualified=True),
                id="ORN_FALLBACK",
                operations=(ornithine_operation,),
            )
        )
        state = base.with_candidates(candidates, diversity=0.4, uncertainty=0.2)
        decision = RuleBasedPlanner().plan(state)
        capped_refine = replace(
            decision,
            action=PlannerAction.REFINE,
            generation_budget=1,
            edit_strategy=replace(decision.edit_strategy, source_candidate_id="D_AA_1"),
        )
        result = CandidateGenerationTool().run(
            ToolContext(state, capped_refine, "H1")
        )

        self.assertEqual(result.status, "SUCCESS")
        self.assertEqual(result.query["source_candidate_id"], "ORN_FALLBACK")
        self.assertEqual(result.query["requested_source_candidate_id"], "D_AA_1")
        candidate_types = {item["type"] for item in result.payload["candidates"][0]["operations"]}
        self.assertNotIn("D_AMINO_ACID_SUBSTITUTION", candidate_types)
if __name__ == "__main__":
    unittest.main()
