from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from generation.combiner import normalize_operations
from generation.validator import GenerationRuleValidator
from single_agent.case_recall import (
    DEFAULT_MANIFEST,
    _cap_candidate_pool,
    load_manifest,
    prepare_states,
    state_filename,
)
from single_agent.state import StateStore
from single_agent.tests.helpers import evaluated_candidate, toy_state


def _contains_mapping(value: object, expected: dict) -> bool:
    if isinstance(value, dict):
        return value == expected or any(
            _contains_mapping(item, expected) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_mapping(item, expected) for item in value)
    return False


class CaseRecallTests(unittest.TestCase):
    def test_manifest_covers_remaining_nine_cases_in_order(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)

        self.assertEqual(
            [case["case_id"] for case in manifest["cases"]],
            [f"C{index}" for index in range(2, 11)],
        )
        self.assertEqual(manifest["candidate_target"], 100)

    def test_state_filenames_are_stable_and_collision_free(self) -> None:
        cases = load_manifest(DEFAULT_MANIFEST)["cases"]
        names = [state_filename(case) for case in cases]

        self.assertEqual(len(names), len(set(names)))
        self.assertIn("case4_cecropin_a_cec_0_state.json", names)
        self.assertIn("case9_ac_pmap_12_24_state.json", names)

    def test_prepared_states_reconstruct_parents_without_target_leakage(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        by_id = {case["case_id"]: case for case in manifest["cases"]}
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            prepared = prepare_states(DEFAULT_MANIFEST, state_dir)

            self.assertEqual(len(prepared), 9)
            for item in prepared:
                case = by_id[item["case_id"]]
                state = StateStore.load(Path(item["state"]))
                self.assertEqual(state.task.source_sequence, case["parent_sequence"])
                self.assertEqual(
                    state.task.generation_requirement.desired_candidates,
                    manifest["candidate_target"],
                )
                self.assertEqual(
                    state.task.hard_constraints.allowed_edit_types,
                    ("ALL_EXECUTABLE_MODIFICATIONS",),
                )
                self.assertEqual(state.search.budget.max_iterations, 20)
                self.assertEqual(state.search.budget.tool_calls_remaining, 60)
                self.assertFalse(state.candidates.candidates)
                if case["inherited_operations"]:
                    self.assertIsNotNone(state.task.parent_chemical_context)
                    self.assertEqual(
                        list(
                            state.task.parent_chemical_context.reconstruction_operations
                        ),
                        case["inherited_operations"],
                    )
                else:
                    self.assertIsNone(state.task.parent_chemical_context)

                serialized = state.to_dict()
                normalized_targets = normalize_operations(
                    GenerationRuleValidator(),
                    case["parent_sequence"],
                    case["expected_operations"],
                    min_operations=1,
                    max_operations=len(case["expected_operations"]),
                )
                for operation in normalized_targets:
                    self.assertFalse(
                        _contains_mapping(serialized, operation),
                        f"{case['case_id']} target operation leaked into prepared state",
                    )

    def test_candidate_pool_cap_keeps_generation_order_and_reconciles_state(self) -> None:
        candidates = [
            evaluated_candidate(index, objective_delta=index / 100, qualified=True)
            for index in range(1, 12)
        ]
        state = toy_state().with_candidates(candidates)

        capped, discarded = _cap_candidate_pool(state, 10)

        self.assertEqual(discarded, 1)
        self.assertEqual(
            [item.id for item in capped.candidates.candidates],
            [f"C{index}" for index in range(1, 11)],
        )
        self.assertEqual(capped.search.candidate_statistics.num_generated, 10)
        self.assertEqual(capped.search.candidate_statistics.num_qualified, 10)
        self.assertEqual(
            capped.memory.decision_history[-1]["action"],
            "CAP_CASE_RECALL_CANDIDATE_POOL",
        )


if __name__ == "__main__":
    unittest.main()
