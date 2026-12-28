from __future__ import annotations

import unittest

from single_agent.exp5_baselines import make_proposals, proposal_diversity, random_operations, retrieval_operations
from single_agent.tests.helpers import toy_state


class FakeProvider:
    def build_bundle(self, query):
        kind = query["modification_type"]
        examples = [{"historical_operation": {"type": kind}}] if kind == "C_TERMINAL_AMIDATION" else []
        return {
            "knowledge_version": "test", "bundle_hash": kind,
            "examples": examples,
            "modification_prior": {
                "median_delta_log2_mic": None,
                "pair_effect_count": 0,
                "mean_direction_consistency": None,
            },
            "coverage": {"status": "NO_MATCHED_EVIDENCE"},
        }


class Exp5BaselineTests(unittest.TestCase):
    def test_retrieval_uses_only_historical_operations(self):
        operations, metadata = retrieval_operations(toy_state(), provider=FakeProvider())

        self.assertEqual(operations, [{"type": "C_TERMINAL_AMIDATION"}])
        self.assertEqual(metadata["retrieval_tool_calls"], 1)

    def test_random_is_seeded_and_samples_legal_operations(self):
        state = toy_state()
        first = random_operations(state, 42)

        self.assertEqual(first, random_operations(state, 42))
        self.assertNotEqual(first, random_operations(state, 43))
        self.assertEqual(len(first), 100)
        self.assertTrue(all(1 <= len(ops) <= state.task.hard_constraints.max_edits for ops in first))

    def test_slot_accounting_records_invalid_duplicate_and_unfilled(self):
        proposals, candidates = make_proposals(toy_state(), [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_METHYLATION", "position": 999},
        ], "retrieval_only")

        self.assertEqual([item["status"] for item in proposals[:4]], [
            "VALID_UNIQUE", "VALID_DUPLICATE", "INVALID", "NO_CANDIDATE",
        ])
        self.assertEqual(len(proposals), 100)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].tool_predictions["generator"], "exp5_retrieval_only_v1")
        self.assertEqual(proposal_diversity(proposals), 0.0)


if __name__ == "__main__":
    unittest.main()
