from __future__ import annotations

import unittest

from single_agent.c7_neutral_replay import analyze


class C7NeutralReplayTests(unittest.TestCase):
    def test_historical_replay_is_explicitly_not_a_fresh_search(self) -> None:
        result = analyze()
        self.assertEqual(result["status"], "post_hoc_neutral_replay_not_new_search")
        self.assertEqual(result["source_objective"], "improve")
        self.assertEqual(result["literature_effect_direction"], "neutral")
        self.assertEqual(result["evaluated"], 100)
        self.assertEqual(result["neutral_gate_count"], 62)
        self.assertEqual(result["exact_peg"]["full_rank"], 100)
        self.assertIsNone(result["exact_peg"]["post_gate_rank"])
