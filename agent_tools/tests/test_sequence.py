from __future__ import annotations

import unittest

from agent_tools.sequence import analyze_sequence


class SequenceToolTests(unittest.TestCase):
    def test_returns_deterministic_descriptors(self) -> None:
        result = analyze_sequence("KWLKKL")
        descriptors = result["descriptors"]
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(descriptors["length"], 6)
        self.assertGreater(descriptors["estimated_isoelectric_point"], 7.0)
        self.assertEqual(len(descriptors["amino_acid_composition"]), 20)
        self.assertEqual(result, analyze_sequence("KWLKKL"))

    def test_rejects_invalid_sequences(self) -> None:
        with self.assertRaises(ValueError):
            analyze_sequence("KWLK")
        with self.assertRaises(ValueError):
            analyze_sequence("kwlkk")


if __name__ == "__main__":
    unittest.main()
