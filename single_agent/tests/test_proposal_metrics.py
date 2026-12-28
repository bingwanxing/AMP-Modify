from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from single_agent.proposal_metrics import (
    _matched_portfolio_profiles,
    _write_csv,
    diversity_metrics,
    novelty_slot_utilities,
    operation_alignment,
)


class ProposalMetricsTests(unittest.TestCase):
    def test_csv_output_uses_lf_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            _write_csv(path, [{"name": "candidate"}], ("name",))
            self.assertEqual(path.read_bytes(), b"name\ncandidate\n")

    def test_identical_operation_set_has_perfect_alignment(self) -> None:
        operation = {
            "type": "LIPIDATION",
            "attachment_site": {"kind": "N_TERMINUS"},
            "lipid_id": "OCTANOYL_C8",
        }
        result = operation_alignment([operation], [operation])
        self.assertAlmostEqual(result["mechanism_score"], 1.0)
        self.assertAlmostEqual(result["site_score"], 1.0)
        self.assertAlmostEqual(result["parameter_score"], 1.0)
        self.assertAlmostEqual(result["graded_similarity"], 1.0)

    def test_all_d_target_keeps_mechanism_and_measures_site_coverage(self) -> None:
        target = [
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [1, 2]},
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [3, 4]},
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [5, 6]},
        ]
        candidate = [{"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [1, 2]}]
        result = operation_alignment(candidate, target)
        self.assertAlmostEqual(result["mechanism_score"], 1.0)
        self.assertGreater(result["site_score"], 0.0)
        self.assertLess(result["site_score"], 1.0)

    def test_diversity_reports_effective_operation_count(self) -> None:
        rows = [
            {"operations": [{"type": "C_TERMINAL_AMIDATION"}]},
            {"operations": [{"type": "N_TERMINAL_ACETYLATION"}]},
        ]
        result = diversity_metrics(rows)
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual(result["operation_type_count"], 2)
        self.assertGreater(result["normalized_operation_type_entropy"], 0.99)
        self.assertEqual(result["macro_category_coverage"], 1)

    def test_novelty_utility_uses_fixed_slot_denominator(self) -> None:
        rows = [
            {
                "effect_direction": "improve",
                "historical_novelty": 0.8,
                "p_improve": 0.6,
                "p_neutral": 0.2,
            },
            {
                "effect_direction": "worsen",
                "historical_novelty": 0.4,
                "p_improve": 0.1,
                "p_neutral": 0.2,
            },
        ]
        result = novelty_slot_utilities(rows, slot_count=4)
        self.assertAlmostEqual(result["valid_slot_utility"], 0.3)
        self.assertAlmostEqual(result["ni_slot_utility"], 0.2)
        self.assertAlmostEqual(result["half_neutral_slot_utility"], 0.16)

    def test_matched_portfolio_uses_smallest_common_top_k(self) -> None:
        def row(candidate_id: str, delta: float, operation: str, exact: bool = False) -> dict:
            return {
                "candidate_id": candidate_id,
                "objective_delta": delta,
                "effect_direction": "improve",
                "p_improve": 0.7,
                "p_neutral": 0.2,
                "historical_novelty": 0.5,
                "graded_similarity": 0.4,
                "exact_target": exact,
                "operations": [{"type": operation}],
            }

        profiles = _matched_portfolio_profiles(
            "C2",
            {
                "agent": [
                    row("agent-low", 0.1, "C_TERMINAL_AMIDATION"),
                    row("agent-high", 0.3, "N_TERMINAL_ACETYLATION", exact=True),
                    row("agent-mid", 0.2, "D_AMINO_ACID_SUBSTITUTION"),
                ],
                "raw_llm": [
                    row("raw-low", 0.1, "C_TERMINAL_AMIDATION"),
                    row("raw-high", 0.2, "N_TERMINAL_ACETYLATION"),
                ],
            },
            requested_k=3,
        )
        by_method = {item["method"]: item for item in profiles}
        self.assertEqual(by_method["agent"]["effective_k"], 2)
        self.assertEqual(by_method["raw_llm"]["effective_k"], 2)
        self.assertEqual(by_method["agent"]["available_unique_count"], 3)
        self.assertTrue(by_method["agent"]["exact_target_recall"])
        self.assertEqual(by_method["agent"]["diversity"]["candidate_count"], 2)
        c9_profiles = _matched_portfolio_profiles(
            "C9",
            {
                "agent": [row("agent", 0.1, "C_TERMINAL_AMIDATION", exact=True)],
                "raw_llm": [row("raw", 0.1, "C_TERMINAL_AMIDATION", exact=True)],
            },
            requested_k=1,
        )
        self.assertIsNone(c9_profiles[0]["exact_target_recall"])


if __name__ == "__main__":
    unittest.main()
