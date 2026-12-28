from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from single_agent.reviewer_experiments import (
    HISTORICAL_RANKING_STATES, _zscore, analyze_confidence, audit_c7,
    audit_c7_worsen_replay, audit_historical_ablation, audit_supplied_pools,
    audit_v10_overlap, compare_ranking,
    summarize_repeats,
)


class ReviewerExperimentsTests(unittest.TestCase):
    def test_historical_ranking_paths_keep_missing_cases_explicit(self) -> None:
        self.assertEqual(len(HISTORICAL_RANKING_STATES), 9)
        self.assertIn("dynamic_budget_c2", HISTORICAL_RANKING_STATES["C2"])
        self.assertIn("single_agent_case7", HISTORICAL_RANKING_STATES["C7"])

    def test_c7_molar_label_is_conditional(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = audit_c7(Path(directory))
            self.assertEqual(result["current_manifest_label"], "neutral")
            self.assertEqual(result["label_if_same_matched_endpoint"], "neutral")
            self.assertAlmostEqual(result["calculated_modified_over_parent"], 1.6405, places=3)
            self.assertEqual(result["primary_source_doi"], "10.3390/pharmaceutics15051391")
            self.assertEqual(result["matched_strain"], "Staphylococcus aureus MRSA0017")
            self.assertTrue(result["primary_paper_matched_endpoint_verified"])
            self.assertFalse(result["raw_replicate_level_mic_records_available"])

    def test_equal_scores_have_zero_normalization(self) -> None:
        self.assertEqual(_zscore([0.4, 0.4]), [0.0, 0.0])

    def test_post_gate_rank_excludes_unqualified_expected_edit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "single_agent_case2_100" / "final-state.json"
            path.parent.mkdir(parents=True)
            expected = [
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 4]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [6, 8]},
            ]
            candidates = [
                {"id": "lit", "operations": expected, "objective_delta": 0.8,
                 "external_evaluation": {"qualified": False, "secondary_scores": {"pair_improve_probability": 0.9}}},
                {"id": "control", "operations": [{"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [1, 3]}],
                 "objective_delta": 0.3,
                 "external_evaluation": {"qualified": True, "secondary_scores": {"pair_improve_probability": 0.7}}},
            ]
            path.write_text(json.dumps({"candidates": {"candidates": candidates}}))
            result = compare_ranking(root, root / "analysis")
            ranks = result["per_case"][0]["ranks"]
            self.assertEqual(ranks["delta"]["full"], 1)
            self.assertIsNone(ranks["delta"]["post_gate"])
            self.assertEqual(result["recall"]["delta"]["post_gate_recall_at_20"],
                             {"hits": 0, "denominator": 1})
            self.assertEqual(result["status"], "incomplete_inputs")

    def test_missing_repetitions_do_not_produce_variance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = summarize_repeats(root / "missing", root / "analysis")
            self.assertEqual(summary["runs_available"], 0)
            self.assertEqual(summary["target_met_runs"], 0)
            self.assertIsNone(summary["variance"][0]["strict_improve_yield_sample_sd"])

    def test_excluded_c7_repetitions_require_only_24_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = summarize_repeats(root / "missing", root / "analysis",
                                        excluded_cases=("C7",))
            self.assertEqual(summary["required_runs"], 24)
            self.assertEqual(summary["excluded_cases"], ["C7"])
            self.assertEqual(len(summary["variance"]), 8)
            rows = json.loads((root / "analysis/reproducibility/all_runs_raw.json").read_text())
            self.assertEqual(len(rows), 24)
            self.assertNotIn("C7", {row["case_id"] for row in rows})

    def test_repetitions_require_fill_completion_and_count_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "repro" / "run1" / "single_agent_case2_100"
            folder.mkdir(parents=True)
            (folder / "final-state.json").write_text(json.dumps({"candidates": {"candidates": []}}))
            incomplete = summarize_repeats(root / "repro", root / "analysis")
            self.assertEqual(incomplete["runs_available"], 0)
            rows = json.loads((root / "analysis" / "reproducibility" / "all_runs_raw.json").read_text())
            self.assertEqual(rows[0]["status"], "fill_not_completed")

            (folder / "fill-summary.json").write_text(json.dumps({
                "final_candidate_count": 0, "target_candidate_count": 100,
                "status": "NO_ACTIVE_HYPOTHESIS",
            }))
            summary = summarize_repeats(root / "repro", root / "analysis")
            self.assertEqual(summary["runs_available"], 1)
            self.assertEqual(summary["target_met_runs"], 0)
            self.assertEqual(summary["status"], "incomplete_inputs")
            rows = json.loads((root / "analysis" / "reproducibility" / "all_runs_raw.json").read_text())
            self.assertEqual(rows[0]["fill_status"], "NO_ACTIVE_HYPOTHESIS")
            self.assertFalse(rows[0]["candidate_target_met"])

    def test_all_completed_underfilled_repetitions_are_not_marked_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for run in (1, 2, 3):
                for case in range(2, 11):
                    folder = root / "repro" / f"run{run}" / f"single_agent_case{case}_100"
                    folder.mkdir(parents=True)
                    (folder / "final-state.json").write_text(json.dumps({
                        "candidates": {"candidates": []},
                    }))
                    (folder / "fill-summary.json").write_text(json.dumps({
                        "final_candidate_count": 0, "target_candidate_count": 100,
                        "status": "NO_ACTIVE_HYPOTHESIS",
                    }))
            summary = summarize_repeats(root / "repro", root / "analysis")
            self.assertEqual(summary["runs_available"], 27)
            self.assertEqual(summary["target_met_runs"], 0)
            self.assertEqual(summary["status"], "complete_with_underfilled_pools")
            self.assertEqual(summary["variance"][0]["candidate_count_sample_sd"], 0)
            self.assertTrue(summary["variance"][0]["same_candidate_set_all_three_runs"])

    def test_v2_run_result_counts_c7_worsen_as_target_not_improve(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "repro" / "run1" / "single_agent_case7_100"
            folder.mkdir(parents=True)
            candidate = {"id": "worsen", "operations": [{"type": "C_TERMINAL_AMIDATION"}],
                         "objective_delta": 0.2, "external_evaluation": {"qualified": True,
                         "secondary_scores": {"pair_improve_probability": 0.1,
                                              "pair_neutral_probability": 0.2,
                                              "pair_worsen_probability": 0.7}}}
            (folder / "final-state.json").write_text(json.dumps({
                "task": {"objective": {"direction": "worsen"}},
                "candidates": {"candidates": [candidate]},
            }))
            (folder / "run-result.json").write_text("")
            summary = summarize_repeats(root / "repro", root / "analysis")
            self.assertEqual(summary["runs_available"], 0)
            (folder / "run-result.json").write_text(json.dumps({"status": "STOPPED"}))
            summary = summarize_repeats(root / "repro", root / "analysis")
            self.assertEqual(summary["runs_available"], 1)
            rows = json.loads((root / "analysis" / "reproducibility" / "all_runs_raw.json").read_text())
            c7 = next(row for row in rows if row["case_id"] == "C7" and row["run"] == 1)
            self.assertEqual(c7["seed"], 42)
            self.assertEqual(c7["target_direction_yield_per_100_slots"], 0.01)
            self.assertEqual(c7["strict_improve_yield_per_100_slots"], 0)

    def test_c7_expected_peg_is_not_counted_post_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "single_agent_case7_100" / "final-state.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"candidates": {"candidates": [
                {"id": "other", "operations": [{"type": "C_TERMINAL_AMIDATION"}],
                 "objective_delta": 0.2, "external_evaluation": {"qualified": True,
                 "secondary_scores": {"pair_improve_probability": 0.8}}},
                {"id": "peg", "operations": [{"type": "PEGYLATION",
                 "attachment_site": {"kind": "N_TERMINUS"}, "peg_id": "MPEG6_ACETYL"}],
                 "objective_delta": -0.1, "external_evaluation": {"qualified": False,
                 "secondary_scores": {"pair_improve_probability": 0.1,
                                      "pair_neutral_probability": 0.2,
                                      "pair_worsen_probability": 0.7}}},
            ]}}), encoding="utf-8")
            result = analyze_confidence(root, root / "audit")
            self.assertEqual(result["c7"]["exact_pegylation"]["full_rank"], 2)
            self.assertIsNone(result["c7"]["exact_pegylation"]["post_gate_rank"])
            self.assertEqual(result["c7"]["passed_gate"], 1)

    def test_c7_worsen_replay_is_only_post_hoc_on_improve_pool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "single_agent_case7_100" / "final-state.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({
                "task": {"objective": {"direction": "improve"}},
                "candidates": {"candidates": [
                    {"id": "other", "operations": [{"type": "C_TERMINAL_AMIDATION"}],
                     "objective_delta": 0.2, "external_evaluation": {"secondary_scores": {
                         "pair_improve_probability": 0.8,
                         "pair_neutral_probability": 0.1,
                         "pair_worsen_probability": 0.1}}},
                    {"id": "peg", "operations": [{"type": "PEGYLATION",
                     "attachment_site": {"kind": "N_TERMINUS"}, "peg_id": "MPEG6_ACETYL"}],
                     "objective_delta": -0.1, "external_evaluation": {"secondary_scores": {
                         "pair_improve_probability": 0.1,
                         "pair_neutral_probability": 0.2,
                         "pair_worsen_probability": 0.7}}},
                ]},
            }), encoding="utf-8")
            result = audit_c7_worsen_replay(root, root / "audit")
            self.assertEqual(result["status"], "post_hoc_not_a_worsen_direction_search")
            self.assertEqual(result["source_objective_direction"], "improve")
            self.assertEqual(result["worsen_argmax_count"], 1)
            self.assertEqual(result["exact_peg_post_gate_rank"], 1)

    def test_v10_overlap_distinguishes_source_from_sequence(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v10 = root / "repaired_v10"
            pair_dir = root / "connected_cv_v10"
            v10.mkdir()
            pair_dir.mkdir()
            pq.write_table(pa.table({"display_sequence": ["AA"], "parent_sequence": ["AA"],
                                     "source_split_label": ["main_pool"]}),
                           v10 / "entity_modeling_table.parquet")
            pq.write_table(pa.table({"pubmed_id": ["101"], "source_split_label": ["main_pool"]}),
                           v10 / "mic_modeling_table.parquet")
            pq.write_table(pa.table({"source_doi": ["10.1000/example"],
                                     "external_split": ["external_train"]}),
                           v10 / "external_entity_registry.parquet")
            pq.write_table(pa.table({"parent_sequence": ["AA"],
                                     "external_source_doi": [None]}),
                           pair_dir / "eligible_tier_a_pairs.parquet")
            panel = root / "panel.json"
            panel.write_text(json.dumps({"cases": [{"case_id": "X", "doi": "10.1000/example",
                                                    "pmid": "101", "scoring_input": {
                                                        "parent": {"seq": "AA"}, "modified": {"seq": "AA"}}}]}))
            row = audit_v10_overlap(panel, v10, root / "audit")["case_rows"][0]
            self.assertEqual(row["source_doi_matches_external_registry"], 1)
            self.assertEqual(row["pmid_matches_v10_mic"], 1)
            self.assertEqual(row["entity_sequence_matches_by_split"], {"main_pool": 1})
            self.assertEqual(row["eligible_pair_parent_sequence_matches"], 1)

    def test_historical_ablation_uses_100_slots_when_pool_is_unfilled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "run1" / "cases" / "C2" / "no_llm"
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(json.dumps({
                "proposal_budget": 100, "proposals": [{
                    "candidate_id": "one", "status": "VALID_UNIQUE",
                    "normalized_operations": [{"type": "LIPIDATION"}]}],
                "recall": {"recall_at_25": False, "recall_at_100": False},
                "target": None,
            }))
            (folder / "evaluations.json").write_text(json.dumps({
                "evaluations": {"one": {"effect_direction": "improve"}}}))
            result = audit_historical_ablation((root / "run1", root / "run2"), root / "audit")
            row = next(item for item in result["per_case_run_method"]
                       if item["run"] == 1 and item["case_id"] == "C2"
                       and item["method"] == "no_llm")
            self.assertEqual(row["filled_slots"], 1)
            self.assertEqual(row["strict_improve_per_100"], 0.01)
            self.assertEqual(result["status"], "incomplete_historical_records")

    def test_supplied_pools_keep_rule_planner_label_and_exclude_legacy_c7(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = audit_supplied_pools(root / "out", root)
            self.assertNotIn("C7", {row["case_id"] for row in result["rows"]})
            self.assertEqual(result["status"], "incomplete_inputs")
            self.assertIn("rule_planner", result["aggregate"])
            self.assertNotIn("registry_random", result["aggregate"])


if __name__ == "__main__":
    unittest.main()
