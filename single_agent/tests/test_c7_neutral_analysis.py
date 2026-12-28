from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from single_agent.c7_neutral_analysis import analyze


PEG = [{"type": "PEGYLATION", "attachment_site": {"kind": "N_TERMINUS"},
        "peg_id": "MPEG6_ACETYL"}]
OTHER = [{"type": "C_TERMINAL_AMIDATION"}]


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _manifest(path: Path, *, direction: str = "neutral") -> None:
    _save(path, {"cases": [{"case_id": f"C{i}",
                            "literature_effect_direction": direction if i == 7 else "improve",
                            "parent_sequence": "VRLIVAVRIWRR" if i == 7 else "AA",
                            "expected_operations": PEG if i == 7 else OTHER}
                           for i in range(2, 11)]})


def _candidate(candidate_id: str, operations: list[dict], delta: float,
               qualified: bool, improve: float, neutral: float, worsen: float) -> dict:
    return {"id": candidate_id, "operations": operations, "objective_delta": delta,
            "external_evaluation": {"qualified": qualified, "secondary_scores": {
                "pair_improve_probability": improve,
                "pair_neutral_probability": neutral,
                "pair_worsen_probability": worsen}}}


def _run(root: Path, run: int, candidates: list[dict], *, direction: str = "neutral",
         result: bool = True, stop_reason: str | None = "The dynamic proposal-slot budget is exhausted.") -> None:
    folder = root / f"run{run}" / "single_agent_case7_100"
    history = ([{"action": "STOP", "reason": stop_reason}] if stop_reason is not None
               else [{"action": "GENERATE", "reason": "not stopped"}])
    _save(folder / "final-state.json", {"task": {"source_sequence": "VRLIVAVRIWRR",
                                           "objective": {"direction": direction}},
                                        "memory": {"decision_history": history},
                                        "search": {"budget": {"remaining_iterations": 11,
                                                               "tool_calls_remaining": 5}},
                                        "candidates": {"candidates": candidates}})
    _save(folder / "run-config.json", {"case_id": "C7", "seed": 41 + run,
                                       "objective_direction": direction, "candidate_target": 100})
    if result:
        _save(folder / "run-result.json", {"status": "STOPPED", "candidate_count": len(candidates)})


class C7NeutralAnalysisTests(unittest.TestCase):
    def test_three_seeds_rank_by_neutral_delta_and_use_persisted_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, repro, output = root / "manifest.json", root / "repro", root / "analysis"
            _manifest(manifest)
            for run in (1, 2, 3):
                _run(repro, run, [
                    _candidate("control", OTHER, 0.8, True, .2, .7, .1),
                    _candidate("exact", PEG, 0.6, False, .1, .8, .1),
                    _candidate("weak", OTHER, 0.2, True, .75, .15, .1),
                ])
            summary = analyze(repro, output, manifest_path=manifest)
            peg = json.loads((output / "pegylation_analysis.json").read_text())
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["runs_analyzed"], 3)
            self.assertEqual(summary["distinct_analyzed_seeds"], 3)
            self.assertEqual(summary["across_seeds"]["candidate_count"]["sample_sd"], 0)
            for row, match in zip(summary["per_seed"], peg["per_seed"]):
                self.assertEqual(row["candidate_count"], 3)
                self.assertEqual(row["passed_gate_count"], 2)
                self.assertEqual(row["predicted_neutral_count"], 2)
                self.assertEqual(row["gate_passed_but_predicted_non_neutral_count"], 1)
                self.assertEqual(row["p_improve_top20_by_neutral_delta"]["scores"][0]["candidate_id"],
                                 "control")
                self.assertEqual(row["stop_reason_source"], "final-state.json:memory.decision_history")
                self.assertEqual(match["full_rank"], 2)
                self.assertIsNone(match["post_gate_rank"])
                self.assertEqual(match["exact_matches"][0]["p_neutral"], .8)
            self.assertEqual(peg["post_gate_match_seeds"], 0)
            with self.assertRaises(FileExistsError):
                analyze(repro, output, manifest_path=manifest)

    def test_missing_results_and_legacy_pools_are_explicitly_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, repro, output = root / "manifest.json", root / "repro", root / "analysis"
            _manifest(manifest, direction="worsen")
            _run(repro, 1, [], result=False)
            _run(repro, 2, [], direction="improve")
            summary = analyze(repro, output, manifest_path=manifest)
            self.assertEqual(summary["status"], "incomplete_or_provenance_mismatch")
            self.assertFalse(summary["manifest_label_matches_corrected_literature"])
            self.assertEqual(summary["per_seed"][0]["status"], "incomplete_result")
            self.assertIn("run-result.json", summary["per_seed"][0]["missing_results"][0])
            self.assertEqual(summary["per_seed"][1]["status"], "non_neutral_pool_excluded")
            self.assertEqual(summary["per_seed"][2]["status"], "incomplete_inputs")
            self.assertEqual(summary["runs_analyzed"], 0)

    def test_empty_pool_and_unrecorded_reason_remain_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, repro = root / "manifest.json", root / "repro"
            _manifest(manifest)
            _run(repro, 1, [], stop_reason=None)
            summary = analyze(repro, root / "analysis", manifest_path=manifest)
            row = summary["per_seed"][0]
            self.assertEqual(row["status"], "analyzed")
            self.assertIsNone(row["stop_reason"])
            self.assertEqual(row["candidate_count"], 0)
            self.assertIsNone(row["predicted_neutral_fraction_of_classifiable"])
            self.assertIsNone(row["p_improve_top20_by_neutral_delta"]["median_p_improve"])

    def test_offline_rerank_cannot_be_used_as_a_neutral_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, repro = root / "manifest.json", root / "repro"
            _manifest(manifest)
            replay = root / "outputs" / "negative_case_c7" / "neutral_replay" / "analysis.json"
            _save(replay, {"total": 100, "neutral_gate": 62, "exact_peg_full_rank": 100})
            summary = analyze(repro, root / "analysis", manifest_path=manifest)
            self.assertEqual(summary["runs_analyzed"], 0)
            self.assertEqual(summary["status"], "incomplete_or_provenance_mismatch")
            self.assertTrue(all(row["status"] == "incomplete_inputs" for row in summary["per_seed"]))
            self.assertTrue(all("final-state.json" in row["missing_results"][0]
                                for row in summary["per_seed"]))
            self.assertIn("offline neutral reranking", summary["limitations"])

    def test_cli_single_argument_writes_to_separate_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, repro = root / "manifest.json", root / "repro"
            _manifest(manifest)
            completed = subprocess.run(
                [sys.executable, "-m", "single_agent.c7_neutral_analysis",
                 "--repro-root", str(repro), "--manifest", str(manifest)],
                capture_output=True, text=True, check=True,
            )
            output = root / "repro_analysis"
            self.assertEqual(json.loads(completed.stdout)["status"],
                             "incomplete_or_provenance_mismatch")
            self.assertTrue((output / "aggregated_analysis.json").is_file())
            self.assertTrue((output / "pegylation_analysis.json").is_file())
            self.assertFalse(repro.exists())


if __name__ == "__main__":
    unittest.main()
