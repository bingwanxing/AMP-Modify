from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from single_agent.reviewer_repro_setup import prepare
from single_agent.state import ObjectiveDirection, StateStore


ROOT = Path(__file__).resolve().parents[2]


class ReviewerReproSetupTests(unittest.TestCase):
    def test_new_run_has_50_by_150_budget_and_neutral_only_for_c7(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for case, name in (("C2", "r4f4"), ("C7", "idr_1018")):
                source = ROOT / "single_agent" / "examples" / f"case{case[1:]}_{name}_state.json"
                output = Path(directory) / f"{case}.json"
                info = prepare(case, source, output, 42)
                state = StateStore.load(output)
                self.assertEqual(state.search.budget.max_iterations, 50)
                self.assertEqual(state.search.budget.remaining_iterations, 50)
                self.assertEqual(state.search.budget.tool_calls_remaining, 150)
                self.assertEqual(info["objective_direction"],
                                 "neutral" if case == "C7" else "improve")
                self.assertEqual(state.task.objective.direction,
                                 ObjectiveDirection.NEUTRAL if case == "C7" else ObjectiveDirection.IMPROVE)
                self.assertEqual(StateStore.load(source).task.objective.direction,
                                 ObjectiveDirection.IMPROVE)
                with self.assertRaises(FileExistsError):
                    prepare(case, source, output, 43)

    def test_verify_existing_does_not_overwrite_state_or_config(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as directory:
            source = ROOT / "single_agent/examples/case7_idr_1018_state.json"
            output = Path(directory) / "initial-state.json"
            info = prepare("C7", source, output, 42)
            config = output.with_name("run-config.json")
            config.write_text(json.dumps(info), encoding="utf-8")
            before = output.read_bytes()
            self.assertEqual(prepare("C7", source, output, 42, verify_existing=True), info)
            self.assertEqual(output.read_bytes(), before)
            with self.assertRaises(ValueError):
                prepare("C7", source, output, 43, verify_existing=True)
            config.write_text(json.dumps({**info, "candidate_target": 99}), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare("C7", source, output, 42, verify_existing=True)

    def test_c7_improve_override_is_isolated_and_verified(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as directory:
            source = ROOT / "single_agent/examples/case7_idr_1018_state.json"
            output = Path(directory) / "initial-state.json"
            info = prepare("C7", source, output, 42,
                           objective_direction=ObjectiveDirection.IMPROVE)
            output.with_name("run-config.json").write_text(json.dumps(info), encoding="utf-8")
            self.assertEqual(info["objective_direction"], "improve")
            self.assertEqual(StateStore.load(output).task.objective.direction,
                             ObjectiveDirection.IMPROVE)
            self.assertEqual(StateStore.load(output).search.budget.tool_calls_remaining, 150)
            self.assertEqual(prepare("C7", source, output, 42, verify_existing=True,
                                     objective_direction=ObjectiveDirection.IMPROVE), info)
            with self.assertRaises(ValueError):
                prepare("C7", source, output, 42, verify_existing=True)
            self.assertEqual(StateStore.load(source).search.budget.tool_calls_remaining, 60)
