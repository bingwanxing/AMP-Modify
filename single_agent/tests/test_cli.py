from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from single_agent.cli import main
from single_agent.state import StateStore
from single_agent.tests.helpers import TOY_STATE, evaluated_candidate, toy_state
from single_agent.tools.jiayifilter import MODEL_METHOD, JiayiFilterConfig


class CliTests(unittest.TestCase):
    def test_validate_state_reports_fingerprint(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = main(["validate-state", str(TOY_STATE)])
        self.assertEqual(status, 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["status"], "VALID")
        self.assertEqual(len(result["state_fingerprint"]), 64)

    def test_policy_writes_deterministic_hard_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "policy.json"
            status = main(["policy", str(TOY_STATE), "--output", str(output)])
            self.assertEqual(status, 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["allowed_actions"], ["GENERATE", "DIVERSIFY"])
            self.assertEqual(result["eligible_hypothesis_ids"], ["H1"])

    def test_policy_accepts_explicit_generation_budget_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "policy.json"
            status = main(
                [
                    "policy",
                    str(TOY_STATE),
                    "--output",
                    str(output),
                    "--generate-budget",
                    "9",
                    "--refine-budget",
                    "8",
                    "--diversify-budget",
                    "7",
                    "--stagnation-limit",
                    "8",
                ]
            )
            self.assertEqual(status, 0)
            limits = json.loads(output.read_text(encoding="utf-8"))["generation_budget_limits"]
            self.assertEqual(limits, {"DIVERSIFY": 7, "GENERATE": 9, "REFINE": 3})

    def test_requalify_state_uses_stored_pair_probabilities(self) -> None:
        candidate = evaluated_candidate(1, objective_delta=0.01, qualified=False)
        candidate = replace(
            candidate,
            external_evaluation=replace(
                candidate.external_evaluation,
                secondary_scores={
                    "pair_improve_probability": 0.61,
                    "pair_neutral_probability": 0.09,
                    "pair_worsen_probability": 0.30,
                },
            ),
        )
        state = toy_state().with_candidates([candidate], diversity=0.5, uncertainty=0.2)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            output = Path(directory) / "output.json"
            StateStore.save(source, state)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                status = main(
                    ["requalify-state", str(source), "--output", str(output)]
                )

            self.assertEqual(status, 0)
            self.assertTrue(
                StateStore.load(output).candidates.candidates[0].external_evaluation.qualified
            )
            self.assertEqual(json.loads(stdout.getvalue())["qualified_candidate_count"], 1)

    def test_screening_asset_validation_reports_pure_ours_v8(self) -> None:
        config = JiayiFilterConfig(
            repository_root=Path("/models/jiayifilter"),
            esm_model_path=Path("/models/esm2"),
            peptideclm_model_path=Path("/models/peptideclm2"),
        )
        stdout = io.StringIO()
        with (
            patch("single_agent.cli.JiayiFilterConfig.from_environment", return_value=config),
            patch("single_agent.cli.JiayiFilterConfig.validate"),
            redirect_stdout(stdout),
        ):
            status = main(["validate-screening-assets"])

        self.assertEqual(status, 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["method"], MODEL_METHOD)
        self.assertEqual(len(result["checkpoint_paths"]), 5)


if __name__ == "__main__":
    unittest.main()
