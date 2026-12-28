from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.extra11.baselines import raw_proposals, run_method, worker
from experiments.extra11.run import read_json, write_json
from single_agent.model_client import PlannerModelConfig, PlannerModelResult
from single_agent.state import StateStore
from single_agent.tests.helpers import toy_state


class RawBaselineIsolationTests(unittest.TestCase):
    def test_five_batches_receive_no_feedback_or_previous_proposals_and_resume(self):
        config = PlannerModelConfig(api_key="test", seed=42)
        state = toy_state()
        state = replace(state, evidence=replace(state.evidence, baseline_features={"SECRET_FEEDBACK": 0.98}))
        calls = []

        def complete(**kwargs):
            calls.append(kwargs)
            self.assertNotIn("SECRET_FEEDBACK", kwargs["user_prompt"])
            self.assertNotIn("SECRET_PRIOR_RESPONSE", kwargs["user_prompt"])
            return PlannerModelResult(payload={
                "candidates": [{"operations": [{"type": "C_TERMINAL_AMIDATION"}]}] * 20,
                "debug": "SECRET_PRIOR_RESPONSE",
            })

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch("experiments.extra11.baselines.DirectPlannerModelClient.complete_json", side_effect=complete):
                proposals, candidates, metadata = raw_proposals(state, directory, config)
            self.assertEqual(len(calls), 5)
            self.assertEqual(len(proposals), 100)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(metadata["model_calls"], 5)
            self.assertEqual(sum(row["status"] == "VALID_DUPLICATE" for row in proposals), 99)
            with patch("experiments.extra11.baselines.DirectPlannerModelClient.complete_json", side_effect=AssertionError("Unexpected extra model call")):
                repeated, _, _ = raw_proposals(state, directory, config)
            self.assertEqual(repeated, proposals)


class BaselineResumeTests(unittest.TestCase):
    def test_locked_random_pool_is_reused_without_regeneration_or_llm(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = {"case_id": "X6", "parent_fidelity": "linear_monomer_proxy"}
            write_json(root / "protocol.json", {"model": "gpt-test", "raw_llm": {"max_output_tokens": 4096, "schema_strict": False}})
            write_json(root / "parent-inputs.json", {})
            StateStore.save(root / "inputs/X6.json", toy_state())
            recorded = []

            def evaluate(state, candidates, directory, backend):
                pool = read_json(directory / "locked-pool.json")
                recorded.append(pool)
                return {"evaluations": {c.id: {"qualified": False} for c in candidates}, "tool_call_count": 1}

            with patch("experiments.extra11.baselines.evaluate_pool", side_effect=evaluate), patch("experiments.extra11.baselines.DirectPlannerModelClient", side_effect=AssertionError("Random must not use LLM")):
                first = run_method(root, case, 42, "random", "cpu")
            self.assertEqual(first["model_calls"], 0)
            self.assertEqual(first["proposal_slots"], 100)
            self.assertEqual(first["parent_fidelity"], "linear_monomer_proxy")
            result_path = root / "seed42/X6/random/result.json"
            result_path.unlink()
            with patch("experiments.extra11.baselines.random_operations", side_effect=AssertionError("Pool changed")), patch("experiments.extra11.baselines.evaluate_pool", side_effect=evaluate):
                second = run_method(root, case, 42, "random", "cpu")
            self.assertEqual(first["pool_sha256"], second["pool_sha256"])
            self.assertEqual(recorded[0], recorded[1])

    def test_case_bundle_runs_three_methods_and_skips_completed_methods_on_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / "parent-inputs.json", {"cases": [{"case_id": "X1", "parent_fidelity": "sequence_and_termini"}]})
            calls = []

            def method(experiment, case, seed, method, device):
                calls.append(method)
                path = root / f"seed{seed}/X1/{method}/result.json"
                if path.exists():
                    return read_json(path)
                if method == "retrieval_only" and calls.count(method) == 1:
                    raise RuntimeError("CUDA out of memory")
                result = {"status": "COMPLETED", "proposal_slots": 100, "candidates": 2}
                write_json(path, result)
                return result

            with patch("experiments.extra11.baselines.run_method", side_effect=method):
                report = worker(root, "X1", 42, "cpu")
                self.assertEqual(report["status"], "FAILED")
                self.assertEqual(report["failure_type"], "RESOURCE_OR_TRANSPORT")
                report = worker(root, "X1", 42, "cpu")
            self.assertEqual(report["status"], "COMPLETED")
            self.assertEqual(report["proposal_slots"], 300)
            self.assertEqual(report["attempt"], 2)
            self.assertEqual(set(report["methods"]), {"raw_llm", "retrieval_only", "random"})
