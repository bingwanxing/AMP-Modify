from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock

from single_agent.executor import AgentRunResult
from single_agent.exp6_benchmark import (
    AuditedHybridPlanner, DEEPSEEK_V4_MODELS, MODELS, QWEN35_CASES, QWEN35_MODELS, ROOT, SOURCES,
    classify_failure, run_directory, run_one, summarize,
)
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import PlannerModelConfig
from single_agent.model_client import PlannerModelResult
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig, PlannerReasoningError
from single_agent.state import StateStore
from single_agent.tests.helpers import toy_state
from single_agent.tests.test_hybrid import FakeModelClient, reasoner_payload


class Exp6BenchmarkTests(unittest.TestCase):
    def test_deepseek_v4_profile_has_42_independent_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "deepseek-v4"
            result = summarize(
                root, models=DEEPSEEK_V4_MODELS, cases=QWEN35_CASES,
                output_dir=root / "analysis",
            )
            self.assertEqual(result["required"], 42)
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["models"], list(DEEPSEEK_V4_MODELS))
            self.assertTrue(all(row["status"] == "MISSING" for row in result["runs"]))

    def test_deepseek_seed42_profile_has_only_14_planned_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "deepseek-v4-seed42"
            result = summarize(
                root, models=DEEPSEEK_V4_MODELS, cases=QWEN35_CASES,
                seeds=(42,), output_dir=root / "analysis",
            )
            self.assertEqual(result["required"], 14)
            self.assertEqual(result["seeds"], [42])
            self.assertEqual(len(result["runs"]), 14)
            self.assertEqual(result["methods"][DEEPSEEK_V4_MODELS[0]]["required"], 7)
            self.assertEqual(result["historical_reference"]["per_case"]["C2"]["required"], 1)

    def test_qwen35_profile_has_the_requested_42_cells_and_separate_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "qwen35"
            result = summarize(
                root, models=QWEN35_MODELS, cases=QWEN35_CASES,
                output_dir=root / "analysis",
            )
            self.assertEqual(result["required"], 42)
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["completion_rate"], 0.0)
            self.assertEqual(len(result["runs"]), 42)
            self.assertEqual(result["cases"], list(QWEN35_CASES))
            self.assertEqual(result["models"], list(QWEN35_MODELS))
            self.assertEqual(
                result["methods"][QWEN35_MODELS[0]]["completion_rate"], 0.0,
            )
            self.assertIn("post_gate_recall_at_20", result["metrics"])

    def test_region_conflict_is_classified_as_planner_policy_rejection(self) -> None:
        self.assertEqual(
            classify_failure(
                "AgentExecutorError: generation regions cannot both include and exclude ['ALL']"
            ),
            "POLICY_REJECTION",
        )

    def test_provider_503_is_classified_separately_from_schema_failure(self) -> None:
        self.assertEqual(
            classify_failure('PlannerModelError: planner HTTP 503: {"code":50508}'),
            "PROVIDER_OVERLOAD",
        )
        self.assertEqual(
            classify_failure("schema validation failed at $.action"),
            "SCHEMA_REJECTION",
        )

    def test_analyze_region_conflict_is_corrected_before_tool_execution(self) -> None:
        invalid = reasoner_payload(action="ANALYZE", budget=0)
        invalid["active_hypothesis_id"] = None
        invalid["new_hypothesis"] = None
        invalid["hypothesis_update"] = {
            "kind": "NONE", "hypothesis_id": None,
            "rationale": "No hypothesis update is needed before evidence retrieval.",
            "requested_status": None,
        }
        invalid["tools_to_call"] = [
            {"name": "analyze_sequence", "purpose": "Inspect the parent sequence.", "arguments": {}},
            {"name": "knowledge_retrieval", "purpose": "Retrieve relevant evidence.", "arguments": {}},
        ]
        invalid["edit_strategy"]["regions"] = ["ALL"]
        invalid["edit_strategy"]["exclude_regions"] = ["ALL"]
        corrected = reasoner_payload(action="ANALYZE", budget=0)
        corrected["active_hypothesis_id"] = None
        corrected["new_hypothesis"] = None
        corrected["hypothesis_update"] = invalid["hypothesis_update"]
        corrected["tools_to_call"] = invalid["tools_to_call"]
        corrected["edit_strategy"]["regions"] = ["ALL"]
        client = FakeModelClient([invalid, corrected])
        planner = HybridPlanner(LLMReasoner(
            client, config=LLMReasonerConfig(max_attempts=2),
        ))

        state = StateStore.load(ROOT / "single_agent/examples/case2_r4f4_state.json")
        decision = planner.plan(state)

        self.assertEqual(decision.action.value, "ANALYZE")
        self.assertEqual(len(client.calls), 2)
        correction = json.loads(client.calls[1]["user_prompt"])["previous_policy_errors"]
        self.assertIn("cannot both include and exclude", correction[0])

    def test_missing_runs_are_not_counted_as_failures_or_completed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "formal"
            result = summarize(root)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["required"], 24)
            self.assertEqual(len(result["runs"]), 24)
            self.assertTrue(all(row["status"] == "MISSING" for row in result["runs"]))
            self.assertIsNone(result["methods"][MODELS[0]]["per_case"]["C2"]["exact_recall"]["mean"])

    def test_credit_blockage_is_not_counted_as_model_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "formal"
            output = run_directory(root, MODELS[1], "C8", 44)
            output.mkdir(parents=True)
            (output / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "PlannerModelError: planner HTTP 402: credit exhausted",
                "model_calls": 1,
            }))
            result = summarize(root)
            self.assertEqual(result["blocked_credit"], 1)
            self.assertEqual(result["model_or_transport_failures"], 0)
            self.assertEqual(result["methods"][MODELS[1]]["per_case"]["C8"]["blocked_credit"], 1)
            self.assertEqual(classify_failure("read operation timed out"), "TRANSPORT_TIMEOUT")

    def test_recovery_summary_replaces_only_reported_credit_blocked_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "v4"
            recovery = Path(directory) / "recovery"
            output_dir = Path(directory) / "combined"
            original = run_directory(base, MODELS[1], "C8", 44)
            original.mkdir(parents=True)
            (original / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "planner HTTP 402: credit exhausted",
            }))
            retried = run_directory(recovery, MODELS[1], "C8", 44)
            retried.mkdir(parents=True)
            (retried / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "schema validation failed",
            }))

            result = summarize(base, recovery_root=recovery, output_dir=output_dir)

            row = next(item for item in result["runs"] if (
                item["model"], item["case"], item["seed"]
            ) == (MODELS[1], "C8", 44))
            self.assertEqual(row["status"], "FAILED")
            self.assertEqual(row["previous_attempt"]["output"], str(original))
            self.assertEqual(row["output"], str(retried))
            self.assertEqual(result["blocked_credit"], 0)
            self.assertEqual(result["model_or_transport_failures"], 1)
            self.assertEqual(len(result["recovery"]["replaced_credit_blocked_runs"]), 1)
            self.assertTrue((output_dir / "model_performance.json").is_file())
            self.assertTrue((output_dir / "per_case_comparison.csv").is_file())
            self.assertIn("HTTP 402", (original / "run-report.json").read_text())

    def test_recovery_summary_can_replace_provider_overload_and_schema_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            recovery = Path(directory) / "recovery"
            original = run_directory(base, QWEN35_MODELS[0], "C2", 42)
            original.mkdir(parents=True)
            (original / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "planner HTTP 503: busy",
            }))
            retried = run_directory(recovery, QWEN35_MODELS[0], "C2", 42)
            retried.mkdir(parents=True)
            (retried / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "schema validation failed at $.action",
            }))

            result = summarize(
                base, recovery_root=recovery,
                recovery_mode="provider-overload-and-schema",
                models=(QWEN35_MODELS[0],), cases=("C2",),
            )

            row = next(item for item in result["runs"] if item["case"] == "C2" and item["seed"] == 42)
            self.assertEqual(row["output"], str(retried))
            self.assertEqual(row["previous_attempt"]["status"], "PROVIDER_OVERLOAD")
            self.assertEqual(row["failure_type"], "SCHEMA_REJECTION")
            self.assertEqual(len(result["recovery"]["replaced_runs"]), 1)

    def test_recovery_summary_accepts_verified_checkpoint_and_preserves_other_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "v4"
            recovery = Path(directory) / "recovery"
            blocked = run_directory(base, MODELS[1], "C9", 42)
            blocked.mkdir(parents=True)
            (blocked / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "planner HTTP 402: credit exhausted",
            }))
            retained = run_directory(base, MODELS[1], "C8", 43)
            retained.mkdir(parents=True)
            (retained / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "no valid policy-compliant decision",
            }))
            recovered = run_directory(recovery, MODELS[1], "C9", 42)
            recovered.mkdir(parents=True)
            state = StateStore.load(ROOT / "single_agent/examples" / SOURCES["C9"])
            StateStore.save(recovered / "final-state.json", state)
            (recovered / "run-report.json").write_text(json.dumps({
                "status": "COMPLETED", "final_state_fingerprint": state.fingerprint(),
                "model_calls": 3,
            }))
            unrelated = run_directory(recovery, MODELS[1], "C8", 43)
            unrelated.mkdir(parents=True)
            (unrelated / "run-report.json").write_text(json.dumps({
                "status": "FAILED", "error": "schema validation failed",
            }))

            result = summarize(base, recovery_root=recovery, output_dir=Path(directory) / "combined")

            self.assertEqual(result["completed"], 1)
            self.assertEqual(result["blocked_credit"], 0)
            self.assertEqual(result["model_or_transport_failures"], 1)
            rows = {(row["case"], row["seed"]): row for row in result["runs"]
                    if row["model"] == MODELS[1]}
            self.assertEqual(rows["C9", 42]["output"], str(recovered))
            self.assertEqual(rows["C9", 42]["previous_attempt"]["output"], str(blocked))
            self.assertEqual(rows["C8", 43]["output"], str(retained))
            self.assertNotIn("previous_attempt", rows["C8", 43])

    def test_summary_requires_matching_completed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "formal"
            output = run_directory(root, MODELS[0], "C2", 42)
            output.mkdir(parents=True)
            state = StateStore.load(ROOT / "single_agent/examples" / SOURCES["C2"])
            StateStore.save(output / "final-state.json", state)
            (output / "run-report.json").write_text(json.dumps({
                "status": "COMPLETED", "final_state_fingerprint": "incorrect",
            }))
            result = summarize(root)
            self.assertEqual(result["runs"][0]["status"], "INVALID_CHECKPOINT")
            self.assertEqual(result["completed"], 0)

            (output / "run-report.json").write_text(json.dumps({
                "status": "COMPLETED", "final_state_fingerprint": state.fingerprint(),
                "model_calls": 2,
            }))
            result = summarize(root)
            self.assertEqual(result["completed"], 1)
            self.assertEqual(result["runs"][0]["generated"], 0)
            self.assertEqual(result["runs"][0]["exact_recall"], 0)
            self.assertEqual(result["methods"][MODELS[0]]["per_case"]["C2"]["model_calls"]["n"], 1)

    def test_refuses_existing_output_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory(root, MODELS[0], "C2", 42).mkdir()
            with self.assertRaises(FileExistsError):
                run_one(root, MODELS[0], "C2", 42)

    def test_full_budget_run_records_configuration_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def fake_run(executor, state, planner, **kwargs):
                self.assertEqual(kwargs["max_steps"], 50)
                self.assertEqual(kwargs["candidate_target"], 100)
                self.assertEqual(state.search.budget.tool_calls_remaining, 150)
                self.assertEqual(state.search.budget.remaining_iterations, 50)
                return AgentRunResult(state=state, steps=(), terminal=False)

            config = PlannerModelConfig(
                api_key="fake", transport="direct", temperature=1.0, top_p=1.0,
            )
            with patch.dict(os.environ, {}, clear=False), patch(
                "single_agent.exp6_benchmark.PlannerModelConfig.from_env", return_value=config
            ), patch("single_agent.exp6_benchmark.AgentExecutor.run", autospec=True,
                     side_effect=fake_run):
                report = run_one(root, MODELS[0], "C2", 42)
            output = run_directory(root, MODELS[0], "C2", 42)
            self.assertEqual(report["status"], "COMPLETED")
            self.assertEqual(report["stop_reason"], "PLANNER_STEP_LIMIT_REACHED")
            self.assertEqual(report["temperature"], 1.0)
            self.assertEqual(report["top_p"], 1.0)
            self.assertEqual(report["response_models"], [])
            self.assertEqual(StateStore.load(output / "final-state.json").fingerprint(),
                             report["final_state_fingerprint"])
            self.assertNotIn("fake", (output / "run-report.json").read_text())

    def test_planner_timeout_is_recorded_for_independent_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {
                "AMP_EXP6_PLANNER_TIMEOUT_SECONDS": "300", "AMP_EXP6_TIMEOUT_RETRY_LIMIT": "2",
            }), patch(
                "single_agent.exp6_benchmark.PlannerModelConfig.from_env",
                return_value=PlannerModelConfig(api_key="fake", transport="direct"),
            ), patch("single_agent.exp6_benchmark.AgentExecutor.run", autospec=True) as execute:
                execute.side_effect = lambda executor, state, planner, **kwargs: AgentRunResult(
                    state=state, steps=(), terminal=False,
                )
                report = run_one(root, DEEPSEEK_V4_MODELS[0], "C6", 42)
            self.assertEqual(report["timeout_seconds"], 300)
            self.assertEqual(report["timeout_retry_limit"], 2)
            self.assertEqual(report["timeout_retry_count"], 0)

    def test_audit_is_bound_to_current_state_before_each_planner_call(self) -> None:
        state = StateStore.load(ROOT / "single_agent/examples" / SOURCES["C2"])
        client = type("StubClient", (), {"state": None, "policy": None})()
        planner = AuditedHybridPlanner(LLMReasoner(client))
        with patch.object(HybridPlanner, "plan", return_value="decision"):
            self.assertEqual(planner.plan(state), "decision")
        self.assertIs(client.state, state)
        self.assertIsNotNone(client.policy)

    def test_policy_hint_applies_only_to_opted_in_open_model(self) -> None:
        state = StateStore.load(ROOT / "single_agent/examples" / SOURCES["C2"])
        client = Mock()
        client.complete_json.return_value = PlannerModelResult(payload={})
        planner = AuditedHybridPlanner(LLMReasoner(
            client, config=LLMReasonerConfig(schema_hint=True, policy_hint=True),
        ))
        with self.assertRaises(PlannerReasoningError):
            planner.reasoner.request(state, planner.policy(state))
        self.assertIn("policy.refinable_candidate_ids",
                      client.complete_json.call_args.kwargs["system_prompt"])

        client.complete_json.reset_mock()
        legacy = LLMReasoner(client)
        with self.assertRaises(PlannerReasoningError):
            legacy.request(state, planner.policy(state))
        self.assertNotIn("policy.refinable_candidate_ids",
                         client.complete_json.call_args.kwargs["system_prompt"])

    def test_conflicting_regions_trigger_policy_correction_not_run_failure(self) -> None:
        invalid = reasoner_payload()
        invalid["edit_strategy"]["exclude_regions"] = ["C_TERMINAL_HALF"]
        client = FakeModelClient([invalid, reasoner_payload()])
        planner = AuditedHybridPlanner(LLMReasoner(
            client, config=LLMReasonerConfig(max_attempts=2),
        ))

        decision = planner.plan(toy_state())

        self.assertEqual(decision.action.value, "DIVERSIFY")
        self.assertEqual(len(client.calls), 2)
        correction = json.loads(client.calls[1]["user_prompt"])["previous_policy_errors"]
        self.assertIn("cannot both include and exclude", correction[0])


if __name__ == "__main__":
    unittest.main()
