"""Unit tests for the Aurein 1.2 closed-pool sequential discovery benchmark."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.aurein_sequential.analyze import analyze_run
from experiments.aurein_sequential.dataset import (
    CASE_ID,
    DEFAULT_AUREIN_DIR,
    DEFAULT_JIAYIFILTER_DIR,
    audit_no_leakage,
    seed_candidate_orders,
)
from experiments.aurein_sequential.run import (
    build_user_prompt,
    prepare_run,
    run_experiment,
    run_preflight,
)
from single_agent.model_client import PlannerModelConfig, PlannerModelResult


class _FakeModelClient:
    """Deterministic fake StructuredModelClient for offline end-to-end verification."""

    def __init__(self, config: PlannerModelConfig, prompts_seen: list[dict]) -> None:
        self.config = config
        self.prompts_seen = prompts_seen

    def complete_json(self, *, system_prompt, user_prompt, schema, schema_name):
        if schema_name == "aurein_sequential_preflight":
            return PlannerModelResult(
                payload={"ok": True},
                response_id="fake-preflight",
                response_model="fake-gpt-5.6-sol",
                usage={"total_tokens": 10},
            )
        req = json.loads(user_prompt)
        self.prompts_seen.append(
            {
                "seed": self.config.seed,
                "round": req["round"],
                "feedback_mode": req["feedback_mode"],
                "prior_rounds": req["prior_rounds"],
                "remaining_ids": [c["candidate_id"] for c in req["remaining_candidates"]],
                "raw_user_prompt": user_prompt,
            }
        )
        # Pick deterministically from remaining_candidates depending on feedback availability.
        remaining = req["remaining_candidates"]
        if req["feedback_mode"] == "frozen_holdout_evaluator":
            pick = remaining[0]["candidate_id"]
        else:
            pick = remaining[-1]["candidate_id"]
        return PlannerModelResult(
            payload={
                "diagnosis": f"round {req['round']} diagnosis",
                "active_hypothesis": f"hypothesis at round {req['round']} considering D4A vs E11A",
                "selected_candidate_id": pick,
                "selection_rationale": f"selected {pick}",
            },
            response_id=f"fake-resp-{self.config.seed}-{req['round']}",
            response_model="fake-gpt-5.6-sol",
            usage={"total_tokens": 100},
        )


class AureinSequentialTests(unittest.TestCase):
    def _base_config(self) -> PlannerModelConfig:
        return PlannerModelConfig(
            model="gpt-5.6-sol",
            transport="direct",
            api_key="test-key-not-real",
            base_url="https://babelark.ai/v1",
        )

    def test_prepare_anti_leakage_and_structure_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run1"
            summary = prepare_run(out, base_config=self._base_config())
            self.assertEqual(summary["case_id"], CASE_ID)
            self.assertEqual(summary["candidate_count"], 11)

            pool = json.loads((out / "planner_pool.json").read_text(encoding="utf-8"))
            scores = json.loads((out / "private" / "evaluator_scores.json").read_text(encoding="utf-8"))
            truth = json.loads((out / "private" / "mic_truth.json").read_text(encoding="utf-8"))
            blocklist = json.loads((DEFAULT_AUREIN_DIR / "holdout_blocklist.json").read_text(encoding="utf-8"))
            search_case = json.loads((DEFAULT_AUREIN_DIR / "search_case.json").read_text(encoding="utf-8"))
            config = json.loads((out / "frozen_config.json").read_text(encoding="utf-8"))

            self.assertEqual(pool["parent"]["isomeric_smiles"], search_case["task"]["parent_chemical_context"]["isomeric_smiles"])
            self.assertEqual(len({c["isomeric_smiles"] for c in pool["candidates"]}), 11)
            self.assertEqual(len(scores["scores"]), 11)
            self.assertEqual(len(truth["truth"]), 11)
            self.assertEqual(config["max_output_tokens"], 4096)

            audit_no_leakage(pool, blocklist, scores["scores"])

            # Verify Aurein checkpoints recorded and distinct from default jiayifilter checkpoints.
            self.assertEqual(len(config["evaluator_checkpoints_sha256"]), 5)
            for name, h in config["evaluator_checkpoints_sha256"].items():
                default_ckpt = DEFAULT_JIAYIFILTER_DIR / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / name
                if default_ckpt.is_file():
                    from experiments.aurein_sequential.dataset import sha256_file
                    self.assertNotEqual(h, sha256_file(default_ckpt))

            # Verify user prompts built from planner_pool contain zero leakage.
            order = config["candidate_orders"]["42"]
            prompt = build_user_prompt(pool, order, round_number=1, arm_history=[], feedback_enabled=True)
            self.assertNotIn("D4A", prompt)
            self.assertNotIn("Aurein", prompt)
            self.assertNotIn("p_improve", prompt)

    def test_seed_candidate_ordering_determinism(self) -> None:
        ids = [f"C-{i:012d}" for i in range(11)]
        o1 = seed_candidate_orders(ids, seeds=(42, 43, 44))
        o2 = seed_candidate_orders(list(reversed(ids)), seeds=(42, 43, 44))
        self.assertEqual(o1, o2)
        self.assertNotEqual(o1["42"], o1["43"])
        self.assertNotEqual(o1["43"], o1["44"])
        self.assertNotEqual(o1["42"], o1["44"])

    def test_mocked_sequential_run_lock_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_mock"
            cfg = self._base_config()
            prepare_run(out, base_config=cfg)
            prompts_seen: list[dict] = []
            factory = lambda c: _FakeModelClient(c, prompts_seen)

            pre = run_preflight(out, base_config=cfg, client_factory=factory)
            self.assertEqual(pre["status"], "passed")
            lock = run_experiment(out, base_config=cfg, client_factory=factory)
            self.assertEqual(lock["status"], "LOCKED")
            self.assertEqual(lock["request_count"], 21)

            # Check feedback isolation across all 21 recorded prompts.
            no_fb_prompts = [p for p in prompts_seen if p["feedback_mode"] == "none"]
            fb_prompts = [p for p in prompts_seen if p["feedback_mode"] == "frozen_holdout_evaluator"]
            self.assertEqual(len(no_fb_prompts), 12)  # 3 shared R1 + 3*3 no_evaluator R2-R4
            self.assertEqual(len(fb_prompts), 9)      # 3*3 full_agent R2-R4
            for p in no_fb_prompts:
                self.assertNotIn("p_improve", p["raw_user_prompt"])
                self.assertNotIn("objective_delta", p["raw_user_prompt"])
            for p in fb_prompts:
                self.assertEqual(len(p["prior_rounds"]), p["round"] - 1)
                for prev in p["prior_rounds"]:
                    self.assertIsNotNone(prev["evaluator_feedback"])
                    self.assertNotIn(prev["selected_candidate_id"], p["remaining_ids"])

            analysis = analyze_run(out)
            self.assertTrue((out / "REPORT.md").is_file())
            self.assertTrue((out / "metrics_by_budget.csv").is_file())
            self.assertTrue((out / "analysis.json").is_file())
            self.assertIn("full_agent", analysis["methods"])

            # Tamper with locked trajectory and verify analyze_run refuses before reading truth.
            traj_path = out / "full_agent_trajectories.jsonl"
            traj_path.write_text(traj_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                analyze_run(out)

    def test_exact_combinatorial_baselines_and_static_evaluator_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_exact"
            cfg = self._base_config()
            prepare_run(out, base_config=cfg)
            factory = lambda c: _FakeModelClient(c, [])
            run_preflight(out, base_config=cfg, client_factory=factory)
            run_experiment(out, base_config=cfg, client_factory=factory)
            analysis = analyze_run(out)

            rand_b2 = analysis["methods"]["uniform_random_exact"]["by_budget"][2]
            self.assertEqual(rand_b2["subset_count"], 55)
            self.assertAlmostEqual(rand_b2["hypergeom_pmf_improve_hits"]["2"], 1.0 / 55.0, places=10)
            self.assertAlmostEqual(rand_b2["worsen_rate_mean"], 7.0 / 11.0, places=10)

            truth = json.loads((out / "private" / "mic_truth.json").read_text(encoding="utf-8"))["truth"]
            expected_pool_mean = sum(float(v["minus_delta_log2_mic"]) for v in truth.values()) / 11.0
            self.assertAlmostEqual(rand_b2["mean_minus_delta_log2_mic_mean"], expected_pool_mean, places=10)

            static_delta = analysis["methods"]["evaluator_static_top_b_delta"]
            self.assertEqual(static_delta["ranked_variants"][:4], ["D4A", "K8A", "S12A", "E11A"])
            self.assertEqual(static_delta["by_budget"][3]["true_improve_hits"], 1)
            self.assertEqual(static_delta["by_budget"][3]["worsen_count"], 1)
            self.assertEqual(static_delta["by_budget"][4]["true_improve_hits"], 2)


if __name__ == "__main__":
    unittest.main()
