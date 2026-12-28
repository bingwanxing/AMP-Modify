"""Unit tests for the 10-case combined closed-pool sequential discovery benchmark."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from experiments.aurein_sequential.dataset import DEFAULT_AUREIN_DIR
from experiments.sequential_10cases.analyze import _combinatorial_null_case, analyze_10case_run
from experiments.sequential_10cases.dataset import audit_10case_no_leakage
from experiments.sequential_10cases.run import (
    build_user_prompt,
    prepare_run,
    run_experiment,
    run_preflight,
)
from single_agent.model_client import PlannerModelConfig, PlannerModelResult


class _ThreadSafeFakeClient:
    """Thread-safe fake StructuredModelClient for parallel 10-case runner tests."""

    def __init__(self, config: PlannerModelConfig, prompts_seen: list[dict], lock: threading.Lock) -> None:
        self.config = config
        self.prompts_seen = prompts_seen
        self.lock = lock

    def complete_json(self, *, system_prompt, user_prompt, schema, schema_name):
        if schema_name == "sequential_10cases_preflight":
            return PlannerModelResult(
                payload={"ok": True},
                response_id="fake-preflight",
                response_model="fake-gpt-5.6-sol",
                usage={"total_tokens": 10},
            )
        req = json.loads(user_prompt)
        with self.lock:
            self.prompts_seen.append(
                {
                    "seed": self.config.seed,
                    "case_id": req["case_id"],
                    "round": req["round"],
                    "feedback_mode": req["feedback_mode"],
                    "prior_rounds": req["prior_rounds"],
                    "remaining_ids": [c["candidate_id"] for c in req["remaining_candidates"]],
                    "raw_user_prompt": user_prompt,
                }
            )
        remaining = req["remaining_candidates"]
        pick = remaining[0]["candidate_id"] if req["feedback_mode"] == "frozen_holdout_evaluator" else remaining[-1]["candidate_id"]
        return PlannerModelResult(
            payload={
                "diagnosis": f"case {req['case_id']} round {req['round']} diagnosis",
                "active_hypothesis": "considering D4A vs E11A or stereoisomer chirality",
                "selected_candidate_id": pick,
                "selection_rationale": f"selected {pick}",
            },
            response_id=f"fake-{self.config.seed}-{req['case_id']}-{req['round']}",
            response_model="fake-gpt-5.6-sol",
            usage={"total_tokens": 120},
        )


class Sequential10CasesTests(unittest.TestCase):
    def _base_config(self) -> PlannerModelConfig:
        return PlannerModelConfig(
            model="gpt-5.6-sol",
            transport="direct",
            api_key="test-key-not-real",
            base_url="https://babelark.ai/v1",
        )

    def test_prepare_10cases_leakage_oof_parity_and_descriptors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "prep10"
            summary = prepare_run(out, base_config=self._base_config())
            self.assertEqual(summary["case_count"], 10)
            self.assertEqual(summary["total_candidates"], 108)

            pools = json.loads((out / "planner_pools.json").read_text(encoding="utf-8"))
            scores = json.loads((out / "private" / "evaluator_scores.json").read_text(encoding="utf-8"))["scores"]
            truth = json.loads((out / "private" / "mic_truth.json").read_text(encoding="utf-8"))["truth"]
            blocklist = json.loads((DEFAULT_AUREIN_DIR / "holdout_blocklist.json").read_text(encoding="utf-8"))
            config = json.loads((out / "frozen_config.json").read_text(encoding="utf-8"))

            self.assertEqual(len(pools["cases"]), 10)
            self.assertEqual(len(scores), 108)
            self.assertEqual(len(truth), 108)
            self.assertEqual(config["max_output_tokens"], 4096)
            self.assertEqual(len(config["evaluator_checkpoints_sha256"]), 7)  # 5 Aurein + 2 v2 routed folds
            audit_10case_no_leakage(pools, scores, blocklist)

            # Verify Pep05 D-amino-acid case exposes nonzero delta_r_chiral_centers via RDKit.
            pep_case = next(c for c in pools["cases"] if c["case_id"] == "B-47a345815d8c")
            deltas_r = [cand["delta_vs_parent"]["delta_r_chiral_centers"] for cand in pep_case["candidates"]]
            self.assertTrue(any(d > 0 for d in deltas_r))

            # Verify user prompts have zero leakage.
            for c in pools["cases"]:
                order = config["candidate_orders"][f"42:{c['case_id']}"]
                p = build_user_prompt(c, order, round_number=1, arm_history=[], feedback_enabled=True)
                self.assertNotIn("KR-12", p)
                self.assertNotIn("Aurein", p)
                self.assertNotIn("p_improve", p)

    def test_parallel_mock_run_checkpoint_resume_and_tamper_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run10"
            cfg = self._base_config()
            prepare_run(out, seeds=(42, 43, 44), base_config=cfg)
            prompts_seen: list[dict] = []
            seen_lock = threading.Lock()
            factory = lambda c: _ThreadSafeFakeClient(c, prompts_seen, seen_lock)

            pre = run_preflight(out, base_config=cfg, client_factory=factory)
            self.assertEqual(pre["status"], "passed")

            # Simulate partial progress: run seed 42 only via config override? Better: run full, then verify resume
            # by removing LOCKED.json & trajectories while keeping checkpoints and ensuring 0 extra API calls!
            lock = run_experiment(out, parallel=4, base_config=cfg, client_factory=factory)
            self.assertEqual(lock["status"], "LOCKED")
            self.assertEqual(lock["trajectory_pairs"], 30)
            self.assertEqual(lock["request_count"], 210)
            self.assertEqual(len(prompts_seen), 210)

            # Check feedback isolation on all 210 calls.
            no_fb = [p for p in prompts_seen if p["feedback_mode"] == "none"]
            fb = [p for p in prompts_seen if p["feedback_mode"] == "frozen_holdout_evaluator"]
            self.assertEqual(len(no_fb), 120)  # 30 shared R1 + 90 no_evaluator R2-R4
            self.assertEqual(len(fb), 90)      # 90 full_agent R2-R4
            for p in no_fb:
                self.assertNotIn("p_improve", p["raw_user_prompt"])
                self.assertNotIn("objective_delta", p["raw_user_prompt"])
            for p in fb:
                self.assertEqual(len(p["prior_rounds"]), p["round"] - 1)
                for prev in p["prior_rounds"]:
                    self.assertIsNotNone(prev["evaluator_feedback"])

            # Verify checkpoint resume when LOCKED.json is absent: 0 additional API calls should be made.
            (out / "LOCKED.json").unlink()
            prompts_before_resume = len(prompts_seen)
            lock2 = run_experiment(out, parallel=4, base_config=cfg, client_factory=factory)
            self.assertEqual(len(prompts_seen), prompts_before_resume)
            self.assertEqual(lock2["trajectory_pairs"], 30)

            analysis = analyze_10case_run(out)
            self.assertTrue((out / "REPORT.md").is_file())
            self.assertTrue((out / "metrics_by_budget.csv").is_file())
            self.assertTrue((out / "case_summary_b4.csv").is_file())
            self.assertEqual(len(analysis["per_case"]), 10)

            # Tamper detection before opening truth.
            traj_path = out / "full_agent_trajectories.jsonl"
            traj_path.write_text(traj_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                analyze_10case_run(out)

    def test_hierarchical_and_stratified_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "agg10"
            cfg = self._base_config()
            prepare_run(out, seeds=(42, 43, 44), base_config=cfg)
            factory = lambda c: _ThreadSafeFakeClient(c, [], threading.Lock())
            run_preflight(out, base_config=cfg, client_factory=factory)
            run_experiment(out, parallel=4, base_config=cfg, client_factory=factory)
            analysis = analyze_10case_run(out)

            per_case = analysis["per_case"]
            low = [c for c in per_case if c["stratum"] == "low_positive_stratum"]
            high = [c for c in per_case if c["stratum"] == "high_positive_stratum"]
            self.assertEqual(len(low), 5)
            self.assertEqual(len(high), 5)

            # Verify exact combinatorial subset counts for N=6 and N=18.
            pools = json.loads((out / "planner_pools.json").read_text(encoding="utf-8"))
            truth = json.loads((out / "private" / "mic_truth.json").read_text(encoding="utf-8"))["truth"]
            c_n6 = next(c for c in pools["cases"] if len(c["candidates"]) == 6)
            c_n18 = next(c for c in pools["cases"] if len(c["candidates"]) == 18)
            ids6 = [x["candidate_id"] for x in c_n6["candidates"]]
            ids18 = [x["candidate_id"] for x in c_n18["candidates"]]
            _, sum6 = _combinatorial_null_case(ids6, {cid: truth[f"{c_n6['case_id']}::{cid}"] for cid in ids6})
            _, sum18 = _combinatorial_null_case(ids18, {cid: truth[f"{c_n18['case_id']}::{cid}"] for cid in ids18})
            self.assertEqual(sum6[4]["subset_count"], 15)
            self.assertEqual(sum18[4]["subset_count"], 3060)

            # Verify family_equal_weight matches manual parent->family mean for uniform_random_exact B=4.
            by_fam_parent: dict[str, dict[str, list[float]]] = {}
            for c in per_case:
                val = c["methods"]["uniform_random_exact"]["by_budget"][4]["mean_minus_delta_log2_mic"]
                by_fam_parent.setdefault(c["parent_family_id"], {}).setdefault(c["parent_id"], []).append(val)
            fam_means = [
                sum(sum(vals) / len(vals) for vals in parents.values()) / len(parents)
                for parents in by_fam_parent.values()
            ]
            expected_fam_eq = sum(fam_means) / len(fam_means)
            actual_fam_eq = analysis["aggregations"]["family_equal_weight"]["uniform_random_exact"]["by_budget"][4]["mean_minus_delta_log2_mic"]
            self.assertAlmostEqual(actual_fam_eq, expected_fam_eq, places=10)


if __name__ == "__main__":
    unittest.main()
