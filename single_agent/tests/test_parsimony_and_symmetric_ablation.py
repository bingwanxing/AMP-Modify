from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from single_agent.ablation_benchmark import (
    NoEvaluatorPolicyController,
    NoEvaluatorReasoner,
    NoEvaluatorScreeningTool,
    _no_evaluator_registry,
)
from single_agent.dynamic_budget import (
    DynamicBudgetAllocator,
    DynamicBudgetConfig,
    PHASE_OPTIMIZATION,
)
from single_agent.hybrid import ActionFormatter
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy, PlannerAction, PlannerConfig, RuleBasedPlanner
from single_agent.policy import PolicyController
from single_agent.proposal_benchmark import _candidate_from_operations
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig, PARSIMONY_SYSTEM_HINT
from single_agent.state import DesignState, TaskSpec
from single_agent.tests.helpers import evaluated_candidate, toy_state
from single_agent.tools import ToolContext
from single_agent.tools.amp import CandidateGenerationTool

ROOT = Path(__file__).resolve().parents[2]


class ParsimonyAndSymmetricAblationTests(unittest.TestCase):
    def test_q3_lipid_parsimony_ordering_prefers_linear_saturated_nterm(self) -> None:
        script = (
            "import json, os; from pathlib import Path; "
            "from single_agent.dynamic_budget import DynamicBudgetAllocator, DynamicBudgetConfig; "
            "from single_agent.modification_space import compile_generation_constraints, enumerate_operations; "
            "from single_agent.planner import EditStrategy; "
            "from single_agent.state import StateStore; "
            "case = Path('/workspace/jiayi/projects/amp_modification/amp_xiushi/case'); "
            "state = StateStore.load(case / 'q3_ikq_state.json'); "
            "ops = [op for op in enumerate_operations(compile_generation_constraints(state, EditStrategy(edit_types=('LIPIDATION',)))) if op['type'] == 'LIPIDATION']; "
            "alloc = DynamicBudgetAllocator(DynamicBudgetConfig(parsimony_mode=True)); "
            "ordered = alloc.order_operations_within_type(state, ops, ('LIPIDATION',)); "
            "assert all(op['attachment_site']['kind'] == 'N_TERMINUS' for op in ordered[:10]), ordered[:10]; "
            "first5 = [op['lipid_id'] for op in ordered[:5]]; "
            "assert first5 == ['OCTANOYL_C8', 'DECANOYL_C10', 'DODECANOYL_C12', 'TETRADECANOYL_C14', 'HEXADECANOYL_C16'], first5"
        )
        env = {
            **os.environ,
            "AMP_GENERATION_ASSETS_ROOT": str(ROOT / "experiments/q3_ikq/assets/generation"),
            "AMP_SMILES_TEMPLATE_PATH": str(ROOT / "experiments/q3_ikq/assets/structure_templates.q3.json"),
        }
        subprocess.check_call([sys.executable, "-c", script], cwd=ROOT, env=env)

    def test_aurein_canonical_parsimony_ordering_puts_anionic_neutralization_above_core_knockout(self) -> None:
        script = "\n".join([
            "from experiments.aurein_generation.run import initial_state",
            "from single_agent.dynamic_budget import DynamicBudgetAllocator, DynamicBudgetConfig",
            "from single_agent.modification_space import compile_generation_constraints, enumerate_operations",
            "from single_agent.planner import EditStrategy",
            "state = initial_state()",
            "ops = [op for op in enumerate_operations(compile_generation_constraints(state, EditStrategy())) if op['type'] == 'CANONICAL_RESIDUE_SUBSTITUTION']",
            "alloc = DynamicBudgetAllocator(DynamicBudgetConfig(parsimony_mode=True))",
            "ordered = alloc.order_operations_within_type(state, ops, ('CANONICAL_RESIDUE_SUBSTITUTION',))",
            "codes = [f\"{op['from_residue']}{op['position']}{op['to_residue']}\" for op in ordered]",
            "assert codes[:2] == ['D4A', 'E11A'], codes[:10]",
            "for w in ('L2A', 'F3A', 'I5A', 'I6A', 'K8A', 'I9A', 'F13A'):",
            "    assert codes.index(w) > 100, (w, codes.index(w))",
        ])
        env = {
            **os.environ,
            "AMP_GENERATION_ASSETS_ROOT": str(ROOT / "experiments/aurein_generation/assets/generation"),
        }
        subprocess.check_call([sys.executable, "-c", script], cwd=ROOT, env=env)

    def test_parsimony_gate_blocks_refine_until_min_slots_and_preserves_generate_cap(self) -> None:
        base = toy_state()
        base = replace(
            base,
            task=replace(
                base.task,
                generation_requirement=replace(
                    base.task.generation_requirement,
                    min_candidates=100,
                    desired_candidates=100,
                ),
            ),
        )
        constraints = compile_generation_constraints(
            base,
            EditStrategy(edit_types=base.task.hard_constraints.allowed_edit_types),
        )
        ops = enumerate_operations(constraints)
        by_type = {}
        for op in ops:
            by_type.setdefault(op["type"], op)
        selected_types = list(by_type)[:6]
        cands = []
        idx = 1
        for t in selected_types:
            for _ in range(3):
                cands.append(
                    replace(
                        evaluated_candidate(idx, objective_delta=0.2, qualified=True),
                        id=f"{t}_{idx}",
                        operations=(by_type[t],),
                    )
                )
                idx += 1
        state = base.with_candidates(cands, diversity=0.5, uncertainty=0.2)

        cfg = PlannerConfig(
            generate_budget=20,
            refine_budget=15,
            diversify_budget=20,
            parsimony_mode=True,
            single_edit_min_slots=70,
        )
        policy = PolicyController(cfg).evaluate(state)
        self.assertEqual(policy.dynamic_budget_allocation["phase"], PHASE_OPTIMIZATION)
        self.assertNotIn(PlannerAction.REFINE, policy.allowed_actions)
        self.assertEqual(policy.refinable_candidate_ids, ())
        self.assertEqual(policy.generation_budget_limits[PlannerAction.GENERATE.value], 20)

        # Now cross single_edit_min_slots (70) using extra single-edit candidates
        extra = [
            replace(
                evaluated_candidate(100 + k, objective_delta=0.1, qualified=True),
                id=f"EXTRA_{k}",
                operations=(by_type[selected_types[k % len(selected_types)]],),
            )
            for k in range(52)
        ]
        state_70 = base.with_candidates([*cands, *extra], diversity=0.5, uncertainty=0.2)
        policy_open = PolicyController(cfg).evaluate(state_70)
        self.assertIn(PlannerAction.REFINE, policy_open.allowed_actions)
        self.assertTrue(policy_open.refinable_candidate_ids)

    def test_symmetric_no_evaluator_transitions_phases_and_allows_refine_after_gate(self) -> None:
        base = toy_state()
        constraints = compile_generation_constraints(
            base,
            EditStrategy(edit_types=base.task.hard_constraints.allowed_edit_types),
        )
        by_type = {}
        for op in enumerate_operations(constraints):
            by_type.setdefault(op["type"], op)
        selected_types = list(by_type)[:6]
        unevaluated = [
            _candidate_from_operations(
                base,
                [by_type[selected_types[k % len(selected_types)]]],
                hypothesis_id="H1",
            )
            for k in range(72)
        ]
        # Make IDs unique even when reusing operations in toy test
        unevaluated = [
            replace(cand, id=f"UNEVAL_{idx}") for idx, cand in enumerate(unevaluated)
        ]
        state = base.with_candidates(unevaluated, diversity=0.5, uncertainty=0.2)

        cfg = PlannerConfig(
            generate_budget=20,
            refine_budget=15,
            diversify_budget=20,
            parsimony_mode=True,
            single_edit_min_slots=70,
        )
        ctrl = NoEvaluatorPolicyController(cfg, unrestricted_actions=True)
        policy = ctrl.evaluate(state)
        self.assertEqual(policy.dynamic_budget_allocation["phase"], PHASE_OPTIMIZATION)
        self.assertNotIn(PlannerAction.VERIFY, policy.allowed_actions)
        self.assertIn(PlannerAction.REFINE, policy.allowed_actions)
        self.assertEqual(len(policy.refinable_candidate_ids), 72)

        # Verify CandidateGenerationTool can execute REFINE on an unevaluated 1-edit source
        decision = replace(
            RuleBasedPlanner(cfg).plan(state),
            action=PlannerAction.REFINE,
            active_hypothesis_id="H1",
            generation_budget=3,
            edit_strategy=EditStrategy(
                source_candidate_id="UNEVAL_0",
                edit_types=("D_AMINO_ACID_SUBSTITUTION",),
            ),
        )
        b_cfg = DynamicBudgetConfig(parsimony_mode=True, single_edit_min_slots=70)
        tool_result = CandidateGenerationTool(budget_config=b_cfg).run(
            ToolContext(state, decision, "H1")
        )
        self.assertEqual(tool_result.status, "SUCCESS")
        self.assertTrue(
            all(len(item["operations"]) == 2 for item in tool_result.payload["candidates"])
        )

    def test_parsimony_reasoner_and_unrestricted_no_evaluator_prompt(self) -> None:
        r_cfg = LLMReasonerConfig(parsimony_prompt=True)
        reasoner = NoEvaluatorReasoner(
            object(), config=r_cfg, unrestricted_actions=True
        )
        self.assertIn("REFINE", reasoner.SYSTEM_PROMPT)
        self.assertIn("VERIFY is not available", reasoner.SYSTEM_PROMPT)
        self.assertIn("Parsimony", PARSIMONY_SYSTEM_HINT)


if __name__ == "__main__":
    unittest.main()
