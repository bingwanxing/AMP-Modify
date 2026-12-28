"""Canonical profile isolation, exact chemistry and cross-seed parallel scheduling."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.aurein_generation.run import initial_state, make_candidate, run, SEEDS
from generation.combiner import CombinationValidationError, normalize_operations
from generation.validator import GenerationRuleValidator
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy, RuleBasedPlanner, PlannerAction
from single_agent.tools.amp import CandidateGenerationTool, ToolContext, _candidate_violations
from smiles.compiler import CandidateStructureCompiler

KIND='CANONICAL_RESIDUE_SUBSTITUTION'

class AureinGenerationTests(unittest.TestCase):
    def test_default_registry_still_has_twenty_types(self):
        env=dict(os.environ)
        env.pop('AMP_GENERATION_ASSETS_ROOT',None)
        result=subprocess.check_output([sys.executable,'-c',
            'from generation.validator import GenerationRuleValidator; from single_agent.modification_space import operation_types; assert len(GenerationRuleValidator().modification_types)==20; assert len(operation_types())==20'],env=env,text=True)
        self.assertEqual(result,'')

    def test_full_substitution_space_and_invalid_operations(self):
        state=initial_state()
        legal=enumerate_operations(compile_generation_constraints(state,EditStrategy()))
        canonical=[op for op in legal if op['type']==KIND]
        self.assertEqual(len(canonical),13*19)
        self.assertEqual(len({(op['position'],op['to_residue']) for op in canonical}),247)
        for to,position,source in [('D',4,'D'),('A',4,'E'),('X',4,'D'),('A',14,'D')]:
            with self.assertRaises(CombinationValidationError):
                normalize_operations(GenerationRuleValidator(),state.task.source_sequence,
                    [{'type':KIND,'position':position,'from_residue':source,'to_residue':to}],max_operations=2)

    def test_two_substitutions_preserve_inherited_terminus_and_conflicts(self):
        state=initial_state();compiler=CandidateStructureCompiler()
        ops=[{'type':KIND,'position':4,'from_residue':'D','to_residue':'A'},
             {'type':KIND,'position':11,'from_residue':'E','to_residue':'R'}]
        candidate=make_candidate(state,ops)
        self.assertEqual(candidate.sequence,'GLFAIIKKIARSF')
        self.assertEqual(_candidate_violations(state,candidate),[])
        structure=compiler.compile_with_parent_context(state.task.source_sequence,ops,state.task.parent_chemical_context.to_dict())
        self.assertEqual(structure,compiler.compile_operations(candidate.sequence,[{'type':'C_TERMINAL_AMIDATION'}]))
        with self.assertRaises(CombinationValidationError):
            make_candidate(state,[ops[0],{'type':KIND,'position':4,'from_residue':'D','to_residue':'R'}])

    def test_inherited_amidation_cannot_be_proposed_again(self):
        state=initial_state()
        from smiles.compiler import StructureCompilationError
        with self.assertRaises(StructureCompilationError):
            CandidateStructureCompiler().compile_with_parent_context(
                state.task.source_sequence,[{'type':'C_TERMINAL_AMIDATION'}],
                state.task.parent_chemical_context.to_dict())

    def test_native_generation_emits_real_sequences_not_parent_placeholders(self):
        state=initial_state()
        state=replace(state,task=replace(state.task,hard_constraints=replace(state.task.hard_constraints,allowed_edit_types=(KIND,))))
        decision=replace(RuleBasedPlanner().plan(state),action=PlannerAction.GENERATE,
            active_hypothesis_id='H1',generation_budget=20,edit_strategy=EditStrategy(edit_types=(KIND,)))
        result=CandidateGenerationTool().run(ToolContext(state,decision,'H1'))
        self.assertTrue(result.payload['candidates'])
        from single_agent.state import Candidate
        for raw in result.payload['candidates']:
            candidate=Candidate.from_dict(raw)
            self.assertNotEqual(candidate.sequence,candidate.parent)
            self.assertEqual(_candidate_violations(state,candidate),[])

    def test_ten_seeds_launch_before_waiting_for_seed_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);started=[]
            class Process:
                def __init__(self,cmd,**kwargs):
                    self.seed=int(cmd[cmd.index('--seed')+1]);self.pid=100+self.seed
                    started.append(self.seed)
                def poll(self):
                    self_test.assertEqual(len(started),10)
                    path=output/f'seed{self.seed}/run-report.json'
                    path.write_text(json.dumps({'status':'COMPLETED','seed':self.seed}))
                    return 0
            self_test=self
            with patch('experiments.aurein_generation.run.verify'),patch('experiments.aurein_generation.run.subprocess.Popen',Process),patch('experiments.aurein_generation.run.report_results'):
                run(output,10)
            self.assertEqual(started,SEEDS)
            self.assertEqual(json.loads((output/'summary.json').read_text())['status_counts'],{'COMPLETED':10})

if __name__=='__main__':unittest.main()
