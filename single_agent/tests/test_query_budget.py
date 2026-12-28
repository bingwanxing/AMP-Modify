"""Check causal information flow, split isolation, global budgets, and crash recovery."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import pandas as pd

from experiments.query_budget.analyze import analyze_run, paired_pvalue
from experiments.query_budget.dataset import audit_split, audit_structure_aliases, build_aurein_dataset, build_dataset
from experiments.query_budget.run import (
    apply_queries, arm_groups, build_prompt, empty_state, prepare_run,
    run_experiment, run_preflight, validate_response, verify_inputs,
)
from single_agent.model_client import PlannerModelConfig, PlannerModelResult


def fixture_data(count=2):
    cases=[]; scores={}; truth={}; series=[]; routes=[]
    for i in range(count):
        case_id=f'Q-{i}'
        candidates=[]
        for j in range(6):
            cid=f'C-{i}-{j}'
            candidates.append(dict(candidate_id=cid,sequence_anchor='AKAK',isomeric_smiles='C'*(j+2),
                                   modification_class='SUBSTITUTION',rdkit_descriptors={},delta_vs_parent={}))
            ps=(.1+j*.1,.8-j*.1,.1)
            scores[f'{case_id}::{cid}']=dict(candidate_id=cid,p_improve=ps[0],p_neutral=ps[1],p_worsen=ps[2],
                                           objective_delta=ps[0]-ps[2],predicted_direction='improve' if j>=4 else 'neutral')
            delta=-2. if j>=4 else 1. if j==0 else 0.
            truth[f'{case_id}::{cid}']=dict(candidate_id=cid,display_label=f'entity_{i}_{j}',delta_log2_mic=delta,
                                          minus_delta_log2_mic=-delta,improved=delta<=-1,worsened=delta>=1,neutral=-1<delta<1)
        cases.append(dict(case_id=case_id,parent_id=f'P-{i}',parent_family_id=f'F-{i}',target_family='TEST_FAMILY',
                          objective={'property':'antimicrobial_activity','direction':'improve'},
                          parent={'sequence_anchor':'AKAK','isomeric_smiles':'C'},candidates=candidates))
        series.append(dict(case_id=case_id,included=True,spearman_rho=.7))
        routes.append(dict(case_id=case_id,source_peptide_id=i,outer_test_fold=i))
    return dict(cases=cases,scores=scores,truth=truth,
                audit=dict(selection_scope='retrospective outcome-conditioned test',series=series,routes=routes))


class FakeClient:
    def __init__(self,config,seen,lock,fail_select=None):
        self.config=config; self.seen=seen; self.lock=lock; self.fail_select=fail_select

    def complete_json(self,*,system_prompt,user_prompt,schema,schema_name):
        if schema_name=='query_budget_preflight':
            return PlannerModelResult(payload={'ok':True},response_model='fake')
        p=json.loads(user_prompt)
        if p['stage']=='select' and p['feedback_enabled'] and self.fail_select is not None and self.fail_select[0]:
            self.fail_select[0]=False
            raise RuntimeError('simulated process interruption after durable inspect')
        with self.lock: self.seen.append(p)
        result=dict(diagnosis='structure assessment',active_hypothesis='preserve charge and backbone',rationale='compare structures')
        if p['stage']=='inspect':
            result['inspect_candidate_ids']=p['eligible_inspect_ids'][:p['max_inspect_candidates']]
        else:
            remaining=[c['candidate_id'] for c in p['remaining_candidates']]
            scores={s['candidate_id']:s['objective_delta'] for s in p.get('evaluator_feedback',[])}
            result['selected_candidate_id']=max(remaining,key=lambda cid:scores.get(cid,-2)) if scores else remaining[-1]
        return PlannerModelResult(payload=result,response_model='fake',response_id='fake-id',usage={'total_tokens':100})


class QueryBudgetTests(unittest.TestCase):
    def config(self):
        return PlannerModelConfig(model='gpt-5.6-sol',transport='direct',api_key='fake',base_url='https://babelark.ai/v1')

    def test_aurein_named_pool_holdout_scores_and_three_distinct_budgets(self):
        data=build_aurein_dataset()
        self.assertEqual(len(data['cases']),1)
        case=data['cases'][0]
        self.assertEqual(case['target_family'],'Enterobacteriaceae')
        self.assertEqual(len(case['candidates']),11)
        self.assertEqual(set(arm_groups(case)),{'no_evaluator','full_q3','full_q6','full_q11'})
        self.assertEqual(sum(t['improved'] for t in data['truth'].values()),2)
        self.assertEqual(sum(t['worsened'] for t in data['truth'].values()),7)
        self.assertEqual(data['audit']['evaluator_mode'],'dedicated_aurein_star_holdout_5fold_seed20260729')
        for score in data['scores'].values():
            self.assertNotIn('delta_log2_mic',score)
        text=json.dumps(data['cases'])
        for forbidden in ('Aurein','D4A','E11A','p_improve','delta_log2','source_peptide_id'):
            self.assertNotIn(forbidden,text)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'aurein'
            cfg=self.config(); seen=[]; mutex=threading.Lock()
            prepare_run(out,dataset='aurein',seeds=(42,),base_config=cfg)
            frozen=json.loads((out/'frozen_config.json').read_text())
            self.assertEqual(frozen['expected_formal_calls'],32)
            self.assertEqual(frozen['dataset_mode'],'aurein')
            self.assertEqual(frozen['total_candidates'],11)
            factory=lambda c:FakeClient(c,seen,mutex)
            lock=run_experiment(out,base_config=cfg,client_factory=factory,parallel=1)
            self.assertEqual(lock['request_count'],32)
            analysis=analyze_run(out)
            self.assertEqual(analysis['same_execution_aliases'],[])
            self.assertEqual(analysis['per_case'][0]['methods']['full_budget_all']['effective_query_budget'],11)
            self.assertEqual(analysis['paired_comparisons'][0]['independent_families'],1)
            report=(out/'REPORT.md').read_text()
            self.assertIn('N=11',report)
            self.assertIn('star-holdout',report)
            self.assertNotIn('两个池均',report)
            self.assertEqual(len(analysis['per_case'][0]['methods']['full_budget_3']['per_seed'][0]['selected_labels']),4)

    def test_real_cohort_strict_criteria_and_joint_test_only_routes(self):
        data=build_dataset()
        self.assertEqual(len(data['cases']),0)
        screened=[r for r in data['audit']['series'] if r.get('entity_key_test_only')]
        self.assertEqual({(r['source_peptide_id'],r['target_family']) for r in screened},
                         {(900000000,'Pseudomonadaceae'),(900000017,'other Gram-negative')})
        for record in screened:
            self.assertGreater(record['spearman_rho'],.3)
            self.assertGreaterEqual(record['improve_rate'],.2)
            self.assertLessEqual(record['improve_rate'],.6)
            self.assertIn('exact_structure_aliases_not_test_only',record['reasons'])
            self.assertEqual(record['joint_test_only_folds_including_structure_aliases'],[])
            self.assertTrue(record['exact_structure_alias_overlaps'])
        self.assertEqual(data['scores'],{})
        self.assertEqual(data['truth'],{})

    def test_equal_structures_with_different_keys_and_serializations_are_rejected(self):
        entities=pd.DataFrame(dict(peptide_id=[1,2,3],chemical_entity_key=['public-key','train-key','different-structure'],
                                   representative_isomeric_smiles=['CCO','OCC','COC'],
                                   representative_molecular_formula=['C2H6O']*3)).set_index('peptide_id')
        splits=pd.DataFrame(dict(chemical_entity_key=['public-key','train-key','different-structure'],split=['test','train','train']))
        overlaps=audit_structure_aliases(entities,['CCO'],splits)
        self.assertEqual([r['peptide_id'] for r in overlaps],[2])
        self.assertEqual(overlaps[0]['splits'],['train'])

    def test_no_eligible_pool_fails_before_preparing_or_requesting(self):
        data=fixture_data(0)
        with tempfile.TemporaryDirectory() as tmp, patch('experiments.query_budget.dataset.build_dataset',return_value=data):
            out=Path(tmp)/'rejected'
            with self.assertRaisesRegex(ValueError,'no series satisfies'):
                prepare_run(out,base_config=self.config())
            self.assertFalse(out.exists())

    def test_entity_alias_and_pair_contamination_rejected(self):
        entities=pd.DataFrame({'chemical_entity_key':['p','c'],'split':['test','test']})
        pairs=pd.DataFrame(dict(pair_id=['pair'],parent_entity=['p'],modified_entity=['c'],split=['test'],
                                pair_quality=['A'],pair_model_ready=[True]))
        audit_split('p',['c'],['pair'],entities,pairs)
        contaminated=pd.concat([entities,pd.DataFrame({'chemical_entity_key':['c'],'split':['train']})])
        with self.assertRaisesRegex(ValueError,'entity_not_test_only'):
            audit_split('p',['c'],['pair'],contaminated,pairs)
        changed=pairs.copy(); changed.loc[0,'split']='val'
        with self.assertRaisesRegex(ValueError,'matching_pairs_not_test_only'):
            audit_split('p',['c'],['pair'],entities,changed)

    def test_global_budget_no_round_quota_and_no_free_feedback(self):
        data=fixture_data(1); case=data['cases'][0]; ids=[c['candidate_id'] for c in case['candidates']]
        state=empty_state(case,42,'full_q6','config')
        apply_queries(state,ids,case,data['scores'],6) # All six allowed in round 1.
        self.assertEqual(len(state['queries']),6)
        with self.assertRaisesRegex(ValueError,'already selected or already queried'):
            apply_queries(state,[ids[0]],case,data['scores'],6)
        other=empty_state(case,42,'full_q3','config')
        with self.assertRaisesRegex(ValueError,'budget exceeded'):
            apply_queries(other,ids[:4],case,data['scores'],3)
        other['selected_ids']=[ids[0]]
        with self.assertRaisesRegex(ValueError,'already selected'):
            apply_queries(other,[ids[0]],case,data['scores'],3)
        baseline=empty_state(case,42,'no_evaluator','config')
        with self.assertRaises(ValueError): apply_queries(baseline,[ids[1]],case,data['scores'],0)
        p=build_prompt(case,ids,baseline,stage='inspect',budget=0)
        self.assertNotIn('evaluator_feedback',p)
        self.assertNotIn('p_improve',json.dumps(p))
        self.assertEqual(len(arm_groups(case)),3)
        larger={**case,'candidates':case['candidates']+[{'candidate_id':'extra1'},{'candidate_id':'extra2'}]}
        self.assertEqual(set(arm_groups(larger)),{'no_evaluator','full_q3','full_q6','full_q8'})
        saved=empty_state(case,42,'full_q3','config')
        apply_queries(saved,[],case,data['scores'],3)
        saved['selected_ids']=[ids[0]]
        apply_queries(saved,ids[1:4],case,data['scores'],3)
        self.assertEqual({q['round'] for q in saved['queries']},{2})

    def test_parallel_run_aliases_costs_isolation_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp, patch('experiments.query_budget.dataset.build_dataset',return_value=fixture_data()):
            out=Path(tmp)/'run'; cfg=self.config(); seen=[]; mutex=threading.Lock()
            prepare_run(out,base_config=cfg)
            factory=lambda c:FakeClient(c,seen,mutex)
            run_preflight(out,base_config=cfg,client_factory=factory)
            locked=run_experiment(out,base_config=cfg,client_factory=factory,parallel=2)
            self.assertEqual(locked['request_count'],144)
            self.assertEqual(locked['invalid_response_count'],0)
            rows=json.loads((out/'trajectories.json').read_text())['trajectories']
            self.assertEqual(len(rows),24)
            for row in rows:
                self.assertEqual(len(set(row['selected_ids'])),4)
                if row['method']=='no_evaluator':
                    self.assertEqual(row['actual_queries'],0)
                    self.assertEqual(row['score_cache'],{})
                else:
                    self.assertLessEqual(row['actual_queries'],row['effective_query_budget'])
            for p in seen:
                if not p['feedback_enabled']:
                    self.assertNotIn('p_improve',json.dumps(p))
                if p['stage']=='select' and p['feedback_enabled']:
                    self.assertGreater(len(p['evaluator_feedback']),0)
            analysis=analyze_run(out)
            self.assertEqual(len(analysis['same_execution_aliases']),6)
            for c in analysis['per_case']:
                self.assertEqual(c['methods']['full_budget_6']['per_seed'],c['methods']['full_budget_all']['per_seed'])
                for m in ('no_evaluator','full_budget_3','full_budget_6'):
                    self.assertEqual(c['methods'][m]['llm_calls'],8)
            (out/'LOCKED.json').unlink()
            before=len(seen)
            run_experiment(out,base_config=cfg,client_factory=factory)
            self.assertEqual(len(seen),before)
            truth=out/'private/mic_truth.json'; truth.write_text(truth.read_text()+' ')
            with self.assertRaises(RuntimeError): analyze_run(out)

    def test_pending_inspection_resume_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp, patch('experiments.query_budget.dataset.build_dataset',return_value=fixture_data(1)):
            out=Path(tmp)/'run'; cfg=self.config(); seen=[]; mutex=threading.Lock(); fail=[True]
            prepare_run(out,seeds=(42,),base_config=cfg)
            factory=lambda c:FakeClient(c,seen,mutex,fail)
            with self.assertRaisesRegex(RuntimeError,'simulated'):
                run_experiment(out,base_config=cfg,client_factory=factory,parallel=1)
            self.assertEqual(len(seen),9)
            pending=json.loads(next((out/'checkpoints').glob('*full_q3.json')).read_text())
            self.assertIsNotNone(pending['pending_inspection'])
            self.assertEqual(len(pending['queries']),3)
            locked=run_experiment(out,base_config=cfg,client_factory=factory,parallel=1)
            self.assertEqual(locked['request_count'],24)
            self.assertEqual(len(seen),24)
            (out/'INVALIDATED.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'invalidated'): verify_inputs(out)
            with self.assertRaisesRegex(ValueError,'invalidated'): analyze_run(out)
            (out/'INVALIDATED.json').unlink()
            config=out/'frozen_config.json'
            frozen=json.loads(config.read_text()); frozen['artifact_sha256']['planner_pools.json']='invalid'
            config.write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError,'changed frozen input'): verify_inputs(out)

    def test_invalid_batch_and_exact_family_sign_flip(self):
        data=fixture_data(1); case=data['cases'][0]; ids=[c['candidate_id'] for c in case['candidates']]
        state=empty_state(case,42,'full_q3','config')
        p=build_prompt(case,ids,state,stage='inspect',budget=3)
        response=dict(diagnosis='x',active_hypothesis='x',rationale='x',inspect_candidate_ids=[ids[0],ids[0]])
        with self.assertRaisesRegex(ValueError,'illegal inspection'): validate_response(response,p)
        self.assertEqual(paired_pvalue([1.,1.]),.5)
        self.assertEqual(paired_pvalue([0.,0.]),1.)


if __name__=='__main__': unittest.main()
