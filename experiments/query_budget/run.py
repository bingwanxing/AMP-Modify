"""Run matched two-stage selection with global query budgets 3, 6, and N."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from experiments.aurein_sequential.dataset import sha256_file, write_json_atomic
from experiments.query_budget.dataset import BENCHMARK_ID, ROOT, prepare_dataset
from experiments.sequential_10cases.run import _frozen_model_config, _read_jsonl
from single_agent.model_client import DirectPlannerModelClient, PlannerModelError

DEFAULT_OUTPUT_ROOT = ROOT/'outputs/query_budget_signal_strict_seed42_44_20261212'
ROUNDS = 4
BUDGET_LABELS = ('3','6','all')
PROMPT_VERSION = 'query-budget-two-stage-v2-2026-12-12'
SYSTEM_PROMPT = (
    'You design antimicrobial peptides in a closed candidate pool. Select one distinct candidate '
    'in each of four rounds, maximizing activity relative to the same original parent. '
    'Use sequence, exact stereochemical structures and descriptor changes to develop and update '
    'a structure-activity hypothesis. Each round has two stages: inspect, then select. '
    'During inspect, nominate any number of eligible candidates, including zero; the only count '
    'limit is the remaining TOTAL campaign query budget. There is no per-round query quota. '
    'For the feedback arm, the nominated candidates receive frozen holdout/out-of-fold predictor probabilities '
    'BEFORE selection. These are predictions, not laboratory measurements. Cache results across rounds '
    'and integrate them critically with structure reasoning. Querying does not commit a selection. '
    'You may select any remaining candidate, whether queried or not. No automatic score is returned '
    'for a selection, and the selected candidate cannot be queried in a later round. '
    'For the no-feedback arm, inspect is an equally budgeted LLM deliberation stage: nominate a structural '
    'shortlist and then select without receiving scores. Return JSON matching the requested schema. '
    'Use only supplied information; do not guess literature names, identifiers, or assay outcomes.'
)


def effective_budget(label: str, pool_size: int) -> int:
    return pool_size if label == 'all' else min(int(label), pool_size)


def arm_groups(case: dict) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {'no_evaluator':['no_evaluator']}
    for label in BUDGET_LABELS:
        arm = f'full_q{effective_budget(label,len(case["candidates"]))}'
        groups.setdefault(arm,[]).append(f'full_budget_{label}')
    return groups


def _source_hashes() -> dict[str,str]:
    return {str(p.resolve()):sha256_file(p) for p in Path(__file__).parent.glob('*.py')}


def prepare_run(output_root: Path, *, seeds=(42,43,44), base_config=None, **dataset_kwargs) -> dict:
    cfg = _frozen_model_config(base_config)
    prep = prepare_dataset(output_root,seeds=seeds,**dataset_kwargs)
    pools = json.loads((output_root/'planner_pools.json').read_text())
    templates = {'version':PROMPT_VERSION,'system_prompt':SYSTEM_PROMPT,
                 'stages':['inspect','select'], 'score_fields':['p_improve','p_neutral','p_worsen','objective_delta','predicted_direction']}
    write_json_atomic(output_root/'prompt_templates.json',templates)
    protected = ['planner_pools.json','prompt_templates.json','private/evaluator_scores.json',
                 'private/mic_truth.json','private/cohort_audit.json']
    config = dict(benchmark_id=BENCHMARK_ID,prompt_version=PROMPT_VERSION,
                  created_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  requested_model=cfg.model,endpoint=cfg.base_url,temperature=cfg.temperature,top_p=cfg.top_p,
                  max_output_tokens=cfg.max_output_tokens,reasoning_effort=cfg.reasoning_effort,
                  timeout_seconds=cfg.timeout_seconds,schema_strict=cfg.schema_strict,
                  seeds=list(seeds),rounds=ROUNDS,budget_labels=list(BUDGET_LABELS),
                  budget_semantics='maximum unique previously unselected candidate scores per seed/case/arm; no per-round quota',
                  per_round_protocol='one arbitrary-size inspect batch, then select; both arms have two LLM stages',
                  primary_metric='mean_minus_delta_log2_mic at B=4; family-equal aggregation',
                  candidate_orders=prep['orders'],case_count=prep['case_count'],total_candidates=prep['total_candidates'],
                  artifact_sha256={name:sha256_file(output_root/name) for name in protected},
                  implementation_sha256=_source_hashes(),
                  cohort_selection=prep['audit']['selection_scope'],
                  dataset_mode=dataset_kwargs.get('dataset','signal'),
                  evaluator_mode=prep['audit'].get('evaluator_mode','routed_outer_test_fold'))
    config['expected_formal_calls'] = len(seeds)*ROUNDS*2*sum(len(arm_groups(c)) for c in pools['cases'])
    write_json_atomic(output_root/'frozen_config.json',config)
    summary = {k:config[k] for k in ('case_count','total_candidates','budget_labels','expected_formal_calls')}
    summary['output_root'] = str(output_root)
    print(json.dumps(summary),flush=True)
    return summary


def verify_inputs(output_root: Path) -> tuple[dict,dict,dict]:
    if (output_root/'INVALIDATED.json').exists():
        raise ValueError('run invalidated due to exact-structure train/test overlap; refusing to resume')
    config = json.loads((output_root/'frozen_config.json').read_text())
    if config['benchmark_id'] != BENCHMARK_ID or config['prompt_version'] != PROMPT_VERSION:
        raise ValueError('incompatible frozen protocol')
    for name,digest in config['artifact_sha256'].items():
        # Reading a checksum does not deserialize sealed outcomes.
        if sha256_file(output_root/name) != digest:
            raise ValueError(f'changed frozen input: {name}')
    if config['implementation_sha256'] != _source_hashes():
        raise ValueError('implementation changed after freeze; use a new output directory')
    pools = json.loads((output_root/'planner_pools.json').read_text())
    scores = json.loads((output_root/'private/evaluator_scores.json').read_text())['scores']
    return config,pools,scores


def runtime_config(frozen: dict, base_config=None):
    cfg = _frozen_model_config(base_config)
    for key in ('model','base_url','temperature','top_p','max_output_tokens','reasoning_effort','schema_strict'):
        frozen_key = {'model':'requested_model','base_url':'endpoint'}.get(key,key)
        if getattr(cfg,key) != frozen[frozen_key]:
            raise ValueError(f'runtime {key} differs from frozen config')
    return cfg


def empty_state(case: dict, seed: int, arm: str, config_hash: str) -> dict:
    return dict(case_id=case['case_id'],parent_id=case['parent_id'],parent_family_id=case['parent_family_id'],
                seed=seed,arm=arm,config_sha256=config_hash,selected_ids=[],steps=[],score_cache={},
                queries=[],pending_inspection=None,complete=False)


def apply_queries(state: dict, ids: list[str], case: dict, scores: dict, budget: int) -> None:
    legal = {c['candidate_id'] for c in case['candidates']}
    if len(ids) != len(set(ids)) or not set(ids).issubset(legal):
        raise ValueError('duplicate or unknown query IDs')
    if set(ids) & (set(state['selected_ids']) | set(state['score_cache'])):
        raise ValueError('cannot query an already selected or already queried candidate')
    if len(state['queries'])+len(ids)>budget:
        raise ValueError('total query budget exceeded')
    if state['arm']=='no_evaluator' and ids:
        raise ValueError('no_evaluator cannot query')
    for cid in ids:
        state['score_cache'][cid]=dict(scores[f'{case["case_id"]}::{cid}'])
        state['queries'].append({'round':len(state['selected_ids'])+1,'candidate_id':cid})


def validate_state(state: dict, case: dict, seed: int, arm: str, budget: int, config_hash: str,
                   scores: dict) -> None:
    if (state['case_id'],state['seed'],state['arm'],state['config_sha256']) != (case['case_id'],seed,arm,config_hash):
        raise ValueError('checkpoint belongs to a different frozen run')
    replay = empty_state(case,seed,arm,config_hash)
    legal={c['candidate_id'] for c in case['candidates']}
    if len(state['selected_ids'])>ROUNDS or len(set(state['selected_ids'])) != len(state['selected_ids']):
        raise ValueError('invalid checkpoint selections')
    if not set(state['selected_ids']).issubset(legal) or len(state['steps'])!=len(state['selected_ids']):
        raise ValueError('checkpoint steps/IDs mismatch')
    for rnd in range(1,len(state['selected_ids'])+2):
        ids=[q['candidate_id'] for q in state['queries'] if q['round']==rnd]
        apply_queries(replay,ids,case,scores,budget)
        if rnd<=len(state['selected_ids']):
            step=state['steps'][rnd-1]
            if step['selected_candidate_id']!=state['selected_ids'][rnd-1] or step['round']!=rnd:
                raise ValueError('checkpoint step chronology mismatch')
            replay['selected_ids'].append(step['selected_candidate_id'])
    if replay['queries']!=state['queries'] or replay['score_cache']!=state['score_cache']:
        raise ValueError('checkpoint query transcript/cache mismatch')
    if state['complete'] != (len(state['selected_ids'])==ROUNDS):
        raise ValueError('checkpoint completion mismatch')
    pending=state['pending_inspection']
    if pending is not None:
        if state['complete'] or pending['round']!=len(state['selected_ids'])+1:
            raise ValueError('invalid pending inspection')
        expected=[q['candidate_id'] for q in state['queries'] if q['round']==pending['round']]
        if arm!='no_evaluator' and pending['inspect_candidate_ids']!=expected:
            raise ValueError('pending inspection differs from query transcript')


def build_prompt(case: dict, order: list[str], state: dict, *, stage: str, budget: int) -> dict:
    selected=set(state['selected_ids'])
    remaining=[cid for cid in order if cid not in selected]
    feedback=state['arm']!='no_evaluator'
    cache=state['score_cache'] if feedback else {}
    eligible=[cid for cid in remaining if cid not in cache] if feedback else remaining
    left=budget-len(state['queries'])
    cap=min(left,len(eligible)) if feedback else len(eligible)
    payload=dict(case_id=case['case_id'],target_family=case['target_family'],objective=case['objective'],
                 parent=case['parent'],stage=stage,round=len(selected)+1,total_rounds=ROUNDS,
                 feedback_enabled=feedback,total_query_budget=budget,queries_used=len(state['queries']),
                 queries_remaining=left,no_per_round_query_quota=True,
                 prior_rounds=state['steps'],remaining_candidates=[
                     next(c for c in case['candidates'] if c['candidate_id']==cid) for cid in remaining])
    if feedback:
        payload['evaluator_feedback']=[cache[cid] for cid in order if cid in cache]
    if stage=='inspect':
        payload.update(eligible_inspect_ids=eligible,max_inspect_candidates=cap,
                       instruction='Nominate zero or more candidates in ONE batch of any size within the remaining total budget. '
                                   'Explain why to spend or save queries. An empty batch saves the budget for later rounds.'
                                   if feedback else 'Analyze the structures and nominate a shortlist. You receive no scores.')
    else:
        payload.update(inspection=state['pending_inspection'],
                       instruction='Select exactly one remaining candidate using the structural analysis and any scores available.')
    # All source metadata/outcomes live outside these allowlisted public objects.
    for forbidden in ('delta_log2','actual_direction','source_peptide_id','pair_id','spearman','improve_rate','cohort_audit'):
        if forbidden in json.dumps(payload).lower():
            raise ValueError(f'private field in planner prompt: {forbidden}')
    if not feedback and any(key in json.dumps(payload) for key in ('p_improve','p_worsen','objective_delta')):
        raise ValueError('feedback leaked into no_evaluator prompt')
    return payload


def response_schema(prompt: dict) -> dict:
    properties={k:{'type':'string','minLength':1} for k in ('diagnosis','active_hypothesis','rationale')}
    if prompt['stage']=='inspect':
        ids=prompt['eligible_inspect_ids']
        item={'type':'string','enum':ids} if ids else {'type':'string'}
        properties['inspect_candidate_ids']={'type':'array','items':item,'uniqueItems':True,
                                             'maxItems':prompt['max_inspect_candidates']}
    else:
        properties['selected_candidate_id']={'type':'string','enum':[c['candidate_id'] for c in prompt['remaining_candidates']]}
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def validate_response(payload: Any, prompt: dict) -> dict:
    schema=response_schema(prompt)
    if not isinstance(payload,dict) or set(payload)!=set(schema['properties']):
        raise ValueError('wrong response keys')
    for key in ('diagnosis','active_hypothesis','rationale'):
        if not isinstance(payload[key],str) or not payload[key].strip():
            raise ValueError('empty hypothesis/rationale')
    if prompt['stage']=='inspect':
        ids=payload['inspect_candidate_ids']
        if not isinstance(ids,list) or any(not isinstance(x,str) for x in ids):
            raise ValueError('inspection IDs must be strings')
        if len(ids)>prompt['max_inspect_candidates'] or len(set(ids))!=len(ids) or not set(ids).issubset(prompt['eligible_inspect_ids']):
            raise ValueError('illegal inspection batch')
    elif payload['selected_candidate_id'] not in [c['candidate_id'] for c in prompt['remaining_candidates']]:
        raise ValueError('illegal selection')
    return payload


def run_preflight(output_root: Path, *, base_config=None, client_factory=None) -> dict:
    config,_,_=verify_inputs(output_root)
    if (output_root/'LOCKED.json').exists(): raise FileExistsError('run already locked')
    cfg=replace(runtime_config(config,base_config),seed=config['seeds'][0])
    client=client_factory(cfg) if client_factory else DirectPlannerModelClient(cfg)
    result=client.complete_json(system_prompt='Return the requested JSON object.',
                               user_prompt='{"connectivity_test":true}',schema_name='query_budget_preflight',
                               schema={'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok'],'additionalProperties':False})
    if result.payload.get('ok') is not True: raise RuntimeError('preflight failed')
    record=dict(status='passed',response_model=result.response_model,usage=result.usage,
                checked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json_atomic(output_root/'preflight.json',record)
    print(json.dumps(record),flush=True)
    return record


def run_experiment(output_root: Path, *, parallel=2, base_config=None, client_factory=None) -> dict:
    if parallel<1: raise ValueError('parallel must be positive')
    config,pools,scores=verify_inputs(output_root)
    if (output_root/'LOCKED.json').exists(): raise FileExistsError('run already locked')
    cfg=runtime_config(config,base_config)
    config_hash=sha256_file(output_root/'frozen_config.json')
    calls_path=output_root/'model_calls.jsonl'
    mutex=threading.Lock()
    existing=_read_jsonl(calls_path)
    counter=max((r['request_index'] for r in existing),default=0)
    checkpoints=output_root/'checkpoints'
    checkpoints.mkdir(exist_ok=True)

    def log(record):
        nonlocal counter
        with mutex:
            counter+=1
            row={'request_index':counter,**record}
            with calls_path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                f.flush(); os.fsync(f.fileno())
            calls_path.chmod(0o600)
            return counter

    def request(prompt,seed,arm):
        base=dict(seed=seed,case_id=prompt['case_id'],arm=arm,round=prompt['round'],stage=prompt['stage'])
        prompt_text=json.dumps(prompt,ensure_ascii=False,sort_keys=True)
        # Successful/invalid responses are durable. On restart, reuse a valid response at this exact stage.
        with mutex:
            cached_calls = _read_jsonl(calls_path)
        for cached in reversed(cached_calls):
            if all(cached.get(k)==v for k,v in base.items()) and cached.get('user_prompt')==prompt_text and cached.get('status')=='ok':
                return dict(cached['response_payload']),cached['request_index']
        last_error=None
        for attempt in range(1,5):
            client=client_factory(replace(cfg,seed=seed)) if client_factory else DirectPlannerModelClient(replace(cfg,seed=seed))
            try:
                result=client.complete_json(system_prompt=SYSTEM_PROMPT,user_prompt=prompt_text,
                                           schema=response_schema(prompt),schema_name='query_budget_'+prompt['stage'])
                payload=dict(result.payload)
                try:
                    validate_response(payload,prompt)
                    error=None
                except ValueError as exc:
                    error=str(exc)
                idx=log(dict(**base,attempt=attempt,status='invalid' if error else 'ok',
                             user_prompt=prompt_text,system_prompt=SYSTEM_PROMPT,response_payload=payload,
                             response_model=result.response_model,response_id=result.response_id,usage=result.usage,error=error))
                if error is None: return payload,idx
                last_error=error
            except PlannerModelError as exc:
                log(dict(**base,attempt=attempt,status='transport_error',error=str(exc)[:500],user_prompt=prompt_text))
                last_error=str(exc)
                if not exc.transient and 'structured JSON' not in str(exc): raise
            if attempt<4: time.sleep(min(2*attempt,6))
        raise RuntimeError(f'failed structured response for {base}: {last_error}')

    def worker(seed,case):
        outputs=[]
        order=config['candidate_orders'][f'{seed}:{case["case_id"]}']
        for arm,labels in arm_groups(case).items():
            budget=0 if arm=='no_evaluator' else int(arm.removeprefix('full_q'))
            path=checkpoints/f'seed{seed}_{case["case_id"]}_{arm}.json'
            state=json.loads(path.read_text()) if path.exists() else empty_state(case,seed,arm,config_hash)
            validate_state(state,case,seed,arm,budget,config_hash,scores)
            while len(state['selected_ids'])<ROUNDS:
                rnd=len(state['selected_ids'])+1
                if state['pending_inspection'] is None:
                    prompt=build_prompt(case,order,state,stage='inspect',budget=budget)
                    decision,index=request(prompt,seed,arm)
                    if arm!='no_evaluator': apply_queries(state,decision['inspect_candidate_ids'],case,scores,budget)
                    state['pending_inspection']={**decision,'round':rnd,'request_index':index}
                    write_json_atomic(path,state,private=True)
                prompt=build_prompt(case,order,state,stage='select',budget=budget)
                decision,index=request(prompt,seed,arm)
                cid=decision['selected_candidate_id']
                state['selected_ids'].append(cid)
                state['steps'].append({**decision,'round':rnd,'request_index':index,
                                       'queries_used':len(state['queries'])})
                state['pending_inspection']=None
                state['complete']=len(state['selected_ids'])==ROUNDS
                write_json_atomic(path,state,private=True)
                print(json.dumps(dict(seed=seed,case_id=case['case_id'],arm=arm,round=rnd,
                                      selected_candidate_id=cid,queries_used=len(state['queries']),budget=budget)),flush=True)
            for label in labels:
                outputs.append({**state,'method':label,'effective_query_budget':budget,'actual_queries':len(state['queries']),
                                'shared_execution_id':f'{seed}:{case["case_id"]}:{arm}'})
        return outputs

    rows=[]
    for seed in config['seeds']:
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures=[executor.submit(worker,seed,c) for c in pools['cases']]
            for future in as_completed(futures): rows.extend(future.result())
    rows.sort(key=lambda r:(r['seed'],r['case_id'],r['method']))
    expected=len(config['seeds'])*len(pools['cases'])*4
    if len(rows)!=expected: raise ValueError('missing trajectories')
    write_json_atomic(output_root/'trajectories.json',{'trajectories':rows},private=True)
    calls=_read_jsonl(calls_path)
    names=['frozen_config.json',*config['artifact_sha256'],'trajectories.json','model_calls.jsonl']
    lock=dict(status='LOCKED',benchmark_id=BENCHMARK_ID,
              locked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              request_count=len(calls),invalid_response_count=sum(r['status']!='ok' for r in calls),
              returned_models=sorted(set(r['response_model'] for r in calls if r.get('response_model'))),
              sha256={name:sha256_file(output_root/name) for name in names})
    write_json_atomic(output_root/'LOCKED.json',lock,private=True)
    print(json.dumps({k:v for k,v in lock.items() if k!='sha256'}),flush=True)
    return lock


def status_summary(output_root: Path) -> dict:
    result=dict(output_root=str(output_root),prepared=(output_root/'frozen_config.json').exists(),
                preflight_passed=(output_root/'preflight.json').exists(),locked=(output_root/'LOCKED.json').exists(),
                analyzed=(output_root/'analysis.json').exists(),model_call_count=len(_read_jsonl(output_root/'model_calls.jsonl')),
                checkpoint_count=len(list((output_root/'checkpoints').glob('*.json'))),
                invalidated=(output_root/'INVALIDATED.json').exists())
    if result['prepared']:
        config=json.loads((output_root/'frozen_config.json').read_text())
        result['expected_formal_calls']=config['expected_formal_calls']
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','prepare','preflight','run','analyze','status','all'))
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--dataset',choices=('signal','aurein'),default='signal')
    parser.add_argument('--parallel',type=int,default=2)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--checkpoint-root',type=Path)
    parser.add_argument('--audit-output',type=Path,default=ROOT/'outputs/query_budget_cohort_audit_20261212')
    args=parser.parse_args()
    output=args.output_root.resolve()
    dataset_kwargs={'dataset':args.dataset}
    if args.data_root is not None: dataset_kwargs['data_root']=args.data_root
    if args.predictions is not None: dataset_kwargs['predictions']=args.predictions
    if args.checkpoint_root is not None: dataset_kwargs['checkpoint_root']=args.checkpoint_root
    if args.command=='audit':
        from experiments.query_budget.dataset import build_dataset, write_audit_report
        if args.dataset == 'aurein':
            parser.error('audit command targets the screened OOF cohort; use prepare --dataset aurein for the named pool')
        audit=build_dataset(**{k:v for k,v in dataset_kwargs.items() if k!='dataset'})['audit']
        write_audit_report(args.audit_output,audit)
    elif args.command=='prepare': prepare_run(output,**dataset_kwargs)
    elif args.command=='preflight': run_preflight(output)
    elif args.command=='run': run_experiment(output,parallel=args.parallel)
    elif args.command=='status': status_summary(output)
    elif args.command=='analyze':
        from experiments.query_budget.analyze import analyze_run
        analyze_run(output)
    else:
        from experiments.query_budget.analyze import analyze_run
        if not (output/'frozen_config.json').exists(): prepare_run(output,**dataset_kwargs)
        if not (output/'LOCKED.json').exists():
            if not (output/'preflight.json').exists(): run_preflight(output)
            run_experiment(output,parallel=args.parallel)
        analyze_run(output)


if __name__=='__main__': main()
