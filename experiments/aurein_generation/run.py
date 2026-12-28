"""Ten independent open-space Aurein feedback searches, seeds 42 through 51."""
from __future__ import annotations
import argparse
from collections import Counter, deque
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from generation.endpoints import api_base_url
from generation.modification_events import modification_event_from_operation
from generation.validator import GenerationRuleValidator
from knowledge.evidence import RulesOnlyEvidenceProvider
from single_agent.dynamic_budget import DynamicBudgetConfig
from single_agent.executor import AgentExecutor
from single_agent.exp6_benchmark import AuditedHybridPlanner
from single_agent.exp6_pilot import AuditedPlannerClient, write_json
from single_agent.model_client import PlannerModelConfig
from single_agent.modification_space import compile_generation_constraints, enumerate_operations, operation_to_edit
from single_agent.planner import EditStrategy, PlannerAction, PlannerConfig
from single_agent.policy import PolicyController
from single_agent.proposal_benchmark import _agent_proposal_slot_count
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.state import Candidate, CandidateStatus, ConstraintCheck, DesignState, Edit, StateStore, TaskSpec
from single_agent.tools.amp import build_amp_tool_registry, _candidate_violations
from smiles.compiler import CandidateStructureCompiler
from experiments.extra11.run import (
    DEFAULT_DB, ExcludedEvidenceProvider, digest, failure_type, now, read_json,
)
from experiments.aurein_generation.backend import AureinBackend, prepare_cache

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / 'extra_data/aurein'
DEFAULT_OUTPUT = ROOT / 'outputs/aurein_generation_seed42_51_20261212_v2'
SEEDS = list(range(42, 52))
CANONICAL = 'CANONICAL_RESIDUE_SUBSTITUTION'
PARSIMONY = os.getenv('AMP_AUREIN_PARSIMONY', '0') == '1'


def initial_state():
    card = read_json(CASE / 'search_case.json')
    task = card['task']
    task['parent_chemical_context']['modification_events'] = [
        modification_event_from_operation(op) for op in card['inherited_operations']]
    return DesignState.initial(TaskSpec.from_dict(task), max_iterations=50, tool_call_budget=150)


def make_candidate(state, operations):
    from generation.combiner import candidate_id
    from generation.combiner import normalize_operations
    compiler = CandidateStructureCompiler()
    ops = normalize_operations(GenerationRuleValidator(), state.task.source_sequence,
                               operations, max_operations=2)
    parent_key = compiler.validate_parent_chemical_context(state.task.source_sequence,
                     state.task.parent_chemical_context.to_dict())[0].structure_key
    return Candidate(
        id=candidate_id(state.task.source_sequence, ops[0] if len(ops)==1 else ops,
                        parent_structure_key=parent_key),
        sequence=compiler.substituted_sequence(state.task.source_sequence, ops),
        parent=state.task.source_sequence,
        edits=tuple(Edit.from_dict(operation_to_edit(op, len(state.task.source_sequence))) for op in ops),
        hypothesis_id='preflight-only', rationale='Structural reachability audit only.',
        constraint_check=ConstraintCheck(passed=True), tool_predictions={},
        external_evaluation=None, objective_delta=None, edit_distance=len(ops),
        status=CandidateStatus.GENERATED, operations=tuple(ops))


class AureinKnowledge(ExcludedEvidenceProvider):
    def build_bundle(self, query):
        if query['modification_type'] == CANONICAL:
            return RulesOnlyEvidenceProvider(status='NO_MATCHED_EVIDENCE',
                    limitation='Canonical substitution is executable; no indexed matched-pair evidence for this type.').build_bundle(query)
        return super().build_bundle(query)


def exclusion_list():
    block = read_json(CASE / 'holdout_blocklist.json')
    markers = [block['parent_sequence'], block['parent_name'], 'aurein', 'migoń', 'migon',
               *block['publications'], *block['pair_ids_all_held_out'],
               *map(str, block['peptide_ids_parent_keep_mic']),
               *map(str, block['peptide_ids_modified_dropped'])]
    # Include all held-out variant sequences as exclusion markers, without reading MIC.
    parent = block['parent_sequence']
    markers += [parent[:p]+'A'+parent[p+1:] for p in range(len(parent))]
    with sqlite3.connect(f'file:{DEFAULT_DB}?mode=ro', uri=True) as connection:
        return sorted(eid for eid,text in connection.execute('SELECT evidence_id,card_json FROM evidence_cards')
                      if any(str(term).casefold() in text.casefold() for term in markers))


def prepare(output):
    state = initial_state()
    output.mkdir(parents=True, exist_ok=True)
    config = PlannerModelConfig.from_env()
    if not config.api_key or config.transport != 'direct':
        raise ValueError('Direct API credentials required')
    excluded = exclusion_list()
    StateStore.save(output/'initial-state.json',state)
    assets = ROOT/'experiments/aurein_generation/assets/generation'
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in assets.rglob('*.json')}
    impl_paths = [
            *sorted((ROOT/'experiments/aurein_generation').glob('*.py')),
            ROOT/'generation/validator.py',ROOT/'generation/combiner.py',ROOT/'generation/renderer.py',
            ROOT/'generation/modification_events.py',ROOT/'smiles/compiler.py',
            ROOT/'single_agent/modification_space.py',ROOT/'single_agent/tools/amp.py',
            ROOT/'single_agent/tools/jiayifilter.py']
    if PARSIMONY:
        impl_paths += [
            ROOT/'single_agent/dynamic_budget.py',ROOT/'single_agent/policy.py',
            ROOT/'single_agent/planner.py',ROOT/'single_agent/reasoner.py',
            ROOT/'single_agent/hybrid.py',ROOT/'single_agent/ablation_benchmark.py']
    protocol = dict(experiment_id='aurein_open_generation_v1', seeds=SEEDS,
        parallelism=10, arm='Feedback', objective='improve antimicrobial_activity',
        budget=dict(proposal_slots=100, max_iterations=50, tool_calls=150, max_edits=2),
        model=config.model, api_base_url=api_base_url(config.base_url),
        temperature=1.0, top_p=1.0, max_output_tokens=config.max_output_tokens,
        evaluation='Aurein star-holdout seed20260729 five folds; label-free feature cache or singleton online encoder',
        registry='20 default types + opt-in canonical substitutions to all other 19 amino acids',
        asset_hashes=hashes,
        implementation_hashes={str(p.relative_to(ROOT)):digest(p) for p in impl_paths},
        database=str(DEFAULT_DB), database_sha256=digest(DEFAULT_DB),
        initial_state_sha256=digest(output/'initial-state.json'),
        checkpoint_hashes={str(p.relative_to(CASE)):digest(p) for p in AureinBackend(output).config.checkpoint_paths},
        excluded_evidence_ids=excluded,
        search_inputs='parent-only task, legal operation space, filtered evidence and computed model feedback; no target list, gold MIC or labels',
        limitations=['Open-space search; reachability does not guarantee recall.',
                    'Prior operator inspection of gold; isolated planner context, not a globally blind study.',
                    'Frozen known-entity embeddings preserve training batches; novel SMILES encoded singly. No cached pair predictions.',
                    'Single parent, ten planner seeds; not ten independent biological cases.'])
    if PARSIMONY:
        protocol.update(
            parsimony_mode=True,
            agent_variant='parsimony_v1_symmetric_no_evaluator',
            single_edit_min_slots=70,
        )
    if (output/'protocol.json').exists() and any(output.glob('seed*/run-report.json')):
        if read_json(output/'protocol.json') != protocol:
            raise ValueError('Refusing to change a started experiment protocol')
    write_json(output/'protocol.json',protocol)
    prepare_cache(output)
    print(json.dumps({'prepared':str(output),'seeds':SEEDS,'excluded_evidence':len(excluded)}),flush=True)


def preflight(output, device):
    """This audit alone can read gold; none of these rows enter a planner context."""
    import csv
    import numpy as np
    import pandas as pd
    from experiments.aurein_generation.backend import DATA_ROOT
    prepare(output)
    state=initial_state()
    constraints=compile_generation_constraints(state, EditStrategy())
    legal=enumerate_operations(constraints)
    compiler=CandidateStructureCompiler()
    entities=pd.read_parquet(DATA_ROOT/'entity_modeling_table.parquet').set_index('peptide_id')
    with (CASE/'gold/entero11.csv').open() as stream:
        gold=list(csv.DictReader(stream))
    candidates=[]; audit=[]
    for row in gold:
        operations=json.loads(row['operations_json'])
        candidate=make_candidate(state,operations)
        actual=compiler.compile_with_parent_context(state.task.source_sequence,operations,
                                                   state.task.parent_chemical_context.to_dict())
        expected=compiler.canonicalize_isomeric_smiles(entities.loc[int(row['peptide_id'])].representative_isomeric_smiles)
        passed=(all(op in legal for op in operations) and candidate.sequence==row['modified_sequence']
                and actual.structure_key==expected.structure_key and not _candidate_violations(state,candidate))
        audit.append(dict(variant=row['name'],sequence=candidate.sequence,reachable=passed,
                          operations=operations,structure_key=actual.structure_key))
        candidates.append(candidate)
    backend=AureinBackend(output,device)
    evaluations=backend.evaluate(state,candidates)
    expected=np.array([[float(row[f'ours_seed29_P_{label}']) for label in ['improve','neutral','worsen']] for row in gold])
    actual=np.array([[e['secondary_scores'][f'pair_{label}_probability'] for label in ['improve','neutral','worsen']] for e in evaluations])
    error=float(abs(expected-actual).max())
    same=bool((expected.argmax(1)==actual.argmax(1)).all())
    # Exercise a genuinely new graph without a cached pair/entity row.
    novel=make_candidate(state,[{'type':CANONICAL,'position':4,'from_residue':'D','to_residue':'R'}])
    novel_result=backend.evaluate(state,[novel])[0]
    passed=all(r['reachable'] for r in audit) and error<=0.001 and same and bool(np.isfinite(novel_result['target_score']))
    validation=dict(status='PASSED' if passed else 'FAILED',timestamp=now(),reachable=sum(r['reachable'] for r in audit),
        total=11,canonical_atomic_operations=sum(op['type']==CANONICAL for op in legal),
        max_probability_error=error,tolerance=0.001,all_argmax_match=same,
        novel_inference_passed=bool(np.isfinite(novel_result['target_score'])),
        feature_manifest_sha256=digest(output/'features/manifest.json'),
        protocol_sha256=digest(output/'protocol.json'),audit=audit,
        calibration='Frozen weights recomputed probabilities from label-free embeddings; no reference probabilities served to search.')
    write_json(output/'preflight.json',validation)
    lines=['# Aurein 1.2 生成实验预检','',f'状态：{validation["status"]}；11个文献结构可达：{validation["reachable"]}/11。',
           f'标准氨基酸单替换空间：{validation["canonical_atomic_operations"]}个；继承C端酰胺化不占编辑预算。',
           f'专用五折评分最大概率误差：{error:.6f}（阈值0.001），11条argmax全部一致：{same}。',
           '文献答案仅用于本预检和搜索完成后的匹配，不进入搜索提示。','',
           '| 变体 | 变体序列 | 可生成且精确结构一致 |','| --- | --- | --- |']
    lines += [f'| {r["variant"]} | {r["sequence"]} | {"是" if r["reachable"] else "否"} |' for r in audit]
    (output/'PREFLIGHT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in validation.items() if k!='audit'}),flush=True)
    if not passed:raise RuntimeError('Aurein preflight failed; formal search refused')


def verify(output):
    protocol=read_json(output/'protocol.json')
    check=read_json(output/'preflight.json',{})
    if check.get('status')!='PASSED' or check['protocol_sha256']!=digest(output/'protocol.json'):
        raise ValueError('Passed preflight for this protocol required')
    for name,expected in {**protocol['asset_hashes'], **protocol['implementation_hashes']}.items():
        if digest(ROOT/name)!=expected:raise ValueError(f'Changed asset {name}')
    if digest(DEFAULT_DB)!=protocol['database_sha256']:raise ValueError('Changed knowledge database')
    for name,expected in protocol['checkpoint_hashes'].items():
        if digest(CASE/name)!=expected:raise ValueError('Changed evaluator weight')
    if digest(output/'initial-state.json')!=protocol['initial_state_sha256']:raise ValueError('Changed task')
    if digest(output/'features/manifest.json')!=check['feature_manifest_sha256']:raise ValueError('Changed feature manifest')
    current = PlannerModelConfig.from_env()
    if current.model != protocol['model'] or api_base_url(current.base_url) != protocol['api_base_url']:
        raise ValueError('Planner model or API endpoint differs from frozen protocol')
    return protocol


def worker(output,seed,device):
    protocol=verify(output)
    if seed not in SEEDS:raise ValueError('Unexpected seed')
    directory=output/f'seed{seed}';directory.mkdir(exist_ok=True)
    previous=read_json(directory/'run-report.json',{})
    if previous.get('status')=='COMPLETED':return
    state_path=directory/'state.json'
    state=StateStore.load(state_path if state_path.exists() else output/'initial-state.json')
    StateStore.save(state_path,state)
    config=replace(PlannerModelConfig.from_env(),model=protocol['model'],seed=seed,
                   temperature=1.0,top_p=1.0,timeout_seconds=300,max_output_tokens=protocol['max_output_tokens'])
    os.environ['AMP_PLANNER_SEED']=str(seed)
    client=AuditedPlannerClient(config,directory/'model-calls.json',recover_json_preamble=True,
                               http_retry_limit=0,timeout_retry_limit=1)
    client.records=read_json(directory/'model-calls.json',[])
    parsimony_mode=bool(protocol.get('parsimony_mode',False))
    reasoner=LLMReasoner(client,config=LLMReasonerConfig(
        max_attempts=3,schema_hint=parsimony_mode,policy_hint=parsimony_mode,parsimony_prompt=parsimony_mode))
    reasoner.SYSTEM_PROMPT += ('\nCanonical substitutions are executable in this task: any position may change to any other standard amino acid. '
                              'The tool constructs structures deterministically; choose scientific strategies, not named literature targets.')
    if parsimony_mode:
        planner_cfg=PlannerConfig(max_uncertainty=1.0,stagnation_limit=50,generate_budget=20,refine_budget=15,diversify_budget=20,
                                  parsimony_mode=True,single_edit_min_slots=70,edit_complexity_penalty=0.08,refine_min_delta=0.05)
        budget_cfg=DynamicBudgetConfig(parsimony_mode=True,single_edit_min_slots=70,edit_complexity_penalty=0.08)
    else:
        planner_cfg=PlannerConfig(max_uncertainty=1.0,stagnation_limit=50,generate_budget=20,refine_budget=20,diversify_budget=20)
        budget_cfg=None
    planner=AuditedHybridPlanner(reasoner,policy_controller=PolicyController(planner_cfg))
    executor=AgentExecutor(tool_registry=build_amp_tool_registry(
        screening_backend=AureinBackend(output,device),
        knowledge_provider=AureinKnowledge(DEFAULT_DB,protocol['excluded_evidence_ids']),
        budget_config=budget_cfg))
    report=dict(status='RUNNING',seed=seed,pid=os.getpid(),device=device,started_at=now(),attempt=previous.get('attempt',0)+1)
    write_json(directory/'run-report.json',report)
    stop='ITERATION_BUDGET'
    try:
        while state.search.budget.remaining_iterations>0:
            slots=_agent_proposal_slot_count(state)
            if slots>=100:stop='PROPOSAL_BUDGET';break
            decision=planner.plan(state)
            if decision.action in {PlannerAction.GENERATE,PlannerAction.REFINE,PlannerAction.DIVERSIFY}:
                decision=replace(decision,generation_budget=min(decision.generation_budget,100-slots))
            result=executor.execute(state,decision,checkpoint_path=state_path)
            state=result.state
            write_json(directory/'progress.json',dict(timestamp=now(),iteration=state.search.iteration,
                proposal_slots=_agent_proposal_slot_count(state),candidates=len(state.candidates.candidates),
                evaluated=sum(c.external_evaluation is not None for c in state.candidates.candidates)))
            print(json.dumps(read_json(directory/'progress.json')),flush=True)
            if result.terminal:stop='POLICY_STOP';break
        if _agent_proposal_slot_count(state)>=100:stop='PROPOSAL_BUDGET'
        report.update(status='COMPLETED',stop_reason=stop)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'[:2500]
        report.update(status='FAILED',error=error,failure_type=failure_type(error))
    finally:
        report.update(finished_at=now(),proposal_slots=_agent_proposal_slot_count(state),
            candidates=len(state.candidates.candidates),evaluated=sum(c.external_evaluation is not None for c in state.candidates.candidates),
            iterations=state.search.iteration,model_calls=len(client.records))
        write_json(directory/'run-report.json',report)
        write_json(directory/f'attempt-{report["attempt"]}.json',report)
    if report['status']=='FAILED':raise RuntimeError(report['error'])


def status(output):
    runs=[]
    for seed in SEEDS:
        report=read_json(output/f'seed{seed}/run-report.json',dict(status='PENDING',seed=seed))
        progress=read_json(output/f'seed{seed}/progress.json',{})
        if report['status']=='RUNNING':report={**report,**progress}
        runs.append(report)
    summary=dict(updated_at=now(),required=10,status_counts=dict(Counter(r['status'] for r in runs)),runs=runs)
    write_json(output/'summary.json',summary)
    return summary


def run(output,parallel):
    verify(output)
    active={};pending=deque(SEEDS);attempts=Counter();failed=[]
    limit=min(parallel,10);events=[]
    lockfile=(output/'.scheduler.lock').open('a')
    import fcntl
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        while pending or active:
            while pending and len(active)<limit:
                seed=pending.popleft()
                if read_json(output/f'seed{seed}/run-report.json',{}).get('status')=='COMPLETED':continue
                attempts[seed]+=1
                directory=output/f'seed{seed}';directory.mkdir(exist_ok=True)
                log=(directory/'worker.log').open('a')
                device=f'cuda:{(seed-42)%2}'
                proc=subprocess.Popen([sys.executable,'-u','-m','experiments.aurein_generation.run','worker',
                      '--output-root',str(output),'--seed',str(seed),'--device',device],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                active[seed]=(proc,log)
                events.append(dict(event='START',seed=seed,pid=proc.pid,device=device,timestamp=now()))
                print(f'START seed{seed} pid={proc.pid} {device}',flush=True)
            for seed,(proc,log) in list(active.items()):
                if proc.poll() is None:continue
                log.close();del active[seed]
                report=read_json(output/f'seed{seed}/run-report.json',{})
                if report.get('status')!='COMPLETED':
                    kind=report.get('failure_type','RESOURCE_OR_TRANSPORT')
                    if kind=='CREDENTIAL_OR_CREDIT':raise RuntimeError('API credentials/credit failed')
                    if kind=='RESOURCE_OR_TRANSPORT' and attempts[seed]<4:
                        limit=next((n for n in [6,3,1] if n<limit),1);pending.append(seed)
                    else:failed.append(seed)
                print(f'FINISH seed{seed} {report.get("status", "FAILED")}',flush=True)
            write_json(output/'scheduler.json',dict(status='RUNNING',pid=os.getpid(),parallelism=limit,active_seeds=list(active),events=events,updated_at=now()))
            status(output)
            if pending or active:time.sleep(2)
        write_json(output/'scheduler.json',dict(status='FAILED' if failed else 'COMPLETED',pid=os.getpid(),failed_seeds=failed,events=events,updated_at=now()))
        if failed:raise RuntimeError(f'Failed seeds: {failed}')
        report_results(output)
    except BaseException:
        for proc,log in active.values():proc.terminate()
        for proc,log in active.values():proc.wait();log.close()
        raise
    finally:lockfile.close()


def report_results(output):
    import csv
    import statistics
    summary=status(output)
    if summary['status_counts']!={'COMPLETED':10}:raise ValueError('All ten seeds must finish before literature matching')
    with (CASE/'gold/entero11.csv').open() as stream:gold=list(csv.DictReader(stream))
    rows=[]
    for seed in SEEDS:
        state=StateStore.load(output/f'seed{seed}/state.json')
        valid=[c for c in state.candidates.candidates if c.constraint_check.passed]
        hits=[r['name'] for r in gold if any(c.sequence==r['modified_sequence'] and list(c.operations)==json.loads(r['operations_json']) for c in valid)]
        qualified=sum(c.external_evaluation is not None and c.external_evaluation.qualified for c in valid)
        rows.append(dict(seed=seed,unique_valid=len(valid),unique_valid_yield=len(valid),strict_improve_yield=qualified,
            improve_over_valid=100*qualified/len(valid) if valid else 0.0,literature_recall=100*len(hits)/11,hits=hits))
    write_json(output/'results.json',dict(runs=rows,definitions='yield /100 planned slots; exact literature recall /11; not MIC validation'))
    lines=['# Aurein 1.2：开放生成实验','', '| Seed | Unique valid | Unique-valid yield (%) | Strict-improve yield (%) | Improve / valid (%) | 文献结构召回 |',
           '| ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [f'| {r["seed"]} | {r["unique_valid"]} | {r["unique_valid_yield"]:.1f} | {r["strict_improve_yield"]:.1f} | {r["improve_over_valid"]:.1f} | {len(r["hits"])}/11 |' for r in rows]
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','preflight','worker','run','all','status','report'])
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--parallel',type=int,default=10)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();output=args.output_root.resolve()
    if args.command=='prepare':prepare(output)
    elif args.command=='preflight':preflight(output,args.device)
    elif args.command=='worker':worker(output,args.seed,args.device)
    elif args.command in ['run','all']:
        if args.command=='all':preflight(output,args.device)
        run(output,args.parallel)
    elif args.command=='status':print(json.dumps(status(output)))
    elif args.command=='report':report_results(output)

if __name__=='__main__':main()
