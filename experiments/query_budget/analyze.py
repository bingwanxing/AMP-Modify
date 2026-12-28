"""Analyze locked selections; do not count duplicate budgets or seeds as independent families."""
from __future__ import annotations

from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

from experiments.aurein_sequential.analyze import verify_lock
from experiments.aurein_sequential.dataset import write_json_atomic
from experiments.sequential_10cases.analyze import _combinatorial_null_case, _evaluate_subset

METHODS=('no_evaluator','full_budget_3','full_budget_6','full_budget_all',
         'evaluator_static_top_b_delta','uniform_random_exact')
METRICS=('true_improve_hit_rate','true_improve_recall','worsen_rate',
         'mean_minus_delta_log2_mic','best_minus_delta_log2_mic','worst_minus_delta_log2_mic')


def paired_pvalue(differences: list[float]) -> float:
    """Exact two-sided sign-flip test on independent group means, including zero differences."""
    observed=abs(mean(differences))
    total=0
    hits=0
    for signs in itertools.product((-1,1),repeat=len(differences)):
        value=abs(mean(s*d for s,d in zip(signs,differences,strict=True)))
        hits+=value>=observed-1e-12
        total+=1
    return hits/total


def aggregate_cases(cases: list[dict],extract,*,family_equal: bool) -> float:
    if not family_equal: return mean(extract(c) for c in cases)
    groups=defaultdict(lambda:defaultdict(list))
    for c in cases: groups[c['parent_family_id']][c['parent_id']].append(extract(c))
    return mean(mean(mean(vals) for vals in parents.values()) for parents in groups.values())


def analyze_run(output_root: Path) -> dict:
    if (output_root/'INVALIDATED.json').exists():
        raise ValueError('invalidated run cannot be analyzed as formal experimental evidence')
    lock=verify_lock(output_root)
    config=json.loads((output_root/'frozen_config.json').read_text())
    pools=json.loads((output_root/'planner_pools.json').read_text())['cases']
    scores=json.loads((output_root/'private/evaluator_scores.json').read_text())['scores']
    # First deserialization of sealed outcomes in the run/analyze process.
    truth=json.loads((output_root/'private/mic_truth.json').read_text())['truth']
    audit=json.loads((output_root/'private/cohort_audit.json').read_text())
    aurein=config.get('dataset_mode')=='aurein'
    family_count=len({c['parent_family_id'] for c in pools})
    trajectories=json.loads((output_root/'trajectories.json').read_text())['trajectories']
    calls=[json.loads(line) for line in (output_root/'model_calls.jsonl').read_text().splitlines() if line.strip()]
    per_case=[]
    csv_rows=[]
    seed_rows=[]
    for case in pools:
        cid=case['case_id']
        ids=[c['candidate_id'] for c in case['candidates']]
        case_truth={i:truth[f'{cid}::{i}'] for i in ids}
        improves=sum(t['improved'] for t in case_truth.values())
        null_subsets,random_summary=_combinatorial_null_case(ids,case_truth)
        ranked=sorted(ids,key=lambda i:(-scores[f'{cid}::{i}']['objective_delta'],
                                        -scores[f'{cid}::{i}']['p_improve'],i))
        methods={}
        for method in METHODS:
            if method=='uniform_random_exact':
                methods[method]={'by_budget':random_summary,'actual_queries':0.0,'effective_query_budget':0,
                                 'llm_calls':0.0,'total_tokens':0.0}
            elif method=='evaluator_static_top_b_delta':
                methods[method]={'by_budget':{b:_evaluate_subset(ranked[:b],case_truth,improves,null_subsets[b]) for b in range(1,5)},
                                 'actual_queries':len(ids),'effective_query_budget':len(ids),'llm_calls':0.0,'total_tokens':0.0}
            else:
                selected=[r for r in trajectories if r['case_id']==cid and r['method']==method]
                if sorted(r['seed'] for r in selected)!=sorted(config['seeds']):
                    raise ValueError(f'missing/duplicate seed trajectories: {cid}/{method}')
                per_seed=[]
                for row in selected:
                    canonical_arm=row['arm']
                    used_calls=[r for r in calls if (r['case_id'],r['seed'],r['arm'])==(cid,row['seed'],canonical_arm)]
                    budgets={b:_evaluate_subset(row['selected_ids'][:b],case_truth,improves,null_subsets[b]) for b in range(1,5)}
                    budget_q={b:row['steps'][b-1]['queries_used'] for b in range(1,5)}
                    tokens=sum((r.get('usage') or {}).get('total_tokens',0) for r in used_calls)
                    per_seed.append(dict(seed=row['seed'],by_budget=budgets,queries_by_budget=budget_q,
                                         selected_ids=row['selected_ids'],queries=row['queries'],
                                         selected_labels=[case_truth[i]['display_label'] for i in row['selected_ids']],
                                         query_labels_by_round={rnd:[case_truth[q['candidate_id']]['display_label'] for q in row['queries'] if q['round']==rnd] for rnd in range(1,5)},
                                         actual_queries=row['actual_queries'],llm_calls=len(used_calls),total_tokens=tokens,
                                         shared_execution_id=row['shared_execution_id']))
                    seed_rows.append(dict(case_id=cid,seed=row['seed'],method=method,
                                          shared_execution_id=row['shared_execution_id'],actual_queries=row['actual_queries'],
                                          llm_calls=len(used_calls),total_tokens=tokens,
                                          **{k:budgets[4][k] for k in METRICS}))
                methods[method]=dict(per_seed=per_seed,
                    by_budget={b:{**{k:mean(s['by_budget'][b][k] for s in per_seed) for k in METRICS},
                                  'queries_used':mean(s['queries_by_budget'][b] for s in per_seed)} for b in range(1,5)},
                    actual_queries=mean(s['actual_queries'] for s in per_seed),
                    effective_query_budget=selected[0]['effective_query_budget'],
                    llm_calls=mean(s['llm_calls'] for s in per_seed),total_tokens=mean(s['total_tokens'] for s in per_seed))
        for method in METHODS:
            methods[method]['recall_auc']=mean(methods[method]['by_budget'][b]['true_improve_recall'] for b in range(1,5))
            methods[method]['hit_rate_auc']=mean(methods[method]['by_budget'][b]['true_improve_hit_rate'] for b in range(1,5))
        entry={k:case[k] for k in ('case_id','parent_id','parent_family_id','target_family')}
        route=next(r for r in audit['routes'] if r['case_id']==cid)
        cohort=next(r for r in audit['series'] if r.get('case_id')==cid)
        entry.update(pool_size=len(ids),total_improve=improves,source_peptide_id=route['source_peptide_id'],
                     spearman_rho=cohort['spearman_rho'],outer_test_fold=route['outer_test_fold'],methods=methods)
        per_case.append(entry)
        for method in METHODS:
            for b in range(1,5):
                csv_rows.append(dict(scope=cid,method=method,budget_b=b,
                                     actual_queries=methods[method]['by_budget'][b].get('queries_used',methods[method]['actual_queries']),
                                     **{k:methods[method]['by_budget'][b][k] for k in METRICS}))
    aggregations={}
    for family_equal in (False,True):
        scope='family_equal_weight' if family_equal else 'case_equal_weight'
        aggregate={}
        for method in METHODS:
            extract=lambda c,key: c['methods'][method][key]
            aggregate[method]={key:aggregate_cases(per_case,lambda c,k=key:extract(c,k),family_equal=family_equal)
                               for key in ('actual_queries','llm_calls','total_tokens','recall_auc','hit_rate_auc')}
            aggregate[method]['by_budget']={b:{k:aggregate_cases(per_case,lambda c:c['methods'][method]['by_budget'][b][k],
                                                                 family_equal=family_equal) for k in METRICS} for b in range(1,5)}
        aggregations[scope]=aggregate
    comparisons=[]
    for method in ('full_budget_3','full_budget_6','full_budget_all'):
        for metric in METRICS:
            family_parents=defaultdict(lambda:defaultdict(list))
            for c in per_case:
                d=c['methods'][method]['by_budget'][4][metric]-c['methods']['no_evaluator']['by_budget'][4][metric]
                family_parents[c['parent_family_id']][c['parent_id']].append(d)
            differences=[mean(mean(vals) for vals in parents.values()) for parents in family_parents.values()]
            comparisons.append(dict(method=method,metric=metric,budget_b=4,
                                    unit='family (within-family parent and case means; seeds averaged first)',
                                    independent_families=len(differences),mean_full_minus_no_evaluator=mean(differences),
                                    two_sided_exact_sign_flip_p=paired_pvalue(differences),
                                    interpretation=f'exploratory; {config["cohort_selection"]}; multiple metrics; {family_count} independent families'))
    analysis=dict(protocol=config,lock_summary={k:v for k,v in lock.items() if k!='sha256'},per_case=per_case,
                  aggregations=aggregations,paired_comparisons=comparisons,
                  same_execution_aliases=[dict(case_id=c['case_id'],seed=r['seed'],methods=['full_budget_6','full_budget_all'],
                                              shared_execution_id=r['shared_execution_id'])
                                          for c in per_case if c['pool_size']<=6
                                          for r in c['methods']['full_budget_6']['per_seed']],
                  cohort_audit=audit)
    write_json_atomic(output_root/'analysis.json',analysis,private=True)
    for name,rows in [('metrics_by_budget.csv',csv_rows),('per_seed_metrics.csv',seed_rows),('paired_comparisons.csv',comparisons)]:
        with (output_root/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report=[
        '# Aurein 1.2：先查询再选择的总查询预算实验' if aurein else '# 先查询再选择：有信号候选池的总查询预算实验', '',
        '按用户指定，复用Aurein entero11的11候选池及专用star-holdout冻结概率，不按相关性或改善率筛池。'
        if aurein else '本实验按实测相关性和改善率预先筛池，属于回顾性条件实验，不能代表一般候选池上的无偏效果。', '',
        '## 实验协议', '',
        f"- 种子 {', '.join(map(str,config['seeds']))}；4轮，每轮选1个不同候选；全部相对同一原始母肽。",
        '- 查询预算取3、6、N，是全程上限，不设每轮配额，不强制用尽。每轮inspect提交任意大小的一批未选、未查候选（含空批），收到预测分数后再select。分数缓存，选点不附赠分数，可选未查询候选。',
        '- 两臂每轮均有inspect/select两次LLM决策；no_evaluator只进行结构分析，不接收预测分数。各臂从第1轮独立决策，不共享旧实验首选。',
        '- 预算上限相同的配置复用执行并标注别名；no_evaluator仅执行一次后供三档比较。',
        '- 公开结构、私有分数与实测真值分离；选点全部锁定并通过SHA-256后才解锁真值分析。',
    ]
    if aurein:
        report += [
            '- 母肽GLFDIIKKIAESF，继承C端酰胺化；Enterobacteriaceae / E. coli ATCC25922；11个单点Ala变体中实测2改善、2中性、7恶化。K7A缺该菌MIC，不纳入。',
            '- 使用原数据包entero11.csv中的Ours-v8 seed20260729专用star-holdout五折冻结概率，核对五个专用checkpoint哈希，未使用默认OOF。',
            '- 这是复用既有holdout资产的单池比较，并非重新训练或新的结构副本隔离审核，也不是独立外部验证；原协议保留母肽绝对MIC。',
            '- N=11，因此预算3、6、全池11是三种不同配置，分别运行。',
        ]
    else:
        report += ['- 队列筛选：去重后N≥6、Spearman ρ>0.3、实测改善率[20%,60%]。全部精确结构副本及对应配对同折test-only，使用该折OOF；筛池阶段已使用真值。']
    report += ['', '## 主结果（B=4，家族等权；种子先平均）', '',
               '| 方法 | Hit Rate | Recall | Worsen | Mean −Δlog₂(MIC) | Best −Δlog₂(MIC) | Recall AUC | 实际查询/次运行 | LLM调用/次运行 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        g=aggregations['family_equal_weight'][method]; m=g['by_budget'][4]
        report.append(f"| {method} | {m['true_improve_hit_rate']:.1%} | {m['true_improve_recall']:.1%} | {m['worsen_rate']:.1%} | {m['mean_minus_delta_log2_mic']:+.3f} | {m['best_minus_delta_log2_mic']:+.3f} | {g['recall_auc']:.3f} | {g['actual_queries']:.2f} | {g['llm_calls']:.1f} |")
    report += ['', '## 随选点预算变化的实测表现', '',
               '| 选点预算B | 方法 | Hit Rate | Recall | Worsen | Mean −Δlog₂(MIC) |',
               '|---:|---|---:|---:|---:|---:|']
    for b in range(1,5):
        for method in METHODS:
            m=aggregations['family_equal_weight'][method]['by_budget'][b]
            report.append(f"| {b} | {method} | {m['true_improve_hit_rate']:.1%} | {m['true_improve_recall']:.1%} | {m['worsen_rate']:.1%} | {m['mean_minus_delta_log2_mic']:+.3f} |")
    report += ['', '## 与no_evaluator的配对差异', '',
               f'先平均种子再按母肽/家族汇总；本次只有{family_count}个肽家族，双侧精确符号翻转检验的最小可达p={2**(1-family_count):.3f}，不支持跨家族p<0.05的结论。', '',
               '| 方法 | B=4 Mean −Δlog₂差值 | 探索性p | B=4 Hit Rate差值 |', '|---|---:|---:|---:|']
    for method in ('full_budget_3','full_budget_6','full_budget_all'):
        potency=next(r for r in comparisons if r['method']==method and r['metric']=='mean_minus_delta_log2_mic')
        hit=next(r for r in comparisons if r['method']==method and r['metric']=='true_improve_hit_rate')
        report.append(f"| {method} | {potency['mean_full_minus_no_evaluator']:+.3f} | {potency['two_sided_exact_sign_flip_p']:.3f} | {hit['mean_full_minus_no_evaluator']*100:+.1f}个百分点 |")
    report += ['', '## 各种子的选择顺序与查询分配', '',
               '| 案例 | 种子 | 方法 | R1→R4选择 | R1查询 | R2查询 | R3查询 | R4查询 | 总查询 |',
               '|---|---:|---|---|---|---|---|---|---:|']
    for c in per_case:
        for method in METHODS[:4]:
            for r in c['methods'][method]['per_seed']:
                q=r['query_labels_by_round']
                report.append(f"| {c['case_id']} | {r['seed']} | {method} | {' → '.join(r['selected_labels'])} | {' / '.join(q[1]) or '—'} | {' / '.join(q[2]) or '—'} | {' / '.join(q[3]) or '—'} | {' / '.join(q[4]) or '—'} | {r['actual_queries']} |")
    report += ['', '## 成本与解释范围', '',
               f"- 正式请求{lock['request_count']}次；异常/不合格响应{lock['invalid_response_count']}次；连通性预检另计。",
               '- per_seed_metrics.csv记录实际查询、LLM请求及token；成本按shared_execution_id去重。',
               '- LLM决策阶段数相同，信息和推理内容会影响token数，不能声称token成本完全相等。',
               '- 高预算不保证效果单调改善；全池档是查询上限N，Agent可以选择不查满。静态全池排序单列为基线。',
               '- 结果反映已有实测池内选择，不提供前瞻湿实验或开放生成搜索结论。', '',
               '运行入口：`./single_agent/run_aurein_query_budget.sh {test|all|status|analyze}`。'
               if aurein else '运行入口：`./single_agent/run_query_budget.sh {audit|test|all|status|analyze}`。', '']
    (output_root/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(dict(status='ANALYZED',output_root=str(output_root),cases=len(per_case))))
    return analysis
