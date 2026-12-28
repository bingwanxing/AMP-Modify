"""Audit all OOF series and prepare separate public pools, scores, and sealed truth."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

from experiments.aurein_sequential.dataset import sha256_file, write_json_atomic
from experiments.sequential_10cases.dataset import delta_vs_parent, rdkit_descriptors, seed_case_orders
from single_agent.tools.amp import _sequence_descriptors

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / 'jiayifilter/checkpoints/Ours_v8/seed20260729/oof_pair_predictions.csv'
BENCHMARK_ID = 'query_before_select_signal_pools_v1'
SCORE_COLUMNS = ['pair_prob_improve', 'pair_prob_neutral', 'pair_prob_worsen']


def model_data_root() -> Path:
    override = os.environ.get('AMP_QUERY_MODEL_DATA_ROOT')
    candidates = [Path(override)] if override else [
        ROOT / 'jiayifilter/model_ready',
        Path('/workspace/jiayi/projects/amp_modification/amp_filter/model_ready'),
    ]
    for path in candidates:
        if (path / 'repaired_v10/entity_modeling_table.parquet').is_file():
            return path.resolve()
    raise FileNotFoundError('Set AMP_QUERY_MODEL_DATA_ROOT to the complete model_ready directory')


def opaque(prefix: str, text: str) -> str:
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:16]


def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('invalid candidate structure')
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def audit_split(parent_key: str, modified_keys: list[str], pair_ids: list[str],
                entities: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """Check aliases, every matching pair, and exact eligible OOF pair identifiers."""
    for key in [parent_key, *modified_keys]:
        statuses = set(entities.loc[entities.chemical_entity_key.eq(key), 'split'].dropna().astype(str))
        if statuses != {'test'}:
            raise ValueError(f'entity_not_test_only:{key}:{sorted(statuses)}')
    for key in modified_keys:
        matches = pairs[pairs.parent_entity.eq(parent_key) & pairs.modified_entity.eq(key)]
        if set(matches['split'].dropna().astype(str)) != {'test'}:
            raise ValueError(f'matching_pairs_not_test_only:{key}')
    indexed = pairs.set_index('pair_id')
    if not set(pair_ids).issubset(indexed.index):
        raise ValueError('OOF_pair_missing_from_split')
    rows = indexed.loc[pair_ids]
    if not (rows['split'].eq('test') & rows.pair_quality.eq('A') & rows.pair_model_ready.fillna(False)).all():
        raise ValueError('OOF_pair_not_eligible_test')
    if not rows.parent_entity.eq(parent_key).all() or not set(rows.modified_entity).issubset(modified_keys):
        raise ValueError('OOF_pair_entity_mismatch')



def structure_aliases(entities: pd.DataFrame, smiles: str) -> pd.DataFrame:
    """Find all stereochemically identical structures, including aliases under different keys.

    Formula prefiltering avoids reparsing the full 25k peptide structure table.
    Unassigned formulas are also inspected so missing metadata cannot conceal an alias.
    """
    formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
    formulas = entities['representative_molecular_formula']
    possible = entities[(formulas.eq(formula) | formulas.isna() | formulas.eq(''))
                        & entities.representative_isomeric_smiles.notna()]
    hits = []
    for pid, row in possible.iterrows():
        raw = row.representative_isomeric_smiles
        if not isinstance(raw, str) or not raw.strip():
            continue
        if canonical(raw) == smiles:
            hits.append(pid)
    return entities.loc[hits]


def audit_structure_aliases(entities: pd.DataFrame, structures: list[str],
                            split: pd.DataFrame) -> list[dict[str, Any]]:
    """Return actual train/val overlaps; missing split assignments fail closed as well."""
    overlaps = []
    for smiles in structures:
        for pid, row in structure_aliases(entities, smiles).iterrows():
            statuses = set(split.loc[split.chemical_entity_key.eq(row.chemical_entity_key), 'split'].dropna().astype(str))
            if statuses != {'test'}:
                overlaps.append(dict(peptide_id=int(pid), chemical_entity_key=str(row.chemical_entity_key),
                                     structure_sha256=hashlib.sha256(smiles.encode()).hexdigest(),
                                     splits=sorted(statuses), reason='exact_structure_alias_not_test_only'))
    return overlaps


def build_dataset(*, data_root: Path | None = None, predictions: Path = PREDICTIONS,
                  checkpoint_root: Path | None = None,
                  min_size: int = 6, min_rho: float = .3,
                  min_improve: float = .2, max_improve: float = .6) -> dict[str, Any]:
    """Screen unique chemical candidates; outcomes are used only in this retrospective cohort builder."""
    data_root = data_root or model_data_root()
    checkpoint_root = checkpoint_root or ROOT/'jiayifilter/checkpoints/Ours_v8/seed20260729/checkpoints'
    entity_path = data_root / 'repaired_v10/entity_modeling_table.parquet'
    source_hashes = {str(predictions.resolve()): sha256_file(predictions),
                     str(entity_path.resolve()): sha256_file(entity_path)}
    entities = pd.read_parquet(entity_path, columns=[
        'peptide_id', 'chemical_entity_key', 'parent_family_key', 'parent_sequence',
        'representative_isomeric_smiles', 'representative_molecular_formula', 'modification_macro_categories',
    ]).set_index('peptide_id')
    oof = pd.read_csv(predictions)
    if oof.pair_id.duplicated().any() or not oof['split'].eq('test').all():
        raise ValueError('OOF identifiers must be unique and all rows must be test')
    probs = oof[SCORE_COLUMNS].to_numpy(float)
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError('invalid OOF probabilities')
    if not np.isfinite(oof.delta_log2_MIC).all():
        raise ValueError('nonfinite truth')
    fold_data = {}
    for fold in range(5):
        split_dir = data_root / f'connected_cv_v10/primary/fold_{fold}/splits'
        ep = split_dir / 'entity_parent_family_split.parquet'
        pp = split_dir / 'pair_parent_family_split.parquet'
        fold_data[fold] = (
            pd.read_parquet(ep, columns=['chemical_entity_key', 'split']),
            pd.read_parquet(pp, columns=['pair_id', 'parent_entity', 'modified_entity', 'split', 'pair_quality', 'pair_model_ready']),
        )
        source_hashes.update({str(ep.resolve()): sha256_file(ep), str(pp.resolve()): sha256_file(pp)})
    audits, cases, scores, truth, routes = [], [], {}, {}, []
    for (pid, target), raw in oof.groupby(['source_peptide_id', 'target_family_head'], sort=True):
        if len(raw) < min_size:
            continue
        record: dict[str, Any] = {'source_peptide_id': int(pid), 'target_family': target,
                                  'raw_rows': len(raw), 'included': False, 'reasons': []}
        audits.append(record)
        try:
            parent = entities.loc[int(pid)]
            parent_smiles = canonical(str(parent.representative_isomeric_smiles))
            raw = raw.copy()
            raw['candidate_structure'] = [canonical(str(entities.loc[int(mid)].representative_isomeric_smiles))
                                          for mid in raw.target_peptide_id]
            groups = list(raw.groupby('candidate_structure', sort=True))
            n = len(groups)
            deltas = [float(g.delta_log2_MIC.mean()) for _, g in groups]
            objectives = [float((g.pair_prob_improve-g.pair_prob_worsen).mean()) for _, g in groups]
            rho = float(spearmanr(objectives, [-d for d in deltas]).statistic) if len(set(deltas)) > 1 and len(set(objectives)) > 1 else None
            rate = sum(d <= -1 for d in deltas) / n
            record.update(pool_size=n, improve_count=sum(d <= -1 for d in deltas), improve_rate=rate,
                          spearman_rho=rho, folds=sorted(map(int, raw.cv_fold.unique())))
            if n < min_size: record['reasons'].append('unique_pool_below_min_size')
            if rho is None or not math.isfinite(rho) or rho <= min_rho: record['reasons'].append('rho_not_above_threshold')
            if not min_improve <= rate <= max_improve: record['reasons'].append('improve_rate_outside_interval')
            if len(raw.cv_fold.unique()) != 1: record['reasons'].append('multiple_outer_folds')
            if record['reasons']:
                continue
            fold = int(raw.cv_fold.iloc[0])
            modified_keys = list(set(str(entities.loc[int(mid)].chemical_entity_key) for mid in raw.target_peptide_id))
            audit_split(str(parent.chemical_entity_key), modified_keys, list(raw.pair_id), *fold_data[fold])
            structures = [parent_smiles, *(s for s, _ in groups)]
            alias_overlaps = audit_structure_aliases(entities, structures, fold_data[fold][0])
            record['entity_key_test_only'] = True
            record['exact_structure_alias_overlaps'] = alias_overlaps
            record['outer_test_fold'] = fold
            record['candidate_case_id'] = opaque('Q-', f'{pid}:{target}')
            if alias_overlaps:
                record['joint_test_only_folds_including_structure_aliases'] = [
                    f for f in range(5)
                    if not audit_structure_aliases(entities, structures, fold_data[f][0])
                ]
                record['reasons'].append('exact_structure_aliases_not_test_only')
                continue
            # A parent-as-candidate would make the comparison ill-defined.
            if parent_smiles in {s for s, _ in groups}:
                raise ValueError('parent_structure_present_as_candidate')
            checkpoint = checkpoint_root / f'fold{fold}_seed20260729.pt'
            source_hashes[str(checkpoint.resolve())] = sha256_file(checkpoint)
            case_id = opaque('Q-', f'{pid}:{target}')
            parent_id = opaque('P-', parent_smiles)
            family_id = opaque('F-', str(parent.parent_family_key))
            anchor = str(parent.parent_sequence)
            pdesc = rdkit_descriptors(parent_smiles)
            candidates = []
            route_candidates = []
            for (smiles, g), delta in zip(groups, deltas, strict=True):
                spread = float(np.max(np.abs(g[SCORE_COLUMNS].to_numpy()-g[SCORE_COLUMNS].mean().to_numpy())))
                if spread > 1e-5:
                    raise ValueError('duplicate_structure_predictions_disagree')
                # Multiple assay records are averaged only when their direction agrees.
                dirs = set('improve' if d <= -1 else 'worsen' if d >= 1 else 'neutral' for d in g.delta_log2_MIC)
                if len(dirs) != 1:
                    raise ValueError('duplicate_structure_truth_direction_disagrees')
                cid = opaque('C-', f'{case_id}:{smiles}')
                entity = entities.loc[int(g.target_peptide_id.iloc[0])]
                cdesc = rdkit_descriptors(smiles)
                candidates.append({'candidate_id': cid, 'sequence_anchor': str(entity.parent_sequence),
                                   'isomeric_smiles': smiles,
                                   'modification_class': str(entity.modification_macro_categories) or 'STRUCTURE_CHANGE',
                                   'rdkit_descriptors': cdesc, 'delta_vs_parent': delta_vs_parent(cdesc, pdesc)})
                ps = [float(g[col].mean()) for col in SCORE_COLUMNS]
                direction = ('improve', 'neutral', 'worsen')[int(np.argmax(ps))]
                key = f'{case_id}::{cid}'
                scores[key] = dict(candidate_id=cid, p_improve=ps[0], p_neutral=ps[1], p_worsen=ps[2],
                                   objective_delta=ps[0]-ps[2], predicted_direction=direction)
                truth[key] = dict(candidate_id=cid, display_label=f'entity_{int(g.target_peptide_id.iloc[0])}',
                                  delta_log2_mic=delta, minus_delta_log2_mic=-delta,
                                  improved=delta <= -1, worsened=delta >= 1, neutral=-1 < delta < 1)
                route_candidates.append(dict(candidate_id=cid, peptide_ids=sorted(map(int, g.target_peptide_id.unique())),
                                             pair_ids=list(g.pair_id), chemical_entity_keys=sorted(set(
                                                 str(entities.loc[int(mid)].chemical_entity_key) for mid in g.target_peptide_id))))
            case = dict(case_id=case_id, parent_id=parent_id, parent_family_id=family_id,
                        target_family=target, objective={'property':'antimicrobial_activity','direction':'improve'},
                        parent=dict(sequence_anchor=anchor, isomeric_smiles=parent_smiles,
                                    sequence_descriptors=_sequence_descriptors(anchor), rdkit_descriptors=pdesc),
                        candidates=candidates)
            # Commit only after the entire series passes all checks.
            cases.append(case)
            routes.append(dict(case_id=case_id, source_peptide_id=int(pid), outer_test_fold=fold,
                               parent_entity_key=str(parent.chemical_entity_key), candidates=route_candidates,
                               checkpoint=str(checkpoint.resolve()), checkpoint_sha256=source_hashes[str(checkpoint.resolve())],
                               eligibility='parent, all exact-structure aliases and all matching pairs are test-only'))
            record.update(included=True, case_id=case_id, outer_test_fold=fold)
        except (KeyError, ValueError, TypeError) as exc:
            record['reasons'].append(str(exc))
    accepted = {c['case_id'] for c in cases}
    scores = {k:v for k,v in scores.items() if k.split('::')[0] in accepted}
    truth = {k:v for k,v in truth.items() if k.split('::')[0] in accepted}
    return dict(cases=cases, scores=scores, truth=truth,
                audit=dict(criteria=dict(min_size=min_size, rho_strictly_above=min_rho,
                                         improve_rate_interval_inclusive=[min_improve,max_improve]),
                           selection_scope='retrospective outcome-conditioned cohort; not an unbiased generalization test',
                           unique_candidate_rule='canonical isomeric SMILES; average duplicate assay records with consistent directions',
                           series=audits, routes=routes, source_sha256=source_hashes))



def build_aurein_dataset() -> dict[str, Any]:
    """Use the existing entero11 pool and dedicated star-holdout scores, without outcome screening."""
    from experiments.aurein_sequential.dataset import DEFAULT_AUREIN_DIR, DEFAULT_JIAYIFILTER_DIR
    from experiments.sequential_10cases.dataset import _build_aurein_case, audit_10case_no_leakage

    case, raw_scores, truth, checkpoints, blocklist = _build_aurein_case(DEFAULT_AUREIN_DIR, DEFAULT_JIAYIFILTER_DIR)
    audit_10case_no_leakage({'cases': [case]}, raw_scores, blocklist)
    score_fields = ('candidate_id', 'p_improve', 'p_neutral', 'p_worsen', 'objective_delta', 'predicted_direction')
    scores = {key: {field: value[field] for field in score_fields} for key, value in raw_scores.items()}
    paths = [DEFAULT_AUREIN_DIR/'gold/entero11.csv', DEFAULT_AUREIN_DIR/'search_case.json',
             DEFAULT_AUREIN_DIR/'holdout_blocklist.json', DEFAULT_AUREIN_DIR/'AGENT_HANDOFF.md']
    hashes = {str(path.resolve()): sha256_file(path) for path in paths}
    for fold in range(5):
        path = DEFAULT_AUREIN_DIR/f'checkpoints/Ours_v8/seed20260729/checkpoints/fold{fold}_seed20260729.pt'
        hashes[str(path.resolve())] = checkpoints[f'aurein_{path.name}']
    return dict(cases=[case], scores=scores, truth=truth,
                audit=dict(dataset_mode='aurein', criteria=None,
                           selection_scope='user-specified Aurein entero11 pool; no correlation or outcome-rate filtering',
                           evaluator_mode='dedicated_aurein_star_holdout_5fold_seed20260729',
                           training_protocol='Existing handoff: remove 45 eligible parent-star pairs and external variant MIC rows; retain parent absolute MIC. Frozen entero11 probabilities, not default OOF.',
                           scope='Reuse existing supplied star-holdout assets; not a new exact-structure alias training audit or independent external validation.',
                           series=[dict(case_id=case['case_id'], included=True, pool_size=len(case['candidates']),
                                        spearman_rho=None, reason='user_named_pool_without_screening')],
                           routes=[dict(case_id=case['case_id'], source_peptide_id=900000000,
                                        outer_test_fold=None, evaluator_mode='dedicated_star_holdout_5fold',
                                        checkpoints_sha256=checkpoints)], source_sha256=hashes))


def prepare_dataset(output_root: Path, *, seeds=(42,43,44), dataset="signal", **kwargs) -> dict[str, Any]:
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f'refusing to overwrite existing experiment: {output_root}')
    if dataset == 'aurein':
        if kwargs:
            raise ValueError('Aurein mode uses its frozen dedicated assets; generic OOF overrides are not accepted')
        data = build_aurein_dataset()
    elif dataset == 'signal':
        data = build_dataset(**kwargs)
    else:
        raise ValueError(f'unknown dataset: {dataset}')
    if not data['cases']:
        raise ValueError('no series satisfies the frozen inclusion and exact-structure test-only criteria; run audit for details')
    output_root.mkdir(parents=True, exist_ok=True)
    private = output_root/'private'
    private.mkdir(mode=0o700)
    write_json_atomic(output_root/'planner_pools.json',dict(benchmark_id=BENCHMARK_ID,cases=data['cases']))
    for name, payload in [('evaluator_scores',{'scores':data['scores']}), ('mic_truth',{'truth':data['truth']}),
                          ('cohort_audit',data['audit'])]:
        write_json_atomic(private/f'{name}.json',payload,private=True)
    return dict(case_count=len(data['cases']),total_candidates=sum(len(c['candidates']) for c in data['cases']),
                orders=seed_case_orders(data['cases'],seeds),audit=data['audit'])


def write_audit_report(output_root: Path, audit: dict[str, Any]) -> dict[str, Any]:
    """Save a reproducible screening audit even when every proposed pool is excluded."""
    output_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_root/'cohort_audit.json', audit, private=True)
    screened = [r for r in audit['series'] if r.get('entity_key_test_only')]
    included = [r for r in audit['series'] if r['included']]
    lines = [
        '# 总查询预算实验：候选池与结构重复泄漏审计', '',
        '筛选条件固定为：规范化异构SMILES去重后N≥6、Spearman ρ>0.3、实测改善率在[20%,60%]。ρ比较预测概率差与实测−Δlog₂(MIC)。', '',
        f"审计了 {len(audit['series'])} 个原始记录数≥6的系列；有 {len(screened)} 个系列通过数值筛选及实体key级test-only审核；最终满足精确结构隔离的系列为 **{len(included)}**。", '',
        '## 按严格数值条件筛出的系列', '',
        '| 母肽ID | 目标菌科 | N | 改善比例 | ρ | OOF折 | 同结构非test副本ID（split） | 可用的全结构test-only折 |',
        '|---|---|---:|---:|---:|---:|---|---|',
    ]
    for r in screened:
        overlaps = r.get('exact_structure_alias_overlaps', [])
        alias_text = '; '.join(f"{x['peptide_id']} ({'/'.join(x['splits']) or 'missing'})" for x in overlaps) or '无'
        folds = r.get('joint_test_only_folds_including_structure_aliases', [r['outer_test_fold']])
        lines.append(f"| {r['source_peptide_id']} | {r['target_family']} | {r['pool_size']} | {r['improve_rate']:.1%} | {r['spearman_rho']:.4f} | {r['outer_test_fold']} | {alias_text} | {folds} |")
    lines += ['', '## 结论与执行边界', '',
              '- 实体key级OOF隔离不能排除同一分子以不同key或肽ID进入训练集。这里按分子式预筛后比较规范化异构SMILES，检查所有同结构实体的split；val、train或缺失split均拒绝入选。',
              '- 上表列出所有同结构非test副本及是否存在同时隔离全部副本的现成折；存在这些副本的池不会使用当前OOF概率进入正式实验。',
              '- 先前启动的运行已停止并标为INVALIDATED，不生成正式效果比较。用户选择先交付实现和审计，待有干净分数后再跑；未重新训练。',
              '- 更换为干净模型及对应预测、重新冻结队列前，需要重新执行本审计；不能只换一个checkpoint路径继续使用旧OOF分数。', '',
              '## 全部系列的筛选记录', '',
              '| 母肽ID | 目标菌科 | 原始记录 | 去重N | 改善比例 | ρ | 入选 | 排除原因 |',
              '|---|---|---:|---:|---:|---:|---|---|']
    for r in audit['series']:
        rate = f"{r['improve_rate']:.1%}" if 'improve_rate' in r else '—'
        rho = f"{r['spearman_rho']:.4f}" if r.get('spearman_rho') is not None else '—'
        lines.append(f"| {r['source_peptide_id']} | {r['target_family']} | {r['raw_rows']} | {r.get('pool_size','—')} | {rate} | {rho} | {r['included']} | {'; '.join(r['reasons'])} |")
    lines += ['', 'cohort_audit.json 保存使用的源文件SHA-256、精确结构哈希、实体key、split和完整排除原因。', '']
    (output_root/'AUDIT.md').write_text('\n'.join(lines), encoding='utf-8')
    summary = dict(status='AUDITED', output_root=str(output_root), raw_series=len(audit['series']),
                   numerical_and_key_eligible=len(screened), fully_structure_isolated=len(included))
    print(json.dumps(summary, ensure_ascii=False))
    return summary
