"""Audit frozen Q3 pools and summarize recall and recommendations."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

from experiments.buft_generation.run import AGENT_METHODS, JOBS, METHODS, SEEDS, _directory, _done, verify_search_lock
from experiments.extra11.run import digest, read_json
from experiments.q3_ikq.open_50 import SLOTS
from experiments.q3_ikq.run import CASE
from single_agent.exp6_pilot import write_json
from single_agent.proposal_benchmark import _agent_proposal_slot_count
from single_agent.state import StateStore
from single_agent.tools.jiayifilter import pair_effect_direction
from smiles.compiler import CandidateStructureCompiler

METHOD_NAMES = {
    "feedback": "Feedback Agent", "no_evaluator": "No-evaluator", "raw_llm": "直接 LLM",
    "retrieval_only": "仅检索", "random": "Registry-random",
}


def _recommendations(method: str, candidates: list[dict], evaluations: dict) -> list[dict]:
    return [row for row in candidates if method != "feedback" or evaluations[row["candidate_id"]]["qualified"]]


def _gold(state, compiler: CandidateStructureCompiler) -> dict:
    with (CASE / "gold/gold_pairs.csv").open(encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["role"] == "search_gold" and row["target_family"] == state.task.target_family
        ]
    targets = {}
    for row in rows:
        if row["parent_sequence"] != state.task.source_sequence:
            raise ValueError("Gold parent differs from the frozen task")
        operation = {
            "type": "LIPIDATION", "attachment_site": {"kind": "N_TERMINUS"}, "lipid_id": row["lipid_id"],
        }
        structure = compiler.compile_with_parent_context(
            state.task.source_sequence, [operation], state.task.parent_chemical_context.to_dict(),
        )
        targets[structure.structure_key] = {
            "variant": row["library_name"], "actual_direction": row["actual_direction"],
        }
    if len(targets) != 10 or len(rows) != 10:
        raise ValueError("Expected ten distinct Q3 gold structures")
    return targets


def _measure(output: Path, job: tuple[str, int], state, compiler, gold: dict) -> tuple[dict, list[dict]]:
    method, seed = job
    directory = _directory(output, job)
    pool_path = directory / "locked-pool.json"
    pool = read_json(pool_path)
    proposals = pool["proposals"]
    evaluation = read_json(directory / "evaluations.json")
    if (pool["method"], pool["seed"]) != job or [p["proposal_index"] for p in proposals] != list(range(1, SLOTS + 1)):
        raise ValueError(f"Q3 slot ledger or identity mismatch for {job}")
    if not 0 <= pool["consumed_slots"] <= SLOTS or (method not in AGENT_METHODS and pool["consumed_slots"] != SLOTS):
        raise ValueError(f"Invalid budget accounting for {job}")
    if method != "feedback" and (
        not _done(output, job, "score") or evaluation["pool_sha256"] != digest(pool_path)
    ):
        raise ValueError(f"Q3 control scoring incomplete for {job}")
    scores = evaluation["evaluations"]
    candidates = [p for p in proposals if p["status"] == "VALID_UNIQUE"]
    if len(candidates) != len(scores) or {p["candidate_id"] for p in candidates} != set(scores):
        raise ValueError(f"Q3 scoring coverage differs from the unique pool for {job}")
    recommendations = _recommendations(method, candidates, scores)
    if method in AGENT_METHODS:
        search = StateStore.load(directory / "state.json")
        if _agent_proposal_slot_count(search) != pool["consumed_slots"] or (
            search.search.iteration > 50 or len(search.memory.tool_history) > 150
        ):
            raise ValueError(f"Q3 search exceeded its budgets for {job}")
        if method == "no_evaluator" and (
            any(candidate.external_evaluation for candidate in search.candidates.candidates)
            or any(obs.result.get("evaluations") for obs in search.memory.tool_history if obs.tool == "evaluate_candidates")
            or any(item["action"] == "VERIFY" for item in search.memory.decision_history)
        ):
            raise ValueError("No-evaluator received screening feedback")
        if method == "feedback" and {
            candidate.id for candidate in search.candidates.candidates
            if candidate.external_evaluation is not None and candidate.external_evaluation.qualified
        } != {p["candidate_id"] for p in recommendations}:
            raise ValueError("Feedback recommendations differ from the frozen search state")

    by_structure = {}
    for proposal in candidates:
        operations = proposal["normalized_operations"]
        if len(operations) != 1 or operations[0]["type"] != "LIPIDATION":
            continue
        if operations[0]["attachment_site"]["kind"] != "N_TERMINUS":
            continue
        key = compiler.compile_with_parent_context(
            state.task.source_sequence, operations, state.task.parent_chemical_context.to_dict(),
        ).structure_key
        by_structure.setdefault(key, proposal)
    ranks = {p["candidate_id"]: rank for rank, p in enumerate(recommendations, start=1)}
    variants = []
    for key, target in gold.items():
        proposal = by_structure.get(key, {})
        cid = proposal.get("candidate_id")
        variants.append({
            "method": method, "seed": seed, "variant": target["variant"],
            "actual_direction": target["actual_direction"], "first_hit_slot": proposal.get("proposal_index"),
            "recommended": cid in ranks, "recommendation_position": ranks.get(cid),
            "evaluator_direction": pair_effect_direction(scores[cid]["secondary_scores"]) if cid else None,
        })
    hit_count = sum(row["first_hit_slot"] is not None for row in variants)
    recommended_matches = sum(row["recommended"] for row in variants)
    return {
        "method": method, "seed": seed, "planned_slots": SLOTS, "consumed_slots": pool["consumed_slots"],
        "unique_valid": len(candidates), "recommended": len(recommendations),
        "hits": hit_count, "recall_pct": 100 * hit_count / len(gold),
        "recommended_matches": recommended_matches,
        "predicted_improve": sum(value["qualified"] for value in scores.values()),
        "model_calls": pool["model_calls"],
    }, variants


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown(metrics: list[dict], variants: list[dict]) -> str:
    headers = [
        f"| 方法 | 文献命中数 / 10 | Recall@{SLOTS} | 去重有效候选数 | 推荐总数 | 其中推荐的文献结构 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines = [
        f"# Q3 IKQ 五方法开放生成（每次 {SLOTS} 槽）", "",
        "种子 42、43、44，每次从独立初始状态出发。无效、重复和空缺均占计划槽。文献召回以 10 条 N 端单步脂化结构为分母。", "",
        "Feedback Agent 的推荐名单仅包含搜索中判为改善的去重有效候选。四个对照组推荐全部去重有效候选，事后评分用于分析。", "",
        "## 方法汇总", "",
        "各列为三个种子的均值 ± 样本标准差。", "",
        *headers,
    ]
    for method in METHODS:
        group = [row for row in metrics if row["method"] == method]
        cells = []
        for key in ("hits", "recall_pct", "unique_valid", "recommended", "recommended_matches"):
            values = [row[key] for row in group]
            unit = "%" if key == "recall_pct" else ""
            cells.append(f"{mean(values):.2f}{unit} ± {stdev(values):.2f}{unit}")
        lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(cells) + " |")

    lines.extend([
        "", "## 逐种子结果", "",
        f"| 方法 | 种子 | 已用提案槽 | 文献命中数 | Recall@{SLOTS} | 去重有效候选数 | 推荐总数 | 其中推荐的文献结构 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in metrics:
        lines.append(
            f"| {METHOD_NAMES[row['method']]} | {row['seed']} | {row['consumed_slots']} | {row['hits']}/10 | "
            f"{row['recall_pct']:.0f}% | {row['unique_valid']} | {row['recommended']} | {row['recommended_matches']} |"
        )

    labels = " | ".join(METHOD_NAMES[method] for method in METHODS)
    lines.extend([
        "", "## 逐文献结构", "",
        "每格为命中种子数 → 推荐种子数（分母均为 3）。逐种子首中槽位与推荐位次见 variant_results.csv。",
        "推荐位次按首次生成顺序在去重推荐名单内编号。", "",
        f"| 文献修饰 | 实测方向 | {labels} |",
        "| --- | --- | " + " | ".join([":---:"] * len(METHODS)) + " |",
    ])
    grouped = {row["variant"]: row["actual_direction"] for row in variants}
    directions = {"improve": "改善", "neutral": "中性", "worsen": "恶化"}
    for variant, direction in grouped.items():
        cells = []
        for method in METHODS:
            group = [row for row in variants if row["variant"] == variant and row["method"] == method]
            cells.append(f"{sum(row['first_hit_slot'] is not None for row in group)} → {sum(row['recommended'] for row in group)}")
        lines.append(f"| {variant} | {directions[direction]} | " + " | ".join(cells) + " |")
    lines.extend(["", "仅检索的三个种子使用同一确定性策略。三个种子是同一母肽的算法重复。", ""])
    return "\n".join(lines)


def report(output: Path) -> None:
    lock = verify_search_lock(output)
    protocol = read_json(output / "protocol.json")
    state = StateStore.load(output / "initial-state.json")
    if protocol["initial_state_fingerprint"] != state.fingerprint():
        raise ValueError("Frozen Q3 parent task changed")
    compiler = CandidateStructureCompiler()
    gold = _gold(state, compiler)
    metrics, variants = [], []
    for job in JOBS:
        run, hits = _measure(output, job, state, compiler, gold)
        metrics.append(run)
        variants.extend(hits)
    _write_csv(output / "run_metrics.csv", metrics)
    _write_csv(output / "variant_results.csv", variants)
    (output / "REPORT.md").write_text(_markdown(metrics, variants), encoding="utf-8")
    write_json(output / "validation.json", {
        "status": "PASS", "runs": len(metrics), "seeds": SEEDS, "methods": METHODS, "variant_rows": len(variants),
        "protocol_sha256": lock["protocol_sha256"], "search_lock_sha256": digest(output / "SEARCH_LOCK.json"),
        "gold_sha256": digest(CASE / "gold/gold_pairs.csv"),
        "evaluation_sha256": {
            str(_directory(output, job).relative_to(output)): digest(_directory(output, job) / "evaluations.json")
            for job in JOBS
        },
    })
    print(f"PASS {len(metrics)} runs. Report at {output / 'REPORT.md'}", flush=True)
