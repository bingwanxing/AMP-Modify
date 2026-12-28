"""Verify frozen search outputs and report precise case-structure recall."""
from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
from statistics import mean, stdev

from experiments.buft_generation.protocol import METHODS, SLOTS, gold_structures, verify
from experiments.buft_generation.run import AGENT_METHODS, JOBS, _directory, _done, verify_search_lock
from experiments.extra11.run import digest, read_json
from single_agent.exp6_pilot import write_json
from single_agent.state import StateStore
from single_agent.tools.jiayifilter import pair_effect_direction
from smiles.compiler import CandidateStructureCompiler

LABELS = {
    "feedback": "Feedback Agent", "no_evaluator": "No-evaluator", "raw_llm": "Raw-LLM",
    "retrieval_only": "Retrieval-only", "random": "Registry-Random",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _first_evaluations(agent_state) -> dict:
    first = {}
    for tool in agent_state.memory.tool_history:
        if tool.tool == "evaluate_candidates":
            for value in tool.result.get("evaluations", []):
                first.setdefault(value["candidate_id"], (tool.round, value))
    return first


def _measure(output: Path, job: tuple[str, int], state, gold: list[dict]) -> tuple[dict, list[dict]]:
    directory = _directory(output, job)
    method, seed = job
    pool = read_json(directory / "locked-pool.json")
    evaluations = read_json(directory / "evaluations.json")
    scores = evaluations["evaluations"]
    proposals = pool["proposals"]
    if (pool["method"], pool["seed"]) != job or [row["proposal_index"] for row in proposals] != list(range(1, SLOTS + 1)):
        raise ValueError(f"Invalid pool identity or slot ledger for {job}")
    if method != "feedback" and evaluations["pool_sha256"] != digest(directory / "locked-pool.json"):
        raise ValueError(f"Scoring is not linked to the frozen pool for {job}")
    observed = {row["candidate_id"] for row in proposals if row["status"].startswith("VALID_")}
    if observed != set(scores) or not 0 <= pool["consumed_slots"] <= SLOTS:
        raise ValueError(f"Scoring coverage or budget mismatch for {job}")

    first_evaluations = {}
    if method in AGENT_METHODS:
        search = StateStore.load(directory / "state.json")
        first_evaluations = _first_evaluations(search)
        if len(search.memory.tool_history) > 150 or search.search.iteration > 50:
            raise ValueError(f"Agent budget exceeded for {job}")
        if method == "no_evaluator" and (
            first_evaluations or any(candidate.external_evaluation for candidate in search.candidates.candidates)
            or any(decision["action"] == "VERIFY" for decision in search.memory.decision_history)
        ):
            raise ValueError(f"No-evaluator search received evaluator feedback for {job}")
        if method == "feedback" and set(first_evaluations) != observed:
            raise ValueError(f"In-loop evaluations missing from the trace for {job}")

    compiler = CandidateStructureCompiler()
    sequence = state.task.source_sequence
    parent = state.task.parent_chemical_context.to_dict()
    by_structure = {}
    keys = {}
    for proposal in proposals:
        if not proposal["status"].startswith("VALID_"):
            continue
        identifier = proposal["candidate_id"]
        if identifier not in keys:
            keys[identifier] = compiler.compile_with_parent_context(
                sequence, proposal["normalized_operations"], parent,
            ).structure_key
        by_structure.setdefault(keys[identifier], proposal)

    hits = []
    for row in gold:
        hit = by_structure.get(row["structure_key"])
        identifier = hit["candidate_id"] if hit else None
        final = scores.get(identifier, {})
        first_round, first = first_evaluations.get(identifier, (None, {}))
        hits.append({
            "method": method, "seed": seed, "variant": row["variant"], "actual_direction": row["actual_direction"],
            "label_fragile": row["label_fragile"], "structure_fidelity": row["structure_fidelity"],
            "first_hit_slot": hit["proposal_index"] if hit else None,
            "first_hit_iteration": hit.get("planner_iteration") if hit else None,
            "first_feedback_iteration": first_round,
            "first_feedback_direction": pair_effect_direction(first["secondary_scores"]) if first else None,
            "final_evaluator_direction": pair_effect_direction(final["secondary_scores"]) if final else None,
            "qualified": final.get("qualified"),
            "qualification_timing": evaluations["evaluation_timing"] if hit else None,
            "outcome": ("未命中" if not hit else "判为改善" if final["qualified"] else
                        "未通过反馈筛选" if method == "feedback" else "事后评分未判为改善"),
        })
    improved = sum(score["qualified"] for score in scores.values())
    count = len(observed)
    counts = Counter(item["status"] for item in proposals)
    recalled = sum(hit["first_hit_slot"] is not None for hit in hits)
    recalled_improve = sum(hit["first_hit_slot"] is not None and hit["actual_direction"] == "improve" for hit in hits)
    return {
        "method": method, "seed": seed, "planned_slots": SLOTS, "consumed_slots": pool["consumed_slots"],
        "unique_valid": count, "unique_structure_keys": len(by_structure), "predicted_improve": improved,
        "unique_valid_yield_pct": 100 * count / SLOTS, "strict_improve_yield_pct": 100 * improved / SLOTS,
        "improve_over_valid_pct": 100 * improved / count if count else None,
        "literature_hits": recalled, "literature_improve_hits": recalled_improve,
        "invalid_proposals": counts["INVALID"], "duplicates": counts["VALID_DUPLICATE"],
        "empty_slots": counts["NO_CANDIDATE"], "model_calls": pool["model_calls"],
        "search_tool_calls": pool["search_tool_calls"],
        "suppressed_evaluator_calls": pool.get("suppressed_evaluator_calls", 0),
        "posthoc_evaluation_batches": evaluations["tool_call_count"],
        "stop_reason": pool["stop_reason"],
    }, hits


def _markdown(rows: list[dict], hits: list[dict], check: dict) -> str:
    fields = ("unique_valid", "unique_valid_yield_pct", "strict_improve_yield_pct",
              "improve_over_valid_pct", "literature_hits", "literature_improve_hits")
    lines = [
        "# BUFT 开放生成实验", "",
        "五种方法各运行 3 个种子（42、43、44）。每次计划 100 槽，Agent 最多 50 轮、150 次工具调用，"
        "每个候选最多 2 步新增编辑。两组 Agent 使用 70 槽单步优先门控。", "",
        "以下为三个种子的均值 ± 样本标准差。产出率以 100 个计划槽为分母，"
        "文献命中按精确结构键判定，改善产出按冻结的 Ours-v8 五折模型判定。", "",
        "| 方法 | Unique valid | Unique-valid yield (%) | Strict-improve yield (%) | Improve / valid (%) | 文献命中 / 4 | 实测改善结构命中 / 3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        formatted = []
        for field in fields:
            values = [row[field] for row in group if row[field] is not None]
            spread = f" ± {stdev(values):.2f}" if len(values) > 1 else ""
            formatted.append(f"{mean(values):.2f}{spread}" if values else "—")
        lines.append(f"| {LABELS[method]} | " + " | ".join(formatted) + " |")

    lines.extend([
        "", "## 首次命中与评估器判定", "",
        "每个单元格给出首次有效命中的计划槽位及最终评分方向。— 表示该次搜索未命中。"
        "只有 Feedback Agent 在搜索期间收到这些评分。", "",
        "| 方法 | 种子 | 2C8（实测最佳） | C16 | C8 | PEG5（实测恶化） |",
        "| --- | ---: | --- | --- | --- | --- |",
    ])
    directions = {"improve": "改善", "neutral": "中性", "worsen": "恶化"}
    for method, seed in JOBS:
        variants = {hit["variant"]: hit for hit in hits if (hit["method"], hit["seed"]) == (method, seed)}
        values = []
        for name in ("2C8", "C16", "C8", "PEG5"):
            hit = variants[name]
            slot = hit["first_hit_slot"]
            values.append(f"{slot} / {directions[hit['final_evaluator_direction']]}" if slot else "—")
        lines.append(f"| {LABELS[method]} | {seed} | " + " | ".join(values) + " |")

    worsen = [hit for hit in hits if hit["variant"] == "PEG5" and hit["first_hit_slot"]]
    feedback = [hit for hit in worsen if hit["method"] == "feedback"]
    rejected = sum(not hit["qualified"] for hit in feedback)
    ranking = " > ".join(check["online_order"])
    lines.extend([
        "", f"Feedback Agent 在 {len(feedback)}/3 个种子命中 PEG5，其中 {rejected} 次未通过改善筛选。"
        "未命中的运行没有该结构的评分记录。", "",
        "## 核验", "",
        f"- 精确结构可达性 {check['reachable']}/4。五折在线评估方向与归档一致，排序为 {ranking}。",
        f"- 逐条编码后，与归档的最大类别概率差为 {check['max_probability_difference']:.5f}。",
        "- 四个对照均在搜索池锁定后评分。原始记录、搜索输入和 15 个候选池可通过哈希核验。",
        "- C8 与 PEG5 的实测方向带有阈值敏感标记。计算结构与数据包中的代理表示进行精确匹配。",
        "- 三个种子是同一母肽的重复运行。仅检索的过程是确定性的。", "",
    ])
    return "\n".join(lines)


def report_results(output: Path) -> None:
    protocol = verify(output)
    lock = verify_search_lock(output)
    case = Path(protocol["case_root"])
    if any(digest(case / name) != expected for name, expected in protocol["gold_hashes"].items()):
        raise ValueError("Archived gold changed since preflight")
    state = StateStore.load(output / "initial-state.json")
    gold, _ = gold_structures(case, state)
    metrics, hits = [], []
    for job in JOBS:
        if job[0] != "feedback" and not _done(output, job, "score"):
            raise ValueError(f"Post-hoc scoring incomplete for {job}")
        row, trace = _measure(output, job, state, gold)
        metrics.append(row)
        hits.extend(trace)
    _write_csv(output / "run_metrics.csv", metrics)
    _write_csv(output / "variant_hits.csv", hits)
    _write_csv(output / "worsen_audit.csv", [hit for hit in hits if hit["actual_direction"] == "worsen"])
    (output / "REPORT.md").write_text(_markdown(metrics, hits, read_json(output / "preflight.json")), encoding="utf-8")
    write_json(output / "validation.json", {
        "status": "PASS", "runs": len(metrics), "variant_rows": len(hits),
        "protocol_sha256": lock["protocol_sha256"], "search_lock_sha256": digest(output / "SEARCH_LOCK.json"),
        "posthoc_evaluation_hashes": {
            str(_directory(output, job).relative_to(output)): digest(_directory(output, job) / "evaluations.json")
            for job in JOBS if job[0] != "feedback"
        },
    })
    print(f"PASS {len(metrics)} runs. Report at {output / 'REPORT.md'}", flush=True)
