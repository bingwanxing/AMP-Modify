"""Validate finalized extra11 searches and export tables without rerunning any model."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

from single_agent.proposal_benchmark import _agent_proposal_slot_count
from single_agent.state import StateStore
from single_agent.tools.jiayifilter import JiayiFilterConfig
from experiments.extra11.run import BUDGET, SEEDS, digest, now, read_json, summarize, write_json


def build_report(experiment: Path) -> dict:
    summary = summarize(experiment)
    protocol = read_json(experiment / "protocol.json")
    inputs = read_json(experiment / "parent-inputs.json")
    scheduler = read_json(experiment / "scheduler.json")
    issues = []
    rows = []
    usage = Counter()
    errors = Counter()
    response_models = Counter()
    manifest = {}

    def check(condition, message):
        if not condition:
            issues.append(message)

    check(len(inputs["cases"]) == 11, "Expected eleven parent-only inputs")
    check(protocol["seeds"] == list(SEEDS), "Unexpected seed protocol")
    check(scheduler["status"] == "COMPLETED", "Scheduler did not finish")
    check(len(summary["runs"]) == 33, "Expected 33 run reports")
    check(digest(Path(inputs["database"])) == inputs["database_sha256"], "Knowledge DB changed")
    initial_tasks = {
        case["case_id"]: StateStore.load(experiment / "inputs" / f"{case['case_id']}.json").task.to_dict()
        for case in inputs["cases"]
    }
    for report in summary["runs"]:
        case_id, seed = report["case_id"], report["seed"]
        tag = f"seed{seed}/{case_id}"
        directory = experiment / tag
        check(report["status"] == "COMPLETED", f"{tag}: not completed")
        state_path = directory / "state.json"
        ledger_path = directory / "model-calls.json"
        if not state_path.is_file() or not ledger_path.is_file():
            issues.append(f"{tag}: missing state or model-call ledger")
            continue
        state = StateStore.load(state_path)
        candidates = state.candidates.candidates
        calls = read_json(ledger_path)
        slots = _agent_proposal_slot_count(state)
        valid = [candidate for candidate in candidates if candidate.constraint_check.passed]
        evaluated = [candidate for candidate in valid if candidate.external_evaluation is not None]
        qualified = [candidate for candidate in evaluated if candidate.external_evaluation.qualified]
        check(state.task.to_dict() == initial_tasks[case_id], f"{tag}: task changed")
        check(slots == report["proposal_slots"] and 0 <= slots <= 100, f"{tag}: proposal-slot mismatch")
        check(state.search.iteration == report["iterations"] and state.search.iteration <= 50,
              f"{tag}: iteration mismatch or overrun")
        tool_calls = 150 - state.search.budget.tool_calls_remaining
        check(tool_calls == report["tool_calls"] and 0 <= tool_calls <= 150, f"{tag}: tool budget mismatch")
        check(len(candidates) == report["candidates"], f"{tag}: candidate count mismatch")
        check(len({candidate.id for candidate in candidates}) == len(candidates), f"{tag}: duplicate candidate IDs")
        check(len(evaluated) == len(valid) == report["evaluated"], f"{tag}: missing real evaluation")
        check(len(qualified) == report["qualified"], f"{tag}: qualified count mismatch")
        check(len(calls) == report["model_calls"], f"{tag}: model ledger mismatch")
        check(report["stop_reason"] in {"PROPOSAL_BUDGET", "ITERATION_BUDGET"}, f"{tag}: unexpected stop")
        if report["stop_reason"] == "PROPOSAL_BUDGET":
            check(slots == 100, f"{tag}: full proposal budget was not consumed")
        elif report["stop_reason"] == "ITERATION_BUDGET":
            check(state.search.iteration == 50 and slots < 100, f"{tag}: invalid iteration-budget stop")
        for candidate in evaluated:
            scores = candidate.external_evaluation.secondary_scores
            probabilities = [scores[f"pair_{direction}_probability"] for direction in ("improve", "neutral", "worsen")]
            check(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                  and abs(sum(probabilities) - 1) < 1e-5, f"{tag}/{candidate.id}: invalid probabilities")
            check(math.isfinite(candidate.objective_delta), f"{tag}/{candidate.id}: invalid objective delta")
        for call in calls:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[key] += (call.get("usage") or {}).get(key, 0)
            response_models[call.get("response_model") or "unreported"] += 1
            if call["status"] != "VALID":
                errors[call.get("error") or call.get("semantic_or_policy_error") or "Schema validation failure"] += 1
        for path in (state_path, ledger_path, directory / "run-report.json"):
            manifest[str(path.relative_to(experiment))] = digest(path)
        rows.append({
            "case_id": case_id, "seed": seed, "status": report["status"],
            "stop_reason": report["stop_reason"], "proposal_slots": slots,
            "unique_candidates_within_run": len(candidates), "valid": len(valid),
            "evaluated": len(evaluated), "predicted_qualified": len(qualified),
            "iterations": state.search.iteration, "tool_calls": tool_calls,
            "model_calls": len(calls), "invalid_model_calls": report["invalid_calls"],
            "device": report["device"], "parent_fidelity": report["parent_fidelity"],
            "elapsed_seconds": round((datetime.fromisoformat(report["finished_at"]) -
                                      datetime.fromisoformat(report["started_at"])).total_seconds(), 2),
        })
    for previous, current in zip(SEEDS, SEEDS[1:]):
        previous_runs = [r for r in summary["runs"] if r["seed"] == previous]
        current_runs = [r for r in summary["runs"] if r["seed"] == current]
        if all("finished_at" in r for r in previous_runs) and all("started_at" in r for r in current_runs):
            check(max(datetime.fromisoformat(r["finished_at"]) for r in previous_runs) <=
                  min(datetime.fromisoformat(r["started_at"]) for r in current_runs),
                  f"Seeds {previous} and {current} overlapped")
        else:
            issues.append("Cannot verify seed barrier because timestamps are missing")
    starts = [event for event in scheduler["events"] if event["event"] == "SEED_START"]
    reductions = [event for event in scheduler["events"] if event["event"] == "REDUCE_PARALLELISM"]
    validation = {
        "status": "PASSED" if not issues else "FAILED", "validated_at": now(),
        "expected_runs": 33, "checked_runs": len(rows), "issues": issues,
        "seed_barrier_verified": not any("overlapped" in item or "barrier" in item for item in issues),
        "initial_parallelism_per_seed": {str(event["seed"]): event["parallelism"] for event in starts},
        "concurrency_reductions": reductions,
        "artifact_hashes": manifest,
        "evaluator_checkpoint_hashes": {
            str(path): digest(path) for path in JiayiFilterConfig.from_environment().checkpoint_paths
        },
        "hash_scope": "post-run verification snapshot; not a pre-run model/encoder lock manifest",
    }
    write_json(experiment / "validation.json", validation)
    if rows:
        with (experiment / "run_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    stats = {
        "runs": len(rows), "full_proposal_budget_runs": sum(row["proposal_slots"] == 100 for row in rows),
        "iteration_limit_runs": [row for row in rows if row["stop_reason"] == "ITERATION_BUDGET"],
        "proposal_slots": sum(row["proposal_slots"] for row in rows),
        "sum_of_within_run_unique_candidates": sum(row["unique_candidates_within_run"] for row in rows),
        "sum_of_predicted_qualified": sum(row["predicted_qualified"] for row in rows),
        "model_calls": sum(row["model_calls"] for row in rows),
        "invalid_model_calls": sum(row["invalid_model_calls"] for row in rows),
        "usage_reported_by_gateway": dict(usage), "response_models_reported_by_gateway": dict(response_models),
        "invalid_model_call_errors": dict(errors),
        "validation_status": validation["status"],
    }
    write_json(experiment / "experiment_metrics.json", stats)
    lines = [
        "# 补充11个CASE：有反馈Agent搜索", "",
        f"完成 {len(rows)}/33 次运行；验收：{validation['status']}。",
        "Babelark / gpt-5.6-sol；seed 42、43、44依次执行，每个种子11个独立CASE并行。",
        "两张GPU分别串行处理各自的筛选请求，LLM与其他CASE流程独立；本轮未降低并发。" if not reductions else
        f"运行中降低并发 {len(reductions)} 次，具体见 scheduler.json。", "",
        f"{stats['full_proposal_budget_runs']}/33 次用满100个提案槽。"
        "达到50轮上限后保留实际结果，不在预算外补齐。", "",
        "| CASE | seed42：槽/候选 | seed43：槽/候选 | seed44：槽/候选 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in protocol["case_ids"]:
        cells = []
        for seed in SEEDS:
            match = next((row for row in rows if row["case_id"] == case and row["seed"] == seed), None)
            cells.append(f"{match['proposal_slots']}/{match['unique_candidates_within_run']}" if match else "缺失")
        lines.append("| " + " | ".join([case, *cells]) + " |")
    lines.extend([
        "", f"总计消耗 {stats['proposal_slots']} 个提案槽，各次运行内去重的候选合计 "
        f"{stats['sum_of_within_run_unique_candidates']} 条；该总和不等于跨种子、跨CASE全局去重数。",
        f"实际规划调用 {stats['model_calls']} 次，包含 {stats['invalid_model_calls']} 次未通过"
        "schema或策略检查的输出；这些输出经原有有限重试处理，详情保存在逐次model-calls.json。", "",
        "## 解释边界", "",
        "- 100是请求提案槽预算，未返回的槽也计入预算，因此不保证产生100条候选。",
        "- X6始终为用户接受的线性单体代理，结果不能代指真实四分支SET-M33L。",
        "- 初始任务仅包含母肽、端基、目标菌科和统一改善目标；文献修饰答案、MIC和旧预测未进入任务卡。",
        f"- 按全部CASE的母肽序列和论文DOI筛查知识库，匹配并排除的证据卡数为 {len(inputs['excluded_evidence_ids'])}。",
        "- 这是冻结Ours-v8单seed五折反馈下的搜索记录；不等同于原11端点的25个checkpoint直接分类结果。",
        "- 合格数量为内部预测器判定，不作为湿实验功效或尚未实现的精确文献召回结论。", "",
        "逐次状态、规划调用和日志保存在 seed{42,43,44}/{CASE}/。",
        "run_metrics.csv用于数据分析，validation.json记录预算、最终状态、种子屏障和文件哈希检查。", "",
    ])
    (experiment / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    if issues:
        raise ValueError(f"Final experiment validation failed: {issues[:5]}")
    return stats
