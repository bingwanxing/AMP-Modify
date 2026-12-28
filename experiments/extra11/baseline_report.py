"""Validate three extra11 controls and compare their saved pools with Feedback."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from single_agent.state import StateStore
from single_agent.tools.jiayifilter import JiayiFilterConfig
from experiments.extra11.baselines import METHODS, baseline_status
from experiments.extra11.run import SEEDS, digest, now, read_json, write_json


def build_report(experiment: Path):
    protocol = read_json(experiment / "protocol.json")
    source = Path(protocol["source_feedback"])
    inputs = read_json(experiment / "parent-inputs.json")
    status = baseline_status(experiment)
    rows, issues, checksums = [], [], {}
    retrieval_pools = {}

    def check(condition, message):
        if not condition:
            issues.append(message)

    def stamp(path):
        if path.is_file():
            checksums[str(path.relative_to(experiment))] = digest(path)

    check(digest(source / "protocol.json") == protocol["source_protocol_sha256"], "Feedback protocol changed")
    check(digest(Path(inputs["database"])) == inputs["database_sha256"], "Knowledge database changed")
    expected_weights = read_json(source / "validation.json")["evaluator_checkpoint_hashes"]
    configured_weights = JiayiFilterConfig.from_environment().checkpoint_paths
    check({str(path) for path in configured_weights} == set(expected_weights), "Evaluator weight paths changed")
    for filename, expected in expected_weights.items():
        check(digest(Path(filename)) == expected, f"Evaluator weights changed: {filename}")
    for seed in SEEDS:
        for case in inputs["cases"]:
            case_id = case["case_id"]
            initial = experiment / "inputs" / f"{case_id}.json"
            check(digest(initial) == digest(source / "inputs" / initial.name), f"Input changed: {case_id}")
            state = StateStore.load(initial)
            for method in METHODS:
                tag = f"seed{seed}/{case_id}/{method}"
                directory = experiment / tag
                result = read_json(directory / "result.json")
                if result is None:
                    issues.append(f"Missing result: {tag}")
                    continue
                pool_path = directory / "locked-pool.json"
                pool = read_json(pool_path)
                evaluations = read_json(directory / "evaluations.json")
                proposals = pool["proposals"]
                unique = [row for row in proposals if row["status"] == "VALID_UNIQUE"]
                ids = {row["candidate_id"] for row in unique}
                counts = Counter(row["status"] for row in proposals)
                check(result["status"] == "COMPLETED", f"Incomplete: {tag}")
                check(pool["state_fingerprint"] == state.fingerprint(), f"State fingerprint differs: {tag}")
                check(result["pool_sha256"] == digest(pool_path), f"Proposal pool changed: {tag}")
                check(len(proposals) == 100 == result["proposal_slots"], f"Proposal budget differs: {tag}")
                check([row["proposal_index"] for row in proposals] == list(range(1, 101)), f"Invalid proposal order: {tag}")
                check(len(ids) == len(unique) == result["candidates"], f"Candidate count differs: {tag}")
                check(len({row["operation_signature"] for row in unique}) == len(unique), f"Duplicate unique signatures: {tag}")
                check(set(evaluations["evaluations"]) == ids, f"Pool/evaluation mismatch: {tag}")
                check(len(ids) == result["evaluated"], f"Evaluation count differs: {tag}")
                check(result["planner_iterations"] == 0 and result["tool_calls"] <= 150, f"Budget violation: {tag}")
                check(result["evaluation_timing"] == "post_proposal_no_adaptation", f"Feedback contamination: {tag}")
                qualified = sum(value["qualified"] for value in evaluations["evaluations"].values())
                check(qualified == result["qualified"], f"Qualified count differs: {tag}")
                for value in evaluations["evaluations"].values():
                    probabilities = [value["secondary_scores"][f"pair_{direction}_probability"] for direction in ("improve", "neutral", "worsen")]
                    check(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities) and
                          abs(sum(probabilities) - 1) < 1e-5, f"Invalid real prediction: {tag}")
                ledger = read_json(directory / "model-calls.json", [])
                if method == "raw_llm":
                    progress = read_json(directory / "proposal-progress.json")
                    check(progress["completed_batches"] == 5, f"Missing raw batches: {tag}")
                    check(len(ledger) == result["model_calls"], f"Model-call count differs: {tag}")
                    successful = [call for call in ledger if call["status"] == "SUCCESS"]
                    check(len(successful) == 5, f"Raw successful-call count differs: {tag}")
                    for call in ledger:
                        prompt = json.loads(call["user_prompt"])
                        check(prompt["task"] == state.task.to_dict(), f"Unexpected raw task: {tag}")
                        check(set(prompt) == {"task", "batch_index", "batch_count", "candidate_count", "instruction"},
                              f"Raw prompt contains additional inputs: {tag}")
                        check(datetime.fromisoformat(call["finished_at"]) <= datetime.fromisoformat(pool["locked_at"]),
                              f"Model queried after pool lock: {tag}")
                    for batch in range(1, 6):
                        check(sum(row.get("batch_index") == batch for row in proposals) == 20,
                              f"Incorrect raw batch size {batch}: {tag}")
                else:
                    check(result["model_calls"] == 0 and not ledger, f"Unexpected LLM call: {tag}")
                    if method == "retrieval_only":
                        previous = retrieval_pools.setdefault(case_id, proposals)
                        check(previous == proposals, f"Deterministic retrieval changed across seeds: {tag}")
                rows.append({
                    "method": method, "case_id": case_id, "seed": seed,
                    "status": result["status"], "proposal_slots": len(proposals),
                    "unique_valid": len(ids), "predicted_qualified": qualified,
                    "invalid": counts["INVALID"], "duplicates": counts["VALID_DUPLICATE"],
                    "unfilled": counts["NO_CANDIDATE"], "evaluated": len(ids),
                    "model_calls": result["model_calls"], "tool_calls": result["tool_calls"],
                    "parent_fidelity": result["parent_fidelity"],
                })
                for path in (directory / "result.json", pool_path, directory / "evaluations.json", directory / "model-calls.json"):
                    stamp(path)
    scheduler = read_json(experiment / "scheduler.json")
    check(scheduler["status"] == "COMPLETED", "Scheduler is not completed")
    bundles = [read_json(experiment / f"seed{seed}" / case["case_id"] / "run-report.json", {})
               for seed in SEEDS for case in inputs["cases"]]
    for first, second in zip(SEEDS, SEEDS[1:]):
        before = [r for r in bundles if r.get("seed") == first]
        after = [r for r in bundles if r.get("seed") == second]
        if len(before) == len(after) == 11 and all("finished_at" in r for r in before) and all("started_at" in r for r in after):
            check(max(datetime.fromisoformat(r["finished_at"]) for r in before) <=
                  min(datetime.fromisoformat(r["started_at"]) for r in after), f"Seeds overlap: {first}/{second}")
        else:
            issues.append(f"Missing seed barrier timestamps: {first}/{second}")
    check(len(rows) == 99, "Expected 99 baseline results")
    validation = {"status": "PASSED" if not issues else "FAILED", "validated_at": now(),
                  "baseline_results": len(rows), "issues": issues, "artifact_hashes": checksums}
    write_json(experiment / "validation.json", validation)
    comparison = list(rows)
    for seed in SEEDS:
        for case in inputs["cases"]:
            report = read_json(source / f"seed{seed}" / case["case_id"] / "run-report.json")
            comparison.append({
                "method": "feedback", "case_id": case["case_id"], "seed": seed,
                "status": report["status"], "proposal_slots": report["proposal_slots"],
                "unique_valid": report["valid"], "predicted_qualified": report["qualified"],
                "invalid": None, "duplicates": None, "unfilled": report["proposal_slots"] - report["candidates"],
                "evaluated": report["evaluated"], "model_calls": report["model_calls"],
                "tool_calls": report["tool_calls"], "parent_fidelity": report["parent_fidelity"],
            })
    with (experiment / "method_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    aggregate = {}
    for method in ("feedback", *METHODS):
        selected = [row for row in comparison if row["method"] == method]
        per_seed = [{key: sum(row[key] for row in selected if row["seed"] == seed)
                     for key in ("unique_valid", "predicted_qualified", "model_calls")}
                    for seed in SEEDS]
        aggregate[method] = {
            "runs": len(selected), "proposal_slots": sum(row["proposal_slots"] for row in selected),
            "sum_within_run_unique_valid": sum(row["unique_valid"] for row in selected),
            "sum_predicted_qualified": sum(row["predicted_qualified"] for row in selected),
            "model_calls": sum(row["model_calls"] for row in selected),
            "per_seed": {str(seed): row for seed, row in zip(SEEDS, per_seed)},
            "candidate_count_per_seed_mean": statistics.mean(row["unique_valid"] for row in per_seed),
            "candidate_count_per_seed_sd": statistics.stdev(row["unique_valid"] for row in per_seed),
        }
    write_json(experiment / "method_comparison.json", aggregate)
    lines = ["# 补充11个CASE：三个基线与Feedback比较", "",
             f"完成 {len(rows)}/99 次基线运行；验收：{validation['status']}。",
             "沿用反馈实验的母肽、继承端基、目标菌科、模型、修饰空间和X6代理设定。",
             "seed42→43→44依次运行，每批11个CASE；每个CASE依次完成Raw-LLM、仅检索、随机修饰。", "",
             "| 方法 | 次数 | 消耗提案槽 | 有效独立候选合计 | 预测合格合计 | LLM调用 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, value in aggregate.items():
        lines.append(f"| {method} | {value['runs']} | {value['proposal_slots']} | {value['sum_within_run_unique_valid']} | {value['sum_predicted_qualified']} | {value['model_calls']} |")
    lines.extend(["", "## 协议和解释边界", "",
        "- Raw-LLM独立生成5批×20个提案，提示只含任务和批编号；不提供检索、此前候选、检查或评分反馈。",
        "- 仅检索按每类前10个历史操作轮转排列，不迁移位点或参数；不足100的槽记空缺。其三个种子结果相同是确定性方法的预期行为，不能当作三份独立随机证据。",
        "- 随机方法先均匀抽修饰类型、再均匀抽该类合法操作，并均匀选择1或2步编辑；独立有放回抽样。",
        "- 每个基线固定100个槽，无效、重复、空缺均消耗预算，不补齐；全部提案冻结后才分批真实评估。",
        "- 反馈组复用已完成的33次结果，其两次50轮预算停止照实保留，不为比较补跑。",
        "- 各次有效候选数量为各自池内去重后的总和，不是跨种子/CASE全局去重。",
        "- 预测合格由内部冻结评估器判定，不代表实测MIC改善；两组并未使用相等的LLM调用或工具成本。",
        "- 冻结编码器的批内padding可能影响预测；基线统一每批20个候选，反馈组沿用原有每轮实际批次。",
        "- X6为线性单体代理；本轮不据不可完整表达的文献化学结构声称精确召回。", "",
        "逐次提案、冻结池、模型调用与评分见 seed{42,43,44}/{CASE}/{method}/。",
        "method_comparison.csv包含原Feedback及三个基线共132行逐次指标。", ""])
    (experiment / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    if issues:
        raise ValueError(f"Baseline validation failed: {issues[:5]}")
    return {"validation": validation["status"], "baseline_results": len(rows), "methods": aggregate}
