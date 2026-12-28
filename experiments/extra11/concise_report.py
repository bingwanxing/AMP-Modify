"""Summarize saved extra11 results using the original fixed-slot yield metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from single_agent.tools.jiayifilter import pair_effect_direction

ROOT = Path(__file__).resolve().parents[2]
METHODS = (
    ("feedback", "完整 Agent"),
    ("raw_llm", "直接 LLM"),
    ("retrieval_only", "仅检索"),
    ("random", "随机修饰"),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_json(path: Path, root: Path, validation: dict):
    expected = validation["artifact_hashes"][str(path.relative_to(root))]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Saved result changed after validation: {path}")
    return read_json(path)


def load_rows(experiment: Path):
    protocol = read_json(experiment / "protocol.json")
    source = Path(protocol["source_feedback"])
    planned_slots = protocol["budget"]["proposal_slots"]
    if planned_slots != 100 or len(protocol["case_ids"]) != 11 or protocol["seeds"] != [42, 43, 44]:
        raise ValueError("Expected the frozen 11-case, three-seed, 100-slot protocol")
    validations = {
        "feedback": read_json(source / "validation.json"),
        "baselines": read_json(experiment / "validation.json"),
    }
    if any(value["status"] != "PASSED" for value in validations.values()):
        raise ValueError("Both Feedback and baseline results must pass validation")
    with (experiment / "method_comparison.csv").open(newline="", encoding="utf-8") as stream:
        raw_rows = list(csv.DictReader(stream))
    expected = {(method, case, seed) for method, _ in METHODS
                for case in protocol["case_ids"] for seed in protocol["seeds"]}
    rows, seen = [], set()
    for raw in raw_rows:
        method, case, seed = raw["method"], raw["case_id"], int(raw["seed"])
        key = method, case, seed
        if key in seen or key not in expected or raw["status"] != "COMPLETED":
            raise ValueError(f"Missing, duplicate or unexpected completed run: {key}")
        seen.add(key)
        if method == "feedback":
            state = checked_json(source / f"seed{seed}" / case / "state.json",
                                 source, validations["feedback"])
            valid = [item for item in state["candidates"]["candidates"]
                     if item["constraint_check"]["passed"]]
            if any(item["external_evaluation"] is None for item in valid):
                raise ValueError(f"Unevaluated valid candidate: {key}")
            evaluations = [item["external_evaluation"] for item in valid]
        else:
            directory = experiment / f"seed{seed}" / case / method
            pool = checked_json(directory / "locked-pool.json", experiment, validations["baselines"])
            valid = [item for item in pool["proposals"] if item["status"] == "VALID_UNIQUE"]
            saved = checked_json(directory / "evaluations.json", experiment, validations["baselines"])
            if {item["candidate_id"] for item in valid} != set(saved["evaluations"]):
                raise ValueError(f"Candidate/evaluation mismatch: {key}")
            evaluations = list(saved["evaluations"].values())
        strict = sum(pair_effect_direction(item["secondary_scores"]) == "improve"
                     for item in evaluations)
        if len(valid) != int(raw["unique_valid"]) or strict != int(raw["predicted_qualified"]):
            raise ValueError(f"Recomputed metrics differ from archived summary: {key}")
        rows.append({
            "method": method, "case": case, "seed": seed,
            "unique_valid": len(valid),
            "valid_yield_pct": 100.0 * len(valid) / planned_slots,
            "strict_improve_yield_pct": 100.0 * strict / planned_slots,
            "improve_over_valid_pct": 100.0 * strict / len(valid) if valid else None,
            "consumed_slots": int(raw["proposal_slots"]),
        })
    if seen != expected:
        raise ValueError(f"Missing expected results: {expected - seen}")
    return protocol, rows


def mean_sd(values):
    defined = [value for value in values if value is not None]
    if not defined:
        return "—"
    if len(defined) == 1:
        return f"{defined[0]:.1f}"
    return f"{statistics.mean(defined):.1f} ± {statistics.stdev(defined):.1f}"


def highlight_best(text, value, best):
    return f"**{text}**" if value is not None and value == best else text


def build_report(experiment: Path, output: Path):
    protocol, rows = load_rows(experiment)
    metrics = ("unique_valid", "valid_yield_pct", "strict_improve_yield_pct",
               "improve_over_valid_pct")
    summary = {}
    for method, _ in METHODS:
        selected = [row for row in rows if row["method"] == method]
        summary[method] = {}
        for metric in metrics:
            values = [row[metric] for row in selected if row[metric] is not None]
            mean = statistics.mean(values) if values else None
            summary[method][metric] = (mean, mean_sd(values))
    best = {metric: max((summary[method][metric][0] for method, _ in METHODS
                         if summary[method][metric][0] is not None), default=None)
            for metric in metrics}
    lines = [
        "# 补充11个CASE：结果简表", "",
        "完整 Agent 与三个基线；seed 42、43、44，每种方法33次运行。", "",
        "Unique valid 为去重有效候选数。Unique-valid yield 与 Strict-improve yield "
        "分别为去重有效候选数、预测改善候选数除以100个计划提案槽；"
        "Improve / valid 为预测改善候选数除以去重有效候选数。改善按 pair-head argmax=improve 判定。", "",
        "## 总体结果", "",
        "均值 ± 样本标准差（33次运行，包含CASE间差异）；比例先逐次计算再汇总。"
        "两表均按各指标均值标粗最优结果，并列最优均标粗。", "",
        "| 方法 | 完成运行 | Unique valid（去重有效候选数） | Unique-valid yield（去重有效产出率，%） | Strict-improve yield（严格改善产出率，%） | Improve / valid（有效候选中的预测改善比例，%） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, label in METHODS:
        selected = [row for row in rows if row["method"] == method]
        cells = [highlight_best(summary[method][metric][1],
                                summary[method][metric][0], best[metric])
                 for metric in metrics]
        lines.append("| " + " | ".join([label, f"{len(selected)}/33", *cells]) + " |")
    if any(row["unique_valid"] == 0 for row in rows):
        lines.extend(["", "无有效候选的运行中，Improve / valid 不定义，不纳入该比例的汇总。"])
    lines.extend([
        "", "## 各CASE结果", "",
        "单元格为三个种子均值：**Unique-valid yield / Strict-improve yield（%）**。", "",
        "| 序号 | CASE | 完整 Agent | 直接 LLM | 仅检索 | 随机修饰 |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for number, case in enumerate(protocol["case_ids"], start=11):
        case_means = {}
        for method, _ in METHODS:
            selected = [row for row in rows if row["case"] == case and row["method"] == method]
            case_means[method] = (
                statistics.mean(row["valid_yield_pct"] for row in selected),
                statistics.mean(row["strict_improve_yield_pct"] for row in selected),
            )
        best = [max(values[index] for values in case_means.values()) for index in range(2)]
        cells = [" / ".join(highlight_best(f"{value:.1f}", value, best[index])
                            for index, value in enumerate(case_means[method]))
                 for method, _ in METHODS]
        lines.append("| " + " | ".join([str(number), case, *cells]) + " |")
    short_runs = [row for row in rows if row["consumed_slots"] < 100]
    stops = "、".join(f"{row['case']}/seed{row['seed']}（{row['consumed_slots']}槽）" for row in short_runs)
    lines.extend([
        "", f"注：Agent 的 {stops}达到50轮上限，仍按计划100槽计产出率。"
        "仅检索为确定性方法；X6是线性单体代理。严格改善为冻结模型预测，不代表实测MIC改善。",
        "",
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return {"output": str(output), "checked_runs": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "EXTRA11_RESULTS.md")
    args = parser.parse_args()
    print(json.dumps(build_report(args.input_root.resolve(), args.output.resolve()), ensure_ascii=False))


if __name__ == "__main__":
    main()
