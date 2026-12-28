"""Report exact literature-variant hits by method in the Aurein open-generation runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from experiments.aurein_generation.comparisons import (
    METHODS,
    _load_method_pool_or_state,
    _unique_candidates,
    initial_state,
)
from experiments.aurein_generation.run import ROOT, SEEDS
from single_agent.state import StateStore

DEFAULT_AGENT_OUTPUT = ROOT / "outputs/aurein_generation_seed42_51_20261212_v2"
DEFAULT_CONTROLS_OUTPUT = ROOT / "outputs/aurein_generation_controls_seed42_51_20261212"
DEFAULT_GOLD = ROOT / "extra_data/aurein/gold/entero11.csv"
DEFAULT_OUTPUT = DEFAULT_CONTROLS_OUTPUT / "WORSEN_AUDIT.md"
METHOD_ORDER = ("full_agent", *METHODS)
METHOD_LABELS = {
    "full_agent": "完整 Agent",
    "no_evaluator": "No-evaluator",
    "raw_llm": "直接 LLM 提案",
    "retrieval_only": "仅检索",
    "random": "随机修饰",
}
DIRECTIONS = ("improve", "neutral", "worsen")
DIRECTION_ZH = {"improve": "改善", "neutral": "中性", "worsen": "恶化"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _operation_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def method_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    return json.loads(path.read_text(encoding="utf-8")).get("status") == "COMPLETED"


def _new_method_counts(gold_rows: list[dict[str, str]]) -> dict[str, Any]:
    return {"by_variant": {row["name"]: {"hits": 0} for row in gold_rows}}


def _record_hits(candidates, evaluations, gold_by_key, counts) -> None:
    for candidate in candidates:
        row = gold_by_key.get((candidate.sequence, _operation_key(list(candidate.operations))))
        if row is None:
            continue
        result = evaluations.get(candidate.id)
        if result is None:
            raise ValueError(f"Exact literature hit lacks evaluator result: {candidate.id}")
        counts["by_variant"][row["name"]]["hits"] += 1


def generated_hit_summary(
    agent_output: Path,
    controls_output: Path,
    gold_rows: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    gold_by_key = {
        (row["modified_sequence"], _operation_key(json.loads(row["operations_json"]))): row
        for row in gold_rows
    }
    counts = {method: _new_method_counts(gold_rows) for method in METHOD_ORDER}
    initial = initial_state(controls_output)

    for seed in SEEDS:
        directory = agent_output / f"seed{seed}"
        if not method_complete(directory / "run-report.json"):
            raise ValueError(f"Full Agent seed {seed} is not complete")
        state = StateStore.load(directory / "state.json")
        candidates = _unique_candidates(state.candidates.candidates)
        evaluations = {
            candidate.id: {"qualified": bool(candidate.external_evaluation and candidate.external_evaluation.qualified)}
            for candidate in candidates
        }
        _record_hits(candidates, evaluations, gold_by_key, counts["full_agent"])

    for method in METHODS:
        for seed in SEEDS:
            directory = controls_output / method / f"seed{seed}"
            if not method_complete(directory / "run-report.json"):
                raise ValueError(f"{method} seed {seed} is not complete")
            _, candidates, _ = _load_method_pool_or_state(controls_output, method, seed, initial)
            evaluations = json.loads((directory / "evaluations.json").read_text(encoding="utf-8"))["evaluations"]
            _record_hits(candidates, evaluations, gold_by_key, counts[method])
    return counts


def build_markdown(gold_rows: list[dict[str, str]], counts: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# Aurein 1.2：开放生成对文献结构的命中情况",
        "",
        "统计 seed 42–51 的完整 Agent 与四种对照。只按候选序列及精确修饰操作与文献记录匹配。`√` 表示该方法至少一个种子精确命中该修饰，`×` 表示10个种子均未命中。",
        "",
        "评估器方向列采用冻结 Ours-v8 seed20260729 对该文献结构的预测方向。No-evaluator、直接 LLM、仅检索和随机修饰的精确命中是在提案池锁定后事后评分；事后评分不影响其生成或提案。",
        "",
        "| 文献修饰 | 实测方向 | 评估器方向 | 完整 Agent | No-evaluator | 直接 LLM | 仅检索 | 随机修饰 |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in gold_rows:
        name = row["name"]
        actual = DIRECTION_ZH[row["actual_direction"]]
        evaluator = row["ours_seed29_pred"]
        cells = ["√" if counts[method]["by_variant"][name]["hits"] else "×" for method in METHOD_ORDER]
        lines.append(f"| {name} | {actual} | {DIRECTION_ZH[evaluator]} (`{evaluator}`) | " + " | ".join(cells) + " |")

    agent_hits = [name for name, item in counts["full_agent"]["by_variant"].items() if item["hits"]]
    no_evaluator_hits = [name for name, item in counts["no_evaluator"]["by_variant"].items() if item["hits"]]
    raw_hits = [name for name, item in counts["raw_llm"]["by_variant"].items() if item["hits"]]
    worsen_rows = [row for row in gold_rows if row["actual_direction"] == "worsen"]
    all_worsen_missed = all(
        not counts[method]["by_variant"][row["name"]]["hits"]
        for method in METHOD_ORDER for row in worsen_rows
    )
    lines += [
        "",
        f"完整 Agent 命中的文献修饰：{', '.join(agent_hits) if agent_hits else '无'}。No-evaluator 命中：{', '.join(no_evaluator_hits) if no_evaluator_hits else '无'}；直接 LLM 命中：{', '.join(raw_hits) if raw_hits else '无'}。",
        "",
        ("七个实测 worsen 在五种方法中均未命中。`×` 只表示生成结果里没有该精确结构，不能据此判断 evaluator 是否会拒绝它。")
        if all_worsen_missed else "命中的 worsen 结构应结合其 evaluator 方向列判断。",
        "",
        "评估器方向是模型预测，不等于实测抗菌效果。",
        "",
    ]
    return "\n".join(lines)


def audit(agent_output: Path, controls_output: Path, gold_path: Path, output_path: Path) -> None:
    gold_rows = _read_csv(gold_path)
    if len(gold_rows) != 11:
        raise ValueError(f"Expected 11 Aurein gold rows, found {len(gold_rows)}")
    counts = generated_hit_summary(agent_output, controls_output, gold_rows)
    report = build_markdown(gold_rows, counts)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "report": str(output_path),
        "gold_modifications": len(gold_rows),
        "method_hits": {
            method: [name for name, item in counts[method]["by_variant"].items() if item["hits"]]
            for method in METHOD_ORDER
        },
        "status": "COMPLETED",
    }, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-output", type=Path, default=DEFAULT_AGENT_OUTPUT)
    parser.add_argument("--controls-output", type=Path, default=DEFAULT_CONTROLS_OUTPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    audit(args.agent_output.resolve(), args.controls_output.resolve(), args.gold.resolve(), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
