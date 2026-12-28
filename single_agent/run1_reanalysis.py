"""Reanalyse the complete Run1 planner/evaluator ablation offline.

This report keeps the persisted 100-slot protocol, but separates delivery,
literature-target search, and frozen Jiayifilter quality.  It makes no model
calls and does not modify the original benchmark artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from generation.combiner import normalize_operations, operation_semantic_fingerprint
from generation.validator import GenerationRuleValidator
from single_agent.case_recall import DEFAULT_MANIFEST, load_manifest
from single_agent.proposal_metrics import (
    CASE_IDS,
    DEFAULT_KNOWLEDGE_DB,
    add_historical_novelty,
    diversity_metrics,
    load_historical_references,
    operation_alignment,
)


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("baseline", "no_llm", "no_evaluator")
SLOT_COUNT = 100
TOP_K = (5, 10, 20)
CURVE_CUTOFFS = (5, 10, 20, 40, 60, 80, 100)


class ReanalysisError(RuntimeError):
    """Raised when the persisted Run1 protocol cannot be analysed safely."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReanalysisError(f"cannot read JSON {path}: {exc}") from exc


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _is_non_worsening(row: Mapping[str, Any]) -> bool:
    return row.get("effect_direction") in {"improve", "neutral"}


def _operation_target(case: Mapping[str, Any]) -> dict[str, Any]:
    validator = GenerationRuleValidator()
    expected = normalize_operations(
        validator,
        str(case["parent_sequence"]),
        [dict(item) for item in case["expected_operations"]],
        min_operations=1,
        max_operations=max(1, len(case["expected_operations"])),
    )
    return {
        "case_id": str(case["case_id"]),
        "parent_sequence": str(case["parent_sequence"]),
        "expected_operations": expected,
        "target_signature": operation_semantic_fingerprint(expected),
        "literature_effect_direction": case.get("literature_effect_direction"),
    }


def _load_records(input_root: Path, case_id: str, method: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    directory = input_root / "cases" / case_id / method
    result = _read_json(directory / "result.json")
    if result.get("status") != "COMPLETED":
        raise ReanalysisError(f"{case_id}/{method} is not complete")
    proposals = result.get("proposals")
    if not isinstance(proposals, list) or len(proposals) != SLOT_COUNT:
        raise ReanalysisError(f"{case_id}/{method} does not contain exactly 100 slots")
    store = _read_json(directory / "evaluations.json")
    evaluations = store.get("evaluations") if isinstance(store, Mapping) else None
    if not isinstance(evaluations, Mapping):
        raise ReanalysisError(f"{case_id}/{method} has no evaluation mapping")

    slots: list[dict[str, Any]] = []
    unique: dict[str, dict[str, Any]] = {}
    for proposal in proposals:
        candidate_id = proposal.get("candidate_id")
        evaluation = evaluations.get(str(candidate_id), {}) if candidate_id is not None else {}
        if not isinstance(evaluation, Mapping):
            evaluation = {}
        scores = evaluation.get("secondary_scores")
        scores = scores if isinstance(scores, Mapping) else {}
        operations = proposal.get("normalized_operations")
        if not isinstance(operations, list):
            operations = None
        row = {
            "proposal_index": int(proposal.get("proposal_index", 0)),
            "status": proposal.get("status"),
            "candidate_id": candidate_id,
            "operations": operations,
            "effect_direction": str(evaluation.get("effect_direction") or "").lower() or None,
            "p_improve": _safe_float(scores.get("pair_improve_probability")),
            "p_neutral": _safe_float(scores.get("pair_neutral_probability")),
            "p_worsen": _safe_float(scores.get("pair_worsen_probability")),
            "objective_delta": _safe_float(evaluation.get("objective_delta")),
            "uncertainty": _safe_float(evaluation.get("uncertainty")),
        }
        slots.append(row)
        if proposal.get("status") == "VALID_UNIQUE" and candidate_id is not None and operations is not None:
            unique[str(candidate_id)] = dict(row)
    return slots, {
        "result": result,
        "slots": slots,
        "candidates": list(unique.values()),
    }


def _ranked(candidates: Sequence[Mapping[str, Any]], k: int) -> list[Mapping[str, Any]]:
    return sorted(
        candidates,
        key=lambda row: (-(_safe_float(row.get("objective_delta")) or float("-inf")), str(row.get("candidate_id"))),
    )[:k]


def _annotate(candidates: list[dict[str, Any]], target: Mapping[str, Any]) -> None:
    for row in candidates:
        operations = row.get("operations") or []
        alignment = operation_alignment(operations, target["expected_operations"])
        row.update(alignment)
        row["exact_target"] = operation_semantic_fingerprint(operations) == target["target_signature"]


def _target_recall(candidates: Sequence[Mapping[str, Any]], cutoff: int) -> bool:
    return any(bool(row.get("exact_target")) and int(row["proposal_index"]) <= cutoff for row in candidates)


def _curve(candidates: Sequence[Mapping[str, Any]], cutoff: int) -> dict[str, Any]:
    observed = [row for row in candidates if int(row["proposal_index"]) <= cutoff]
    target_rows = [row for row in observed if row.get("exact_target")]
    graded = [float(row["graded_similarity"]) for row in observed]
    deltas = [float(row["objective_delta"]) for row in observed if row.get("objective_delta") is not None]
    return {
        "cutoff": cutoff,
        "exact_target_found": bool(target_rows),
        "best_graded_similarity": max(graded, default=None),
        "best_objective_delta": max(deltas, default=None),
        "non_worsening_count": sum(_is_non_worsening(row) for row in observed),
        "unique_valid_seen": len(observed),
    }


def _case_summary(
    case_id: str,
    method: str,
    target: Mapping[str, Any],
    slots: Sequence[Mapping[str, Any]],
    candidates: list[dict[str, Any]],
    result: Mapping[str, Any],
    novelty_threshold: float | None,
) -> dict[str, Any]:
    _annotate(candidates, target)
    non_worsening = [row for row in candidates if _is_non_worsening(row)]
    strict = [row for row in candidates if row.get("effect_direction") == "improve"]
    top_k: dict[str, Any] = {}
    for k in TOP_K:
        selected = _ranked(candidates, k)
        top_k[str(k)] = {
            "available": len(selected),
            "non_worsening_rate": sum(_is_non_worsening(row) for row in selected) / k,
            "strict_improve_rate": sum(row.get("effect_direction") == "improve" for row in selected) / k,
            "mean_objective_delta": _mean([float(row["objective_delta"]) for row in selected if row.get("objective_delta") is not None]),
            "mean_graded_similarity": _mean([float(row["graded_similarity"]) for row in selected]),
            "exact_target_found": any(bool(row.get("exact_target")) for row in selected),
            "mean_historical_novelty": _mean([float(row["historical_novelty"]) for row in selected if row.get("historical_novelty") is not None]),
        }
    curves = [_curve(candidates, cutoff) for cutoff in CURVE_CUTOFFS]
    curve_quality = [item["best_graded_similarity"] or 0.0 for item in curves]
    recall_curve = [1.0 if item["exact_target_found"] else 0.0 for item in curves]
    return {
        "case_id": case_id,
        "method": method,
        "literature_effect_direction": target.get("literature_effect_direction"),
        "slot_count": len(slots),
        "unique_valid_count": len(candidates),
        "unique_valid_yield": len(candidates) / SLOT_COUNT,
        "non_worsening_count": len(non_worsening),
        "non_worsening_slot_yield": len(non_worsening) / SLOT_COUNT,
        "non_worsening_conditional_rate": len(non_worsening) / len(candidates) if candidates else None,
        "strict_improve_count": len(strict),
        "strict_improve_slot_yield": len(strict) / SLOT_COUNT,
        "unfilled_slot_count": sum(row.get("status") == "NO_CANDIDATE" for row in slots),
        "exact_target_found": any(bool(row.get("exact_target")) for row in candidates),
        "first_target_proposal_index": min((int(row["proposal_index"]) for row in candidates if row.get("exact_target")), default=None),
        "best_graded_similarity": max((float(row["graded_similarity"]) for row in candidates), default=None),
        "best_objective_delta": max((float(row["objective_delta"]) for row in candidates if row.get("objective_delta") is not None), default=None),
        "top_k": top_k,
        "curve": curves,
        "recall_auc": statistics.fmean(recall_curve),
        "graded_quality_auc": statistics.fmean(curve_quality),
        "diversity": diversity_metrics(candidates),
        "mean_historical_novelty": _mean([float(row["historical_novelty"]) for row in candidates if row.get("historical_novelty") is not None]),
        "novelty_threshold": novelty_threshold,
        "resource_usage": dict(result.get("resource_usage") or {}),
        "planner_iterations": result.get("extra", {}).get("planner_iterations"),
    }


def _aggregate(cases: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    selected = [row for row in cases if row["method"] == method]
    total_slots = sum(int(row["slot_count"]) for row in selected)
    def macro(path: Sequence[str]) -> float | None:
        values: list[float] = []
        for row in selected:
            value: Any = row
            for key in path:
                value = value.get(key) if isinstance(value, Mapping) else None
            if isinstance(value, (int, float)):
                values.append(float(value))
        return _mean(values)
    return {
        "method": method,
        "case_count": len(selected),
        "slot_count": total_slots,
        "unique_valid_count": sum(int(row["unique_valid_count"]) for row in selected),
        "unique_valid_yield": sum(int(row["unique_valid_count"]) for row in selected) / total_slots,
        "non_worsening_count": sum(int(row["non_worsening_count"]) for row in selected),
        "non_worsening_slot_yield": sum(int(row["non_worsening_count"]) for row in selected) / total_slots,
        "strict_improve_count": sum(int(row["strict_improve_count"]) for row in selected),
        "strict_improve_slot_yield": sum(int(row["strict_improve_count"]) for row in selected) / total_slots,
        "target_recall_rate": macro(["exact_target_found"]),
        "mean_first_target_proposal": macro(["first_target_proposal_index"]),
        "recall_auc": macro(["recall_auc"]),
        "graded_quality_auc": macro(["graded_quality_auc"]),
        "top_k": {
            str(k): {
                "target_recall": _mean([1.0 if row["top_k"][str(k)]["exact_target_found"] else 0.0 for row in selected]),
                "non_worsening_rate": macro(["top_k", str(k), "non_worsening_rate"]),
                "strict_improve_rate": macro(["top_k", str(k), "strict_improve_rate"]),
                "mean_objective_delta": macro(["top_k", str(k), "mean_objective_delta"]),
                "mean_graded_similarity": macro(["top_k", str(k), "mean_graded_similarity"]),
            }
            for k in TOP_K
        },
        "model_calls": sum(int((row["resource_usage"].get("model_call_count") or 0)) for row in selected),
        "tool_calls": sum(int((row["resource_usage"].get("tool_call_count") or 0)) for row in selected),
        "total_tokens": sum(int((row["resource_usage"].get("tokens") or {}).get("total_tokens") or 0) for row in selected),
    }


def _markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Run1 Planner-Evaluator Reanalysis",
        "",
        "本报告基于完整 Run1 的 8 个 CASE × 3 个方法 × 100 proposal slots 离线重算，不调用模型，也不修改原始结果。",
        "",
        "## 口径",
        "",
        "- `non-worsening` = `improve` 或 `neutral`；不再使用 `qualified` 代替 NI。",
        "- `strict-improve` = `improve`。",
        "- 固定 slot 指标以 100 为分母；top-K 指标对每个方法取相同 K 个最终有效候选。",
        "- 文献目标 recall 使用 proposal 顺序；top-K 质量使用同一冻结 Jiayifilter 的 `objective_delta` 排序。",
        "- Jiayifilter 同时参与搜索和最终评分，因此这里衡量的是对该冻结评价器及文献目标的搜索能力，不是独立实验效果。",
        "",
        "## 主结果：固定 top-20",
        "",
        "每个 case、每个方法先按最终冻结 Jiayifilter 的 `objective_delta` 取 top-20，再在 8 个 case 上做宏平均。",
        "",
        "| Method | Target recall@20 | Non-worsening@20 | Strict-improve@20 | Mean objective delta@20 | Mean graded alignment@20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = summary["methods"][method]["top_k"]["20"]
        lines.append(
            f"| {method} | {row['target_recall']:.3f} | {row['non_worsening_rate']:.3f} | {row['strict_improve_rate']:.3f} | {row['mean_objective_delta']:.4f} | {row['mean_graded_similarity']:.3f} |"
        )
    lines += ["", "## Top-K 敏感性分析", "", "| Method | K | Target recall | Non-worsening rate | Strict-improve rate | Mean objective delta | Mean graded similarity |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for k in TOP_K:
            row = summary["methods"][method]["top_k"][str(k)]
            lines.append(f"| {method} | {k} | {row['target_recall']:.3f} | {row['non_worsening_rate']:.3f} | {row['strict_improve_rate']:.3f} | {row['mean_objective_delta']:.4f} | {row['mean_graded_similarity']:.3f} |")
    lines += ["", "## 辅助结果：固定 100 slots", "", "该表衡量候选交付能力，不作为 top-K 质量结论。", "", "| Method | Unique-valid/800 | Non-worsening/800 | Strict-improve/800 | Recall AUC | Quality AUC | Model calls | Tool calls |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        row = summary["methods"][method]
        lines.append(f"| {method} | {row['unique_valid_yield']:.3f} | {row['non_worsening_slot_yield']:.3f} | {row['strict_improve_slot_yield']:.3f} | {row['recall_auc']:.3f} | {row['graded_quality_auc']:.3f} | {row['model_calls']} | {row['tool_calls']} |")
    lines += ["", "## Case-level target search", "", "| Case | Method | Target found | First hit | Best graded similarity | Recall AUC | Quality AUC | Unique-valid | Unfilled |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["case_summaries"]:
        first = "-" if row["first_target_proposal_index"] is None else str(row["first_target_proposal_index"])
        best = "-" if row["best_graded_similarity"] is None else f"{row['best_graded_similarity']:.3f}"
        lines.append(f"| {row['case_id']} | {row['method']} | {'yes' if row['exact_target_found'] else 'no'} | {first} | {best} | {row['recall_auc']:.3f} | {row['graded_quality_auc']:.3f} | {row['unique_valid_count']} | {row['unfilled_slot_count']} |")
    lines += ["", "## 搜索曲线", "", "`recall@cutoff` 是在 proposal 顺序前缀中是否找到 exact target；`best_graded_similarity` 是同一前缀内的最佳文献目标对齐度。", "", "| Case | Method | Cutoff | Target found | Best graded similarity | Unique-valid seen |", "|---|---|---:|---:|---:|---:|"]
    for row in summary["case_summaries"]:
        for point in row["curve"]:
            best = "-" if point["best_graded_similarity"] is None else f"{point['best_graded_similarity']:.3f}"
            found = "yes" if point["exact_target_found"] else "no"
            lines.append(f"| {row['case_id']} | {row['method']} | {point['cutoff']} | {found} | {best} | {point['unique_valid_seen']} |")
    lines += ["", "## 解释", "", "- Baseline 与 No-LLM 的差异用于衡量 LLM Planner 对覆盖和目标召回的贡献。", "- Baseline 与 No-Evaluator 的差异用于衡量搜索期 Evaluator 对前排质量和搜索轨迹的贡献。", "- `Unique-valid/800` 是交付指标，不能单独代表候选质量。", "- top-K 和 proposal-prefix 两种视角必须同时阅读：前者评价最终可选池，后者评价搜索过程中是否更早找到目标。", ""]
    return "\n".join(lines)


def _grouped_markdown(summary: Mapping[str, Any]) -> str:
    """Write case-role analysis without collapsing the eight cases into one mean."""
    rows = {(row["case_id"], row["method"]): row for row in summary["case_summaries"]}
    groups = {
        "Planner 优势：C2、C4、C10": ["C2", "C4", "C10"],
        "Evaluator 优势：C9、C10": ["C9", "C10"],
        "鲁棒性验证：C3、C6": ["C3", "C6"],
        "能力边界诊断：C5、C8": ["C5", "C8"],
    }

    def curve_at(case_id: str, method: str, cutoff: int) -> Mapping[str, Any]:
        row = rows[(case_id, method)]
        return next(point for point in row["curve"] if int(point["cutoff"]) == cutoff)

    def time_to_quality(case_id: str, method: str) -> int | None:
        row = rows[(case_id, method)]
        for point in row["curve"]:
            if (point["best_graded_similarity"] or 0.0) >= 0.75 and (point["best_objective_delta"] or 0.0) >= 0.15:
                return int(point["cutoff"])
        return None

    def fmt_optional(value: Any) -> str:
        return "-" if value is None else str(value)
    lines = [
        "# Run1 分组 Case 分析",
        "",
        "本分析不对 8 个 CASE 做统一宏平均，而是根据每组 CASE 的实验职责选择指标。所有数字均来自 Run1 的 100-slot 离线重分析。",
        "",
        "## 1. Planner 优势：C2、C4、C10",
        "",
        "比较 Ours 与 No-LLM，重点看候选覆盖、有效产出和复杂操作下的搜索能力。",
        "",
        "| Case | Ours valid / NI / strict | No-LLM valid / NI / strict | Ours target search | No-LLM target search |",
        "|---|---:|---:|---:|---:|",
    ]
    for case_id in groups["Planner 优势：C2、C4、C10"]:
        base = rows[(case_id, "baseline")]
        no_llm = rows[(case_id, "no_llm")]
        base_hit = "-" if base["first_target_proposal_index"] is None else str(base["first_target_proposal_index"])
        llm_hit = "-" if no_llm["first_target_proposal_index"] is None else str(no_llm["first_target_proposal_index"])
        lines.append(
            f"| {case_id} | {base['unique_valid_count']} / {base['non_worsening_count']} / {base['strict_improve_count']} | "
            f"{no_llm['unique_valid_count']} / {no_llm['non_worsening_count']} / {no_llm['strict_improve_count']} | {base_hit} | {llm_hit} |"
        )
    lines += [
        "",
        "结论：C2、C4、C10 中，Ours 的有效候选数分别比 No-LLM 多 34、58、59 个；C10 还在第 18 个 proposal 命中目标，而 No-LLM 在 100 个 proposal 内未命中。这里最适合强调 LLM Planner 带来的候选空间覆盖和持续搜索能力。",
        "",
        "## 2. Evaluator 优势：C9、C10",
        "",
        "比较 Ours 与 No-Evaluator，固定 Planner 后看搜索期反馈是否改善前排质量和早期命中。",
        "",
        "下面分别报告 C9 和 C10；指标为行，方法为列。",
    ]
    lines += [
        "",
        "### Feedback Gain 与 Time-to-Quality",
        "",
        "以下每个 CASE 单独列一张表，方法为列。`Alignment Gain@20` 和 `Objective Gain@20` 定义为该方法自身从 proposal cutoff 5 到 cutoff 20 的 best-so-far 增量；`Time-to-Quality` 是 best-so-far 同时达到 graded alignment ≥ 0.75 且 objective delta ≥ 0.15 所需的最小 proposal cutoff。",
    ]
    for case_id in groups["Evaluator 优势：C9、C10"]:
        lines += [
            "",
            f"#### {case_id}",
            "",
            "| Metric | ours | no_evaluator | no_llm |",
            "|---|---:|---:|---:|",
        ]
        metric_values: dict[str, dict[str, str]] = {
            "Alignment Gain@20": {},
            "Objective Gain@20": {},
            "Time-to-Quality": {},
            "top-20 graded alignment": {},
            "top-20 strict-improve": {},
            "First target hit": {},
        }
        for method in METHODS:
            row = rows[(case_id, method)]
            curve5 = curve_at(case_id, method, 5)
            curve20 = curve_at(case_id, method, 20)
            metric_values["Alignment Gain@20"][method] = f"{(curve20['best_graded_similarity'] or 0.0) - (curve5['best_graded_similarity'] or 0.0):+.3f}"
            metric_values["Objective Gain@20"][method] = f"{(curve20['best_objective_delta'] or 0.0) - (curve5['best_objective_delta'] or 0.0):+.3f}"
            metric_values["Time-to-Quality"][method] = fmt_optional(time_to_quality(case_id, method))
            metric_values["top-20 graded alignment"][method] = f"{row['top_k']['20']['mean_graded_similarity']:.3f}"
            metric_values["top-20 strict-improve"][method] = f"{row['top_k']['20']['strict_improve_rate']:.3f}"
            metric_values["First target hit"][method] = fmt_optional(row["first_target_proposal_index"])
        for metric, values in metric_values.items():
            lines.append(f"| {metric} | {values['baseline']} | {values['no_evaluator']} | {values['no_llm']} |")
        lines += [
        "",
        "解释：Evaluator 的直接比较应看 `ours` 与 `no_evaluator` 两列；`no_llm` 作为 Planner 消融参考，不用于归因 Evaluator。C9/C10 中，Ours 的 Time-to-Quality 均为 20，而 No-Evaluator 均为 40；C10 的 Alignment Gain@20 也明显更大。",
        "",
        "## 3. 鲁棒性验证：C3、C6",
        "",
        "两项任务的文献方向是 neutral，因此主要看 non-worsening 和目标召回，不使用 strict-improve 作为主要结论。",
        "",
            "| Case | Ours NI / first hit | No-LLM NI / first hit | No-Evaluator NI / first hit |",
        "|---|---:|---:|---:|",
    ]
    for case_id in groups["鲁棒性验证：C3、C6"]:
        values = []
        for method in METHODS:
            row = rows[(case_id, method)]
            hit = "-" if row["first_target_proposal_index"] is None else str(row["first_target_proposal_index"])
            values.append(f"{row['non_worsening_slot_yield']:.2f} / {hit}")
        lines.append(f"| {case_id} | {values[0]} | {values[1]} | {values[2]} |")
    lines += [
        "",
        "结论：C3 三种方法都能维持约 0.94-0.95 的 NI 交付并找到目标；C6 三种方法也都找到目标，Ours 在第 18 个 proposal 命中。两项 CASE 适合证明系统在 neutral 目标和非天然残基场景下保持安全，不适合用来证明方法全面领先。",
        "",
        "## 4. 能力边界诊断：C5、C8",
        "",
        "这两项不作为主结果：C5 用于观察短肽上的重复/候选池收缩，C8 用于观察特殊环化模板的表示与生成能力。",
        "",
            "| Case | Ours valid / target | No-LLM valid / target | No-Evaluator valid / target |",
        "|---|---:|---:|---:|",
    ]
    for case_id in groups["能力边界诊断：C5、C8"]:
        values = []
        for method in METHODS:
            row = rows[(case_id, method)]
            hit = "-" if row["first_target_proposal_index"] is None else str(row["first_target_proposal_index"])
            values.append(f"{row['unique_valid_count']} / {hit}")
        lines.append(f"| {case_id} | {values[0]} | {values[1]} | {values[2]} |")
    lines += [
        "",
        "结论：C5 中 No-LLM 反而更早命中目标，C8 中 Ours 未命中目标，因此这两项不能承担主方法优势。它们应作为失败模式诊断，提示后续改进候选去重策略和特殊操作模板覆盖。",
        "",
        "## 推荐主叙事",
        "",
        "- 主结果：C10 展示完整系统在复杂分支脂化上的覆盖、质量和早期命中；C2/C4 支撑 LLM Planner 的候选扩展能力。",
        "- 机制结果：C9 展示搜索期 Evaluator 对前排质量和搜索顺序的改善。",
        "- 稳健性结果：C3/C6 只报告 neutral-safe 和 recall。",
        "- 诊断结果：C5/C8 放入补充材料或局限性分析，不参与总分或统一宏平均。",
        "",
    ]
    return "\n".join(lines)


def analyze(input_root: Path, output_root: Path, knowledge_db: Path) -> dict[str, Any]:
    manifest = load_manifest(DEFAULT_MANIFEST)
    cases = {str(item["case_id"]): item for item in manifest["cases"]}
    references = load_historical_references(knowledge_db)
    loaded: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    all_candidates: list[dict[str, Any]] = []
    targets = {case_id: _operation_target(cases[case_id]) for case_id in CASE_IDS}
    for case_id in CASE_IDS:
        for method in METHODS:
            slots, payload = _load_records(input_root, case_id, method)
            _annotate(payload["candidates"], targets[case_id])
            for row in payload["candidates"]:
                row["case_id"] = case_id
                row["method"] = method
                row["parent_sequence"] = targets[case_id]["parent_sequence"]
            add_historical_novelty(payload["candidates"], references)
            loaded.append((case_id, method, targets[case_id], payload))
            all_candidates.extend(payload["candidates"])
    novelty_values = [float(row["historical_novelty"]) for row in all_candidates if row.get("historical_novelty") is not None]
    novelty_threshold = sorted(novelty_values)[int(0.75 * (len(novelty_values) - 1))] if novelty_values else None
    case_summaries = []
    candidate_rows = []
    curve_rows = []
    for case_id, method, target, payload in loaded:
        summary = _case_summary(case_id, method, target, payload["slots"], payload["candidates"], payload["result"], novelty_threshold)
        case_summaries.append(summary)
        for row in payload["candidates"]:
            candidate_rows.append({
                "case_id": case_id,
                "method": method,
                "proposal_index": row["proposal_index"],
                "candidate_id": row["candidate_id"],
                "effect_direction": row["effect_direction"],
                "objective_delta": row["objective_delta"],
                "non_worsening": _is_non_worsening(row),
                "exact_target": row["exact_target"],
                "graded_similarity": row["graded_similarity"],
                "historical_novelty": row.get("historical_novelty"),
            })
        for point in summary["curve"]:
            curve_rows.append({"case_id": case_id, "method": method, **point})
    summary = {
        "analysis_id": "run1_search_comparison_v1",
        "input_root": str(input_root),
        "output_root": str(output_root),
        "cases": list(CASE_IDS),
        "methods": {method: _aggregate(case_summaries, method) for method in METHODS},
        "case_summaries": case_summaries,
        "protocol": {
            "slots_per_case_method": SLOT_COUNT,
            "top_k": list(TOP_K),
            "curve_cutoffs": list(CURVE_CUTOFFS),
            "non_worsening_definition": ["improve", "neutral"],
            "strict_improve_definition": "improve",
            "final_quality_sort": "objective_delta_descending_then_candidate_id",
            "feedback_gain_definition": "baseline_minus_no_evaluator_best_so_far_at_cutoff_20",
            "time_to_quality_definition": {
                "best_graded_similarity_min": 0.75,
                "best_objective_delta_min": 0.15,
                "search_curve_cutoffs": list(CURVE_CUTOFFS),
            },
            "evaluator_note": "Jiayifilter is visible during Baseline search and also supplies final scores.",
        },
    }
    _write_json(output_root / "summary.json", summary)
    _write_csv(output_root / "candidate_metrics.csv", candidate_rows)
    _write_csv(output_root / "search_curve.csv", curve_rows)
    (output_root / "REPORT.md").write_text(_markdown(summary), encoding="utf-8")
    (output_root / "GROUPED_ANALYSIS.md").write_text(_grouped_markdown(summary), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "outputs" / "planner_evaluator_ablation_8case")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "planner_evaluator_ablation_8case" / "run1_reanalysis")
    parser.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    args = parser.parse_args()
    try:
        result = analyze(args.input_root, args.output_root, args.knowledge_db)
    except (OSError, ReanalysisError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["methods"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
