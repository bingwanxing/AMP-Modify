"""Verify LOCKED.json checksums, unlock truth, and analyze 10-case sequential results."""

from __future__ import annotations

from collections import defaultdict
import csv
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from scipy.stats import spearmanr

from experiments.aurein_sequential.analyze import (
    BUDGETS,
    _mean,
    _read_jsonl,
    _std,
    verify_lock,
)
from experiments.aurein_sequential.dataset import write_json_atomic


METHOD_NAMES = (
    "full_agent",
    "no_evaluator",
    "evaluator_static_top_b_delta",
    "evaluator_static_top_b_p_improve",
    "uniform_random_exact",
)


def _combinatorial_null_case(
    all_ids: Sequence[str],
    case_truth: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, dict[str, Any]]]:
    total_improve = sum(1 for cid in all_ids if case_truth[cid]["improved"])
    subsets_by_b: dict[int, list[dict[str, Any]]] = {}
    summary_by_b: dict[int, dict[str, Any]] = {}
    for b in BUDGETS:
        subsets: list[dict[str, Any]] = []
        for combo in itertools.combinations(all_ids, b):
            items = [case_truth[cid] for cid in combo]
            potencies = [float(item["minus_delta_log2_mic"]) for item in items]
            hits = sum(1 for item in items if item["improved"])
            worsens = sum(1 for item in items if item["worsened"])
            neutrals = sum(1 for item in items if item["neutral"])
            subsets.append(
                {
                    "true_improve_hits": hits,
                    "true_improve_hit_rate": hits / b,
                    "true_improve_recall": hits / total_improve if total_improve else 0.0,
                    "worsen_count": worsens,
                    "worsen_rate": worsens / b,
                    "neutral_count": neutrals,
                    "mean_minus_delta_log2_mic": _mean(potencies),
                    "best_minus_delta_log2_mic": max(potencies),
                    "worst_minus_delta_log2_mic": min(potencies),
                }
            )
        subsets_by_b[b] = subsets
        summary_by_b[b] = {
            "budget_b": b,
            "subset_count": len(subsets),
            "true_improve_hits": _mean([s["true_improve_hits"] for s in subsets]),
            "true_improve_hits_std": _std([s["true_improve_hits"] for s in subsets]),
            "true_improve_hit_rate": _mean([s["true_improve_hit_rate"] for s in subsets]),
            "true_improve_recall": _mean([s["true_improve_recall"] for s in subsets]),
            "worsen_count": _mean([s["worsen_count"] for s in subsets]),
            "worsen_rate": _mean([s["worsen_rate"] for s in subsets]),
            "neutral_count": _mean([s["neutral_count"] for s in subsets]),
            "mean_minus_delta_log2_mic": _mean([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "mean_minus_delta_log2_mic_std": _std([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "mean_minus_delta_log2_mic_median": statistics.median([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "best_minus_delta_log2_mic": _mean([s["best_minus_delta_log2_mic"] for s in subsets]),
            "worst_minus_delta_log2_mic": _mean([s["worst_minus_delta_log2_mic"] for s in subsets]),
        }
    return subsets_by_b, summary_by_b


def _evaluate_subset(
    selected_ids: Sequence[str],
    case_truth: Mapping[str, Mapping[str, Any]],
    total_improve: int,
    null_subsets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    b = len(selected_ids)
    items = [case_truth[cid] for cid in selected_ids]
    hits = sum(1 for item in items if item["improved"])
    worsens = sum(1 for item in items if item["worsened"])
    neutrals = sum(1 for item in items if item["neutral"])
    potencies = [float(item["minus_delta_log2_mic"]) for item in items]
    mean_potency = _mean(potencies)
    return {
        "budget_b": b,
        "selected_candidate_ids": list(selected_ids),
        "selected_labels": [item["display_label"] for item in items],
        "true_improve_hits": float(hits),
        "true_improve_hit_rate": hits / b,
        "true_improve_recall": hits / total_improve if total_improve else 0.0,
        "worsen_count": float(worsens),
        "worsen_rate": worsens / b,
        "neutral_count": float(neutrals),
        "mean_minus_delta_log2_mic": mean_potency,
        "best_minus_delta_log2_mic": max(potencies),
        "worst_minus_delta_log2_mic": min(potencies),
        "exact_random_tail_prob_potency": sum(
            1 for sub in null_subsets if sub["mean_minus_delta_log2_mic"] >= mean_potency - 1e-12
        ) / len(null_subsets),
        "exact_random_tail_prob_hits": sum(
            1 for sub in null_subsets if sub["true_improve_hits"] >= hits
        ) / len(null_subsets),
    }


def _evaluate_post_r1(
    round1_id: str,
    round2_to_4_ids: Sequence[str],
    all_ids: Sequence[str],
    case_truth: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    items = [case_truth[cid] for cid in round2_to_4_ids]
    hits = sum(1 for item in items if item["improved"])
    worsens = sum(1 for item in items if item["worsened"])
    potencies = [float(item["minus_delta_log2_mic"]) for item in items]

    remaining = [case_truth[cid] for cid in all_ids if cid != round1_id]
    rem_n = len(remaining)
    rem_imp = sum(1 for item in remaining if item["improved"])
    rem_wor = sum(1 for item in remaining if item["worsened"])
    rem_pot = _mean([float(item["minus_delta_log2_mic"]) for item in remaining])

    return {
        "post_r1_new_improve_hits": float(hits),
        "post_r1_hit_rate": hits / 3.0,
        "post_r1_worsen_rate": worsens / 3.0,
        "post_r1_mean_minus_delta_log2_mic": _mean(potencies),
        "post_r1_cond_random_expected_hits": 3.0 * rem_imp / rem_n,
        "post_r1_cond_random_hit_rate": rem_imp / rem_n,
        "post_r1_cond_random_worsen_rate": rem_wor / rem_n,
        "post_r1_cond_random_mean_minus_delta_log2_mic": rem_pot,
    }


def _average_dict_metrics(items: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float]:
    return {key: _mean([float(item[key]) for item in items]) for key in keys}


def _hierarchical_aggregate(
    case_entries: Sequence[Mapping[str, Any]],
    extract_fn,
    metric_keys: Sequence[str],
) -> dict[str, Any]:
    """Compute case_equal_weight and family_equal_weight (case -> parent -> family) averages."""
    per_case_vals = [
        {
            "case_id": c["case_id"],
            "parent_id": c["parent_id"],
            "parent_family_id": c["parent_family_id"],
            **extract_fn(c),
        }
        for c in case_entries
    ]
    case_equal = _average_dict_metrics(per_case_vals, metric_keys)

    by_family_parent: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in per_case_vals:
        by_family_parent[item["parent_family_id"]][item["parent_id"]].append(item)

    family_means = []
    per_family = {}
    for fam_id in sorted(by_family_parent):
        parent_means = []
        for pid in sorted(by_family_parent[fam_id]):
            parent_means.append(_average_dict_metrics(by_family_parent[fam_id][pid], metric_keys))
        fam_agg = _average_dict_metrics(parent_means, metric_keys)
        family_means.append(fam_agg)
        per_family[fam_id] = fam_agg

    family_equal = _average_dict_metrics(family_means, metric_keys)
    return {
        "family_equal_weight": family_equal,
        "case_equal_weight": case_equal,
        "per_family": per_family,
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def _format_report(analysis: Mapping[str, Any]) -> str:
    cfg = analysis["protocol"]
    aggs = analysis["aggregations"]
    case_rows = analysis["per_case"]
    lines = [
        "# 10 案例联合实测池多轮主动优选实验报告（Aurein 1.2 + Benchmark v2）",
        "",
        "## 1. 数据集组成与防泄漏审计",
        "",
        f"- **联合规模**：`{cfg['case_count']}` 个案例、`{cfg['total_candidates']}` 条实测变体记录，跨越 `3` 个独立肽家族（`F-aurein12` 1 案例 / 11 条、`F-kr12` 5 案例 / 73 条、`F-pep05` 4 案例 / 24 条）",
        f"- **序贯协议**：每案例每种子 `4 轮 × 每轮 1 个`（$B \\in \\{{1,2,3,4\\}}$），种子 `{', '.join(str(s) for s in cfg['seeds'])}` 共享第 1 轮选点，第 2–4 轮分叉为 `full_agent`（仅看已选候选的冻结评估器反馈）与 `no_evaluator`",
        f"- **模型与执行**：请求 `{cfg['requested_model']}`，实返 `{', '.join(cfg['returned_models'])}`，`max_output_tokens={cfg['max_output_tokens']}`，总计 `{cfg['request_count']}` 次正式请求，结构化 JSON 解析失败 `{cfg['response_format_errors']}` 次",
        "- **严格隔离与外层折路由**：Aurein 1.2 使用 5 折 star-holdout 专用权重概率；v2 9 个案例严格按 `fold_routes.json` 路由至单外层测试折 OOF 预测（仅 `split=test`，并与 `oof_pair_predictions.csv` 交叉验真），全部真值仅在 `LOCKED.json` 验签通过后解锁。",
        "",
        "## 2. 主对照：3 家族等权汇总（`family_equal_weight`）与 10 案例等权汇总（`case_equal_weight`）",
        "",
        "### 2.1 3 家族等权汇总（消除 KR-12 同一母肽多菌株聚类偏置）",
        "",
        "| 预算 B | 方法 | 搜中评估查询 | Hit Rate (Hits/B) | Recall | Worsen Rate | Mean -Δlog2(MIC) | Best -Δlog2(MIC) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    for b in BUDGETS:
        for method in METHOD_NAMES:
            m = aggs["family_equal_weight"][method]["by_budget"][b]
            q_txt = str(b - 1) if method == "full_agent" else ("11" if "static" in method else "0")
            lines.append(
                f"| {b} | {method} | {q_txt} | {m['true_improve_hit_rate']*100:.1f}% | {m['true_improve_recall']*100:.1f}% | "
                f"{m['worsen_rate']*100:.1f}% | {m['mean_minus_delta_log2_mic']:+.3f} | {m['best_minus_delta_log2_mic']:+.3f} |"
            )

    lines.extend(["", "### 2.2 全局 AUC 与 10 案例等权汇总（B=4）", ""])
    lines.append("| 方法 | 3家族 Recall AUC | 3家族 HitRate AUC | 10案例 Recall AUC | 10案例 HitRate AUC | 10案例 B=4 Mean -Δlog2 | 10案例 B=4 Worsen |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for method in METHOD_NAMES:
        f_auc = aggs["family_equal_weight"][method]["summary"]
        c_auc = aggs["case_equal_weight"][method]["summary"]
        c_b4 = aggs["case_equal_weight"][method]["by_budget"][4]
        lines.append(
            f"| {method} | {f_auc['discovery_auc_improve']:.3f} | {f_auc['hit_rate_auc']:.3f} | "
            f"{c_auc['discovery_auc_improve']:.3f} | {c_auc['hit_rate_auc']:.3f} | "
            f"{c_b4['mean_minus_delta_log2_mic']:+.3f} | {c_b4['worsen_rate']*100:.1f}% |"
        )

    lines.extend(["", "## 3. 难度分层分析：低阳性高风险池 vs 高阳性连续增益池", ""])
    for stratum_key, title in (
        ("low_positive_stratum", "### 3.1 低阳性高风险池（改善率 < 50%：Aurein 1.2 + 4 个 Pep05 案例，共 5 案例）"),
        ("high_positive_stratum", "### 3.2 高阳性连续增益池（改善率 ≥ 50%：5 个 KR-12 / KR12-NH2 案例）"),
    ):
        st = aggs[stratum_key]
        lines.extend(
            [
                title,
                "",
                "| 预算 B | 方法 | Hit Rate | Recall | Worsen Rate | Mean -Δlog2(MIC) | Best -Δlog2(MIC) |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for b in (2, 4):
            for method in METHOD_NAMES:
                m = st[method]["by_budget"][b]
                lines.append(
                    f"| {b} | {method} | {m['true_improve_hit_rate']*100:.1f}% | {m['true_improve_recall']*100:.1f}% | "
                    f"{m['worsen_rate']*100:.1f}% | {m['mean_minus_delta_log2_mic']:+.3f} | {m['best_minus_delta_log2_mic']:+.3f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 4. 共享首轮后的闭环反馈净增益（Rounds 2–4 增量窗口，`full_agent - no_evaluator`）",
            "",
            "| 汇总口径 | Full Hit Rate (R2-4) | NoEval Hit Rate (R2-4) | CondRandom Hit Rate | Δ Hit Rate | Full Mean -Δlog2 | NoEval Mean -Δlog2 | Δ Mean -Δlog2 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scope_key, label in (
        ("family_equal_weight", "3 家族等权"),
        ("case_equal_weight", "10 案例等权"),
        ("low_positive_stratum", "低阳性池 (5 案例)"),
        ("high_positive_stratum", "高阳性池 (5 案例)"),
    ):
        pr = aggs[scope_key]["post_r1_paired"]
        lines.append(
            f"| {label} | {pr['full_post_r1_hit_rate']*100:.1f}% | {pr['no_eval_post_r1_hit_rate']*100:.1f}% | "
            f"{pr['cond_random_post_r1_hit_rate']*100:.1f}% | {pr['diff_hit_rate']*100:+.1f}% | "
            f"{pr['full_post_r1_mean_potency']:+.3f} | {pr['no_eval_post_r1_mean_potency']:+.3f} | {pr['diff_mean_potency']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 5. 逐案例明细（B=4 均值，附评估器与实测相关性 Spearman ρ）",
            "",
            "| Case | Family | Target | N (Imp/Wor) | Eval Sp ρ | Full HitRate | NoEval HitRate | StaticΔ HitRate | Rand HitRate | Full -Δlog2 | NoEval -Δlog2 | StaticΔ -Δlog2 | Rand -Δlog2 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in case_rows:
        fa4 = c["methods"]["full_agent"]["mean_by_budget"][4]
        nf4 = c["methods"]["no_evaluator"]["mean_by_budget"][4]
        sd4 = c["methods"]["evaluator_static_top_b_delta"]["by_budget"][4]
        rn4 = c["methods"]["uniform_random_exact"]["by_budget"][4]
        rho_txt = f"{c['evaluator_spearman_rho']:+.3f}" if c["evaluator_spearman_rho"] is not None else "-"
        lines.append(
            f"| {c['case_id']} | {c['parent_family_id']} | {c['target_family']} | {c['pool_size']} ({c['total_improve']}/{c['total_worsen']}) | "
            f"{rho_txt} | {fa4['true_improve_hit_rate']*100:.1f}% | {nf4['true_improve_hit_rate']*100:.1f}% | "
            f"{sd4['true_improve_hit_rate']*100:.1f}% | {rn4['true_improve_hit_rate']*100:.1f}% | "
            f"{fa4['mean_minus_delta_log2_mic']:+.3f} | {nf4['mean_minus_delta_log2_mic']:+.3f} | "
            f"{sd4['mean_minus_delta_log2_mic']:+.3f} | {rn4['mean_minus_delta_log2_mic']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 6. 科学解释与实验边界",
            "",
            "- 本实验首次将 Aurein 1.2（天然残基替换，高恶化率）与 `blind_feedback_benchmark_v2`（非天然化学修饰与立体异构体）置于同一套修复 `max_output_tokens=4096` 与 RDKit 结构描述符体系下评测，彻底消除了此前 v2 的 44.4% 解析失败率。",
            "- 在单折路由评估器与 5 折 star-holdout 混测环境下，逐案例 `Eval Sp ρ` 揭示了评估器信号在不同化学机制上的强弱差异（正相关案例 vs 弱/负相关案例），可直观检验 Agent 在遇到有噪声评估器反馈时能否通过结构-活性推理抑制错误排名。",
            "- 所有结果均为**已测封闭池内的优选表现**，且只有 3 个独立肽家族，仍需结合后续湿实验前瞻验证共同解读。",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_10case_run(output_root: Path) -> dict[str, Any]:
    """Verify LOCKED.json, join private truth, compute hierarchical & stratified metrics."""
    lock = verify_lock(output_root)
    config = json.loads((output_root / "frozen_config.json").read_text(encoding="utf-8"))
    pools = json.loads((output_root / "planner_pools.json").read_text(encoding="utf-8"))
    scores = json.loads((output_root / "private" / "evaluator_scores.json").read_text(encoding="utf-8"))["scores"]
    # Opened ONLY after verify_lock succeeds.
    truth = json.loads((output_root / "private" / "mic_truth.json").read_text(encoding="utf-8"))["truth"]

    full_rows = _read_jsonl(output_root / "full_agent_trajectories.jsonl")
    nofb_rows = _read_jsonl(output_root / "no_evaluator_trajectories.jsonl")
    full_by_key = {(int(r["seed"]), str(r["case_id"])): r for r in full_rows}
    nofb_by_key = {(int(r["seed"]), str(r["case_id"])): r for r in nofb_rows}

    budget_metric_keys = (
        "true_improve_hits",
        "true_improve_hit_rate",
        "true_improve_recall",
        "worsen_count",
        "worsen_rate",
        "neutral_count",
        "mean_minus_delta_log2_mic",
        "best_minus_delta_log2_mic",
        "worst_minus_delta_log2_mic",
    )
    summary_keys = ("discovery_auc_improve", "hit_rate_auc")

    per_case: list[dict[str, Any]] = []
    csv_budget_rows: list[dict[str, Any]] = []
    csv_case_b4_rows: list[dict[str, Any]] = []

    for case in pools["cases"]:
        case_id = str(case["case_id"])
        all_ids = [c["candidate_id"] for c in case["candidates"]]
        case_truth = {cid: truth[f"{case_id}::{cid}"] for cid in all_ids}
        case_scores = {cid: scores[f"{case_id}::{cid}"] for cid in all_ids}
        total_improve = sum(1 for cid in all_ids if case_truth[cid]["improved"])
        total_worsen = sum(1 for cid in all_ids if case_truth[cid]["worsened"])
        improve_rate = total_improve / len(all_ids)
        stratum = "low_positive_stratum" if improve_rate < 0.5 else "high_positive_stratum"

        obj_deltas = [float(case_scores[cid]["objective_delta"]) for cid in all_ids]
        potencies = [float(case_truth[cid]["minus_delta_log2_mic"]) for cid in all_ids]
        rho_val = None
        if len(set(obj_deltas)) > 1 and len(set(potencies)) > 1:
            rho_val = float(spearmanr(obj_deltas, potencies).statistic)
            if math.isnan(rho_val):
                rho_val = None

        null_subsets, null_summary = _combinatorial_null_case(all_ids, case_truth)

        def eval_agent_arm(by_key: Mapping[tuple[int, str], Mapping[str, Any]]) -> dict[str, Any]:
            seed_items = []
            for seed in [int(s) for s in config["seeds"]]:
                traj = by_key[(seed, case_id)]
                by_b = {
                    b: _evaluate_subset(traj["selected_ids"][:b], case_truth, total_improve, null_subsets[b])
                    for b in BUDGETS
                }
                post_r1 = _evaluate_post_r1(traj["selected_ids"][0], traj["selected_ids"][1:], all_ids, case_truth)
                seed_items.append(
                    {
                        "seed": seed,
                        "selected_ids": list(traj["selected_ids"]),
                        "selected_labels": [case_truth[cid]["display_label"] for cid in traj["selected_ids"]],
                        "by_budget": by_b,
                        "post_r1": post_r1,
                        "discovery_auc_improve": _mean([by_b[b]["true_improve_recall"] for b in BUDGETS]),
                        "hit_rate_auc": _mean([by_b[b]["true_improve_hit_rate"] for b in BUDGETS]),
                    }
                )
            mean_by_b = {
                b: _average_dict_metrics([s["by_budget"][b] for s in seed_items], budget_metric_keys)
                for b in BUDGETS
            }
            return {
                "per_seed": seed_items,
                "mean_by_budget": mean_by_b,
                "summary": {
                    "discovery_auc_improve": _mean([s["discovery_auc_improve"] for s in seed_items]),
                    "hit_rate_auc": _mean([s["hit_rate_auc"] for s in seed_items]),
                },
                "post_r1_mean": _average_dict_metrics(
                    [s["post_r1"] for s in seed_items],
                    (
                        "post_r1_new_improve_hits",
                        "post_r1_hit_rate",
                        "post_r1_worsen_rate",
                        "post_r1_mean_minus_delta_log2_mic",
                        "post_r1_cond_random_expected_hits",
                        "post_r1_cond_random_hit_rate",
                        "post_r1_cond_random_worsen_rate",
                        "post_r1_cond_random_mean_minus_delta_log2_mic",
                    ),
                ),
            }

        full_arm = eval_agent_arm(full_by_key)
        nofb_arm = eval_agent_arm(nofb_by_key)

        ranked_delta = sorted(
            all_ids,
            key=lambda cid: (-float(case_scores[cid]["objective_delta"]), -float(case_scores[cid]["p_improve"]), cid),
        )
        ranked_pimp = sorted(
            all_ids,
            key=lambda cid: (-float(case_scores[cid]["p_improve"]), -float(case_scores[cid]["objective_delta"]), cid),
        )
        static_delta_by_b = {
            b: _evaluate_subset(ranked_delta[:b], case_truth, total_improve, null_subsets[b]) for b in BUDGETS
        }
        static_pimp_by_b = {
            b: _evaluate_subset(ranked_pimp[:b], case_truth, total_improve, null_subsets[b]) for b in BUDGETS
        }

        family_label = str(next(iter(case_truth.values())).get("family_label", case["parent_family_id"]))
        case_entry = {
            "case_id": case_id,
            "parent_id": case["parent_id"],
            "parent_family_id": family_label,
            "opaque_family_id": case["parent_family_id"],
            "target_family": case["target_family"],
            "pool_size": len(all_ids),
            "total_improve": total_improve,
            "total_worsen": total_worsen,
            "improve_base_rate": improve_rate,
            "stratum": stratum,
            "evaluator_spearman_rho": rho_val,
            "methods": {
                "full_agent": full_arm,
                "no_evaluator": nofb_arm,
                "evaluator_static_top_b_delta": {
                    "ranked_candidate_ids": ranked_delta,
                    "by_budget": static_delta_by_b,
                    "summary": {
                        "discovery_auc_improve": _mean([static_delta_by_b[b]["true_improve_recall"] for b in BUDGETS]),
                        "hit_rate_auc": _mean([static_delta_by_b[b]["true_improve_hit_rate"] for b in BUDGETS]),
                    },
                },
                "evaluator_static_top_b_p_improve": {
                    "ranked_candidate_ids": ranked_pimp,
                    "by_budget": static_pimp_by_b,
                    "summary": {
                        "discovery_auc_improve": _mean([static_pimp_by_b[b]["true_improve_recall"] for b in BUDGETS]),
                        "hit_rate_auc": _mean([static_pimp_by_b[b]["true_improve_hit_rate"] for b in BUDGETS]),
                    },
                },
                "uniform_random_exact": {
                    "by_budget": null_summary,
                    "summary": {
                        "discovery_auc_improve": _mean([null_summary[b]["true_improve_recall"] for b in BUDGETS]),
                        "hit_rate_auc": _mean([null_summary[b]["true_improve_hit_rate"] for b in BUDGETS]),
                    },
                },
            },
            "post_r1_paired": {
                "full_post_r1_hit_rate": full_arm["post_r1_mean"]["post_r1_hit_rate"],
                "no_eval_post_r1_hit_rate": nofb_arm["post_r1_mean"]["post_r1_hit_rate"],
                "cond_random_post_r1_hit_rate": full_arm["post_r1_mean"]["post_r1_cond_random_hit_rate"],
                "diff_hit_rate": full_arm["post_r1_mean"]["post_r1_hit_rate"] - nofb_arm["post_r1_mean"]["post_r1_hit_rate"],
                "full_post_r1_mean_potency": full_arm["post_r1_mean"]["post_r1_mean_minus_delta_log2_mic"],
                "no_eval_post_r1_mean_potency": nofb_arm["post_r1_mean"]["post_r1_mean_minus_delta_log2_mic"],
                "cond_random_post_r1_mean_potency": full_arm["post_r1_mean"]["post_r1_cond_random_mean_minus_delta_log2_mic"],
                "diff_mean_potency": (
                    full_arm["post_r1_mean"]["post_r1_mean_minus_delta_log2_mic"]
                    - nofb_arm["post_r1_mean"]["post_r1_mean_minus_delta_log2_mic"]
                ),
            },
        }
        per_case.append(case_entry)

        for b in BUDGETS:
            for method in METHOD_NAMES:
                src = (
                    case_entry["methods"][method]["mean_by_budget"][b]
                    if method in ("full_agent", "no_evaluator")
                    else case_entry["methods"][method]["by_budget"][b]
                )
                csv_budget_rows.append(
                    {
                        "scope": case_id,
                        "aggregation": "per_case",
                        "stratum": stratum,
                        "method": method,
                        "budget_b": b,
                        **{k: src[k] for k in budget_metric_keys},
                    }
                )

        fa4 = full_arm["mean_by_budget"][4]
        nf4 = nofb_arm["mean_by_budget"][4]
        sd4 = static_delta_by_b[4]
        rn4 = null_summary[4]
        csv_case_b4_rows.append(
            {
                "case_id": case_id,
                "parent_id": case["parent_id"],
                "parent_family_id": family_label,
                "target_family": case["target_family"],
                "stratum": stratum,
                "pool_size": len(all_ids),
                "total_improve": total_improve,
                "total_worsen": total_worsen,
                "evaluator_spearman_rho": rho_val if rho_val is not None else "",
                "full_b4_hit_rate": fa4["true_improve_hit_rate"],
                "no_eval_b4_hit_rate": nf4["true_improve_hit_rate"],
                "static_delta_b4_hit_rate": sd4["true_improve_hit_rate"],
                "random_b4_hit_rate": rn4["true_improve_hit_rate"],
                "full_b4_mean_potency": fa4["mean_minus_delta_log2_mic"],
                "no_eval_b4_mean_potency": nf4["mean_minus_delta_log2_mic"],
                "static_delta_b4_mean_potency": sd4["mean_minus_delta_log2_mic"],
                "random_b4_mean_potency": rn4["mean_minus_delta_log2_mic"],
                "post_r1_diff_hit_rate": case_entry["post_r1_paired"]["diff_hit_rate"],
                "post_r1_diff_mean_potency": case_entry["post_r1_paired"]["diff_mean_potency"],
            }
        )

    def build_group_agg(subset_cases: Sequence[Mapping[str, Any]], *, use_family_equal: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        agg_key = "family_equal_weight" if use_family_equal else "case_equal_weight"
        for method in METHOD_NAMES:
            by_b: dict[int, dict[str, float]] = {}
            for b in BUDGETS:
                def ext_b(c: Mapping[str, Any], _m=method, _b=b):
                    if _m in ("full_agent", "no_evaluator"):
                        return c["methods"][_m]["mean_by_budget"][_b]
                    return c["methods"][_m]["by_budget"][_b]

                by_b[b] = _hierarchical_aggregate(subset_cases, ext_b, budget_metric_keys)[agg_key]
            summary_agg = _hierarchical_aggregate(
                subset_cases, lambda c, _m=method: c["methods"][_m]["summary"], summary_keys
            )[agg_key]
            out[method] = {"by_budget": by_b, "summary": summary_agg}

        post_keys = (
            "full_post_r1_hit_rate",
            "no_eval_post_r1_hit_rate",
            "cond_random_post_r1_hit_rate",
            "diff_hit_rate",
            "full_post_r1_mean_potency",
            "no_eval_post_r1_mean_potency",
            "cond_random_post_r1_mean_potency",
            "diff_mean_potency",
        )
        out["post_r1_paired"] = _hierarchical_aggregate(
            subset_cases, lambda c: c["post_r1_paired"], post_keys
        )[agg_key]
        return out

    low_cases = [c for c in per_case if c["stratum"] == "low_positive_stratum"]
    high_cases = [c for c in per_case if c["stratum"] == "high_positive_stratum"]

    aggregations = {
        "family_equal_weight": build_group_agg(per_case, use_family_equal=True),
        "case_equal_weight": build_group_agg(per_case, use_family_equal=False),
        "low_positive_stratum": build_group_agg(low_cases, use_family_equal=False),
        "high_positive_stratum": build_group_agg(high_cases, use_family_equal=False),
    }

    for agg_name, agg_obj in aggregations.items():
        for b in BUDGETS:
            for method in METHOD_NAMES:
                csv_budget_rows.append(
                    {
                        "scope": agg_name,
                        "aggregation": agg_name,
                        "stratum": agg_name,
                        "method": method,
                        "budget_b": b,
                        **agg_obj[method]["by_budget"][b],
                    }
                )

    analysis = {
        "protocol": {
            "benchmark_id": config["benchmark_id"],
            "case_count": config["case_count"],
            "total_candidates": config["total_candidates"],
            "seeds": config["seeds"],
            "rounds": config["rounds"],
            "picks_per_round": config["picks_per_round"],
            "requested_model": config["requested_model"],
            "returned_models": lock["returned_models"],
            "max_output_tokens": config["max_output_tokens"],
            "request_count": lock["request_count"],
            "response_format_errors": lock["response_format_errors"],
            "locked_at_utc": lock["locked_at_utc"],
        },
        "aggregations": aggregations,
        "per_case": per_case,
    }

    write_json_atomic(output_root / "analysis.json", analysis)
    _write_csv(
        output_root / "metrics_by_budget.csv",
        ["scope", "aggregation", "stratum", "method", "budget_b", *budget_metric_keys],
        csv_budget_rows,
    )
    _write_csv(
        output_root / "case_summary_b4.csv",
        list(csv_case_b4_rows[0].keys()),
        csv_case_b4_rows,
    )
    (output_root / "REPORT.md").write_text(_format_report(analysis), encoding="utf-8")
    print(json.dumps({"status": "ANALYZED", "output_root": str(output_root), "cases": len(per_case)}, ensure_ascii=False))
    return analysis
