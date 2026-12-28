"""Verify LOCKED.json checksums, unlock truth, and analyze Aurein sequential results."""

from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.aurein_sequential.dataset import sha256_file, write_json_atomic


BUDGETS = (1, 2, 3, 4)
TOTAL_IMPROVE = 2


def verify_lock(output_root: Path) -> dict[str, Any]:
    """Verify LOCKED.json exists and every recorded SHA-256 matches before opening truth."""
    lock_path = output_root / "LOCKED.json"
    if not lock_path.is_file():
        raise RuntimeError("LOCKED.json is missing; refusing to open blind truth")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "LOCKED":
        raise RuntimeError(f"LOCKED.json status is not LOCKED: {lock.get('status')!r}")
    checksums = lock.get("sha256")
    if not isinstance(checksums, Mapping) or not checksums:
        raise RuntimeError("LOCKED.json is missing sha256 manifest")
    for rel_path, expected in checksums.items():
        target = output_root / rel_path
        if not target.is_file() or sha256_file(target) != expected:
            raise RuntimeError(f"locked artifact missing or modified: {rel_path}")
    return lock


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.pstdev(values)


def _hypergeom_pmf(population: int, successes: int, draws: int) -> dict[str, float]:
    denom = math.comb(population, draws)
    low = max(0, draws - (population - successes))
    high = min(draws, successes)
    return {
        str(k): (
            math.comb(successes, k) * math.comb(population - successes, draws - k) / denom
            if low <= k <= high
            else 0.0
        )
        for k in range(draws + 1)
    }


def _evaluate_subset(
    selected_ids: Sequence[str],
    truth: Mapping[str, Mapping[str, Any]],
    null_subsets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    b = len(selected_ids)
    items = [truth[cid] for cid in selected_ids]
    hits = sum(1 for item in items if item["improved"])
    worsens = sum(1 for item in items if item["worsened"])
    neutrals = sum(1 for item in items if item["neutral"])
    potencies = [float(item["minus_delta_log2_mic"]) for item in items]
    mean_potency = _mean(potencies)
    best_potency = max(potencies)
    worst_potency = min(potencies)

    tail_potency = sum(1 for sub in null_subsets if sub["mean_minus_delta_log2_mic"] >= mean_potency - 1e-12) / len(null_subsets)
    tail_hits = sum(1 for sub in null_subsets if sub["true_improve_hits"] >= hits) / len(null_subsets)

    return {
        "budget_b": b,
        "selected_candidate_ids": list(selected_ids),
        "selected_variants": [item["variant_name"] for item in items],
        "true_improve_hits": hits,
        "true_improve_recall": hits / TOTAL_IMPROVE,
        "worsen_count": worsens,
        "worsen_rate": worsens / b,
        "neutral_count": neutrals,
        "mean_minus_delta_log2_mic": mean_potency,
        "best_minus_delta_log2_mic": best_potency,
        "worst_minus_delta_log2_mic": worst_potency,
        "exact_random_tail_prob_potency": tail_potency,
        "exact_random_tail_prob_hits": tail_hits,
    }


def _combinatorial_null(
    all_ids: Sequence[str],
    truth: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, dict[str, Any]]]:
    n_pop = len(all_ids)
    n_improve = sum(1 for cid in all_ids if truth[cid]["improved"])
    n_worsen = sum(1 for cid in all_ids if truth[cid]["worsened"])

    all_subsets_by_b: dict[int, list[dict[str, Any]]] = {}
    summary_by_b: dict[int, dict[str, Any]] = {}
    for b in BUDGETS:
        subsets: list[dict[str, Any]] = []
        for combo in itertools.combinations(all_ids, b):
            items = [truth[cid] for cid in combo]
            potencies = [float(item["minus_delta_log2_mic"]) for item in items]
            hits = sum(1 for item in items if item["improved"])
            worsens = sum(1 for item in items if item["worsened"])
            neutrals = sum(1 for item in items if item["neutral"])
            subsets.append(
                {
                    "true_improve_hits": hits,
                    "true_improve_recall": hits / TOTAL_IMPROVE,
                    "worsen_count": worsens,
                    "worsen_rate": worsens / b,
                    "neutral_count": neutrals,
                    "mean_minus_delta_log2_mic": _mean(potencies),
                    "best_minus_delta_log2_mic": max(potencies),
                    "worst_minus_delta_log2_mic": min(potencies),
                }
            )
        all_subsets_by_b[b] = subsets
        summary_by_b[b] = {
            "budget_b": b,
            "subset_count": len(subsets),
            "true_improve_hits_mean": _mean([s["true_improve_hits"] for s in subsets]),
            "true_improve_hits_std": _std([s["true_improve_hits"] for s in subsets]),
            "true_improve_recall_mean": _mean([s["true_improve_recall"] for s in subsets]),
            "worsen_count_mean": _mean([s["worsen_count"] for s in subsets]),
            "worsen_rate_mean": _mean([s["worsen_rate"] for s in subsets]),
            "neutral_count_mean": _mean([s["neutral_count"] for s in subsets]),
            "mean_minus_delta_log2_mic_mean": _mean([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "mean_minus_delta_log2_mic_std": _std([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "mean_minus_delta_log2_mic_median": statistics.median([s["mean_minus_delta_log2_mic"] for s in subsets]),
            "best_minus_delta_log2_mic_mean": _mean([s["best_minus_delta_log2_mic"] for s in subsets]),
            "worst_minus_delta_log2_mic_mean": _mean([s["worst_minus_delta_log2_mic"] for s in subsets]),
            "hypergeom_pmf_improve_hits": _hypergeom_pmf(n_pop, n_improve, b),
            "hypergeom_pmf_worsen_count": _hypergeom_pmf(n_pop, n_worsen, b),
        }
    return all_subsets_by_b, summary_by_b


def _discovery_auc(budget_metrics: Mapping[int, Mapping[str, Any]]) -> float:
    return sum(float(budget_metrics[b]["true_improve_hits"]) for b in BUDGETS) / (len(BUDGETS) * TOTAL_IMPROVE)


def _aggregate_seed_metrics(per_seed: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    agg: dict[int, dict[str, Any]] = {}
    metric_keys = (
        "true_improve_hits",
        "true_improve_recall",
        "worsen_count",
        "worsen_rate",
        "neutral_count",
        "mean_minus_delta_log2_mic",
        "best_minus_delta_log2_mic",
        "worst_minus_delta_log2_mic",
        "exact_random_tail_prob_potency",
        "exact_random_tail_prob_hits",
    )
    for b in BUDGETS:
        rows = [item["by_budget"][b] for item in per_seed]
        entry: dict[str, Any] = {"budget_b": b, "n_seeds": len(rows)}
        for key in metric_keys:
            vals = [float(r[key]) for r in rows]
            entry[f"{key}_mean"] = _mean(vals)
            entry[f"{key}_std"] = _std(vals)
        agg[b] = entry
    return agg


def _decode_trajectory(
    traj: Mapping[str, Any],
    scores: Mapping[str, Mapping[str, Any]],
    truth: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    steps_decoded = []
    for step in traj["steps"]:
        cid = step["selected_candidate_id"]
        t = truth[cid]
        s = scores[cid]
        steps_decoded.append(
            {
                "round": step["round"],
                "arm": step["arm"],
                "candidate_id": cid,
                "variant_name": t["variant_name"],
                "modified_sequence": step["modified_sequence"],
                "actual_direction": t["actual_direction"],
                "delta_log2_mic": t["delta_log2_mic"],
                "minus_delta_log2_mic": t["minus_delta_log2_mic"],
                "modified_mic_uM": t["modified_mic_uM"],
                "label_fragile": t["label_fragile"],
                "evaluator_predicted_direction": s["predicted_direction"],
                "evaluator_objective_delta": s["objective_delta"],
                "evaluator_p_improve": s["p_improve"],
                "evaluator_p_worsen": s["p_worsen"],
                "feedback_shown_in_next_round": step["evaluator_feedback"] is not None,
                "diagnosis": step["diagnosis"],
                "active_hypothesis": step["active_hypothesis"],
                "selection_rationale": step["selection_rationale"],
            }
        )
    return {
        "seed": traj["seed"],
        "arm": traj["arm"],
        "selected_ids": list(traj["selected_ids"]),
        "selected_variants": [truth[cid]["variant_name"] for cid in traj["selected_ids"]],
        "steps": steps_decoded,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "method",
        "scope",
        "budget_b",
        "evaluator_queries_search",
        "llm_calls",
        "true_improve_hits",
        "true_improve_recall",
        "worsen_count",
        "worsen_rate",
        "neutral_count",
        "mean_minus_delta_log2_mic",
        "best_minus_delta_log2_mic",
        "worst_minus_delta_log2_mic",
        "exact_random_tail_prob_potency",
        "exact_random_tail_prob_hits",
        "selected_variants",
    ]
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_path.replace(path)


def _format_markdown_report(analysis: Mapping[str, Any]) -> str:
    cfg = analysis["protocol"]
    methods = analysis["methods"]
    paired = analysis["paired_full_minus_no_evaluator"]
    lines = [
        "# Aurein 1.2 实测池多轮主动优选实验报告",
        "",
        "## 1. 实验协议与防泄漏审计",
        "",
        f"- **案例与靶标**：`{cfg['case_id']}`（母肽 `GLFDIIKKIAESF`，继承 C 端酰胺化，N 端自由；靶标 `{cfg['target_family']}` / *E. coli* ATCC 25922）",
        f"- **候选池构成**：11 条实测单点 Ala 变体（真改善 improve 2 条：`D4A`、`E11A`；中性 neutral 2 条：`G1A`、`S12A`；恶化 worsen 7 条）",
        f"- **序贯协议**：`{cfg['rounds']} 轮 × 每轮 {cfg['picks_per_round']} 个`（总预算 $B \\in \\{{1,2,3,4\\}}$），种子 `{', '.join(str(s) for s in cfg['seeds'])}` 共享第 1 轮选点，第 2–4 轮分叉为 `full_agent` 与 `no_evaluator`",
        f"- **模型与参数**：请求 `{cfg['requested_model']}`，实返 `{', '.join(cfg['returned_models'])}`，`temperature={cfg['temperature']}`，`top_p={cfg['top_p']}`，`max_output_tokens={cfg['max_output_tokens']}`，总正式请求 `{cfg['request_count']}` 次",
        "- **严格隔离**：搜索全程候选完全匿名（仅提供序列、单位点替换摘要、异构 SMILES 与理化描述符，不含肽名/文献/MIC/真值方向）；`full_agent` 仅在选定某候选后才收到对应冻结 star-holdout `Ours-v8 (seed20260729)` 概率反馈；`LOCKED.json` 全量 SHA-256 验签通过后才解锁湿实验 MIC 真值。",
        "",
        "## 2. 跨预算湿实验实测性能对比（均值）",
        "",
        "> 指标说明：`Mean -Δlog2(MIC)` 与 `Best -Δlog2(MIC)` 越大表示实测抗菌活性提升越强；`Worsen Rate` 越低表示越少踩中恶化陷阱；`Hits@B` 为找齐 2 条真改善变体（D4A、E11A）的命中数。",
        "",
        "| 预算 B | 方法 | 搜中评估查询 | LLM调用 | Hits@B (均值) | Worsen Rate | Mean -Δlog2(MIC) | Best -Δlog2(MIC) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    for b in BUDGETS:
        fa = methods["full_agent"]["aggregate_by_budget"][b]
        nf = methods["no_evaluator"]["aggregate_by_budget"][b]
        sd = methods["evaluator_static_top_b_delta"]["by_budget"][b]
        sp = methods["evaluator_static_top_b_p_improve"]["by_budget"][b]
        rn = methods["uniform_random_exact"]["by_budget"][b]
        lines.extend(
            [
                f"| {b} | **full_agent** | {b - 1} | {b} | {fa['true_improve_hits_mean']:.2f} / 2 | {fa['worsen_rate_mean']*100:.1f}% | {fa['mean_minus_delta_log2_mic_mean']:+.3f} | {fa['best_minus_delta_log2_mic_mean']:+.3f} |",
                f"| {b} | no_evaluator | 0 | {b} | {nf['true_improve_hits_mean']:.2f} / 2 | {nf['worsen_rate_mean']*100:.1f}% | {nf['mean_minus_delta_log2_mic_mean']:+.3f} | {nf['best_minus_delta_log2_mic_mean']:+.3f} |",
                f"| {b} | evaluator_static_top_b_delta | 11 | 0 | {sd['true_improve_hits']} / 2 | {sd['worsen_rate']*100:.1f}% | {sd['mean_minus_delta_log2_mic']:+.3f} | {sd['best_minus_delta_log2_mic']:+.3f} |",
                f"| {b} | evaluator_static_top_b_p_improve | 11 | 0 | {sp['true_improve_hits']} / 2 | {sp['worsen_rate']*100:.1f}% | {sp['mean_minus_delta_log2_mic']:+.3f} | {sp['best_minus_delta_log2_mic']:+.3f} |",
                f"| {b} | uniform_random_exact | 0 | 0 | {rn['true_improve_hits_mean']:.2f} / 2 | {rn['worsen_rate_mean']*100:.1f}% | {rn['mean_minus_delta_log2_mic_mean']:+.3f} | {rn['best_minus_delta_log2_mic_mean']:+.3f} |",
            ]
        )

    lines.extend(
        [
            "",
            "### 4 步全局发现曲线 AUC（Discovery AUC）与配对差值（`full_agent - no_evaluator`）",
            "",
            f"- `full_agent` Discovery AUC (improve): **{methods['full_agent']['discovery_auc_improve_mean']:.3f}** ± {methods['full_agent']['discovery_auc_improve_std']:.3f}",
            f"- `no_evaluator` Discovery AUC (improve): **{methods['no_evaluator']['discovery_auc_improve_mean']:.3f}** ± {methods['no_evaluator']['discovery_auc_improve_std']:.3f}",
            f"- `evaluator_static_top_b_delta` Discovery AUC: **{methods['evaluator_static_top_b_delta']['discovery_auc_improve']:.3f}**",
            f"- `evaluator_static_top_b_p_improve` Discovery AUC: **{methods['evaluator_static_top_b_p_improve']['discovery_auc_improve']:.3f}**",
            f"- `uniform_random_exact` 期望 Discovery AUC: **{methods['uniform_random_exact']['discovery_auc_improve_mean']:.3f}**",
            "",
            "| 预算 B | Δ Hits (Full - NoEval) | Δ Worsen Rate | Δ Mean -Δlog2(MIC) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for b in BUDGETS:
        p = paired[b]
        lines.append(
            f"| {b} | {p['hits_diff_mean']:+.3f} | {p['worsen_rate_diff_mean']*100:+.1f}% | {p['mean_minus_delta_log2_mic_diff_mean']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 逐种子（42 / 43 / 44）选点与假设演化轨迹",
            "",
            "| Seed | 臂 | Round 1 (共享) | Round 2 | Round 3 | Round 4 | B=4 Hits | B=4 Worsen | B=4 Mean -Δlog2 |",
            "|---:|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for arm_name in ("full_agent", "no_evaluator"):
        for seed_item in methods[arm_name]["per_seed"]:
            b4 = seed_item["by_budget"][4]
            step_labels = []
            for st in seed_item["decoded"]["steps"]:
                step_labels.append(f"{st['variant_name']} ({st['actual_direction']}, {-st['delta_log2_mic']:+.2f})")
            lines.append(
                f"| {seed_item['seed']} | {arm_name} | {step_labels[0]} | {step_labels[1]} | {step_labels[2]} | {step_labels[3]} | "
                f"{b4['true_improve_hits']}/2 | {b4['worsen_count']}/4 | {b4['mean_minus_delta_log2_mic']:+.3f} |"
            )

    lines.extend(["", "### 假设演化摘要", ""])
    for arm_name in ("full_agent", "no_evaluator"):
        for seed_item in methods[arm_name]["per_seed"]:
            lines.append(f"#### Seed {seed_item['seed']} — `{arm_name}`")
            for st in seed_item["decoded"]["steps"]:
                fb_txt = (
                    f" -> 收到反馈 `{st['evaluator_predicted_direction']}` (delta={st['evaluator_objective_delta']:+.3f})"
                    if st["feedback_shown_in_next_round"]
                    else ""
                )
                lines.append(
                    f"- **R{st['round']} 选 `{st['variant_name']}`**（实测 `{st['actual_direction']}`，MIC={st['modified_mic_uM']:.2f} µM，-Δlog2={st['minus_delta_log2_mic']:+.2f}）{fb_txt}："
                    f"假设「{st['active_hypothesis']}」"
                )
            lines.append("")

    lines.extend(
        [
            "## 4. 解释边界与局限性",
            "",
            "- 本实验为单一母肽（Aurein 1.2）在单菌科（Enterobacteriaceae）上的 11 变体封闭实测池序贯优选基准，统计样本量有限（3 重复种子，$N=11$），不宜单独外推为跨肽家族的一般性显著性结论。",
            "- `Ours-v8` 概率来自该母肽的 star-holdout 模型，搜索期不接触湿实验 MIC；第 1 轮选点由两臂共享，确保仅对比闭环反馈对第 2–4 轮决策的影响。",
            "- 静态预测器基线（`evaluator_static_top_b_*`）假设预先支付了全池 11 次评估开销；闭环 Agent 仅对已选分子查询了最多 $B-1$ 次评估反馈。",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_run(output_root: Path) -> dict[str, Any]:
    """Verify LOCKED.json, join private truth, compute exact baselines, and write outputs."""
    lock = verify_lock(output_root)
    config = json.loads((output_root / "frozen_config.json").read_text(encoding="utf-8"))
    pool = json.loads((output_root / "planner_pool.json").read_text(encoding="utf-8"))
    scores = json.loads((output_root / "private" / "evaluator_scores.json").read_text(encoding="utf-8"))["scores"]
    # Opened ONLY after verify_lock succeeds.
    truth = json.loads((output_root / "private" / "mic_truth.json").read_text(encoding="utf-8"))["truth"]

    all_ids = [item["candidate_id"] for item in pool["candidates"]]
    null_subsets, null_summary = _combinatorial_null(all_ids, truth)

    full_rows = _read_jsonl(output_root / "full_agent_trajectories.jsonl")
    nofb_rows = _read_jsonl(output_root / "no_evaluator_trajectories.jsonl")

    def evaluate_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        per_seed = []
        for traj in rows:
            decoded = _decode_trajectory(traj, scores, truth)
            by_budget = {
                b: _evaluate_subset(traj["selected_ids"][:b], truth, null_subsets[b])
                for b in BUDGETS
            }
            per_seed.append(
                {
                    "seed": int(traj["seed"]),
                    "by_budget": by_budget,
                    "discovery_auc_improve": _discovery_auc(by_budget),
                    "decoded": decoded,
                }
            )
        aucs = [item["discovery_auc_improve"] for item in per_seed]
        return {
            "per_seed": per_seed,
            "aggregate_by_budget": _aggregate_seed_metrics(per_seed),
            "discovery_auc_improve_mean": _mean(aucs),
            "discovery_auc_improve_std": _std(aucs),
        }

    full_eval = evaluate_arm(full_rows)
    nofb_eval = evaluate_arm(nofb_rows)

    ranked_delta = sorted(
        all_ids,
        key=lambda cid: (-float(scores[cid]["objective_delta"]), -float(scores[cid]["p_improve"]), cid),
    )
    ranked_pimp = sorted(
        all_ids,
        key=lambda cid: (-float(scores[cid]["p_improve"]), -float(scores[cid]["objective_delta"]), cid),
    )
    static_delta_by_b = {b: _evaluate_subset(ranked_delta[:b], truth, null_subsets[b]) for b in BUDGETS}
    static_pimp_by_b = {b: _evaluate_subset(ranked_pimp[:b], truth, null_subsets[b]) for b in BUDGETS}

    paired_diff: dict[int, dict[str, float]] = {}
    for b in BUDGETS:
        hits_d = [
            f["by_budget"][b]["true_improve_hits"] - n["by_budget"][b]["true_improve_hits"]
            for f, n in zip(full_eval["per_seed"], nofb_eval["per_seed"], strict=True)
        ]
        wor_d = [
            f["by_budget"][b]["worsen_rate"] - n["by_budget"][b]["worsen_rate"]
            for f, n in zip(full_eval["per_seed"], nofb_eval["per_seed"], strict=True)
        ]
        pot_d = [
            f["by_budget"][b]["mean_minus_delta_log2_mic"] - n["by_budget"][b]["mean_minus_delta_log2_mic"]
            for f, n in zip(full_eval["per_seed"], nofb_eval["per_seed"], strict=True)
        ]
        paired_diff[b] = {
            "hits_diff_mean": _mean(hits_d),
            "worsen_rate_diff_mean": _mean(wor_d),
            "mean_minus_delta_log2_mic_diff_mean": _mean(pot_d),
        }

    rand_auc = sum(null_summary[b]["true_improve_hits_mean"] for b in BUDGETS) / (len(BUDGETS) * TOTAL_IMPROVE)
    analysis = {
        "protocol": {
            "case_id": pool["case_id"],
            "target_family": pool["target_family"],
            "seeds": config["seeds"],
            "rounds": config["rounds"],
            "picks_per_round": config["picks_per_round"],
            "requested_model": config["requested_model"],
            "returned_models": lock["returned_models"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "max_output_tokens": config["max_output_tokens"],
            "request_count": lock["request_count"],
            "locked_at_utc": lock["locked_at_utc"],
        },
        "methods": {
            "full_agent": full_eval,
            "no_evaluator": nofb_eval,
            "evaluator_static_top_b_delta": {
                "ranked_candidate_ids": ranked_delta,
                "ranked_variants": [truth[cid]["variant_name"] for cid in ranked_delta],
                "by_budget": static_delta_by_b,
                "discovery_auc_improve": _discovery_auc(static_delta_by_b),
            },
            "evaluator_static_top_b_p_improve": {
                "ranked_candidate_ids": ranked_pimp,
                "ranked_variants": [truth[cid]["variant_name"] for cid in ranked_pimp],
                "by_budget": static_pimp_by_b,
                "discovery_auc_improve": _discovery_auc(static_pimp_by_b),
            },
            "uniform_random_exact": {
                "by_budget": null_summary,
                "discovery_auc_improve_mean": rand_auc,
            },
        },
        "paired_full_minus_no_evaluator": paired_diff,
    }

    csv_rows: list[dict[str, Any]] = []
    for method_name, eval_obj in (("full_agent", full_eval), ("no_evaluator", nofb_eval)):
        for seed_item in eval_obj["per_seed"]:
            for b in BUDGETS:
                r = seed_item["by_budget"][b]
                csv_rows.append(
                    {
                        "method": method_name,
                        "scope": f"seed_{seed_item['seed']}",
                        "budget_b": b,
                        "evaluator_queries_search": (b - 1) if method_name == "full_agent" else 0,
                        "llm_calls": b,
                        "true_improve_hits": r["true_improve_hits"],
                        "true_improve_recall": r["true_improve_recall"],
                        "worsen_count": r["worsen_count"],
                        "worsen_rate": r["worsen_rate"],
                        "neutral_count": r["neutral_count"],
                        "mean_minus_delta_log2_mic": r["mean_minus_delta_log2_mic"],
                        "best_minus_delta_log2_mic": r["best_minus_delta_log2_mic"],
                        "worst_minus_delta_log2_mic": r["worst_minus_delta_log2_mic"],
                        "exact_random_tail_prob_potency": r["exact_random_tail_prob_potency"],
                        "exact_random_tail_prob_hits": r["exact_random_tail_prob_hits"],
                        "selected_variants": "|".join(r["selected_variants"]),
                    }
                )
        for b in BUDGETS:
            agg = eval_obj["aggregate_by_budget"][b]
            csv_rows.append(
                {
                    "method": method_name,
                    "scope": "mean_3seeds",
                    "budget_b": b,
                    "evaluator_queries_search": (b - 1) if method_name == "full_agent" else 0,
                    "llm_calls": b,
                    "true_improve_hits": agg["true_improve_hits_mean"],
                    "true_improve_recall": agg["true_improve_recall_mean"],
                    "worsen_count": agg["worsen_count_mean"],
                    "worsen_rate": agg["worsen_rate_mean"],
                    "neutral_count": agg["neutral_count_mean"],
                    "mean_minus_delta_log2_mic": agg["mean_minus_delta_log2_mic_mean"],
                    "best_minus_delta_log2_mic": agg["best_minus_delta_log2_mic_mean"],
                    "worst_minus_delta_log2_mic": agg["worst_minus_delta_log2_mic_mean"],
                    "exact_random_tail_prob_potency": agg["exact_random_tail_prob_potency_mean"],
                    "exact_random_tail_prob_hits": agg["exact_random_tail_prob_hits_mean"],
                    "selected_variants": "",
                }
            )

    for method_name, by_b in (
        ("evaluator_static_top_b_delta", static_delta_by_b),
        ("evaluator_static_top_b_p_improve", static_pimp_by_b),
    ):
        for b in BUDGETS:
            r = by_b[b]
            csv_rows.append(
                {
                    "method": method_name,
                    "scope": "deterministic",
                    "budget_b": b,
                    "evaluator_queries_search": 11,
                    "llm_calls": 0,
                    "true_improve_hits": r["true_improve_hits"],
                    "true_improve_recall": r["true_improve_recall"],
                    "worsen_count": r["worsen_count"],
                    "worsen_rate": r["worsen_rate"],
                    "neutral_count": r["neutral_count"],
                    "mean_minus_delta_log2_mic": r["mean_minus_delta_log2_mic"],
                    "best_minus_delta_log2_mic": r["best_minus_delta_log2_mic"],
                    "worst_minus_delta_log2_mic": r["worst_minus_delta_log2_mic"],
                    "exact_random_tail_prob_potency": r["exact_random_tail_prob_potency"],
                    "exact_random_tail_prob_hits": r["exact_random_tail_prob_hits"],
                    "selected_variants": "|".join(r["selected_variants"]),
                }
            )

    for b in BUDGETS:
        rn = null_summary[b]
        csv_rows.append(
            {
                "method": "uniform_random_exact",
                "scope": f"exact_comb_11_{b}",
                "budget_b": b,
                "evaluator_queries_search": 0,
                "llm_calls": 0,
                "true_improve_hits": rn["true_improve_hits_mean"],
                "true_improve_recall": rn["true_improve_recall_mean"],
                "worsen_count": rn["worsen_count_mean"],
                "worsen_rate": rn["worsen_rate_mean"],
                "neutral_count": rn["neutral_count_mean"],
                "mean_minus_delta_log2_mic": rn["mean_minus_delta_log2_mic_mean"],
                "best_minus_delta_log2_mic": rn["best_minus_delta_log2_mic_mean"],
                "worst_minus_delta_log2_mic": rn["worst_minus_delta_log2_mic_mean"],
                "exact_random_tail_prob_potency": "",
                "exact_random_tail_prob_hits": "",
                "selected_variants": "",
            }
        )

    write_json_atomic(output_root / "analysis.json", analysis)
    _write_csv(output_root / "metrics_by_budget.csv", csv_rows)
    report_text = _format_markdown_report(analysis)
    (output_root / "REPORT.md").write_text(report_text, encoding="utf-8")
    print(json.dumps({"status": "ANALYZED", "output_root": str(output_root)}, ensure_ascii=False))
    return analysis
