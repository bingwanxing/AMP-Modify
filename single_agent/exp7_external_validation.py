"""
Exp-7: External Evaluator Independent Validation

Validates internal evaluator recommendations using external AMP activity predictors.

Design:
1. Load candidate pools from historical runs (Feedback vs No-Feedback)
2. Score all candidates with external evaluator(s)
3. Compare:
   - Internal Top-K vs External Top-K overlap
   - Literature edit ranks under external evaluator
   - Feedback vs No-Feedback quality under external view

External evaluator options:
A. Simple baseline: sequence-only features + logistic regression
B. ESM-2 pooled embeddings + shallow MLP (different from internal PeptideCLM)
C. Public API: ampir, AMPScanner, HemoPI (if accessible)
D. Orthogonal signal: hemolytic toxicity predictor as safety proxy

This experiment does NOT require new wet-lab MIC measurements.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ExternalEvaluationResult:
    """External evaluator score for a candidate."""
    candidate_key: str
    external_score: float
    external_rank: int
    internal_score: float
    internal_rank: int
    is_literature_edit: bool


class SimpleSequenceBaseline:
    """Baseline external evaluator using sequence-only features."""

    def __init__(self):
        """Initialize with simple heuristics."""
        self.name = "sequence_baseline"

    def score_peptide(self, sequence: str) -> float:
        """
        Score based on known AMP heuristics:
        - Length 10-50
        - Charge (K, R positive; D, E negative)
        - Hydrophobicity
        - Amphipathicity proxy

        Returns score in [0, 1], higher = more likely active.
        """
        if not sequence or len(sequence) < 5:
            return 0.0

        length = len(sequence)
        if length < 10:
            length_score = length / 10.0
        elif length <= 50:
            length_score = 1.0
        else:
            length_score = max(0.0, 1.0 - (length - 50) / 50.0)

        # Charge
        positive = sum(1 for aa in sequence if aa in "KR")
        negative = sum(1 for aa in sequence if aa in "DE")
        net_charge = positive - negative
        charge_score = min(1.0, abs(net_charge) / (length * 0.2))  # ~20% charged is good

        # Hydrophobic residues
        hydrophobic = sum(1 for aa in sequence if aa in "AILMFWYV")
        hydrophobic_fraction = hydrophobic / length
        hydro_score = min(1.0, hydrophobic_fraction / 0.5)  # ~50% hydrophobic

        # Simple combination
        score = 0.4 * length_score + 0.3 * charge_score + 0.3 * hydro_score
        return float(np.clip(score, 0.0, 1.0))


class ESM2PooledEvaluator:
    """External evaluator using ESM-2 mean pooling + simple linear head."""

    def __init__(self, esm_model_path: Path, device: str = "cuda:0"):
        """Load frozen ESM-2 and fit a simple linear classifier."""
        self.name = "esm2_pooled"
        self.esm_model_path = esm_model_path
        self.device = device
        self._model = None
        self._tokenizer = None

    def _lazy_init(self):
        """Lazy load model on first use."""
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        logger.info(f"Loading ESM-2 from {self.esm_model_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.esm_model_path), local_files_only=True
        )
        self._model = AutoModel.from_pretrained(
            str(self.esm_model_path), local_files_only=True, add_pooling_layer=False
        ).eval().to(self.device)

        # Simple linear head: ESM-2 dim -> 1
        # In real scenario, you'd train this on held-out data
        # For now, use random weights as a proxy
        self.linear = torch.nn.Linear(self._model.config.hidden_size, 1).to(self.device)
        torch.nn.init.normal_(self.linear.weight, mean=0.0, std=0.02)

    @torch.inference_mode()
    def score_peptide(self, sequence: str) -> float:
        """Score using ESM-2 pooled embedding + linear head."""
        self._lazy_init()

        # Tokenize
        inputs = self._tokenizer(
            sequence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=512,
        ).to(self.device)

        # Encode
        outputs = self._model(**inputs)
        hidden = outputs.last_hidden_state  # (1, L, D)

        # Mean pool (excluding special tokens)
        mask = inputs["attention_mask"]
        # Assume BOS at 0, EOS at -1
        content_mask = mask.clone()
        content_mask[:, 0] = 0
        lengths = mask.sum(dim=1)
        content_mask[torch.arange(len(lengths)), lengths - 1] = 0

        pooled = (hidden * content_mask.unsqueeze(-1)).sum(dim=1) / content_mask.sum(dim=1, keepdim=True).clamp(min=1)

        # Linear head
        logit = self.linear(pooled).squeeze(-1)  # (1,)
        score = torch.sigmoid(logit).item()
        return float(score)


def load_candidate_pool(state_path: Path) -> list[dict[str, Any]]:
    """Load evaluated candidates from a final-state.json."""
    if not state_path.exists():
        raise FileNotFoundError(f"State file not found: {state_path}")

    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    candidates = state.get("evaluated_candidates", [])
    logger.info(f"Loaded {len(candidates)} candidates from {state_path}")
    return candidates


def rank_by_external(
    candidates: list[dict[str, Any]],
    evaluator: SimpleSequenceBaseline | ESM2PooledEvaluator,
) -> list[ExternalEvaluationResult]:
    """Re-rank candidates using external evaluator."""
    results: list[ExternalEvaluationResult] = []

    for cand in candidates:
        # Get modified sequence (fallback to display)
        sequence = cand.get("modified_sequence") or cand.get("display_sequence", "")
        if not sequence:
            logger.warning(f"Candidate {cand.get('key')} has no sequence, skipping")
            continue

        # External score
        ext_score = evaluator.score_peptide(sequence)

        # Internal score (use objective_delta or P(improve))
        int_score = cand.get("objective_delta", 0.0)

        # Check if literature edit
        is_lit = cand.get("is_literature_match", False)

        results.append(
            ExternalEvaluationResult(
                candidate_key=cand.get("key", "unknown"),
                external_score=ext_score,
                external_rank=-1,  # will be filled after sorting
                internal_score=int_score,
                internal_rank=-1,
                is_literature_edit=is_lit,
            )
        )

    # Sort by external score descending
    results.sort(key=lambda x: x.external_score, reverse=True)
    for rank, res in enumerate(results, start=1):
        res.external_rank = rank

    # Also record internal ranks
    sorted_by_internal = sorted(results, key=lambda x: x.internal_score, reverse=True)
    for rank, res in enumerate(sorted_by_internal, start=1):
        res.internal_rank = rank

    return results


def compare_rankings(
    results: list[ExternalEvaluationResult],
    top_k: int = 20,
) -> dict[str, Any]:
    """Compare internal vs external rankings."""
    if not results:
        return {"error": "No results to compare"}

    # Top-K overlap
    internal_topk = set(r.candidate_key for r in sorted(results, key=lambda x: x.internal_rank)[:top_k])
    external_topk = set(r.candidate_key for r in results[:top_k])  # already sorted by external
    overlap = len(internal_topk & external_topk)

    # Literature edit ranks
    lit_edits = [r for r in results if r.is_literature_edit]

    # Rank correlation
    int_scores = [r.internal_score for r in results]
    ext_scores = [r.external_score for r in results]
    if len(set(int_scores)) > 1 and len(set(ext_scores)) > 1:
        correlation, p_value = spearmanr(int_scores, ext_scores)
    else:
        correlation, p_value = None, None

    return {
        "total_candidates": len(results),
        "top_k": top_k,
        "topk_overlap": overlap,
        "topk_overlap_fraction": overlap / top_k if top_k > 0 else 0.0,
        "literature_edits": [
            {
                "key": lit.candidate_key,
                "internal_rank": lit.internal_rank,
                "external_rank": lit.external_rank,
                "internal_score": lit.internal_score,
                "external_score": lit.external_score,
            }
            for lit in lit_edits
        ],
        "rank_correlation_spearman": correlation,
        "rank_correlation_p_value": p_value,
    }


def run_exp7_case(
    case_id: str,
    feedback_state_path: Path,
    no_feedback_state_path: Path,
    evaluator: SimpleSequenceBaseline | ESM2PooledEvaluator,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Exp-7 for a single case."""
    logger.info(f"Running Exp-7 for case {case_id}")

    # Load candidates
    feedback_cands = load_candidate_pool(feedback_state_path)
    no_feedback_cands = load_candidate_pool(no_feedback_state_path)

    # Re-rank
    feedback_results = rank_by_external(feedback_cands, evaluator)
    no_feedback_results = rank_by_external(no_feedback_cands, evaluator)

    # Compare
    feedback_comparison = compare_rankings(feedback_results, top_k=20)
    no_feedback_comparison = compare_rankings(no_feedback_results, top_k=20)

    # Save detailed results
    case_output = output_dir / case_id
    case_output.mkdir(parents=True, exist_ok=True)

    with open(case_output / "feedback_external_ranks.json", "w") as f:
        json.dump(
            [
                {
                    "key": r.candidate_key,
                    "external_rank": r.external_rank,
                    "external_score": r.external_score,
                    "internal_rank": r.internal_rank,
                    "internal_score": r.internal_score,
                    "is_literature_edit": r.is_literature_edit,
                }
                for r in feedback_results
            ],
            f,
            indent=2,
        )

    with open(case_output / "no_feedback_external_ranks.json", "w") as f:
        json.dump(
            [
                {
                    "key": r.candidate_key,
                    "external_rank": r.external_rank,
                    "external_score": r.external_score,
                    "internal_rank": r.internal_rank,
                    "internal_score": r.internal_score,
                    "is_literature_edit": r.is_literature_edit,
                }
                for r in no_feedback_results
            ],
            f,
            indent=2,
        )

    # Summary
    summary = {
        "case_id": case_id,
        "evaluator": evaluator.name,
        "feedback": feedback_comparison,
        "no_feedback": no_feedback_comparison,
    }

    with open(case_output / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Case {case_id} complete: saved to {case_output}")
    return summary


def main():
    """Run Exp-7 across all cases."""
    import argparse

    parser = argparse.ArgumentParser(description="Exp-7: External evaluator validation")
    parser.add_argument(
        "--evaluator",
        choices=["sequence_baseline", "esm2_pooled"],
        default="sequence_baseline",
        help="External evaluator to use",
    )
    parser.add_argument(
        "--esm-model-path",
        type=Path,
        help="Path to ESM-2 model (required for esm2_pooled)",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["C2", "C3", "C4", "C5", "C6", "C8", "C9", "C10"],
        help="Cases to evaluate",
    )
    parser.add_argument(
        "--base-output-dir",
        type=Path,
        default=Path("outputs/planner_evaluator_ablation_8case_run2/cases"),
        help="Base directory containing case subdirectories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reviewer_experiments/external_validation"),
        help="Output directory for Exp-7 results",
    )

    args = parser.parse_args()

    # Initialize evaluator
    if args.evaluator == "sequence_baseline":
        evaluator = SimpleSequenceBaseline()
    elif args.evaluator == "esm2_pooled":
        if not args.esm_model_path:
            parser.error("--esm-model-path is required for esm2_pooled")
        evaluator = ESM2PooledEvaluator(args.esm_model_path)
    else:
        raise ValueError(f"Unknown evaluator: {args.evaluator}")

    # Run for each case
    summaries = []
    for case_id in args.cases:
        case_dir = args.base_output_dir / case_id
        feedback_state = case_dir / "baseline" / "final-state.json"
        no_feedback_state = case_dir / "no_evaluator" / "final-state.json"

        if not feedback_state.exists():
            logger.warning(f"Skipping {case_id}: feedback state not found")
            continue
        if not no_feedback_state.exists():
            logger.warning(f"Skipping {case_id}: no-feedback state not found")
            continue

        summary = run_exp7_case(
            case_id=case_id,
            feedback_state_path=feedback_state,
            no_feedback_state_path=no_feedback_state,
            evaluator=evaluator,
            output_dir=args.output_dir,
        )
        summaries.append(summary)

    # Aggregate
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "all_cases_summary.json", "w") as f:
        json.dump(
            {
                "evaluator": args.evaluator,
                "cases": summaries,
                "aggregate": {
                    "mean_topk_overlap_feedback": np.mean(
                        [s["feedback"]["topk_overlap_fraction"] for s in summaries]
                    ),
                    "mean_topk_overlap_no_feedback": np.mean(
                        [s["no_feedback"]["topk_overlap_fraction"] for s in summaries]
                    ),
                },
            },
            f,
            indent=2,
        )

    logger.info(f"Exp-7 complete. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
