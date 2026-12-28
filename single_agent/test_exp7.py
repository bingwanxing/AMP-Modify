"""
Quick test for Exp-7 external validation.

Tests the sequence baseline evaluator on a single case.
"""

from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from single_agent.exp7_external_validation import (
    SimpleSequenceBaseline,
    load_candidate_pool,
    rank_by_external,
    compare_rankings,
)


def test_sequence_baseline():
    """Test the sequence baseline scorer."""
    evaluator = SimpleSequenceBaseline()

    # Test sequences
    test_cases = [
        ("KWKLFKKIGAVLKVL", "Known AMP - should score high"),
        ("AAAAAAAAAA", "All alanine - should score low"),
        ("KKKKKKKKKK", "All lysine - high charge but no hydrophobic balance"),
        ("", "Empty - should handle gracefully"),
    ]

    print("Testing Sequence Baseline Evaluator:")
    print("-" * 60)
    for seq, description in test_cases:
        score = evaluator.score_peptide(seq)
        print(f"{description:40s} | Score: {score:.3f}")
    print()


def test_on_real_data():
    """Test on a real case if available."""
    base_dir = Path("outputs/planner_evaluator_ablation_8case_run2/cases")
    if not base_dir.exists():
        print("Historical data not found, skipping real data test")
        return

    # Try C2
    c2_feedback = base_dir / "C2" / "baseline" / "final-state.json"
    if not c2_feedback.exists():
        print("C2 feedback state not found, skipping")
        return

    print("Testing on real C2 data:")
    print("-" * 60)

    # Load candidates
    try:
        candidates = load_candidate_pool(c2_feedback)
        print(f"Loaded {len(candidates)} candidates from C2 feedback pool")

        # Score with baseline
        evaluator = SimpleSequenceBaseline()
        results = rank_by_external(candidates[:10], evaluator)  # First 10 for speed

        print(f"\nTop 3 by external score:")
        for i, res in enumerate(results[:3], 1):
            print(f"  {i}. {res.candidate_key[:30]:30s} | Ext: {res.external_score:.3f} | Int: {res.internal_score:.3f}")

        # Compare rankings
        comparison = compare_rankings(results, top_k=5)
        print(f"\nTop-5 overlap: {comparison['topk_overlap']}/5")
        print(f"Rank correlation: {comparison.get('rank_correlation_spearman', 'N/A')}")

    except Exception as e:
        print(f"Error loading real data: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 60)
    print("Exp-7 External Validation - Quick Test")
    print("=" * 60)
    print()

    test_sequence_baseline()
    test_on_real_data()

    print()
    print("Test complete!")
    print()
    print("To run full Exp-7:")
    print("  bash single_agent/run_exp7_external_validation.sh sequence_baseline")
