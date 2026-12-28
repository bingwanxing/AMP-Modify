"""Plot frozen pair probabilities for completed C7 neutral-objective searches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from single_agent.c7_neutral_analysis import CASE_FOLDER, RUNS


def plot(repro_root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing plot: {output}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = ("#267d91", "#ce763a", "#6367a6")
    for run, color in zip(RUNS, colors):
        folder = repro_root / run / CASE_FOLDER
        config = json.loads((folder / "run-config.json").read_text(encoding="utf-8"))
        state = json.loads((folder / "final-state.json").read_text(encoding="utf-8"))
        result = json.loads((folder / "run-result.json").read_text(encoding="utf-8"))
        if (config["objective_direction"] != "neutral"
                or state["task"]["objective"]["direction"] != "neutral"
                or result["status"] != "STOPPED"):
            raise ValueError(f"not a completed neutral search: {folder}")
        candidates = state["candidates"]["candidates"]
        if result["candidate_count"] != len(candidates):
            raise ValueError(f"candidate count mismatch: {folder}")
        improve = [c["external_evaluation"]["secondary_scores"]["pair_improve_probability"]
                   for c in candidates if c.get("external_evaluation")]
        neutral = [c["external_evaluation"]["secondary_scores"]["pair_neutral_probability"]
                   for c in candidates if c.get("external_evaluation")]
        for ax, values in zip(axes, (improve, neutral)):
            ax.hist(values, bins=20, range=(0, 1), density=True, histtype="step",
                    linewidth=1.8, color=color, label=f"seed {config['seed']} (n={len(values)})")
    for ax, label in zip(axes, ("P(improve)", "P(neutral)")):
        ax.set(xlim=(0, 1), xlabel=f"Frozen pair head {label}", ylabel="Density")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("C7 neutral-objective searches: distinct-seed candidate pools")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.repro_root, args.output)


if __name__ == "__main__":
    main()
