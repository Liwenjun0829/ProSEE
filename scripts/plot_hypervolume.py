#!/usr/bin/env python3
"""Plot tree-model vs random-ablation validation/test HV histories.

Example:
    python scripts/plot_hypervolume.py \
        results/experiments/a2g_takeoff_landing/main/experiment_007

The figure is saved under ``results/figures/<scene>/<mode>/<experiment>/``.
It uses the aggregate per-iteration CSVs written by the experiment runner and
does not rerun models.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def _read_hypervolume_rows(experiment_dir: Path, split: str) -> list[dict[str, float]]:
    path = (
        experiment_dir / "summary" / "hypervolume"
        / f"tree_vs_random_{split}_hypervolume_by_iteration.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing aggregate HV data: {path}")

    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "iteration", "tree_model_hypervolume",
            "random_permutation_hypervolume",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        for row in reader:
            try:
                iteration = float(row["iteration"])
                tree_hv = float(row["tree_model_hypervolume"])
                random_hv = float(row["random_permutation_hypervolume"])
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in (iteration, tree_hv, random_hv)):
                rows.append({
                    "iteration": iteration,
                    "tree_model_hypervolume": tree_hv,
                    "random_permutation_hypervolume": random_hv,
                })
    rows.sort(key=lambda row: row["iteration"])
    if not rows:
        raise ValueError(f"No finite HV rows found in {path}")
    return rows


def _default_output_path(experiment_dir: Path) -> Path:
    """Place figures under results/figures, grouped by scene and experiment."""
    for ancestor in experiment_dir.parents:
        if ancestor.name == "experiments" and ancestor.parent.name == "results":
            relative_experiment = experiment_dir.relative_to(ancestor)
            return (
                ancestor.parent / "figures" / relative_experiment
                / "tree_vs_random_validation_test_hypervolume_by_iteration.png"
            )
    raise ValueError(
        "Experiment directory must be inside a ProSEE results/experiments tree "
        "to use the default results/figures output location; pass --output otherwise."
    )


def plot_hypervolume(experiment_dir: Path, *, output: Path | None = None) -> Path:
    experiment_dir = experiment_dir.resolve()
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")
    data = {
        split: _read_hypervolume_rows(experiment_dir, split)
        for split in ("validation", "test")
    }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib in the active Python environment") from exc

    styles = {
        "tree_model_hypervolume": ("o", "#1f77b4", "Tree model"),
        "random_permutation_hypervolume": (
            "^", "#ff7f0e", "Random permutation ablation",
        ),
    }
    figure, axes = plt.subplots(1, 2, figsize=(16, 8), squeeze=False)
    for axis, split in zip(axes[0], ("validation", "test")):
        rows = data[split]
        for column, (marker, color, label) in styles.items():
            axis.plot(
                [row["iteration"] for row in rows],
                [row[column] for row in rows],
                marker=marker, markersize=9.4, linewidth=1.75,
                color=color, label=label,
            )
        for spine in axis.spines.values():
            spine.set_linewidth(0.9)
        axis.set_xlabel("Iteration", fontsize=15)
        axis.set_ylabel(f"{split.capitalize()} hypervolume", fontsize=15)
        axis.tick_params(axis="both", labelsize=13)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=13, loc="upper left", framealpha=1.0)

    figure.tight_layout()
    output_path = output or _default_output_path(experiment_dir)
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="experiment directory")
    parser.add_argument("--output", type=Path, help="optional output image path")
    args = parser.parse_args()
    output = plot_hypervolume(args.experiment_dir, output=args.output)
    print(f"Saved HV figure: {output}")


if __name__ == "__main__":
    main()
