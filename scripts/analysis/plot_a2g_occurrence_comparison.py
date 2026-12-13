#!/usr/bin/env python3
"""Plot A2G repeated-structure comparisons for occurrence cutoffs 2, 3, and 5.

The first two panels select the validation-best repeated structure at each
complexity cap. The third panel selects a formula per seed from all candidates
and reports mean test R² with a 95% t interval.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_SUMMARY = (
    REPO_ROOT / "results/experiments/a2g_takeoff_landing/main/experiment_007"
    / "cross_seed_formula_summary/main"
)
PYSR_SUMMARY = (
    REPO_ROOT / "results/experiments/a2g_takeoff_landing/pysr/run_001"
    / "cross_seed_formula_summary/pysr"
)
FIGURE_DIR = REPO_ROOT / "results/figures/a2g_takeoff_landing/pysr/run_001"

COLORS = {"Main model": "#2563eb", "PySR baseline": "#dc2626"}
MARKERS = {"Main model": "o", "PySR baseline": "^"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], *keys: str) -> float | None:
    for key in keys:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def read_repeated(path: Path) -> list[dict[str, object]]:
    rows = []
    for row in read_csv(path):
        complexity = number(row, "canonical_complexity", "mean_complexity")
        validation = number(row, "mean_validation_r2", "validation_mean_r2")
        test = number(row, "mean_test_r2", "test_mean_r2")
        occurrence = number(row, "occurrence_count", "seed_count")
        if None in (complexity, validation, test, occurrence):
            continue
        rows.append({**row, "_complexity": complexity,
                     "_validation": validation, "_test": test,
                     "_occurrence": occurrence})
    return rows


def read_all_by_seed(path: Path) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for row in read_csv(path):
        complexity = number(row, "canonical_complexity", "complexity")
        validation = number(row, "validation_mean_r2", "mean_validation_r2")
        test = number(row, "test_mean_r2", "mean_test_r2")
        if None in (complexity, validation, test):
            continue
        seed = row.get("seed", "")
        result.setdefault(seed, []).append({
            **row, "_complexity": complexity,
            "_validation": validation, "_test": test,
        })
    return result


def t_critical_975(df: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:
        # Cornish-Fisher approximation, sufficient if SciPy is unavailable.
        z = 1.959963984540054
        v = float(df)
        return (z + (z**3 + z) / (4 * v)
                + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
                + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z)
                / (384 * v**3))


def all_results_curve(data: dict[str, dict[str, list[dict[str, object]]]]):
    common_seeds = sorted(set.intersection(*(
        {seed for seed in seeds if seed} for seeds in data.values()
    )))
    if not common_seeds:
        raise RuntimeError("No common seeds in main-model and PySR candidate summaries")

    minima = [min(row["_complexity"] for row in data[name][seed])
              for name in data for seed in common_seeds]
    max_complexity = max(row["_complexity"] for name in data
                         for seed in common_seeds for row in data[name][seed])
    caps = range(math.ceil(max(minima)), math.floor(max_complexity) + 1)
    curve: dict[str, dict[str, list[float]]] = {}
    for name, by_seed in data.items():
        xs, means, lows, highs = [], [], [], []
        for cap in caps:
            scores = []
            for seed in common_seeds:
                eligible = [r for r in by_seed[seed] if r["_complexity"] <= cap]
                if eligible:
                    best = max(eligible, key=lambda r: (
                        r["_validation"], -r["_complexity"],
                        r.get("canonical_structure", ""),
                    ))
                    scores.append(float(best["_test"]))
            if not scores:
                continue
            mean = statistics.mean(scores)
            if len(scores) > 1:
                half_width = t_critical_975(len(scores) - 1) * statistics.stdev(scores) / math.sqrt(len(scores))
            else:
                half_width = 0.0
            xs.append(cap)
            means.append(mean)
            lows.append(half_width)
            highs.append(half_width)
        curve[name] = {"x": xs, "mean": means, "lower": lows, "upper": highs}
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args()

    repeated = {
        "Main model": read_repeated(MAIN_SUMMARY / "main_model_repeated_structures.csv"),
        "PySR baseline": read_repeated(PYSR_SUMMARY / "pysr_baseline_repeated_structures.csv"),
    }
    all_data = {
        "Main model": read_all_by_seed(MAIN_SUMMARY / "main_model_all_results.csv"),
        "PySR baseline": read_all_by_seed(PYSR_SUMMARY / "pysr_baseline_all_results.csv"),
    }
    all_curve = all_results_curve(all_data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11})

    for cutoff in (2, 3, 5):
        filtered = {
            name: [r for r in rows if r["_occurrence"] >= cutoff]
            for name, rows in repeated.items()
        }
        if not all(filtered.values()):
            counts = {name: len(rows) for name, rows in filtered.items()}
            raise RuntimeError(f"No repeated structures at cutoff {cutoff}: {counts}")
        start = math.ceil(max(min(float(r["_complexity"]) for r in rows)
                             for rows in filtered.values()))
        max_cap = math.floor(max(float(r["_complexity"])
                                 for rows in filtered.values() for r in rows))
        caps = list(range(start, max_cap + 1))
        if not caps:
            raise RuntimeError(f"No complexity caps available for cutoff {cutoff}")

        panel_count = 3 if cutoff == 2 else 2
        fig, axes = plt.subplots(
            1, panel_count,
            figsize=(16.5, 4.9) if panel_count == 3 else (11.0, 4.9),
            constrained_layout=True,
            squeeze=False,
        )
        axes = axes[0]
        for ax, field, ylabel in (
            (axes[0], "_validation", "Best validation R²"),
            (axes[1], "_test", "Test R² of validation-selected formula"),
        ):
            for name, rows in filtered.items():
                xs, ys = [], []
                for cap in caps:
                    eligible = [r for r in rows if r["_complexity"] <= cap]
                    if not eligible:
                        continue
                    best = max(eligible, key=lambda r: (
                        r["_validation"], -r["_complexity"],
                        r.get("canonical_structure", ""),
                    ))
                    xs.append(cap)
                    ys.append(float(best[field]))
                ax.plot(xs, ys, label=name, color=COLORS[name],
                        marker=MARKERS[name], linestyle="None", markersize=7,
                        markeredgewidth=1.1, zorder=3)
            ax.set_xlabel("Complexity cap")
            ax.set_ylabel(ylabel)
            ax.set_xlim(left=start - 0.5)
            ax.set_xticks(caps)
            ax.grid(True, alpha=0.28, linewidth=0.8)
            ax.legend(frameon=False)

        if cutoff == 2:
            ax = axes[2]
            for name, values in all_curve.items():
                ax.errorbar(values["x"], values["mean"],
                            yerr=[values["lower"], values["upper"]],
                            label=name, color=COLORS[name], marker=MARKERS[name],
                            linestyle="-", linewidth=1.5, markersize=5,
                            capsize=2.5)
            ax.set_xlabel("Complexity threshold")
            ax.set_ylabel("Test R² (mean ± 95% CI)")
            ax.grid(True, alpha=0.28, linewidth=0.8)
            ax.legend(frameon=False)

        for index, ax in enumerate(axes):
            ax.text(0.0, 1.015, f"({chr(ord('a') + index)})",
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=13, clip_on=False)
        output = args.output_dir / f"a2g_repeated_structure_comparison_occurrence_ge_{cutoff}"
        fig.savefig(output.with_suffix(".png"), dpi=220)
        fig.savefig(output.with_suffix(".pdf"))
        plt.close(fig)
        print(f"Saved {output.with_suffix('.png')}")
        print(f"Saved {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
