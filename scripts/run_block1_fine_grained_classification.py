#!/usr/bin/env python3
"""Refine Block1's two class labels using repeated formula structures.

The script selects the newest complete Block1 experiment, finds its leading
formula structure repeated across seeds, and refines class assignments with
formula-residual partitioning and cross-fit evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp
from scipy.optimize import least_squares


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_NAME = "fine_grained_classification"
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def save_fit_visualization(path: Path, records: list[dict[str, Any]]) -> None:
    """Save the original 12 pt, lettered 2x3 fit figure format."""
    plt.rcParams["font.family"] = "Nimbus Sans"
    plt.rcParams["font.size"] = 12
    colors = ("#0072BD", "#D95319", "#7E2F8E")
    figure_width = 9.5 if len(records) > 1 else 8.0
    figure_height = 5.7 if len(records) > 1 else 8.4
    fig, axes = plt.subplots(2, len(records), figsize=(figure_width, figure_height),
                             squeeze=False)
    if len(records) == 1:
        axes = axes.reshape(2, 1)
    for col, (record, color) in enumerate(zip(records, colors)):
        for row, (x_key, xlabel) in enumerate((
            ("x1", "Tx--Rx distance, d (m)"),
            ("x2", "Receiver height, h_r (m)"),
        )):
            ax = axes[row, col]
            panel_letter = chr(ord("a") + row * len(records) + col)
            ax.text(0.0, 1.015, f"({panel_letter})", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=12, clip_on=False)
            ax.scatter(record[x_key], record["y"], s=5, color="0.65",
                       alpha=0.35, linewidths=0, rasterized=True,
                       label="Measured data")
            ax.scatter(record[x_key], record["prediction"], s=5, color=color,
                       alpha=0.75, linewidths=0, rasterized=True,
                       label="Formula value")
            ax.set_xlabel(xlabel, fontsize=12)
            ax.tick_params(axis="both", labelsize=12, direction="in", top=True,
                           right=True, length=3, width=0.65)
        axes[0, col].set_title("")
    axes[0, 0].set_ylabel("Path loss, y (dB)", fontsize=12)
    axes[1, 0].set_ylabel("Path loss, y (dB)", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.015), columnspacing=2.0, fontsize=12)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.20, top=0.965,
                        wspace=0.14, hspace=0.30)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value, ensure_ascii=False)
            if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        } for row in rows)


def as_json(value: Any, default: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value) if value not in (None, "", "nan", "None") else default
    except (TypeError, json.JSONDecodeError):
        return default


def numeric(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def complete_experiment(experiment_dir: Path) -> tuple[bool, str]:
    summary_path = experiment_dir / "summary" / "mode5_seed_summary.csv"
    if not summary_path.is_file():
        return False, "missing mode5_seed_summary.csv"
    rows = read_csv(summary_path)
    if not rows:
        return False, "empty seed summary"
    if any(str(row.get("run_completed", "")).lower() != "true" for row in rows):
        return False, "one or more seeds are incomplete"
    seeds = []
    for row in rows:
        seed_path = Path(row.get("output_directory", "")).name
        if not seed_path.startswith("seed_"):
            return False, "seed summary has no seed output directory"
        seeds.append(seed_path)
        front_path = experiment_dir / seed_path / "pareto_front.csv"
        if not front_path.is_file() or not read_csv(front_path):
            return False, f"missing or empty core Pareto result for {seed_path}"
    config_seeds = {
        path.name.removesuffix("_config.json")
        for path in (experiment_dir / "configs").glob("seed_*_config.json")
    }
    if set(seeds) != config_seeds:
        return False, "seed summary and seed configs do not match"
    if not (experiment_dir / "cross_seed_formula_summary" / "main"
            / "main_model_repeated_structures.csv").is_file():
        return False, "missing repeated-structure summary"
    return True, "complete"


def find_latest_complete_experiment(results_root: Path) -> tuple[Path | None, str]:
    candidates = []
    for path in (results_root / "results" / "experiments" / "block1" / "main").glob("experiment_*"):
        try:
            number = int(path.name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if path.is_dir():
            candidates.append((number, path))
    for _, experiment_dir in sorted(candidates, reverse=True):
        is_complete, reason = complete_experiment(experiment_dir)
        if is_complete:
            return experiment_dir, "complete"
    if candidates:
        return None, "no complete Block1 experiment found; newest candidate: " + reason
    return None, "no Block1 experiment directories found"


def select_repeated_structure(experiment_dir: Path) -> tuple[dict | None, dict[str, dict]]:
    summary_path = (experiment_dir / "cross_seed_formula_summary" / "main"
                    / "main_model_repeated_structures.csv")
    rows = read_csv(summary_path)
    complete_seeds = {
        Path(row["output_directory"]).name
        for row in read_csv(experiment_dir / "summary" / "mode5_seed_summary.csv")
    }
    for structure in rows:
        occurrences = as_json(structure.get("occurrences_json"), [])
        selected: dict[str, dict] = {}
        for occurrence in occurrences:
            seed = str(occurrence.get("seed", ""))
            if seed not in complete_seeds or not occurrence.get("formula_id"):
                continue
            previous = selected.get(seed)
            try:
                row_index = int(occurrence.get("row_index", 0))
            except (TypeError, ValueError):
                row_index = 0
            if previous is None or row_index < int(previous["row_index"]):
                selected[seed] = {**occurrence, "row_index": row_index}
        if len(selected) < 2:
            continue
        missing = []
        for seed, occurrence in selected.items():
            front = read_csv(experiment_dir / seed / "pareto_front.csv")
            if not any(row.get("formula_id") == occurrence["formula_id"] for row in front):
                missing.append(seed)
        if missing:
            continue
        return structure, selected
    return None, {}


def dataset_paths(config: dict) -> dict[str, tuple[Path, Path]]:
    core_dir = PROJECT_ROOT / "src" / "prosee" / "symbolic" / "core"
    mapping = {}
    for item in config.get("data", {}).get("csv_files", []):
        name = str(item.get("name", ""))
        raw = Path(item.get("csv_path", ""))
        source = raw if raw.is_absolute() else (core_dir / raw).resolve()
        class2 = Path(str(source).replace("_class1_all.csv", "_class2_all.csv"))
        if name and source.is_file() and class2.is_file():
            mapping[name] = (source, class2)
    return mapping


def load_class_rows(path: Path, class_id: int) -> list[dict[str, Any]]:
    result = []
    for index, row in enumerate(read_csv(path)):
        x1 = numeric(row.get("tx_rx_distance"))
        x2 = numeric(row.get("rx_height"))
        y = numeric(row.get("path_loss"))
        if x1 is None or x2 is None or y is None:
            continue
        result.append({
            **row, "source_row_index": index, "source_class": class_id,
            "source_row_key": f"{class_id}:{index}",
            "tx_rx_distance": x1, "rx_height": x2, "path_loss": y,
        })
    return result


@dataclass
class Formula:
    expression: str
    parameter_names: list[str]
    parameters: list[float]
    function: Any

    @classmethod
    def from_row(cls, row: dict[str, str], dataset_name: str) -> "Formula":
        names = as_json(row.get("parameter_names"), [])
        by_dataset = as_json(row.get("parameters_by_dataset"), {})
        parameters = by_dataset.get(dataset_name)
        if parameters is None:
            parameters = as_json(row.get("parameters"), [])
            if isinstance(parameters, dict):
                parameters = parameters.get(dataset_name, [])
        expression = row.get("readable_expression", "")
        parsed = sp.sympify(expression, locals={"log": sp.log, "Abs": sp.Abs})
        if len(parameters) != len(names):
            raise ValueError(f"{row.get('formula_id')}: parameter count mismatch for {dataset_name}")
        function = sp.lambdify(
            [sp.Symbol("x1"), sp.Symbol("x2"), *[sp.Symbol(name) for name in names]],
            parsed, "numpy",
        )
        return cls(expression, list(names), [float(value) for value in parameters], function)

    def predict_with(self, parameters: list[float] | np.ndarray,
                     x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            values = np.asarray(self.function(x1, x2, *parameters), dtype=float)
        if values.ndim == 0:
            values = np.full(len(x1), float(values))
        return np.broadcast_to(values, len(x1)).copy()


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(y) & np.isfinite(prediction)
    n = int(valid.sum())
    if n < 2:
        return {"samples": len(y), "valid_samples": n, "mse": None,
                "rmse": None, "r2": None}
    error = y[valid] - prediction[valid]
    mse = float(np.mean(error ** 2))
    total = float(np.sum((y[valid] - np.mean(y[valid])) ** 2))
    return {"samples": len(y), "valid_samples": n, "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(1 - np.sum(error ** 2) / total) if total else None}


def fit_formula(formula: Formula, x1: np.ndarray, x2: np.ndarray, y: np.ndarray,
                initializations: int, max_nfev: int, init_range: tuple[float, float],
                rng: np.random.Generator, base_parameters: list[float] | None,
                perturbation: float) -> dict[str, Any]:
    count = len(formula.parameter_names)
    if count == 0:
        return {"parameters": [], "metrics": metrics(y, formula.predict_with([], x1, x2))}

    def residual(parameters: np.ndarray) -> np.ndarray:
        prediction = formula.predict_with(parameters, x1, x2)
        scale = max(1.0, float(np.nanstd(y)))
        return np.nan_to_num(prediction, nan=1e6 * scale,
                             posinf=1e6 * scale, neginf=-1e6 * scale) - y

    if base_parameters is not None and len(base_parameters) == count:
        base = np.asarray(base_parameters, dtype=float)
        starts = [base]
        starts.extend(base + rng.normal(
            0, perturbation * np.maximum(1.0, np.abs(base)), size=count,
        ) for _ in range(max(0, initializations - 1)))
    else:
        starts = [rng.uniform(*init_range, size=count) for _ in range(initializations)]
    best = None
    for start in starts:
        try:
            fitted = least_squares(residual, start, method="lm", max_nfev=max_nfev)
            result_metrics = metrics(y, formula.predict_with(fitted.x, x1, x2))
            score = result_metrics.get("r2")
            if score is not None and (best is None or score > best["metrics"]["r2"]):
                best = {"parameters": fitted.x.tolist(), "metrics": result_metrics}
        except (ArithmeticError, FloatingPointError, TypeError, ValueError, OverflowError):
            continue
    return best or {"parameters": list(formula.parameters),
                    "metrics": {"samples": len(y), "valid_samples": 0,
                                "mse": None, "rmse": None, "r2": None}}


def enforce_minimum(labels: np.ndarray, error1: np.ndarray, error2: np.ndarray,
                    minimum: int) -> np.ndarray:
    result = labels.copy()
    for target, other in ((1, 2), (2, 1)):
        deficit = minimum - int(np.sum(result == target))
        if deficit <= 0:
            continue
        candidates = np.flatnonzero(result == other)
        margin = error1 - error2 if target == 1 else error2 - error1
        result[candidates[np.argsort(margin[candidates])[:deficit]]] = target
    return result


def refine_partition(initial_labels: np.ndarray, x1: np.ndarray, x2: np.ndarray,
                     y: np.ndarray, formula1: Formula, formula2: Formula,
                     iterations: int, minimum: int, initializations: int,
                     first_initializations: int, max_nfev: int,
                     init_range: tuple[float, float], perturbation: float,
                     seed: int) -> tuple[np.ndarray, dict, dict]:
    rng = np.random.default_rng(seed)
    labels = initial_labels.astype(np.int8).copy()
    fit1 = fit2 = None
    for iteration in range(iterations):
        fit1 = fit_formula(
            formula1, x1[labels == 1], x2[labels == 1], y[labels == 1],
            first_initializations if iteration == 0 else initializations,
            max_nfev, init_range, rng,
            None if iteration == 0 else formula1.parameters, perturbation,
        )
        fit2 = fit_formula(
            formula2, x1[labels == 2], x2[labels == 2], y[labels == 2],
            first_initializations if iteration == 0 else initializations,
            max_nfev, init_range, rng,
            None if iteration == 0 else formula2.parameters, perturbation,
        )
        prediction1 = formula1.predict_with(fit1["parameters"], x1, x2)
        prediction2 = formula2.predict_with(fit2["parameters"], x1, x2)
        error1, error2 = np.abs(y - prediction1), np.abs(y - prediction2)
        error1[~np.isfinite(error1)] = np.inf
        error2[~np.isfinite(error2)] = np.inf
        proposed = enforce_minimum(
            np.where(error1 <= error2, 1, 2).astype(np.int8),
            error1, error2, minimum,
        )
        if np.array_equal(proposed, labels):
            break
        labels = proposed
    # Refit to the returned labels so parameters and metrics agree.
    fit1 = fit_formula(formula1, x1[labels == 1], x2[labels == 1], y[labels == 1],
                       initializations, max_nfev, init_range, rng,
                       formula1.parameters, perturbation)
    fit2 = fit_formula(formula2, x1[labels == 2], x2[labels == 2], y[labels == 2],
                       initializations, max_nfev, init_range, rng,
                       formula2.parameters, perturbation)
    return labels, fit1, fit2


def split_classes(rows_by_class: dict[int, list[dict]], seed: int):
    rng = np.random.default_rng(seed)
    halves = [[], []]
    for class_id in (1, 2):
        rows = rows_by_class[class_id]
        indices = rng.permutation(len(rows))
        cut = len(rows) // 2
        halves[0].extend(rows[int(i)] for i in indices[:cut])
        halves[1].extend(rows[int(i)] for i in indices[cut:])
    return halves


def flatten_metrics(row: dict[str, Any], prefix: str, value: dict[str, Any]) -> None:
    for key, item in value.items():
        row[f"{prefix}_{key}"] = item


def run_fine_grained_classification(
    experiment_dir: Path, structure: dict, occurrences: dict[str, dict],
    output_dir: Path, split_seed: int, iterations: int, minimum: int,
    initializations: int | None, first_initializations: int | None,
) -> dict:
    config_dir = experiment_dir / "configs"
    reference_seed = next(iter(sorted(occurrences)))
    config = json.loads((config_dir / f"{reference_seed}_config.json").read_text())
    fitting = config.get("fitting", {})
    initializations = initializations or 2
    first_initializations = first_initializations or 20
    max_nfev = int(fitting.get("max_nfev", 5000))
    init_range = tuple(float(x) for x in fitting.get("initialization_range", [-10, 10]))
    perturbation = 0.1
    paths = dataset_paths(config)
    if not paths:
        return {"status": "no_qualifying_datasets",
                "reason": "latest complete seed config has no usable Block1 class1/class2 data files"}

    metric_rows, fit_rows = [], []
    prediction_records = {
        direction: {freq: [] for freq in paths}
        for direction in ("A_to_B", "B_to_A")
    }
    votes_by_frequency: dict[str, dict[str, dict]] = {}
    split_records = []
    for freq, (class1_path, class2_path) in paths.items():
        rows_by_class = {
            1: load_class_rows(class1_path, 1),
            2: load_class_rows(class2_path, 2),
        }
        if min(map(len, rows_by_class.values())) < 2 * minimum:
            continue
        halves = split_classes(rows_by_class, split_seed + len(split_records) * 101)
        for side, half in zip(("A", "B"), halves):
            split_records.append({
                "frequency": freq, "half": side,
                "row_keys": [row["source_row_key"] for row in half],
            })
        votes_by_frequency[freq] = {
            row["source_row_key"]: {
                "row": row, "labels": {},
            }
            for rows in rows_by_class.values() for row in rows
        }
        x1_by_half = [np.asarray([r["tx_rx_distance"] for r in half]) for half in halves]
        x2_by_half = [np.asarray([r["rx_height"] for r in half]) for half in halves]
        y_by_half = [np.asarray([r["path_loss"] for r in half]) for half in halves]
        labels_by_half = [np.asarray([r["source_class"] for r in half],dtype=np.int8)
                          for half in halves]
        for seed_offset, seed_name in enumerate(sorted(occurrences)):
            print(f"[fine-grained classification] {freq} {seed_name}", flush=True)
            formula_id = occurrences[seed_name]["formula_id"]
            formula_rows = read_csv(experiment_dir / seed_name / "pareto_front.csv")
            selected = next(row for row in formula_rows
                            if row.get("formula_id") == formula_id)
            refit_by_half = []
            for side, half in enumerate(halves):
                formula1 = Formula.from_row(selected, freq)
                formula2 = Formula.from_row(selected, freq)
                labels, fit1, fit2 = refine_partition(
                    labels_by_half[side], x1_by_half[side], x2_by_half[side],
                    y_by_half[side], formula1, formula2, iterations, minimum,
                    initializations, first_initializations, max_nfev,
                    init_range, perturbation,
                    split_seed + seed_offset * 10007 + side * 1009 + len(metric_rows),
                )
                same = int(np.sum(labels == labels_by_half[side]))
                flip = int(np.sum((3 - labels) == labels_by_half[side])) > same
                if flip:
                    labels = 3 - labels
                    fit1, fit2 = fit2, fit1
                refit_by_half.append((labels, fit1, fit2))
                for data_row, label in zip(half, labels):
                    votes_by_frequency[freq][data_row["source_row_key"]]["labels"][seed_name] = int(label)

            # Evaluate each half using formulas fitted on the other half.
            for eval_side, fit_side in ((0, 1), (1, 0)):
                half = halves[eval_side]
                eval_labels = refit_by_half[eval_side][0]
                _, fit1, fit2 = refit_by_half[fit_side]
                formula1 = Formula.from_row(selected, freq)
                formula2 = Formula.from_row(selected, freq)
                prediction1 = formula1.predict_with(
                    fit1["parameters"], x1_by_half[eval_side], x2_by_half[eval_side]
                )
                prediction2 = formula2.predict_with(
                    fit2["parameters"], x1_by_half[eval_side], x2_by_half[eval_side]
                )
                prediction = np.where(eval_labels == 1, prediction1, prediction2)
                direction = "A_to_B" if fit_side == 0 else "B_to_A"
                prediction_records[direction][freq].extend({
                    "source_class": int(data_row["source_class"]),
                    "source_row_index": int(data_row["source_row_index"]),
                    "x1": float(data_row["tx_rx_distance"]),
                    "x2": float(data_row["rx_height"]),
                    "actual": float(data_row["path_loss"]),
                    "prediction": float(predicted),
                } for data_row, predicted in zip(half, prediction))
                accuracy = float(np.mean(eval_labels == labels_by_half[eval_side]))
                row = {
                    "seed": seed_name, "frequency": freq,
                    "fit_half": "A" if fit_side == 0 else "B",
                    "evaluation_half": "A" if eval_side == 0 else "B",
                    "formula_id": formula_id,
                    "readable_expression": structure.get("readable_expression"),
                    "samples": len(half), "source_class_accuracy": accuracy,
                }
                flatten_metrics(row, "merged", metrics(y_by_half[eval_side], prediction))
                for class_id in (1, 2):
                    mask = eval_labels == class_id
                    flatten_metrics(row, f"assigned_class{class_id}",
                                    metrics(y_by_half[eval_side][mask],prediction[mask]))
                metric_rows.append(row)
                fit_rows.append({
                    "seed": seed_name, "frequency": freq,
                    "fit_half": "A" if fit_side == 0 else "B",
                    "formula_id": formula_id,
                    "class1_parameters": fit1["parameters"],
                    "class1_metrics": fit1["metrics"],
                    "class2_parameters": fit2["parameters"],
                    "class2_metrics": fit2["metrics"],
                })

    if not metric_rows:
        return {"status": "no_qualifying_datasets", "reason": "no frequency has enough valid rows"}

    classification_rows = []
    for freq, items in votes_by_frequency.items():
        for record in items.values():
            row = record["row"]
            labels = record["labels"]
            votes1 = sum(value == 1 for value in labels.values())
            votes2 = sum(value == 2 for value in labels.values())
            if votes1 == votes2:
                consensus, tie_break = int(row["source_class"]), "source_class"
            else:
                consensus, tie_break = (1, "majority") if votes1 > votes2 else (2, "majority")
            classification_rows.append({
                "frequency": freq, "source_row_key": row["source_row_key"],
                "source_row_index": row["source_row_index"],
                "file_name": row.get("file_name", ""),
                "tx_rx_distance": row["tx_rx_distance"],
                "rx_height": row["rx_height"], "path_loss": row["path_loss"],
                "source_class": row["source_class"], "class1_votes": votes1,
                "class2_votes": votes2, "vote_count": len(labels),
                "precision_class": consensus, "tie_break": tie_break,
                **{f"{seed}_class": labels.get(seed, "") for seed in sorted(occurrences)},
            })
    write_csv(output_dir / "fine_grained_classification_crossfit_metrics.csv", metric_rows)
    groups = defaultdict(list)
    for row in metric_rows:
        groups[(row["frequency"], row["fit_half"], row["evaluation_half"])].append(row)
    mean_rows = []
    for (freq, fit_half, evaluation_half), rows in sorted(groups.items()):
        summary = {"frequency": freq, "fit_half": fit_half,
                   "evaluation_half": evaluation_half, "seed_count": len(rows)}
        for field in (
            "source_class_accuracy", "merged_r2", "merged_rmse",
            "assigned_class1_r2", "assigned_class1_rmse",
            "assigned_class2_r2", "assigned_class2_rmse",
        ):
            values = [numeric(row.get(field)) for row in rows]
            values = [value for value in values if value is not None]
            summary[f"{field}_mean"] = float(np.mean(values)) if values else None
        mean_rows.append(summary)
    means_path = output_dir / "fine_grained_classification_crossfit_means.csv"
    write_csv(means_path, mean_rows)
    write_csv(output_dir / "fine_grained_classification_fit_parameters.csv", fit_rows)
    write_csv(output_dir / "fine_grained_classification_votes.csv", classification_rows)

    visualization_files = []
    for direction, grouped_by_frequency in prediction_records.items():
        visualization_records = []
        for freq, records in grouped_by_frequency.items():
            grouped = defaultdict(list)
            for record in records:
                key = (record["source_class"], record["source_row_index"])
                grouped[key].append(record)
            averaged = [{
                "x1": float(np.mean([item["x1"] for item in items])),
                "x2": float(np.mean([item["x2"] for item in items])),
                "y": float(np.mean([item["actual"] for item in items])),
                "prediction": float(np.mean([item["prediction"] for item in items])),
            } for _, items in sorted(grouped.items())]
            visualization_records.append({
                "frequency": freq,
                "x1": np.asarray([row["x1"] for row in averaged], dtype=float),
                "x2": np.asarray([row["x2"] for row in averaged], dtype=float),
                "y": np.asarray([row["y"] for row in averaged], dtype=float),
                "prediction": np.asarray(
                    [row["prediction"] for row in averaged], dtype=float
                ),
            })
        stem = ("fine_grained_classification_A_formula_on_B_2x3"
                if direction == "A_to_B" else
                "fine_grained_classification_B_formula_on_A_2x3")
        for suffix in (".eps", ".png"):
            path = output_dir / f"{stem}{suffix}"
            save_fit_visualization(path, visualization_records)
            visualization_files.append(str(path))
    (output_dir / "fine_grained_classification_split_manifest.json").write_text(
        json.dumps({"split_seed": split_seed, "splits": split_records,
                    "source_files": {key: [str(value) for value in values]
                                     for key, values in paths.items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {
        "status": "complete", "experiment": str(experiment_dir),
        "structure": structure.get("readable_expression"),
        "seed_count": len(occurrences), "frequency_count": len(votes_by_frequency),
        "classification_row_count": len(classification_rows),
        "metrics_file": str(output_dir / "fine_grained_classification_crossfit_metrics.csv"),
        "means_file": str(means_path),
        "votes_file": str(output_dir / "fine_grained_classification_votes.csv"),
        "visualization_files": visualization_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--min-class-points", type=int, default=20)
    parser.add_argument("--lm-initializations", type=int)
    parser.add_argument("--first-lm-initializations", type=int, default=20)
    args = parser.parse_args()

    experiment_dir, message = find_latest_complete_experiment(args.results_root.resolve())
    if experiment_dir is None:
        status_path = (args.results_root.resolve() / "outputs/experiments/block1"
                       / "fine_grained_classification_status.json")
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps({
            "status": "no_complete_result", "reason": message,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(message)
        print(f"Saved status: {status_path}")
        return 0

    output_dir = args.output_dir or (
        args.results_root.resolve() / "outputs/experiments/block1/main"
        / experiment_dir.name / CLASSIFICATION_NAME
    )
    structure, occurrences = select_repeated_structure(experiment_dir)
    if structure is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        status = {"status": "no_qualifying_repeated_structure",
                  "experiment": str(experiment_dir),
                  "reason": "no repeated formula structure is available in at least two complete seeds"}
        (output_dir / "fine_grained_classification_status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(status["reason"])
        print(f"Saved status: {output_dir / 'fine_grained_classification_status.json'}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_fine_grained_classification(
        experiment_dir, structure, occurrences, output_dir, args.split_seed,
        args.iterations, args.min_class_points, args.lm_initializations,
        args.first_lm_initializations,
    )
    result.update({"selected_formula_ids": {
        seed: item["formula_id"] for seed, item in occurrences.items()
    }, "experiment": str(experiment_dir)})
    (output_dir / "fine_grained_classification_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
