#!/usr/bin/env python3
"""Run the Maritime paper-model and ProSEE repeated-structure comparisons."""
from __future__ import annotations
import argparse
import csv
import json
import re
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.special import erfc, i0e
ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_SPLIT_SEED = 1558
ANALYSIS_OUTPUT_DIR = ROOT / "outputs" / "analysis" / "maritime"
DEFAULT_MAT = ROOT / "data" / "raw" / "Maritime" / "plot_data2.mat"
EXPERIMENT_ID = "experiment_006"
EXPERIMENT_DIR = ROOT / "outputs" / "experiments" / "maritime" / "main" / EXPERIMENT_ID
SEGMENT_DIR = EXPERIMENT_DIR / "seed_001" / "independent_segment_fitting"
DEFAULT_SPLIT = ANALYSIS_OUTPUT_DIR / "realdata_mat_labeled_split_seed1558.csv"
OUTPUT_CSV = DEFAULT_SPLIT
C = 299_792_458.0
EARTH_RADIUS = 6_371_000.0
SEGMENT_FILES = {
    "Segment 1 (d ≤ breakpoint)": EXPERIMENT_DIR / "cross_seed_formula_summary" / "main" / "realdata_mat_independent_segment_1_repeated_structures.csv",
    "Segment 2 (d > breakpoint)": EXPERIMENT_DIR / "cross_seed_formula_summary" / "main" / "realdata_mat_independent_segment_2_repeated_structures.csv",
}
ALL_RESULT_FILES = {
    "Segment 1 (d ≤ breakpoint)": EXPERIMENT_DIR / "cross_seed_formula_summary" / "main" / "realdata_mat_independent_segment_1_all_results.csv",
    "Segment 2 (d > breakpoint)": EXPERIMENT_DIR / "cross_seed_formula_summary" / "main" / "realdata_mat_independent_segment_2_all_results.csv",
}


def build_split_csv(output_path: Path = OUTPUT_CSV) -> Path:
    """Create per-segment split rows with the fixed analysis split seed."""
    sys.path.insert(0, str(ROOT / "src"))
    from prosee.symbolic.core import formula_discovery_pipeline as pipeline

    rows = []
    for segment_name in ("segment_1", "segment_2"):
        segment_root = SEGMENT_DIR / segment_name
        config_path = segment_root / "seed_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        data = pipeline.load_configured_data(config["data"])
        split_cfg = dict(config["data"]["split"])
        split_cfg["seed"] = ANALYSIS_SPLIT_SEED
        train, validation, test, _metadata = pipeline._split_train_validation_test_data(
            data,
            int(split_cfg["seed"]),
            float(split_cfg["train_fraction"]),
            float(split_cfg["validation_fraction"]),
            float(split_cfg["test_fraction"]),
        )
        partitions = {
            "train": train,
            "validation": validation,
            "test": test,
        }
        for partition_name, partition in partitions.items():
            X_part, y_part = partition[0], partition[1]
            for distance, path_loss in zip(X_part[:, 0], y_part):
                rows.append({
                    "distance": float(distance),
                    "path_loss": float(path_loss),
                    "split": partition_name,
                    "segment": segment_name,
                })

    rows.sort(key=lambda row: (row["distance"], row["segment"]))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["distance", "path_loss", "split", "segment"]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        segment: {
            split: sum(
                row["segment"] == segment and row["split"] == split
                for row in rows
            )
            for split in ("train", "validation", "test")
        }
        for segment in ("segment_1", "segment_2")
    }
    print(f"Saved ProSEE split (seed={ANALYSIS_SPLIT_SEED}): {output_path}")
    print(f"Per-segment counts: {counts}")
    return output_path

def paper_prediction(distance_km: np.ndarray, n1: float, n2: float,
                     frequency_ghz: float = 5.8, ht: float = 25.0,
                     hr: float = 4.0, gamma: float = -1.0,
                     wind_speed_ms: float = 5.6,
                     shadow_multiplier: float = 1.0,
                     roughness_multiplier: float = 1.0) -> tuple[np.ndarray, float]:
    """Evaluate (14) pointwise, including the paper's MTR factors (6)-(10)."""
    d = np.asarray(distance_km, dtype=float) * 1000.0  # MAT distances are km.
    f = frequency_ghz * 1e9
    wavelength = C / f
    d_break = 4.0 * ht * hr / wavelength

    def mtr(distance_m: np.ndarray | float) -> np.ndarray:
        q = np.asarray(distance_m, dtype=float)
        # Reflection-point distances used by the divergence factor (7).
        d1 = q * ht / (ht + hr)
        d2 = q - d1
        divergence = (1.0 + 2.0 * d1 * d2 /
                      (EARTH_RADIUS * (ht + hr))) ** -0.5
        # The paper's incident angle is the grazing angle relative to the sea
        # surface. Specular reflection gives tan(theta_i)=(ht+hr)/horizontal range.
        theta_i = np.arctan((ht + hr) / q)
        tan_theta = np.tan(theta_i)
        beta0 = 0.003 + 0.00512 * wind_speed_ms
        # Paper notation is sqrt(2) * beta_0 (not sqrt(2 * beta_0)).
        erfc_arg = tan_theta / (np.sqrt(2.0) * beta0)
        lam = 0.5 * (
            np.sqrt((2.0 / np.pi) * beta0 * np.exp(-erfc_arg**2) / tan_theta)
            - erfc(erfc_arg)
        )
        shadow = (1.0 - 0.5 * erfc(erfc_arg)) / (lam + 1.0)
        sigma_s = 0.0051 * wind_speed_ms**2
        roughness_arg = (4.0 * np.pi * sigma_s * np.sin(theta_i))**2 / (2.0 * wavelength**2)
        # exp(-a) I0(a) evaluated stably as the exponentially scaled I0.
        roughness = i0e(roughness_arg)
        # Exact flat-sea geometry via the image method; q is horizontal range.
        delta_d = (np.sqrt(q**2 + (ht + hr)**2)
                   - np.sqrt(q**2 + (ht - hr)**2))
        reflection = 1.0 + divergence * shadow * shadow_multiplier * roughness * roughness_multiplier * gamma * np.exp(
            -1j * 2.0 * np.pi * delta_d / wavelength
        )
        return 10.0 * n1 * np.log10(
            4.0 * np.pi * f * q / (C * np.abs(reflection))
        )

    mtr_at_d = mtr(d)
    mtr_at_break = float(mtr(d_break))
    prediction = np.where(
        d <= d_break,
        mtr_at_d,
        mtr_at_break + 10.0 * n2 * np.log10(d / d_break),
    )
    return prediction, d_break

def save_perturbation_sweep(x: np.ndarray, y: np.ndarray, n1: float, n2: float,
                            plot_path: Path, csv_path: Path, points: int = 101,
                            wind_speed_ms: float = 5.6) -> None:
    """Vary Γ and multipliers on paper-computed S and R; report pooled R²."""
    nominal = {"gamma": -1.0, "shadow_multiplier": 1.0,
               "roughness_multiplier": 1.0}
    # Symmetric relative perturbations around each nominal coefficient. Values
    # beyond physical bounds are retained as mathematical sensitivity probes.
    relative_span = 0.20
    sweeps = {
        name: np.linspace(value * (1.0 - relative_span),
                          value * (1.0 + relative_span), points)
        for name, value in nominal.items()
    }
    scores: dict[str, np.ndarray] = {}
    rows = []
    for name, values in sweeps.items():
        r2_values = []
        for value in values:
            params = dict(nominal)
            params[name] = float(value)
            prediction, _ = paper_prediction(x, n1, n2, wind_speed_ms=wind_speed_ms, **params)
            r2 = metrics(y, prediction)["r2"]
            r2_values.append(r2)
            rows.append((name, float(value), r2))
        scores[name] = np.asarray(r2_values)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(csv_path, np.asarray(rows, dtype=object), delimiter=",", fmt="%s",
               header="parameter,value,pooled_r2", comments="")

    labels = {
        "gamma": r"Reflection coefficient $\Gamma$",
        "shadow_multiplier": "Shadowing factor S multiplier",
        "roughness_multiplier": "Roughness factor R multiplier",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (name, values) in zip(axes, sweeps.items()):
        ax.plot(values, scores[name], color="#1769aa", linewidth=2)
        ax.axvline(nominal[name], color="#d1495b", linestyle="--", linewidth=1.3,
                   label=f"Nominal = {nominal[name]:g}")
        ax.set_xlabel(labels[name])
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
    axes[0].set_ylabel("Pooled $R^2$ (all samples)")
    fig.suptitle("Sensitivity of pooled R² to assumed CI-MTR factors")
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"Saved pooled-R2 perturbation plot: {plot_path}")
    print(f"Saved perturbation sweep data: {csv_path}")

def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    residual = y - pred
    sse = float(np.sum(residual ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "n": int(y.size),
        "r2": 1.0 - sse / sst if sst else float("nan"),
        "rmse_db": float(np.sqrt(np.mean(residual ** 2))),
        "mae_db": float(np.mean(np.abs(residual))),
        "bias_measured_minus_fit_db": float(np.mean(residual)),
        "sse": sse,
    }

def holdout_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    residual = actual - predicted
    sse = float(np.sum(residual**2))
    sst = float(np.sum((actual - np.mean(actual)) ** 2))
    return {
        "n_test": int(actual.size),
        "test_r2": 1.0 - sse / sst if sst > 0 else float("nan"),
        "test_rmse_db": float(np.sqrt(np.mean(residual**2))),
        "test_mae_db": float(np.mean(np.abs(residual))),
    }

def verify_repeated_file(path: Path, segment_label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "readable_expression", "occurrences_json", "mean_test_r2",
        "mean_test_rmse", "mean_validation_r2", "mean_validation_rmse",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    rows = []
    for row_id, row in frame.iterrows():
        occurrences = json.loads(row["occurrences_json"])
        if not occurrences:
            raise ValueError(f"{path.name} row {row_id} has no occurrence records")
        # Match canonicalize_repeated_structures: choose the
        # validation-best occurrence per seed, then average across seeds.
        by_seed: dict[str, list[dict[str, float | str]]] = {}
        for item in occurrences:
            seed = str(item["seed"])
            by_seed.setdefault(seed, []).append({
                "test_r2": float(item["test_mean_r2"]),
                "test_rmse": float(item["test_mean_rmse"]),
                "validation_r2": float(item["validation_mean_r2"]),
                "validation_rmse": float(item["validation_mean_rmse"]),
                "formula_id": str(item.get("formula_id", "")),
            })
        seed_best = [
            min(rows, key=lambda item: (-float(item["validation_r2"]), str(item["formula_id"])))
            for rows in by_seed.values()
        ]
        per_seed_r2 = np.asarray([item["test_r2"] for item in seed_best], dtype=float)
        per_seed_rmse = np.asarray([item["test_rmse"] for item in seed_best], dtype=float)
        per_seed_validation_r2 = np.asarray([item["validation_r2"] for item in seed_best], dtype=float)
        per_seed_validation_rmse = np.asarray([item["validation_rmse"] for item in seed_best], dtype=float)
        computed_r2 = float(np.mean(per_seed_r2))
        computed_rmse = float(np.mean(per_seed_rmse))
        computed_validation_r2 = float(np.mean(per_seed_validation_r2))
        computed_validation_rmse = float(np.mean(per_seed_validation_rmse))
        reported_r2, reported_rmse = float(row["mean_test_r2"]), float(row["mean_test_rmse"])
        if not np.isclose(computed_r2, reported_r2, atol=1e-9, rtol=1e-9):
            raise ValueError(
                f"{path.name} row {row_id}: mean_test_r2={reported_r2} but "
                f"occurrence mean is {computed_r2}"
            )
        if not np.isclose(computed_rmse, reported_rmse, atol=1e-9, rtol=1e-9):
            raise ValueError(
                f"{path.name} row {row_id}: mean_test_rmse={reported_rmse} but "
                f"occurrence mean is {computed_rmse}"
            )
        reported_validation_r2 = float(row["mean_validation_r2"])
        if not np.isclose(computed_validation_r2, reported_validation_r2, atol=1e-9, rtol=1e-9):
            raise ValueError(
                f"{path.name} row {row_id}: mean_validation_r2={reported_validation_r2} but "
                f"occurrence mean is {computed_validation_r2}"
            )
        reported_validation_rmse = float(row["mean_validation_rmse"])
        if not np.isclose(computed_validation_rmse, reported_validation_rmse, atol=1e-9, rtol=1e-9):
            raise ValueError(
                f"{path.name} row {row_id}: mean_validation_rmse={reported_validation_rmse} but "
                f"occurrence mean is {computed_validation_rmse}"
            )
        rows.append({
            "segment": segment_label,
            "formula": str(row["readable_expression"]),
            "canonical_structure": str(row.get("canonical_structure", "")),
            "occurrence_count": int(row.get("occurrence_count", len(occurrences))),
            "seed_count": int(row.get("seed_count", len(occurrences))),
            "test_r2": reported_r2,
            "test_rmse_db": reported_rmse,
            "validation_r2": reported_validation_r2,
            "validation_rmse_db": reported_validation_rmse,
            "test_r2_seed_mean_recomputed": computed_r2,
            "test_rmse_seed_mean_recomputed_db": computed_rmse,
            "metrics_verified_against_seed_aggregates": True,
        })
    return pd.DataFrame(rows, columns=[
        "segment", "formula", "canonical_structure", "occurrence_count", "seed_count",
        "test_r2", "test_rmse_db", "validation_r2", "validation_rmse_db",
        "test_r2_seed_mean_recomputed",
        "test_rmse_seed_mean_recomputed_db",
        "metrics_verified_against_seed_aggregates",
    ])

def read_all_results_file(path: Path, segment_label: str) -> pd.DataFrame:
    """Load every per-seed formula row for the background point cloud."""
    frame = pd.read_csv(path)
    required = {
        "seed", "formula_id", "readable_expression", "test_mean_r2",
        "test_mean_rmse", "validation_mean_r2", "validation_mean_rmse",
        "canonical_structure",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return pd.DataFrame({
        "segment": segment_label,
        "seed": frame["seed"].astype(str),
        "formula_id": frame["formula_id"].astype(str),
        "formula": frame["readable_expression"].astype(str),
        "canonical_structure": frame["canonical_structure"].astype(str),
        "test_r2": pd.to_numeric(frame["test_mean_r2"], errors="coerce"),
        "test_rmse_db": pd.to_numeric(frame["test_mean_rmse"], errors="coerce"),
        "validation_r2": pd.to_numeric(frame["validation_mean_r2"], errors="coerce"),
        "validation_rmse_db": pd.to_numeric(frame["validation_mean_rmse"], errors="coerce"),
    }).dropna(subset=["test_r2", "test_rmse_db", "validation_r2"])

def paper_segment_metrics(mat_path: Path, split_path: Path, frequency_ghz: float,
                          ht_m: float, hr_m: float, original_n1: float,
                          original_n2: float) -> tuple[pd.DataFrame, float, dict[str, float]]:
    mat = loadmat(mat_path)
    for key in ("distance_model", "Proposed_model"):
        if key not in mat:
            raise ValueError(f"{mat_path.name} is missing MAT variable {key!r}")
    curve_d = np.asarray(mat["distance_model"], dtype=float).ravel()
    curve_pl = np.asarray(mat["Proposed_model"], dtype=float).ravel()
    if curve_d.size != curve_pl.size or not np.all(np.diff(curve_d) > 0):
        raise ValueError("MAT model distance grid must be strictly increasing and match Proposed_model")

    samples = pd.read_csv(split_path)
    required = {"distance", "path_loss", "split"}
    if required.difference(samples.columns):
        raise ValueError(f"{split_path.name} must have columns {sorted(required)}")
    samples["distance"] = pd.to_numeric(samples["distance"], errors="coerce")
    samples["path_loss"] = pd.to_numeric(samples["path_loss"], errors="coerce")
    samples = samples.dropna(subset=["distance", "path_loss"])
    split = samples["split"].astype(str).str.strip().str.lower()
    train = samples.loc[split == "train"]
    test = samples.loc[split == "test"]
    validation = samples.loc[split == "validation"]
    if train.empty or test.empty or validation.empty:
        raise ValueError("Split CSV must contain nonempty train, validation, and test rows")
    d_train = train["distance"].to_numpy(dtype=float)
    y_train = train["path_loss"].to_numpy(dtype=float)
    d = test["distance"].to_numpy(dtype=float)
    y = test["path_loss"].to_numpy(dtype=float)
    d_validation = validation["distance"].to_numpy(dtype=float)
    y_validation = validation["path_loss"].to_numpy(dtype=float)
    wavelength = C / (frequency_ghz * 1e9)
    breakpoint = 4 * ht_m * hr_m / wavelength / 1000.0

    def design_matrix(distance_km: np.ndarray) -> np.ndarray:
        if np.any(distance_km < curve_d[0]) or np.any(distance_km > curve_d[-1]):
            raise ValueError("Split distances fall outside the MAT Proposed_model grid")
        proposed = np.interp(distance_km, curve_d, curve_pl)
        first_segment = distance_km <= breakpoint
        second_term = np.zeros_like(distance_km)
        second_term[~first_segment] = 10.0 * np.log10(distance_km[~first_segment] / breakpoint)
        first_term = proposed / original_n1
        # In segment 2, remove the original n2 contribution from Proposed_model
        # before dividing by the original n1 to recover the first multiplier.
        first_term[~first_segment] = (
            proposed[~first_segment] - original_n2 * second_term[~first_segment]
        ) / original_n1
        return np.column_stack((first_term, second_term))

    design = design_matrix(d_train)
    fitted, _, rank, _ = np.linalg.lstsq(design, y_train, rcond=None)
    if rank < 2:
        raise ValueError("Training rows do not identify both n1 and n2 (design matrix rank < 2)")
    n1, n2 = map(float, fitted)
    test_design = design_matrix(d)
    prediction = test_design @ fitted
    validation_prediction = design_matrix(d_validation) @ fitted
    segment_masks = {
        "Segment 1 (d ≤ breakpoint)": d <= breakpoint,
        "Segment 2 (d > breakpoint)": d > breakpoint,
    }
    rows = []
    for segment, mask in segment_masks.items():
        if not np.any(mask):
            raise ValueError(f"No test points found for {segment}")
        validation_mask = d_validation <= breakpoint if segment == "Segment 1 (d ≤ breakpoint)" else d_validation > breakpoint
        if not np.any(validation_mask):
            raise ValueError(f"No validation points found for {segment}")
        validation_scores = holdout_metrics(y_validation[validation_mask], validation_prediction[validation_mask])
        rows.append({
            "segment": segment, "formula": "Dual-slope CI-MTR",
            **holdout_metrics(y[mask], prediction[mask]),
            "validation_r2": validation_scores["test_r2"],
            "validation_rmse_db": validation_scores["test_rmse_db"],
            "n_validation": validation_scores["n_test"],
        })
    rows.append({"segment": "Pooled test set", "formula": "Dual-slope CI-MTR", **holdout_metrics(y, prediction)})
    ratios = {"n1": n1 / original_n1, "n2": n2 / original_n2}
    return pd.DataFrame(rows), breakpoint, {"n1": n1, "n2": n2,
                                            "n1_ratio_to_paper": ratios["n1"],
                                            "n2_ratio_to_paper": ratios["n2"],
                                            "train_n": float(len(y_train)),
                                            "train_sse": float(np.sum((y_train - design @ fitted) ** 2))}

def plot_comparison(formulas: pd.DataFrame, all_results: pd.DataFrame,
                    paper: pd.DataFrame,
                    output: Path, top_n: int,
                    all_results_top_n: int = 10) -> None:
    segments = list(SEGMENT_FILES)
    # Scale all spatial elements down with the lettering (20 pt to 12 pt).
    # This preserves the original composition at the final figure size.
    scale = 0.55
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
        "font.size": 12,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
    })
    fig, axes = plt.subplots(2, 2, figsize=(20 * scale, 13 * scale), constrained_layout=True)
    colors = {segments[0]: "#2878B5", segments[1]: "#E07A27"}
    metric_specs = ["test_r2", "test_rmse_db"]
    for row_index, segment in enumerate(segments):
        segment_formulas = formulas.loc[formulas["segment"] == segment]
        candidates = (
            segment_formulas.nlargest(top_n, "validation_r2")
            if not segment_formulas.empty else segment_formulas
        )
        paper_row = paper.loc[paper["segment"] == segment].iloc[0]
        for col_index, metric_name in enumerate(metric_specs):
            ax = axes[row_index, col_index]
            values = candidates[metric_name].to_numpy(dtype=float)
            labels = [f"F{i + 1}" for i in range(len(candidates))]
            all_segment = all_results.loc[all_results["segment"] == segment].nlargest(
                all_results_top_n, "validation_r2"
            )
            all_values = all_segment[metric_name].to_numpy(dtype=float)
            all_lane = len(candidates)
            baseline_lane = all_lane + 1
            yloc = np.arange(baseline_lane + 1)
            if all_values.size:
                # All individual seed/formula results share a dedicated lane.
                jitter = np.linspace(-0.22, 0.22, all_values.size) if all_values.size > 1 else np.array([0.0])
                ax.scatter(all_values, all_lane + jitter, s=55 * scale**2,
                           color="0.30", alpha=0.65, linewidths=0,
                           label=f"All formulas (top {all_results_top_n} by validation R²)" if row_index == 0 and col_index == 0 else None,
                           zorder=2)
            ax.scatter(values, yloc[:len(candidates)], s=320 * scale**2,
                       color=colors[segment], zorder=3,
                       label="Repeated structures (top by validation R²)" if row_index == 0 and col_index == 0 else None)
            paper_value = float(paper_row[metric_name])
            ax.axvline(paper_value, color="#B22222", linestyle="--",
                       linewidth=1.0 * scale, alpha=0.8, zorder=1)
            ax.scatter([paper_value], [baseline_lane], marker="*", s=920 * scale**2,
                       color="#B22222", edgecolor="white", linewidth=0.9 * scale,
                       label="Dual-slope CI-MTR (train fit)" if row_index == 0 and col_index == 0 else None,
                       zorder=4)
            if candidates.empty:
                ax.text(
                    0.5, 0.5, "No repeated formula structures",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=11, color="#555555",
                )
            ax.set_yticks(yloc, labels + [f"Top {all_results_top_n} all formulas", "CI-MTR fit"])
            ax.invert_yaxis()
            ax.tick_params(axis="both", labelsize=12, pad=8 * scale)
            ax.text(-0.075, 1.025, f"({chr(97 + row_index * 2 + col_index)})",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=12,
                    color="black", clip_on=False)
            ax.set_xlabel("R²" if metric_name.endswith("r2") else "RMSE (dB)", fontsize=12, labelpad=10 * scale)

            def label_offset(value: float, y: float,
                             offset: float) -> tuple[tuple[float, int], str]:
                # Place labels toward the plot center when a marker is near an edge.
                display_x = ax.transData.transform((value, y))[0]
                left_edge, right_edge = ax.get_window_extent().x0, ax.get_window_extent().x1
                near_right = right_edge - display_x < 95 * scale
                near_left = display_x - left_edge < 95 * scale
                if near_right and not near_left:
                    return (-offset, 0), "right"
                return (offset, 0), "left"

            for i, value in enumerate(values):
                offset, alignment = label_offset(float(value), float(i), 18 * scale)
                ax.annotate(f"{value:.3f}" if metric_name.endswith("r2") else f"{value:.2f}",
                            (value, i), xytext=offset, textcoords="offset points",
                            ha=alignment, va="center", fontsize=12)
            paper_offset, paper_alignment = label_offset(paper_value, float(baseline_lane), 22 * scale)
            ax.annotate(f"{paper_value:.3f}" if metric_name.endswith("r2") else f"{paper_value:.2f}",
                        (paper_value, baseline_lane), xytext=paper_offset,
                        textcoords="offset points", ha=paper_alignment, va="center", fontsize=12,
                        color="#8B0000")

    output.parent.mkdir(parents=True, exist_ok=True)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(output, format=output.suffix.lstrip(".") or "eps",
                bbox_inches="tight")
    if output.suffix.lower() == ".eps":
        png_output = output.with_suffix(".png")
        fig.savefig(png_output, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def run_formula14_comparison(args, parser):

    if args.split_csv == DEFAULT_SPLIT and not args.split_csv.is_file():
        build_split_csv(args.split_csv)

    mat = loadmat(args.mat)
    required = ("distance_model", "Proposed_model", "distance_meas",
                "pathloss_meas", "n1_prop", "n2_prop")
    missing = [name for name in required if name not in mat]
    if missing:
        raise ValueError(f"MAT file is missing variables: {missing}")

    distance_km = np.asarray(mat["distance_model"], dtype=float).ravel()
    mat_proposed_db = np.asarray(mat["Proposed_model"], dtype=float).ravel()
    if distance_km.size != mat_proposed_db.size:
        raise ValueError("distance_model and Proposed_model have different lengths")
    valid = np.isfinite(distance_km) & np.isfinite(mat_proposed_db) & (distance_km > 0)
    distance_km, mat_proposed_db = distance_km[valid], mat_proposed_db[valid]
    order = np.argsort(distance_km, kind="mergesort")
    distance_km, mat_proposed_db = distance_km[order], mat_proposed_db[order]

    if args.mat_precision:
        n1, n2 = float(np.asarray(mat["n1_prop"]).item()), float(np.asarray(mat["n2_prop"]).item())
        coefficient_source = "MAT fitted n1_prop/n2_prop"
    else:
        n1, n2 = 2.10, 6.03
        coefficient_source = "paper rounded n1/n2"

    paper_db, breakpoint_m = paper_prediction(
        distance_km, n1, n2, wind_speed_ms=args.wind_speed_ms
    )
    pl_delta = paper_db - mat_proposed_db
    pl_abs_delta = np.abs(pl_delta)
    segment1 = distance_km * 1000.0 <= breakpoint_m
    groups = (("All distances", np.ones(distance_km.size, dtype=bool)),
              ("Segment 1 (d <= breakpoint)", segment1),
              ("Segment 2 (d > breakpoint)", ~segment1))

    print("Comparison target: MAT Proposed_model sampled on distance_model grid")
    print(f"MAT: {args.mat}")
    print(f"Coefficients: {coefficient_source}; n1={n1:.9g}, n2={n2:.9g}")
    print(f"Wind speed: {args.wind_speed_ms:g} m/s; Gamma=-1; random shadowing term=0")
    print(f"Breakpoint: {breakpoint_m:.6f} m ({breakpoint_m / 1000:.6f} km)")
    print(f"Comparison rows: {distance_km.size}")
    for label, mask in groups:
        if not np.any(mask):
            print(f"{label}: no grid points")
            continue
        result = metrics(mat_proposed_db[mask], paper_db[mask])
        print(f"{label}: n={result['n']}, R2={result['r2']:.9g}, "
              f"RMSE={result['rmse_db']:.9g} dB, MAE={result['mae_db']:.9g} dB, "
              f"bias(MAT-paper)={result['bias_measured_minus_fit_db']:.9g} dB")

    # Compare the two coefficient-free terms in the dual-slope equation.
    # The first term is reverse-engineered from Proposed_model exactly as in
    # compare_paper; the second is its explicit logarithmic distance factor.
    original_n1, original_n2 = 2.10, 6.03
    wavelength_m = 299_792_458.0 / (5.8e9)
    breakpoint_km = 4.0 * 25.0 * 4.0 / wavelength_m / 1000.0

    def mat_physical_base(distance: np.ndarray) -> np.ndarray:
        curve = np.interp(distance, distance_km, mat_proposed_db)
        second = distance > breakpoint_km
        slope_term = np.zeros_like(distance)
        slope_term[second] = 10.0 * original_n2 * np.log10(distance[second] / breakpoint_km)
        return (curve - slope_term) / original_n1

    def slope_base(distance: np.ndarray) -> np.ndarray:
        term = np.zeros_like(distance)
        second = distance > breakpoint_km
        term[second] = 10.0 * np.log10(distance[second] / breakpoint_km)
        return term

    paper_term1, _ = paper_prediction(
        distance_km, 1.0, 0.0, wind_speed_ms=args.wind_speed_ms
    )
    mat_term1 = mat_physical_base(distance_km)
    term1_delta = mat_term1 - paper_term1
    term1_abs_delta = np.abs(term1_delta)
    paper_term2 = slope_base(distance_km)
    # compare_paper defines the MAT-side second design term as this explicit
    # log-distance factor; it is not inferred by fitting n2.
    mat_term2 = slope_base(distance_km)
    term2_delta = mat_term2 - paper_term2
    term2_abs_delta = np.abs(term2_delta)
    args.physical_terms_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, constrained_layout=True)
    for row, (title, paper_term, mat_term, abs_delta) in enumerate((
        ("Term multiplied by n1", paper_term1, mat_term1, term1_abs_delta),
        ("Term multiplied by n2", paper_term2, mat_term2, term2_abs_delta),
    )):
        axes[row, 0].plot(distance_km, paper_term, label="Physics-based calculation", linewidth=1.5)
        axes[row, 0].plot(distance_km, mat_term, label="MAT decomposition", linewidth=1.3)
        axes[row, 0].set_ylabel(f"{title} (coefficient-free)")
        axes[row, 0].legend()
        axes[row, 0].grid(alpha=0.25)
        axes[row, 1].plot(distance_km, abs_delta, color="#b23a48", linewidth=1.3)
        axes[row, 1].set_ylabel("Absolute difference")
        axes[row, 1].grid(alpha=0.25)
    for ax in axes.flat:
        ax.axvline(breakpoint_km, color="black", linestyle="--", alpha=0.55)
    axes[1, 0].set_xlabel("Distance (km)")
    axes[1, 1].set_xlabel("Distance (km)")
    axes[0, 1].set_title("Term 1 absolute difference (dB)")
    axes[1, 1].set_title("Term 2 absolute difference (log-distance units)")
    fig.savefig(args.physical_terms_plot, dpi=180)
    plt.close(fig)

    args.pl_comparison_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    ax.plot(distance_km, mat_proposed_db, label="MAT Proposed_model", linewidth=1.5)
    ax.plot(distance_km, paper_db, label="Physics-based calculation (Eq. 14)", linewidth=1.4)
    ax.axvline(breakpoint_m / 1000.0, color="black", linestyle="--", alpha=0.6,
               label=f"Breakpoint ({breakpoint_m / 1000.0:.3f} km)")
    ax.set_xlabel("Distance d (km)", fontsize=21, labelpad=11)
    ax.set_ylabel("Path loss PL (dB)", fontsize=21, labelpad=11)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=17)
    fig.savefig(args.pl_comparison_plot, dpi=180)
    plt.close(fig)

    # Evaluate formula (14) directly at the measurement distances. This is a
    # separate comparison from the model-grid comparison above.
    measured_distance = np.asarray(mat["distance_meas"], dtype=float).ravel()
    measured_pathloss = np.asarray(mat["pathloss_meas"], dtype=float).ravel()
    if measured_distance.size != measured_pathloss.size:
        raise ValueError("distance_meas and pathloss_meas have different lengths")
    measured_valid = (np.isfinite(measured_distance) & np.isfinite(measured_pathloss)
                      & (measured_distance > 0))
    measured_distance = measured_distance[measured_valid]
    measured_pathloss = measured_pathloss[measured_valid]
    measured_order = np.argsort(measured_distance, kind="mergesort")
    measured_distance = measured_distance[measured_order]
    measured_pathloss = measured_pathloss[measured_order]
    measured_prediction, _ = paper_prediction(
        measured_distance, n1, n2, wind_speed_ms=args.wind_speed_ms
    )
    measured_segment1 = measured_distance * 1000.0 <= breakpoint_m
    measured_groups = (("Pooled measured data", np.ones(measured_distance.size, dtype=bool)),
                       ("Measured Segment 1 (d <= breakpoint)", measured_segment1),
                       ("Measured Segment 2 (d > breakpoint)", ~measured_segment1))
    print("\nFormula (14) fit against measured path loss:")
    for label, mask in measured_groups:
        if not np.any(mask):
            print(f"{label}: no samples")
            continue
        result = metrics(measured_pathloss[mask], measured_prediction[mask])
        print(f"{label}: n={result['n']}, R2={result['r2']:.9g}, "
              f"RMSE={result['rmse_db']:.9g} dB, MAE={result['mae_db']:.9g} dB, "
              f"bias(measured-prediction)={result['bias_measured_minus_fit_db']:.9g} dB")

    # Evaluate Equation (14) on the same held-out test rows used by the
    # compare_paper workflow. These measured labels are distinct from the
    # complete distance_meas comparison above.
    split = pd.read_csv(args.split_csv)
    required_split_columns = {"distance", "path_loss", "split"}
    missing_split_columns = required_split_columns.difference(split.columns)
    if missing_split_columns:
        raise ValueError(
            f"{args.split_csv.name} is missing columns: {sorted(missing_split_columns)}"
        )
    split["distance"] = pd.to_numeric(split["distance"], errors="coerce")
    split["path_loss"] = pd.to_numeric(split["path_loss"], errors="coerce")
    test = split.loc[split["split"].astype(str).str.strip().str.lower() == "test"]
    test = test.dropna(subset=["distance", "path_loss"])
    test_distance = test["distance"].to_numpy(dtype=float)
    test_actual = test["path_loss"].to_numpy(dtype=float)
    finite_test = np.isfinite(test_distance) & np.isfinite(test_actual) & (test_distance > 0)
    test_distance, test_actual = test_distance[finite_test], test_actual[finite_test]
    if test_distance.size == 0:
        raise ValueError(f"No valid test rows found in {args.split_csv}")
    test_prediction, test_breakpoint_m = paper_prediction(
        test_distance, n1, n2, wind_speed_ms=args.wind_speed_ms
    )
    test_segment1 = test_distance * 1000.0 <= test_breakpoint_m
    print(f"\nFormula (14) on held-out test split ({args.split_csv}):")
    test_groups = (("Pooled test set", np.ones(test_distance.size, dtype=bool)),
                   ("Test Segment 1 (d <= breakpoint)", test_segment1),
                   ("Test Segment 2 (d > breakpoint)", ~test_segment1))
    for label, mask in test_groups:
        if not np.any(mask):
            print(f"{label}: no samples")
            continue
        result = metrics(test_actual[mask], test_prediction[mask])
        print(f"{label}: n={result['n']}, R2={result['r2']:.9g}, "
              f"RMSE={result['rmse_db']:.9g} dB, MAE={result['mae_db']:.9g} dB, "
              f"bias(measured-prediction)={result['bias_measured_minus_fit_db']:.9g} dB")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "distance_km": distance_km,
        "segment": np.where(segment1, "Segment 1", "Segment 2"),
        "formula14_prediction_db": paper_db,
        "mat_proposed_model_db": mat_proposed_db,
        "residual_mat_minus_formula14_db": mat_proposed_db - paper_db,
        "formula14_minus_proposed_model_db": pl_delta,
        "formula14_n1_term_coefficient_free": paper_term1,
        "mat_reverse_engineered_n1_term_coefficient_free": mat_term1,
        "n1_term_difference_mat_minus_formula14": term1_delta,
        "n1_term_absolute_difference": term1_abs_delta,
        "formula14_n2_term_coefficient_free": paper_term2,
        "mat_decomposed_n2_term_coefficient_free": mat_term2,
        "n2_term_difference_mat_minus_formula14": term2_delta,
        "n2_term_absolute_difference": term2_abs_delta,
        "n1": n1,
        "n2": n2,
        "wind_speed_ms": args.wind_speed_ms,
        "breakpoint_km": breakpoint_m / 1000.0,
    }).to_csv(args.output, index=False)
    print(f"Saved pointwise comparison: {args.output}")

    print("\nFull PL comparison (Equation (14) minus MAT Proposed_model):")
    for label, mask in groups:
        if not np.any(mask):
            continue
        delta = pl_delta[mask]
        print(f"{label}: n={delta.size}, mean difference={np.mean(delta):.9g} dB, "
              f"mean absolute difference={np.mean(np.abs(delta)):.9g} dB, "
              f"max absolute difference={np.max(np.abs(delta)):.9g} dB, "
              f"RMSE={np.sqrt(np.mean(delta**2)):.9g} dB")
    print(f"Saved PL-distance comparison plot: {args.pl_comparison_plot}")

    print("\nCoefficient-free term difference summary (MAT decomposition minus Equation (14)):")
    for term_name, delta, abs_delta, unit in (
        ("Term multiplied by n1", term1_delta, term1_abs_delta, "dB"),
        ("Term multiplied by n2", term2_delta, term2_abs_delta, "log-distance units"),
    ):
        print(f"{term_name}:")
        for label, mask in groups:
            if not np.any(mask):
                continue
            values, absolute = delta[mask], abs_delta[mask]
            print(f"  {label}: mean difference={np.mean(values):.9g} {unit}, "
                  f"mean absolute difference={np.mean(absolute):.9g} {unit}, "
                  f"max absolute difference={np.max(absolute):.9g} {unit}")
    print(f"Saved physical-term comparison plot: {args.physical_terms_plot}")

def run_repeated_structure_comparison(args, parser):
    if args.top_n < 1:
        parser.error("--top-n must be at least 1")
    if args.all_results_top_n < 1:
        parser.error("--all-results-top-n must be at least 1")
    if args.split_csv == DEFAULT_SPLIT and not args.split_csv.is_file():
        build_split_csv(args.split_csv)

    segment_paths = {
        "Segment 1 (d ≤ breakpoint)": args.segment_1_csv,
        "Segment 2 (d > breakpoint)": args.segment_2_csv,
    }
    formula_parts = [verify_repeated_file(path, segment) for segment, path in segment_paths.items()]
    formulas = pd.concat(formula_parts, ignore_index=True)
    all_result_paths = {
        "Segment 1 (d ≤ breakpoint)": args.segment_1_all_csv,
        "Segment 2 (d > breakpoint)": args.segment_2_all_csv,
    }
    all_result_parts = [read_all_results_file(path, segment)
                        for segment, path in all_result_paths.items()]
    all_results = pd.concat(all_result_parts, ignore_index=True)
    paper, breakpoint, fitted = paper_segment_metrics(
        args.mat, args.split_csv, args.frequency_ghz, args.ht_m, args.hr_m,
        args.paper_n1, args.paper_n2
    )
    plot_comparison(formulas, all_results, paper, args.figure, args.top_n, args.all_results_top_n)
    paper_summary = paper.assign(
        fitted_n1=fitted["n1"], fitted_n2=fitted["n2"],
        n1_ratio_to_paper=fitted["n1_ratio_to_paper"],
        n2_ratio_to_paper=fitted["n2_ratio_to_paper"],
        train_n=int(fitted["train_n"]), train_sse=fitted["train_sse"],
        occurrence_count=1, seed_count=1,
        test_r2_seed_mean_recomputed=paper["test_r2"],
        test_rmse_seed_mean_recomputed_db=paper["test_rmse_db"],
        metrics_verified_against_seed_aggregates="not_applicable",
    )
    summary = (
        paper_summary.reset_index(drop=True)
        if formulas.empty
        else pd.concat([formulas, paper_summary], ignore_index=True, sort=False)
    )
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_csv, index=False)

    print(f"Validated seed-level metric means in {len(formulas)} repeated-structure rows.")
    print(f"Loaded {len(all_results)} individual formula results; plotting the top {args.all_results_top_n} per segment by validation R².")
    print(f"Breakpoint: {breakpoint:.6f} km")
    print(f"Training least-squares n1={fitted['n1']:.9g} "
          f"(adjusted/original {args.paper_n1:g} = {fitted['n1_ratio_to_paper']:.9g}), "
          f"n2={fitted['n2']:.9g} "
          f"(adjusted/original {args.paper_n2:g} = {fitted['n2_ratio_to_paper']:.9g})")
    print(f"Training rows: {int(fitted['train_n'])}; training SSE: {fitted['train_sse']:.9g}")
    print("Adjusted paper model on the split test set:")
    print(paper.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nBest repeated formula structures per segment (ranked by mean validation R²):")
    if formulas.empty:
        print("No repeated formula structures are present in the selected experiment files.")
    else:
        for segment in segment_paths:
            print(f"\n{segment}")
            cols = ["validation_r2", "test_r2", "test_rmse_db", "occurrence_count", "formula"]
            print(formulas.loc[formulas["segment"] == segment].nlargest(args.top_n, "validation_r2")[cols]
                  .to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nCSV files report mean metrics over repeated occurrences, not a single pooled prediction.")
    print(f"Saved figure: {args.figure}")
    if args.figure.suffix.lower() == ".eps":
        print(f"Saved figure: {args.figure.with_suffix('.png')}")
    print(f"Saved summary: {args.summary_csv}")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat", type=Path, default=DEFAULT_MAT)
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=ANALYSIS_OUTPUT_DIR / "formula14_vs_proposed_model.csv")
    parser.add_argument("--physical-terms-plot", type=Path, default=ANALYSIS_OUTPUT_DIR / "formula14_physical_terms_comparison.png")
    parser.add_argument("--pl-comparison-plot", type=Path, default=ANALYSIS_OUTPUT_DIR / "formula14_vs_proposed_model_pl.png")
    parser.add_argument("--segment-1-csv", type=Path, default=SEGMENT_FILES["Segment 1 (d ≤ breakpoint)"])
    parser.add_argument("--segment-2-csv", type=Path, default=SEGMENT_FILES["Segment 2 (d > breakpoint)"])
    parser.add_argument("--segment-1-all-csv", type=Path, default=ALL_RESULT_FILES["Segment 1 (d ≤ breakpoint)"])
    parser.add_argument("--segment-2-all-csv", type=Path, default=ALL_RESULT_FILES["Segment 2 (d > breakpoint)"])
    parser.add_argument("--figure", type=Path, default=ANALYSIS_OUTPUT_DIR / "paper_vs_repeated_formulas_test.eps")
    parser.add_argument("--summary-csv", type=Path, default=ANALYSIS_OUTPUT_DIR / "paper_vs_repeated_formulas_test_metrics.csv")
    parser.add_argument("--sensitivity-plot", type=Path, default=ANALYSIS_OUTPUT_DIR / "plot_data2_pooled_r2_sensitivity.png")
    parser.add_argument("--sensitivity-csv", type=Path, default=ANALYSIS_OUTPUT_DIR / "plot_data2_pooled_r2_sensitivity.csv")
    parser.add_argument("--pointwise-csv", type=Path, default=None,
                        help="optional CSV for measured values, paper predictions, and residuals")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--all-results-top-n", type=int, default=10,
                        help="number of per-seed formula results to plot, selected by validation R²")
    parser.add_argument("--sensitivity-points", type=int, default=101)
    parser.add_argument("--frequency-ghz", type=float, default=5.8)
    parser.add_argument("--ht-m", type=float, default=25.0)
    parser.add_argument("--hr-m", type=float, default=4.0)
    parser.add_argument("--paper-n1", type=float, default=2.10)
    parser.add_argument("--paper-n2", type=float, default=6.03)
    parser.add_argument("--wind-speed-ms", type=float, default=5.6)
    parser.add_argument("--mat-precision", action="store_true",
                        help="use n1_prop/n2_prop from the MAT file instead of rounded paper values")
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top-n must be at least 1")
    if args.sensitivity_points < 2:
        parser.error("--sensitivity-points must be at least 2")
    if args.split_csv == DEFAULT_SPLIT and not args.split_csv.is_file():
        build_split_csv(args.split_csv)
    if not args.split_csv.is_file():
        raise FileNotFoundError(args.split_csv)
    for input_path in (args.mat, args.segment_1_csv, args.segment_2_csv):
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
    run_formula14_comparison(args, parser)
    run_repeated_structure_comparison(args, parser)
    data = loadmat(args.mat)
    x = np.asarray(data["distance_meas"], dtype=float).ravel()
    y = np.asarray(data["pathloss_meas"], dtype=float).ravel()
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[valid], y[valid]
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    if args.mat_precision:
        n1, n2 = float(data["n1_prop"].item()), float(data["n2_prop"].item())
    else:
        n1, n2 = args.paper_n1, args.paper_n2
    prediction, breakpoint_m = paper_prediction(
        x, n1, n2, frequency_ghz=args.frequency_ghz,
        ht=args.ht_m, hr=args.hr_m, wind_speed_ms=args.wind_speed_ms,
    )
    split_left = x * 1000.0 <= breakpoint_m
    print("\nPaper-model metrics on measured MAT data:")
    print(f"n1={n1:.9g}, n2={n2:.9g}, breakpoint={breakpoint_m:.6f} m")
    print(f"Pooled: {metrics(y, prediction)}")
    print(f"Segment 1: {metrics(y[split_left], prediction[split_left])}")
    print(f"Segment 2: {metrics(y[~split_left], prediction[~split_left])}")
    save_perturbation_sweep(
        x, y, n1, n2, args.sensitivity_plot, args.sensitivity_csv,
        points=args.sensitivity_points, wind_speed_ms=args.wind_speed_ms,
    )
    if args.pointwise_csv:
        args.pointwise_csv.parent.mkdir(parents=True, exist_ok=True)
        residual = y - prediction
        np.savetxt(
            args.pointwise_csv, np.column_stack((x, y, prediction, residual)),
            delimiter=",",
            header="distance_km,pathloss_measured_db,pathloss_predicted_db,residual_db",
            comments="",
        )
        print(f"Saved pointwise predictions: {args.pointwise_csv}")
    print(f"\nAnalysis outputs are under: {ANALYSIS_OUTPUT_DIR}")

if __name__ == "__main__":
    main()

