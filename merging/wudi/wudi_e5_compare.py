#!/usr/bin/env python3
"""Compare original WUDI and TA-anchored WUDI using matched E2 outputs.

The script does not read model checkpoints or recompute H_l.  It consumes the
per-layer E2 CSV files produced by ``wudi_e1_e2_analysis.py``, verifies an exact
one-to-one match, exports paired deltas/ratios, and creates the core E5 plots.

Example:
    python wudi_e5_compare.py \
      --wudi-dir results/e2_wudi \
      --ta-wudi-dir results/e2_ta_wudi \
      --output-dir results/e5_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LOGGER = logging.getLogger("wudi_e5_compare")
STEP_FILE = "e2_displacement_per_layer_step.csv"
PHASE_FILE = "e2_early_vs_late.csv"
STEP_KEYS = ["key", "layer", "module", "step"]
PHASE_KEYS = ["key", "layer", "module", "phase", "start_step", "end_step"]
STEP_METRICS = [
    "total_displacement_energy",
    "total_displacement_norm",
    "curvature_energy",
    "rayleigh_quotient",
    "wudi_loss",
    "ta_wudi_loss",
    "objective_change_from_ta",
    "low_energy",
    "high_energy",
    "low_fraction",
    "high_fraction",
]
PHASE_METRICS = [
    "total_displacement_energy",
    "total_displacement_norm",
    "curvature_energy",
    "rayleigh_quotient",
    "wudi_loss_start",
    "wudi_loss_end",
    "wudi_loss_change",
    "low_energy",
    "high_energy",
    "low_fraction",
    "high_fraction",
]
METADATA_FILE = "analysis_metadata.json"
MATCHED_ARGUMENTS = [
    "include_regex",
    "layers",
    "modules",
    "displacement_probes",
    "lanczos_steps",
    "matrix_chunk_rows",
    "eps",
    "seed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E5 paired comparison of original WUDI and TA-anchored WUDI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--wudi-dir", required=True, help="Original-WUDI E2 output directory")
    parser.add_argument(
        "--ta-wudi-dir", required=True, help="TA-anchored-WUDI E2 output directory"
    )
    parser.add_argument("--output-dir", default="wudi_e5_results")
    parser.add_argument("--wudi-label", default="Original WUDI")
    parser.add_argument("--ta-wudi-label", default="TA-WUDI")
    parser.add_argument("--eps", type=float, default=1e-30)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.eps <= 0.0:
        parser.error("--eps must be positive")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    return args


def load_csv(directory: Path, filename: str, expected_method: str) -> pd.DataFrame:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required E2 result not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"E2 result is empty: {path}")
    if "method" in frame.columns:
        observed = set(frame["method"].dropna().astype(str))
        if observed and observed != {expected_method}:
            LOGGER.warning(
                "Overriding method labels %s in %s with %s",
                sorted(observed),
                path,
                expected_method,
            )
    frame["method"] = expected_method
    return frame


def load_metadata(directory: Path) -> dict:
    path = directory / METADATA_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Required metadata not found: {path}. E5 must verify that both E2 runs "
            "used the same base, experts, spectral bands, and numerical settings."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid metadata object: {path}")
    return payload


def validate_metadata_compatibility(wudi: dict, ta_wudi: dict) -> None:
    comparisons = {
        "family": (wudi.get("family"), ta_wudi.get("family")),
        "base_repo_id": (wudi.get("base_repo_id"), ta_wudi.get("base_repo_id")),
        "expert_repo_ids": (
            wudi.get("expert_repo_ids"),
            ta_wudi.get("expert_repo_ids"),
        ),
        "base": (wudi.get("base"), ta_wudi.get("base")),
        "experts": (wudi.get("experts"), ta_wudi.get("experts")),
        "selected_layers": (
            wudi.get("selected_layers"),
            ta_wudi.get("selected_layers"),
        ),
        "selected_modules": (
            wudi.get("selected_modules"),
            ta_wudi.get("selected_modules"),
        ),
        "spectral_band_definition": (
            wudi.get("spectral_band_definition"),
            ta_wudi.get("spectral_band_definition"),
        ),
        "precision": (wudi.get("precision"), ta_wudi.get("precision")),
    }
    wudi_args = wudi.get("arguments", {})
    ta_args = ta_wudi.get("arguments", {})
    for argument in MATCHED_ARGUMENTS:
        comparisons[f"arguments.{argument}"] = (
            wudi_args.get(argument),
            ta_args.get(argument),
        )
    mismatches = {
        name: {"wudi": left, "ta_wudi": right}
        for name, (left, right) in comparisons.items()
        if left != right
    }
    if mismatches:
        raise ValueError(
            "E2 metadata mismatch; paired E5 comparison would be invalid:\n"
            + json.dumps(mismatches, indent=2, default=str)
        )


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def paired_frame(
    wudi: pd.DataFrame,
    ta_wudi: pd.DataFrame,
    keys: Sequence[str],
    metrics: Sequence[str],
    source_name: str,
    eps: float,
) -> pd.DataFrame:
    required = [*keys, *metrics]
    require_columns(wudi, required, f"WUDI {source_name}")
    require_columns(ta_wudi, required, f"TA-WUDI {source_name}")
    if wudi.duplicated(list(keys)).any() or ta_wudi.duplicated(list(keys)).any():
        raise ValueError(f"Duplicate pairing keys found in {source_name}")

    left = wudi[required].copy()
    right = ta_wudi[required].copy()
    paired = left.merge(
        right,
        on=list(keys),
        how="outer",
        suffixes=("_wudi", "_ta_wudi"),
        validate="one_to_one",
        indicator=True,
    )
    unmatched = paired.loc[paired["_merge"] != "both", [*keys, "_merge"]]
    if not unmatched.empty:
        preview = unmatched.head(10).to_dict(orient="records")
        raise ValueError(
            f"WUDI and TA-WUDI {source_name} rows are not exactly matched; "
            f"first mismatches: {preview}"
        )
    paired = paired.drop(columns="_merge")

    for metric in metrics:
        wudi_column = f"{metric}_wudi"
        ta_column = f"{metric}_ta_wudi"
        paired[f"{metric}_delta_ta_minus_wudi"] = paired[ta_column] - paired[wudi_column]
        denominator = paired[wudi_column].abs()
        ratio = paired[ta_column] / paired[wudi_column]
        paired[f"{metric}_ratio_ta_to_wudi"] = ratio.where(denominator > eps, np.nan)
    return paired.sort_values(list(keys)).reset_index(drop=True)


def aggregate_steps(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["method", "step"], as_index=False)
        .agg(
            total_displacement_energy=("total_displacement_energy", "sum"),
            curvature_energy=("curvature_energy", "sum"),
            low_energy=("low_energy", "sum"),
            high_energy=("high_energy", "sum"),
            wudi_loss=("wudi_loss", "sum"),
            ta_wudi_loss=("ta_wudi_loss", "sum"),
        )
        .sort_values(["method", "step"])
    )
    denominator = grouped["total_displacement_energy"].clip(lower=1e-30)
    grouped["total_displacement_norm"] = np.sqrt(
        grouped["total_displacement_energy"].clip(lower=0.0)
    )
    grouped["low_fraction"] = grouped["low_energy"] / denominator
    grouped["high_fraction"] = grouped["high_energy"] / denominator
    grouped["rayleigh_quotient"] = grouped["curvature_energy"] / denominator
    grouped["wudi_loss_relative_to_ta"] = (
        grouped["wudi_loss"] / grouped["ta_wudi_loss"].clip(lower=1e-30)
    )
    return grouped


def aggregate_phases(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["method", "phase"], as_index=False)
        .agg(
            total_displacement_energy=("total_displacement_energy", "sum"),
            curvature_energy=("curvature_energy", "sum"),
            low_energy=("low_energy", "sum"),
            high_energy=("high_energy", "sum"),
            wudi_loss_change=("wudi_loss_change", "sum"),
        )
        .sort_values(["method", "phase"])
    )
    denominator = grouped["total_displacement_energy"].clip(lower=1e-30)
    grouped["total_displacement_norm"] = np.sqrt(
        grouped["total_displacement_energy"].clip(lower=0.0)
    )
    grouped["low_fraction"] = grouped["low_energy"] / denominator
    grouped["high_fraction"] = grouped["high_energy"] / denominator
    grouped["rayleigh_quotient"] = grouped["curvature_energy"] / denominator
    return grouped


def plot_trajectories(
    summary: pd.DataFrame,
    output_path: Path,
    labels: dict[str, str],
    dpi: int,
) -> None:
    panels = [
        ("total_displacement_norm", r"$||\tau^t-\tau^{TA}||_F$", "Distance from TA"),
        ("low_fraction", "Low-curvature fraction", "Low-curvature displacement"),
        ("rayleigh_quotient", "Rayleigh quotient", "Effective curvature"),
        ("wudi_loss_relative_to_ta", r"$L(\tau^t)/L(\tau^{TA})$", "Original WUDI objective"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for method, group in summary.groupby("method"):
        group = group.sort_values("step")
        for ax, (metric, ylabel, title) in zip(axes.flat, panels):
            ax.plot(group["step"], group[metric], marker="o", label=labels[method])
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
    for ax in axes[-1, :]:
        ax.set_xlabel("Optimization step")
    axes[0, 0].legend()
    fig.suptitle("E5: original WUDI vs TA-WUDI trajectories")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_phase_comparison(
    summary: pd.DataFrame,
    output_path: Path,
    labels: dict[str, str],
    dpi: int,
) -> None:
    panels = [
        ("total_displacement_energy", "Total update energy"),
        ("low_energy", "Low-curvature update energy"),
        ("low_fraction", "Low-curvature fraction"),
        ("rayleigh_quotient", "Rayleigh quotient"),
    ]
    phases = list(dict.fromkeys(summary["phase"].tolist()))
    methods = [method for method in labels if method in set(summary["method"])]
    x = np.arange(len(phases), dtype=float)
    width = 0.36
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    for method_index, method in enumerate(methods):
        method_frame = summary.loc[summary["method"] == method].set_index("phase")
        positions = x + (method_index - (len(methods) - 1) / 2.0) * width
        for ax, (metric, title) in zip(axes, panels):
            values = [float(method_frame.loc[phase, metric]) for phase in phases]
            ax.bar(positions, values, width=width, label=labels[method])
            ax.set_title(title)
            ax.set_xticks(x, phases, rotation=15)
            ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("E5: early and late displacement")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_late_heatmap(paired_phases: pd.DataFrame, output_path: Path, dpi: int, eps: float) -> None:
    late = paired_phases.loc[paired_phases["phase"] == "late_15_to_300"].copy()
    if late.empty:
        raise ValueError("Missing phase late_15_to_300 required for the E5 heatmap")
    late["log10_low_energy_ratio"] = np.log10(
        (late["low_energy_ta_wudi"].clip(lower=0.0) + eps)
        / (late["low_energy_wudi"].clip(lower=0.0) + eps)
    )
    heatmap = late.pivot_table(
        index="layer", columns="module", values="log10_low_energy_ratio", aggfunc="mean"
    ).sort_index()
    values = heatmap.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    limit = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 1e-6)
    fig, ax = plt.subplots(figsize=(max(7.0, 1.4 * len(heatmap.columns)), 5.5))
    image = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(heatmap.columns)), heatmap.columns)
    ax.set_yticks(np.arange(len(heatmap.index)), heatmap.index)
    ax.set_xlabel("Module")
    ax.set_ylabel("Transformer layer")
    ax.set_title(r"Late low-curvature suppression: $\log_{10}(E_{TA-WUDI}/E_{WUDI})$")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if np.isfinite(values[row, column]):
                ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Negative means TA-WUDI suppresses late drift")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def aggregate_ratio(
    frame: pd.DataFrame, metric: str, phase: str | None, eps: float
) -> float:
    selected = frame if phase is None else frame.loc[frame["phase"] == phase]
    numerator = float(selected[f"{metric}_ta_wudi"].sum())
    denominator = float(selected[f"{metric}_wudi"].sum())
    return numerator / denominator if abs(denominator) > eps else math.nan


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    wudi_dir = Path(args.wudi_dir).expanduser().resolve()
    ta_wudi_dir = Path(args.ta_wudi_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    wudi_metadata = load_metadata(wudi_dir)
    ta_wudi_metadata = load_metadata(ta_wudi_dir)
    validate_metadata_compatibility(wudi_metadata, ta_wudi_metadata)

    wudi_steps = load_csv(wudi_dir, STEP_FILE, "wudi")
    ta_steps = load_csv(ta_wudi_dir, STEP_FILE, "ta_wudi")
    wudi_phases = load_csv(wudi_dir, PHASE_FILE, "wudi")
    ta_phases = load_csv(ta_wudi_dir, PHASE_FILE, "ta_wudi")

    paired_steps = paired_frame(
        wudi_steps, ta_steps, STEP_KEYS, STEP_METRICS, STEP_FILE, args.eps
    )
    paired_phases = paired_frame(
        wudi_phases, ta_phases, PHASE_KEYS, PHASE_METRICS, PHASE_FILE, args.eps
    )
    paired_steps.to_csv(output_dir / "e5_paired_per_layer_step.csv", index=False)
    paired_phases.to_csv(output_dir / "e5_paired_early_vs_late.csv", index=False)

    all_steps = pd.concat([wudi_steps, ta_steps], ignore_index=True)
    all_phases = pd.concat([wudi_phases, ta_phases], ignore_index=True)
    trajectory_summary = aggregate_steps(all_steps)
    phase_summary = aggregate_phases(all_phases)
    trajectory_summary.to_csv(output_dir / "e5_trajectory_summary.csv", index=False)
    phase_summary.to_csv(output_dir / "e5_early_vs_late_summary.csv", index=False)

    labels = {"wudi": args.wudi_label, "ta_wudi": args.ta_wudi_label}
    plot_trajectories(
        trajectory_summary, output_dir / "e5_trajectory_comparison.png", labels, args.dpi
    )
    plot_phase_comparison(
        phase_summary, output_dir / "e5_early_vs_late_comparison.png", labels, args.dpi
    )
    plot_late_heatmap(
        paired_phases,
        output_dir / "e5_late_low_energy_ratio_heatmap.png",
        args.dpi,
        args.eps,
    )

    late_low_ratio = aggregate_ratio(
        paired_phases, "low_energy", "late_15_to_300", args.eps
    )
    late_total_ratio = aggregate_ratio(
        paired_phases, "total_displacement_energy", "late_15_to_300", args.eps
    )
    summary = {
        "analysis": "E5 paired mechanism comparison only; no downstream scores are used",
        "wudi_directory": str(wudi_dir),
        "ta_wudi_directory": str(ta_wudi_dir),
        "matched_step_rows": len(paired_steps),
        "matched_phase_rows": len(paired_phases),
        "late_low_energy_ratio_ta_to_wudi": late_low_ratio,
        "late_total_energy_ratio_ta_to_wudi": late_total_ratio,
        "late_low_energy_suppressed": bool(late_low_ratio < 1.0),
        "interpretation_boundary": (
            "A ratio below one supports reduced late low-curvature drift; it does not "
            "by itself establish improved downstream performance."
        ),
        "arguments": vars(args),
    }
    (output_dir / "e5_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    LOGGER.info("Finished E5 comparison. Results written to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
