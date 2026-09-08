#!/usr/bin/env python3
"""Standalone E1/E2 analysis for WUDI-family curvature and displacement.

This script is diagnostic only.  It does not run or modify model merging and it
does not use downstream task performance.

E1 constructs, for every selected 2-D linear weight,

    H_l = sum_i tau_i,l.T @ tau_i,l / ||tau_i,l||_F^2

in FP32.  Large H_l matrices are never materialized.  Extremal eigenpairs use
the existing matrix-free SciPy/ARPACK operator.  Spectrum-wide quantities use
stochastic Lanczos quadrature (SLQ), whose random starting vectors estimate the
uniform spectral measure of H_l.

Numerical zero is defined as

    lambda <= --zero-rel-tol * lambda_max.

E2 uses two fixed curvature bands separated by the exact per-layer mean
eigenvalue, trace(H_l) / d_in, which is approximately K / d_in.  Eigenvalues
below this threshold are low curvature and the remainder are high curvature.
Band energies are estimated with displacement-weighted SLQ; no individual
bottom eigenvector is interpreted.

Required checkpoint labels are exactly 0, 15, 50, 100, and 300.  Step 0 is
validated against Task Arithmetic initialization, tau_TA = sum_i tau_i.  Use
``--method-label`` to distinguish original WUDI from TA-anchored WUDI outputs.
For E5, ``--skip-e1`` avoids repeating the E1 eigenspectrum calculation while
retaining the same matrix-free H_l operator and E2 spectral-band definition.

Example:
    python wudi_e1_e2_analysis.py \
      --family llama-3.2-3b \
      --checkpoint 0=/merges/adam_iter0 \
      --checkpoint 15=/merges/adam_iter15 \
      --checkpoint 50=/merges/adam_iter50 \
      --checkpoint 100=/merges/adam_iter100 \
      --checkpoint 300=/merges/adam_iter300 \
      --method-label wudi \
      --output-dir wudi_e1_e2_results
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from wudi_spectral_diagnosis import (
    CheckpointReader,
    WudiHessianOperator,
    _eigsh_with_partial,
    key_metadata,
    matrix_from_checkpoint,
    parse_csv_ints,
    parse_csv_strings,
    sanitize_key,
    select_keys,
)


LOGGER = logging.getLogger("wudi_e1_e2")
DEFAULT_LAYER_SAMPLE_COUNT = 5
DEFAULT_MODULES = "q_proj,o_proj,up_proj,down_proj"
REQUIRED_STEPS = (0, 15, 50, 100, 300)
FAMILY_CHECKPOINTS = {
    "llama-3.2-3b": {
        "base": "meta-llama/Llama-3.2-3B",
        "experts": {
            "instruction": "MergeBench/Llama-3.2-3B_instruction",
            "math": "MergeBench/Llama-3.2-3B_math",
            "coding": "MergeBench/Llama-3.2-3B_coding",
        },
    },
    "gemma-2-2b": {
        "base": "google/gemma-2-2b",
        "experts": {
            "instruction": "MergeBench/gemma-2-2b_instruction",
            "math": "MergeBench/gemma-2-2b_math",
            "coding": "MergeBench/gemma-2-2b_coding",
        },
    },
}
HF_MODEL_ALLOW_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "*.bin",
    "*.bin.index.json",
    "config.json",
]
DEFAULT_KEY_REGEX = (
    r"model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|o_proj)|mlp\.(?:up_proj|down_proj))\.weight$"
)


@dataclass
class SlqMeasure:
    """Discrete quadrature approximation to a normalized spectral measure."""

    eigenvalues: np.ndarray
    weights: np.ndarray


def parse_step_reference(value: str) -> Tuple[int, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"Expected STEP=PATH, received {value!r}")
    raw_step, raw_path = value.split("=", 1)
    try:
        step = int(raw_step.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid checkpoint step: {raw_step!r}") from exc
    reference = raw_path.strip()
    if not reference:
        raise argparse.ArgumentTypeError("Checkpoint reference cannot be empty")
    return step, reference


def resolve_checkpoint_reference(reference: str) -> Path:
    """Resolve a local path or materialize a Hugging Face model snapshot."""
    local_path = Path(reference).expanduser()
    if local_path.exists():
        resolved = local_path.resolve()
        LOGGER.info("Using local checkpoint: %s", resolved)
        return resolved

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to resolve --family checkpoints. "
            "Install the dependencies from merging/wudi/requirements.txt."
        ) from exc

    LOGGER.info("Resolving Hugging Face checkpoint: %s", reference)
    try:
        snapshot_path = snapshot_download(
            repo_id=reference,
            allow_patterns=HF_MODEL_ALLOW_PATTERNS,
        )
    except Exception as download_error:
        raise RuntimeError(
            f"Unable to resolve checkpoint reference {reference!r} as either a local "
            "path or a Hugging Face model ID. Check the path/ID, network access, "
            "free disk space, and Hugging Face authentication for gated repositories."
        ) from download_error
    LOGGER.info("Resolved Hugging Face checkpoint: %s -> %s", reference, snapshot_path)
    return Path(snapshot_path)


def resolve_layers(
    requested: Optional[str],
    base_reader: CheckpointReader,
    include_regex: str,
    modules: Optional[set[str]],
) -> set[int]:
    """Resolve explicit layers or sample five depth-spaced layers from the checkpoint."""
    if requested is not None and requested.strip():
        return parse_csv_ints(requested) or set()
    pattern = re.compile(include_regex)
    available = sorted(
        {
            layer
            for key in base_reader.keys()
            if pattern.search(key)
            for layer, module in [key_metadata(key)]
            if layer is not None and (modules is None or module in modules)
        }
    )
    if not available:
        raise ValueError("Cannot infer layers: no base-model keys match the regex/modules")
    sample_count = min(DEFAULT_LAYER_SAMPLE_COUNT, len(available))
    positions = np.ceil(np.linspace(0, len(available) - 1, sample_count)).astype(int)
    selected = {available[int(position)] for position in positions}
    LOGGER.info("Auto-selected depth-spaced layers: %s", sorted(selected))
    return selected


def stable_seed(base_seed: int, key: str, purpose: str) -> int:
    digest = hashlib.sha1(f"{key}:{purpose}".encode("utf-8")).hexdigest()
    return (base_seed + int(digest[:8], 16)) % (2**32)


def build_operator(
    tasks: Sequence[torch.Tensor], weights: Sequence[float]
) -> WudiHessianOperator:
    arrays = [
        task.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        for task in tasks
    ]
    operator = WudiHessianOperator(arrays, weights)
    # The shared operator defaults its scalar weights to float64.  E1/E2 are
    # explicitly FP32 analyses, so keep the matrix-free arithmetic in FP32.
    operator.weights = np.asarray(weights, dtype=np.float32)
    operator.dtype = np.dtype(np.float32)
    return operator


def fp32_energy(matrix: torch.Tensor) -> float:
    matrix32 = matrix.detach().cpu().to(torch.float32)
    return float(torch.sum(matrix32 * matrix32).item())


def lanczos_measure(
    operator: WudiHessianOperator,
    start: np.ndarray,
    lanczos_steps: int,
    breakdown_tol: float = 1e-7,
) -> SlqMeasure:
    """Return the spectral measure induced by ``start`` using full reorthogonalization."""
    vector = np.asarray(start, dtype=np.float32).reshape(-1)
    norm_sq = float(np.dot(vector, vector))
    if norm_sq == 0.0:
        return SlqMeasure(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))

    dimension = vector.size
    steps = min(max(1, lanczos_steps), dimension)
    basis = np.empty((dimension, steps), dtype=np.float32)
    alphas = np.empty(steps, dtype=np.float32)
    betas = np.empty(max(steps - 1, 0), dtype=np.float32)
    q = vector / np.float32(math.sqrt(norm_sq))
    q_prev = np.zeros_like(q)
    beta_prev = 0.0
    actual_steps = steps

    for index in range(steps):
        basis[:, index] = q
        z = operator.matvec(q).astype(np.float32, copy=False)
        if index:
            z -= np.float32(beta_prev) * q_prev
        alpha = float(np.dot(q, z))
        alphas[index] = alpha
        z -= np.float32(alpha) * q

        # Two-pass reorthogonalization keeps repeated/near-zero Ritz values stable.
        active = basis[:, : index + 1]
        for _ in range(2):
            z -= active @ (active.T @ z)

        if index == steps - 1:
            break
        beta = float(np.linalg.norm(z))
        if beta <= breakdown_tol * max(1.0, abs(alpha)):
            actual_steps = index + 1
            break
        betas[index] = beta
        q_prev, q = q, z / np.float32(beta)
        beta_prev = beta

    alphas = alphas[:actual_steps]
    betas = betas[: max(actual_steps - 1, 0)]
    tri = np.diag(alphas)
    if actual_steps > 1:
        tri += np.diag(betas, 1) + np.diag(betas, -1)
    values, vectors = np.linalg.eigh(tri)
    weights = np.float32(norm_sq) * np.square(vectors[0, :].astype(np.float32))
    return SlqMeasure(values.astype(np.float32), weights.astype(np.float32))


def uniform_slq(
    operator: WudiHessianOperator,
    probes: int,
    lanczos_steps: int,
    seed: int,
) -> SlqMeasure:
    """Estimate the eigenvalue-count distribution (weights sum to one)."""
    rng = np.random.default_rng(seed)
    values: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    dimension = operator.in_dim
    for _ in range(probes):
        start = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dimension)
        measure = lanczos_measure(operator, start, lanczos_steps)
        if measure.eigenvalues.size:
            values.append(measure.eigenvalues)
            weights.append(measure.weights / (dimension * probes))
    return SlqMeasure(np.concatenate(values), np.concatenate(weights))


def spectral_moments(measure: SlqMeasure, dimension: int) -> Tuple[float, float]:
    values = np.maximum(measure.eigenvalues, 0.0)
    return (
        dimension * float(np.sum(measure.weights * values)),
        dimension * float(np.sum(measure.weights * values * values)),
    )


def extremal_eigenvalues(
    operator: WudiHessianOperator,
    count: int,
    tol: float,
    maxiter: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dimension = operator.in_dim
    k = min(max(1, count), max(1, dimension - 2))
    scipy_operator = operator.as_scipy()
    top, _ = _eigsh_with_partial(scipy_operator, k, "LA", tol, maxiter)
    bottom, _ = _eigsh_with_partial(scipy_operator, k, "SA", tol, maxiter)
    return np.sort(top)[::-1], np.sort(bottom)


def exact_curvature_energy(
    matrix: torch.Tensor,
    tasks: Sequence[torch.Tensor],
    weights: Sequence[float],
    chunk_rows: int,
) -> float:
    """Compute tr(M H M.T) in FP32 without constructing H or out_dim^2 products."""
    matrix = matrix.detach().cpu().to(torch.float32)
    result = 0.0
    for start in range(0, matrix.shape[0], chunk_rows):
        block = matrix[start : start + chunk_rows]
        for weight, task in zip(weights, tasks):
            projected = block @ task.detach().cpu().to(torch.float32).T
            result += float(weight) * float(torch.sum(projected * projected).item())
            del projected
    return result


def exact_wudi_loss(
    candidate: torch.Tensor,
    tasks: Sequence[torch.Tensor],
    weights: Sequence[float],
    chunk_rows: int,
) -> float:
    candidate = candidate.detach().cpu().to(torch.float32)
    result = 0.0
    for task, weight in zip(tasks, weights):
        task32 = task.detach().cpu().to(torch.float32)
        for start in range(0, candidate.shape[0], chunk_rows):
            disturbing = candidate[start : start + chunk_rows] - task32[start : start + chunk_rows]
            projected = disturbing @ task32.T
            result += float(weight) * float(torch.sum(projected * projected).item())
            del disturbing, projected
    return result


def displacement_band_energy(
    displacement: torch.Tensor,
    operator: WudiHessianOperator,
    mean_eigenvalue: float,
    probes: int,
    lanczos_steps: int,
    seed: int,
    eps: float,
) -> Dict[str, float]:
    """Estimate ||Delta P_band||_F^2 from displacement-weighted SLQ."""
    total = fp32_energy(displacement)
    if total <= eps:
        return {
            "low_energy": 0.0,
            "high_energy": 0.0,
            "low_fraction": 0.0,
            "high_fraction": 0.0,
        }

    delta = displacement.detach().cpu().to(torch.float32)
    rng = np.random.default_rng(seed)
    estimates = np.zeros(2, dtype=np.float32)
    used = 0
    for _ in range(probes):
        signs = torch.from_numpy(
            rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=delta.shape[0])
        )
        start = torch.mv(delta.T, signs).numpy()
        measure = lanczos_measure(operator, start, lanczos_steps)
        if not measure.eigenvalues.size:
            continue
        values = measure.eigenvalues
        weights = measure.weights
        low_mask = values < mean_eigenvalue
        high_mask = ~low_mask
        estimates[0] += float(np.sum(weights[low_mask]))
        estimates[1] += float(np.sum(weights[high_mask]))
        used += 1
    if used == 0 or estimates.sum() <= 0.0:
        raise RuntimeError("Displacement SLQ produced no usable quadrature measure")

    # Hutchinson estimates need not sum exactly to the known Frobenius energy;
    # rescaling preserves the estimated proportions and enforces conservation.
    fractions = estimates / estimates.sum()
    energies = total * fractions
    return {
        "low_energy": float(energies[0]),
        "high_energy": float(energies[1]),
        "low_fraction": float(fractions[0]),
        "high_fraction": float(fractions[1]),
    }


def compact_json(values: Sequence[float]) -> str:
    return json.dumps([float(value) for value in values], separators=(",", ":"))


def summarize_e1(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "lambda_max",
        "lambda_smallest_nonzero_estimate",
        "numerical_rank_estimate",
        "null_fraction_estimate",
        "effective_rank_estimate",
        "effective_rank_ratio",
        "condition_number_estimate",
        "mean_eigenvalue_exact",
        "trace_relative_error",
    ]
    rows: List[Dict[str, object]] = []
    overall: Dict[str, object] = {
        "group_type": "overall",
        "group_value": "all",
        "matrix_count": len(frame),
    }
    for metric in metrics:
        overall[f"{metric}_mean"] = float(frame[metric].mean())
        overall[f"{metric}_median"] = float(frame[metric].median())
    rows.append(overall)
    for group_type, column in (("module", "module"), ("layer", "layer")):
        for group_value, group in frame.groupby(column, dropna=False):
            row: Dict[str, object] = {
                "group_type": group_type,
                "group_value": group_value,
                "matrix_count": len(group),
            }
            for metric in metrics:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_median"] = float(group[metric].median())
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_e2(frame: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for group_type, column in (("module", "module"), ("layer", "layer")):
        for (step, group_value), group in frame.groupby(["step", column], dropna=False):
            total = float(group["total_displacement_energy"].sum())
            curvature = float(group["curvature_energy"].sum())
            low = float(group["low_energy"].sum())
            high = float(group["high_energy"].sum())
            row: Dict[str, object] = {
                "method": str(group["method"].iloc[0]),
                "group_type": group_type,
                "group_value": group_value,
                "step": int(step),
                "matrix_count": len(group),
                "total_displacement_energy": total,
                "total_displacement_norm": math.sqrt(max(total, 0.0)),
                "curvature_energy": curvature,
                "low_energy": low,
                "high_energy": high,
                "low_fraction": low / max(total, 1e-30),
                "high_fraction": high / max(total, 1e-30),
                "rayleigh_quotient": curvature / max(total, 1e-30),
                "wudi_loss": float(group["wudi_loss"].sum()),
                "ta_wudi_loss": float(group["ta_wudi_loss"].sum()),
                "objective_change_from_ta": float(
                    group["objective_change_from_ta"].sum()
                ),
                "per_matrix_displacement_energy_median": float(
                    group["total_displacement_energy"].median()
                ),
                "per_matrix_low_fraction_median": float(group["low_fraction"].median()),
                "per_matrix_rayleigh_median": float(group["rayleigh_quotient"].median()),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_e2_phases(frame: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for group_type, column in (("module", "module"), ("layer", "layer")):
        for (phase, group_value), group in frame.groupby(["phase", column], dropna=False):
            total = float(group["total_displacement_energy"].sum())
            curvature = float(group["curvature_energy"].sum())
            low = float(group["low_energy"].sum())
            high = float(group["high_energy"].sum())
            row: Dict[str, object] = {
                "method": str(group["method"].iloc[0]),
                "group_type": group_type,
                "group_value": group_value,
                "phase": phase,
                "matrix_count": len(group),
                "total_displacement_energy": total,
                "total_displacement_norm": math.sqrt(max(total, 0.0)),
                "curvature_energy": curvature,
                "low_energy": low,
                "high_energy": high,
                "low_fraction": low / max(total, 1e-30),
                "high_fraction": high / max(total, 1e-30),
                "rayleigh_quotient": curvature / max(total, 1e-30),
                "wudi_loss_change": float(group["wudi_loss_change"].sum()),
                "per_matrix_displacement_energy_median": float(
                    group["total_displacement_energy"].median()
                ),
                "per_matrix_low_fraction_median": float(group["low_fraction"].median()),
                "per_matrix_rayleigh_median": float(group["rayleigh_quotient"].median()),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def save_spectrum_plot(path: Path, measure: SlqMeasure, zero_tol: float, title: str) -> None:
    values = np.maximum(measure.eigenvalues, 0.0)
    positive = values[values > max(zero_tol, 0.0)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if positive.size:
        low = max(float(np.min(positive)), 1e-30)
        high = max(float(np.max(positive)), low * (1.0 + 1e-6))
        bins = np.geomspace(low, high, 60)
        ax.hist(values, bins=bins, weights=measure.weights, alpha=0.8)
        ax.set_xscale("log")
    ax.axvline(max(zero_tol, 1e-30), color="black", linestyle="--", label="zero tolerance")
    ax.set_xlabel("Eigenvalue of H_l (log scale)")
    ax.set_ylabel("Estimated eigenvalue-count fraction")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_e1_summary_plots(frame: pd.DataFrame, output_dir: Path) -> None:
    for column, label in (("module", "Module type"), ("layer", "Transformer layer")):
        grouped = frame.groupby(column, dropna=False)[
            ["effective_rank_ratio", "null_fraction_estimate", "condition_number_estimate"]
        ].mean()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        grouped["effective_rank_ratio"].plot(kind="bar", ax=axes[0], title="Effective-rank ratio")
        grouped["null_fraction_estimate"].plot(kind="bar", ax=axes[1], title="Near-zero fraction")
        grouped["condition_number_estimate"].replace([np.inf], np.nan).plot(
            kind="bar", ax=axes[2], title="Non-zero condition estimate"
        )
        for ax in axes:
            ax.set_xlabel(label)
            ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"e1_summary_by_{column}.png", dpi=180)
        plt.close(fig)


def aggregate_step_energy(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step, group in frame.groupby("step"):
        total = float(group["total_displacement_energy"].sum())
        low = float(group["low_energy"].sum())
        high = float(group["high_energy"].sum())
        curvature = float(group["curvature_energy"].sum())
        rows.append(
            {
                "method": str(group["method"].iloc[0]),
                "step": int(step),
                "total_displacement_energy": total,
                "total_displacement_norm": math.sqrt(max(total, 0.0)),
                "wudi_loss": float(group["wudi_loss"].sum()),
                "ta_wudi_loss": float(group["ta_wudi_loss"].sum()),
                "objective_change_from_ta": float(
                    group["objective_change_from_ta"].sum()
                ),
                "low_fraction": low / max(total, 1e-30),
                "high_fraction": high / max(total, 1e-30),
                "rayleigh_quotient": curvature / max(total, 1e-30),
            }
        )
    result = pd.DataFrame(rows).sort_values("step")
    ta_loss = float(result["ta_wudi_loss"].iloc[0])
    result["wudi_loss_relative_to_ta"] = result["wudi_loss"] / max(ta_loss, 1e-30)
    return result


def save_e2_plots(
    step_frame: pd.DataFrame,
    phase_frame: pd.DataFrame,
    output_dir: Path,
    method_label: str,
) -> None:
    aggregate = aggregate_step_energy(step_frame)

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.2), sharex=True)
    axes[0].plot(aggregate["step"], aggregate["wudi_loss_relative_to_ta"], marker="o")
    axes[0].set_ylabel(r"WUDI loss $L(\tau^t)/L(\tau^{TA})$")
    axes[0].set_title(f"{method_label}: objective and displacement from Task Arithmetic")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(aggregate["step"], aggregate["total_displacement_energy"], marker="o")
    axes[1].set_xlabel(f"{method_label} checkpoint step")
    axes[1].set_ylabel(r"Displacement $\sum_l ||\tau^t-\tau^{TA}||_F^2$")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "e2_loss_and_displacement_vs_step.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(aggregate["step"], aggregate["low_fraction"], marker="o", label="Low")
    ax.plot(aggregate["step"], aggregate["high_fraction"], marker="o", label="High")
    ax.set_xlabel(f"{method_label} checkpoint step")
    ax.set_ylabel("Fraction of displacement energy")
    ax.set_title(f"{method_label}: low/high-curvature displacement vs step")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "e2_low_high_fraction_vs_step.png", dpi=180)
    plt.close(fig)

    phase_aggregate = phase_frame.groupby("phase").agg(
        total_displacement_energy=("total_displacement_energy", "sum"),
        curvature_energy=("curvature_energy", "sum"),
        low_energy=("low_energy", "sum"),
    )
    phase_aggregate["low_fraction"] = (
        phase_aggregate["low_energy"]
        / phase_aggregate["total_displacement_energy"].clip(lower=1e-30)
    )
    phase_aggregate["rayleigh_quotient"] = (
        phase_aggregate["curvature_energy"]
        / phase_aggregate["total_displacement_energy"].clip(lower=1e-30)
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    phase_aggregate["total_displacement_energy"].plot(kind="bar", ax=axes[0])
    phase_aggregate["low_fraction"].plot(kind="bar", ax=axes[1])
    phase_aggregate["rayleigh_quotient"].plot(kind="bar", ax=axes[2])
    axes[0].set_title("Total displacement")
    axes[1].set_title("Low-curvature fraction")
    axes[2].set_title("Rayleigh quotient")
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "e2_early_vs_late.png", dpi=180)
    plt.close(fig)


def analyze_layer(
    key: str,
    base_reader: CheckpointReader,
    expert_readers: Mapping[str, CheckpointReader],
    checkpoint_readers: Mapping[int, CheckpointReader],
    args: argparse.Namespace,
) -> Tuple[
    Optional[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
    Optional[SlqMeasure],
]:
    layer, module = key_metadata(key)
    base = base_reader.get_tensor(key).to(torch.float32)
    if base.ndim != 2:
        raise ValueError(f"Expected a 2-D weight, got {tuple(base.shape)} for {key}")

    expert_names = ["instruction", "math", "coding"]
    tasks = [matrix_from_checkpoint(expert_readers[name], base, key) for name in expert_names]
    norms_sq = [fp32_energy(task) for task in tasks]
    if any(norm <= args.eps for norm in norms_sq):
        raise ValueError(f"Near-zero expert task vector for {key}: {norms_sq}")
    weights = [1.0 / (norm + args.eps) for norm in norms_sq]
    operator = build_operator(tasks, weights)

    trace_exact = float(sum(weight * norm for weight, norm in zip(weights, norms_sq)))
    expected_trace = float(len(tasks))
    mean_eigenvalue = trace_exact / base.shape[1]
    e1_row: Optional[Dict[str, object]] = None
    count_measure: Optional[SlqMeasure] = None
    if not args.skip_e1:
        top_values, bottom_values = extremal_eigenvalues(
            operator, args.extremal_k, args.eig_tol, args.eig_maxiter
        )
        lambda_max = max(float(top_values[0]), 0.0)
        zero_tolerance = args.zero_rel_tol * lambda_max
        count_measure = uniform_slq(
            operator,
            probes=args.spectrum_probes,
            lanczos_steps=args.lanczos_steps,
            seed=stable_seed(args.seed, key, "e1-spectrum"),
        )
        count_values = np.maximum(count_measure.eigenvalues, 0.0)
        count_measure = SlqMeasure(count_values, count_measure.weights)
        null_fraction_raw = float(
            np.sum(count_measure.weights[count_values <= zero_tolerance])
        )
        null_fraction_raw /= max(float(np.sum(count_measure.weights)), args.eps)
        null_fraction = min(max(null_fraction_raw, 0.0), 1.0)
        numerical_rank = min(
            max(base.shape[1] * (1.0 - null_fraction), 0.0), float(base.shape[1])
        )
        trace_slq, trace_h_sq = spectral_moments(count_measure, base.shape[1])
        effective_rank_raw = trace_exact * trace_exact / max(trace_h_sq, args.eps)
        effective_rank = min(max(effective_rank_raw, 0.0), float(base.shape[1]))
        nonzero_bottom = bottom_values[bottom_values > zero_tolerance]
        if nonzero_bottom.size:
            smallest_nonzero = float(nonzero_bottom[0])
            smallest_source = "ARPACK_bottom"
        else:
            nonzero_slq = count_values[count_values > zero_tolerance]
            smallest_nonzero = (
                float(np.min(nonzero_slq)) if nonzero_slq.size else float("nan")
            )
            smallest_source = "SLQ_Ritz_estimate" if nonzero_slq.size else "unresolved"
        smallest_nonzero_values = nonzero_bottom
        if not smallest_nonzero_values.size:
            smallest_nonzero_values = np.sort(
                count_values[count_values > zero_tolerance]
            )[: args.extremal_k]
        condition = (
            lambda_max / smallest_nonzero if smallest_nonzero > 0.0 else float("inf")
        )
        trace_relative_error = abs(trace_slq - trace_exact) / max(
            abs(trace_exact), args.eps
        )
        e1_row = {
            "key": key,
            "layer": layer,
            "module": module,
            "out_dim": base.shape[0],
            "in_dim": base.shape[1],
            "expert_count": len(tasks),
            "solver_extremes": "matrix_free_ARPACK_eigsh",
            "solver_global": "stochastic_Lanczos_quadrature",
            "largest_eigenvalues": compact_json(top_values),
            "smallest_eigenvalues": compact_json(bottom_values),
            "smallest_nonzero_eigenvalues_estimate": compact_json(
                smallest_nonzero_values
            ),
            "lambda_max": lambda_max,
            "lambda_smallest_nonzero_estimate": smallest_nonzero,
            "smallest_nonzero_source": smallest_source,
            "zero_relative_tolerance": args.zero_rel_tol,
            "zero_absolute_tolerance": zero_tolerance,
            "numerical_rank_estimate": numerical_rank,
            "numerical_rank_estimate_rounded": int(round(numerical_rank)),
            "null_fraction_estimate": null_fraction,
            "effective_rank_estimate": effective_rank,
            "effective_rank_unclipped_estimate": effective_rank_raw,
            "effective_rank_ratio": effective_rank / base.shape[1],
            "condition_number_estimate": condition,
            "trace_exact": trace_exact,
            "trace_expected_k": expected_trace,
            "trace_minus_k": trace_exact - expected_trace,
            "trace_vs_k_relative_error": abs(trace_exact - expected_trace)
            / expected_trace,
            "trace_slq_estimate": trace_slq,
            "trace_relative_error": trace_relative_error,
            "trace_h_squared_slq_estimate": trace_h_sq,
            "mean_eigenvalue_exact": mean_eigenvalue,
            "mean_eigenvalue_expected_k_over_din": expected_trace / base.shape[1],
            "mean_eigenvalue_vs_k_over_din_relative_error": (
                abs(trace_exact - expected_trace) / expected_trace
            ),
            "spectral_band_rule": "low: lambda < trace(H)/d_in; high: lambda >= trace(H)/d_in",
            "spectral_band_threshold_mean_eigenvalue": mean_eigenvalue,
        }

    ta = torch.stack(tasks, dim=0).sum(dim=0, dtype=torch.float32)
    merged_vectors = {
        step: matrix_from_checkpoint(checkpoint_readers[step], base, key)
        for step in REQUIRED_STEPS
    }
    ta_loss = exact_wudi_loss(ta, tasks, weights, args.matrix_chunk_rows)
    checkpoint_losses = {
        step: exact_wudi_loss(merged, tasks, weights, args.matrix_chunk_rows)
        for step, merged in merged_vectors.items()
    }
    step_rows: List[Dict[str, object]] = []
    for step in REQUIRED_STEPS:
        merged = merged_vectors[step]
        # Temporary E2 mode: displacement from the saved iter_0 checkpoint.
        displacement = merged - merged_vectors[0]
        total = fp32_energy(displacement)
        curvature = exact_curvature_energy(
            displacement, tasks, weights, args.matrix_chunk_rows
        )
        bands = displacement_band_energy(
            displacement,
            operator,
            mean_eigenvalue,
            probes=args.displacement_probes,
            lanczos_steps=args.lanczos_steps,
            seed=stable_seed(args.seed, key, f"e2-step-{step}"),
            eps=args.eps,
        )
        rayleigh = curvature / max(total, args.eps)
        step_rows.append(
            {
                "method": args.method_label,
                "key": key,
                "layer": layer,
                "module": module,
                "step": step,
                "total_displacement_energy": total,
                "total_displacement_norm": math.sqrt(max(total, 0.0)),
                "curvature_energy": curvature,
                "rayleigh_quotient": rayleigh,
                "wudi_loss": checkpoint_losses[step],
                "ta_wudi_loss": ta_loss,
                "objective_change_from_ta": checkpoint_losses[step] - ta_loss,
                "step0_ta_relative_error": (
                    math.sqrt(fp32_energy(merged - ta)) / max(math.sqrt(fp32_energy(ta)), args.eps)
                    if step == 0
                    else float("nan")
                ),
                **bands,
            }
        )

    phase_rows: List[Dict[str, object]] = []
    for phase, start, end in (("early_0_to_15", 0, 15), ("late_15_to_300", 15, 300)):
        displacement = merged_vectors[end] - merged_vectors[start]
        total = fp32_energy(displacement)
        curvature = exact_curvature_energy(
            displacement, tasks, weights, args.matrix_chunk_rows
        )
        bands = displacement_band_energy(
            displacement,
            operator,
            mean_eigenvalue,
            probes=args.displacement_probes,
            lanczos_steps=args.lanczos_steps,
            seed=stable_seed(args.seed, key, f"e2-{phase}"),
            eps=args.eps,
        )
        phase_rows.append(
            {
                "method": args.method_label,
                "key": key,
                "layer": layer,
                "module": module,
                "phase": phase,
                "start_step": start,
                "end_step": end,
                "total_displacement_energy": total,
                "total_displacement_norm": math.sqrt(max(total, 0.0)),
                "curvature_energy": curvature,
                "rayleigh_quotient": curvature / max(total, args.eps),
                "wudi_loss_start": checkpoint_losses[start],
                "wudi_loss_end": checkpoint_losses[end],
                "wudi_loss_change": checkpoint_losses[end] - checkpoint_losses[start],
                **bands,
            }
        )

    del base, ta, merged_vectors
    gc.collect()
    return e1_row, step_rows, phase_rows, count_measure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone WUDI experiments E1 (curvature) and E2 (late displacement)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--family",
        required=True,
        choices=sorted(FAMILY_CHECKPOINTS),
        help="Model family used to resolve the base and three MergeBench experts",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        type=parse_step_reference,
        metavar="STEP=PATH_OR_HF_ID",
        help="Local path or Hugging Face ID; repeat for steps 0,15,50,100,300",
    )
    parser.add_argument("--output-dir", default="wudi_e1_e2_results")
    parser.add_argument(
        "--method-label",
        default="wudi",
        help="Method identifier written to E2 CSVs and plot titles, e.g. wudi or ta_wudi",
    )
    parser.add_argument(
        "--skip-e1",
        action="store_true",
        help="Skip E1 eigenspectrum metrics/plots while retaining the same H_l operator for E2",
    )
    parser.add_argument("--include-regex", default=DEFAULT_KEY_REGEX)
    parser.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices; default auto-selects five depth-spaced layers",
    )
    parser.add_argument("--modules", default=DEFAULT_MODULES)
    parser.add_argument("--max-keys", type=int, default=None)
    parser.add_argument("--extremal-k", type=int, default=12)
    parser.add_argument("--spectrum-probes", type=int, default=24)
    parser.add_argument("--displacement-probes", type=int, default=16)
    parser.add_argument("--lanczos-steps", type=int, default=80)
    parser.add_argument(
        "--zero-rel-tol", type=float, default=1e-6,
        help="Numerical zero threshold relative to lambda_max",
    )
    parser.add_argument("--eig-tol", type=float, default=1e-5)
    parser.add_argument("--eig-maxiter", type=int, default=5000)
    parser.add_argument("--matrix-chunk-rows", type=int, default=128)
    parser.add_argument(
        "--step0-rel-tol", type=float, default=5e-3,
        help="Warn when a step-0 task vector differs from FP32 Task Arithmetic by more than this relative norm",
    )
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-all-spectra", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    checkpoint_steps = [step for step, _ in args.checkpoint]
    if set(checkpoint_steps) != set(REQUIRED_STEPS) or len(checkpoint_steps) != len(REQUIRED_STEPS):
        parser.error("--checkpoint must be supplied exactly once for steps 0,15,50,100,300")
    if args.extremal_k <= 0 or args.spectrum_probes <= 0 or args.displacement_probes <= 0:
        parser.error("Eigenvalue/probe counts must be positive")
    if args.lanczos_steps < 2:
        parser.error("--lanczos-steps must be at least 2")
    if args.zero_rel_tol <= 0.0 or args.matrix_chunk_rows <= 0 or args.step0_rel_tol <= 0.0:
        parser.error("Tolerance values and --matrix-chunk-rows must be positive")
    args.method_label = args.method_label.strip()
    if not args.method_label:
        parser.error("--method-label cannot be empty")
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir).expanduser().resolve()
    spectra_dir = output_dir / "e1_spectra"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_e1:
        spectra_dir.mkdir(parents=True, exist_ok=True)

    family_config = FAMILY_CHECKPOINTS[args.family]
    base_repo_id = str(family_config["base"])
    expert_repo_ids = {
        name: str(repo_id)
        for name, repo_id in dict(family_config["experts"]).items()
    }
    LOGGER.info("Resolving checkpoints for family %s", args.family)
    base_path = resolve_checkpoint_reference(base_repo_id)
    expert_paths = {
        name: resolve_checkpoint_reference(repo_id)
        for name, repo_id in expert_repo_ids.items()
    }
    checkpoint_references = {step: reference for step, reference in args.checkpoint}
    checkpoint_paths = {
        step: resolve_checkpoint_reference(reference)
        for step, reference in checkpoint_references.items()
    }
    base_reader = CheckpointReader(base_path)
    expert_readers = {name: CheckpointReader(path) for name, path in expert_paths.items()}
    checkpoint_readers = {
        step: CheckpointReader(path) for step, path in checkpoint_paths.items()
    }
    all_readers = [*expert_readers.values(), *checkpoint_readers.values()]
    selected_modules = parse_csv_strings(args.modules)
    selected_layers = resolve_layers(
        args.layers, base_reader, args.include_regex, selected_modules
    )
    keys = select_keys(
        base_reader,
        all_readers,
        include_regex=args.include_regex,
        layers=selected_layers,
        modules=selected_modules,
        max_keys=args.max_keys,
    )
    if not keys:
        raise SystemExit("No matching 2-D weight keys were found")
    expected_key_count = len(selected_layers) * len(selected_modules or set())
    if args.max_keys is None and len(keys) != expected_key_count:
        raise SystemExit(
            f"Requested subset should contain exactly {expected_key_count} matrices, "
            f"but selected {len(keys)}. "
            "Check model architecture, key regex, and checkpoint completeness."
        )

    LOGGER.info("Selected %d matrices", len(keys))
    e1_rows: List[Dict[str, object]] = []
    step_rows: List[Dict[str, object]] = []
    phase_rows: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []
    plotted_modules: set[str] = set()
    representative_layer = sorted(selected_layers)[len(selected_layers) // 2]

    for index, key in enumerate(keys, start=1):
        LOGGER.info("[%d/%d] %s", index, len(keys), key)
        try:
            e1_row, key_steps, key_phases, measure = analyze_layer(
                key, base_reader, expert_readers, checkpoint_readers, args
            )
            if e1_row is not None:
                e1_rows.append(e1_row)
            step_rows.extend(key_steps)
            phase_rows.extend(key_phases)

            layer, module = key_metadata(key)
            representative = layer == representative_layer and module not in plotted_modules
            if e1_row is not None and measure is not None and (
                args.plot_all_spectra or representative
            ):
                save_spectrum_plot(
                    spectra_dir / f"{sanitize_key(key)}.png",
                    measure,
                    float(e1_row["zero_absolute_tolerance"]),
                    f"E1 WUDI spectrum: layer {e1_row['layer']} {module}",
                )
                plotted_modules.add(module)

            if e1_rows:
                pd.DataFrame(e1_rows).to_csv(
                    output_dir / "e1_spectrum_per_layer.csv", index=False
                )
            pd.DataFrame(step_rows).to_csv(
                output_dir / "e2_displacement_per_layer_step.csv", index=False
            )
            pd.DataFrame(phase_rows).to_csv(output_dir / "e2_early_vs_late.csv", index=False)
        except Exception as exc:
            LOGGER.exception("Failed to analyze %s", key)
            failures.append({"key": key, "error": repr(exc)})
            if args.fail_fast:
                raise
        gc.collect()

    e1_frame = pd.DataFrame(e1_rows)
    step_frame = pd.DataFrame(step_rows)
    phase_frame = pd.DataFrame(phase_rows)
    pd.DataFrame(failures).to_csv(output_dir / "failed_keys.csv", index=False)
    if step_frame.empty or phase_frame.empty or (not args.skip_e1 and e1_frame.empty):
        LOGGER.error("No complete requested E1/E2 results were produced")
        return 1

    if not args.skip_e1:
        e1_summary = summarize_e1(e1_frame)
        e1_summary.to_csv(output_dir / "e1_summary.csv", index=False)
        save_e1_summary_plots(e1_frame, output_dir)
    summarize_e2(step_frame).to_csv(output_dir / "e2_grouped_summary.csv", index=False)
    summarize_e2_phases(phase_frame).to_csv(
        output_dir / "e2_early_vs_late_grouped_summary.csv", index=False
    )
    aggregate_step_energy(step_frame).to_csv(
        output_dir / "e2_trajectory_summary.csv", index=False
    )
    save_e2_plots(step_frame, phase_frame, output_dir, args.method_label)

    max_step0_error = float(
        step_frame.loc[step_frame["step"] == 0, "step0_ta_relative_error"].max()
    )
    if max_step0_error > args.step0_rel_tol:
        LOGGER.warning(
            "Step-0 checkpoint differs from Task Arithmetic: max relative error %.6g > %.6g",
            max_step0_error,
            args.step0_rel_tol,
        )

    phase_aggregate = phase_frame.groupby(["method", "phase"]).agg(
        total_displacement_energy=("total_displacement_energy", "sum"),
        curvature_energy=("curvature_energy", "sum"),
        low_energy=("low_energy", "sum"),
        high_energy=("high_energy", "sum"),
        wudi_loss_change=("wudi_loss_change", "sum"),
    )
    phase_denominator = phase_aggregate["total_displacement_energy"].clip(lower=1e-30)
    phase_aggregate["rayleigh_quotient"] = (
        phase_aggregate["curvature_energy"] / phase_denominator
    )
    phase_aggregate["low_fraction"] = (
        phase_aggregate["low_energy"] / phase_denominator
    )
    phase_aggregate["high_fraction"] = (
        phase_aggregate["high_energy"] / phase_denominator
    )
    phase_aggregate["total_displacement_norm"] = np.sqrt(
        phase_aggregate["total_displacement_energy"].clip(lower=0.0)
    )
    phase_aggregate.to_csv(output_dir / "e2_early_vs_late_summary.csv")
    early = phase_aggregate.loc[(args.method_label, "early_0_to_15")]
    late = phase_aggregate.loc[(args.method_label, "late_15_to_300")]

    metadata = {
        "analysis_scope": (
            "E2 curvature control of parameter displacement only"
            if args.skip_e1
            else "E1 curvature anisotropy and E2 curvature control of parameter displacement only"
        ),
        "method": args.method_label,
        "e1_skipped": bool(args.skip_e1),
        "downstream_performance_used": False,
        "causal_downstream_claims_allowed": False,
        "precision": "All checkpoint differences, reductions, H_l products, Lanczos recurrences/eigensolves, losses, and energies use FP32 arrays/tensors; exported Python scalars are ordinary numeric values.",
        "family": args.family,
        "displacement_reference": "saved_iter0 (loss reference remains FP32 TA)",
        "base_repo_id": base_repo_id,
        "expert_repo_ids": expert_repo_ids,
        "base": str(base_path),
        "experts": {name: str(path) for name, path in expert_paths.items()},
        "checkpoint_references": {
            str(step): reference for step, reference in checkpoint_references.items()
        },
        "checkpoints": {str(step): str(path) for step, path in checkpoint_paths.items()},
        "selected_layers": sorted(selected_layers),
        "selected_modules": sorted(selected_modules or []),
        "selected_keys": keys,
        "completed_keys": len(step_frame["key"].unique()),
        "completed_e1_keys": len(e1_frame),
        "failed_keys": failures,
        "numerical_zero_definition": "lambda <= zero_rel_tol * lambda_max",
        "spectral_band_definition": {
            "rule": "fixed per-layer threshold at trace(H_l) / d_in",
            "low": "lambda < trace(H_l) / d_in",
            "high": "lambda >= trace(H_l) / d_in",
            "projection_estimator": "displacement-weighted stochastic Lanczos quadrature",
            "degenerate_zero_handling": "aggregate spectral projector only; no individual bottom eigenvector interpretation",
        },
        "estimators": {
            "extremal_eigenvalues": "matrix-free ARPACK eigsh",
            "rank_null_effective_rank": "uniform stochastic Lanczos quadrature",
            "curvature_energy_and_rayleigh": "exact chunked matrix-free FP32 products",
        },
        "step0_validation": {
            "definition": "tau_TA = sum of instruction, math, and coding task vectors",
            "max_relative_error": max_step0_error,
            "warning_tolerance": args.step0_rel_tol,
            "within_tolerance": bool(max_step0_error <= args.step0_rel_tol),
        },
        "hypothesis_summary_descriptive_only": {
            "late_has_lower_rayleigh": bool(late["rayleigh_quotient"] < early["rayleigh_quotient"]),
            "late_has_larger_low_fraction": bool(late["low_fraction"] > early["low_fraction"]),
            "early": early.to_dict(),
            "late": late.to_dict(),
        },
        "arguments": vars(args),
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    for reader in [base_reader, *expert_readers.values(), *checkpoint_readers.values()]:
        reader.clear_cache()
    LOGGER.info("Finished. Results written to %s", output_dir)
    completed_keys = len(step_frame["key"].unique())
    return 0 if completed_keys == len(keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
