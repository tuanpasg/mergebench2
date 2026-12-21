#!/usr/bin/env python3
"""Standalone E1 analysis for WUDI-family curvature.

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

Example:
    python wudi_e1_analysis.py \
      --family llama-3.2-3b \
      --output-dir wudi_e1_results
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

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
    parse_csv_strings,
    sanitize_key,
    select_keys,
)


from wudi_analysis_common import (
    DEFAULT_KEY_REGEX,
    DEFAULT_MODULES,
    FAMILY_CHECKPOINTS,
    SlqMeasure,
    build_operator,
    fp32_energy,
    lanczos_measure,
    resolve_checkpoint_reference,
    resolve_layers,
    stable_seed,
)


LOGGER = logging.getLogger("wudi_e1")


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


def analyze_layer(
    key: str,
    base_reader: CheckpointReader,
    expert_readers: Mapping[str, CheckpointReader],
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], SlqMeasure]:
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
    }

    del base, tasks, operator
    gc.collect()
    return e1_row, count_measure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone WUDI experiment E1 (curvature)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--family",
        required=True,
        choices=sorted(FAMILY_CHECKPOINTS),
        help="Model family used to resolve the base and three MergeBench experts",
    )
    parser.add_argument("--output-dir", default="wudi_e1_results")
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
    parser.add_argument("--lanczos-steps", type=int, default=80)
    parser.add_argument(
        "--zero-rel-tol", type=float, default=1e-6,
        help="Numerical zero threshold relative to lambda_max",
    )
    parser.add_argument("--eig-tol", type=float, default=1e-5)
    parser.add_argument("--eig-maxiter", type=int, default=5000)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-all-spectra", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    if args.extremal_k <= 0 or args.spectrum_probes <= 0:
        parser.error("Eigenvalue/probe counts must be positive")
    if args.lanczos_steps < 2:
        parser.error("--lanczos-steps must be at least 2")
    if args.zero_rel_tol <= 0.0:
        parser.error("--zero-rel-tol must be positive")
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
    base_reader = CheckpointReader(base_path)
    expert_readers = {name: CheckpointReader(path) for name, path in expert_paths.items()}
    all_readers = list(expert_readers.values())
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
    failures: List[Dict[str, str]] = []
    plotted_modules: set[str] = set()
    representative_layer = sorted(selected_layers)[len(selected_layers) // 2]

    for index, key in enumerate(keys, start=1):
        LOGGER.info("[%d/%d] %s", index, len(keys), key)
        try:
            e1_row, measure = analyze_layer(
                key, base_reader, expert_readers, args
            )
            e1_rows.append(e1_row)

            layer, module = key_metadata(key)
            representative = layer == representative_layer and module not in plotted_modules
            if (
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
        except Exception as exc:
            LOGGER.exception("Failed to analyze %s", key)
            failures.append({"key": key, "error": repr(exc)})
            if args.fail_fast:
                raise
        gc.collect()

    e1_frame = pd.DataFrame(e1_rows)
    pd.DataFrame(failures).to_csv(output_dir / "failed_keys.csv", index=False)
    if e1_frame.empty:
        LOGGER.error("No E1 results were produced")
        return 1

    e1_summary = summarize_e1(e1_frame)
    e1_summary.to_csv(output_dir / "e1_summary.csv", index=False)
    save_e1_summary_plots(e1_frame, output_dir)

    metadata = {
        "analysis_scope": "E1 curvature anisotropy only",
        "downstream_performance_used": False,
        "causal_downstream_claims_allowed": False,
        "precision": "All checkpoint differences, reductions, H_l products, Lanczos recurrences/eigensolves, and task-vector energies use FP32 arrays/tensors; exported Python scalars are ordinary numeric values.",
        "family": args.family,
        "base_repo_id": base_repo_id,
        "expert_repo_ids": expert_repo_ids,
        "base": str(base_path),
        "experts": {name: str(path) for name, path in expert_paths.items()},
        "selected_layers": sorted(selected_layers),
        "selected_modules": sorted(selected_modules or []),
        "selected_keys": keys,
        "completed_keys": len(e1_frame),
        "completed_e1_keys": len(e1_frame),
        "failed_keys": failures,
        "numerical_zero_definition": "lambda <= zero_rel_tol * lambda_max",
        "estimators": {
            "extremal_eigenvalues": "matrix-free ARPACK eigsh",
            "rank_null_effective_rank": "uniform stochastic Lanczos quadrature",
        },
        "arguments": vars(args),
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    for reader in [base_reader, *expert_readers.values()]:
        reader.clear_cache()
    LOGGER.info("Finished. Results written to %s", output_dir)
    completed_keys = len(e1_frame)
    return 0 if completed_keys == len(keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
