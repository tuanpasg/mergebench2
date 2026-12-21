#!/usr/bin/env python3
"""Analyze streamed optimizer deltas; no full models or Hub access required."""
import argparse
import gc
import json
import logging
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import numpy as np
from typing import Dict, Sequence
from safetensors.torch import load_file

from wudi_snapshots import STEPS
from wudi_analysis_common import (
    build_operator, fp32_energy, lanczos_measure, WudiHessianOperator,
    stable_seed, key_metadata,
)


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


def metrics(delta, tasks, weights, operator, threshold, args, seed):
    total = fp32_energy(delta)
    curvature = exact_curvature_energy(delta, tasks, weights, args.matrix_chunk_rows)
    bands = displacement_band_energy(
        delta, operator, threshold, probes=args.displacement_probes,
        lanczos_steps=args.lanczos_steps, seed=seed, eps=1e-12)
    result = dict(total_displacement_energy=total, total_displacement_norm=math.sqrt(total),
                  curvature_energy=curvature, **bands)
    result["rayleigh_quotient"] = curvature / total if total > 0 else float("nan")
    if total == 0:
        result.update(low_fraction=float("nan"), high_fraction=float("nan"))
    return result


def aggregate(frame, group):
    columns = ["total_displacement_energy", "curvature_energy", "low_energy", "high_energy"]
    columns += [c for c in ("wudi_loss", "objective", "objective_change_from_ta",
                            "wudi_loss_change") if c in frame]
    result = frame.groupby(group, sort=True)[columns].sum()
    denominator = result.total_displacement_energy.where(result.total_displacement_energy > 0)
    result["total_displacement_norm"] = result.total_displacement_energy.pow(0.5)
    result["low_fraction"] = result.low_energy / denominator
    result["high_fraction"] = result.high_energy / denominator
    result["rayleigh_quotient"] = result.curvature_energy / denominator
    return result.reset_index()


def run(args):
    root = Path(args.snapshots)
    manifest = json.loads((root / "manifest.json").read_text())
    keys = manifest["selected_keys"]
    if (manifest.get("schema_version") != 1 or not manifest.get("complete") or
        manifest["steps"] != list(STEPS) or len(keys) != 20 or len(set(keys)) != 20 or
        set(manifest["completed_keys"]) != set(keys)):
        raise ValueError("Expected a complete export: 20 matrices and steps 0/15/50/100/300")
    for key in keys:
        if Path(key).name != key or "/" in key or "\\" in key:
            raise ValueError("Invalid matrix key in manifest")
        for step in STEPS:
            if not (root / key / f"step_{step}.safetensors").is_file():
                raise FileNotFoundError(f"Missing snapshot: {key}, step {step}")
    alpha = float(manifest["metadata"]["arguments"]["wudi_alpha"])
    step_rows, phase_rows = [], []
    for index, key in enumerate(keys, 1):
        logging.info("[%d/20] %s", index, key)
        initial = load_file(str(root / key / "step_0.safetensors"))
        tasks = list(initial["tasks"].unbind(0))
        weights_tensor = initial["weights"]
        anchor = initial["delta"]
        if (len(tasks) != 3 or weights_tensor.shape != (3,) or anchor.ndim != 2 or
            any(t.shape != anchor.shape for t in tasks)):
            raise ValueError(f"Invalid input shapes: {key}")
        for tensor in [*tasks, weights_tensor, anchor]:
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"Expected finite FP32 tensors: {key}")
        if not (weights_tensor > 0).all():
            raise ValueError(f"Invalid objective weights: {key}")
        ta = torch.stack(tasks).sum(0)
        relative = torch.linalg.vector_norm(anchor-ta) / torch.linalg.vector_norm(ta).clamp_min(1e-12)
        if relative.item() > 1e-6:
            raise ValueError(f"Step 0 differs from optimizer TA: {key}: {relative.item()}")
        weights = weights_tensor.tolist()
        operator = build_operator(tasks, weights)
        threshold = sum(w*fp32_energy(t) for w, t in zip(weights, tasks))/anchor.shape[1]
        ta_loss = exact_wudi_loss(anchor, tasks, weights, args.matrix_chunk_rows)
        layer, module = key_metadata(key)
        common = dict(method=args.method_label, key=key, layer=layer, module=module)
        losses = {}
        early = None
        for step in STEPS:
            candidate = anchor if step == 0 else load_file(str(root/key/f"step_{step}.safetensors"))["delta"]
            if candidate.shape != anchor.shape or candidate.dtype != torch.float32 or not torch.isfinite(candidate).all():
                raise ValueError(f"Invalid candidate: {key}, step {step}")
            displacement = candidate-anchor
            measured = metrics(displacement, tasks, weights, operator, threshold, args,
                               stable_seed(args.seed, key, f"e2-step-{step}"))
            loss = exact_wudi_loss(candidate, tasks, weights, args.matrix_chunk_rows)
            losses[step] = loss
            prox = alpha*len(tasks)/anchor.shape[1]*measured["total_displacement_energy"]
            step_rows.append(dict(**common, step=step, **measured, wudi_loss=loss,
                                  ta_wudi_loss=ta_loss, objective_change_from_ta=loss-ta_loss,
                                  prox_loss=prox, objective=loss+prox,
                                  step0_ta_relative_error=relative.item() if step == 0 else float("nan")))
            if step == 15:
                early = candidate
            if step in (15, 300):
                start = 0 if step == 15 else 15
                phase = "early_0_to_15" if step == 15 else "late_15_to_300"
                movement = candidate - (anchor if step == 15 else early)
                phase_rows.append(dict(**common, phase=phase, start_step=start, end_step=step,
                    **metrics(movement, tasks, weights, operator, threshold, args,
                              stable_seed(args.seed, key, f"e2-{phase}")),
                    wudi_loss_change=loss-losses[start]))
                del movement
            del candidate, displacement
        del initial, tasks, anchor, ta, operator, early
        gc.collect()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    steps, phases = pd.DataFrame(step_rows), pd.DataFrame(phase_rows)
    trajectory = aggregate(steps, "step")
    phase_summary = aggregate(phases, "phase")
    for name, frame in [("e2_displacement_per_layer_step", steps), ("e2_early_vs_late", phases),
                        ("e2_trajectory_summary", trajectory), ("e2_early_vs_late_summary", phase_summary)]:
        frame.to_csv(output / f"{name}.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, column, label in zip(axes, ["wudi_loss", "total_displacement_energy", "rayleigh_quotient"],
                                ["WUDI loss", "Displacement from FP32 step 0", "Rayleigh quotient"]):
        ax.plot(trajectory.step, trajectory[column], marker="o")
        ax.set(xlabel="Adam step", title=label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "e2_fp32_trajectory.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(trajectory.step, trajectory.low_fraction, "o-", label="Low")
    ax.plot(trajectory.step, trajectory.high_fraction, "o-", label="High")
    ax.set(xlabel="Adam step", ylabel="Displacement energy fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "e2_fp32_bands.png", dpi=180)
    plt.close(fig)
    metadata = dict(source_manifest=manifest, arguments=vars(args),
                    displacement_reference="optimizer FP32 step 0 (cold TA)",
                    curvature="sum_i saved_weight_i * task_i.T @ task_i; excludes proximal term",
                    undefined_zero_displacement_ratios="NaN")
    (output / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots")
    parser.add_argument("--output-dir", default="e2_fp32_results")
    parser.add_argument("--method-label", default="wudi")
    parser.add_argument("--displacement-probes", type=int, default=16)
    parser.add_argument("--lanczos-steps", type=int, default=80)
    parser.add_argument("--matrix-chunk-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.displacement_probes < 1 or args.lanczos_steps < 2 or args.matrix_chunk_rows < 1:
        parser.error("Require probes >= 1, Lanczos steps >= 2, chunk rows >= 1")
    logging.basicConfig(level=logging.INFO)
    torch.set_grad_enabled(False)
    run(args)
