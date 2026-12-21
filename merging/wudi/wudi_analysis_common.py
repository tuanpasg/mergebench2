"""Shared checkpoint selection and FP32 numerical helpers for WUDI analyses."""
from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from wudi_spectral_diagnosis import (
    CheckpointReader,
    WudiHessianOperator,
    key_metadata,
    parse_csv_ints,
)

LOGGER = logging.getLogger("wudi_e1")

DEFAULT_LAYER_SAMPLE_COUNT = 5
DEFAULT_MODULES = "q_proj,o_proj,up_proj,down_proj"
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
    # The shared operator defaults its scalar weights to float64.  E1 uses
    # explicitly FP32 analysis, so keep the matrix-free arithmetic in FP32.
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


