#!/usr/bin/env python3
"""Check iter_0 against FP32 TA and the BF16 WUDI zero-step pipeline.

Usage: python check_iter0_ta.py /path/to/iter_0
Defaults to the same 20 matrices as E1/E2. No optimization or eigensolvers run.
BF16 mode uses BF16 subtraction, FP32 summation, BF16 delta casting and
BF16 base addition, matching wudi_merge(iter_num=0, warm_start=False, scaling=1).
The direct e_l compares task vectors before base addition; the reconstructed
e_l also includes base-addition/storage rounding. All norms use FP32.
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import torch

from wudi_analysis_common import (
    CheckpointReader, DEFAULT_KEY_REGEX, DEFAULT_MODULES, FAMILY_CHECKPOINTS,
    resolve_checkpoint_reference, resolve_layers,
)


def compare(base, experts, saved, mode):
    dtype = torch.float32 if mode == "float32" else torch.bfloat16
    b = base.to(dtype)
    # Preserve exactly the order used in WUDI: subtraction BEFORE float().
    tasks = [(expert.to(dtype) - b).float() for expert in experts]
    ta = torch.stack(tasks).sum(dim=0).to(dtype)
    reconstructed = b.clone()
    reconstructed.add_(ta, alpha=1.0)
    # Use the original base for both sides of the error definition.
    tau0 = saved.float() - base.float()
    reference = ta.float()
    stored_reference = reconstructed.float() - base.float()

    def error(target):
        norm = torch.linalg.vector_norm(target).item()
        residual = torch.linalg.vector_norm(tau0 - target).item()
        return residual / max(norm, 1e-12), norm, residual

    direct, norm, residual = error(reference)
    stored, stored_norm, stored_residual = error(stored_reference)
    return dict(
        mode=mode, relative_error=direct, ta_norm=norm, residual_norm=residual,
        reconstructed_relative_error=stored,
        reconstructed_ta_norm=stored_norm,
        reconstructed_residual_norm=stored_residual,
        reconstructed_exact_match=torch.equal(saved.float(), reconstructed.float()),
        reconstructed_max_abs_error=(saved.float()-reconstructed.float()).abs().max().item(),
        checkpoint_dtype=str(saved.dtype),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iter0", help="Local checkpoint directory or HF repository ID")
    parser.add_argument("--family", choices=sorted(FAMILY_CHECKPOINTS),
                        help="Override automatic config.json family detection")
    parser.add_argument("--layers", help="Default: five depth-spaced layers, same as E1/E2")
    parser.add_argument("--output-dir", default="iter0_ta_check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    torch.set_grad_enabled(False)
    path = resolve_checkpoint_reference(args.iter0)
    config_path = (path if path.is_dir() else path.parent) / "config.json"
    family = args.family
    if family is None:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        signature = (config.get("model_type"), config.get("hidden_size"),
                     config.get("num_hidden_layers"))
        family = {("gemma2", 2304, 26): "gemma-2-2b",
                  ("llama", 3072, 28): "llama-3.2-3b"}.get(signature)
        if family is None:
            parser.error(f"Cannot identify supported family from {signature}; use --family")
    refs = FAMILY_CHECKPOINTS[family]
    base_path = resolve_checkpoint_reference(refs["base"])
    expert_paths = {name: resolve_checkpoint_reference(refs["experts"][name])
                    for name in ("instruction", "math", "coding")}
    base_reader = CheckpointReader(base_path)
    expert_readers = [CheckpointReader(p) for p in expert_paths.values()]
    saved_reader = CheckpointReader(path)
    modules = set(DEFAULT_MODULES.split(","))
    layers = resolve_layers(args.layers, base_reader, DEFAULT_KEY_REGEX, modules)
    # Require the full selected set rather than silently skipping missing keys.
    import re
    keys = sorted(k for k in base_reader.keys()
                  if re.search(DEFAULT_KEY_REGEX, k)
                  and int(k.split(".")[2]) in layers)
    if len(keys) != len(layers) * len(modules):
        raise ValueError("Base checkpoint does not contain the complete selected subset")
    rows = []
    for index, key in enumerate(keys, 1):
        logging.info("[%d/%d] %s", index, len(keys), key)
        base = base_reader.get_tensor(key)
        experts = [r.get_tensor(key) for r in expert_readers]
        saved = saved_reader.get_tensor(key)
        if any(t.shape != base.shape for t in [*experts, saved]):
            raise ValueError(f"Shape mismatch: {key}")
        for mode in ("float32", "bfloat16"):
            row = {"key": key, **compare(base, experts, saved, mode)}
            if not all(torch.isfinite(torch.tensor(row[k])).item()
                       for k in ("relative_error", "reconstructed_relative_error")):
                raise ValueError(f"Non-finite error: {key}, {mode}")
            rows.append(row)
        del base, experts, saved
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in ("float32", "bfloat16"):
        selected = [r for r in rows if r["mode"] == mode]
        worst = max(selected, key=lambda r: r["relative_error"])
        summary[mode] = {
            "max_relative_error": worst["relative_error"], "worst_key": worst["key"],
            "max_reconstructed_relative_error": max(r["reconstructed_relative_error"] for r in selected),
            "all_reconstructed_weights_match": all(r["reconstructed_exact_match"] for r in selected),
        }
    metadata = dict(family=family, iter0=str(path), base=str(base_path),
                    experts={k: str(v) for k, v in expert_paths.items()},
                    selected_keys=keys, summary=summary,
                    assumptions="scaling=1; warm_start=False; iter_num=0; same expert revisions",
                    bf16_mode="BF16 subtraction -> FP32 sum -> BF16 delta -> BF16 base addition")
    (output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
