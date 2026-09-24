"""Streaming FP32 export for the fixed E2 subset (20 matrices, five steps)."""
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

STEPS = (0, 15, 50, 100, 300)
PATTERN = re.compile(r"model\.layers\.(\d+)\.(?:self_attn\.(?:q_proj|o_proj)|mlp\.(?:up_proj|down_proj))\.weight$")


class SnapshotWriter:
    def __init__(self, directory, parameters, metadata):
        matched = {k: int(m.group(1)) for k in parameters if (m := PATTERN.fullmatch(k))}
        layers = sorted(set(matched.values()))
        if len(layers) < 5:
            raise ValueError("Snapshot export requires at least five layers")
        selected = {layers[math.ceil(i * (len(layers)-1)/4)] for i in range(5)}
        self.keys = sorted(k for k, layer in matched.items() if layer in selected)
        if len(self.keys) != 20:
            raise ValueError("Snapshot export requires exactly 20 selected matrices")
        self.root = Path(directory)
        # A fresh directory prevents mixing trajectories or using stale files.
        self.root.mkdir(parents=True, exist_ok=False)
        self.manifest = dict(schema_version=1, complete=False, steps=list(STEPS),
                             selected_keys=self.keys, layers=sorted(selected),
                             metadata=metadata, completed_keys=[])
        self._manifest()

    def _manifest(self):
        temp = self.root / "manifest.json.tmp"
        temp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        temp.replace(self.root / "manifest.json")

    def callback(self, key):
        if key not in self.keys:
            return None
        directory = self.root / key
        directory.mkdir()

        def capture(step, candidate, tasks, weights):
            if step not in STEPS:
                return
            tensors = {"delta": candidate.detach().float().cpu().contiguous().clone()}
            if step == 0:
                # Store actual optimizer inputs and reciprocal norm coefficients.
                tensors["tasks"] = tasks.detach().float().cpu().contiguous().clone()
                tensors["weights"] = weights.detach().float().cpu().contiguous().clone()
            target = directory / f"step_{step}.safetensors"
            temp = target.with_suffix(".tmp")
            save_file(tensors, str(temp))
            temp.replace(target)
            if step == 300:
                self.manifest["completed_keys"].append(key)
                self._manifest()
        return capture

    def finish(self):
        if set(self.manifest["completed_keys"]) != set(self.keys):
            raise RuntimeError("Incomplete FP32 trajectory export")
        self.manifest["complete"] = True
        self._manifest()
