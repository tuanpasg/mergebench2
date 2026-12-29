"""CPU smoke test: python merging/wudi/test_wudi_snapshots.py (requires PyTorch)."""
import ast
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load
from wudi_snapshots import SnapshotWriter, STEPS


def load_file(filename):
    # These fixtures are tiny. Read bytes so live tensors cannot retain an mmap
    # of a file that TemporaryDirectory is about to unlink (notably on NFS).
    return load(Path(filename).read_bytes())


def check_closed_form(optimize):
    vectors = [torch.tensor([[1., 2., 0.]]), torch.tensor([[0., 3., 1.]])]
    kwargs = dict(self=None, vecs_cpu=vectors, dev=torch.device("cpu"), iter_num=300,
                  lr=1e-5, weight_decay=0., eps=1e-12, warm_start=True)
    # Check stationarity against the two objectives independently of the solver.
    for alpha, ridge in [(0., 0.3), (1., 0.), (1., 0.3)]:
        result, metrics = optimize(**kwargs, alpha=alpha, cfs_ridge=ridge)
        assert not metrics
        x = result.double().requires_grad_()
        loss = 0.
        for v in vectors:
            v = v.double()
            delta = x - v
            term = (delta @ v.T).square().sum()
            if alpha == 0:
                term += ridge * delta.square().sum()
            loss += term / (v.square().sum() + kwargs["eps"])
        loss += alpha * 2 / 3 * (x - sum(vectors)).square().sum()
        grad, = torch.autograd.grad(loss, x)
        torch.testing.assert_close(grad, torch.zeros_like(x), atol=2e-6, rtol=0.)


def main():
    # Extract the actual optimizer without importing model-loading dependencies.
    source = ast.parse(Path(__file__).with_name("merge.py").read_text(encoding="utf-8"))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "MergingMethod")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_optimize_wudi_vector")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "merge.py", "exec"), namespace)
    optimize = namespace[method.name]
    check_closed_form(optimize)
    torch.manual_seed(42)
    vectors = [torch.randn(3, 4).bfloat16() for _ in range(3)]
    kwargs = dict(self=None, vecs_cpu=vectors, dev=torch.device("cpu"), iter_num=300,
                  lr=1e-5, weight_decay=0., eps=1e-12, warm_start=False)
    baseline, _ = optimize(**kwargs)
    for layer_count, expected_layers in (
        (26, [0, 7, 13, 19, 25]),
        (28, [0, 7, 14, 21, 27]),
    ):
        keys = [f"model.layers.{layer}.{module}.weight" for layer in range(layer_count)
                for module in ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")]
        temp_root = (os.environ.get("SLURM_TMPDIR") or "/tmp") if os.name == "posix" else None
        with tempfile.TemporaryDirectory(prefix="wudi-snapshot-test-", dir=temp_root) as temporary:
            writer = SnapshotWriter(Path(temporary)/"snapshots", keys, {})
            assert writer.manifest["layers"] == expected_layers
            assert len(writer.keys) == 20
            key = writer.keys[0]
            exported, _ = optimize(**kwargs, snapshot_callback=writer.callback(key))
            assert torch.equal(baseline, exported), "Export changed optimizer result"
            initial = load_file(str(writer.root/key/"step_0.safetensors"))
            assert torch.equal(initial["delta"], torch.stack(vectors).float().sum(0))
            assert torch.equal(initial["tasks"], torch.stack(vectors).float())
            for step in STEPS:
                saved = load_file(str(writer.root/key/f"step_{step}.safetensors"))["delta"]
                assert saved.dtype == torch.float32
            assert torch.equal(load_file(str(writer.root/key/"step_300.safetensors"))["delta"].bfloat16(), baseline)
            assert writer.callback("model.layers.1.self_attn.q_proj.weight") is None
            try:
                writer.finish()
            except RuntimeError:
                pass
            else:
                raise AssertionError("Incomplete export accepted")
            assert not json.loads((writer.root/"manifest.json").read_text())["complete"]
    print("Snapshot smoke test OK: unchanged optimizer, exact FP32 inputs, correct subset and steps")


if __name__ == "__main__":
    main()
