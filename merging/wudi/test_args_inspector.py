"""Dependency-free regression tests: python merging/wudi/test_args_inspector.py."""
import ast
import inspect
from functools import wraps
from pathlib import Path
import unittest


# Exercise the real decorator without importing model-loading dependencies.
source = ast.parse(Path(__file__).with_name("utils.py").read_text(encoding="utf-8"))
decorator = next(n for n in source.body if isinstance(n, ast.FunctionDef)
                 and n.name == "args_inspector")
namespace = {"inspect": inspect, "wraps": wraps}
exec(compile(ast.Module(body=[decorator], type_ignores=[]), "utils.py", "exec"), namespace)
args_inspector = namespace["args_inspector"]


class MergeStub:
    @args_inspector
    def merge(self, base_model, scaling=1.0, snapshot_writer=None):
        return base_model, scaling, snapshot_writer


class ArgsInspectorTests(unittest.TestCase):
    def test_snapshot_disabled_uses_default(self):
        self.assertEqual(MergeStub().merge(base_model="base"), ("base", 1.0, None))

    def test_snapshot_enabled_preserves_writer(self):
        writer = object()
        self.assertEqual(MergeStub().merge(base_model="base", scaling=0.5,
                                         snapshot_writer=writer), ("base", 0.5, writer))

    def test_unrelated_options_remain_filtered(self):
        self.assertEqual(MergeStub().merge(base_model="base", unused=True),
                         ("base", 1.0, None))

    def test_positional_argument(self):
        self.assertEqual(MergeStub().merge("base"), ("base", 1.0, None))

    def test_required_argument_still_required(self):
        with self.assertRaises(TypeError):
            MergeStub().merge()


if __name__ == "__main__":
    unittest.main()
