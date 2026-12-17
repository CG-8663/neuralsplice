"""The worker's COMMIT/RESET arm must reset an attached LoopRes sidecar.

A sabi-noema (LoopRes R=2) model keeps its pass-2 KV/GDN slots OUTSIDE the
per-layer cache list (omarchy-mlx sidecar, `model.model.loopres`). A trim
that only trims the listed caches would leave stale pass-2 state, and the
next decode would read positions the trim deleted. This pins the hook:
after the trim loop the worker calls `loopres.reset()` when a sidecar is
attached, and only then.

Headless: asserts the worker source shape, no model load, no mlx import.
"""
import ast
import pathlib
import unittest

WORKER = (pathlib.Path(__file__).resolve().parents[2] / "layersplice" / "worker_mlx.py")


class TestLoopResResetHook(unittest.TestCase):
    def test_reset_call_present_in_trim_arm(self):
        src = WORKER.read_text()
        self.assertIn("loopres.reset()", src,
                      "worker must reset an attached LoopRes sidecar on COMMIT/RESET")
        self.assertIn('getattr(model.model, "loopres", None)', src,
                      "hook must be a no-op when no sidecar is attached")

    def test_hook_gated_on_loopres_getattr(self):
        """The reset call is guarded by `loopres = getattr(model.model,
        "loopres", None)` + `if loopres is not None:` — a no-op without a
        sidecar. AST-checked: an `is not None` branch on a name bound to a
        loopres getattr, containing `loopres.reset()`."""
        tree = ast.parse(WORKER.read_text())
        ok = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
                continue
            cmp = node.test
            if not (isinstance(cmp.left, ast.Name) and cmp.left.id == "loopres"
                    and any(isinstance(op, ast.IsNot) for op in cmp.ops)
                    and any(isinstance(c, ast.Constant) and c.value is None
                            for c in cmp.comparators)):
                continue
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "reset"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "loopres"):
                    ok = True
        self.assertTrue(ok, "reset() is not gated on an `if loopres is not None` check")
        # and the name is bound from the model's loopres attribute
        src = WORKER.read_text()
        self.assertIn('getattr(model.model, "loopres", None)', src)


if __name__ == "__main__":
    unittest.main()
