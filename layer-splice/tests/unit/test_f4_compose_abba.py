"""F.4 composed-ABBA harness contract tests.

These tests pin the audit invariants without spawning engines: replan must
alternate real worker specs, and parity must compare full token streams.
"""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
F4_PATH = ROOT / "layer-splice" / "tools" / "f4_compose_abba.py"


def _load_f4():
    env = {
        "LS_F4_SRV": "/bin/llama-server",
        "LS_F4_CLI": "/bin/llama-cli",
        "LS_F4_WORKER": "/workers/ls-worker-llamacpp",
        "LS_F4_MODELS": "/models",
        "LS_F4_LSDIR": str(ROOT / "layer-splice"),
        "LS_F4_PROMPTS": "/tmp/f4-prompts.json",
    }
    spec = importlib.util.spec_from_file_location("f4_compose_abba", F4_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env):
        spec.loader.exec_module(mod)
    return mod


f4 = _load_f4()


class TestComposeAbbaContracts(unittest.TestCase):
    def test_replan_requires_two_distinct_engine_specs(self):
        self.assertEqual(
            f4.replan_workers(0, "/engines/a", "/engines/b"),
            ("/engines/a", "/engines/b"))
        self.assertEqual(
            f4.replan_workers(2, "/engines/a", "/engines/b"),
            ("/engines/b", "/engines/a"))

        with self.assertRaisesRegex(RuntimeError, "distinct engine"):
            f4.replan_workers(0, "/engines/a", "/engines/a")
        with self.assertRaisesRegex(RuntimeError, "two distinct engines"):
            f4.replan_workers(0, "/one/ls-worker-same", "/two/ls-worker-same")
        with self.assertRaisesRegex(RuntimeError, "LS_F4_WORKER_ALT"):
            f4.replan_workers(0, "/engines/a", "")

    def test_replan_accepts_a_command_spec_as_a_distinct_engine(self):
        primary = "/engines/ls-worker-llamacpp"
        alt = "/venv/bin/python -m layersplice.ls_worker_gpu --engine vllm"
        self.assertEqual(f4.replan_workers(1, primary, alt), (primary, alt))
        self.assertEqual(f4.replan_workers(3, primary, alt), (alt, primary))
        self.assertEqual(
            f4.worker_argv(alt),
            ["/venv/bin/python", "-m", "layersplice.ls_worker_gpu",
             "--engine", "vllm"])
        self.assertEqual(f4.engine_label(alt), "vllm")

    def test_replan_resident_segments_flip_engines_before_contention(self):
        prompts = [("p0", None), ("p1", None), ("p2", None), ("p3", None)]
        segments = f4.replan_segments(prompts, "/engines/a", "/engines/b")
        self.assertEqual([s[1] for s in segments], ["a", "b"])
        self.assertEqual([len(s[0]) for s in segments], [2, 2])
        self.assertEqual([s[2] for s in segments], [None, 0])
        self.assertEqual(segments[0][3], ("/engines/a", "/engines/b"))
        self.assertEqual(segments[1][3], ("/engines/b", "/engines/a"))

    def test_parity_requires_exact_equal_length_token_streams(self):
        self.assertEqual(f4.token_parity([1, 2, 3], [1, 2, 3]), "exact")
        self.assertTrue(f4.token_parity([1, 2], [1, 2, 3]).startswith("len@"))
        self.assertTrue(f4.token_parity([1, 2, 3], [1, 2]).startswith("len@"))
        self.assertTrue(f4.token_parity([1, 9, 3], [1, 2, 3]).startswith("diff@"))


if __name__ == "__main__":
    unittest.main()
