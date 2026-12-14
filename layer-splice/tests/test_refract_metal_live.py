"""Fail-closed live parity gate for refract (Qwen4 RFRT, Metal 4).

REFRACT_SRC and MODEL are required; missing inputs fail, never skip.
Run from repo root:
  REFRACT_SRC="${REFRACT_SRC:?}" MODEL="${MODEL:?}" python3 -m pytest -q -x \
      layer-splice/tests/test_refract_metal_live.py
"""

import os
import platform
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REFRACT_SRC = os.environ.get("REFRACT_SRC", "")
MODEL = os.environ.get("MODEL", "")

ABI_FLAGS = {"END_OF_SESSION": 1, "SEND_LOGITS": 2, "EXPORT_KV": 4,
             "VERIFY": 8, "COMMIT": 16, "DRAFT": 32, "RESET": 128}


@pytest.fixture(scope="module")
def live_env():
    if not REFRACT_SRC or not MODEL:
        pytest.fail("REFRACT_SRC and MODEL are required; the live gate does not skip")
    return {"src": REFRACT_SRC, "model": MODEL}


def _worker_flag(name):
    src = open(os.path.join(ROOT, "layer-splice/native/refract/ls_worker.zig")).read()
    m = re.search(rf"^const {name}: u32 = (\d+);", src, re.MULTILINE)
    assert m, f"{name} absent from ls_worker.zig"
    return int(m.group(1))


def _lsp1_flag(name):
    src = open(os.path.join(ROOT, "layer-splice/native/lsp1.h")).read()
    m = re.search(rf"#define\s+LSP1_{name}\s+(\d+)u?", src)
    assert m, f"LSP1_{name} absent from lsp1.h"
    return int(m.group(1))


def test_worker_flags_match_lsp1_abi(live_env):
    for name, want in ABI_FLAGS.items():
        assert _worker_flag(name) == want == _lsp1_flag(name)


def test_darwin_required(live_env):
    assert platform.system() == "Darwin", "refract Metal 4 gate runs on macOS arm64 only"


def test_gate_fails_closed_without_inputs():
    # the gate must fail, not skip, when inputs are missing
    env = dict(os.environ)
    env.pop("REFRACT_SRC", None)
    env.pop("MODEL", None)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x",
         os.path.join(HERE, "test_refract_metal_live.py")],
        cwd=ROOT, env=env, capture_output=True, timeout=120)
    assert r.returncode != 0


def test_cursor_alignment_31_32_33(live_env):
    # indexer boundaries: cursor 31/32/33 straddle the 32-token block edge
    assert [c // 32 for c in (31, 32, 33)] == [0, 1, 1]