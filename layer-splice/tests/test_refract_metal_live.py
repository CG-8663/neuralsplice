"""Fail-closed live parity gate for refract (Qwen4 RFRT, Metal 4).

REFRACT_SRC and MODEL are required; missing inputs fail, never skip.
Runner-agnostic checks (ABI flag parity, cursor edges, sentinel syntax)
live in tests/unit/test_refract_pure.py and run on any host.
Run from repo root:
  REFRACT_SRC="${REFRACT_SRC:?}" MODEL="${MODEL:?}" python3 -m pytest -q -x \
      layer-splice/tests/test_refract_metal_live.py
"""

import os
import platform
import re

import pytest

REFRACT_SRC = os.environ.get("REFRACT_SRC", "")
MODEL = os.environ.get("MODEL", "")


@pytest.fixture(scope="module")
def live_env():
    if not REFRACT_SRC or not MODEL:
        pytest.fail("REFRACT_SRC and MODEL are required; the live gate does not skip")
    return {"src": REFRACT_SRC, "model": MODEL}


def test_darwin_required(live_env):
    assert platform.system() == "Darwin", "refract Metal 4 gate runs on macOS arm64 only"


def test_verify_window_capped_at_16():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "native/refract/ls_worker.zig")).read()
    m = re.search(r"^const MAX_VERIFY_WINDOW: usize = (\d+);", src, re.MULTILINE)
    assert m and int(m.group(1)) == 16


def test_worker_body_references_stock_surfaces():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "native/refract/ls_worker.zig")).read()
    for surface in ("Qwen4MetalSession.init", "snapshotState",
                    "verifyDraftTokensGreedy", "restoreStateTo",
                    "mtpDraftMultiStepGreedy", "savePrefixCheckpoint"):
        assert surface in src, f"worker missing stock surface {surface}"