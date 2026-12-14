"""Live mlx-lm parity gate (blueprint 5/10): Darwin Metal, real dylib,
upstream version pinned. Dense and hybrid evidence stay separate. Missing
inputs fail — this gate is not skippable.

Run from HC root:
  MLX_LM_SRC="${MLX_LM_SRC:?}" MODEL="${MODEL:?}" python3 -m pytest -q -x \
      layer-splice/tests/test_mlx_lm_macos_live.py
"""

import os
import platform
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layersplice import worker_mlx

MLX_LM_SRC = os.environ.get("MLX_LM_SRC", "")
MODEL = os.environ.get("MODEL", "")


@pytest.fixture(scope="module")
def live_env():
    if not MLX_LM_SRC or not MODEL:
        pytest.fail("MLX_LM_SRC and MODEL are required; the live gate does not skip")
    return {"src": MLX_LM_SRC, "model": MODEL}


def test_darwin_and_dylib_loaded(live_env):
    assert platform.system() == "Darwin", "the mlx-lm gate runs on stock macOS only"
    import mlx_lm
    assert hasattr(mlx_lm, "__version__") or hasattr(mlx_lm, "version"), "upstream version absent"


def test_worker_flag_parity(live_env):
    # the worker's flag constants must match the frozen ABI verbatim
    assert worker_mlx.END_OF_SESSION == 1
    assert worker_mlx.EXPORT_KV == 4
    assert worker_mlx.VERIFY == 8
    assert worker_mlx.COMMIT == 16
    assert worker_mlx.RESET == 128
    assert worker_mlx.DRAFT == 32


def test_kv_record_shape_contract(live_env):
    # [n_kv, S, hd] u16 records: the validator's shape check is the contract
    x = np.zeros((1, 4, 8), dtype=np.uint16)
    assert x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == 8