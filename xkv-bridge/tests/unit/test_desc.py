"""xkv/desc.py is the stdlib-only canonical descriptor surface other lanes drive as a subprocess
(the lane boundary forbids importing xkv outside xkv-bridge); these run the file directly."""

import json
import subprocess
import sys
from pathlib import Path

DESC_PY = Path(__file__).resolve().parents[2] / "xkv" / "desc.py"
VALID = {
    "model_id": "m", "n_layer": 2, "n_head_kv": 2, "head_dim": 8, "head_dim_v": 8,
    "rope_style": "split_half", "rope_theta": 1e6, "n_tokens": 4, "pos0": 0,
    "k": {"encoding": "f16"}, "v": {"encoding": "f16"}, "next_token": 77, "version": 1,
}


def describe(payload: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DESC_PY), "describe"], input=payload, capture_output=True, text=True
    )


def test_describe_normalizes_a_canonical_descriptor():
    out = describe(json.dumps(VALID))
    assert out.returncode == 0
    got = json.loads(out.stdout)
    assert got["n_layer"] == 2 and got["next_token"] == 77 and got["k"]["encoding"] == "f16"


def test_describe_refuses_an_unknown_version():
    out = describe(json.dumps({**VALID, "version": 99}))
    assert out.returncode == 1 and "version" in out.stderr


def test_describe_refuses_garbage():
    assert describe("not json").returncode == 1


def test_describe_needs_the_verb():
    out = subprocess.run([sys.executable, str(DESC_PY)], capture_output=True, text=True)
    assert out.returncode == 2


def test_describe_refuses_boolean_version():
    out = describe(json.dumps({**VALID, "version": True}))
    assert out.returncode == 1 and "version" in out.stderr


def test_describe_refuses_invalid_mlx_affine_group_size():
    bad_k = {"encoding": "mlx_affine", "group_size": 0, "bits": 8, "scale_dtype": "f16"}
    out = describe(json.dumps({**VALID, "k": bad_k}))
    assert out.returncode == 1 and "group_size" in out.stderr
