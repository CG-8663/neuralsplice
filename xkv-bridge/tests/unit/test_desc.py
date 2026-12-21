"""xkv/desc.py is the stdlib-only canonical descriptor surface other lanes drive as a subprocess
(the lane boundary forbids importing xkv outside xkv-bridge); these run the file directly."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xkv.desc import MAX_DESCRIPTOR_BYTES, MAX_EXTRA_DEPTH, MAX_EXTRA_KEYS, Descriptor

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


def test_from_json_and_cli_refuse_duplicate_keys():
    # Top-level duplicate key smuggling (e.g. n_layer spoof after valid n_layer).
    dup_top = json.dumps(VALID)[:-1] + ', "n_layer": 99}'
    with pytest.raises(ValueError, match="duplicate JSON key"):
        Descriptor.from_json(dup_top.encode())
    out = describe(dup_top)
    assert out.returncode == 1 and "duplicate JSON key" in out.stderr

    # Nested duplicate key inside TensorFormat.
    dup_nested = json.dumps(VALID).replace('{"encoding": "f16"}', '{"encoding": "f16", "encoding": "bf16"}', 1)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        Descriptor.from_json(dup_nested.encode())
    out = describe(dup_nested)
    assert out.returncode == 1 and "duplicate JSON key" in out.stderr


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_from_json_and_cli_refuse_nonfinite_json_constants(constant):
    raw_rt = json.dumps(VALID).replace("1000000.0", constant)
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        Descriptor.from_json(raw_rt.encode())
    out = describe(raw_rt)
    assert out.returncode == 1 and "non-finite JSON constant" in out.stderr

    raw_extra = json.dumps(VALID)[:-1] + f', "extra": {{"digest_ms": {constant}}}}}'
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        Descriptor.from_json(raw_extra.encode())


@pytest.mark.parametrize("bad_theta", [0, 0.0, -10000.0, -1e-9, True, False, "10000"])
def test_from_json_refuses_nonpositive_or_nonnumeric_rope_theta(bad_theta):
    payload = json.dumps({**VALID, "rope_theta": bad_theta})
    with pytest.raises(ValueError, match="rope_theta"):
        Descriptor.from_json(payload.encode())
    out = describe(payload)
    assert out.returncode == 1 and "rope_theta" in out.stderr


def test_from_json_refuses_overflowed_rope_theta_float():
    # 1e500 parses to float("inf") in JSON without invoking parse_constant.
    raw = json.dumps(VALID).replace("1000000.0", "1e500")
    with pytest.raises(ValueError, match="rope_theta"):
        Descriptor.from_json(raw.encode())
    out = describe(raw)
    assert out.returncode == 1 and "rope_theta" in out.stderr


def test_from_json_and_cli_refuse_huge_integer_rope_theta():
    # Huge JSON integers (e.g. 10**400) raise OverflowError in math.isfinite/float();
    # Descriptor.from_json must normalize this to ValueError rather than leaking OverflowError.
    payload = json.dumps({**VALID, "rope_theta": 10**400})
    with pytest.raises(ValueError, match="rope_theta"):
        Descriptor.from_json(payload.encode())
    out = describe(payload)
    assert out.returncode == 1 and "rope_theta" in out.stderr


def test_from_json_and_cli_enforce_max_descriptor_bytes():
    pad = "a" * (MAX_DESCRIPTOR_BYTES + 16)
    oversized = json.dumps({**VALID, "model_id": pad})
    assert len(oversized.encode()) > MAX_DESCRIPTOR_BYTES
    with pytest.raises(ValueError, match="exceeds"):
        Descriptor.from_json(oversized.encode())
    out = describe(oversized)
    assert out.returncode == 1 and "exceeds" in out.stderr


@pytest.mark.parametrize("bad_hit", [1, 0, "true", "false", None, [], {}])
def test_from_json_refuses_non_boolean_prefix_hit(bad_hit):
    payload = json.dumps({**VALID, "prefix_hash": "abc", "tail_offset_tokens": 2, "extra": {"prefix_hit": bad_hit}})
    with pytest.raises(ValueError, match="prefix_hit"):
        Descriptor.from_json(payload.encode())
    out = describe(payload)
    assert out.returncode == 1 and "prefix_hit" in out.stderr


def test_from_json_accepts_boolean_prefix_hit_and_bounds_extra():
    ok_hit = json.dumps({**VALID, "prefix_hash": "abc", "tail_offset_tokens": 2, "extra": {"prefix_hit": True}})
    d = Descriptor.from_json(ok_hit.encode())
    assert d.wire_start == 2

    ok_miss = json.dumps({**VALID, "prefix_hash": "abc", "tail_offset_tokens": 2, "extra": {"prefix_hit": False}})
    d2 = Descriptor.from_json(ok_miss.encode())
    assert d2.wire_start == 0

    too_many = {f"k{i}": i for i in range(MAX_EXTRA_KEYS + 1)}
    with pytest.raises(ValueError, match="extra exceeds maximum"):
        Descriptor.from_json(json.dumps({**VALID, "extra": too_many}).encode())

    nested: object = 1
    for _ in range(MAX_EXTRA_DEPTH + 1):
        nested = {"a": nested}
    with pytest.raises(ValueError, match="nesting depth"):
        Descriptor.from_json(json.dumps({**VALID, "extra": nested}).encode())

    # Overflowed float inside extra (1e500 -> inf without parse_constant) is also rejected.
    raw_extra_inf = json.dumps(VALID)[:-1] + ', "extra": {"x": 1e500}}'
    with pytest.raises(ValueError, match="finite"):
        Descriptor.from_json(raw_extra_inf.encode())
