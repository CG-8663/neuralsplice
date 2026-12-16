"""Causal prefix bisection names the first diverging stage within the paper's probe cap."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xkv.bisect import TraceError, commit_int64, diagnose, probe_cap, rfc6962_root

# same cwd-independence as test_admit.py: splice_verify_pr drives pytest
# from the repo root, where the bare relative path cannot resolve
ADMIT_CLI = str(Path(__file__).resolve().parents[2] / "xkv" / "admit.py")

LAYERS = 40  # Qwen4 trunk. L+2 = 42, ceil(log2(42)) = 6.


def _trace(engine: str, words: list[int], *, diverge_at: int | None = None, witness: bool = False) -> dict:
    names = ["embed", *[f"layer:{i}" for i in range(LAYERS)], "logits"]
    stages = []
    for i, name in enumerate(names):
        value = words[i]
        if diverge_at is not None and i >= diverge_at:
            value += 1
        stage = {
            "name": name,
            "op": "lm_head" if name == "logits" else name.split(":")[0],
            "hash": commit_int64([i, value]),
        }
        if witness and diverge_at is not None and i == diverge_at:
            stage["x_in"] = commit_int64([i])
        stages.append(stage)
    return {"version": "bitexact.trace.v1", "causal": True, "engine": engine, "stages": stages}


def test_forty_layers_stay_inside_six_probes():
    assert probe_cap(LAYERS + 2) == 6
    base = list(range(LAYERS + 2))
    for index in range(LAYERS + 2):
        found = diagnose(_trace("cuda", base), _trace("metal", base, diverge_at=index))
        assert found["probes"] <= 6
        assert found["probe_cap"] == 6
        assert found["stage_index"] == index
        assert found["diverged"] is True
        assert found["replay"] == "full-prefill"
        assert found["engines"] == ["cuda", "metal"]


def test_a_committed_witness_is_one_replay_and_a_match_takes_no_probes():
    base = list(range(LAYERS + 2))
    found = diagnose(_trace("cuda", base), _trace("metal", base, diverge_at=7, witness=True))
    assert found["stage"] == "layer:6"
    assert found["op"] == "layer"
    assert found["replay"] == "single-layer"
    assert found["x_in"] == commit_int64([7])
    same = diagnose(_trace("cuda", base), _trace("metal", base))
    assert same["diverged"] is False and same["probes"] == 0 and same["replay"] == "none"


def test_floats_a_lying_root_and_a_non_causal_trace_are_refused():
    base = list(range(LAYERS + 2))
    left = _trace("cuda", base)
    with pytest.raises(TraceError, match="float"):
        diagnose({**left, "scale": 1.5}, _trace("metal", base))
    forged = json.loads(json.dumps(left))
    forged["root"] = "ab" * 32
    with pytest.raises(TraceError, match="root"):
        diagnose(forged, _trace("metal", base))
    loose = _trace("cuda", base)
    loose["causal"] = False
    with pytest.raises(TraceError, match="causal"):
        diagnose(loose, _trace("metal", base))


def test_rfc6962_promotes_an_odd_leaf_and_the_cli_names_the_stage():
    one = bytes.fromhex(commit_int64([1]))
    assert rfc6962_root([one]) != rfc6962_root([one, one])
    body = json.dumps({
        "left": _trace("cuda", list(range(LAYERS + 2))),
        "right": _trace("metal", list(range(LAYERS + 2)), diverge_at=0),
    })
    proc = subprocess.run(
        [sys.executable, ADMIT_CLI, "bisect"],
        input=body, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1
    found = json.loads(proc.stdout)
    assert found["stage"] == "embed" and found["probes"] <= 6
