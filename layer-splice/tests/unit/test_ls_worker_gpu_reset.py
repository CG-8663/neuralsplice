"""ls_worker_gpu FLAG_RESET|FLAG_COMMIT + canonical wire layout.

Cold-audit fix: door.zig sends FLAG_RESET|FLAG_COMMIT per request; the
GPU worker used to raise on COMMIT, crashing every Tier-1 Python engine
on every door request. These tests run real ls_worker_gpu subprocesses
over real lsp1 channels with the smoke backend, replaying the door's
multi-turn request pattern (reset -> prefill -> decode -> reset -> ...).
"""

import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

lsp1py = pytest.importorskip("layersplice.lsp1py")
from layersplice import lsp1py as lp  # noqa: E402
from layersplice.engines import smoke, wire_layout  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
VENV_PY = sys.executable

PROMPT = [3, 5, 7]
STEPS = 4
MODEL_CFG = {"n_layer": 8, "n_embd": 8, "n_vocab": 32, "seed": 4242}
CAP_IN, CAP_H = 8192, 8192


def _channel(sid, name, cap, dtype=lp.LSP1_DTYPE_FP32):
    lp.session_dir(sid)
    return lp.Channel.create(lp.channel_path(sid, name), name, cap, dtype, 3)


def _spawn(engine_args, log_name, sid):
    env = dict(os.environ, PYTHONPATH=SRC)
    log = open(f"/tmp/ls-gpu-{sid}-{log_name}.log", "w")
    return subprocess.Popen(
        [VENV_PY, "-m", "layersplice.ls_worker_gpu"] + engine_args,
        cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)


def _wait_ready(*paths, timeout=60):
    t0 = time.monotonic()
    while not all(os.path.exists(p) for p in paths):
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"workers not ready: {paths}")
        time.sleep(0.05)


def _model_json(tmp_path):
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(MODEL_CFG))
    return str(p)


def _reset_frame(u32=0xFFFFFFFF, flags=lp.LSP1_RESET | lp.LSP1_COMMIT):
    return struct.pack("<I", u32), flags


def test_door_multiturn_reset_commit(tmp_path):
    """Door contract: RESET|COMMIT per request, then prefill+decode.

    Two-stage split; each of 3 turns sends the door's reset record then
    the prompt. Workers must stay alive and produce the deterministic
    smoke token stream every turn (stateless engine => identical seq).
    """
    sid = f"gpurst{os.getpid()}"
    model = _model_json(tmp_path)
    for n, c, d in (("a_in", CAP_IN, lp.LSP1_DTYPE_U32),
                    ("a2b", CAP_H, lp.LSP1_DTYPE_FP32),
                    ("b_out", CAP_H, lp.LSP1_DTYPE_FP32)):
        _channel(sid, n, c, d)
    ra, rb = f"/tmp/ls-gpu-{sid}-a.ready", f"/tmp/ls-gpu-{sid}-b.ready"
    pa = _spawn(["--engine", "smoke", "--model", model, "--layers", "0:4",
                 "--first", "--session", sid, "--chan-in", "a_in",
                 "--chan-out", "a2b", "--ready-file", ra], "a", sid)
    pb = _spawn(["--engine", "smoke", "--model", model, "--layers", "4:8",
                 "--last", "--session", sid, "--chan-in", "a2b",
                 "--chan-out", "b_out", "--ready-file", rb], "b", sid)
    try:
        _wait_ready(ra, rb)
        a_in = lp.Channel.attach(sid, "a_in", 10)
        b_out = lp.Channel.attach(sid, "b_out", 10)
        # in-process reference for one turn (deterministic smoke model)
        a = smoke.Stage(dict(MODEL_CFG), 0, 4, "all")
        b = smoke.Stage(dict(MODEL_CFG), 4, 8, "all")
        ref = list(PROMPT)
        for step in range(STEPS):
            ids = ref if step == 0 else [ref[-1]]
            h = b.forward(b.decode_hidden(b.encode_hidden(
                a.forward(a.embed_tokens(ids))), (1, len(ids), 8)))
            ref.append(b.argmax_last(h)[0])
        expected = ref[len(PROMPT):]

        turns = []
        for turn in range(3):
            pay, fl = _reset_frame()
            a_in.produce(pay, shape=(1, 1), flags=fl)
            seq = list(PROMPT)
            for step in range(STEPS):
                new = seq if step == 0 else [seq[-1]]
                a_in.produce(struct.pack("<%dI" % len(new), *new),
                             shape=(1, len(new)))
                data, _, _ = b_out.consume(30.0)
                seq.append(struct.unpack("<I", data[:4])[0])
            turns.append(seq[len(PROMPT):])
            # both workers must still be alive mid-session
            assert pa.poll() is None and pb.poll() is None
        assert turns == [expected] * 3
        a_in.produce(struct.pack("<I", 0), shape=(1, 1), end=True)
        b_out.consume(30.0)
        assert pa.wait(timeout=30) == 0 and pb.wait(timeout=30) == 0
    finally:
        pa.kill(); pb.kill()


def test_commit_trim_underflow_dies(tmp_path):
    """COMMIT(n) with n > pos is a contract violation: worker must die,
    matching ls_worker_generic's 'commit trim underflow'."""
    sid = f"gpuund{os.getpid()}"
    model = _model_json(tmp_path)
    _channel(sid, "a_in", CAP_IN, lp.LSP1_DTYPE_U32)
    _channel(sid, "b_out", CAP_H)
    ra = f"/tmp/ls-gpu-{sid}-a.ready"
    pa = _spawn(["--engine", "smoke", "--model", model, "--layers", "0:8",
                 "--first", "--last", "--session", sid, "--chan-in", "a_in",
                 "--chan-out", "b_out", "--ready-file", ra], "a", sid)
    try:
        _wait_ready(ra)
        a_in = lp.Channel.attach(sid, "a_in", 10)
        # one prompt token so pos=1, then COMMIT(2) > pos -> underflow
        a_in.produce(struct.pack("<I", 3), shape=(1, 1))
        r_out = lp.Channel.attach(sid, "b_out", 10)
        r_out.consume(30.0)
        a_in.produce(struct.pack("<I", 2), shape=(1, 1),
                     flags=lp.LSP1_COMMIT)
        rc = pa.wait(timeout=30)
        assert rc != 0
    finally:
        pa.kill()


def test_reset_frame_forwarded_downstream(tmp_path):
    """Worker A (not --last) must relay RESET|COMMIT on its out channel
    so downstream stages reset too; --last must not echo it back."""
    sid = f"gpurfw{os.getpid()}"
    model = _model_json(tmp_path)
    _channel(sid, "a_in", CAP_IN, lp.LSP1_DTYPE_U32)
    _channel(sid, "a2b", CAP_H, lp.LSP1_DTYPE_U32)  # control chan u32
    ra = f"/tmp/ls-gpu-{sid}-a.ready"
    pa = _spawn(["--engine", "smoke", "--model", model, "--layers", "0:4",
                 "--first", "--session", sid, "--chan-in", "a_in",
                 "--chan-out", "a2b", "--ready-file", ra], "a", sid)
    try:
        _wait_ready(ra)
        a_in = lp.Channel.attach(sid, "a_in", 10)
        a2b = lp.Channel.attach(sid, "a2b", 10)
        pay, fl = _reset_frame()
        a_in.produce(pay, shape=(1, 1), flags=fl)
        data, shape, flags = a2b.consume(30.0)
        assert flags & lp.LSP1_RESET and flags & lp.LSP1_COMMIT
        assert struct.unpack("<I", data[:4])[0] == 0xFFFFFFFF
    finally:
        pa.kill()


def test_fold_hidden_planes():
    rng = np.random.default_rng(0)
    p0 = rng.random((1, 3, 4), dtype=np.float32)
    p1 = rng.random((1, 3, 4), dtype=np.float32)
    # [1,S,D] passthrough
    assert np.array_equal(wire_layout.fold_hidden_planes(p0, 1), p0)
    # [2,S,D] = value + carried residual
    two = np.concatenate([p0, p1], axis=0)
    assert np.allclose(wire_layout.fold_hidden_planes(two, 2), p0 + p1)
    # [3,S,D] = written residual (plane0)
    three = np.concatenate([p0, np.zeros_like(p0), np.zeros_like(p0)],
                           axis=0)
    assert np.array_equal(wire_layout.fold_hidden_planes(three, 3), p0)
    with pytest.raises(ValueError, match="planes"):
        wire_layout.fold_hidden_planes(p0, 4)


def test_smoke_decode_folds_planes():
    st = smoke.Stage(dict(MODEL_CFG), 0, 4, "all")
    s, d = 2, st.n_embd
    p0 = np.arange(s * d, dtype=np.float32).reshape(1, s, d)
    p1 = np.ones((1, s, d), dtype=np.float32)
    buf2 = np.concatenate([p0, p1], axis=0).tobytes()
    folded = st.decode_hidden(buf2, (2, s, d))
    assert np.allclose(np.asarray(folded), (p0 + p1)[0])
    buf3 = np.concatenate(
        [p0, np.zeros_like(p0), np.zeros_like(p0)], axis=0).tobytes()
    assert np.allclose(np.asarray(st.decode_hidden(buf3, (3, s, d))), p0[0])
    assert np.allclose(
        np.asarray(st.decode_hidden(p0.tobytes(), (1, s, d))), p0[0])
    with pytest.raises(ValueError, match="planes"):
        st.decode_hidden(np.zeros((4, s, d), np.float32).tobytes(),
                         (4, s, d))


def test_stage_kv_trim_contracts():
    st = smoke.Stage(dict(MODEL_CFG), 0, 4, "all")
    st.pos = 5
    st.kv_trim(2)
    assert st.pos == 3
    with pytest.raises(RuntimeError, match="underflow"):
        st.kv_trim(4)
    st.kv_reset()
    assert st.pos == 0
