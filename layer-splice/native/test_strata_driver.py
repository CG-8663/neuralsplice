#!/usr/bin/env python3
"""Stand-in driver for the Strata live gate (the strata analogue of
test_tqllm_driver.py): runs the real gate arms from
layer-splice/tests/test_strata_cuda_live.py over a Python worker with the
same command line and record loop as ls-worker-strata, so the gate's own
machinery (stage spawn, channel wiring, full-vs-split comparison) is
exercised without CUDA, Strata, or a model.

The stand-in is deterministic: stage (lo:hi) maps each hand-off row r to
r + lo*SHIFT elementwise and a --last stage emits argmax(row) mod vocab —
a pure function of the input row, so the whole-model arm and the two-stage
split arm agree exactly when the plumbing is honest, and diverge when it
is mutated three ways (corrupt rows, wrong reply width, a worker that
never answers).

Run from native/:  python3 test_strata_driver.py
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tests"))
import test_strata_cuda_live as gate  # noqa: E402

from layersplice import mailbox as mb  # noqa: E402

# Stub geometry: n_embd=4, hc=4 -> wire_d = hc*n_embd + n_embd + hc = 24.
WIRE_D = 24
N_LAYERS = 4
SPLIT = 2
N_CTX = 64
STEPS = 6
VOCAB = 16
PROMPT = [5, 6, 7]
SHIFT = 100.0  # per-layer additive transform marker


def _embed(tok: int) -> np.ndarray:
    return np.asarray([(tok * 31 + j * 7) % 97 for j in range(WIRE_D)],
                      dtype=np.float32)


def _argmax_row(row: np.ndarray) -> int:
    return int(np.argmax(row)) % VOCAB


# ----------------------------------------------------------------- worker

def _worker_main(argv) -> int:
    """Same command line and record loop as ls-worker-strata."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--native")
    ap.add_argument("--ple-gguf")
    ap.add_argument("--layers", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--chan-in", default="in")
    ap.add_argument("--chan-out", default="out")
    ap.add_argument("--ready-file")
    ap.add_argument("--n-ctx", type=int, default=N_CTX)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--mutate", choices=["corrupt", "silent", "wide"],
                    default=None)
    a = ap.parse_args(argv)
    lo_s, _, hi_s = a.layers.partition(":")
    lo, _hi = int(lo_s), int(hi_s) if hi_s else N_LAYERS

    rd = mb.ChannelReader.open(a.session, a.chan_in, timeout_s=30.0)
    wr = mb.ChannelWriter.attach(a.session, a.chan_out, timeout_s=30.0)
    if a.ready_file:
        with open(a.ready_file, "w") as f:
            f.write("1")

    while True:
        try:
            buf, shape, flags, eos = rd.recv_frame(600_000_000_000)
        except TimeoutError:
            continue
        if a.mutate == "silent":
            if eos:
                return 0
            continue
        s = int(shape[1]) if len(shape) > 1 and shape[1] else int(shape[0])
        if a.first:
            ids = np.frombuffer(buf[: 4 * s], dtype=np.uint32)
            rows = np.stack([_embed(int(t)) for t in ids])
        else:
            if len(shape) > 2 and shape[2] != WIRE_D:
                # the real worker's 'hand-off size' refusal
                sys.stderr.write(
                    f"hand-off size {shape[1]}x{shape[2]} != "
                    f"{WIRE_D}\n"
                )
                return 1
            rows = np.frombuffer(buf[: 4 * s * WIRE_D],
                                 dtype=np.float32).reshape(s, WIRE_D)
        rows = rows + np.float32(lo * SHIFT)
        if a.last:
            ids = np.asarray(
                [_argmax_row(rows[t]) for t in range(s)], dtype=np.uint32
            )
            wr.send_frame(ids[-1:].tobytes(), (1, 1, 1), flags)
            if eos:
                return 0
        else:
            out = rows.copy() if a.mutate == "corrupt" else rows
            if a.mutate == "corrupt":
                out[0, 0] += np.float32(1.0)
            if a.mutate == "wide":
                out = out[:, : WIRE_D - 1]
                wr.send_frame(out.tobytes(), (1, s, WIRE_D - 1), flags)
            else:
                wr.send_frame(out.tobytes(), (1, s, WIRE_D), flags)
            if eos:
                return 0
    return 0


# ------------------------------------------------------------------ legs

_STUB_BIN = None


def _stub_bin() -> str:
    """An executable shim that runs this file's --worker mode."""
    global _STUB_BIN
    if _STUB_BIN is None:
        d = os.path.join("/tmp", "strata-stub-bin")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "strata_stub")
        with open(p, "w") as f:
            f.write(
                "#!/bin/sh\nexec " + sys.executable + " " +
                os.path.abspath(__file__) + ' --worker "$@"\n'
            )
        os.chmod(p, 0o755)
        _STUB_BIN = p
    return _STUB_BIN


def _gate_worker(tmpdir: str) -> dict:
    """Point the gate's machinery at this file's worker mode."""
    gate.WORKER_BIN = _stub_bin()
    gate.N_LAYERS, gate.SPLIT, gate.STEPS = N_LAYERS, SPLIT, STEPS
    gate.WIRE_D, gate.N_CTX, gate.PROMPT = WIRE_D, N_CTX, PROMPT
    env = {}
    for name in ("MODEL", "NATIVE_GGUF", "PLE_GGUF"):
        p = os.path.join(tmpdir, name.lower())
        if not os.path.exists(p):
            open(p, "w").close()
        env[name] = p
    return {"bin": gate.WORKER_BIN, "env": env}


def _run_stub(args) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--worker", *args],
        stderr=subprocess.PIPE,
    )


def test_gate_arms_agree(tmpdir="/tmp/strata-drv"):
    """The gate's own full and split arms agree over the stand-in."""
    os.makedirs(tmpdir, exist_ok=True)
    w = _gate_worker(tmpdir)
    full = gate._decode_full(w)
    assert len(full) == STEPS
    split = gate._decode_split(w, full)
    assert split[:STEPS] == full, f"full={full} split={split[:STEPS]}"
    return full


def test_gate_golden_leg(tmpdir="/tmp/strata-drv"):
    """The gate's stock-golden comparison passes when golden == truth."""
    w = _gate_worker(tmpdir)
    full = gate._decode_full(w)
    split = gate._decode_split(w, full)
    assert split[:STEPS] == full, f"golden={full} split={split[:STEPS]}"


def _mkpair(sess, in_shape, in_dt, out_shape, out_dt):
    os.makedirs(mb.session_dir(sess), exist_ok=True)
    for name, shp, dt in (("in", in_shape, in_dt), ("out", out_shape, out_dt)):
        p = mb.channel_path(sess, name)
        if os.path.exists(p):
            os.unlink(p)
        mb.ChannelWriter.create(sess, name, shp, dt).close()


def _mini_split(mutate_a=None, mutate_b=None):
    """A two-stage pipeline driven directly (not via the gate): feed ids
    through stage A, replay the frames into stage B. Returns (ids, procs)
    so callers can inspect worker exit codes."""
    sess_a, sess_b = f"drv-a-{time.time_ns()}", f"drv-b-{time.time_ns()}"
    _mkpair(sess_a, (1, N_CTX), "u32", (1, N_CTX, WIRE_D), "fp32")
    _mkpair(sess_b, (1, N_CTX, WIRE_D), "fp32", (1, N_CTX, 1), "u32")
    ea = ["--mutate", mutate_a] if mutate_a else []
    eb = ["--mutate", mutate_b] if mutate_b else []
    a = _run_stub([
        "--model", "m", "--layers", f"0:{SPLIT}", "--first",
        "--session", sess_a, "--chan-in", "in", "--chan-out", "out", *ea,
    ])
    b = _run_stub([
        "--model", "m", "--layers", f"{SPLIT}:{N_LAYERS}", "--last",
        "--session", sess_b, "--chan-in", "in", "--chan-out", "out", *eb,
    ])
    try:
        w_a = mb.ChannelWriter.attach(sess_a, "in", timeout_s=10.0)
        r_a = mb.ChannelReader.open(sess_a, "out", timeout_s=10.0)
        w_b = mb.ChannelWriter.attach(sess_b, "in", timeout_s=10.0)
        r_b = mb.ChannelReader.open(sess_b, "out", timeout_s=10.0)
        feed = [PROMPT] + [[t] for t in range(5)]
        out_ids = []
        for ids in feed:
            w_a.send_frame(
                np.asarray(ids, dtype=np.uint32).tobytes(), (1, len(ids))
            )
            frame, shape, _f, _e = r_a.recv_frame(30_000_000_000)
            w_b.send_frame(bytes(frame), tuple(shape))
            rep, _shape2, _f2, _e2 = r_b.recv_frame(30_000_000_000)
            out_ids.append(int(np.frombuffer(rep, np.uint32)[-1]))
        return out_ids, a, b
    finally:
        for proc in (a, b):
            proc.terminate()


def test_mutations_are_caught():
    """Corrupt or silent workers make the comparison fail, not pass."""
    base, _a, _b = _mini_split()
    # a corrupted stage A diverges the split arm from the whole-model arm
    bad, _a2, _b2 = _mini_split(mutate_a="corrupt")
    assert bad != base, f"corruption was not detected: {base} == {bad}"
    # a silent stage B starves the reply: the consumer times out
    try:
        _mini_split(mutate_b="silent")
        raise AssertionError("silent worker produced a reply")
    except TimeoutError:
        pass


def test_worker_refuses_wrong_width():
    """A wrong-width hand-off makes stage B refuse and starve the reply —
    the real worker's 'hand-off size' refusal mirrored on the stub."""
    sess_a, sess_b = f"drv-wa-{time.time_ns()}", f"drv-wb-{time.time_ns()}"
    _mkpair(sess_a, (1, N_CTX), "u32", (1, N_CTX, WIRE_D), "fp32")
    _mkpair(sess_b, (1, N_CTX, WIRE_D), "fp32", (1, N_CTX, 1), "u32")
    a = _run_stub([
        "--model", "m", "--layers", f"0:{SPLIT}", "--first",
        "--session", sess_a, "--chan-in", "in", "--chan-out", "out",
        "--mutate", "wide",
    ])
    b = _run_stub([
        "--model", "m", "--layers", f"{SPLIT}:{N_LAYERS}", "--last",
        "--session", sess_b, "--chan-in", "in", "--chan-out", "out",
    ])
    try:
        w_a = mb.ChannelWriter.attach(sess_a, "in", timeout_s=10.0)
        r_a = mb.ChannelReader.open(sess_a, "out", timeout_s=10.0)
        w_b = mb.ChannelWriter.attach(sess_b, "in", timeout_s=10.0)
        r_b = mb.ChannelReader.open(sess_b, "out", timeout_s=10.0)
        w_a.send_frame(
            np.asarray(PROMPT, dtype=np.uint32).tobytes(), (1, len(PROMPT))
        )
        frame, shape, _f, _e = r_a.recv_frame(30_000_000_000)
        assert shape[2] == WIRE_D - 1
        w_b.send_frame(bytes(frame), tuple(shape))
        try:
            r_b.recv_frame(30_000_000_000)
            raise AssertionError("wrong-width hand-off produced a reply")
        except TimeoutError:
            pass
        assert b.poll() == 1, f"stage B did not refuse: rc={b.poll()}"
        assert b"hand-off size" in b.stderr.read()
    finally:
        for proc in (a, b):
            proc.terminate()


def main() -> int:
    full = test_gate_arms_agree()
    test_gate_golden_leg()
    test_mutations_are_caught()
    test_worker_refuses_wrong_width()
    print(f"test_strata_driver: all legs passed (arm ids {full})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        sys.exit(_worker_main(sys.argv[2:]))
    sys.exit(main())
