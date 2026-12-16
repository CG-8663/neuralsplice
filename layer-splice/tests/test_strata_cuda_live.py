"""Strata CUDA live gate (qwen4exp family; GB10 / RTX-class hosts, real pack).

Always-on (every host): the protocol-only worker build pins the manifest
and the whole refusal surface -- every run path without the engine SDK or
without the companion patch exits nonzero with a named reason, and the
wire-flag constants match the frozen lsp1.h ABI.

Live gate (CUDA host, STRATA_SRC + real pack): the LSP1 mailbox path must
reproduce the full-model arm token for token from the 2-stage split arm
(teacher-forced sequential replay -- the method of
receipts/strata-parity.json, 16/16 token-identical on GB10), and the
split output must equal the stock driver's ids in STRATA_GOLDEN. The managed
arm (MANAGED rounds drafted by the pack's NextN head, MTP_RT from
tools/mtp_rt.py) must equal the whole-model arm before and after a RESET,
with real offered/accepted counters.

Run from the repo root:

    STRATA_SRC=... STRATA_BUILD=... MODEL=<pack dir> \
    NATIVE_GGUF=<dense shard .gguf> PLE_GGUF=<PLE table .gguf> \
    STRATA_GOLDEN=<file of space-separated stock-driver ids> \
    MTP_RT=<NextN runtime dir> \
    python3 -m pytest -q -x layer-splice/tests/test_strata_cuda_live.py

Missing STRATA_SRC, STRATA_BUILD, MODEL, NATIVE_GGUF, PLE_GGUF, STRATA_GOLDEN
or MTP_RT fails. This file does not skip the live legs.
"""

import contextlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HC_ROOT = Path(__file__).resolve().parents[2]
NATIVE = HC_ROOT / "layer-splice" / "native"
PKG = HC_ROOT / "layer-splice"
sys.path.insert(0, str(PKG))
from layersplice import mailbox as mb  # noqa: E402

WORKER_SRC = NATIVE / "ls_worker_strata.cpp"
LSP1_H = NATIVE / "lsp1.h"
LSP1_C = NATIVE / "lsp1.c"
WORKER_BIN = NATIVE / "ls-worker-strata"

# Live inputs (each _need fails closed when absent or dangling).
STRATA_SRC = os.environ.get("STRATA_SRC", "")
STRATA_BUILD = os.environ.get("STRATA_BUILD", "") or (
    os.path.join(STRATA_SRC, "build") if STRATA_SRC else ""
)
MODEL = os.environ.get("MODEL", "")
NATIVE_GGUF = os.environ.get("NATIVE_GGUF", "")
PLE_GGUF = os.environ.get("PLE_GGUF", "")
STRATA_GOLDEN = os.environ.get("STRATA_GOLDEN", "")

# Geometry from receipts/strata-parity.json (overridable for other packs).
N_LAYERS = int(os.environ.get("N_LAYERS", "40"))
SPLIT = int(os.environ.get("SPLIT", "20"))
STEPS = int(os.environ.get("STEPS", "16"))
WIRE_D = int(os.environ.get("WIRE_D", "10244"))  # hc*n_embd + n_embd + hc
N_CTX = int(os.environ.get("N_CTX", "1024"))

# The receipted greedy prompt (receipts/strata-parity.json prompt_ids).
PROMPT = [
    151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
    151644, 872, 198, 40, 1075, 311, 2003, 1246, 3960, 7456, 3691, 4378,
    304, 264, 718, 2948, 304, 1119, 320, 421, 13, 1210, 198, 1446, 264,
    2797, 3691, 11, 1221, 10352, 279, 4399, 323, 4710, 13, 151645, 198,
    151644, 77091, 198,
]

CXX = (
    shutil.which("c++")
    or shutil.which("g++")
    or shutil.which("clang++")
)


def _need(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        pytest.fail(f"{name} is required; missing inputs fail")
    if not os.path.exists(value):
        pytest.fail(f"{name} does not exist: {value}")
    return value


def _run(args, timeout=120, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, cwd=cwd
    )


def _protocol_worker(tmp_path) -> Path:
    """Compile the engine-free build: LS_STRATA_ENGINE=0 because the Strata
    SDK and CUDA headers are not on the include path."""
    assert CXX, "a C++ compiler is required for the protocol-only build"
    out = tmp_path / "ls-worker-strata"
    lsp1_o = tmp_path / "lsp1.o"
    cc = shutil.which("cc") or shutil.which("gcc") or CXX
    r = _run([cc, "-O1", "-std=c99", "-fPIC", "-c", "-o", str(lsp1_o), str(LSP1_C)])
    assert r.returncode == 0, r.stderr
    r = _run(
        [
            CXX, "-O1", "-std=c++17", "-o", str(out),
            str(WORKER_SRC), str(lsp1_o), "-lpthread",
        ],
        timeout=300,
    )
    assert r.returncode == 0, r.stderr
    return out


def _manifest(worker: Path) -> dict:
    r = _run([str(worker), "--capabilities"])
    assert r.returncode == 0, r.stderr
    out = {}
    for line in r.stdout.splitlines():
        key, _, rest = line.partition("=")
        if key in ("cap", "wire"):
            name, _, value = rest.partition(" ")
            out[f"{key}={name.strip()}"] = value.strip() or name.strip()
        else:
            out[key.strip()] = rest.strip()
    return out


# --------------------------------------------------------------------------
# always-on: protocol-only build pins the manifest and the refusal surface.
# --------------------------------------------------------------------------


@pytest.mark.skipif(CXX is None, reason="no C++ toolchain on this host")
def test_protocol_manifest_is_complete_and_honest(tmp_path):
    worker = _protocol_worker(tmp_path)
    m = _manifest(worker)
    assert m["engine"] == "strata"
    assert m["abi"] == "lsp1.1"
    assert m["family"] == "qwen4exp"
    assert m["engine_bind"] == "none (protocol-only build)"
    # Engine-linked caps are stubs without the SDK; patch-gated caps name
    # the companion patch; sample semantics are always declared.
    stub = {"layer_range", "embed", "lm_head", "routed_experts",
            "draft", "verify", "commit_trim"}
    patched = {"attn", "mlp", "shared_expert", "norm_tail",
               "kv_export", "kv_import", "hop"}
    for cap in stub:
        assert m[f"cap={cap}"] == "stub", cap
    for cap in patched:
        assert m[f"cap={cap}"] == "requires-strata-ls-partial.patch", cap
    assert m["cap=sample"].startswith("argmax"), m["cap=sample"]
    wire = m["wire=hidden"]
    assert "[1,S,hc*n_embd+n_embd+hc]" in wire, wire
    assert "kv [n_kv,n_pos,hd] bf16" in wire, wire


@pytest.mark.skipif(CXX is None, reason="no C++ toolchain on this host")
@pytest.mark.parametrize(
    "args,why",
    [
        # run path without the engine SDK dies at engine open
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--first", "--last"],
            "built without the Strata engine SDK",
        ),
        # validation gates fire before the SDK check
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--parts", "attn"],
            "--parts requires strata_ls_set_parts",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "0:20", "--hop"],
            "--hop component mode requires the strata_ls patch",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--chan-kv", "kv"],
            "--chan-kv/--chan-kv-in require strata_ls_kv_",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--chan-tok", "t"],
            "--chan-tok/--chan-out2 are component-mode channels",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "1:20",
             "--first"],
            "--first stage must own layer 0",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "5:5",
             "--parts", "mlp"],
            "empty layer range is only legal as a norm-tail stage",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--parts", "norm"],
            "--parts norm requires lo == hi",
        ),
        (
            ["--model", "m", "--session", "s", "--layers", "0:20",
             "--parts", "bogus"],
            "--parts must be all|attn|mlp|norm|shared_expert|routed_experts",
        ),
        (["--model", "m", "--session", "s", "--layers", "bogus"],
         "--layers lo:hi"),
        (["--model", "m", "--session", "s"],
         "required: --model --session --layers"),
        (["--bogus"], "unknown arg"),
    ],
)
def test_every_run_path_refuses_loudly(tmp_path, args, why):
    worker = _protocol_worker(tmp_path)
    r = _run([str(worker), *args])
    assert r.returncode == 1, (r.returncode, r.stderr, args)
    assert why in r.stderr, (why, r.stderr)


def test_wire_flag_constants_match_the_frozen_abi():
    """The python driver's flag words must equal lsp1.h verbatim."""
    src = LSP1_H.read_text()
    expect = {
        "FLAG_END_OF_SESSION": "LSP1_END_OF_SESSION",
        "FLAG_EXPORT_KV": "LSP1_EXPORT_KV",
        "FLAG_VERIFY": "LSP1_VERIFY",
        "FLAG_COMMIT": "LSP1_COMMIT",
        "FLAG_DRAFT": "LSP1_DRAFT",
        "FLAG_RESET": "LSP1_RESET",
    }
    for py_name, c_name in expect.items():
        m = re.search(rf"#define\s+{c_name}\s+(\d+)u", src)
        assert m, f"{c_name} missing from lsp1.h"
        assert getattr(mb, py_name) == int(m.group(1)), (
            f"{py_name}={getattr(mb, py_name)} != {c_name}={m.group(1)}"
        )


def test_gated_residual_wire_width_matches_the_receipt():
    """wire_d = hc*n_embd + n_embd + hc = the [R|bo|inj] handoff row; the
    receipted pack reads 10244 (= 4*2048 + 2048 + 4). A bare n_embd record
    is refused because bo/inj cannot be rebuilt from it."""
    hc = int(os.environ.get("STRATA_HC", "4"))
    n_embd = int(os.environ.get("STRATA_N_EMBD", "2048"))
    assert hc * n_embd + n_embd + hc == WIRE_D
    assert WIRE_D == 10244


# --------------------------------------------------------------------------
# live gate: CUDA host, STRATA_SRC + real pack. Missing inputs fail.
# --------------------------------------------------------------------------


def _live_env() -> dict:
    env = {
        "STRATA_SRC": _need("STRATA_SRC"),
        "MODEL": _need("MODEL"),
        "NATIVE_GGUF": _need("NATIVE_GGUF"),
        "PLE_GGUF": _need("PLE_GGUF"),
    }
    # STRATA_BUILD defaults to $STRATA_SRC/build; it is the dir make links
    # -lstrata_engine -lcudart from. A missing default fails the link step.
    return env


@pytest.fixture(scope="module")
def live_worker():
    """Build the engine-linked worker and prove the bind in its manifest."""
    env = _live_env()
    strata_build = os.environ.get("STRATA_BUILD", "") or os.path.join(
        env["STRATA_SRC"], "build"
    )
    r = _run(
        [
            "make", "-C", str(NATIVE), "ls-worker-strata",
            f"STRATA_SRC={env['STRATA_SRC']}", f"STRATA_BUILD={strata_build}",
        ],
        timeout=3600,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    assert WORKER_BIN.exists(), "make produced no ls-worker-strata"
    m = _manifest(WORKER_BIN)
    assert m["engine_bind"] == "linked", m
    assert m["cap=layer_range"] == "supported"
    assert m["cap=embed"].startswith("supported")
    assert m["cap=lm_head"].startswith("supported")
    return {"bin": str(WORKER_BIN), "env": env}


class _Stage:
    """One live worker stage over fresh LSP1 channels."""

    def __init__(self, session: str, env: dict, layers: str,
                 first: bool, last: bool, wire_d: int, extra=()):
        self.session = session
        os.makedirs(mb.session_dir(session), exist_ok=True)
        self.in_dtype = "u32" if first else "fp32"
        in_shape = (1, N_CTX) if first else (1, N_CTX, wire_d)
        self.out_dtype = "u32" if last else "fp32"
        out_shape = (1, N_CTX) if last else (1, N_CTX, wire_d)
        for name, shape, dt in (
            ("in", in_shape, self.in_dtype),
            ("out", out_shape, self.out_dtype),
        ):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(mb.channel_path(session, name))
            mb.ChannelWriter.create(session, name, shape, dt).close()
        self.in_w = mb.ChannelWriter.attach(session, "in", timeout_s=10.0)
        self.out_r = mb.ChannelReader.open(session, "out", timeout_s=10.0)
        self.ready = f"/tmp/ls-{session}.ready"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.ready)
        cmd = [
            str(WORKER_BIN),
            "--model", env["MODEL"],
            "--native", env["NATIVE_GGUF"],
            "--ple-gguf", env["PLE_GGUF"],
            "--layers", layers,
            "--session", session,
            "--chan-in", "in",
            "--chan-out", "out",
            "--ready-file", self.ready,
            "--n-ctx", str(N_CTX),
        ]
        if first:
            cmd.append("--first")
        if last:
            cmd.append("--last")
        cmd += list(extra)
        log_fd = os.open(
            f"/tmp/ls-{session}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644
        )
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=log_fd, stderr=subprocess.STDOUT
            )
        finally:
            os.close(log_fd)
        deadline = time.time() + 1800.0
        while not os.path.exists(self.ready):
            if self.proc.poll() is not None:
                raise AssertionError(
                    f"worker died during engine open ({session})"
                )
            if time.time() > deadline:
                raise AssertionError(f"worker never wrote ready ({session})")
            time.sleep(0.5)

    def step(self, record_bytes: bytes, shape, flags=0):
        """Send one wire record; return (payload_bytes, shape, flags)."""
        self.in_w.send_frame(record_bytes, tuple(shape), flags)
        return self.recv()

    def send(self, record_bytes: bytes, shape, flags=0):
        self.in_w.send_frame(record_bytes, tuple(shape), flags)

    def recv(self):
        buf, shape, rflags, _end = self.out_r.recv_frame(600_000_000_000)
        if self.proc.poll() is not None:
            raise AssertionError("worker died mid-run")
        return bytes(buf), shape, rflags

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.in_w.close()
        self.out_r.close()


def _tokens(seq):
    return np.asarray(seq, dtype=np.uint32).reshape(1, len(seq))


def _argmax_rows(payload, shape):
    return np.frombuffer(payload, dtype=np.uint32).reshape(shape)


def _decode_full(worker):
    """Whole-model arm: --first --last over one session; greedy decode."""
    env = worker["env"]
    stage = _Stage("strata-live-full", env, f"0:{N_LAYERS}",
                   first=True, last=True, wire_d=WIRE_D)
    out = []
    try:
        payload, shape, _f = stage.step(_tokens(PROMPT).tobytes(),
                                       (1, len(PROMPT)))
        rows = _argmax_rows(payload, shape)
        assert rows.size >= 1, "prompt step produced no argmax"
        out.append(int(rows.reshape(-1)[-1]))
        for _ in range(STEPS - 1):
            nxt = _tokens([out[-1]])
            payload, shape, _f = stage.step(nxt.tobytes(), (1, 1))
            rows = _argmax_rows(payload, shape)
            out.append(int(rows.reshape(-1)[-1]))
    finally:
        stage.stop()
    return out


def _decode_split(worker, reference):
    """2-stage split arm by teacher-forced sequential replay (the receipt's
    method): stage A (--first, 0:K) runs the reference continuation so each
    captured hand-off window sits at the true decode position; stage B
    (--last, K:L) replays the captured frames in a fresh session."""
    env = worker["env"]
    a = _Stage("strata-live-a", env, f"0:{SPLIT}",
               first=True, last=False, wire_d=WIRE_D)
    frames = []
    try:
        feed = [PROMPT] + [[t] for t in reference]
        for ids in feed:
            payload, shape, _f = a.step(_tokens(ids).tobytes(),
                                        (1, len(ids)))
            frames.append((payload, shape))
    finally:
        a.stop()
    b = _Stage("strata-live-b", env, f"{SPLIT}:{N_LAYERS}",
               first=False, last=True, wire_d=WIRE_D)
    out = []
    try:
        for payload, shape in frames:
            rpayload, rshape, _f = b.step(payload, shape)
            rows = _argmax_rows(rpayload, rshape)
            assert rows.size >= 1, "split stage produced no argmax"
            out.append(int(rows.reshape(-1)[-1]))
    finally:
        b.stop()
    return out


def test_live_inputs_exist():
    env = _live_env()
    assert os.path.isdir(env["STRATA_SRC"]), env["STRATA_SRC"]
    strata_build = os.environ.get("STRATA_BUILD", "") or os.path.join(
        env["STRATA_SRC"], "build"
    )
    assert os.path.isdir(strata_build), (
        f"no engine build dir at {strata_build}; set STRATA_BUILD"
    )


def test_full_model_arm_matches_two_stage_split(live_worker):
    full = _decode_full(live_worker)
    assert len(full) == STEPS
    split = _decode_split(live_worker, full)
    assert len(split) >= STEPS
    assert split[:STEPS] == full, (
        "split arm diverged from the whole-model arm: "
        f"full={full} split={split[:STEPS]}"
    )


def _decode_managed(worker, k=3):
    """Managed arm: the pack's NextN head drafts in the worker (--mtp), each
    MANAGED round verifies [anchor, proposals]; two requests split by RESET."""
    env = worker["env"]
    stage = _Stage("strata-live-managed", env, f"0:{N_LAYERS}", first=True, last=True,
                   wire_d=WIRE_D, extra=("--mtp", _need("MTP_RT")))
    answers, offered, accepted = [], 0, 0
    try:
        for _request in range(2):
            stage.send(_tokens([0xFFFFFFFF]).tobytes(), (1, 1), mb.FLAG_RESET | mb.FLAG_COMMIT)
            payload, shape, _f = stage.step(_tokens(PROMPT).tobytes(), (1, len(PROMPT)))
            out = [int(_argmax_rows(payload, shape).reshape(-1)[-1])]
            while len(out) < STEPS:
                payload, shape, flags = stage.step(_tokens([out[-1], k]).tobytes(), (1, 2), mb.FLAG_MANAGED)
                assert flags & mb.FLAG_MANAGED_DONE == mb.FLAG_MANAGED_DONE, flags
                out += [int(t) for t in _argmax_rows(payload, shape).reshape(-1)]
                spayload, _s, _sf = stage.recv()
                stats = np.frombuffer(spayload, dtype=np.uint32)
                assert stats[1] <= stats[0] <= k and stats[2] == stats[0] + 1, stats
                offered += int(stats[0])
                accepted += int(stats[1])
            answers.append(out[:STEPS])
    finally:
        stage.stop()
    return answers, offered, accepted


def test_managed_rounds_match_the_whole_model_arm(live_worker):
    full = _decode_full(live_worker)
    (first, second), offered, accepted = _decode_managed(live_worker)
    assert first == full and second == full, f"full={full} managed={first} after reset={second}"
    assert offered > 0 and 0 <= accepted <= offered, (accepted, offered)


def test_split_output_matches_stock_golden(live_worker):
    golden_path = _need("STRATA_GOLDEN")
    golden = [
        int(t)
        for t in Path(golden_path).read_text().split()
    ]
    assert len(golden) >= STEPS, (
        f"golden carries {len(golden)} ids, needs {STEPS}"
    )
    split = _decode_split(live_worker, golden[:STEPS])
    assert split[:STEPS] == golden[:STEPS], (
        "split arm diverged from the stock driver: "
        f"golden={golden[:STEPS]} split={split[:STEPS]}"
    )
