"""worker_omlx against the frozen worker contract, without an engine.

The oMLX engine needs Apple Silicon. Everything here is the part of the
worker that does not: the argv every adapter builds, who owns the channels,
which request flags it answers, and what it says it can do.
"""
import collections
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import numpy as np
import pytest

from layersplice import adapters, lsp1py, mailbox, worker_omlx

WORKER = Path(worker_omlx.__file__)


def _frozen_argv(**kwargs):
    """The argv adapters.foreign_cmd builds for a worker script, minus [python, script]."""
    argv, _ = adapters.foreign_cmd(
        "mlx-lm", model="/m", session="s", chan_in="in", chan_out="out", ready="/tmp/r", **kwargs)
    return argv[2:]


def test_the_frozen_whole_model_argv_parses():
    args = worker_omlx.parse_args(_frozen_argv(layers="0:28", first=True, last=True))
    assert (args.model, args.session, args.chan_in, args.chan_out) == ("/m", "s", "in", "out")
    assert args.ready_file == "/tmp/r"
    assert args.n_layers == 28


def test_the_standalone_gate_argv_still_parses():
    args = worker_omlx.parse_args(["--model", "/m", "--session", "s", "--chan-in", "in", "--chan-out", "out"])
    assert args.n_layers is None


@pytest.mark.parametrize(("kwargs", "why"), [
    (dict(layers="4:28", first=True, last=True), "whole model"),   # a layer range
    (dict(layers="0:14", first=True), "whole model"),              # a first stage that is not last
    (dict(layers="0:28", last=True), "whole model"),               # hidden-state input
    (dict(layers="0:28", first=True, last=True, parts="attn"), "whole model"),
    (dict(layers="0:28", first=True, last=True, hop=True, chan_hop_in="h"), "unrecognized arguments"),
])
def test_anything_but_the_whole_model_is_refused_before_the_engine_loads(kwargs, why, capsys):
    with pytest.raises(SystemExit) as stop:
        worker_omlx.parse_args(_frozen_argv(**kwargs))
    assert stop.value.code == 2
    assert why in capsys.readouterr().err


def test_capabilities_are_printed_without_an_engine():
    out = subprocess.run([sys.executable, str(WORKER), "--capabilities"], check=True,
                         capture_output=True, text=True, timeout=120).stdout
    man = json.loads(out)
    assert man["engine"] == "omlx" and man["worker"] == "worker_omlx.py"
    cuts = man["cut_points"]
    assert {"embed", "lm_head", "sample", "kv_export", "kv_import", "commit"} <= cuts.keys()
    # Whole-model only: it must not advertise a seam it refuses.
    assert not {"layer_range", "attn", "mlp", "hop", "shared_expert", "routed_experts"} & cuts.keys()
    # No managed-decode receipt exists for oMLX, so neither half is claimed (#12960).
    assert cuts["draft"] is False and cuts["verify"] is False
    assert man["wire_ops"] == ["COMMIT", "DRAFT", "EXPORT_KV", "RESET", "SEND_LOGITS", "VERIFY"]
    assert "SEND_LOGITS" not in man["refused_flags"] and "NEXT_COMPANION" in man["refused_flags"]


def _bare_worker(session, **over):
    """A Worker with no engine: only what _open_channels reads."""
    worker = worker_omlx.Worker.__new__(worker_omlx.Worker)
    worker.args = worker_omlx.parse_args(
        ["--model", "/m", "--session", session, "--chan-in", "in", "--chan-out", "out",
         "--out-capacity", "8192", *[str(x) for kv in over.items() for x in kv]])
    return worker


@pytest.fixture
def session():
    sid = f"t-omlx-{uuid.uuid4().hex[:8]}"
    yield sid
    mailbox.destroy(sid)


def test_a_driver_created_output_channel_is_attached_not_recreated(session):
    os.makedirs(lsp1py.session_dir(session), exist_ok=True)
    driver = lsp1py.Channel.create(lsp1py.channel_path(session, "out"), "out", 4096, lsp1py.LSP1_DTYPE_U32, 3)
    worker = _bare_worker(session)
    worker._open_channels()
    assert worker.out.capacity == driver.capacity == 4096  # the driver's channel, not an 8192-byte new one
    worker_omlx._send(worker.out, np.array([[[7], [9]]]), flags=worker_omlx.VERIFY)
    data, shape, flags = driver.consume(5.0)
    assert (np.frombuffer(data, np.uint32).tolist(), tuple(shape), flags) == ([7, 9], (1, 2, 1), worker_omlx.VERIFY)


def test_without_a_driver_channel_the_worker_creates_its_own(session):
    worker = _bare_worker(session)
    worker._open_channels()
    assert worker.out.capacity == 8192
    reader = lsp1py.Channel.attach(session, "out", timeout_s=5.0)
    worker_omlx._send(worker.out, np.array([[[3]]]))
    assert np.frombuffer(reader.consume(5.0)[0], np.uint32).tolist() == [3]


def test_a_door_control_record_with_a_trailing_zero_dim_parses(session):
    """splice-core sends one-id records as {1,1,0}; the C consumer ignores zero dims, so must we."""
    os.makedirs(lsp1py.session_dir(session), exist_ok=True)
    door = lsp1py.Channel.create(lsp1py.channel_path(session, "in"), "in", 4096, lsp1py.LSP1_DTYPE_U32, 3)
    door.produce(np.array([3], np.uint32).tobytes(), (1, 1, 0), flags=worker_omlx.COMMIT)
    arr, flags, end = worker_omlx._recv(lsp1py.Channel.attach(session, "in", timeout_s=5.0), 5.0)
    assert (arr.reshape(-1).tolist(), flags, end) == ([3], worker_omlx.COMMIT, False)


def test_send_logits_follows_each_argmax_record_with_its_fp16_record(session):
    """The door's steered path asks VERIFY|SEND_LOGITS every round: per-row top-2
    gaps [1,S] after a verify, the full fp16 row [1,1,V] after a plain step."""
    os.makedirs(lsp1py.session_dir(session), exist_ok=True)
    door_in = lsp1py.Channel.create(lsp1py.channel_path(session, "in"), "in", 4096, lsp1py.LSP1_DTYPE_U32, 3)
    door_out = lsp1py.Channel.create(lsp1py.channel_path(session, "out"), "out", 4096, lsp1py.LSP1_DTYPE_U32, 3)
    worker = _bare_worker(session)
    worker._open_channels()
    worker.kv_in, worker.stop_ids, worker.verify_snap = None, set(), None
    worker.counters = collections.Counter()
    worker.base, worker.ids = 0, []
    worker._snapshot_all = lambda: None
    vocab = np.arange(6, dtype=np.float16)

    def ingest(ids, logits=""):
        extra = {"": None, "gaps": np.full((1, len(ids)), 0.5, np.float16), "row": vocab.reshape(1, 1, -1)}
        return np.asarray(ids, np.uint32) + 1, extra[logits]
    worker._ingest = ingest
    send_logits = lsp1py.LSP1_SEND_LOGITS
    serving = threading.Thread(target=worker.serve, daemon=True)  # one-slot mailboxes: run beside the door
    serving.start()
    door_in.produce(np.array([5, 6, 7], np.uint32).tobytes(), (1, 3, 1), flags=worker_omlx.VERIFY | send_logits)
    door_in.produce(np.array([8], np.uint32).tobytes(), (1, 1, 0), flags=send_logits, end=True)
    top, gaps, plain, row = [door_out.consume(5.0) for _ in range(4)]
    serving.join(5.0)
    assert not serving.is_alive()
    assert (np.frombuffer(top[0], np.uint32).tolist(), tuple(top[1]), top[2]) == (
        [6, 7, 8], (1, 3, 1), worker_omlx.VERIFY | send_logits)
    # fp16 records on a u32 slot: the door reads shape-many halves, as here.
    assert (np.frombuffer(gaps[0], np.float16)[:3].tolist(), tuple(gaps[1])[:2]) == ([0.5] * 3, (1, 3))
    assert (np.frombuffer(plain[0], np.uint32).tolist(), plain[2] & 0xFFFF) == ([9], send_logits | 1)
    assert (np.frombuffer(row[0], np.float16)[:6].tolist(), tuple(row[1])) == (vocab.tolist(), (1, 1, 6))


def test_replies_carry_only_the_ops_the_worker_implements():
    hints = lsp1py.LSP1_VERIFY | 0x20000000 | 0x40000000 | 256  # VERIFY_PREFIX, VERIFY_STABLE, WANT_PIECES
    top = np.array([[[5], [2], [9]]])
    # Request bits 16..31 would land on the EOG ordinal the driver reads there.
    assert worker_omlx._reply_flags(hints, top, {9}) == lsp1py.LSP1_VERIFY | (3 << 16)
    assert worker_omlx._reply_flags(hints, top, set()) == lsp1py.LSP1_VERIFY
    assert worker_omlx._reply_flags(lsp1py.LSP1_DRAFT | 0x80000000 | 1024, top, {5}) == lsp1py.LSP1_DRAFT | (1 << 16)


@pytest.mark.parametrize("flag", [64, 16384, 0x20000, 0x40000, 0x80000])
def test_a_request_that_needs_an_answer_the_worker_cannot_give_is_refused(flag):
    with pytest.raises(RuntimeError, match="does not implement"):
        worker_omlx._refuse_unanswerable(lsp1py.LSP1_VERIFY | flag)


def test_requests_the_worker_can_answer_or_decline_pass():
    for flags in (0, lsp1py.LSP1_VERIFY, lsp1py.LSP1_VERIFY | lsp1py.LSP1_SEND_LOGITS,
                  lsp1py.LSP1_SEND_LOGITS, lsp1py.LSP1_DRAFT | 1024, lsp1py.LSP1_EXPORT_KV | 256,
                  lsp1py.LSP1_COMMIT | lsp1py.LSP1_RESET, lsp1py.LSP1_VERIFY | 0x20000000 | 0x40000000):
        worker_omlx._refuse_unanswerable(flags)
