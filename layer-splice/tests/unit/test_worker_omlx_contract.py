"""worker_omlx against the frozen worker contract, without an engine.

The oMLX engine needs Apple Silicon. Everything here is the part of the
worker that does not: the argv every adapter builds, who owns the channels,
which request flags it answers, and what it says it can do.
"""
import json
import os
import subprocess
import sys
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
    assert man["wire_ops"] == ["COMMIT", "DRAFT", "EXPORT_KV", "RESET", "VERIFY"]
    assert "SEND_LOGITS" in man["refused_flags"]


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


def test_replies_carry_only_the_ops_the_worker_implements():
    hints = lsp1py.LSP1_VERIFY | 0x20000000 | 0x40000000 | 256  # VERIFY_PREFIX, VERIFY_STABLE, WANT_PIECES
    top = np.array([[[5], [2], [9]]])
    # Request bits 16..31 would land on the EOG ordinal the driver reads there.
    assert worker_omlx._reply_flags(hints, top, {9}) == lsp1py.LSP1_VERIFY | (3 << 16)
    assert worker_omlx._reply_flags(hints, top, set()) == lsp1py.LSP1_VERIFY
    assert worker_omlx._reply_flags(lsp1py.LSP1_DRAFT | 0x80000000 | 1024, top, {5}) == lsp1py.LSP1_DRAFT | (1 << 16)


@pytest.mark.parametrize("flag", [lsp1py.LSP1_SEND_LOGITS, 64, 16384, 0x20000, 0x40000, 0x80000])
def test_a_request_that_needs_an_answer_the_worker_cannot_give_is_refused(flag):
    with pytest.raises(RuntimeError, match="does not implement"):
        worker_omlx._refuse_unanswerable(lsp1py.LSP1_VERIFY | flag)


def test_requests_the_worker_can_answer_or_decline_pass():
    for flags in (0, lsp1py.LSP1_VERIFY, lsp1py.LSP1_DRAFT | 1024, lsp1py.LSP1_EXPORT_KV | 256,
                  lsp1py.LSP1_COMMIT | lsp1py.LSP1_RESET, lsp1py.LSP1_VERIFY | 0x20000000 | 0x40000000):
        worker_omlx._refuse_unanswerable(flags)
