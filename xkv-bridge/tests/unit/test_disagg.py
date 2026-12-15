import runpy
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from conftest import EchoDecoder, prefill_server

from xkv import service
from xkv.tensor import Q8_0

disagg = runpy.run_path(str(Path(__file__).parents[2] / "tools" / "xkv_disagg.py"))


def _rows(pairs):
    return [{"n_tokens": n, "remote_ready_s": r, "local_ready_s": loc} for n, (r, loc) in pairs]


@pytest.mark.parametrize(
    ("pairs", "want"),
    [
        ([(64, (2.0, 1.0)), (128, (2.0, 3.0)), (256, (2.0, 6.0))], 128),
        ([(64, (0.5, 1.0)), (128, (2.0, 1.5)), (256, (2.0, 6.0))], 256),
        ([(64, (0.5, 1.0)), (128, (0.6, 1.5))], 64),
        ([(64, (2.0, 1.0)), (128, (2.0, 1.5))], None),
        ([(64, (1.0, 1.0)), (128, (2.0, 2.0))], None),
    ],
)
def test_crossover_is_where_remote_stays_faster_for_every_longer_prompt(pairs, want):
    assert disagg["_crossover"](_rows(pairs), "remote", "ready_s") == want


@pytest.mark.parametrize("n_gen", [0, 1])
def test_sweep_refuses_a_run_without_a_second_token(n_gen):
    with pytest.raises(ValueError, match="n_gen"):
        disagg["sweep"](None, "prompts", 1, n_gen)


@contextmanager
def _service(*allowed):
    srv = service.Service(("127.0.0.1", 0), EchoDecoder(), "echo", allow_prefill=allowed,
                          require_admission=False)
    t = threading.Thread(target=srv.serve_forever)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=10)


def test_service_sweep_posts_alternating_runs_and_summarizes(tmp_path, prefill_node):
    engine, (host, port) = prefill_node
    prompts = tmp_path / "prompts.npz"
    np.savez(prompts, n5=np.arange(5, dtype=np.uint32))
    with _service((host, port)) as url:
        receipt = disagg["sweep"](disagg["service_run"](url, {"remote": f"{host}:{port}"}), str(prompts), 2, 3)
    assert len(engine.requests) == 3  # warm-up + 2 repeats
    (row,) = receipt["summary"]["rows"]
    assert row["n_tokens"] == 5 and row["runs"] == 2 and row["remote_token_exact_runs"] == 0
    for r in receipt["runs"]:
        assert r["remote"]["path"] == "remote" and r["local"]["path"] == "local"
        assert r["remote"]["first_difference"] == 0
        assert r["remote"]["timings"]["client_s"] >= r["remote"]["timings"]["total_s"]


def test_sweep_over_two_prefill_nodes_rotates_every_path_through_every_slot(tmp_path):
    prompts = tmp_path / "prompts.npz"
    np.savez(prompts, n5=np.arange(5, dtype=np.uint32))
    with prefill_server(tmp_path) as (a, a_addr), prefill_server(tmp_path, 22, encoding=Q8_0) as (b, b_addr):
        prefills = disagg["_prefills"](f"f16={a_addr[0]}:{a_addr[1]},q8_0={b_addr[0]}:{b_addr[1]}")
        with _service(a_addr, b_addr) as url:
            post, order = disagg["service_run"](url, prefills), []
            logged = lambda k, t, n: order.append(k) or post(k, t, n)  # noqa: E731
            receipt = disagg["sweep"](logged, str(prompts), 3, 3, ("f16", "q8_0"))
    assert len(a.requests) == len(b.requests) == 4  # warm-up + 3 repeats
    assert order[3:] == ["f16", "q8_0", "local", "q8_0", "local", "f16", "local", "f16", "q8_0"]
    (row,) = receipt["summary"]["rows"]
    assert row["f16_token_exact_runs"] == row["q8_0_token_exact_runs"] == 0


def test_prefill_argument_names_one_or_several_nodes():
    assert disagg["_prefills"]("h:1") == {"remote": "h:1"}
    assert disagg["_prefills"]("f16=h:1,q8_0=[::1]:2") == {"f16": "h:1", "q8_0": "[::1]:2"}


def test_first_difference():
    from xkv import node

    assert node.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert node.first_difference([1, 2, 3], [1, 5, 3]) == 1


def test_projection_swaps_only_the_kv_stream_and_respects_the_software_rate(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        '{"num_hidden_layers": 2, "num_key_value_heads": 1, "hidden_size": 64, "num_attention_heads": 2,'
        ' "rope_theta": 10000.0}'
    )
    rows = [
        {"n_tokens": 1024, "remote_ready_s": 3.0, "remote_stream_s": 2.0, "local_ready_s": 2.5},
        {"n_tokens": 4096, "remote_ready_s": 9.0, "remote_stream_s": 8.0, "local_ready_s": 10.0},
    ]
    fast = disagg["project"]({"summary": {"rows": rows}}, str(config), 1000.0)
    for key in ("10GbE", "100GbE"):
        for want, got in zip(rows, fast[key]["rows"], strict=True):
            assert got["remote_ready_s"] == pytest.approx(
                want["remote_ready_s"] - want["remote_stream_s"] + got["transfer_s"]
            )
        assert fast[key]["ready_crossover_tokens"] == 1024
    slow = disagg["project"]({"summary": {"rows": rows}}, str(config), 1e-6)
    got = slow["100GbE"]["rows"][0]
    assert got["transfer_s"] == pytest.approx(got["stream_bytes"] / (1e-6 * 2**30))
    assert slow["100GbE"]["ready_crossover_tokens"] is None


def test_projection_of_a_named_q8_0_path_uses_its_medians_and_its_kv_bytes(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        '{"num_hidden_layers": 2, "num_key_value_heads": 1, "hidden_size": 64, "num_attention_heads": 2,'
        ' "rope_theta": 10000.0}'
    )
    row = {
        "n_tokens": 4096,
        "q8_0_ready_s": 5.0,
        "q8_0_stream_s": 3.0,
        "f16_ready_s": 9.0,
        "f16_stream_s": 8.0,
        "local_ready_s": 10.0,
    }
    receipt = {"summary": {"rows": [row]}}
    f16 = disagg["project"](receipt, str(config), 1000.0, "f16", "f16")["100GbE"]["rows"][0]
    q8 = disagg["project"](receipt, str(config), 1000.0, "q8_0", "q8_0")["100GbE"]["rows"][0]
    assert q8["remote_ready_s"] == pytest.approx(2.0 + q8["transfer_s"])
    assert f16["remote_ready_s"] == pytest.approx(1.0 + f16["transfer_s"])
    kv_elems = 2 * 2 * 4096 * 32
    assert f16["stream_bytes"] - q8["stream_bytes"] == pytest.approx(kv_elems * (2 - 34 / 32), rel=0.01)
