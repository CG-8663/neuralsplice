"""Unit tests for .strata managed-decode wiring (strata-q4 worker + tokenizer + CLI)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from layersplice import adapters, auto_router, splice_cli
from layersplice.strata_tokenizer_srv import StrataTokenizer, _ThreadingServer, make_handler


def _make_fake_strata(tmp_path: Path) -> Path:
    pack = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    pack.write_bytes(b"STRATA\x00\x01" + b"\x00" * 64)
    return pack


def _make_fake_tokenizer(tmp_path: Path) -> Path:
    tok = tmp_path / "tokenizer.json"
    data = {
        "model": {
            "vocab": {
                "h": 0,
                "e": 1,
                "l": 2,
                "o": 3,
                "he": 4,
                "ll": 5,
                "hello": 6,
                "\u0120": 7,
                "w": 8,
                "r": 9,
                "d": 10,
                "\u0120w": 11,
                "\u0120world": 12,
                "or": 13,
                "ld": 14,
                "orld": 15,
                "_": 16,
                "k": 17,
                "_k": 18,
            },
            "merges": [
                ["h", "e"],
                ["l", "l"],
                ["he", "ll"],
                ["hell", "o"],
                ["o", "r"],
                ["l", "d"],
                ["or", "ld"],
                ["\u0120", "w"],
                ["\u0120w", "orld"],
                ["_", "k"],
            ],
        },
        "added_tokens": [
            {"id": 19, "content": "<|endoftext|>"},
            {"id": 20, "content": "<|im_start|>"},
            {"id": 21, "content": "<|im_end|>"},
            {"id": 22, "content": "<think>"},
        ],
    }
    data["model"]["vocab"]["hell"] = 23
    tok.write_text(json.dumps(data), encoding="utf-8")
    return tok


def test_profile_strata_and_route(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    prof = auto_router.profile_model(str(pack))
    assert prof.fmt == "strata"
    assert prof.arch == "qwen4exp"
    assert prof.n_layers == 40
    assert prof.is_moe is True

    bad = tmp_path / "bad.strata"
    bad.write_bytes(b"NOTSTRATA")
    with pytest.raises(ValueError, match="not a .strata file"):
        auto_router.profile_strata(str(bad))

    avail = {
        "strata-q4": {
            "bin": "/fake/ls-worker-strata-q4",
            "verify": True,
            "strata": True,
            "spawnable": True,
            "gguf": False,
            "gpu": True,
            "split": False,
        }
    }
    route = auto_router.decide(prof, avail)
    assert route.engine == "strata-q4"
    assert route.mode == "monolith"
    assert "strata-q4" in adapters.SPECS


def test_strata_door_cmd_defaults_managed_decode_zero_env(tmp_path: Path):
    pack = _make_fake_strata(tmp_path)
    tok = _make_fake_tokenizer(tmp_path)
    prof = auto_router.profile_model(str(pack))
    route = auto_router.Route(
        mode="monolith",
        engine="strata-q4",
        serve={"in": "drv2a", "out": "b2drv"},
        verify=True,
    )
    plan = {
        "session": "s123",
        "channels": [
            {"name": "drv2a", "dtype": "u32", "shape": [1, 8192]},
            {"name": "b2drv", "dtype": "u32", "shape": [1, 1, 248320]},
        ],
        "stages": [
            {
                "argv": ["/fake/ls-worker-strata-q4", "--model", str(pack), "--tokenizer", str(tok)],
                "env": {},
                "engine": "strata-q4",
            }
        ],
    }
    args = SimpleNamespace(
        model=str(pack),
        port=18192,
        metacontroller="online",
        timeout=300,
        respawn_wait=120.0,
        n_ctx=8192,
        spec_k=0,
        draft_spec="",
        draft_model="",
        mc_state="",
        meta_trace="",
        component_profile="",
        router_state="",
        host_profile="",
        meta_weights="",
        tokenizer_url="",
        meta_max_k=None,
        tier2_shm="",
        no_tokenizer=False,
        splice_only=False,
        hot_experts=0,
    )
    cmd = splice_cli.build_door_cmd("/fake/splice-core", plan, route, args, tok_port=18193)
    assert "--managed-decode" in cmd
    assert cmd[cmd.index("--engine") + 1] == "strata"
    assert cmd[cmd.index("--spec-k") + 1] == "7"
    assert cmd[cmd.index("--metacontroller") + 1] == "off"
    assert cmd[cmd.index("--tokenize-url") + 1] == "http://127.0.0.1:18193/tokenize"
    assert splice_cli.native_commands(args) == []


def test_strata_tokenizer_bpe_and_http(tmp_path: Path):
    tok_path = _make_fake_tokenizer(tmp_path)
    tok = StrataTokenizer(tok_path)
    # Force pure-Python path for deterministic test coverage
    tok._hf = None
    assert tok.eog == [19, 21]
    ids = tok.tokenize("<|im_start|>hello world_k<|im_end|>")
    assert ids == [20, 6, 12, 18, 21]
    assert tok.detokenize(ids) == "<|im_start|>hello world_k<|im_end|>"
    prompt = tok.apply_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=True)
    assert prompt == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"

    srv = _ThreadingServer(("127.0.0.1", 0), make_handler(tok))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert json.loads(r.read()) == {"status": "ok"}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/vocab") as r:
            v = json.loads(r.read())
            assert v["eog"] == [19, 21]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"content": "hello world"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read()) == {"tokens": [6, 12]}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/detokenize",
            data=json.dumps({"tokens": [6, 12]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read()) == {"content": "hello world"}
    finally:
        srv.shutdown()
        srv.server_close()
