"""Live, public HTTP gate; no model, worker, tokenizer or vision backend is mocked.

Start this checkout with the Compact .strata pack and a local vision handoff.
Run against an isolated instance (stats deltas are process-wide):

    STRATA_CHAT_PORT=18092 pytest -q layer-splice/tests/test_strata_chat_live.py

Passing the file explicitly requires a real endpoint. Collection of the ordinary
CPU suite skips *_live.py. This test never starts, replaces or stops a service.
"""
import base64
import http.client
import json
import os
import secrets
import struct
import zlib
from contextlib import contextmanager

import pytest


@contextmanager
def request(path, payload=None):
    port = os.environ.get("STRATA_CHAT_PORT")
    assert port, "set STRATA_CHAT_PORT for the isolated managed Compact .strata instance"
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=120)
    try:
        conn.request("POST" if payload is not None else "GET", "/v1/" + path,
                     body=json.dumps(payload).encode() if payload is not None else None,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200, (response.status, response.read(2048))
        yield response
    finally:
        conn.close()


def get(path):
    with request(path) as response:
        return json.load(response)


@pytest.fixture(scope="module")
def model():
    stats = get("splice/stats")
    assert stats["mode"] == "managed-decode" and stats["engine"] == "strata", stats
    models = get("models")["data"]
    assert len(models) == 1, models
    return models[0]["id"]


def completion(model, messages, stream, **extra):
    payload = dict(model=model, messages=messages, temperature=0, max_tokens=1024,
                   stream=stream, **extra)
    with request("chat/completions", payload) as response:
        if not stream:
            choice = json.load(response)["choices"][0]
            return choice["message"], choice["finish_reason"]
        assert response.headers.get_content_type() == "text/event-stream"
        msg = {"role": "assistant", "content": "", "reasoning_content": ""}
        calls = {}
        finish, done = None, False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                assert not done and finish is not None
                done = True
                continue
            assert not done
            event = json.loads(data)
            assert "error" not in event, event
            if not event["choices"]:  # optional usage-only trailer
                continue
            choice = event["choices"][0]
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                msg[key] += delta.get(key) or ""
            for piece in delta.get("tool_calls") or []:
                call = calls.setdefault(piece["index"], {"id": "", "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                call["id"] += piece.get("id") or ""
                for key in ("name", "arguments"):
                    call["function"][key] += piece.get("function", {}).get(key) or ""
            if choice.get("finish_reason") is not None:
                assert finish is None
                finish = choice["finish_reason"]
        assert done
        if calls:
            assert sorted(calls) == list(range(len(calls)))
            msg["tool_calls"] = [calls[i] for i in range(len(calls))]
        return msg, finish


@pytest.mark.parametrize("stream", [False, True])
def test_agent_tool_loop(model, stream):
    tool = {"type": "function", "function": {"name": "get_parcel_code",
            "description": "Return the current verification code for the parcel number.",
            "parameters": {"type": "object", "properties": {"parcel": {"type": "integer"}},
                           "required": ["parcel"]}}}
    messages = [{"role": "user", "content": "Call get_parcel_code for parcel 37. "
                 "After the tool responds, answer with its verification code and nothing else."}]
    before = get("splice/stats")
    assistant, reason = completion(model, messages, stream, tools=[tool],
                                   chat_template_kwargs={"enable_thinking": False})
    assert reason == "tool_calls" and len(assistant["tool_calls"]) == 1
    call, = assistant["tool_calls"]
    assert call["type"] == "function" and call["id"] and call["function"]["name"] == "get_parcel_code"
    assert json.loads(call["function"]["arguments"]) == {"parcel": 37}
    assert "<tool_call>" not in (assistant.get("content") or "")
    code = secrets.token_hex(5)  # Never present in the prompt before the tool returns.
    messages += [assistant, {"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps({"verification_code": code})}]
    answer, reason = completion(model, messages, stream, tools=[tool], reasoning_effort="none")
    assert reason == "stop" and code in answer["content"] and not answer.get("tool_calls")
    after = get("splice/stats")
    assert after["requests"] >= before["requests"] + 2
    assert after["spec"]["offered"] > before["spec"]["offered"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kwargs,thinking", [({}, True), ({"reasoning_effort": "none"}, False),
                         ({"chat_template_kwargs": {"enable_thinking": False}}, False)])
def test_reasoning_controls(model, stream, kwargs, thinking):
    msg, reason = completion(model, [{"role": "user", "content": "What is 7 times 13? Answer in digits."}],
                             stream, **kwargs)
    assert reason == "stop" and "91" in msg["content"]
    assert "<think>" not in msg["content"] and "</think>" not in msg["content"]
    assert bool((msg.get("reasoning_content") or "").strip()) is thinking


def color_image(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    width = 128
    image = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, width, 8, 2, 0, 0, 0))
             + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * width) * width)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


@pytest.mark.parametrize("stream", [False, True])
def test_image_grounding(model, stream):
    # Identical text, opposite answers: dropping the image cannot pass both.
    for color, rgb in [("blue", (0, 0, 255)), ("red", (255, 0, 0))]:
        parts = [{"type": "text", "text": "Is the swatch red or blue? Answer with one word."},
                 {"type": "image_url", "image_url": {"url": color_image(rgb)}}]
        msg, reason = completion(model, [{"role": "user", "content": parts}], stream)
        assert reason == "stop" and msg["content"].strip().lower().strip(".") == color
