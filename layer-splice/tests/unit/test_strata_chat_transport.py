"""Real managed-door HTTP + tokenizer; replay chosen token IDs instead of loading GPU weights."""
import http.client
import json
import socket
import struct
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from layersplice import mailbox as mb
from layersplice.strata_tokenizer_srv import StrataTokenizer, _build_byte_tables, _ThreadingServer, make_handler

CORE = Path(__file__).resolve().parents[2] / "native/splice-core/zig-out/bin/splice-core"


def _supports_strata_chat() -> bool:
    # A zig-out binary that predates the chat transport exits on
    # "unknown arg --strata-chat"; probe it so a stale build skips instead
    # of failing both cases.
    probe = subprocess.run([CORE, "serve", "--strata-chat", "--probe-unknown-arg"],
                           capture_output=True, text=True, timeout=15)
    return "--strata-chat" not in probe.stderr


pytestmark = [
    pytest.mark.skipif(not CORE.is_file(), reason="build splice-core before the wire gate"),
    pytest.mark.skipif(CORE.is_file() and not _supports_strata_chat(),
                       reason="rebuild splice-core: this zig-out binary predates --strata-chat"),
]
TOOL = {"type": "function", "function": {"name": "read_code", "parameters": {"type": "object"}}}
CALL = "<tool_call>\n<function=read_code>\n</function>\n</tool_call>"


def wait_listening(port: int, proc: subprocess.Popen, timeout: float = 15.0) -> None:
    """Block until the door's port accepts a TCP connection.

    Popen returns before the child has bound --listen; under CI load the
    first POST can race the bind and take ConnectionRefused. A dead child
    fails fast with its exit code instead of a bare refused connect."""
    end = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"splice-core exited rc={proc.returncode} before listening")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.05)


def complete(port, body, stream):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=12)) as conn:
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=stream, max_tokens=200)),
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200, r.read()
        if not stream:
            c = json.load(r)["choices"][0]
            return c["message"], c["finish_reason"]
        frames = [line[5:].strip() for line in r if line.startswith(b"data:")]
        assert frames.pop() == b"[DONE]"
        msg, reason = {"role": "assistant", "content": "", "reasoning_content": ""}, None
        for frame in frames:
            c = json.loads(frame)["choices"][0]
            d = c["delta"]
            for key in ("content", "reasoning_content"):
                msg[key] += d.get(key) or ""
            if "tool_calls" in d:
                msg["tool_calls"] = d["tool_calls"]
                assert d["tool_calls"][0]["index"] == 0
            reason = c["finish_reason"] or reason
        return msg, reason


@pytest.mark.parametrize("stream", [False, True])
def test_two_turn_http_wire(tmp_path, stream):
    enc, _ = _build_byte_tables()
    file = tmp_path / "tokenizer.json"
    # Without a ByteLevel decoder, tokenizers joins the synthetic byte tokens with spaces.
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    file.write_text(json.dumps({
        "pre_tokenizer": byte_level, "decoder": byte_level,
        "model": {"type": "BPE", "vocab": {c: i for i, c in enc.items()}, "merges": []},
        "added_tokens": [],
    }))
    tok = StrataTokenizer(file)
    sess = "q4-http-" + uuid.uuid4().hex[:12]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    srv = _ThreadingServer(("127.0.0.1", 0), make_handler(tok))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    proc = subprocess.Popen([CORE, "serve", "--session", sess, "--listen", f"127.0.0.1:{port}",
                             "--chans", "drv2a:u32:1x4096;b2drv:u32:1x32", "--metacontroller", "off",
                             "--strata-chat", "--timeout", "8", "--template-url", base + "/apply-template",
                             "--detokenize-url", base + "/detokenize", "--tokenize-url", base + "/tokenize"])
    wait_listening(port, proc)
    try:
        with closing(mb.ChannelReader.open(sess, "drv2a", timeout_s=5)) as incoming, \
             closing(mb.ChannelWriter.attach(sess, "b2drv", timeout_s=5)) as outgoing:
            def replay(response):
                prompt = None
                for token in [*response.encode(), 0]:
                    while True:
                        data, _, flags, _ = incoming.recv_frame(5_000_000_000)
                        if not flags & mb.FLAG_COMMIT:
                            break
                    if prompt is None:
                        prompt = tok.detokenize([x[0] for x in struct.iter_unpack("=I", data)])
                    # Production workers return inline UTF-8 pieces; split every delimiter byte.
                    piece = struct.pack("=II64s", token, 1, bytes([token]))
                    outgoing.send_frame(piece, (1, 1, 18), 512 | (0 if token else 1 << 16), 5_000_000_000)
                return prompt

            with ThreadPoolExecutor(max_workers=1) as pool:
                messages = [{"role": "user", "content": "Read the code"}]
                first = pool.submit(replay, "inspect</think>" + CALL)
                msg, reason = complete(port, {"messages": messages, "tools": [TOOL]}, stream)
                assert "read_code" in first.result() and reason == "tool_calls"
                assert msg["reasoning_content"] == "inspect" and not msg["content"]
                call, = msg["tool_calls"]
                assert json.loads(call["function"]["arguments"]) == {} and call["id"]
                messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": "code: 419"}])
                second = pool.submit(replay, "consider</think>419")
                answer, reason = complete(port, {"messages": messages}, stream)
                prompt = second.result()
                assert CALL in prompt and "<|im_start|>tool\ncode: 419" in prompt
                assert reason == "stop" and answer["content"] == "419" and answer["reasoning_content"] == "consider"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        srv.shutdown()
        srv.server_close()
        th.join()
        mb.destroy(sess)
