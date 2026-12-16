"""A chat client's defaults against managed decode, beside llama-server on the same model.

From native/, after building llama-server, ls-worker-llamacpp, ls-tokenizer and splice-core:

    python3 test_door_beta_live.py LLAMA_SERVER MODEL.gguf [MODEL.gguf ...]

Per model, on CPU with a 512-token context:
- greedy chat: the door's prompt carries the model's BOS exactly when llama-server's does
  (Llama, Gemma and Mistral add one, Qwen does not), and both answer the same text;
- temperature and top_p: the door samples on the target alone instead of answering 400,
  a seed replays its draws, streaming matches buffered, no draft is offered, and the
  greedy answer is unchanged afterwards;
- values outside OpenAI's ranges are still a 400.
"""
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

N_CTX = 512
ASK = [{"role": "user", "content": "Name three colors of the rainbow. /no_think"}]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def post(url, body, expect=200):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            assert expect == 200, (expect, r.read())
            return json.load(r)
    except urllib.error.HTTPError as e:
        reply = e.read()
        assert e.code == expect, (e.code, reply)
        return json.loads(reply)


def stream(url, body) -> list[dict]:
    req = urllib.request.Request(url, json.dumps(dict(body, stream=True)).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        frames = [line[6:].strip() for line in r if line.startswith(b"data: ")]
    assert frames.pop() == b"[DONE]"
    return [json.loads(frame) for frame in frames]


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def wait_ready(proc, url, key, deadline_s=180):
    deadline = time.monotonic() + deadline_s
    while True:
        assert proc.poll() is None and time.monotonic() < deadline, url
        try:
            if key(get(url)):
                return
        except (urllib.error.URLError, ConnectionError, json.JSONDecodeError, KeyError):
            pass
        time.sleep(.2)


def check(llama_server, model):
    name = Path(model).name
    native_port, door_port = free_port(), free_port()
    native = f"http://127.0.0.1:{native_port}/v1/chat/completions"
    door = f"http://127.0.0.1:{door_port}/v1/"
    env = dict(os.environ, LS_LLAMACPP_CPU_BIN=str(Path("ls-worker-llamacpp").resolve()),
               LS_LLAMACPP_BIN="/nonexistent", CUDA_VISIBLE_DEVICES="", SPLICE_NO_PERSIST="1",
               LS_TOKENIZER_BIN=str(Path("ls-tokenizer").resolve()),
               SPLICE_CORE_BIN=str(Path("splice-core/zig-out/bin/splice-core").resolve()),
               PYTHONPATH=str(Path("..").resolve()))
    session = f"beta-{os.getpid()}-{door_port}"
    door_cmd = [sys.executable, "-m", "layersplice.splice_cli", "serve", "--model", str(Path(model).resolve()),
                "--port", str(door_port), "--session", session, "--n-ctx", str(N_CTX), "--splice-only"]
    native_cmd = [llama_server, "-m", model, "--port", str(native_port), "-c", str(N_CTX), "-ngl", "0",
                  "-t", "4", "--no-webui"]
    with subprocess.Popen(native_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as ref, \
            subprocess.Popen(door_cmd, env=env) as proc:
        try:
            wait_ready(ref, f"http://127.0.0.1:{native_port}/health", lambda j: j.get("status") == "ok")
            wait_ready(proc, door + "splice/ready", lambda j: j["ready"] is True)

            greedy = dict(messages=ASK, max_tokens=24, temperature=0)
            want = post(native, greedy)
            got = post(door + "chat/completions", greedy)
            assert got["usage"]["prompt_tokens"] == want["usage"]["prompt_tokens"], \
                (name, want["usage"], got["usage"])
            # llama-server moves a reasoning block out of content; the door returns the text it decoded.
            text = re.sub(r"^<think>.*?</think>\s*", "", got["choices"][0]["message"]["content"], flags=re.S)
            assert text == want["choices"][0]["message"]["content"], (name, want, got)
            print(f"PASS {name}: greedy prompt {got['usage']['prompt_tokens']} tokens and text == llama-server")

            before = get(door + "splice/stats")
            hot = dict(messages=ASK, max_tokens=12, temperature=0.8, top_p=0.9)
            a = post(door + "chat/completions", dict(hot, seed=7))["choices"][0]
            b = post(door + "chat/completions", dict(hot, seed=7))["choices"][0]
            assert a["message"]["content"] and a["token_ids"] == b["token_ids"], (name, a, b)
            draws = {tuple(post(door + "chat/completions", dict(hot, seed=s))["choices"][0]["token_ids"])
                     for s in (1, 2, 3, 4)}
            assert len(draws) > 1, (name, draws)
            chunks = stream(door + "chat/completions", dict(hot, seed=7))
            text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
            assert text == a["message"]["content"], (name, text, a)
            after = get(door + "splice/stats")
            assert after["sampled"]["requests"] - before["sampled"]["requests"] == 7, (before, after)
            assert after["spec"]["offered"] == before["spec"]["offered"], (before["spec"], after["spec"])
            print(f"PASS {name}: temperature 0.8 top_p 0.9 samples; seed replays; stream == buffered; "
                  f"{len(draws)} distinct draws over 4 seeds; no drafts offered")

            again = post(door + "chat/completions", greedy)
            assert again["choices"][0]["token_ids"] == got["choices"][0]["token_ids"], (name, got, again)
            for bad in (dict(temperature=2.5), dict(temperature=1, top_p=0), dict(n=2)):
                post(door + "chat/completions", dict(messages=ASK, max_tokens=4, **bad), expect=400)
            print(f"PASS {name}: greedy unchanged after sampling; out-of-range values are 400")
        finally:
            proc.terminate()
            ref.terminate()


if __name__ == "__main__":
    for path in sys.argv[2:]:
        check(sys.argv[1], path)
