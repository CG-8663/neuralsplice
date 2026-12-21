"""The managed door over the Strata record loop: IDs, stops, sampling and counters, end to end.

Exercises both:
  1. ls_strata_worker.h's loop with test_strata_worker's NextN fake
  2. ls_strata_q4_loop.h's loop (test_strata_q4_worker) behind splice-core
     --managed-decode --engine strata + layersplice.strata_tokenizer_srv,
     including positive-temperature rejection sampling
     (buffered + streaming + seed replay + padded vocab truncation) and clean
     greedy recovery afterward.

From native/:
    make test_strata_worker test_strata_q4_worker
    python3 test_strata_managed_door.py splice-core/zig-out/bin/splice-core
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from layersplice import mailbox as mb  # noqa: E402
from layersplice.strata_tokenizer_srv import StrataTokenizer, _ThreadingServer, make_handler  # noqa: E402

PROMPT = [5, 6, 7]
EOG = 4


def chain(start, n):
    out, t = [], start
    for _ in range(n):
        t = (5 * t + 3) % 16
        out.append(t)
    return out


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_http(addr, door, timeout=30):
    # Channel files appear before serve() binds the listener; posting in
    # that window is a ConnectionRefused flake, not a door failure.
    deadline = time.monotonic() + timeout
    while True:
        assert door.poll() is None, "door exited before listening"
        try:
            with socket.create_connection((addr.rsplit(":", 1)[0], int(addr.rsplit(":", 1)[1])), timeout=1):
                return
        except OSError:
            assert time.monotonic() < deadline, f"door never listened on {addr}"
            time.sleep(0.05)


def _make_tok_json(path: Path):
    # 24-token vocabulary (< FakeQ4Engine padded lm_head vocab of 32), mirroring
    # Qwen4's 248077 tokenizer vocab vs 248320 padded lm_head.
    vocab = {chr(ord("a") + i): i for i in range(22)}
    data = {
        "model": {"vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": 22, "content": "<|endoftext|>"},
            {"id": 23, "content": "<|im_end|>"},
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_q4_managed_and_positive_temperature(core):
    native_dir = Path(__file__).resolve().parent
    q4_bin = native_dir / "test_strata_q4_worker"
    if not q4_bin.is_file():
        subprocess.run(["make", "-C", str(native_dir), "test_strata_q4_worker"], check=True)

    session = f"strata-q4-door-{os.getpid()}"
    port = _free_port()
    addr = f"127.0.0.1:{port}"
    worker = None
    door = None
    tok_srv = None
    with tempfile.TemporaryDirectory() as td:
        tok_path = Path(td) / "tokenizer.json"
        _make_tok_json(tok_path)
        tok = StrataTokenizer(tok_path)
        tok._hf = None
        tok_srv = _ThreadingServer(("127.0.0.1", 0), make_handler(tok))
        tok_port = tok_srv.server_address[1]
        th = threading.Thread(target=tok_srv.serve_forever, daemon=True)
        th.start()
        try:
            door = subprocess.Popen(
                [core, "serve", "--session", session, "--listen", addr, "--in", "drv2a",
                 "--out", "b2drv", "--timeout", "60", "--managed-decode", "--spec-k", "3",
                 "--engine", "strata",
                 "--chans", "drv2a:u32:1x2048;b2drv:u32:1x1x64",
                 "--tokenize-url", f"http://127.0.0.1:{tok_port}/tokenize",
                 "--detokenize-url", f"http://127.0.0.1:{tok_port}/detokenize",
                 "--template-url", f"http://127.0.0.1:{tok_port}/apply-template"],
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 30
            while not os.path.exists(mb.channel_path(session, "b2drv")):
                assert door.poll() is None and time.monotonic() < deadline, "q4 door exited or made no channels"
                time.sleep(0.05)
            _wait_http(addr, door)
            worker = subprocess.Popen([str(q4_bin), "--serve", session, "drv2a", "b2drv", "22", str(tok_path)])

            def post(payload):
                req = urllib.request.Request(
                    f"http://{addr}/v1/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.load(r)

            def get_stats():
                with urllib.request.urlopen(f"http://{addr}/v1/splice/stats", timeout=10) as r:
                    return json.load(r)

            # 1. Greedy managed decode
            plain = chain(7, 12)
            g1 = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.0})
            assert g1["choices"][0]["token_ids"] == plain, g1
            st1 = get_stats()
            assert st1["managed"]["rounds"] > 0 and st1["spec"]["offered"] > 0, st1
            assert st1["sampled"]["requests"] == 0, st1
            offered_before = st1["spec"]["offered"]

            # 2. Sampled drafts must follow the target, including nucleus truncation.
            narrow = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.9,
                           "top_p": 0.01, "seed": 42})
            assert narrow["choices"][0]["token_ids"] == plain, narrow
            after_narrow = get_stats()
            assert after_narrow["spec"]["accepted"] > st1["spec"]["accepted"], after_narrow
            s_a = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.9, "seed": 42})
            s_b = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.9, "seed": 42})
            s_c = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.9, "seed": 99})
            ids_a = s_a["choices"][0]["token_ids"]
            ids_b = s_b["choices"][0]["token_ids"]
            ids_c = s_c["choices"][0]["token_ids"]
            assert len(ids_a) == 12 and ids_a == ids_b, (ids_a, ids_b)
            assert all(0 <= t < 24 for t in ids_a), ids_a
            assert len(s_a["choices"][0]["text"]) == 12, s_a
            assert ids_a != ids_c or ids_a != plain, (ids_a, ids_c, plain)

            # 3. Positive-temperature streaming request on the managed route
            sreq = urllib.request.Request(
                f"http://{addr}/v1/completions",
                data=json.dumps({"prompt_token_ids": PROMPT, "max_tokens": 8, "temperature": 0.9, "seed": 42, "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            chunks = []
            got_done = False
            with urllib.request.urlopen(sreq, timeout=60) as r:
                for raw in r:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        got_done = True
                        break
                    txt = json.loads(data).get("choices", [{}])[0].get("text")
                    if txt:
                        chunks.append(txt)
            assert got_done and "".join(chunks) == s_a["choices"][0]["text"][:8], (got_done, chunks, s_a)

            st2 = get_stats()
            assert st2["sampled"]["requests"] == 5, st2
            assert st2["spec"]["offered"] > after_narrow["spec"]["offered"] > offered_before, st2
            assert st2["spec"]["accepted"] <= st2["spec"]["offered"], st2

            # 4. Greedy managed decode recovers cleanly after sampled requests
            g2 = post({"prompt_token_ids": PROMPT, "max_tokens": 12, "temperature": 0.0})
            assert g2["choices"][0]["token_ids"] == plain, g2
            st3 = get_stats()
            assert st3["spec"]["offered"] > st2["spec"]["offered"], st3
            for owner, epoch in (("A", 1), ("B", 1), ("A", 1), ("A", 2)):
                reply = post({"prompt_token_ids": PROMPT, "session": owner, "root_prefix": len(PROMPT) - 1,
                              "root_epoch": epoch, "temperature": 0, "max_tokens": 12})
                assert reply["choices"][0]["token_ids"] == plain, reply
            print("test_strata_q4_managed_door: greedy parity + 5 sampled requests + interleaved roots "
                  f"(padded vocab 24<32, seed replay, stream [DONE], greedy recovery) ok")
        finally:
            for p in (worker, door):
                if p is not None and p.poll() is None:
                    p.terminate()
                    p.wait(timeout=10)
            if tok_srv is not None:
                tok_srv.shutdown()
                tok_srv.server_close()
            mb.destroy(session)


def main(core):
    session = f"strata-door-{os.getpid()}"
    addr = f"127.0.0.1:{_free_port()}"
    door = subprocess.Popen([core, "serve", "--session", session, "--listen", addr, "--in", "drv2a",
                             "--out", "b2drv", "--timeout", "60", "--managed-decode", "--spec-k", "3", "--engine", "strata",
                             "--chans", "drv2a:u32:1x2048;b2drv:u32:1x262144"], stderr=subprocess.DEVNULL)
    worker = None
    try:
        deadline = time.monotonic() + 30
        while not os.path.exists(mb.channel_path(session, "b2drv")):
            assert door.poll() is None and time.monotonic() < deadline, "door exited or made no channels"
            time.sleep(0.05)
        _wait_http(addr, door)
        worker = subprocess.Popen(["./test_strata_worker", "--serve", session, "drv2a", "b2drv", str(EOG)])

        def complete(n):
            body = json.dumps(dict(prompt_token_ids=PROMPT, max_tokens=n)).encode()
            with urllib.request.urlopen(f"http://{addr}/v1/completions", body, timeout=60) as r:
                return json.load(r)["choices"][0]

        plain = chain(7, 16)
        stop_at = plain.index(EOG)
        short = complete(8)
        assert short["token_ids"] == plain[:8] and short["finish_reason"] == "length", short
        long = complete(40)
        assert long["token_ids"] == plain[:stop_at + 1] and long["finish_reason"] == "stop", long
        again = complete(8)
        assert again["token_ids"] == short["token_ids"], (short, again)
        with urllib.request.urlopen(f"http://{addr}/v1/splice/stats", timeout=10) as r:
            stats = json.load(r)
        spec, managed = stats["spec"], stats["managed"]
        assert stats["requests"] == 3 and managed["rounds"] > 0, stats
        assert (stats["engine"], stats["mode"]) == ("strata", "managed-decode"), stats
        with urllib.request.urlopen(f"http://{addr}/health", timeout=10) as r:
            assert json.load(r)["engine"] == "strata"
        assert 0 < spec["accepted"] < spec["offered"], spec
        assert managed["verify_rows"] == managed["rounds"] + spec["offered"], (spec, managed)
        print(f"test_strata_managed_door: ids == the target's chain over 3 requests (stop on {EOG}); "
              f"{managed['rounds']} rounds, {spec['accepted']}/{spec['offered']} drafts accepted")
    finally:
        for p in (worker, door):
            if p is not None and p.poll() is None:
                p.terminate()
                p.wait(timeout=10)
        mb.destroy(session)
    test_q4_managed_and_positive_temperature(core)


if __name__ == "__main__":
    main(sys.argv[1])
