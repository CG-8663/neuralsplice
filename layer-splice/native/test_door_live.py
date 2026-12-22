"""From native/: python3 test_door_live.py Qwen3-0.6B-Q8_0.gguf [llama-server-url]"""
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def check_tokenizer(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def post(path, **body):
        with urllib.request.urlopen(url + path, json.dumps(body).encode(), timeout=5) as r:
            return json.load(r)

    with subprocess.Popen(["./ls-tokenizer", "--model", model, "--port", str(port)]) as child:
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2):
                        break
                except urllib.error.URLError:
                    assert child.poll() is None and time.monotonic() < deadline
                    time.sleep(.05)
            text = "\U00020000"
            ids = post("/tokenize", content=text)["tokens"]
            assert len(ids) > 1
            for n in range(1, len(ids)):
                assert post("/detokenize", tokens=ids[:n])["content"] == "\ufffd"
            assert post("/detokenize", tokens=ids)["content"] == text
        finally:
            child.terminate()
    print("PASS partial and complete UTF-8 token sequences")


def check_profiles(model):
    # Exercise both CLI contracts with one real worker, not two backend families.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "profile.json")
        for name in ("compat", "llamacpp"):
            Path(tmp, "ls-worker-" + name).symlink_to(Path("ls-worker-llamacpp").resolve())
        subprocess.run(["splice-core/zig-out/bin/splice-core", "profile", "--engine-dir", tmp,
                        "--model", model, "--profile-out", out, "--samples", "1", "--warmups", "0",
                        "--threads", "4", "--n-gpu-layers", "0"], check=True, timeout=120)
        for path, name in [(out, "llamacpp"), (Path(tmp, "profile.json.compat.json"), "compat")]:
            profile = json.loads(path.read_text())
            assert profile["engine_name"] == name
            assert profile["components"]["decode"]["p50_us"] > 0
            # Both names use the same worker, whose manifest declares draft:false.
            assert profile["components"]["draft"]["samples"] == 0
    print("PASS full decode profiles for llama and generic adapter contracts")


def check_generation(post):
    # Qwen3 chat template for "Say hi. /no_think".
    prompt = [151644, 872, 198, 45764, 15588, 13, 608, 2152, 5854, 766,
              151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
    answer = post(prompt, max_tokens=32)
    assert answer["finish_reason"] == "stop" and answer["token_ids"][-1] == 151645, answer
    raw = post(prompt, max_tokens=32, return_tokens=True)
    assert raw["text"] == answer["text"] and raw["finish_reason"] == "stop"
    assert raw["token_ids"] == answer["token_ids"], raw
    limited = post(prompt, max_tokens=1, return_tokens=True)
    assert limited["finish_reason"] == "length" and limited["token_ids"] == raw["token_ids"][:1]
    ids = [40, 1079, 311]
    for stream in (False, True):
        for stop, expected in [("find the", " "), (["missing", "he val"], " find t")]:
            choice = post(ids, max_tokens=8, stop=stop, stream=stream)
            assert choice["finish_reason"] == "stop", choice
            assert choice["text"] == expected, choice
        assert post(prompt, max_tokens=32, stream=stream)["text"] == answer["text"]
        assert post(prompt, chat=True, max_tokens=32, stream=stream)["text"] == answer["text"]
    assert post(ids, max_tokens=3, temperature=0, top_p=0.9)["text"] == " find the value"
    for bad in (dict(temperature=-0.1), dict(temperature=2.1), dict(top_p=0), dict(top_p=1.1),
                dict(n=2), dict(stop=[""])):
        try:
            post(ids, max_tokens=1, **bad)
        except urllib.error.HTTPError as e:
            assert e.code == 400
        else:
            raise AssertionError(bad)
    print("PASS model EOG, length, buffered/SSE stops, HTTP 400")


def run(model, prime, mode):
    session = f"door-test-{os.getpid()}"
    shm = Path(f"/dev/shm/layersplice-{session}")
    children = []
    recovery = mode == "recovery"
    # Pressure replays the 464-token prefix on a second CPU worker.
    timeout = 2 if recovery else 60 if mode in ("pressure", "pressure-control") else 15

    def start(*args):
        children.append(subprocess.Popen(args, start_new_session=True))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"

    def post(ids, chat=False, **params):
        body = json.dumps(dict(prompt_token_ids=ids, **params)).encode()
        path = "chat/completions" if chat else "completions"
        with urllib.request.urlopen(f"http://{addr}/v1/{path}", body, timeout=timeout + 15) as r:
            if not params.get("stream"):
                reply = json.load(r)
                assert reply["object"] == ("chat.completion" if chat else "text_completion")
                choice = reply["choices"][0]
                text = choice["message"]["content"] if chat else choice["text"]
            else:
                frames = [line for line in r if line.startswith(b"data: ")]
                assert frames.pop().strip() == b"data: [DONE]"
                chunks = [json.loads(line[6:]) for line in frames]
                assert all(c["object"] == ("chat.completion.chunk" if chat else "text_completion")
                           for c in chunks)
                reply = chunks[-1]
                choice = reply["choices"][0]
                parts = [c["choices"][0] for c in chunks]
                text = "".join(c["delta"].get("content", "") if chat else c["text"] for c in parts)
            usage = reply["usage"]
            assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
            return dict(choice, text=text)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            extra = []
            if recovery:
                # An expired request is never retried. Respawn repairs the next request's channels.
                extra = ["--worker-cmd", f"./ls-worker-llamacpp --model {shlex.quote(model)} --session {session} "
                         f"--layers 0:28 --first --last --chan-in a --chan-out b --ready-file {shlex.quote(tmp)}/ready "
                         "--threads 4 --n-ctx 512 --n-gpu-layers 0", "--respawn-wait", "8"]
            chans = "a:u32:1x512;mid:fp32:1x512x1024;b:u32:1x151936"
            if mode in ("draft", "tier2"):
                chans += ";d2w:u32:1x512;w2d:u32:1x512"
                extra = ["--spec-k", "4", "--drafter", "d2w:w2d", "--draft-op"]
            if mode == "tier2":
                extra += ["--tier2-shm", f"{tmp}/control.shm"]
            if mode == "static":
                extra = ["--spec-k", "4"]
            if mode == "pressure":
                chans += ";alt_in:u32:1x512;alt_out:u32:1x151936"
                extra = ["--alt-target", "alt_in:alt_out", "--kv-host-arm", "1", "--n-ctx", "512"]
            start("splice-core/zig-out/bin/splice-core", "serve", "--session", session,
                  "--listen", addr, "--in", "a", "--out", "b", "--timeout", str(timeout),
                  "--chans", chans,
                  "--metacontroller", "on" if mode in ("on", "recovery", "tier2", "pressure") else "off",
                  "--watchdog", "--intervene", *extra,
                  *(["--detokenize-url", sys.argv[2] + "/detokenize"] if len(sys.argv) > 2 else []))
            if recovery:
                deadline = time.monotonic() + 5
                while not (shm / "a.shm").exists():
                    assert time.monotonic() < deadline and children[0].poll() is None
                    time.sleep(0.05)
                ids = [40, 1079, 311]
                try:
                    post(ids, max_tokens=4)
                except urllib.error.HTTPError as e:
                    assert e.code == 504 and json.load(e)["error"] == "deadline"
                else:
                    raise AssertionError("missing worker should time out, not replay the request")
                assert Path(tmp, "ready").exists()
                a = post(ids, max_tokens=4)["token_ids"]
                b = post(ids, max_tokens=4)["token_ids"]
                assert a == b and len(a) == 4
                print("PASS steered dead-target respawn + next request:", b)
                return
            stages = [("0:1", "a", "mid", "--first"), ("1:28", "mid", "b", "--last")]
            if mode in ("draft", "tier2"):
                stages = [("0:28", src, dst, "--first", "--last")
                          for src, dst in [("a", "b"), ("d2w", "w2d")]]
            if mode in ("pressure", "pressure-control"):
                stages = [("0:28", "a", "b", "--first", "--last")]
                if mode == "pressure":
                    stages.append(("0:28", "alt_in", "alt_out", "--first", "--last"))
            for layers, src, dst, *role in stages:
                start("./ls-worker-llamacpp", "--model", model, "--session", session,
                      "--layers", layers, *role, "--chan-in", src, "--chan-out", dst,
                      "--threads", "4", "--n-ctx", "512", "--n-gpu-layers", "0",
                      "--ready-file", f"{tmp}/{src}")
            deadline = time.monotonic() + 30
            while not all(Path(tmp, name).exists() for _, name, *_ in stages):
                assert time.monotonic() < deadline and all(p.poll() is None for p in children)
                time.sleep(0.05)
            if mode in ("pressure", "pressure-control"):
                ids = [40, 1079, 311, 279, 897, 315, 279, 25098] * 58
                answer = post(ids, max_tokens=5)["token_ids"]
                assert len(answer) == 5
                if mode == "pressure":
                    with urllib.request.urlopen(f"http://{addr}/v1/splice/stats", timeout=5) as r:
                        mc = json.load(r)["metacontroller"]
                    assert mc["kv_evictions"] == 1 and mc["kv_host_steps"] > 0, mc
                    assert post(ids, max_tokens=5)["token_ids"] == answer
                return answer
            if mode == "tier2":
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier2-ane"))
                from tier2_ane.shm_bridge import (
                    Tier2Advisory, Tier2ShmClient, TIER2_ACTION_DISABLE_SPEC,
                    TIER2_ACTION_ADJUST_SAMPLING, TIER2_ACTION_ANCHOR_CHECKPOINT,
                    TIER2_ACTION_ESCALATE_PRECISION,
                )

                def stats():
                    with urllib.request.urlopen(f"http://{addr}/v1/splice/stats", timeout=5) as r:
                        return json.load(r)

                page = Tier2ShmClient.open(f"{tmp}/control.shm")
                try:
                    # ABI injection, not an ANE prediction. Hold K=0 for the first request only.
                    page.publish_advisory(Tier2Advisory(
                        1, 16, 0, 0, 1, 1, 1, TIER2_ACTION_DISABLE_SPEC, 8, False, 1, 0, 0, 0, 0, 1))
                    ids = [40, 1079, 311]
                    forced = post(ids, max_tokens=12)["token_ids"]
                    first = stats()
                    assert first["spec"]["offered"] == 0, first
                    assert first["metacontroller"]["tier2_overrides"] == 11, first
                    snap = page.read_telemetry_window()
                    assert snap.latest_step == 11 and snap.prompt_tokens == len(ids)
                    # Still in TTL, but the prior request cannot steer this one.
                    assert post(ids, max_tokens=12)["token_ids"] == forced
                    second = stats()
                    assert second["spec"]["offered"] > 0, second
                    assert second["metacontroller"]["tier2_overrides"] == 11, second
                    for action in (TIER2_ACTION_ANCHOR_CHECKPOINT, TIER2_ACTION_ADJUST_SAMPLING,
                                   TIER2_ACTION_ESCALATE_PRECISION):
                        before = stats()
                        step = page.read_telemetry_window().latest_step + 1
                        page.publish_advisory(Tier2Advisory(
                            step, step + 16, 0, 0, 1, 1, 1, action, 8, False, 1, 0, 0, 0, 0, 1))
                        assert post(ids, max_tokens=12)["token_ids"] == forced
                        after = stats()
                        count = after["metacontroller"]["tier2_overrides"] - before["metacontroller"]["tier2_overrides"]
                        offered = after["spec"]["offered"] - before["spec"]["offered"]
                        if action == TIER2_ACTION_ESCALATE_PRECISION:
                            assert count == 11 and offered == 0, after
                        elif action == TIER2_ACTION_ANCHOR_CHECKPOINT:
                            # Greedy requests always use a piece sink, so rollback is unsafe.
                            assert count == 0 and offered > 0, after
                        else:
                            assert count > 0 and offered > 0, after
                    return forced
                finally:
                    page.close()
            if prime:
                post([9707, 11, 1879, 374, 264, 1296], max_tokens=12)
            tokens = post([40, 1079, 311], max_tokens=12)["token_ids"]
            if prime:
                choice = post([40, 1079, 311], max_tokens=3)
                assert choice["text"] == " find the value", choice
                assert choice["token_ids"] == tokens[:3] and choice["finish_reason"] == "length", choice
                check_generation(post)
            return tokens
    finally:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            p.wait(timeout=5)
        shutil.rmtree(shm, ignore_errors=True)


def check_experts(model):
    """Run the public CPU-only launcher twice against the same real MoE GGUF."""
    worker = str(Path("ls-worker-llamacpp").resolve())
    env = dict(os.environ, LS_LLAMACPP_CPU_BIN=worker, LS_LLAMACPP_BIN="/nonexistent",
               SPLICE_CORE_BIN=str(Path("splice-core/zig-out/bin/splice-core").resolve()),
               PYTHONPATH=str(Path("..").resolve()), CUDA_VISIBLE_DEVICES="")

    def generate(slots):
        session = f"heat-{os.getpid()}-{slots}"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}/v1/"
        cmd = [sys.executable, "-m", "layersplice.splice_cli", "serve", "--model", str(Path(model).resolve()),
               "--port", str(port), "--session", session, "--no-tokenizer", "--n-ctx", "512",
               "--hot-experts", str(slots)]
        with subprocess.Popen(cmd, env=env) as proc:
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    assert proc.poll() is None, session
                    try:
                        with urllib.request.urlopen(base + "splice/ready", timeout=5) as r:
                            assert json.load(r)["ready"] is True
                        assert Path(f"/tmp/layersplice-{session}-w0.ready").exists()
                        break
                    except urllib.error.URLError:
                        time.sleep(.05)
                else:
                    raise TimeoutError(session)
                body = json.dumps({"prompt_token_ids": [40, 1079, 311], "max_tokens": 8}).encode()
                with urllib.request.urlopen(base + "completions", body, timeout=90) as r:
                    ids = json.load(r)["choices"][0]["token_ids"]
                if slots:
                    with urllib.request.urlopen(base + "splice/stats", timeout=5) as r:
                        mc = json.load(r)["metacontroller"]
                    assert min(mc[k] for k in ("heat_updates", "heat_plans", "expert_prefetches")) > 0, mc
                    print("MoE", mc)
                return ids
            finally:
                proc.terminate()

    baseline = generate(0)
    assert len(baseline) == 8 and generate(2) == baseline
    print("PASS CPU MoE hot-expert prefetch == greedy", baseline)


if __name__ == "__main__":
    if os.getenv("LS_TEST_MOE_GGUF"):
        check_experts(os.environ["LS_TEST_MOE_GGUF"])
    if Path("ls-tokenizer").is_file():
        check_tokenizer(sys.argv[1])
    check_profiles(sys.argv[1])
    for mode in ("off", "static", "on"):
        fresh = run(sys.argv[1], False, mode)
        after = run(sys.argv[1], True, mode)
        assert len(fresh) == 12 and fresh == after, (fresh, after)
        if mode == "off":
            greedy = fresh
        print(f"PASS split HTTP meta={mode} fresh B == A then B:", after)
    assert run(sys.argv[1], True, "draft") == greedy
    print("PASS native model draft after a priming request == greedy")
    assert run(sys.argv[1], False, "tier2") == greedy
    print("PASS live Tier-2 SHM disables drafting then fails open on stale request, greedy exact")
    run(sys.argv[1], False, "recovery")
    assert run(sys.argv[1], False, "pressure") == run(sys.argv[1], False, "pressure-control")
    print("PASS live whole-target host KV spill and next request == greedy")
