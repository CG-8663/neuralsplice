"""The managed door over the Strata record loop: IDs, stops and counters, end to end.

The worker is ls_strata_worker.h's loop with test_strata_worker's NextN fake (no CUDA,
no model): its target decodes t -> (5t + 3) % 16 and its head proposes the target's own
chain but misses the second proposal of every third round. From native/:

    make test_strata_worker
    python3 test_strata_managed_door.py splice-core/zig-out/bin/splice-core
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from layersplice import mailbox as mb  # noqa: E402

PROMPT = [5, 6, 7]
EOG = 4


def chain(start, n):
    out, t = [], start
    for _ in range(n):
        t = (5 * t + 3) % 16
        out.append(t)
    return out


def main(core):
    session = f"strata-door-{os.getpid()}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    door = subprocess.Popen([core, "serve", "--session", session, "--listen", addr, "--in", "drv2a",
                             "--out", "b2drv", "--timeout", "60", "--managed-decode", "--spec-k", "3", "--engine", "strata",
                             "--chans", "drv2a:u32:1x2048;b2drv:u32:1x262144"], stderr=subprocess.DEVNULL)
    worker = None
    try:
        deadline = time.monotonic() + 30
        while not os.path.exists(mb.channel_path(session, "b2drv")):
            assert door.poll() is None and time.monotonic() < deadline, "door exited or made no channels"
            time.sleep(0.05)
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


if __name__ == "__main__":
    main(sys.argv[1])
