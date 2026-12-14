"""Splice stress-soak harness: hammers a running door and writes a receipt.

Complements tools/dogfood.py (which proves token-level parity on
agent-shaped traffic). This harness exercises the operational paths the
weekend dogfooding lanes keep hitting by hand:

  - GET /health, /v1/models, /v1/splice/stats
  - SSE stream: per-token deltas + [DONE]
  - buffered /v1/completions
  - N concurrent SSE streams
  - long prompt (default 1200 token ids)
  - worker SIGKILL -> error/timeout -> respawn -> retry succeeds
  - zombie-worker check after respawn (macOS + Linux)
  - optional SIGINT teardown orphan check (--teardown-pid)

The serve is NOT launched here: whichever lane owns the host launches it
(zero-flag or env-forced route) and points this at the door.

usage:
  python tools/soak.py --door http://127.0.0.1:8791 \
      [--worker-pattern ls-worker] [--concurrency 4] \
      [--long-prompt-tokens 1200] [--kill] [--teardown-pid PID] \
      [--out receipts/soak.json]

Exit 0 = all checks passed, 1 = a check failed, 2 = door unreachable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPT_IDS = [760, 6511, 314, 9338, 369]  # "The capital of France is" (qwen3)


def post(door: str, path: str, body: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        door + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_sse(door: str, path: str, body: dict,
             timeout: float = 180.0) -> list[str]:
    """Return the raw `data:` lines of an SSE response."""
    req = urllib.request.Request(
        door + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    lines = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip()
            if line.startswith("data:"):
                lines.append(line)
    return lines


def get(door: str, path: str, timeout: float = 15.0):
    with urllib.request.urlopen(door + path, timeout=timeout) as r:
        return json.loads(r.read())


def worker_pids(pattern: str) -> list[int]:
    """Worker pids whose argv[0] basename matches the pattern — never the
    door (its --worker-cmd argv contains the same string)."""
    out = subprocess.run(["ps", "-axo", "pid=,comm="],
                         capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, comm = line.split(None, 1)
        if re.search(pattern, os.path.basename(comm.strip())):
            pids.append(int(pid_s))
    return pids


def _ps() -> list[tuple[int, int, str, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,stat=,comm="],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split(None, 3)
        if len(f) == 4:
            rows.append((int(f[0]), int(f[1]), f[2], f[3]))
    return rows


def door_subtree(door_pid: int) -> set[int]:
    """The door pid plus all transitive descendants."""
    rows = _ps()
    kids: dict[int, list[int]] = {}
    for pid, ppid, _, _ in rows:
        kids.setdefault(ppid, []).append(pid)
    tree, stack = {door_pid}, [door_pid]
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in tree:
                tree.add(c)
                stack.append(c)
    return tree


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def tree_zombies(door_pid: int, pattern: str) -> int:
    """Zombies inside the door's subtree. Global zombie counts and
    pattern-matched zombies are both meaningless on a shared box: other
    lanes' workers die and reap on their own schedule."""
    tree = door_subtree(door_pid)
    return sum(1 for pid, _, stat, _ in _ps()
               if stat.startswith("Z") and pid in tree)


def check(rec: dict, name: str, fn):
    t0 = time.monotonic()
    try:
        detail = fn()
        rec["checks"][name] = {"ok": True, "s": round(time.monotonic() - t0, 1),
                               "detail": detail}
        print(f"  PASS {name} ({rec['checks'][name]['s']}s) {detail or ''}")
    except Exception as e:  # noqa: BLE001 — receipt records, does not hide
        rec["checks"][name] = {"ok": False, "s": round(time.monotonic() - t0, 1),
                               "error": f"{type(e).__name__}: {e}"}
        print(f"  FAIL {name} ({rec['checks'][name]['s']}s) {e}")
    return rec["checks"][name]["ok"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--door", required=True)
    ap.add_argument("--worker-pattern", default=r"^ls-worker")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--long-prompt-tokens", type=int, default=1200)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--kill", action="store_true",
                    help="SIGKILL a worker and verify respawn + retry")
    ap.add_argument("--door-pid", type=int, default=0,
                    help="splice-core door pid — scopes worker kills and "
                         "zombie/orphan checks to this door's subtree "
                         "(mandatory with --kill/--teardown-pid on a "
                         "shared box; the serve banner prints it)")
    ap.add_argument("--teardown-pid", type=int, default=0,
                    help="SIGINT this pid at the end and check for orphans")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    door = args.door.rstrip("/")
    body = lambda **kw: {"model": "x", "max_tokens": args.max_tokens,
                         "prompt_token_ids": PROMPT_IDS, **kw}
    rec = {"door": door, "t0": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "checks": {}}

    try:
        get(door, "/health", 10)
    except Exception as e:
        print(f"door unreachable: {e}", file=sys.stderr)
        return 2

    check(rec, "health", lambda: get(door, "/health"))
    check(rec, "models", lambda: get(door, "/v1/models"))

    def sse():
        lines = post_sse(door, "/v1/chat/completions",
                         body(stream=True, messages=[
                             {"role": "user", "content": "unused"}]))
        assert any(l == "data: [DONE]" for l in lines), "no [DONE]"
        assert len(lines) >= 2, f"only {len(lines)} chunks"
        return f"{len(lines)} chunks"
    check(rec, "sse_stream", sse)

    def buffered():
        r = post(door, "/v1/completions", body())
        ch = r.get("choices", [{}])
        assert ch and (ch[0].get("text") is not None or
                       ch[0].get("finish_reason")), "empty choices"
        return f"finish={ch[0].get('finish_reason')}"
    check(rec, "buffered", buffered)

    def concurrent():
        results, errs = [None] * args.concurrency, []
        def go(i):
            try:
                results[i] = post_sse(
                    door, "/v1/chat/completions",
                    body(stream=True,
                         prompt_token_ids=[760, 6511, 314, 9338 + i, 369]),
                    timeout=240)
            except Exception as e:  # noqa: BLE001
                errs.append(f"stream{i}: {e}")
        ts = [threading.Thread(target=go, args=(i,), daemon=True)
              for i in range(args.concurrency)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(260)
        assert not errs, "; ".join(errs)
        done = sum(1 for r in results if r and r[-1] == "data: [DONE]")
        assert done == args.concurrency, f"{done}/{args.concurrency} finished"
        return f"{done}x DONE"
    check(rec, f"concurrent_sse_x{args.concurrency}", concurrent)

    def long_prompt():
        ids = (PROMPT_IDS * (args.long_prompt_tokens // 5 + 1))[
            :args.long_prompt_tokens]
        r = post(door, "/v1/completions",
                 body(prompt_token_ids=ids), timeout=300)
        usage = r.get("usage", {})
        assert usage.get("prompt_tokens", 0) >= args.long_prompt_tokens, \
            f"prompt_tokens={usage.get('prompt_tokens')}"
        return f"{usage.get('prompt_tokens')} prompt toks"
    check(rec, "long_prompt", long_prompt)

    def stats():
        s = get(door, "/v1/splice/stats")
        assert isinstance(s, dict), "stats not a dict"
        return json.dumps({k: s[k] for k in sorted(s)[:8]})[:200]
    check(rec, "splice_stats", stats)

    if args.kill or args.teardown_pid:
        assert args.door_pid, \
            "--door-pid required for --kill/--teardown-pid (shared box)"

    if args.kill:
        def kill_respawn():
            tree = door_subtree(args.door_pid)
            before = [p for p in worker_pids(args.worker_pattern)
                      if p in tree]
            assert before, "no worker pids in door subtree"
            victim = before[0]
            z_pre = tree_zombies(args.door_pid, args.worker_pattern)
            os.kill(victim, signal.SIGKILL)
            time.sleep(2)
            r = post(door, "/v1/completions", body(), timeout=200)
            assert r.get("choices"), "retry produced no completion"
            after = [p for p in worker_pids(args.worker_pattern)
                     if p in door_subtree(args.door_pid) and p != victim]
            assert after, "no respawned worker"
            z_post = tree_zombies(args.door_pid, args.worker_pattern)
            assert z_post <= z_pre, f"zombies: {z_pre} -> {z_post}"
            return f"worker {victim} -> {after[0]}, zombies {z_pre}->{z_post}"
        check(rec, "sigkill_respawn", kill_respawn)

    if args.teardown_pid:
        def teardown():
            before = door_subtree(args.door_pid) | {args.teardown_pid}
            os.kill(args.teardown_pid, signal.SIGINT)
            for _ in range(60):
                try:
                    os.kill(args.teardown_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(1)
            time.sleep(2)
            left = [p for p in before if p != args.teardown_pid
                    and _alive(p)]
            assert not left, f"orphans remain: {left}"
            try:
                get(door, "/health", 3)
                raise AssertionError("door still up")
            except (urllib.error.URLError, TimeoutError):
                pass
            return "zero orphans, port freed"
        check(rec, "sigint_teardown", teardown)

    ok = all(c["ok"] for c in rec["checks"].values())
    rec["verdict"] = "PASS" if ok else "FAIL"
    rec["elapsed_s"] = round(
        sum(c["s"] for c in rec["checks"].values()), 1)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=2)
        print(f"receipt -> {args.out}")
    print(f"VERDICT: {rec['verdict']} in {rec['elapsed_s']}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
