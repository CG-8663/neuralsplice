#!/usr/bin/env python3
"""Load probes for splice-engine-door (not splice serve)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _get(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def _post(url: str, body: dict[str, Any], timeout: float) -> float:
    started = time.perf_counter()
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()
    return time.perf_counter() - started


def pick_model(door: str, timeout: float) -> str:
    for entry in _get(f"{door}/v1/models", timeout).get("data") or []:
        mid = (entry.get("id") or "").strip()
        if mid:
            return mid
    raise SystemExit("fleet_engine_load: no model id")


def run(args: argparse.Namespace) -> int:
    door = args.door.rstrip("/")
    try:
        health = _get(f"{door}/health", args.timeout)
    except (OSError, ValueError, urllib.error.URLError) as err:
        print(f"door down: {err}", file=sys.stderr)
        return 2
    model = args.model or pick_model(door, args.timeout)
    chat = f"{door}/v1/chat/completions"
    out: dict[str, Any] = {"door": door, "health": health, "model": model}

    lats: list[float] = []
    t0 = time.perf_counter()
    errs = 0
    for i in range(args.sequential):
        try:
            lats.append(_post(chat, {"model": model, "messages": [{"role": "user", "content": str(i)}],
                                "max_tokens": args.max_tokens, "temperature": 0}, args.timeout))
        except urllib.error.HTTPError:
            errs += 1
    out["sequential"] = {"n": args.sequential, "ok": len(lats), "errors": errs,
                         "wall_s": round(time.perf_counter() - t0, 2),
                         "p50_s": round(statistics.median(lats), 2) if lats else None}

    sl: list[float] = []
    t0 = time.perf_counter()
    for i in range(args.sse):
        req = urllib.request.Request(chat, data=json.dumps({
            "model": model, "messages": [{"role": "user", "content": f"sse {i}"}],
            "max_tokens": args.max_tokens, "temperature": 0, "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        t1 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                for line in resp:
                    if line.startswith(b"data:"):
                        pass
            sl.append(time.perf_counter() - t1)
        except urllib.error.HTTPError:
            pass
    out["sse"] = {"n": args.sse, "ok": len(sl), "wall_s": round(time.perf_counter() - t0, 2),
                  "p50_s": round(statistics.median(sl), 2) if sl else None}

    if args.concurrent:
        def job(ix: int) -> float:
            return _post(chat, {"model": model, "messages": [{"role": "user", "content": f"c{ix}"}],
                                "max_tokens": 8, "temperature": 0}, args.timeout)
        t0 = time.perf_counter()
        cl: list[float] = []
        with concurrent.futures.ThreadPoolExecutor(args.concurrent) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(job, i) for i in range(args.concurrent)]):
                try:
                    cl.append(fut.result())
                except urllib.error.HTTPError:
                    pass
        out["concurrent"] = {"n": args.concurrent, "ok": len(cl), "wall_s": round(time.perf_counter() - t0, 2)}

    msgs: list[dict[str, str]] = [{"role": "user", "content": "terse"}, {"role": "assistant", "content": "ok"}]
    mt = []
    for turn in range(args.multiturn):
        msgs.append({"role": "user", "content": f"t{turn}"})
        t1 = time.perf_counter()
        req = urllib.request.Request(chat, data=json.dumps({
            "model": model, "messages": list(msgs), "max_tokens": 8, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError:
            mt.append(None)
            break
        msgs.append(payload["choices"][0]["message"])
        mt.append(round(time.perf_counter() - t1, 2))
    out["multiturn"] = mt

    print(json.dumps(out, indent=2))
    mt_ok = all(x is not None for x in mt) if mt else args.multiturn == 0
    return 0 if out["sequential"]["ok"] and mt_ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--door", default="http://127.0.0.1:18092")
    p.add_argument("--model")
    p.add_argument("--sequential", type=int, default=10)
    p.add_argument("--sse", type=int, default=6)
    p.add_argument("--concurrent", type=int, default=0)
    p.add_argument("--multiturn", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=12)
    p.add_argument("--timeout", type=float, default=180.0)
    return run(p.parse_args())

if __name__ == "__main__":
    sys.exit(main())
