"""Measure one resident managed door, or compare two matched A/B/B/A pairs."""
import argparse
import hashlib
import http.client
import json
import math
import time
from pathlib import Path
from urllib.parse import urlsplit

PANEL = 12
TOKENS = 192


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def run(url, path):
    endpoint = urlsplit(url)
    require(endpoint.scheme == "http" and endpoint.hostname in ("127.0.0.1", "localhost", "::1"), "local HTTP only")
    client = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=90)
    prompts = [[int(x) for x in line.split(",")] for line in path.read_text().splitlines() if line.strip()]
    require(len(prompts) == PANEL and len({tuple(p) for p in prompts}) == PANEL, "expected 12 distinct prompts")

    def stats():
        client.request("GET", "/v1/splice/stats")
        payload = json.load(client.getresponse())
        require(payload["respawn_fails"] == 0, "worker restart failed")
        return payload["spec"]

    def post(prompt, count, **params):
        body = json.dumps(dict(prompt_token_ids=prompt, max_tokens=count, **params))
        start = time.perf_counter_ns()
        client.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = client.getresponse()
        data = json.load(response)
        ns = time.perf_counter_ns() - start
        require(response.status == 200, data)
        choice, usage = data["choices"][0], data["usage"]
        ids = choice["token_ids"]
        require(choice["text"] and ids and all(type(i) is int and i >= 0 for i in ids), "invalid completion")
        require(usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] == len(ids), "bad usage")
        require(len(ids) <= count and (params["temperature"] or len(ids) == count), "short greedy completion")
        return {"tokens": len(ids), "ids": digest(ids), "wall_ns": ns}

    result: dict[str, object] = {"prompts": digest(prompts)}
    try:
        post([1, 2, 3], 8, temperature=0)
        for name in ("cold", "warm", "sampled"):
            before = stats()
            if name == "sampled":
                rows = [post(p, 32, temperature=0.8, top_p=0.9, seed=7100 + i)
                        for i, p in enumerate(prompts[:2]) for _ in range(2)]
            else:
                rows = [post(p, TOKENS, temperature=0) for p in prompts]
            after = stats()
            result[name] = {"rows": rows, **{k: after[k] - before[k] for k in ("offered", "accepted")}}
        return result
    finally:
        client.close()


def compare(legs):
    require(len(legs) == 4 and len({d["prompts"] for d in legs}) == 1, "different prompt sets")
    expected = [r["ids"] for r in legs[0]["cold"]["rows"]]
    require(len(expected) == PANEL, "missing prompts")
    rates = {}
    for name in ("cold", "warm", "sampled"):
        rates[name] = {}
        for label, pair in (("baseline", (legs[0], legs[3])), ("candidate", (legs[1], legs[2]))):
            tokens = ns = offered = accepted = 0
            for leg in pair:
                block = leg[name]
                rows = block["rows"]
                ids = [r["ids"] for r in rows]
                require(all(ids) and all(math.isfinite(r["wall_ns"]) and r["wall_ns"] > 0 for r in rows), "bad rows")
                if name == "sampled":
                    require(len(ids) == 4 and ids[::2] == ids[1::2], "seed replay failed")
                    require(all(0 < r["tokens"] <= 32 for r in rows), "bad sample length")
                else:
                    require(ids == expected and all(r["tokens"] == TOKENS for r in rows), "greedy parity failed")
                require(0 <= block["accepted"] <= block["offered"], "invalid counters")
                if name != "sampled" or label == "candidate":
                    require(block["accepted"] > 0, "missing accepted drafts")
                tokens += sum(r["tokens"] for r in rows)
                ns += sum(r["wall_ns"] for r in rows)
                offered += block["offered"]
                accepted += block["accepted"]
            rates[name][label] = dict(tokens=tokens, wall_ns=ns, tok_s=tokens * 1e9 / ns,
                                      offered=offered, accepted=accepted)
    return rates


def negative_control():
    def block(count, tokens, *, changed=False, accepted=1):
        rows = [dict(tokens=tokens, ids="b" if changed and i == 0 else "a", wall_ns=100) for i in range(count)]
        return {"rows": rows, "offered": 2, "accepted": accepted}

    good = dict(prompts="panel", cold=block(PANEL, TOKENS), warm=block(PANEL, TOKENS), sampled=block(4, 32))
    compare([good] * 4)
    for bad in (dict(good, prompts="other"), dict(good, cold=block(PANEL - 1, TOKENS)),
                dict(good, warm=block(PANEL, TOKENS - 1)), dict(good, sampled=block(4, 32, accepted=0)),
                dict(good, warm=block(PANEL, TOKENS, changed=True)), dict(good, sampled=block(4, 32, changed=True))):
        try:
            compare([good, bad, good, good])
        except ValueError:
            continue
        raise AssertionError("bad panel passed")
    return {"gate_caught": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--compare", nargs=4, type=Path, metavar=("A1", "B1", "B2", "A2"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if args.negative_control:
        output = negative_control()
    elif args.compare:
        output = compare([json.loads(p.read_text()) for p in args.compare])
    elif args.url and args.prompts:
        output = run(args.url, args.prompts)
    else:
        parser.error("supply --url and --prompts, --compare, or --negative-control")
    print(json.dumps(output, allow_nan=False))
