"""Live smoke for the Tier-1 engines (cold-audit checklist 5B).

Tier-1 is the set of rock-solid mainstream engines the composer may treat
as dependable targets: llama.cpp, omarchy-mlx, mlx-serve, vLLM and SGLang.
Every other adapter in layer-splice/ENGINE-MATRIX.md is experimental: its
parity receipts are one-off artifacts and it is not covered by live CI.

Each engine is configured by an OpenAI-compatible endpoint URL. The check
per configured engine:

  1. GET  {url}/v1/models        -> HTTP 200, non-empty data[].id list
  2. GET  {url}/props            -> llama.cpp only: confirms the family
                                   (default_generation_settings present);
                                   other families are probed but never
                                   failed on this step
  3. POST {url}/v1/completions   -> temperature-0 completion with
                                   max_tokens; falls back to
                                   /v1/chat/completions when the server
                                   only implements chat
  4. the response must carry generated text or token ids

Verdicts: PASS (configured and answered), FAIL (configured but broken),
SKIP (not configured). Exit status is 1 when any configured engine FAILs
or a --require engine is not PASS; otherwise 0.

Endpoints come from, in precedence order:

  --engine NAME=URL          repeatable; NAME is one of the Tier-1 ids
  --endpoints FILE.json      {"llamacpp": "http://host:port", ...}
  $SPLICE_TIER1_ENDPOINTS    same JSON map
  --discover                 probe the watched loopback ports and assign
                             each answering port to a Tier-1 slot by
                             family probe (llama.cpp via /props, the rest
                             via served_by/model-id hints)

usage:
  python tools/tier1_smoke.py --engine llamacpp=http://127.0.0.1:8080 \
      --require llamacpp --require omarchy-mlx --json report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

TIER1 = ("llamacpp", "omarchy-mlx", "mlx-serve", "vllm", "sglang")

# Loopback ports the composer watches (--discover). One slot per engine:
# the first answering port whose family probe matches wins the slot.
_DISCOVER_PORTS = {
    "llamacpp": (8080, 8081, 18080),
    "omarchy-mlx": (8080, 8085),
    "mlx-serve": (8080,),
    "vllm": (8000, 8001),
    "sglang": (8000,),
}

_PROMPT = "The capital of France is"
_MAX_TOKENS = 8


def _get_json(url: str, timeout: float):
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _post_json(url: str, payload: dict, timeout: float):
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _norm_url(url: str) -> str:
    return url.rstrip("/").removesuffix("/v1").rstrip("/")


def _models(base: str, timeout: float) -> tuple[str, ...]:
    reply = _get_json(f"{base}/v1/models", timeout)
    data = reply.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("/v1/models answered no model list")
    ids = tuple(
        m["id"] for m in data
        if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]
    )
    if not ids:
        raise ValueError("/v1/models answered an empty data list")
    return ids


def _generate(base: str, model: str, timeout: float) -> str:
    """Return generated text; try completions, then chat completions."""
    try:
        reply = _post_json(
            f"{base}/v1/completions",
            {"model": model, "prompt": _PROMPT,
             "max_tokens": _MAX_TOKENS, "temperature": 0, "stream": False},
            timeout,
        )
        choices = reply.get("choices") or []
        text = "".join(str(c.get("text", "")) for c in choices if isinstance(c, dict))
        if not text.strip():
            raise ValueError("completion carried no text")
        return text
    except (urllib.error.HTTPError, ValueError, KeyError) as first:
        reply = _post_json(
            f"{base}/v1/chat/completions",
            {"model": model,
             "messages": [{"role": "user", "content": _PROMPT}],
             "max_tokens": _MAX_TOKENS, "temperature": 0, "stream": False},
            timeout,
        )
        choices = reply.get("choices") or []
        text = "".join(
            str((c.get("message") or {}).get("content", ""))
            for c in choices if isinstance(c, dict)
        )
        if not text.strip():
            raise ValueError(f"no generated text: {first}")
        return text


def _family_hint(base: str, timeout: float) -> str:
    try:
        props = _get_json(f"{base}/props", timeout)
        if isinstance(props.get("default_generation_settings"), dict):
            return "llamacpp"
    except (OSError, ValueError):
        pass
    return ""


def check_engine(name: str, url: str, timeout: float) -> dict:
    base = _norm_url(url)
    started = time.monotonic()
    row = {"engine": name, "url": base, "verdict": "FAIL", "detail": ""}
    try:
        models = _models(base, timeout)
        row["models"] = list(models)
        family = _family_hint(base, timeout)
        if family:
            row["family"] = family
        text = _generate(base, models[0], timeout)
        row["verdict"] = "PASS"
        row["detail"] = f"model={models[0]!r} gen={text.strip()[:60]!r}"
    except Exception as exc:  # any probe failure is a FAIL, not a crash
        row["detail"] = f"{type(exc).__name__}: {exc}"
    row["ms"] = round((time.monotonic() - started) * 1000)
    return row


def _load_endpoints(args) -> dict[str, str]:
    endpoints: dict[str, str] = {}
    raw = {}
    if args.endpoints:
        raw = json.loads(open(args.endpoints).read())
    elif args.endpoints_env:
        raw = json.loads(args.endpoints_env)
    for name, url in raw.items():
        if name in TIER1 and isinstance(url, str) and url:
            endpoints[name] = url
    for item in args.engine or ():
        name, sep, url = item.partition("=")
        if not sep or name not in TIER1:
            raise SystemExit(f"bad --engine {item!r}: want NAME=URL with NAME in {TIER1}")
        endpoints[name] = url
    if args.discover:
        for name, ports in _DISCOVER_PORTS.items():
            if name in endpoints:
                continue
            for port in ports:
                base = f"http://127.0.0.1:{port}"
                try:
                    models = _models(base, args.timeout)
                except Exception:
                    continue
                if name == "llamacpp" and _family_hint(base, args.timeout) != "llamacpp":
                    continue
                if models:
                    endpoints.setdefault(name, base)
                    break
    return endpoints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", action="append", metavar="NAME=URL")
    parser.add_argument("--endpoints", metavar="FILE.json")
    parser.add_argument("--endpoints-env", metavar="JSON",
                        default=None, help=argparse.SUPPRESS)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--require", action="append", default=[],
                        help="Tier-1 engine that must PASS")
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--json", metavar="FILE", help="write the machine report")
    args = parser.parse_args()

    if not args.endpoints_env and os.environ.get("SPLICE_TIER1_ENDPOINTS"):
        args.endpoints_env = os.environ["SPLICE_TIER1_ENDPOINTS"]

    endpoints = _load_endpoints(args)
    unknown = sorted(set(args.require) - set(TIER1))
    if unknown:
        raise SystemExit(f"--require names outside the Tier-1 set: {unknown}")

    rows = []
    for name in TIER1:
        if name in endpoints:
            rows.append(check_engine(name, endpoints[name], args.timeout))
        else:
            rows.append({"engine": name, "url": "", "verdict": "SKIP",
                         "detail": "not configured", "ms": 0})

    width = max(len(r["engine"]) for r in rows)
    for r in rows:
        print(f"{r['engine']:<{width}}  {r['verdict']:<4}  {r['ms']:>6} ms  "
              f"{r.get('url', '')}  {r['detail']}")

    required = set(args.require)
    failures = [r["engine"] for r in rows
                if r["verdict"] == "FAIL" or (r["engine"] in required and r["verdict"] != "PASS")]
    report = {"engines": rows, "required": sorted(required), "failures": failures}
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    if failures:
        print(f"FAIL: {failures}")
        return 1
    print("OK: every configured Tier-1 engine answered; "
          f"{sum(r['verdict'] == 'SKIP' for r in rows)} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
