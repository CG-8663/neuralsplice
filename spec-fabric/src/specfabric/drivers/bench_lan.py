"""Milestone 2 benchmark: asymmetric 2-machine speculative decoding.

Arms:
  baseline  — verify engine alone, greedy, N tokens (wall-clock)
  composed  — SF1 fabric: draft engine (machine A) proposes, verify
              engine (machine B) scores; runs until N tokens
Parity — composed token ids must EQUAL baseline token ids exactly
(the lossless claim, on real asymmetric engines).

Both engines are llama.cpp HTTP servers; the SF1 session runs between
DraftClient and VerifyServer on the driving host.

Usage:
  PYTHONPATH=src python3 -m specfabric.drivers.bench_lan \
    --draft-url http://draft:8144 --verify-url http://target:8145 \
    --n-tokens 48 --depth 4
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from ..adapters import DraftEngine, LlamaCppDraft, LlamaCppVerifyGreedy, SockDraftProxy
from ..protocol import ProtocolError
from ..verify_server import DraftClient, VerifyServer


def _derive(base_url: str) -> tuple[int, int]:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/props")
    with urllib.request.urlopen(req, timeout=10) as resp:
        props = json.load(resp)
    model_path = props.get("model_path", "")
    n_vocab = int(props.get("n_vocab", 0) or 0)
    return n_vocab, int.from_bytes(hashlib.sha256(f"{model_path}:{n_vocab}".encode()).digest()[:8], "little")


def _tokenize(base_url: str, text: str) -> list[int]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(t) for t in json.load(resp)["tokens"]]


def native_baseline(host_port: str, prompt: list[int], n_tokens: int) -> tuple[list[int], float]:
    """Baseline against the native sf1_verify server: a B_GENERATE frame
    makes the SAME engine greedy-generate N tokens (same-build parity
    reference). Raw socket, SF1 framing inline."""
    import socket as _socket
    import struct as _struct

    def _frame(step_id: int, blocks):
        payload = b"".join(bytes([t]) + len(v).to_bytes(4, "little") + v for t, v in blocks)
        header = _struct.pack(
            "<IHHQIIQ", 0x53504643, 1, 0, step_id, 0, len(payload),
            int.from_bytes(hashlib.sha256(payload).digest()[:8], "little"),
        )
        body = header + payload
        return len(body).to_bytes(4, "little") + body

    prompt_frame = _frame(0, [(8, len(prompt).to_bytes(4, "little") + b"".join(
        t.to_bytes(4, "little") for t in prompt))])
    gen_frame = _frame(1, [(9, n_tokens.to_bytes(4, "little"))])

    host, port = host_port.rsplit(":", 1)
    t0 = time.perf_counter()
    with _socket.create_connection((host, int(port)), timeout=1800) as sock:
        sock.sendall(prompt_frame)
        sock.sendall(gen_frame)
        hdr = b""
        while len(hdr) < 4:
            chunk = sock.recv(4 - len(hdr))
            if not chunk:
                raise ProtocolError("native server closed during header")
            hdr += chunk
        (vlen,) = _struct.unpack("<I", hdr)
        vbuf = b""
        while len(vbuf) < vlen:
            chunk = sock.recv(vlen - len(vbuf))
            if not chunk:
                raise ProtocolError("native server closed during body")
            vbuf += chunk
    elapsed = time.perf_counter() - t0
    # walk blocks to B_GENERATED
    off = 32
    tokens: list[int] = []
    while off < len(vbuf):
        btype = vbuf[off]
        blen = int.from_bytes(vbuf[off + 1 : off + 5], "little")
        val = vbuf[off + 5 : off + 5 + blen]
        off += 5 + blen
        if btype == 10:
            (count,) = _struct.unpack_from("<I", val)
            tokens = [_struct.unpack_from("<I", val, 4 + 4 * i)[0] for i in range(count)]
    return tokens, elapsed


def baseline_greedy(base_url: str, prompt: list[int], n_tokens: int) -> tuple[list[int], float]:
    """Verify engine alone: one greedy completion, wall-clock timed."""
    body = json.dumps(
        {"prompt": prompt, "n_predict": n_tokens, "temperature": 0.0, "cache_prompt": False, "n_probs": 1}
    ).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        payload = json.load(resp)
    elapsed = time.perf_counter() - t0
    probs = payload.get("completion_probabilities") or []
    tokens = [int(e["id"]) for e in probs] or [int(t) for t in payload.get("tokens", [])]
    return tokens, elapsed


async def composed_arm(
    draft_url: str,
    verify_url: str,
    prompt: list[int],
    n_tokens: int,
    depth: int,
    bind_host: str,
    bind_port: int,
    native_verify: str = "",
    n_vocab: int = 0,
    fp: int = 0,
    draft_sock: str = "",
) -> tuple[list[int], float]:
    """SF1 loop until n_tokens are emitted; returns (tokens, elapsed).

    The loop stops at the first step that reaches the budget; a
    step can overshoot it by up to depth tokens, and elapsed INCLUDES
    that overshoot — the tok/s figure is computed on n_tokens, so the
    overshoot bias runs against the composed arm, never for it.
    """
    draft: DraftEngine
    if draft_sock:
        host, port = draft_sock.rsplit(":", 1)
        draft = SockDraftProxy(host, int(port), n_vocab, fp, depth=depth)
    else:
        draft = LlamaCppDraft(draft_url, n_vocab, fp, depth=depth)
    endpoint = native_verify or f"{bind_host}:{bind_port}"
    bound = None
    if not native_verify:
        verify = LlamaCppVerifyGreedy(verify_url, n_vocab, fp)
        server = VerifyServer(verify, mode="greedy", seed=1234)
        bound = await server.start_tcp(bind_host, bind_port)
    try:
        client = DraftClient(draft)
        composed: list[int] = []
        # each step emits >= 1 token even at zero acceptance, so n
        # steps always reach the budget; the callback stops the loop at
        # the first step that does
        def on_emit(_step_no, _step, _verdict, emitted):
            composed.extend(emitted)
            return len(composed) < n_tokens

        t0 = time.perf_counter()
        await client.run(
            endpoint, prompt, steps=n_tokens, depth=depth, on_emit=on_emit
        )
        elapsed = time.perf_counter() - t0
        return composed, elapsed
    finally:
        if bound is not None:
            bound.close()
            await bound.wait_closed()


async def run(args: argparse.Namespace) -> int:
    arms = args.arms
    if args.native_verify:
        if not args.verify_fp:
            print(
                "FATAL: native mode needs --verify-fp <hex16> (the fingerprint the "
                "native server echoes; --n-vocab defaults to 0 when the HTTP props "
                "endpoint does not report one)",
                file=sys.stderr,
            )
            return 64
        n_vocab, fp = args.n_vocab, int(args.verify_fp, 16)
    else:
        n_vocab, fp = _derive(args.verify_url)

    base_tokens: list[int] = []
    base_elapsed = 0.0
    comp_tokens: list[int] = []
    comp_elapsed = 0.0
    prompt: list[int] = []

    if arms in ("baseline", "both"):
        # RAM guard: one resident 27B model per host
        # at a time — the HTTP server runs ONLY during this arm
        if args.native_verify:
            prompt = _tokenize(args.draft_url, args.prompt)
            print("baseline: NATIVE verify engine alone (greedy)...", flush=True)
            base_tokens, base_elapsed = native_baseline(args.native_verify, prompt, args.n_tokens)
        else:
            prompt = _tokenize(args.verify_url, args.prompt)
            print("baseline: verify engine alone (greedy)...", flush=True)
            base_tokens, base_elapsed = baseline_greedy(args.verify_url, prompt, args.n_tokens)
        base_tps = len(base_tokens) / base_elapsed
        print(f"baseline: {len(base_tokens)} tokens in {base_elapsed:.1f}s = {base_tps:.2f} tok/s", flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(
                {"arm": "baseline", "prompt": prompt, "tokens": base_tokens,
                 "elapsed_s": round(base_elapsed, 3),
                 "tok_s": round(len(base_tokens) / base_elapsed, 3)}, indent=2) + "\n")

    if arms in ("composed", "both"):
        if args.baseline_file:
            base = json.loads(Path(args.baseline_file).read_text())
            base_tokens = base["tokens"]
            base_elapsed = float(base.get("elapsed_s") or 0.0)
            if base.get("prompt"):
                prompt = base["prompt"]  # same tokenizer on the target side
        if not prompt:
            prompt = _tokenize(args.draft_url if args.native_verify else args.verify_url, args.prompt)
        print(f"prompt tokens: {len(prompt)}", flush=True)
        print("composed: SF1 fabric (draft -> verify)...", flush=True)
        comp_all, comp_elapsed = await composed_arm(
            args.draft_url, args.verify_url, prompt, args.n_tokens, args.depth,
            args.bind_host, args.bind_port, native_verify=args.native_verify,
            n_vocab=n_vocab, fp=fp, draft_sock=args.draft_sock,
        )
        comp_tokens = comp_all[: args.n_tokens]
        comp_tps = len(comp_tokens) / comp_elapsed
        print(f"composed: {len(comp_tokens)} tokens in {comp_elapsed:.1f}s = {comp_tps:.2f} tok/s", flush=True)

    if arms == "baseline":
        return 0

    checked = min(len(base_tokens), len(comp_tokens))
    parity = (
        len(comp_tokens) == len(base_tokens) == args.n_tokens
        and base_tokens[:checked] == comp_tokens[:checked]
    )
    result = {
        "label": args.label,
        "draft_host": args.draft_url,
        "verify_host": args.verify_url,
        "prompt_tokens": len(prompt),
        "n_tokens": args.n_tokens,
        "depth": args.depth,
        "baseline_tok_s": round(len(base_tokens) / base_elapsed, 3) if base_elapsed else None,
        "composed_tok_s": round(len(comp_tokens) / comp_elapsed, 3) if comp_elapsed else None,
        "speedup": round((len(comp_tokens) / comp_elapsed) / (len(base_tokens) / base_elapsed), 3)
                   if base_elapsed and comp_elapsed and base_tokens else None,
        "token_parity": parity,
        "parity_tokens_checked": checked,
        "lossless": parity,
    }
    print(json.dumps(result, indent=2))
    if args.out and arms in ("both", "composed"):
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    if not parity:
        print("PARITY FAILURE — composed diverged from baseline", file=sys.stderr)
        return 4
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-url", required=True)
    p.add_argument("--draft-sock", default="",
                   help="host:port of a persistent SF1 draft proxy; replaces per-step HTTP propose")
    p.add_argument("--verify-url", required=True)
    p.add_argument("--prompt", default="The fastest way to verify a speculative decoding wire protocol is to run it end to end across two machines and compare every token the target would have emitted on its own. ")
    p.add_argument("--n-tokens", type=int, default=48)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--bind-host", default="127.0.0.1")
    p.add_argument("--bind-port", type=int, default=9437)
    p.add_argument("--native-verify", default="",
                   help="HOST:PORT of a native sf1_verify server (single llama_process per step); "
                        "verify-url is still used for baseline scoring")
    p.add_argument("--verify-fp", default="", help="hex fingerprint the native server echoes (native mode)")
    p.add_argument("--n-vocab", type=int, default=0, help="vocabulary size shared by the session (native mode)")
    p.add_argument("--arms", choices=("baseline", "composed", "both"), default="both",
                   help="RAM guard: run baseline (HTTP 27B up) and composed (native up) as "
                        "separate invocations so the two 27B residents never coexist")
    p.add_argument("--baseline-file", default="",
                   help="composed-only mode: baseline receipt from the baseline arm's --out")
    p.add_argument("--label", default="lan-run", help="receipt label; lands in the JSON result")
    p.add_argument("--out", default="", help="write the JSON result receipt to this path")
    args = p.parse_args()
    if args.n_tokens < 1:
        p.error("--n-tokens must be >= 1 (a zero-token run produces no rates)")
    try:
        return asyncio.run(run(args))
    except ProtocolError as exc:
        print(f"FATAL: protocol violation: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
