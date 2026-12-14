"""Driver (a): dGPU llama.cpp draft -> target verify over TCP.

Draft and target are llama-server HTTP endpoints (same protocol shape
works over 1GbE/10GbE/100GbE LAN or loopback); the SF1 frames between
DraftClient and VerifyServer run over raw TCP. `--selftest` points both
roles at one llama-server (draft = HTTP logprobs, verify = HTTP greedy
scoring), which exercises every wire byte without a second host.

Usage:
  python -m specfabric.drivers.llama_lan \
    --draft-url http://DRAFT_HOST:8081 --target-url http://TARGET_HOST:8082 \
    --prompt-ids-file prompt.json --steps 8 --mode greedy
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from ..adapters import LlamaCppDraft, LlamaCppVerifyGreedy
from ..protocol import NO_TOKEN, ProtocolError
from ..sampling import acceptance_rate
from ..verify_server import DraftClient, VerifyServer


def probe(base_url: str) -> dict:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/props")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.load(resp)


def derive_fingerprint(base_url: str) -> tuple[int, int]:
    """Vocab identity from the server's own metadata: model path hash +
    n_vocab. Both sides MUST derive the same values for the same model
    bytes; this is the tokenizer handshake the protocol demands."""
    props = probe(base_url)
    model_path = props.get("model_path", "")
    n_vocab = int(props.get("n_vocab", 0) or props.get("total_tokens", 0) or 0)
    fp = int.from_bytes(hashlib.sha256(f"{model_path}:{n_vocab}".encode()).digest()[:8], "little")
    return n_vocab, fp


def tokenize(base_url: str, text: str) -> list[int]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(t) for t in json.load(resp)["tokens"]]


async def run(args: argparse.Namespace) -> int:
    draft_n_vocab, draft_fp = derive_fingerprint(args.draft_url)
    target_n_vocab, target_fp = derive_fingerprint(args.target_url)
    if (draft_n_vocab, draft_fp) != (target_n_vocab, target_fp):
        print(
            f"FATAL: vocab fingerprints differ: draft=({draft_n_vocab},{draft_fp:#x}) "
            f"target=({target_n_vocab},{target_fp:#x})",
            file=sys.stderr,
        )
        return 2
    n_vocab, fp = draft_n_vocab, draft_fp

    draft = LlamaCppDraft(args.draft_url, n_vocab, fp, depth=args.depth)
    target = LlamaCppVerifyGreedy(args.target_url, n_vocab, fp)

    server = VerifyServer(target, mode=args.mode, seed=args.seed)
    bound = await server.start_tcp(args.bind_host, args.bind_port)
    try:
        if args.prompt_ids_file:
            prompt = json.loads(Path(args.prompt_ids_file).read_text())
        else:
            prompt = tokenize(
                args.draft_url,
                "The fastest way to verify a speculative decoding wire protocol is to run "
                "it end to end across two machines and compare every token. ",
            )
        client = DraftClient(draft)

        def on_emit(step_no, step, verdict, emitted):
            print(f"step {step_no}: accepted {verdict.n_accept}/{len(step.tokens)} emitted {emitted}")

        verdicts = await client.run(f"{args.bind_host}:{args.bind_port}", prompt, args.steps, args.depth, on_emit)
    finally:
        bound.close()
        await bound.wait_closed()
    rate = acceptance_rate(verdicts, args.depth)
    total = sum(
        v.n_accept + (v.resample_token != NO_TOKEN) + (v.bonus_token != NO_TOKEN) for v in verdicts
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "steps": args.steps,
                "depth": args.depth,
                "acceptance_rate": round(rate, 4),
                "tokens_emitted": total,
                "endpoint": f"{args.bind_host}:{args.bind_port}",
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-url", required=True)
    p.add_argument("--target-url", required=True)
    p.add_argument("--prompt-ids-file", default="")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    p.add_argument("--bind-host", default="127.0.0.1")
    p.add_argument("--bind-port", type=int, default=9437)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    try:
        return asyncio.run(run(args))
    except ProtocolError as exc:
        print(f"FATAL: protocol violation: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
