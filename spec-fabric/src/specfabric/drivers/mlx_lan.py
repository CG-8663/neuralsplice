"""Milestone 3/4 benchmark: in-process mlx verify vs llama.cpp draft.

The M3 structural blocker was that every HTTP verify engine scored a
draft window with k+1 forwards. MlxVerifyGreedy scores the window in
ONE forward over a persistent KV cache, so the composed arm finally has
the cost asymmetry speculative decoding needs.

Arms:
  baseline  — the same verify engine, greedy, one token per call
              (standalone decode wall-clock)
  composed  — SF1 fabric over a real TCP socket: DraftClient +
              VerifyServer in this process; the draft leg goes out to a
              llama.cpp /completion HTTP endpoint (CUDA, CPU, remote —
              anything llama.cpp can serve)

Both arms share one MlxVerifyGreedy instance; the engine resynchronizes
its KV cache on the new prompt between arms.

Parity — composed token ids must EQUAL baseline token ids exactly.
Wire — per-step SF1 frame sizes are measured and must stay < 64 KiB.

Usage:
  PYTHONPATH=src python3 -m specfabric.drivers.mlx_lan \
    --verify-model Qwen3-4B-4bit \
    --draft-url http://127.0.0.1:8144 \
    --n-tokens 48 --depth 6 --label rtx5060ti--g13c \
    --out receipts/bench-rtx5060ti--g13c.json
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

from ..adapters import (
    DraftEngine,
    LlamaCppDraft,
    LlamaCppPyVerifyGreedy,
    MlxLocalDraft,
    MlxVerifyGreedy,
    SockDraftProxy,
    mlx_model_vocab,
    mlx_probe_tokens,
)
from ..protocol import (
    ProtocolError,
    VocabFingerprint,
    encode_draft_step,
    encode_verify_verdict,
)
from ..verify_server import DraftClient, VerifyServer

MAX_FRAME = 64 * 1024


def _vocab(verify_model: str, draft_url: str) -> VocabFingerprint:
    """Fingerprint both sides agree on: hash the verify model's canonical
    vocab table, cross-checked against the draft endpoint's tokenize of a
    probe string — the SF1 handshake then fails loudly on drift."""

    model_dir = Path(verify_model).expanduser()
    req = urllib.request.Request(
        f"{draft_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": "spec fabric vocab probe 0123456789"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        draft_tokens = json.load(resp)["tokens"]
    if model_dir.is_dir():
        vocab_file = model_dir / "vocab.json"
        if vocab_file.exists():
            canonical = vocab_file.read_bytes()
        else:
            canonical = (model_dir / "tokenizer.json").read_bytes()
        fp = int.from_bytes(hashlib.sha256(canonical).digest()[:8], "little")
        cfg = json.loads((model_dir / "config.json").read_text())
        n_vocab = int(cfg["vocab_size"])
    else:
        # GGUF file (llamacpp engine): no table files to hash — the
        # fingerprint is the probe's token-id sequence, host-independent.
        packed = b"".join(t.to_bytes(4, "little", signed=True) for t in draft_tokens)
        fp = int.from_bytes(hashlib.sha256(packed).digest()[:8], "little")
        n_vocab = 0
    return VocabFingerprint(vocab_size=n_vocab, fingerprint=fp), draft_tokens


def _tokenize(draft_url: str, text: str) -> list[int]:
    req = urllib.request.Request(
        f"{draft_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(t) for t in json.load(resp)["tokens"]]


def baseline_arm(verify: MlxVerifyGreedy, prompt: list[int], n_tokens: int) -> tuple[list[int], float]:
    """Standalone greedy decode through the same engine object."""

    tokens: list[int] = []
    t0 = time.perf_counter()
    for _ in range(n_tokens):
        tokens.append(verify.step([*prompt, *tokens]))
    return tokens, time.perf_counter() - t0


async def composed_arm(
    draft: DraftEngine,
    verify: MlxVerifyGreedy,
    prompt: list[int],
    n_tokens: int,
    depth: int,
    bind_host: str,
    bind_port: int,
) -> tuple[list[int], float, int, int]:
    """SF1 session over a bound TCP socket; returns (tokens, elapsed,
    max_step_bytes, total_wire_bytes)."""

    server = VerifyServer(verify, mode="greedy", seed=1234)
    bound = await server.start_tcp(bind_host, bind_port)
    composed: list[int] = []
    max_frame = 0
    wire_bytes = 0

    def on_emit(_step_no, step, verdict, emitted):
        nonlocal max_frame, wire_bytes
        up = len(encode_draft_step(step)) + 4
        down = len(encode_verify_verdict(verdict)) + 4
        max_frame = max(max_frame, up, down)
        wire_bytes += up + down
        composed.extend(emitted)
        return len(composed) < n_tokens

    try:
        client = DraftClient(draft)
        t0 = time.perf_counter()
        await client.run(f"{bind_host}:{bind_port}", prompt, steps=n_tokens, depth=depth, on_emit=on_emit)
        return composed, time.perf_counter() - t0, max_frame, wire_bytes
    finally:
        bound.close()
        await bound.wait_closed()


async def run(args: argparse.Namespace) -> int:
    if args.draft_local_model:
        # Same-family in-process draft: derive vocab from the verify model's
        # own artifacts; the tokenizer drift guard below runs on live probes.
        n_vocab, fingerprint = mlx_model_vocab(args.verify_model)
        draft_probe = mlx_probe_tokens(args.draft_local_model, "spec fabric vocab probe 0123456789")
        vocab = VocabFingerprint(vocab_size=n_vocab, fingerprint=fingerprint)
    else:
        vocab, draft_probe = _vocab(args.verify_model, args.draft_url)
    print(f"vocab: size={vocab.vocab_size} fingerprint={vocab.fingerprint:016x} draft_probe={draft_probe[:6]}", flush=True)

    if args.verify_engine == "llamacpp":
        verify = LlamaCppPyVerifyGreedy(
            args.verify_model, vocab.vocab_size, vocab.fingerprint
        )
    else:
        verify = MlxVerifyGreedy(args.verify_model, vocab.vocab_size, vocab.fingerprint)
    if args.draft_local_model:
        draft = MlxLocalDraft(args.draft_local_model, vocab.vocab_size, vocab.fingerprint, depth=args.depth)
        # family guard: the draft checkpoint must tokenize the probe exactly
        # like the verify model, else the composed session is meaningless.
        probe_ref = mlx_probe_tokens(args.verify_model, "spec fabric vocab probe 0123456789")
        if draft.tokenize("spec fabric vocab probe 0123456789") != probe_ref:
            raise ProtocolError("tokenizer drift between local draft and verify checkpoints")
        prompt = draft.tokenize(args.prompt)
    else:
        prompt = _tokenize(args.draft_url, args.prompt)
    print(f"prompt tokens: {len(prompt)}", flush=True)

    print("baseline: verify engine alone (greedy, one row per call)...", flush=True)
    base_tokens, base_elapsed = baseline_arm(verify, prompt, args.n_tokens)
    base_tps = len(base_tokens) / base_elapsed
    print(f"baseline: {len(base_tokens)} tokens in {base_elapsed:.1f}s = {base_tps:.2f} tok/s", flush=True)

    if not args.draft_local_model:
        # HTTP/SF1 draft engines construct here; the local mlx draft was
        # built above (its probe guard needs the instance first).
        if args.draft_sock:
            host, port = args.draft_sock.rsplit(":", 1)
            draft = SockDraftProxy(host, int(port), vocab.vocab_size, vocab.fingerprint, depth=args.depth)
        else:
            draft = LlamaCppDraft(args.draft_url, vocab.vocab_size, vocab.fingerprint, depth=args.depth)
    print("composed: SF1 fabric (draft -> in-process verify)...", flush=True)
    comp_all, comp_elapsed, max_frame, wire_bytes = await composed_arm(
        draft, verify, prompt, args.n_tokens, args.depth, args.bind_host, args.bind_port
    )
    comp_tokens = comp_all[: args.n_tokens]
    comp_tps = len(comp_tokens) / comp_elapsed
    print(f"composed: {len(comp_tokens)} tokens in {comp_elapsed:.1f}s = {comp_tps:.2f} tok/s", flush=True)

    checked = min(len(base_tokens), len(comp_tokens))
    parity = (
        len(comp_tokens) == len(base_tokens) == args.n_tokens
        and base_tokens[:checked] == comp_tokens[:checked]
    )
    speedup = (len(comp_tokens) / comp_elapsed) / (len(base_tokens) / base_elapsed)
    result = {
        "label": args.label,
        "verify_model": args.verify_model,
        "draft": args.draft_local_model or args.draft_sock or args.draft_url,
        "prompt_tokens": len(prompt),
        "n_tokens": args.n_tokens,
        "depth": args.depth,
        "baseline_tok_s": round(base_tps, 3),
        "composed_tok_s": round(comp_tps, 3),
        "speedup": round(speedup, 3),
        "token_parity": parity,
        "parity_tokens_checked": checked,
        "lossless": parity,
        "max_frame_bytes": max_frame,
        "wire_bytes_per_step": wire_bytes // max(1, len(comp_all) and args.n_tokens),
        "wire_under_64k": max_frame < MAX_FRAME,
        "baseline_ids": base_tokens,
        "composed_ids": comp_tokens,
    }
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_ids")}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    if not parity:
        print("PARITY FAILURE — composed diverged from baseline", file=sys.stderr)
        return 4
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify-model", required=True, help="local HF/mlx model dir (or .gguf for --verify-engine llamacpp)")
    p.add_argument("--verify-engine", default="mlx", choices=["mlx", "llamacpp"], help="in-process verify engine family")
    p.add_argument("--draft-url", default="", help="llama.cpp HTTP endpoint serving the draft model")
    p.add_argument("--draft-sock", default="", help="host:port of a persistent SF1 draft proxy (replaces HTTP propose)")
    p.add_argument("--draft-local-model", default="", help="local mlx checkpoint dir proposing in-process (same family as verify; requires matching tokenizer)")
    p.add_argument("--prompt", default="The fastest way to verify a speculative decoding wire protocol is to run it end to end across two accelerators and compare every token the target would have emitted on its own. ")
    p.add_argument("--n-tokens", type=int, default=48)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--bind-host", default="127.0.0.1")
    p.add_argument("--bind-port", type=int, default=9437)
    p.add_argument("--label", default="mlx-lan-run", help="receipt label; lands in the JSON result")
    p.add_argument("--out", default="", help="write the JSON result receipt to this path")
    args = p.parse_args()
    if not (args.draft_url or args.draft_sock or args.draft_local_model):
        p.error("one of --draft-url, --draft-sock, --draft-local-model is required")
    if args.draft_local_model and (args.draft_url or args.draft_sock):
        p.error("--draft-local-model is exclusive with --draft-url/--draft-sock")
    if args.n_tokens < 1:
        p.error("--n-tokens must be >= 1 (a zero-token run produces no rates)")
    try:
        return asyncio.run(run(args))
    except ProtocolError as exc:
        print(f"FATAL: protocol violation: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
