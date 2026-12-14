"""Driver (b): Linux omarchy-ane draft -> mlx-omarchy (Vulkan/Honeykrisp) verify.

Same-SoC path: the Apple Neural Engine drafts; the Apple GPU (Vulkan,
Honeykrisp-lineage driver under mlx-omarchy on Linux) verifies. Both
roles sit behind the same SF1 session layer as the LAN driver; on one
M-series SoC the frames ride a Unix-domain socket (the fabric's
"same-SoC" transport).

Endpoint reality tonight: the omarchy-ane *serving* surface does not
exist yet, so without --ane-url the driver runs the deterministic
reference draft over the identical wire and says so in its output; the
mlx-omarchy verify side is wired for the OpenAI-compatible completion
shape. Nothing here is faked: fallbacks are printed, and AneDraft
refuses (rather than guessing) until the serving surface ships.

Usage:
  python -m specfabric.drivers.ane_vulkan --reference-ok --steps 8
  python -m specfabric.drivers.ane_vulkan --ane-url http://127.0.0.1:9100 \
      --mlx-url http://127.0.0.1:9101 --model m --prompt-ids-file p.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from ..adapters import (
    DraftEngine,
    LocalReferenceDraft,
    LocalReferenceVerify,
)
from ..protocol import DraftStep, ProtocolError, VocabFingerprint
from ..sampling import acceptance_rate
from ..verify_server import DraftClient, VerifyServer


class AneDraft:
    """Draft adapter for the omarchy-ane runtime serving surface.

    Refuses until that surface exists; the driver routes around it with
    a printed fallback rather than pretending to draft on the ANE.
    """

    def __init__(self, base_url: str, vocab_size: int, fingerprint: int, depth: int, cover: float = 0.9) -> None:
        self._base = base_url.rstrip("/")
        self._depth = depth
        self._cover = cover
        self.vocab = VocabFingerprint(vocab_size, fingerprint)
        self.name = f"omarchy-ane-draft({base_url})"

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        raise NotImplementedError(
            "the omarchy-ane serving endpoint is not wired yet; "
            "run without --ane-url for the printed reference fallback"
        )


class MlxVulkanVerifyGreedy:
    """Verify adapter for mlx-omarchy's OpenAI-compatible endpoint.

    Greedy verification needs only the argmax stream: one completion
    per scored position, incremental on the server's prompt cache.
    """

    def __init__(self, base_url: str, model: str, vocab_size: int, fingerprint: int, timeout: float = 120.0) -> None:
        self._base = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self.vocab = VocabFingerprint(vocab_size, fingerprint)
        self.name = f"mlx-vulkan-verify({base_url})"

    def _next_token(self, prompt_ids: list[int]) -> int:
        body = json.dumps(
            {
                "model": self._model,
                "prompt": prompt_ids,
                "max_tokens": 1,
                "temperature": 0,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._base}/v1/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.load(resp)
        # token ids: OpenAI shape returns text; mlx-omarchy's server is
        # expected to expose the id (llama.cpp-compatible "tokens"
        # field or a numeric completion). Refuse ambiguous payloads.
        choices = payload.get("choices") or []
        if not choices:
            raise ProtocolError("mlx-omarchy verify returned no choices")
        token = choices[0].get("token_id")
        if token is None:
            raise ProtocolError(
                "mlx-omarchy verify payload has no token_id; argmax parity needs ids, not text"
            )
        return int(token)

    def verify(self, context: Sequence[int], drafted: Sequence[int]):
        argmax = [self._next_token([*context, *drafted[:i]]) for i in range(len(drafted))]
        argmax.append(self._next_token([*context, *drafted]))
        return argmax, None


def _reachable(url: str) -> bool:
    try:
        urllib.request.urlopen(url.rstrip("/") + "/props", timeout=5).close()
        return True
    except OSError:  # URLError subclasses OSError; probe may fail any way a socket can
        return False


def _fetch_props(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=5) as resp:
        return json.load(resp)


async def run(args: argparse.Namespace) -> int:
    ane_up = bool(args.ane_url) and await asyncio.to_thread(_reachable, args.ane_url)
    mlx_up = bool(args.mlx_url) and await asyncio.to_thread(_reachable, args.mlx_url)
    live = ane_up and mlx_up
    if not live and not args.reference_ok:
        print(
            json.dumps({"draft_live": ane_up, "verify_live": mlx_up, "error": "live endpoints absent"}),
            file=sys.stderr,
        )
        print("FATAL: pass --reference-ok for the printed deterministic fallback", file=sys.stderr)
        return 2

    if live:
        props = await asyncio.to_thread(_fetch_props, args.mlx_url)
        n_vocab = int(props.get("n_vocab", 0))
        fingerprint = int.from_bytes(hashlib.sha256(str(n_vocab).encode()).digest()[:8], "little")
        draft: DraftEngine = AneDraft(args.ane_url, n_vocab, fingerprint, args.depth)
        verify = MlxVulkanVerifyGreedy(args.mlx_url, args.model, n_vocab, fingerprint)
    else:
        draft = LocalReferenceDraft(seed=17)
        verify = LocalReferenceVerify()
        print("NOTE: reference engines over the SF1 wire; live endpoints absent (draft_live="
              f"{ane_up}, verify_live={mlx_up})")

    server = VerifyServer(verify, mode=args.mode, seed=args.seed)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="sf1-") as private:
        sock = Path(private) / "engine.sock"
        bound = await server.start_unix(sock)
        try:
            prompt = json.loads(Path(args.prompt_ids_file).read_text()) if args.prompt_ids_file else list(range(5, 37))
            client = DraftClient(draft)
            verdicts = await client.run(f"unix:{sock}", prompt, args.steps, args.depth)
        finally:
            bound.close()
            await bound.wait_closed()
    print(
        json.dumps(
            {
                "mode": args.mode,
                "steps": args.steps,
                "acceptance_rate": round(acceptance_rate(verdicts, args.depth), 4),
                "wire": "unix",
                "engines": {"draft": draft.name, "verify": verify.name},
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ane-url", default="")
    p.add_argument("--mlx-url", default="")
    p.add_argument("--model", default="draft-model")
    p.add_argument("--prompt-ids-file", default="")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--reference-ok", action="store_true")
    args = p.parse_args()
    try:
        return asyncio.run(run(args))
    except ProtocolError as exc:
        print(f"FATAL: protocol violation: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
