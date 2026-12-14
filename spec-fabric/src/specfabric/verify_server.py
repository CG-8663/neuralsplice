"""Session layer: VerifyServer (frame-speaking host of a verify engine)
and DraftClient (frame-speaking caller of a draft engine).

Both sides speak identical framing over TCP or Unix sockets; direction
is implied by role. The server checks the vocab fingerprint on every
step and refuses the session on mismatch — tokenizer drift is a
losslessness violation, not a warning.

Server binds are awaited (`start_unix`/`start_tcp` return the bound
`asyncio.Server`), so clients can connect deterministically: no socket
polling, no sleeps.
"""

from __future__ import annotations

import asyncio
import random
import traceback
from collections.abc import Sequence
from pathlib import Path

from . import transport
from .adapters import DraftEngine, VerifyEngine, make_verdict
from .protocol import (
    ProtocolError,
    VerifyVerdict,
    decode_draft_step,
    decode_prompt_frame,
    decode_verify_verdict,
    encode_draft_step,
    encode_prompt_frame,
    encode_verify_verdict,
)
from .sampling import emitted_tokens


class VerifyServer:
    """Owns a verify engine and answers draft steps with verdicts.

    Exactly-once semantics: a step_id is applied at most once per
    session; a retransmitted frame gets its original verdict replayed
    byte-for-byte (the TLA+ DedupBug property). The cache is bounded — a retransmission older than the
    window is a protocol error forcing a session restart, never a
    silent double-apply.
    """

    VERDICT_CACHE_MAX = 4096

    def __init__(self, verify: VerifyEngine, mode: str = "greedy", seed: int = 1234) -> None:
        self._verify = verify
        self._mode = mode
        self._seed = seed

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        rng = random.Random(self._seed).random
        verdict_cache: dict[int, tuple[bytes, bytes]] = {}  # step_id -> (request frame, verdict frame)
        watermark = -1  # highest applied step id
        try:
            context = list(decode_prompt_frame(await transport.read_frame(reader)))
            while True:
                raw = await transport.read_frame(reader)
                step = decode_draft_step(raw)
                if step.vocab != self._verify.vocab:
                    raise ProtocolError(
                        f"session vocab mismatch: draft {step.vocab} vs verify {self._verify.vocab}"
                    )
                cached = verdict_cache.get(step.step_id)
                if cached is not None:
                    if cached[0] != raw:
                        raise ProtocolError(
                            f"step id {step.step_id} retransmitted with different content:"
                            " same id must mean identical frame"
                        )
                    await transport.send_frame(writer, cached[1])
                    continue
                if step.step_id <= watermark:
                    raise ProtocolError(
                        f"step id {step.step_id} is at or below the applied watermark {watermark} "
                        "but outside the dedup window: restart the session with a fresh prompt frame"
                    )
                verdict = make_verdict(step, self._verify, self._mode, rng, context)
                context.extend(emitted_tokens(step.tokens, verdict))
                frame = encode_verify_verdict(verdict)
                verdict_cache[step.step_id] = (raw, frame)
                watermark = max(watermark, step.step_id)
                if len(verdict_cache) > self.VERDICT_CACHE_MAX:
                    del verdict_cache[next(iter(verdict_cache))]
                await transport.send_frame(writer, frame)
        except asyncio.IncompleteReadError:
            pass
        except (ProtocolError, ConnectionError) as exc:
            print(f"verify server: session ended: {exc}", flush=True)
        except Exception:
            # An unlisted failure (engine bug, OSError, ...) must not die
            # silently — the draft side only ever sees the socket EOF.
            traceback.print_exc()
        finally:
            writer.close()

    async def start_unix(self, path: Path | str) -> asyncio.Server:
        return await transport.bind_unix(path, self.handle_client)

    async def start_tcp(self, host: str, port: int) -> asyncio.Server:
        return await transport.bind_tcp(host, port, self.handle_client)


class DraftClient:
    """Connects to a VerifyServer, drives a draft engine, returns verdicts."""

    def __init__(self, draft: DraftEngine) -> None:
        self._draft = draft

    async def run(
        self,
        endpoint: str,
        prompt: Sequence[int],
        steps: int,
        depth: int = 4,
        on_emit=None,
    ) -> list[VerifyVerdict]:
        if endpoint.startswith("unix:"):
            reader, writer = await transport.connect_unix(endpoint[5:])
        else:
            host, port = endpoint.rsplit(":", 1)
            reader, writer = await transport.connect_tcp(host, int(port))
        context = list(prompt)
        verdicts: list[VerifyVerdict] = []
        try:
            await transport.send_frame(writer, encode_prompt_frame(prompt))
            for step_no in range(steps):
                step = self._draft.propose(context, depth, step_id=step_no)
                await transport.send_frame(writer, encode_draft_step(step))
                # StaleVerdictBug: a retransmit race can deliver a
                # verdict for an EARLIER step before ours; skip those
                # and apply only the matching id. A future id means the
                # server is ahead of us — refuse rather than guess.
                verdict = None
                while verdict is None or verdict.step_id != step_no:
                    raw = await transport.read_frame(reader, timeout=300.0)
                    candidate = decode_verify_verdict(raw)
                    if candidate.step_id > step_no:
                        raise ProtocolError(
                            f"received verdict for step {candidate.step_id} while awaiting {step_no}"
                        )
                    verdict = candidate
                if verdict.vocab != step.vocab:
                    raise ProtocolError("verdict vocab mismatch")
                emitted = emitted_tokens(step.tokens, verdict)
                context.extend(emitted)
                verdicts.append(verdict)
                if on_emit is not None and on_emit(step_no, step, verdict, emitted) is False:
                    break
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, asyncio.IncompleteReadError):
                pass
        return verdicts
