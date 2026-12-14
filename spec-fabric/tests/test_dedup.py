"""Exactly-once semantics (TLA+ DedupBug):
retransmitted step frames must be replayed byte-for-byte and must never
re-extend the session context; step ids at or below the watermark but
outside the dedup window refuse the session instead of re-applying.
"""

import asyncio
import random
import tempfile
import unittest

from specfabric.adapters import (
    LocalReferenceDraft,
    LocalReferenceVerify,
    make_verdict,
)
from specfabric.protocol import (
    decode_draft_step,
    decode_prompt_frame,
    decode_verify_verdict,
    encode_draft_step,
    encode_prompt_frame,
    encode_verify_verdict,
)
from specfabric.sampling import emitted_tokens, verify_greedy
from specfabric.transport import connect_unix, read_frame, send_frame
from specfabric.verify_server import DraftClient, VerifyServer


class TestStepIdDedup(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sf1-test-')
        self.tmpdir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def sock(self, name):
        import os

        return os.path.join(self.tmpdir, name + '.sock')

    async def drop_client(self, writer):
        writer.close()
        try:
            await writer.wait_closed()
        except ConnectionError:
            pass

    async def test_retransmission_replays_verdict_and_applies_once(self) -> None:
        server = VerifyServer(LocalReferenceVerify(), mode="sampled", seed=1234)
        bound = await server.start_unix(self.sock("dedup"))
        try:
            draft = LocalReferenceDraft(seed=4)
            prompt = [3, 1, 4]
            rng = random.Random(1234).random  # mirrors the server's stream exactly

            reader, writer = await connect_unix(self.sock("dedup"))
            await send_frame(writer, encode_prompt_frame(prompt))

            step0 = draft.propose(prompt, 4, step_id=0)
            frame0 = encode_draft_step(step0)
            make_verdict(step0, LocalReferenceVerify(), "sampled", rng, prompt)  # consume step-0 draws
            await send_frame(writer, frame0)
            v0 = await read_frame(reader, timeout=60)
            context1 = prompt + list(emitted_tokens(step0.tokens, decode_verify_verdict(v0)))

            # retransmission: byte-identical verdict, and the server's
            # rng state must not have moved
            await send_frame(writer, frame0)
            v0_again = await read_frame(reader, timeout=60)
            self.assertEqual(v0, v0_again)

            step1 = draft.propose(context1, 4, step_id=1)
            expected_v1 = encode_verify_verdict(
                make_verdict(step1, LocalReferenceVerify(), "sampled", rng, context1)
            )
            await send_frame(writer, encode_draft_step(step1))
            v1 = await read_frame(reader, timeout=60)
            self.assertEqual(v1, expected_v1)
        finally:
            await self.drop_client(writer)
            bound.close()
            await bound.wait_closed()

    async def test_watermark_refuses_out_of_window_step(self) -> None:
        server = VerifyServer(LocalReferenceVerify(), mode="greedy", seed=7)
        server.VERDICT_CACHE_MAX = 2  # tiny window: step 0 evicted after two more
        bound = await server.start_unix(self.sock("dedup-wm"))
        try:
            draft = LocalReferenceDraft(seed=9)
            reader, writer = await connect_unix(self.sock("dedup-wm"))
            await send_frame(writer, encode_prompt_frame([5, 6, 7]))
            frames = [encode_draft_step(draft.propose([5, 6, 7], 4, i)) for i in range(3)]
            for frame in frames:
                await send_frame(writer, frame)
                await read_frame(reader, timeout=60)
            # step id 0 is now below the window: must refuse, not re-apply
            await send_frame(writer, frames[0])
            with self.assertRaises(asyncio.IncompleteReadError):
                while True:
                    await read_frame(reader, timeout=10)
        finally:
            await self.drop_client(writer)
            bound.close()
            await bound.wait_closed()


    async def test_conflicting_same_id_refuses_session(self) -> None:
        """same step id with different content
        must refuse, never replay a verdict it does not belong to."""
        server = VerifyServer(LocalReferenceVerify(), mode="greedy", seed=7)
        bound = await server.start_unix(self.sock("conflict"))
        try:
            draft = LocalReferenceDraft(seed=11)
            reader, writer = await connect_unix(self.sock("conflict"))
            await send_frame(writer, encode_prompt_frame([3, 1, 4]))
            good = encode_draft_step(draft.propose([3, 1, 4], 4, step_id=0))
            await send_frame(writer, good)
            await read_frame(reader, timeout=60)
            # same step id, different tokens: conflicting retransmission
            conflicting = encode_draft_step(
                LocalReferenceDraft(seed=99).propose([3, 1, 4], 4, step_id=0)
            )
            self.assertNotEqual(good, conflicting)
            await send_frame(writer, conflicting)
            with self.assertRaises(asyncio.IncompleteReadError):
                while True:
                    await read_frame(reader, timeout=10)
        finally:
            await self.drop_client(writer)
            bound.close()
            await bound.wait_closed()

    async def test_client_skips_stale_verdict(self) -> None:
        """StaleVerdictBug: a stale earlier-step verdict delivered
        before the current one must be skipped; the composed stream is
        unaffected."""

        draft = LocalReferenceDraft(seed=4)
        verify = LocalReferenceVerify()
        stale_frame = None

        async def handler(reader, writer):
            nonlocal stale_frame
            try:
                context = list(decode_prompt_frame(await read_frame(reader)))
                step0 = decode_draft_step(await read_frame(reader))
                argmax, _ = verify.verify(context, step0.tokens)
                verdict0 = verify_greedy(0, step0.vocab, argmax, step0.tokens)
                stale_frame = encode_verify_verdict(verdict0)
                await send_frame(writer, stale_frame)
                from specfabric.sampling import emitted_tokens as _emit
                context.extend(_emit(step0.tokens, verdict0))
                step1 = decode_draft_step(await read_frame(reader))
                argmax1, _ = verify.verify(context, step1.tokens)
                verdict1 = verify_greedy(1, step1.vocab, argmax1, step1.tokens)
                # retransmit race: stale verdict(0) ahead of verdict(1)
                await send_frame(writer, stale_frame)
                await send_frame(writer, encode_verify_verdict(verdict1))
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass

        bound = await asyncio.start_unix_server(handler, path=self.sock("stale"))
        try:
            client = DraftClient(draft)
            verdicts = await client.run("unix:" + self.sock("stale"), prompt=[2, 5, 9], steps=2, depth=4)
            self.assertEqual([v.step_id for v in verdicts], [0, 1])
        finally:
            bound.close()
            await bound.wait_closed()


if __name__ == "__main__":
    unittest.main()
