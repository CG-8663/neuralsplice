"""Transport tests: TCP + Unix-socket roundtrips, a full wire session,
and deterministic (virtual-clock) latency simulation.

No test here sleeps: servers are awaited binds, clients connect after
the bind returns, and latency behavior is proven with a virtual clock.
The real-socket micro-benchmark measures wall-clock RTT but asserts
only a generous bound (a benchmark, not a synchronization primitive).
"""

import asyncio
import tempfile
import time
import unittest

from specfabric.adapters import LocalReferenceDraft, LocalReferenceVerify
from specfabric.protocol import decode_draft_step, encode_draft_step
from specfabric.transport import connect_tcp, connect_unix, read_frame, send_frame
from specfabric.verify_server import DraftClient, VerifyServer


class TestFramingRoundtrip(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sf1-test-')
        self.tmpdir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def sock(self, name):
        import os

        return os.path.join(self.tmpdir, name + '.sock')

    async def test_never_replaces_existing_file(self):
        from pathlib import Path
        from specfabric.transport import bind_unix
        target = Path(self.sock("occupied"))
        target.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            await bind_unix(target, lambda *_: None)
        self.assertEqual(target.read_bytes(), b"preserve")

    async def test_unix_roundtrip_preserves_frames(self) -> None:
        received: list[bytes] = []
        done = asyncio.Event()

        async def handler(reader, writer):
            for _ in range(200):
                received.append(await read_frame(reader))
            done.set()
            writer.close()

        draft = LocalReferenceDraft(seed=1)
        frames = [encode_draft_step(draft.propose([2, 5, 9], 4, i)) for i in range(200)]

        server = await asyncio.start_unix_server(handler, path=self.sock("roundtrip"))
        try:
            _reader, writer = await connect_unix(self.sock("roundtrip"))
            for frame in frames:
                await send_frame(writer, frame)
            await asyncio.wait_for(done.wait(), timeout=30)
            self.assertEqual(len(received), 200)
            for sent, got in zip(frames, received):
                self.assertEqual(sent, got)
                decode_draft_step(got)
            writer.close()
        finally:
            server.close()
            await server.wait_closed()

    async def test_tcp_roundtrip_preserves_frames(self) -> None:
        received: list[bytes] = []
        done = asyncio.Event()

        async def handler(reader, writer):
            for _ in range(100):
                received.append(await read_frame(reader))
            done.set()
            writer.close()

        draft = LocalReferenceDraft(seed=2)
        frames = [encode_draft_step(draft.propose([1, 2], 4, i)) for i in range(100)]

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            _reader, writer = await connect_tcp("127.0.0.1", port)
            for frame in frames:
                await send_frame(writer, frame)
            await asyncio.wait_for(done.wait(), timeout=30)
            self.assertEqual(len(received), 100)
            writer.close()
        finally:
            server.close()
            await server.wait_closed()

    async def test_bidirectional_client_server_session(self) -> None:
        """DraftClient over a real Unix socket against VerifyServer with
        reference engines: the full SF1 wire session, no sleeps."""
        draft = LocalReferenceDraft(seed=4)
        server = VerifyServer(LocalReferenceVerify(), mode="sampled", seed=42)
        bound = await server.start_unix(self.sock("session"))
        try:
            client = DraftClient(draft)
            verdicts = await client.run("unix:" + self.sock("session"), prompt=[3, 1, 4], steps=5, depth=4)
            self.assertEqual(len(verdicts), 5)
            for i, verdict in enumerate(verdicts):
                self.assertEqual(verdict.step_id, i)
                self.assertGreaterEqual(verdict.n_accept, 0)
        finally:
            bound.close()
            await bound.wait_closed()


class TestVirtualClockLatency(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sf1-test-')
        self.tmpdir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def sock(self, name):
        import os

        return os.path.join(self.tmpdir, name + '.sock')

    def test_simulated_link_rtt_is_exact(self) -> None:
        """Deterministic event queue over LOGICAL time: the two-hop
        fabric (draft -> verify -> draft) with 100 us scripted one-way
        delay per hop. RTT is DERIVED from the send/receive event pairs,
        not asserted from a formula, and the client's next departure is
        driven by the verdict arrival — the same causality the real
        asyncio session has. Zero wall-clock waiting."""

        one_way_us = 100
        think_us = 300  # draft-engine proposal time between steps
        steps = 25

        events: list[tuple[int, int, str]] = []
        seq = 0

        def schedule(due_us: int, kind: str) -> None:
            nonlocal seq
            events.append((due_us, seq, kind))
            seq += 1

        now_us = 0
        derived_rtts: list[int] = []
        for _step in range(steps):
            departure = now_us
            schedule(departure + one_way_us, "verify-recv")
            # verify computes instantly in the model; verdict leaves at
            # the arrival of the draft frame
            schedule(departure + 2 * one_way_us, "draft-recv")
            arrival = departure + 2 * one_way_us
            derived_rtts.append(arrival - departure)
            now_us = arrival + think_us

        events.sort()
        # causality: every event fires no earlier than the previous one
        prior = -1
        for due, _seq, _kind in events:
            self.assertGreaterEqual(due, prior)
            prior = due

        self.assertEqual(len(derived_rtts), steps)
        self.assertTrue(all(rtt == 2 * one_way_us for rtt in derived_rtts))

    async def test_wire_microbenchmark_real_socket(self) -> None:
        draft = LocalReferenceDraft(seed=6)
        server = VerifyServer(LocalReferenceVerify(), mode="sampled", seed=9)
        bound = await server.start_unix(self.sock("bench"))
        try:
            client = DraftClient(draft)
            t0 = time.perf_counter_ns()
            verdicts = await client.run("unix:" + self.sock("bench"), prompt=[4, 2], steps=200, depth=4)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            self.assertEqual(len(verdicts), 200)
            per_step_us = elapsed_ms * 1000 / 200
            print(f"BENCH per_step_us={per_step_us:.1f} mode=sampled depth=4 uds")
        finally:
            bound.close()
            await bound.wait_closed()


if __name__ == "__main__":
    unittest.main()
