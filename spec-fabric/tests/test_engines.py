"""The engine bus: uniform surface, honest wire status, roster coverage."""

import unittest

from specfabric.engines.base import Role, Transport
from specfabric.engines.registry import (
    EngineNotAvailable,
    adapter,
    lookup,
    roster,
)


class TestRoster(unittest.TestCase):
    ROSTER = {"llamacpp", "mlx-local", "omarchy-mlx", "omlx", "mlx-serve", "vllm", "sglang",
              "tensorfold", "strata", "aurora-lily", "omarchy-ane",
              "ollama", "ik-llamacpp", "mistralrs", "tensorrt-llm", "exllamav3",
              "ktransformers", "magnitude", "aurora-lily", "vane", "yasakani"}

    def test_full_watched_roster_registered(self):
        self.assertEqual({e.engine_id for e in roster()}, self.ROSTER)

    def test_llamacpp_live_lookup_and_adapter(self):
        d = lookup("llamacpp", Role.DRAFT, Transport.HTTP)
        self.assertEqual(d.wire_status, "live")
        a = adapter("llamacpp")
        handle = a.open_draft("http://127.0.0.1:8144", Transport.HTTP, 151936, 123, depth=4)
        self.assertEqual(handle.vocab.vocab_size, 151936)
        handle2 = a.open_draft("127.0.0.1:8244", Transport.SF1_TCP, 151936, 123, depth=4)
        self.assertIn("sf1-sock-draft", handle2.name)
        with self.assertRaises(ValueError):
            a.open_draft("x", Transport.SHM, 1, 1)

    def test_planned_entries_refuse_with_gap(self):
        for engine_id, role, transport in (
            ("sglang", Role.DRAFT, Transport.HTTP),
            ("tensorfold", Role.VERIFY, Transport.HTTP),
            ("omarchy-ane", Role.DRAFT, Transport.LOCAL),
            ("omlx", Role.DRAFT, Transport.HTTP),
        ("ollama", Role.DRAFT, Transport.HTTP),
        ("magnitude", Role.VERIFY, Transport.LOCAL),
        ("ik-llamacpp", Role.DRAFT, Transport.SF1_TCP),
        ("mistralrs", Role.DRAFT, Transport.HTTP),
        ("tensorrt-llm", Role.VERIFY, Transport.HTTP),
        ("exllamav3", Role.DRAFT, Transport.HTTP),
        ("ktransformers", Role.VERIFY, Transport.HTTP),
        ("tensorfold", Role.DRAFT, Transport.SHM),
        ("strata", Role.DRAFT, Transport.SHM),
        ("aurora-lily", Role.VERIFY, Transport.SHM),
        ("llamacpp", Role.DRAFT, Transport.SHM),
        ):
            with self.assertRaises(EngineNotAvailable):
                lookup(engine_id, role, transport)

    def test_vllm_prefill_resolves_via_xkv_bus(self):
        d = lookup("vllm", Role.PREFILL, Transport.SHM)
        self.assertEqual(d.wire_status, "live")
        with self.assertRaises(EngineNotAvailable):
            adapter("vllm").open_draft("x", Transport.HTTP, 1, 1)

    def test_vane_routing_metadata(self):
        d = next(e for e in roster() if e.engine_id == "vane")
        self.assertEqual(d.wire_status, "planned")
        self.assertIn("HWX", d.gap)
        self.assertIn(Transport.LOCAL, d.caps.transports)
        self.assertIn(Role.PREFILL, d.caps.roles)
        with self.assertRaises(EngineNotAvailable):
            lookup("vane", Role.PREFILL, Transport.LOCAL)  # planned: not usable yet
        with self.assertRaises(EngineNotAvailable):
            adapter("vane").open_draft("x", Transport.LOCAL, 1, 1)

    def test_yasakani_routing_metadata(self):
        d = next(e for e in roster() if e.engine_id == "yasakani")
        self.assertEqual(d.wire_status, "planned")
        self.assertIn("LSP1", d.gap)
        for role in (Role.DRAFT, Role.VERIFY, Role.PREFILL, Role.DECODE):
            self.assertIn(role, d.caps.roles)
        with self.assertRaises(EngineNotAvailable):
            lookup("yasakani", Role.DRAFT, Transport.HTTP)
        with self.assertRaises(EngineNotAvailable):
            adapter("yasakani").open_draft("x", Transport.HTTP, 1, 1)

    def test_role_and_transport_gates(self):
        with self.assertRaises(EngineNotAvailable):
            lookup("llamacpp", Role.PREFILL, Transport.HTTP)  # resolves via xkv bus
        with self.assertRaises(EngineNotAvailable):
            lookup("vllm", Role.DRAFT, Transport.HTTP)


if __name__ == "__main__":
    unittest.main()
