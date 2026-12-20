"""The engine bus: registration and lookup for every watched engine.

The roster — llama.cpp, omarchy-mlx, oMLX, mlx-serve,
vLLM, SGLang, TensorFold, Strata, aurora-lily, omarchy-ane — all slots
in through the same EngineAdapter surface. Entries with wire_status
"planned" carry the named gap; nothing here fakes a live engine.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import EngineCaps, EngineDescriptor, Role, Transport


class EngineNotAvailable(LookupError):
    """The (engine, role, transport) slot exists on the roadmap but no
    live wire serves it yet. The gap names exactly what is missing."""


@dataclass(frozen=True)
class Entry:
    descriptor: EngineDescriptor
    factory: object  # callable(descriptor) -> EngineAdapter, set at import


_REGISTRY: dict[str, Entry] = {}


def register(descriptor: EngineDescriptor, factory: object) -> None:
    _REGISTRY[descriptor.engine_id] = Entry(descriptor, factory)


def lookup(engine_id: str, role: Role, transport: Transport) -> EngineDescriptor:
    entry = _REGISTRY.get(engine_id)
    if entry is None:
        raise EngineNotAvailable(f"unknown engine {engine_id!r}")
    d = entry.descriptor
    if role not in d.caps.roles:
        raise EngineNotAvailable(f"{engine_id} does not offer the {role.value} role (yet)")
    if transport not in d.caps.transports:
        raise EngineNotAvailable(f"{engine_id} has no {transport.value} transport (yet)")
    if d.wire_status != "live":
        raise EngineNotAvailable(f"{engine_id} wire is planned, gap: {d.gap}")
    return d


def adapter(engine_id: str):
    entry = _REGISTRY.get(engine_id)
    if entry is None:
        raise EngineNotAvailable(f"unknown engine {engine_id!r}")
    return entry.factory(entry.descriptor)


def roster() -> list[EngineDescriptor]:
    return [e.descriptor for e in _REGISTRY.values()]


def _llamacpp_factory(_descriptor: EngineDescriptor):
    from .llamacpp import LlamaCppAdapter

    return LlamaCppAdapter()


def _mlx_factory(_descriptor: EngineDescriptor):
    from .mlx import MlxHttpAdapter

    return MlxHttpAdapter()


def _unavailable_factory(d: EngineDescriptor):
    class _Unavailable:
        def open_draft(self, _endpoint: str, _transport: Transport, *_a, **_k):
            raise EngineNotAvailable(f"{d.engine_id} wire is planned, gap: {d.gap}")

        def open_verify(self, _endpoint: str, _transport: Transport, *_a, **_k):
            raise EngineNotAvailable(f"{d.engine_id} wire is planned, gap: {d.gap}")

    return _Unavailable()


def _bootstrap() -> None:
    live = Transport.HTTP
    any_t = frozenset(Transport)

    def caps(*roles: Role, transports: frozenset[Transport] = any_t) -> EngineCaps:
        return EngineCaps(roles=frozenset(roles), transports=transports)

    DRAFT, VERIFY, PREFILL, DECODE = Role

    register(EngineDescriptor(
        "llamacpp", "llama.cpp",
        caps(DRAFT, VERIFY, transports=frozenset({live, Transport.SF1_TCP})),
        "live",
        endpoints=("http /completion with n_probs + logprobs", "SF1 native verifier",),
    ), _llamacpp_factory)

    for engine_id, family in (("omarchy-mlx", "omarchy-mlx"), ("omlx", "oMLX"),
                              ("mlx-serve", "mlx-serve")):
        register(EngineDescriptor(
            engine_id, family,
            caps(DRAFT, VERIFY, transports=frozenset({live})),
            "planned",
            gap="same HTTP wire family as llama.cpp (/completion + logprobs); needs one "
                "live round trip against a fleet endpoint to flip to live",
        ), _mlx_factory)

    # In-process MLX verify is a DIFFERENT wire from the mlx HTTP family: the
    # engine loads the checkpoint locally and scores a draft window in one
    # forward over a persistent KV cache (MlxVerifyGreedy). Flipped to live by
    # the 2026-12-13 receipts (spec-fabric/receipts/2026-12-13-bench-d2.json,
    # -d4, -bench-draft--m1-mlx4b-verify-d6): llama.cpp HTTP draft ->
    # MlxVerifyGreedy(Qwen3-4B-4bit) on a 13-inch M1, token_parity true and
    # lossless true at depths 6/4/2, 96/96 tokens. The HTTP family ids above
    # stay planned until an mlx /completion endpoint round trip lands.
    register(EngineDescriptor(
        "mlx-local", "mlx in-process",
        caps(VERIFY, transports=frozenset({Transport.LOCAL})),
        "live",
        endpoints=("local MLX checkpoint dir (MlxVerifyGreedy, one-forward window verify)",),
    ), _mlx_factory)

    register(EngineDescriptor(
        "vllm", "vLLM",
        caps(PREFILL, DECODE, transports=frozenset({live, Transport.SF1_TCP, Transport.SHM})),
        "live",
        endpoints=("xkv-bridge decode-node HTTP service", "XKV paged adapter",),
    ), _unavailable_factory)  # prefill/decode resolve via the xkv-bridge bus, not here

    register(EngineDescriptor(
        "sglang", "SGLang", caps(DRAFT, VERIFY), "planned",
        gap="OpenAI-compatible endpoint with logprobs exists; need a fleet endpoint "
            "and a round trip",
    ), _unavailable_factory)

    # 36-engine survey additions. Same uniform surface, no
    # engine-specific leakage; each names its gap.
    for engine_id, family, gap in (
        ("ollama", "Ollama",
         "llama.cpp + MLX cores; the OpenAI-compat API must expose top-k logprobs "
         "before the draft/verify roles wire up"),
        ("ik-llamacpp", "ik_llama.cpp",
         "llama.cpp wire family (its server carries /completion + logprobs); first "
         "fleet round trip flips it live"),
        ("mistralrs", "mistral.rs",
         "OpenAI-compatible API with logprobs; first fleet round trip flips it live"),
        ("tensorrt-llm", "TensorRT-LLM",
         "Triton LLM API with logprobs; needs a fleet endpoint and a round trip"),
        ("exllamav3", "ExLlamaV3",
         "exllamav3 server API; needs a fleet endpoint and a round trip"),
        ("ktransformers", "ktransformers",
         "OpenAI-compatible MoE-offload server; needs a fleet endpoint and a round trip"),
        ("magnitude", "Magnitude",
         "Rust GPU+RAM+NVMe MoE engine (Linux ARM64); serving API not yet mapped "
         "onto the bus; research + first round trip pending"),
    ):
        register(EngineDescriptor(
            engine_id, family, caps(DRAFT, VERIFY), "planned", gap=gap,
        ), _unavailable_factory)

    for engine_id, family, gap2 in (
        ("tensorfold", "tensorfold",
         "upstream serving API not yet mapped onto the bus; research + first "
         "round trip pending"),
        ("strata", "strata",
         "upstream serving API not yet mapped onto the bus; research + first "
         "round trip pending"),
        ("yasakani", "YASAKANI",
         "OpenAI-compatible HTTP endpoint on :8765 (composer 'yasakani' family "
         "probes it live); speculation runs in-engine (Q8 DFlash2 tree-8 "
         "drafter / specx wide-copy) with no external draft seam — a native "
         "LSP1 worker is the missing wire before draft/verify roles flip live"),
    ):
        register(EngineDescriptor(
            engine_id, family, caps(DRAFT, VERIFY, PREFILL, DECODE), "planned",
            gap=gap2,
        ), _unavailable_factory)

    register(EngineDescriptor(
        "aurora-lily", "aurora-lily",
        caps(Role.DRAFT, Role.VERIFY, Role.DECODE,
             transports=frozenset({Transport.LOCAL})),
        "planned",
        gap="upstream qwen4exp DFlash2/MTP drafters are merged (#140, 5caab328) but "
            "no fleet endpoint serves them yet; first in-process round trip flips it "
            "live — the dual-drafter reactive switcher (EWMA trigger, probe window, "
            "measured-winner lock, cooldown) is the reference scheduler policy for "
            "Composer on this bus",
    ), _unavailable_factory)

    register(EngineDescriptor(
        "vane", "aurora-vane",
        caps(Role.PREFILL, Role.DECODE,
             transports=frozenset({Transport.LOCAL})),
        "planned",
        gap="Lean 4 formally verified ANE H16/H17 compiler + Go arm64 vane-runner "
            "over /dev/accel/accel0 (aurora-silicon/vane, hardware-evidenced); "
            "first bus round trip = run a compiled HWX task through the runner "
            "on the fleet and flip live. Pairs with the omarchy-ane LOCAL slot: "
            "vane is the verified compile+run path for the ANE family",
    ), _unavailable_factory)

    register(EngineDescriptor(
        "omarchy-ane", "omarchy-ane",
        caps(DRAFT, VERIFY, transports=frozenset({Transport.LOCAL})),
        "planned",
        gap="ANE runtime has no HTTP/SF1 server yet; in-process handle is the first "
            "milestone (single-machine loopback/shm roster slot)",
    ), _unavailable_factory)


_bootstrap()
