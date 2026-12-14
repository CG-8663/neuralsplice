"""The uniform engine adapter contract.

One minimal surface every inference engine slots into, for every role
(draft, verify, prefill, decode) and every transport (HTTP, SF1 socket,
shared memory, in-process). Engines with wire status PLANNED appear in
the registry with the named gap — the surface never grows per engine.

Roles and where they live:
- draft / verify: this package (SpecFabric wire, SF1 framing).
- prefill / decode: xkv-bridge (XKV tensor + paged-KV wire). The bus
  resolves them across packages by (engine, role, transport).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from ..protocol import DraftStep, VocabFingerprint


class Role(Enum):
    DRAFT = "draft"
    VERIFY = "verify"
    PREFILL = "prefill"
    DECODE = "decode"


class Transport(Enum):
    HTTP = "http"
    SF1_TCP = "sf1-tcp"
    SHM = "shm"
    LOCAL = "local"


@dataclass(frozen=True)
class EngineCaps:
    roles: frozenset[Role]
    transports: frozenset[Transport]


@dataclass(frozen=True)
class EngineDescriptor:
    """Static identity: one entry per watched engine.

    wire_status is "live" only when a real endpoint has served a real
    round trip on the fleet (receipt on file). Anything else is
    "planned" and names the gap — never a stub pretending to work.
    """

    engine_id: str
    vendor_family: str
    caps: EngineCaps
    wire_status: str  # "live" | "planned"
    gap: str = ""
    endpoints: tuple[str, ...] = field(default_factory=tuple)


class DraftHandle(Protocol):
    vocab: VocabFingerprint
    name: str

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep: ...


class VerifyHandle(Protocol):
    vocab: VocabFingerprint
    name: str

    def score_next(self, prefix: Sequence[int]) -> int: ...


class EngineAdapter(Protocol):
    """The one surface every engine implements. Nothing else leaks.

    The registry pairs this adapter with its EngineDescriptor; the
    adapter itself carries no metadata."""

    def open_draft(self, endpoint: str, transport: Transport, n_vocab: int, fingerprint: int,
                   depth: int = 4) -> DraftHandle: ...

    def open_verify(self, endpoint: str, transport: Transport, n_vocab: int, fingerprint: int,
                    ) -> VerifyHandle: ...
