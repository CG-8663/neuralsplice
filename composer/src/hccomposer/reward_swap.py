"""Frostbite-style reward swapping without weakening correctness or resource gates.

Latency and VRAM are separate minimization objectives. Callers may swap the active reward,
but only exact raw FP32 output (0 ULP) admits an engine to the Pareto frontier.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from hccomposer import policy_tune


@dataclass(frozen=True)
class Measurement:
    name: str
    latency_s: float
    vram_bytes: int
    output: bytes


@dataclass(frozen=True)
class Verdict:
    chosen: str | None
    frontier: tuple[str, ...]
    rejected: dict[str, str]


def exact_fp32(reference: bytes, output: bytes) -> bool:
    return bool(output) and len(output) % 4 == 0 and output == reference


def _rejection(
    engine: Measurement, reference: bytes, latency_limit_s: float | None, vram_limit_bytes: int | None
) -> str | None:
    if not math.isfinite(engine.latency_s) or engine.latency_s <= 0 or engine.vram_bytes < 0:
        return "invalid metrics"
    if not exact_fp32(reference, engine.output):
        return "0-ULP parity"
    if latency_limit_s is not None and engine.latency_s > latency_limit_s:
        return "latency limit"
    if vram_limit_bytes is not None and engine.vram_bytes > vram_limit_bytes:
        return "VRAM limit"
    return None


def _dominated(engine: Measurement, admitted: Sequence[Measurement]) -> bool:
    return any(
        other.latency_s <= engine.latency_s
        and other.vram_bytes <= engine.vram_bytes
        and (other.latency_s < engine.latency_s or other.vram_bytes < engine.vram_bytes)
        for other in admitted
        if other is not engine
    )


def _reward_key(engine: Measurement, reward: Literal["latency", "vram"]):
    return (engine.latency_s if reward == "latency" else engine.vram_bytes, engine.name)


def _validate(reference: bytes, reward: str) -> None:
    if not reference or len(reference) % 4:
        raise ValueError("reference output must be non-empty FP32 bytes")
    if reward not in ("latency", "vram"):
        raise ValueError("reward must be latency or vram")


def select(
    engines: list[Measurement],
    *,
    reference_output: bytes,
    reward: Literal["latency", "vram"],
    latency_limit_s: float | None = None,
    vram_limit_bytes: int | None = None,
) -> Verdict:
    """Select one exactly equivalent engine; lower latency/VRAM break each other's ties."""
    _validate(reference_output, reward)
    admitted: list[Measurement] = []
    rejected: dict[str, str] = {}
    for engine in engines:
        reason = _rejection(engine, reference_output, latency_limit_s, vram_limit_bytes)
        if reason is None:
            admitted.append(engine)
        else:
            rejected[engine.name] = reason
    frontier = [engine for engine in admitted if not _dominated(engine, admitted)]
    for engine in admitted:
        if engine not in frontier:
            rejected[engine.name] = "dominated"
    if not frontier:
        return Verdict(None, (), rejected)
    chosen = min(frontier, key=lambda engine: _reward_key(engine, reward))
    return Verdict(chosen.name, tuple(engine.name for engine in frontier), rejected)


def tune(
    *,
    candidates: Sequence[str],
    bench: policy_tune.Bench,
    parity: policy_tune.Parity,
    reward: Literal["latency", "vram"],
    vram: Callable[[str], int] | None = None,
    output_bits: Callable[[str], bytes] | None = None,
    reference_bits: bytes | None = None,
    latency_limit_s: float | None = None,
    vram_limit_bytes: int | None = None,
    model: str = "",
    host: str = "",
) -> policy_tune.Tuned:
    """Reuse the real policy bench/parity loop, then swap latency/VRAM rewards exactly."""
    if vram is None or output_bits is None or reference_bits is None:
        raise ValueError("reward-swap gates require vram and raw FP32 reference/output measurements")
    exact, rejected = [], {}
    for config in candidates:
        if exact_fp32(reference_bits, output_bits(config)):
            exact.append(config)
        else:
            rejected[config] = ("0-ULP parity",)
    tuned = policy_tune.tune(candidates=exact, bench=bench, parity=parity, model=model, host=host)
    rows, measured = [], []
    for row in tuned.profile["candidates"]:
        config = row["config"]
        memory = vram(config)
        rows.append({**row, "vram_bytes": memory, "zero_ulp": True})
        measured.append(Measurement(config, row["total_s"], memory, reference_bits))
    verdict = select(
        measured,
        reference_output=reference_bits,
        reward=reward,
        latency_limit_s=latency_limit_s,
        vram_limit_bytes=vram_limit_bytes,
    )
    rejected.update(tuned.rejected)
    rejected.update({name: (reason,) for name, reason in verdict.rejected.items()})
    profile = {**tuned.profile, "objective": reward, "chosen": verdict.chosen, "candidates": rows}
    return policy_tune.Tuned(verdict.chosen, profile, rejected, tuned.unverified)
