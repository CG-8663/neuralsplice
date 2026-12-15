"""LayerSplice Viterbi auto-planner.

Stages are (layer, component) pairs in execution order. For every stage i and
engine e the planner needs a measured run latency lat[i][e], a pairwise switch
cost T(e2 -> e) over the SHM mailbox, and a parity verdict P[i][e] from the
activation parity gate. It solves

    dp[i][e] = min_{e2} ( dp[i-1][e2] + T(e2 -> e) ) + lat[i][e]

and emits the argmin assignment only when it beats the best single-engine total.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

COS_TOL = {1: 1e-3, 2: 1e-2, 3: 1e-6}  # fp16, bf16, fp32
MAX_ULP = 4


@dataclass(frozen=True)
class Stage:
    layer: int
    component: str  # attention | ffn | moe | lm_head | ...

    @property
    def key(self) -> str:
        return f"L{self.layer}:{self.component}"


@dataclass(frozen=True)
class PlanResult:
    assignment: list[str]  # engine name per stage
    total_us: float
    best_single_us: float
    best_single_engine: str
    stages: list[Stage]
    switched: bool


def _decode_f32(a: memoryview, dtype: int) -> "array.array":
    """Decode raw activation bytes to fp32 values for the parity gate.

    array.array has no 'e' (fp16) or bf16 typecode; fp16 decodes via struct
    'e' format, bf16 expands to fp32 by zero-padding the low 16 bits.
    """
    import array

    raw = bytes(a)
    if dtype == 3:
        return array.array("f", raw)
    n = len(raw) // 2
    if dtype == 1:  # fp16
        return array.array("f", struct.unpack(f"<{n}e", raw))
    if dtype == 2:  # bf16 -> fp32
        halves = struct.unpack(f"<{n}H", raw)
        return array.array(
            "f", b"".join(struct.pack("<I", h << 16) for h in halves)
        )
    raise ValueError(f"unknown dtype code {dtype}")


def _cosine_v(va, vb) -> float:
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(x * x for x in vb))
    return dot / (na * nb) if na and nb else 0.0


def _cosine(a: memoryview, b: memoryview, dtype: int) -> float:
    return _cosine_v(_decode_f32(a, dtype), _decode_f32(b, dtype))


def _ulp_diff_v(va, vb) -> int:
    worst = 0
    for x, y in zip(va, vb):
        xi = struct.unpack("<i", struct.pack("<f", x))[0]
        yi = struct.unpack("<i", struct.pack("<f", y))[0]
        xi = ~xi & 0x7FFFFFFF if xi < 0 else xi | -0x80000000
        yi = ~yi & 0x7FFFFFFF if yi < 0 else yi | -0x80000000
        worst = max(worst, abs(xi - yi))
    return worst


def _ulp_diff(a: memoryview, b: memoryview, dtype: int) -> int:
    if dtype != 3:
        return 0  # ULP gate is fp32-only; fp16/bf16 go through cosine
    return _ulp_diff_v(_decode_f32(a, dtype), _decode_f32(b, dtype))


def parity_ok(reference: memoryview, got: memoryview, dtype: int) -> bool:
    """Cosine + norm gate for fp16/bf16, cosine + ULP gate for fp32.

    Cosine is scale-invariant, so a uniform magnitude error (a dropped
    scale, a missing norm gain) cannot ride through it: fp32 catches the
    same error in the ULP gate, and fp16/bf16 catch it in the norms,
    which must agree within the same per-dtype tolerance.
    NaN/Inf activations never pass: non-finite inputs are rejected outright,
    and the cosine comparison is written so a NaN result fails the gate
    (NaN >= t is False).
    """
    if len(reference) != len(got):
        return False
    va, vb = _decode_f32(reference, dtype), _decode_f32(got, dtype)
    for v in (va, vb):
        for x in v:
            if not math.isfinite(x):
                return False
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(x * x for x in vb))
    dot = sum(x * y for x, y in zip(va, vb))
    cos = dot / (na * nb) if na and nb else 0.0
    if not cos >= 1.0 - COS_TOL[dtype]:
        return False
    if dtype == 3:
        return _ulp_diff_v(va, vb) <= MAX_ULP
    return abs(na - nb) <= COS_TOL[dtype] * max(na, nb)


def solve(
    stages: list[Stage],
    engines: list[str],
    lat_us: dict[tuple[int, str], float],
    switch_us: dict[tuple[str, str], float],
    parity: dict[tuple[int, str], bool],
) -> PlanResult:
    """Viterbi DP over stages x engines. lat_us/parity keyed (stage_idx, engine)."""
    if not stages or not engines:
        raise ValueError("need at least one stage and one engine")
    inf = math.inf
    dp: list[dict[str, float]] = []
    back: list[dict[str, str]] = []
    for i, _st in enumerate(stages):
        row: dict[str, float] = {}
        backrow: dict[str, str] = {}
        for e in engines:
            if not parity.get((i, e), False):
                row[e] = inf
                continue
            if i == 0:
                row[e] = lat_us[(0, e)]
                continue
            best_prev, best_cost = None, inf
            for e2 in engines:
                prev = dp[i - 1][e2]
                if prev == inf:
                    continue
                cost = prev + (0.0 if e2 == e else switch_us.get((e2, e), inf))
                if cost < best_cost:
                    best_cost, best_prev = cost, e2
            row[e] = best_cost + lat_us[(i, e)]
            backrow[e] = best_prev or ""
        dp.append(row)
        back.append(backrow)
    last = dp[-1]
    end_engine = min(last, key=last.get)
    if last[end_engine] == inf:
        raise RuntimeError("no feasible assignment: parity gate excluded every engine path")
    assign = [end_engine]
    for i in range(len(stages) - 1, 0, -1):
        assign.append(back[i][assign[-1]])
    assign.reverse()
    singles = {
        e: sum(lat_us.get((i, e), inf) for i in range(len(stages)))
        for e in engines
        if all(parity.get((i, e), False) for i in range(len(stages)))
    }
    best_engine = min(singles, key=singles.get) if singles else end_engine
    best_single = singles.get(best_engine, inf)
    return PlanResult(
        assignment=assign,
        total_us=last[end_engine],
        best_single_us=best_single,
        best_single_engine=best_engine,
        stages=stages,
        switched=len(set(assign)) > 1,
    )


def plan_stages(cost, n_layers, handoff_ms=0.05, max_stages=None):
    """Viterbi DP over half-layer positions for contiguous sub-layer splits.

    Positions are half-layer indices in [0, 2*n_layers]: even positions are
    post-layer residual-stream boundaries, odd positions are post-attention
    boundaries. A stage is (engine, start, end) covering whole attn/mlp
    segments; handoff cost applies when consecutive stages run on different
    engines.

    cost: {engine_id: {"attn": [ms]*n_layers, "mlp": [ms]*n_layers}}
    Returns {"stages": [{engine, start, end, ms, parts, layers}], "pred_ms",
             "single": {engine, ms}, "split_wins"}.
    """
    engines = list(cost)
    P = 2 * n_layers + 1
    INF = float("inf")

    def work(e, y, x):
        """ms for engine e to cover boundary segments [y, x)."""
        t = 0.0
        for pos in range(y, x):
            layer, part = pos // 2, ("attn" if pos % 2 == 0 else "mlp")
            t += cost[e][part][layer]
        return t

    # dp[x] = (best_total, best_stages) to reach position x
    dp = [(INF, None)] * P
    dp[0] = (0.0, [])
    for x in range(1, P):
        for y in range(x):
            if dp[y][0] == INF:
                continue
            n_stages = len(dp[y][1])
            if max_stages and n_stages >= max_stages:
                continue
            for e in engines:
                w = work(e, y, x)
                switch = handoff_ms if (dp[y][1] and
                                        dp[y][1][-1]["engine"] != e) else 0
                cand = dp[y][0] + w + switch
                if cand < dp[x][0]:
                    dp[x] = (cand, dp[y][1] + [
                        {"engine": e, "start": y, "end": x,
                         "ms": round(w, 3)}])

    total, stages = dp[P - 1]
    if stages is None:
        return {"error": "no plan"}

    for s in stages:
        parts = set()
        for pos in range(s["start"], s["end"]):
            parts.add("attn" if pos % 2 == 0 else "mlp")
        s["parts"] = sorted(parts)
        s["layers"] = f"{s['start'] // 2}:{(s['end'] + 1) // 2}"

    single = min(engines,
                 key=lambda e: sum(cost[e]["attn"]) + sum(cost[e]["mlp"]))
    single_ms = sum(cost[single]["attn"]) + sum(cost[single]["mlp"])
    return {"stages": stages, "pred_ms": round(total, 2),
            "single": {"engine": single, "ms": round(single_ms, 2)},
            "split_wins": total < single_ms}


def plan_split(t_a, t_b, n_chunks, handoff_ms=0.05):
    """t_a, t_b: per-layer ms lists (len = n_layers) for engine A and B.

    2-stage pipelined-prefill variant: chooses the cut K minimizing
    predicted wall time for C prompt chunks. Wall is fill (chunk 1 through
    A then B) plus steady-state (C-1 chunks through the slower stage):

        wall = sA + sB + (C - 1) * max(sA, sB) + C * handoff
    """
    n = len(t_a)
    assert len(t_b) == n
    best = None
    for k in range(1, n):
        sA = sum(t_a[:k])          # A's per-chunk work
        sB = sum(t_b[k:])          # B's per-chunk work
        t = sA + sB + (n_chunks - 1) * max(sA, sB) + n_chunks * handoff_ms
        if best is None or t < best["pred_ms"]:
            best = {"cut": k, "pred_ms": round(t, 1),
                    "sA_ms": round(sA, 1), "sB_ms": round(sB, 1)}
    single_a = n_chunks * sum(t_a)
    single_b = n_chunks * sum(t_b)
    single = min(single_a, single_b)
    best["single_best_ms"] = round(single, 1)
    best["single_engine"] = "A" if single_a <= single_b else "B"
    best["split_wins"] = best["pred_ms"] < single
    return best


def emit_plan(result: PlanResult, session: str, out: Path) -> Path:
    """Write plan.json consumed by engine adapters (see ABI.md §4)."""
    stages = []
    for i, (st, eng) in enumerate(zip(result.stages, result.assignment)):
        prev_eng = result.assignment[i - 1] if i else None
        nxt_eng = result.assignment[i + 1] if i + 1 < len(result.assignment) else None
        stages.append(
            {
                "stage": i,
                "layer": st.layer,
                "component": st.component,
                "engine": eng,
                "channel_in": f"{prev_eng or 'host'}-to-{eng}-s{i}" if prev_eng != eng else None,
                "channel_out": f"{eng}-to-{nxt_eng or 'host'}-s{i+1}" if nxt_eng != eng else None,
            }
        )
    doc = {
        "abi": 1,
        "session": session,
        "total_us": result.total_us,
        "best_single": {"engine": result.best_single_engine, "total_us": result.best_single_us},
        "stages": stages,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return out
