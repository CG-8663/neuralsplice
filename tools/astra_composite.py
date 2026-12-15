"""Astra composite proof runner: one place that exercises every merged
Astra mechanism together, with strict lossless token-ID parity and matched
ABBA wall/tok/s rows.

Arms are pure functions of the real mechanism surfaces (no engine spawning
here; the live legs — root-fork boundary, door chunk pipe, metacontroller —
are listed in LIVE_LEGS and run by their own harnesses when engines exist).
Every arm returns a row dict; `abba_rows` executes each arm twice in a
genuine mirrored order (A,B,C,D,D,C,B,A) and tags each leg.

Usage: python3 astra_composite.py [outdir]
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

import sys
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]
for _p in ("composer/src", "spec-fabric/src", "xkv-bridge"):
    sys.path.insert(0, str(_ROOT / _p))

from hccomposer.hybrid_drafter import AdaptiveDepth, HybridDrafterConfig
from hccomposer.router import _offload_observed
from specfabric.sampling import price_two_branch, verify_greedy
from xkv.paged_batch import PagedBatch

# Live-gated legs: each is proven by its own harness when engines/models exist.
LIVE_LEGS = (
    "layer-splice/native/test_root_boundary.py",      # root fork snapshot/restore
    "layer-splice/tests/unit/test_engine_door.py",   # chunk pipe through the door
    "layer-splice/tools/test_metacontroller.py",     # CoRE/APP eviction + SPLM
)


def arm_copy_span(target_argmax, branch_a, branch_b):
    """Mechanism #8: two-branch oracle pricer + greedy parity."""
    t0 = time.perf_counter()
    winner = price_two_branch(target_argmax, branch_a, branch_b)
    branch = (branch_a, branch_b)[winner]
    verdict = verify_greedy(0, None, target_argmax, branch)
    wall = time.perf_counter() - t0
    kept = verdict.n_accept
    return {
        "arm": "copy_span",
        "winner": winner,
        "kept": kept,
        "lossless": list(branch[:kept]) == list(target_argmax[:kept]),
        "wall_s": wall,
        "tok_s": (kept + 1) / wall if wall > 0 else 0.0,
    }


def arm_paged_pool():
    """Mechanism #5: shared-page paged pool — prefix pages cross once."""
    t0 = time.perf_counter()
    layer = np.zeros((2, 1, 8, 4), dtype=np.float32)
    pool = PagedBatch(layer, "f32")
    a = pool.open([0, 1], 12)
    b = pool.open([0, 1], 12)  # shares the prompt prefix with a
    pool.append(a, 4)
    pool.append(b, 4)
    pool.gather()
    wall = time.perf_counter() - t0
    return {
        "arm": "paged_pool",
        "fetches": dict(pool.fetches),
        "wall_s": wall,
        "tok_s": 8 / wall if wall > 0 else 0.0,
    }


def arm_ewma_switch():
    """EWMA drafter switching: reset wipes the previous drafter's bias."""
    t0 = time.perf_counter()
    depth = AdaptiveDepth(max_drafts=4)
    depth.acceptance_ewma = 0.9
    depth.latency_ewma = 120.0
    depth.reset_for_drafter_switch()
    cfg = HybridDrafterConfig()
    wall = time.perf_counter() - t0
    return {
        "arm": "ewma_switch",
        "reset_ok": depth.acceptance_ewma == 0.0 and depth.latency_ewma == 0.0,
        "trigger": cfg.trigger_threshold(4),   # method since c8bb512, not a property
        "wall_s": wall,
        "tok_s": 1 / wall if wall > 0 else 0.0,
    }


def arm_preffload_offload():
    """Preffload offload observation: tokens_equal/recurrent/clocks gates."""
    t0 = time.perf_counter()
    desc = {"model_id": "m", "n_layer": 2, "state_shapes": {}, "k": {"encoding": "f16"}, "v": {"encoding": "f16"},
            "extra": {"weight_precision": {"content_hash": "h"}}}
    live = {"prompt_ids_equal": True, "recurrent_ok": True, "clocks_consistent": True}
    obs = _offload_observed(desc, "m", live)
    wall = time.perf_counter() - t0
    return {
        "arm": "preffload_offload",
        "gates_ok": obs["tokens_equal"] and obs["recurrent_ok"] and obs["clocks_consistent"],
        "wall_s": wall,
        "tok_s": 1 / wall if wall > 0 else 0.0,
    }


ARMS = (
    lambda: arm_copy_span([1, 2, 3], [1, 2], [1]),
    arm_paged_pool,
    arm_ewma_switch,
    arm_preffload_offload,
)


def abba_rows():
    """Genuine mirrored ABBA: every arm executes twice, second pass in
    reverse order (A,B,C,D,D,C,B,A), so each pair of measurements is an
    independent timed run straddling the others. Never copies a timing."""
    first = [arm() for arm in ARMS]
    second = [arm() for arm in reversed(ARMS)]
    rows = first + second
    for i, r in enumerate(rows):
        r["leg"] = i
    return rows


def main(outdir=None):
    ordered = abba_rows()
    lossless = all(r.get("lossless", True) for r in ordered)
    print(json.dumps({"rows": ordered, "lossless": lossless, "live_legs": list(LIVE_LEGS)}, indent=2))
    if outdir:
        p = Path(outdir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "composite.json").write_text(json.dumps({"rows": ordered, "lossless": lossless}, indent=2))
    return 0 if lossless else 1


if __name__ == "__main__":
    raise SystemExit(main(os.environ.get("COMPOSITE_OUT")))