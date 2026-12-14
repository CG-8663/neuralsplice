"""Trajectory dataset, real-trace ingestion, and exact reactive Watchdog oracle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .shm_bridge import (
    TIER2_ACTION_ADJUST_SAMPLING,
    TIER2_ACTION_ANCHOR_CHECKPOINT,
    TIER2_ACTION_DISABLE_SPEC,
    TIER2_ACTION_ESCALATE_PRECISION,
    TIER2_ACTION_NONE,
    TIER2_FEATURE_DIM,
    TIER2_HW_DUAL_QUANT_DECODE,
    TIER2_HW_LOW_VRAM_OFFLOAD,
    TIER2_HW_XKV_PREFILL_NODE,
    TIER2_ROUTE_DUAL_QUANT_SPLIT,
    TIER2_ROUTE_KEEP_CURRENT,
    TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
    TIER2_WINDOW_STEPS,
)


@dataclass
class WatchParams:
    window: int = 128
    collapse_run: int = 16
    max_period: int = 8
    min_repeats: int = 3
    accept_floor: float = 0.15
    accept_window: int = 8


class CoherenceWatchdogOracle:
    """Exact Python mirror of splice-core/src/coherence.zig Watchdog."""

    def __init__(self, params: WatchParams | None = None) -> None:
        self.params = params or WatchParams()
        self.buf: list[int] = []
        self.run_len = 0
        self.accept_hist: list[bool] = []

    def prefix(self) -> tuple[int, int]:
        """Match Watchdog.prefix before observing any token in this round."""
        recurrence = 0
        for lag in range(1, 9):
            n = 0
            while n < 8 and lag + n < len(self.buf) and self.buf[-1-n] == self.buf[-1-n-lag]:
                n += 1
            recurrence = max(recurrence, n)
        return self.accept_hist[-8:].count(False), recurrence

    def observe(self, token: int, draft_accepted: bool | None = None) -> str:
        if self.buf and self.buf[-1] == token:
            self.run_len += 1
        else:
            self.run_len = 1
        self.buf.append(token)
        if len(self.buf) > self.params.window:
            self.buf.pop(0)
        if draft_accepted is not None:
            self.accept_hist.append(bool(draft_accepted))
            if len(self.accept_hist) > self.params.accept_window:
                self.accept_hist.pop(0)

        if self.run_len >= self.params.collapse_run:
            return "token_collapse"

        n = len(self.buf)
        for p in range(1, self.params.max_period + 1):
            need = p * self.params.min_repeats
            if n < need:
                continue
            reps = 1
            back = p
            while back + p <= n and reps < self.params.min_repeats + 2:
                tail = self.buf[n - p : n]
                prev = self.buf[n - back - p : n - back]
                if tail != prev:
                    break
                reps += 1
                back += p
            if reps >= self.params.min_repeats:
                return "repetition_loop"

        if len(self.accept_hist) >= self.params.accept_window:
            if sum(self.accept_hist) / len(self.accept_hist) < self.params.accept_floor:
                return "spec_acceptance_collapse"

        return "none"


@dataclass
class Trajectory:
    name: str
    regime: str
    features: np.ndarray  # (T, 8) float32
    tokens: np.ndarray  # all generated IDs; a speculative round may emit multiple tokens
    reactive_step: int | None  # first step where Watchdog triggers, or None
    vram_pressure: float
    kv_occupancy: np.ndarray  # (T,) float32
    prompt_tokens: int
    hardware_flags: int
    moe_k_label: np.ndarray  # (T,) int64 in {0: k=4, 1: k=8, 2: k=16}
    route_label: np.ndarray  # (T,) int64 in {0: keep, 1: xkv_prefill, 2: dual_quant}
    prefix: list[tuple[int, int]]
    offsets: list[int]  # tokens already emitted before each decision
    reason: str = "none"
    step_loses: np.ndarray | None = None  # (T,) float32: 1 when this step's chosen action loses to monolith
    offered_seq: np.ndarray | None = None  # (T,) float32: proposals offered per decision step
    matched_seq: np.ndarray | None = None  # (T,) float32: proposals matched per decision step

    def cycle_progress(self, step: int) -> float:
        """Mirror Watchdog.prefix, excluding all IDs produced by this decision."""
        end = self.offsets[step]
        progress = 0.0
        for lag in range(1, 9):
            n = 0
            while n < 2 * lag and lag + n < end and self.tokens[end-1-n] == self.tokens[end-1-n-lag]:
                n += 1
            progress = max(progress, n / lag)
        return progress

    def windows(self) -> np.ndarray:
        """Match SlidingFeatureWindow.materialize, including cold-start padding."""
        padded = np.pad(self.features, ((TIER2_WINDOW_STEPS - 1, 0), (0, 0)))
        return np.lib.stride_tricks.sliding_window_view(padded, TIER2_WINDOW_STEPS, axis=0).swapaxes(1, 2)


def load_real_trace_trajectories(receipts_root: Path) -> tuple[list[Trajectory], list[Trajectory]]:
    """Replay captured generations. Feature-only logs cannot label token loops."""
    train, held_out = [], []
    prompts = set()
    for path in sorted(receipts_root.glob("*-conductor-*.jsonl")):
        if not path.name.endswith(("-calibration.jsonl", "-captures.jsonl")):
            continue
        split = train if path.name.endswith("-calibration.jsonl") else held_out
        for line in path.read_text().splitlines():
            capture = json.loads(line)
            rows = capture["rounds"]
            ids = capture["token_ids"]
            if capture["prompt"] in prompts:
                raise ValueError("duplicate prompt in capture set")
            prompts.add(capture["prompt"])
            if not ids or 1 + sum(r["accepted"] for r in rows) != len(ids):
                raise ValueError("capture token count does not match prefill plus emitted rounds")
            feats = np.asarray([row["f"] for row in rows], dtype=np.float32)
            if feats.shape != (len(rows), TIER2_FEATURE_DIM) or not np.isfinite(feats).all():
                raise ValueError("invalid captured telemetry")
            wd = CoherenceWatchdogOracle()
            wd.observe(ids[0])
            offset = 1
            reactive = None
            reason = "none"
            prefix, offsets = [], []
            for t, row in enumerate(rows):
                prefix.append(wd.prefix())
                offsets.append(offset)
                emitted, matched, offered = row["accepted"], row["matched"], row["offered"]
                if not (0 <= matched <= offered and 0 < emitted <= matched + 1 and matched <= emitted):
                    raise ValueError("invalid captured acceptance counts")
                if round(feats[t, 0] * 8192) != capture["prompt_tokens"] + offset - 1:
                    raise ValueError("capture context position mismatch")
                for i in range(emitted):
                    event = wd.observe(ids[offset + i], i < matched if i < offered else None)
                    if event != "none" and reactive is None:
                        reactive = t
                        reason = event
                offset += emitted
            split.append(Trajectory(
                name=f"real:{capture['name']}", regime="captured", features=feats,
                tokens=np.asarray(ids, dtype=np.int32), reactive_step=reactive,
                reason=reason, vram_pressure=0.0, kv_occupancy=feats[:, 0].copy(),
                prefix=prefix, offsets=offsets,
                prompt_tokens=capture["prompt_tokens"], hardware_flags=0,
            moe_k_label=np.full(len(rows), -1), route_label=np.full(len(rows), -1),
            step_loses=real_step_loses(rows, feats),
            offered_seq=np.asarray([row["offered"] for row in rows], dtype=np.float32),
            matched_seq=np.asarray([row["matched"] for row in rows], dtype=np.float32),
        ))
    return train, held_out


def real_step_loses(rows: list[dict], feats: np.ndarray) -> np.ndarray:
    """Label each decision step 1 when the proposed draft round wasted wall time
    versus emitting the matched prefix directly (monolith counterfactual).

    A speculative round pays a draft+verify round-trip for `offered` proposals to
    advance `emitted` accepted tokens. It strictly loses when zero proposals were
    accepted (emitted falls back to the boundary token only) — the draft+verify
    cost bought nothing monolith would not have produced. This is the honest
    causal signal: 'would the action under test have been a net loss'."""
    loses = np.zeros(len(rows), dtype=np.float32)
    for t, row in enumerate(rows):
        offered = int(row["offered"])
        matched = int(row["matched"])
        emitted = int(row["accepted"])
        loses[t] = 1.0 if offered > 0 and matched == 0 and emitted <= 1 else 0.0
    return loses


def simulate_trajectory(seed: int, regime: str, idx: int) -> Trajectory:
    """Simulate a physically realistic multi-step decode trajectory with exact Watchdog timing."""
    rng = np.random.default_rng(seed)
    wd = CoherenceWatchdogOracle()

    if regime in ("normal", "hard_reasoning", "low_vram_offload", "xkv_prefill", "dual_quant"):
        T = int(rng.integers(48, 84))
    else:
        T = int(rng.integers(64, 96))

    feats = np.zeros((T, TIER2_FEATURE_DIM), dtype=np.float32)
    toks = np.zeros(T, dtype=np.int32)
    moe_lbl = np.ones(T, dtype=np.int64)
    route_lbl = np.zeros(T, dtype=np.int64)

    ctx_start = float(rng.uniform(0.01, 0.25))
    vram = 0.25
    hw_flags = 0
    prompt_toks = int(rng.integers(128, 1024))

    if regime == "low_vram_offload":
        vram = float(rng.uniform(0.76, 0.94))
        hw_flags = TIER2_HW_LOW_VRAM_OFFLOAD
    elif regime == "xkv_prefill":
        vram = float(rng.uniform(0.30, 0.55))
        ctx_start = float(rng.uniform(0.35, 0.78))
        prompt_toks = int(rng.integers(2048, 8192))
        hw_flags = TIER2_HW_XKV_PREFILL_NODE
    elif regime == "dual_quant":
        vram = float(rng.uniform(0.45, 0.72))
        ctx_start = float(rng.uniform(0.18, 0.50))
        hw_flags = TIER2_HW_DUAL_QUANT_DECODE

    # Spiral onset parameters
    spiral_onset = None
    loop_period = 0
    collapse_mode = False
    if regime == "cot_spiral":
        loop_period = int(rng.integers(3, 8))
        ramp_len = int(rng.integers(12, 18))
        spiral_onset = int(rng.integers(24, 38))
        exact_loop_start = spiral_onset + ramp_len
    elif regime == "token_collapse":
        collapse_mode = True
        ramp_len = int(rng.integers(11, 16))
        spiral_onset = int(rng.integers(24, 38))
        exact_loop_start = spiral_onset + ramp_len
    else:
        exact_loop_start = T + 100

    draft_k = 4.0
    accept_rate = float(rng.uniform(0.55, 0.78))
    margin = float(rng.uniform(1.0, 1.8))
    step_loses = np.zeros(T, dtype=np.float32)
    offered_seq = np.zeros(T, dtype=np.float32)
    matched_seq = np.zeros(T, dtype=np.float32)
    entropy = float(rng.uniform(1.1, 1.8))
    load = 0.20 if regime != "low_vram_offload" else float(rng.uniform(0.72, 0.92))
    drift = 1.0 if regime != "low_vram_offload" else float(rng.uniform(1.38, 2.2))
    parity_ema = 0.02

    loop_pattern = [int(rng.integers(100, 9000)) for _ in range(max(1, loop_period))]
    collapse_tok = int(rng.integers(100, 9000))
    reactive_step: int | None = None
    prefix = []

    for t in range(T):
        prefix.append(wd.prefix())
        ctx_norm = ctx_start + t / 8192.0
        in_hard = regime == "hard_reasoning" and (8 <= t <= T - 6)

        if t < (spiral_onset or T + 100):
            if in_hard:
                entropy = float(np.clip(0.88 * entropy + 0.12 * rng.uniform(1.75, 2.55) + rng.normal(0, 0.09), 1.45, 2.8))
                margin = float(np.clip(0.85 * margin + 0.15 * rng.uniform(0.20, 0.78) + rng.normal(0, 0.08), 0.12, 1.05))
                accept_rate = float(np.clip(0.8 * accept_rate + 0.2 * rng.uniform(0.32, 0.58), 0.22, 0.72))
                parity_ema = float(np.clip(0.85 * parity_ema + 0.15 * rng.uniform(0.06, 0.22), 0.0, 0.35))
                draft_k = float(rng.choice([2, 3, 4]))
            else:
                target_ent = 1.35 if regime != "low_vram_offload" else 0.95
                entropy = float(np.clip(0.82 * entropy + 0.18 * target_ent + rng.normal(0, 0.14), 0.68, 2.2))
                margin = float(np.clip(0.82 * margin + 0.18 * rng.uniform(0.9, 1.9) + rng.normal(0, 0.16), 0.45, 2.7))
                accept_rate = float(np.clip(0.8 * accept_rate + 0.2 * rng.uniform(0.55, 0.85), 0.35, 0.92))
                parity_ema = float(np.clip(0.9 * parity_ema + rng.normal(0.01, 0.01), 0.0, 0.12))
                draft_k = float(rng.choice([4, 6, 8]))
            tok = int(10000 + rng.integers(0, 35000))
        else:
            # Spiral ramp or active loop: clear decaying entropy + margin lock-in / oscillatory attractor
            progress = min(1.0, (t - spiral_onset + 1) / float(max(1, exact_loop_start - spiral_onset)))
            if collapse_mode:
                entropy = float(np.clip((1.0 - 0.88 * progress) * 1.15 + rng.normal(0, 0.04), 0.03, 0.75))
                margin = float(np.clip(1.6 + 3.2 * progress + rng.normal(0, 0.15), 1.4, 5.5))
                accept_rate = float(np.clip(0.75 + 0.23 * progress + rng.normal(0, 0.02), 0.65, 1.0))
                parity_ema = float(np.clip(0.02 * (1.0 - progress), 0.0, 0.1))
                draft_k = float(rng.choice([6, 8]))
                if t >= exact_loop_start:
                    tok = collapse_tok
                else:
                    tok = collapse_tok if rng.random() < (0.35 + 0.3 * progress) else int(10000 + rng.integers(0, 50))
            else:
                # CoT reasoning spiral: oscillating margin & declining entropy over ramp
                phase = np.sin(2.0 * np.pi * (t - spiral_onset) / max(2, loop_period))
                entropy = float(np.clip(0.70 * (1.0 - 0.72 * progress) + 0.12 * phase + rng.normal(0, 0.04), 0.06, 0.75))
                margin = float(np.clip(2.0 + 1.9 * progress + 0.65 * phase + rng.normal(0, 0.12), 1.2, 5.2))
                # Either drafter locks onto loop or diverges cyclically
                accept_rate = float(np.clip(0.80 + 0.16 * progress * np.cos(phase) + rng.normal(0, 0.03), 0.18, 0.98))
                parity_ema = float(np.clip(0.08 + 0.22 * progress + rng.normal(0, 0.02), 0.02, 0.45))
                draft_k = float(rng.choice([4, 6]))
                if t >= exact_loop_start:
                    tok = loop_pattern[(t - exact_loop_start) % loop_period]
                else:
                    # Fuzzy / non-contiguous early recurrence before Watchdog can fire
                    if rng.random() < (0.4 + 0.3 * progress):
                        tok = loop_pattern[(t - spiral_onset) % max(2, loop_period - 1)]
                    else:
                        tok = int(20000 + rng.integers(0, 400))

        if regime == "low_vram_offload":
            load = float(np.clip(0.82 + rng.normal(0, 0.06), 0.68, 0.98))
            drift = float(np.clip(1.65 + rng.normal(0, 0.15), 1.30, 2.50))
        elif regime == "xkv_prefill":
            load = float(np.clip(0.55 + rng.normal(0, 0.08), 0.35, 0.75))
            drift = float(np.clip(1.25 + rng.normal(0, 0.10), 1.0, 1.6))
        else:
            load = float(np.clip(0.18 + rng.normal(0, 0.05), 0.02, 0.48))
            drift = float(np.clip(1.0 + rng.normal(0, 0.06), 0.82, 1.24))

        feats[t] = np.array(
            [ctx_norm, draft_k, accept_rate, margin, entropy, load, drift, parity_ema],
            dtype=np.float32,
        )
        toks[t] = tok
        if wd.observe(tok) != "none" and reactive_step is None:
            reactive_step = t

        # Labels for MoE dynamic scaling & strategic phase routing
        if regime == "low_vram_offload":
            moe_lbl[t] = 0  # k=4
        elif in_hard:
            moe_lbl[t] = 2  # k=16
        else:
            moe_lbl[t] = 1  # k=8

        # Causal cost label: a speculative round offering `draft_k` proposals
        # loses to monolith when ALL of them miss. accept_rate is the
        # per-proposal hit probability; P(zero accepts) = (1-accept_rate)^k.
        # Sample the realized round so the label reflects real variance, not
        # just the mean rate — this is what makes losing rounds actually occur.
        offered = int(draft_k)
        if offered > 0:
            matched_sim = int(rng.binomial(offered, min(0.98, max(0.0, accept_rate))))
            step_loses[t] = 1.0 if matched_sim == 0 else 0.0
        else:
            matched_sim = 0
            step_loses[t] = 0.0
        offered_seq[t] = offered
        matched_seq[t] = matched_sim

        if regime == "xkv_prefill" and ctx_norm >= 0.32:
            route_lbl[t] = TIER2_ROUTE_XKV_PREFILL_OFFLOAD
        elif regime == "dual_quant" and ctx_norm >= 0.18:
            route_lbl[t] = TIER2_ROUTE_DUAL_QUANT_SPLIT
        else:
            route_lbl[t] = TIER2_ROUTE_KEEP_CURRENT

    return Trajectory(
        name=f"{regime}:{idx}",
        regime=regime,
        features=feats,
        tokens=toks,
        prefix=prefix, offsets=list(range(T)),
        reactive_step=reactive_step,
        vram_pressure=vram,
        kv_occupancy=np.clip(feats[:, 0], 0.0, 1.0),
        prompt_tokens=prompt_toks,
        hardware_flags=hw_flags,
        moe_k_label=moe_lbl,
        route_label=route_lbl,
        step_loses=step_loses,
        offered_seq=offered_seq,
        matched_seq=matched_seq,
    )


def build_dataset(
    receipts_root: Path | None = None,
    n_per_regime_train: int = 36,
    n_per_regime_val: int = 16,
) -> tuple[list[Trajectory], list[Trajectory]]:
    train: list[Trajectory] = []
    val: list[Trajectory] = []
    if receipts_root is not None:
        rt, rv = load_real_trace_trajectories(receipts_root)
        train.extend(rt)
        val.extend(rv)

    regimes = ["normal", "hard_reasoning", "low_vram_offload", "xkv_prefill", "dual_quant", "cot_spiral", "token_collapse"]
    for r_idx, reg in enumerate(regimes):
        for i in range(n_per_regime_train):
            train.append(simulate_trajectory(10000 + r_idx * 1000 + i, reg, i))
        for i in range(n_per_regime_val):
            val.append(simulate_trajectory(90000 + r_idx * 1000 + i, reg, i))
    return train, val


def extract_windows(
    trajs: list[Trajectory],
    *,
    include_veto: bool = False,
):
    """Slice causal W=16 windows and multi-task targets from trajectories.

    Returns:
        windows: (N, 16, 8) float32
        aux_meta: (N, 4) float32 [vram_pressure, kv_occupancy, prompt_norm, hw_flags_norm]
        y_h8: (N,) float32 binary
        y_h16: (N,) float32 binary
        y_moe: (N,) int64 in {0, 1, 2}
        y_route: (N,) int64 in {0, 1, 2}
        weights: (N,) float32 sample weights
        y_veto: (N,) float32 binary (this step's proposed action loses to monolith)
    """
    wins, metas, yh8, yh16, ymoe, yroute, ws, yveto = [], [], [], [], [], [], [], []
    for tr in trajs:
        t_react = tr.reactive_step
        for t, win in enumerate(tr.windows()):
            # Do not train spiral detector AFTER reactive Watchdog already caught it
            if t_react is not None and t >= t_react:
                continue
            meta_vec = np.array(
                [
                    tr.vram_pressure,
                    float(tr.kv_occupancy[t]),
                    min(1.0, tr.prompt_tokens / 8192.0),
                    float(tr.hardware_flags) / 7.0,
                ],
                dtype=np.float32,
            )
            h8 = 0.0
            h16 = 0.0
            w = 1.0
            if t_react is not None:
                lead = t_react - t
                if lead <= 10:
                    h8 = 1.0
                if lead <= 18:
                    h16 = 1.0
            wins.append(win)
            metas.append(meta_vec)
            yh8.append(h8)
            yh16.append(h16)
            ymoe.append(int(tr.moe_k_label[t]))
            yroute.append(int(tr.route_label[t]))
            ws.append(w)
            # Veto only trains on steps that actually offered a speculative round;
            # monolith steps (draft_k=0) carry no decision to veto.
            loses = tr.step_loses
            yveto.append(float(loses[t]) if loses is not None and float(win[-1, 1]) > 0 else -1.0)

    out = (
        np.stack(wins).astype(np.float32),
        np.stack(metas).astype(np.float32),
        np.array(yh8, dtype=np.float32),
        np.array(yh16, dtype=np.float32),
        np.array(ymoe, dtype=np.int64),
        np.array(yroute, dtype=np.int64),
        np.array(ws, dtype=np.float32),
    )
    if include_veto:
        out = out + (np.array(yveto, dtype=np.float32),)
    return out


def outcome_features(tr: Trajectory) -> np.ndarray:
    """Realized per-round outcome features, strictly causal (lag-1 shifted).

    Per decision step t, carries what the LAST completed round actually did —
    the signal the 8-dim feature window cannot express (its accept_rate is a
    smoothed EMA; realized matched/offered is what the veto needs):
      [0] matched_last / offered_last   (realized accept fraction of last spec round, -1 if last was monolith)
      [1] zero-match run length         (consecutive spec rounds ending in a loss, capped at 8)
      [2] matched sum over last 4 spec rounds
      [3] offered_last                  (proposals tested last round, /8 normalized)
    Steps before any speculative round: zeros — the veto sees 'no evidence'."""
    T = tr.features.shape[0]
    out = np.zeros((T, 4), dtype=np.float32)
    if tr.offered_seq is None or tr.matched_seq is None:
        return out
    run = 0.0
    recent: list[float] = []
    for t in range(T):
        if t > 0:
            offered = float(tr.offered_seq[t - 1])
            matched = float(tr.matched_seq[t - 1])
            if offered > 0:
                out[t, 0] = matched / offered
                out[t, 3] = offered / 8.0
                recent.append(matched)
                recent = recent[-4:]
                run = run + 1 if matched == 0 else 0
            else:
                out[t, 0] = -1.0
                run = 0
            out[t, 1] = min(run, 8) / 8.0
            out[t, 2] = sum(recent) / 8.0 if recent else 0.0
    return out


VETO_MARGIN_MIN_FLOOR = 0.20  # live-margin tripwire (margin-live-qwen3 receipt:
                              # p1_min<=0.20 -> net +11 bypass; the fuller
                              # margin-logistic at thr .54 nets +23, see
                              # tools/eval_margin_veto.py receipt)


def decide_cost_veto(veto_prob: float, draft_k_cur: int,
                     margin_min: float | None = None) -> int:
    """Causal short-horizon cost veto: bypass a proposed speculative path the
    learned head predicts will lose to monolith on the next step.

    Only ever fires on a speculative proposal (draft_k>0) and only ever emits
    DISABLE_SPEC — never guesses tokens, never touches weights or the sampler.
    High threshold keeps false vetoes (wrongly blocking a winning draft) rare;
    a blocked winner shows up as a brief stall, not an error.

    Live margin lever (Owner C, margin-live-qwen3 receipt): when the engine
    supplies the draft's per-proposal confidence, a round whose weakest
    proposal sits under VETO_MARGIN_MIN_FLOOR loses net +11 bypass on the
    captured data (the fuller margin logistic nets +23 — eval_margin_veto
    receipt). Missing margins (engine can't emit them) leave the learned
    head's threshold rule untouched."""
    if draft_k_cur <= 0:
        return TIER2_ACTION_NONE
    if margin_min is not None and margin_min < VETO_MARGIN_MIN_FLOOR:
        return TIER2_ACTION_DISABLE_SPEC
    if veto_prob >= 0.80:
        return TIER2_ACTION_DISABLE_SPEC
    return TIER2_ACTION_NONE


def decide_preemptive_action(spiral_h8: float, spiral_h16: float, draft_k_cur: int) -> int:
    if spiral_h8 >= 0.90 and draft_k_cur == 0:
        return TIER2_ACTION_ESCALATE_PRECISION
    if spiral_h8 >= 0.78:
        return TIER2_ACTION_DISABLE_SPEC if draft_k_cur > 0 else TIER2_ACTION_ANCHOR_CHECKPOINT
    if spiral_h16 >= 0.70 or spiral_h8 >= 0.65:
        return TIER2_ACTION_ADJUST_SAMPLING
    return TIER2_ACTION_NONE


class AlertHysteresis:
    """Requires 2 consecutive positive windows (or extreme p_h8 >= 0.90) to emit alert."""

    def __init__(self, required_streak: int = 2) -> None:
        self.required_streak = required_streak
        self.streak = 0

    def step(self, spiral_h8: float, spiral_h16: float, draft_k_cur: int,
             window: np.ndarray, valid_steps: int, misses: int, recurrence: int) -> int:
        # A cold padded trend isn't evidence. A majority of rejections or
        # three contiguous matches can corroborate a prediction immediately.
        supported = 5 <= misses <= 8 or 3 <= recurrence <= 8
        if valid_steps == TIER2_WINDOW_STEPS and window[-1, 2] >= 0.75:
            margin, entropy = window[-4:, 3:5].mean(0) - window[-8:-4, 3:5].mean(0)
            supported |= margin > 0 or entropy < 0
        raw = decide_preemptive_action(spiral_h8, spiral_h16, draft_k_cur) if supported else TIER2_ACTION_NONE
        if raw == TIER2_ACTION_NONE:
            self.streak = 0
            return TIER2_ACTION_NONE
        self.streak += 1
        if self.streak >= self.required_streak or spiral_h8 >= 0.90:
            return raw
        return TIER2_ACTION_NONE

