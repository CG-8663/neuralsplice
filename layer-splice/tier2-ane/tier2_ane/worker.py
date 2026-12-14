"""Async Tier-2 ANE worker polling SHM telemetry and publishing advisories."""

from __future__ import annotations

import argparse
import signal
import time
from pathlib import Path

from .ane_runtime import Tier2NeuralEngine
from .shm_bridge import TIER2_BACKEND_CPU_REF, Tier2Advisory, Tier2ShmClient
from .trajectories import AlertHysteresis


class Tier2Worker:
    def __init__(
        self,
        shm_path: str | Path,
        package_dir: str | Path,
        *,
        backend: str = "auto",
        cadence_ms: float = 1.0,
        ttl_steps: int | None = None,
    ) -> None:
        self.shm = Tier2ShmClient.open(shm_path, timeout_s=5.0)
        self.engine = Tier2NeuralEngine(package_dir, backend=backend)
        self.cadence_s = max(0.0001, cadence_ms / 1000.0)
        self.ttl_steps = ttl_steps or self.shm.default_ttl_steps
        self.last_telem_seq = 0
        self.last_step = 0
        self.epoch = 1
        self.hyst = AlertHysteresis(required_streak=2)
        self.shm.set_worker_status(
            online=True,
            ane_hardware=self.engine.backend_kind != TIER2_BACKEND_CPU_REF,
        )

    def step_once(self) -> bool:
        snap = self.shm.read_telemetry_window()
        if snap is None or snap.telem_seq == self.last_telem_seq:
            return False
        adv = self.engine.infer_snapshot(snap, ttl_steps=self.ttl_steps, epoch=self.epoch)
        # A new request resets valid_steps. Never combine evidence from disjoint windows.
        if self.last_step <= snap.latest_step - snap.valid_steps:
            self.hyst.streak = 0
        self.last_step = snap.latest_step
        gated_action = self.hyst.step(
            adv.spiral_prob_h8, adv.spiral_prob_h16, snap.draft_k_cur,
            snap.window_features, snap.valid_steps, snap.misses, snap.recurrence,
        )
        adv = Tier2Advisory(
            issued_step=adv.issued_step,
            valid_until_step=adv.valid_until_step,
            issued_timestamp_ns=adv.issued_timestamp_ns,
            ane_exec_us=adv.ane_exec_us,
            proactive_spiral_prob=adv.proactive_spiral_prob,
            spiral_prob_h8=adv.spiral_prob_h8,
            spiral_prob_h16=adv.spiral_prob_h16,
            preemptive_action=gated_action,
            recommended_moe_k=adv.recommended_moe_k,
            eq4_rescale_enabled=adv.eq4_rescale_enabled,
            eq4_alpha_hint=adv.eq4_alpha_hint,
            moe_difficulty_score=adv.moe_difficulty_score,
            recommended_phase_route=adv.recommended_phase_route,
            route_confidence=adv.route_confidence,
            backend_kind=adv.backend_kind,
            worker_alive_epoch=adv.worker_alive_epoch,
        )
        self.shm.publish_advisory(adv, increment_ane_jobs=self.engine.jobs_per_inference)
        self.last_telem_seq = snap.telem_seq
        self.epoch += 1
        return True

    def run_loop(self, max_steps: int | None = None) -> int:
        processed = 0
        running = True

        def _stop(_sig: int, _frame: object) -> None:
            nonlocal running
            running = False

        prev_int = signal.signal(signal.SIGINT, _stop)
        prev_term = signal.signal(signal.SIGTERM, _stop)
        try:
            while running:
                if self.step_once():
                    processed += 1
                    if max_steps is not None and processed >= max_steps:
                        break
                else:
                    time.sleep(self.cadence_s)
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
        return processed

    def close(self) -> None:
        try:
            self.shm.set_worker_status(online=False, ane_hardware=False)
        finally:
            self.engine.close()
            self.shm.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Neural Conductor ANE worker")
    ap.add_argument("--shm", required=True, help="Path to Tier2 SHM file")
    ap.add_argument("--pkg", required=True, help="Path to compiled Tier2 ANEC package dir")
    ap.add_argument("--backend", default="auto", choices=["auto", "ane", "cpu"])
    ap.add_argument("--cadence-ms", type=float, default=1.0)
    ap.add_argument("--max-inferences", type=int, default=None)
    args = ap.parse_args(argv)

    w = Tier2Worker(args.shm, args.pkg, backend=args.backend, cadence_ms=args.cadence_ms)
    try:
        n = w.run_loop(max_steps=args.max_inferences)
        print(f"tier2-worker: processed={n} backend={w.engine.backend_kind}")
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
