#!/usr/bin/env python3
"""Live Apple Silicon ANE verification + zero GPU contention + lead-time proof."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from tier2_ane.ane_runtime import (  # noqa: E402
    Tier2NeuralEngine,
    ane_device_available,
    read_agx_gpu_stats,
    read_ane_sysfs_stats,
)
from tier2_ane.shm_bridge import (  # noqa: E402
    TIER2_BACKEND_CPU_REF,
    Tier2ShmClient,
    compute_eq4_rescale,
)
from tier2_ane.trajectories import (  # noqa: E402
    AlertHysteresis,
    build_dataset,
    extract_windows,
)
from tier2_ane.worker import Tier2Worker  # noqa: E402


def period_controls(trajectories):
    """Count at most one alarm per capture, strictly before the reactive round."""
    maxima = {"early": [], "false_alarms": []}
    for tr in trajectories:
        if tr.regime != "captured":
            continue
        group = "false_alarms" if tr.reactive_step is None else "early"
        prefix = tr.prefix[:tr.reactive_step]
        periodic = any(tr.cycle_progress(i) > 1 for i in range(len(prefix)))
        maxima[group].append(9 if periodic else max((m for m, _ in prefix), default=0))
    # Nine is unreachable with eight rejection observations: period alone.
    return {
        str(k) if k <= 8 else "period_only": {
            group: sum(value >= k for value in values) for group, values in maxima.items()
        } for k in range(1, 10)
    }


def verify_live_ane(
    pkg_dir: Path,
    *,
    receipts_dir: Path | None = None,
    bench_iters: int = 200,
    warmup: int = 20,
    backend: str = "ane",
) -> dict[str, object]:
    if backend == "ane" and not ane_device_available():
        raise RuntimeError("Live ANE device (/dev/accel/accel0 + libane_python.so) not present")

    _, val_trajs = build_dataset(receipts_dir, n_per_regime_train=8, n_per_regime_val=12)
    Xv, mv, _, _, ymoe, yroute, _ = extract_windows(val_trajs)
    # Representative 120 held-out windows across all regimes for parity check
    step = max(1, len(Xv) // 120)
    sample_idx = np.arange(0, len(Xv), step)[:120]

    ane_before = read_ane_sysfs_stats()
    gpu_before = read_agx_gpu_stats()

    with (
        Tier2NeuralEngine(pkg_dir, backend=backend) as dev_engine,
        Tier2NeuralEngine(pkg_dir, backend="cpu") as cpu_engine,
    ):
        # 1. Exact numerical parity on held-out windows (ANE fp16 vs CPU fp32 ref)
        abs_diffs: list[float] = []
        moe_matches = 0
        route_matches = 0
        spiral_matches = 0
        for i in sample_idx:
            r_dev = dev_engine.infer_window(Xv[i], mv[i])
            r_cpu = cpu_engine.infer_window(Xv[i], mv[i])
            abs_diffs.append(float(np.max(np.abs(r_dev.logits - r_cpu.logits))))
            if r_dev.recommended_moe_k == r_cpu.recommended_moe_k:
                moe_matches += 1
            if r_dev.recommended_phase_route == r_cpu.recommended_phase_route:
                route_matches += 1
            if (r_dev.proactive_spiral_prob >= 0.55) == (r_cpu.proactive_spiral_prob >= 0.55):
                spiral_matches += 1

        # 2. Trajectory-level live ANE proactive spiral lead time vs reactive Watchdog
        lead_times: list[int] = []
        spiral_total = 0
        spiral_caught = 0
        normal_total = 0
        normal_fp = 0
        real_total = 0
        real_reactive = 0
        real_caught = 0
        real_fp = 0
        real_results = []
        short = 0

        for tr in val_trajs:
            T = len(tr.features)
            real = tr.regime == "captured"
            if T < 16 and real:
                short += 1
            hyst = AlertHysteresis(required_streak=2)
            alert_step: int | None = None
            for t, win in enumerate(tr.windows()):
                aux = np.array(
                    [
                        tr.vram_pressure,
                        float(tr.kv_occupancy[t]),
                        min(1.0, tr.prompt_tokens / 8192.0),
                        float(tr.hardware_flags) / 7.0,
                    ],
                    dtype=np.float32,
                )
                r = dev_engine.infer_window(
                    win, aux, draft_k_cur=int(round(float(tr.features[t, 1]))),
                    step=t + 1, valid=min(t + 1, len(win)), misses=tr.prefix[t][0],
                    recurrence=tr.prefix[t][1], cycle_progress=tr.cycle_progress(t),
                )
                if hyst.step(r.spiral_prob_h8, r.spiral_prob_h16, int(round(float(tr.features[t, 1]))),
                             win, min(t + 1, len(win)), *tr.prefix[t]):
                    alert_step = t
                    break
            if real:
                lead = None
                if tr.reactive_step is not None and alert_step is not None:
                    lead = tr.offsets[tr.reactive_step] - tr.offsets[alert_step]
                real_results.append(dict(name=tr.name, steps=T, event=tr.reason,
                                         reactive_step=tr.reactive_step, first_alert=alert_step, lead_tokens=lead))
            if tr.reactive_step is not None:
                spiral_total += 1
                real_reactive += int(real)
                if alert_step is not None and alert_step < tr.reactive_step:
                    spiral_caught += 1
                    real_caught += int(real)
                    lead_times.append(tr.offsets[tr.reactive_step] - tr.offsets[alert_step])
            else:
                normal_total += 1
                if alert_step is not None:
                    normal_fp += 1
                if real:
                    real_total += 1
                    if alert_step is not None:
                        real_fp += 1

        # Alternate first position on identical chronological windows (AB, BA).
        cases = []
        for tr in val_trajs:
            if real_results and tr.regime != "captured":
                continue
            for t, win in enumerate(tr.windows()):
                aux = np.array([tr.vram_pressure, tr.kv_occupancy[t],
                                min(1, tr.prompt_tokens / 8192), tr.hardware_flags / 7], dtype=np.float32)
                cases.append((win, aux, dict(
                    step=t + 1, valid=min(t + 1, len(win)), draft_k_cur=int(tr.features[t, 1]),
                    misses=tr.prefix[t][0], recurrence=tr.prefix[t][1], cycle_progress=tr.cycle_progress(t),
                )))
        dev_us: list[float] = []
        cpu_us: list[float] = []
        for it in range(warmup + bench_iters):
            win, aux, kwargs = cases[it % len(cases)]
            pair = ((dev_engine, dev_us), (cpu_engine, cpu_us))
            decisions = []
            for engine, timings in (pair if it % 2 == 0 else reversed(pair)):
                start = time.perf_counter_ns()
                result = engine.infer_window(win, aux, **kwargs)
                elapsed = (time.perf_counter_ns() - start) / 1000
                decisions.append((result.preemptive_action, result.recommended_moe_k, result.recommended_phase_route))
                if it >= warmup:
                    timings.append(round(elapsed, 3))
            if decisions[0] != decisions[1]:
                raise AssertionError(f"paired decision mismatch at window {it}: {decisions}")
        backend_kind = dev_engine.backend_kind

    # 4. End-to-end SHM control-plane test (with live ANE worker + TTL fail-open)
    with tempfile.TemporaryDirectory(prefix="tier2-live-shm-") as td:
        shm_path = Path(td) / "tier2.shm"
        with Tier2ShmClient.create(shm_path, default_ttl_steps=16) as prod:
            spiral_tr = next(tr for tr in val_trajs if tr.reactive_step is not None and tr.reactive_step >= 30)
            t_probe = max(15, spiral_tr.reactive_step - 10)
            prod.push_telemetry_window(
                spiral_tr.features[t_probe - 15 : t_probe + 1],
                latest_step=t_probe,
                draft_k_cur=4,
                moe_k_train=8,
                vram_pressure=spiral_tr.vram_pressure,
                kv_occupancy=float(spiral_tr.kv_occupancy[t_probe]),
                prompt_tokens=spiral_tr.prompt_tokens,
                hardware_flags=spiral_tr.hardware_flags,
                misses=spiral_tr.prefix[t_probe][0],
                recurrence=spiral_tr.prefix[t_probe][1],
            )
            w = Tier2Worker(shm_path, pkg_dir, backend=backend)
            try:
                ran = w.step_once()
                assert ran
            finally:
                w.close()
            adv_live = prod.poll_advisory(t_probe)
            adv_expired = prod.poll_advisory(t_probe + 17)
            assert adv_live is not None
            assert adv_expired is None  # fail-open on TTL expiry

    # 5. EMNLP 2026 Eq. 4 sanity verification on live recommended_moe_k
    probs16 = np.array(
        [0.32, 0.21, 0.14, 0.10, 0.07, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005, 0.004, 0.002, 0.002, 0.001, 0.001],
        dtype=np.float32,
    )
    w_up, alpha_up = compute_eq4_rescale(probs16, r_active=16, k_train=8)
    w_dn, alpha_dn = compute_eq4_rescale(probs16, r_active=4, k_train=8)

    ane_after = read_ane_sysfs_stats()
    gpu_after = read_agx_gpu_stats()

    paired_us = list(zip(dev_us, cpu_us, strict=True))
    dev_us.sort()
    cpu_us.sort()
    p50_idx = len(dev_us) // 2
    p95_idx = int(0.95 * (len(dev_us) - 1))

    ane_delta = None
    if ane_before and ane_after:
        ane_delta = {
            "jobs_delta": ane_after.get("jobs", 0) - ane_before.get("jobs", 0),
            "busy_ns_delta": ane_after.get("busy_ns", 0) - ane_before.get("busy_ns", 0),
        }

    # Check if our process opened GPU / allocated GPU memory (always 0 in this process)
    self_drm_fds = [
        os.readlink(p)
        for p in Path("/proc/self/fd").iterdir()
        if "/dev/dri/" in (os.readlink(p) if p.is_symlink() else "")
    ] if Path("/proc/self/fd").exists() else []

    gpu_snapshot = None
    if gpu_before and gpu_after:
        gpu_snapshot = {
            "before_jobs": gpu_before.get("jobs"),
            "after_jobs": gpu_after.get("jobs"),
            "delta_jobs": gpu_after.get("jobs", 0) - gpu_before.get("jobs", 0),
            "before_busy_ns": gpu_before.get("busy_ns"),
            "after_busy_ns": gpu_after.get("busy_ns"),
            "delta_busy_ns": gpu_after.get("busy_ns", 0) - gpu_before.get("busy_ns", 0),
            "before_user_resident_bytes": gpu_before.get("mem_user_resident"),
            "after_user_resident_bytes": gpu_after.get("mem_user_resident"),
            "tier2_process_gpu_fds": len(self_drm_fds),
        }

    lead_arr = np.array(lead_times, dtype=np.float64) if lead_times else np.array([0.0])

    return {
        "machine": platform.machine(),
        "kernel": platform.release(),
        "backend_kind": backend_kind,
        "ane_hardware_active": backend_kind != TIER2_BACKEND_CPU_REF,
        "latency_us": {
            "iterations": bench_iters,
            "warmup": warmup,
            "ane_min_us": round(dev_us[0], 2),
            "ane_p50_us": round(dev_us[p50_idx], 2),
            "ane_p95_us": round(dev_us[p95_idx], 2),
            "ane_max_us": round(dev_us[-1], 2),
            "ane_p50_ms": round(dev_us[p50_idx] / 1000.0, 4),
            "ane_p95_ms": round(dev_us[p95_idx] / 1000.0, 4),
            "cpu_p50_us": round(cpu_us[p50_idx], 2),
            "cpu_p95_us": round(cpu_us[p95_idx], 2),
            "paired_us": paired_us,
        },
        "numerical_parity": {
            "samples": len(sample_idx),
            "max_abs_logit_diff": round(max(abs_diffs), 6),
            "mean_abs_logit_diff": round(statistics.fmean(abs_diffs), 6),
            "moe_k_decision_match_rate": round(moe_matches / len(sample_idx), 4),
            "phase_route_decision_match_rate": round(route_matches / len(sample_idx), 4),
            "spiral_alert_match_rate": round(spiral_matches / len(sample_idx), 4),
        },
        "proactive_spiral_lead_time": {
            "spiral_trajectories": spiral_total,
            "simulated_reactive": spiral_total - real_reactive,
            "real_trace_reactive": real_reactive,
            "caught_before_reactive": spiral_caught,
            "catch_rate": round(spiral_caught / max(1, spiral_total), 4),
            "lead_tokens_min": int(np.min(lead_arr)),
            "lead_tokens_p50": round(float(np.median(lead_arr)), 2),
            "lead_tokens_mean": round(float(np.mean(lead_arr)), 2),
            "lead_tokens_max": int(np.max(lead_arr)),
            "normal_trajectories": normal_total,
            "normal_false_alarms": normal_fp,
            "real_trace_trajectories": len(real_results),
            "real_trace_short": short,
            "real_trace_scored_normal": real_total,
            "real_trace_caught": real_caught,
            "simulated_caught": spiral_caught - real_caught,
            "real_results": real_results,
            "period_or_misses": period_controls(val_trajs),
            "real_trace_false_alarms": real_fp,
        },
        "shm_roundtrip": {
            "issued_step": adv_live.issued_step,
            "valid_until_step": adv_live.valid_until_step,
            "proactive_spiral_prob": round(adv_live.proactive_spiral_prob, 4),
            "preemptive_action": adv_live.preemptive_action,
            "recommended_moe_k": adv_live.recommended_moe_k,
            "eq4_rescale_enabled": adv_live.eq4_rescale_enabled,
            "recommended_phase_route": adv_live.recommended_phase_route,
            "expired_ttl_failed_open": adv_expired is None,
        },
        "eq4_rescaling_check": {
            "k16_alpha": round(alpha_up, 6),
            "k16_weight_sum": round(float(np.sum(w_up)), 6),
            "k4_alpha": round(alpha_dn, 6),
            "k4_weight_sum": round(float(np.sum(w_dn)), 6),
        },
        "ane_sysfs_delta": ane_delta,
        "gpu_contention_check": gpu_snapshot,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live Neural Conductor verification on ANE")
    ap.add_argument("--pkg", type=Path, default=THIS_DIR / "artifacts" / "h13")
    ap.add_argument("--receipts", type=Path, default=THIS_DIR.parent / "receipts")
    ap.add_argument("--backend", default="auto", choices=["auto", "ane", "cpu"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = verify_live_ane(
        args.pkg,
        receipts_dir=args.receipts,
        bench_iters=args.iters,
        backend=args.backend,
    )
    txt = json.dumps(rep, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
