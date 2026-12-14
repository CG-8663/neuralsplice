#!/usr/bin/env python3
"""Train Tier-2 TemporalNeuralController, evaluate held-out lead time, and compile H13 ANEC."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from tier2_ane.ane_compiler import DEFAULT_MIL_HWXC, compile_anec_package  # noqa: E402
from tier2_ane.model import TemporalNeuralController, train_controller  # noqa: E402
from tier2_ane.train_temporal import train_temporal  # noqa: E402
from tier2_ane.trajectories import (  # noqa: E402
    AlertHysteresis,
    Trajectory,
    build_dataset,
    extract_windows,
    simulate_trajectory,
)


def evaluate_model(
    model: TemporalNeuralController,
    val_trajs: list[Trajectory],
    *,
    quantize_fp16: bool = True,
    prob_threshold: float = 0.65,
) -> dict[str, object]:
    Xv, mv, yh8, yh16, ymoe, yroute, _ = extract_windows(val_trajs)
    preds = model.predict(Xv, mv, quantize_fp16=quantize_fp16)

    def _binary_metrics(probs: np.ndarray, target: np.ndarray) -> dict[str, float]:
        pred_pos = probs >= prob_threshold
        true_pos = target >= 0.5
        tp = int(np.sum(pred_pos & true_pos))
        fp = int(np.sum(pred_pos & ~true_pos))
        fn = int(np.sum(~pred_pos & true_pos))
        tn = int(np.sum(~pred_pos & ~true_pos))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
        fpr = fp / max(1, fp + tn)
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
        }

    moe_pred = np.argmax(preds["moe_k_probs"], axis=1)
    route_pred = np.argmax(preds["route_probs"], axis=1)

    # Trajectory-level lead-time & false-positive analysis
    lead_times: list[int] = []
    spiral_detected = 0
    spiral_total = 0
    normal_false_alarms = 0
    normal_total = 0
    real_trace_false_alarms = 0
    real_trace_total = 0

    for tr in val_trajs:
        T = len(tr.features)
        wins = tr.windows()
        metas = np.stack(
            [
                np.array(
                    [
                        tr.vram_pressure,
                        float(tr.kv_occupancy[t]),
                        min(1.0, tr.prompt_tokens / 8192.0),
                        float(tr.hardware_flags) / 7.0,
                    ],
                    dtype=np.float32,
                )
                for t in range(T)
            ]
        )
        p = model.predict(wins, metas, quantize_fp16=quantize_fp16)
        hyst = AlertHysteresis(required_streak=2)
        first_alert_step: int | None = None
        for t in range(T):
            act = hyst.step(
                float(p["spiral_prob_h8"][t]),
                float(p["spiral_prob_h16"][t]),
                int(round(float(tr.features[t, 1]))),
                wins[t], min(t + 1, len(wins[t])), *tr.prefix[t],
            )
            if act != 0:
                first_alert_step = t
                break

        if tr.reactive_step is not None:
            spiral_total += 1
            if first_alert_step is not None and first_alert_step < tr.reactive_step:
                lead = tr.offsets[tr.reactive_step] - tr.offsets[first_alert_step]
                lead_times.append(int(lead))
                spiral_detected += 1
        else:
            normal_total += 1
            if first_alert_step is not None:
                normal_false_alarms += 1
            if tr.name.startswith("real:"):
                real_trace_total += 1
                if first_alert_step is not None:
                    real_trace_false_alarms += 1

    # Check fp32 vs fp16 reference diff
    p_f32 = model.predict(Xv, mv, quantize_fp16=False)
    fp16_max_diff = float(np.max(np.abs(preds["logits"] - p_f32["logits"])))

    lead_arr = np.array(lead_times, dtype=np.float64) if lead_times else np.array([0.0])
    return {
        "val_windows": int(len(Xv)),
        "spiral_h8": _binary_metrics(preds["spiral_prob_h8"], yh8),
        "spiral_h16": _binary_metrics(preds["spiral_prob_h16"], yh16),
        "moe_k_accuracy": round(float(np.mean((moe_pred == ymoe)[ymoe >= 0])), 4),
        "phase_route_accuracy": round(float(np.mean((route_pred == yroute)[yroute >= 0])), 4),
        "fp32_vs_fp16_max_logit_diff": round(fp16_max_diff, 6),
        "trajectory_eval": {
            "spiral_trajectories": spiral_total,
            "detected_before_reactive": spiral_detected,
            "detection_rate": round(spiral_detected / max(1, spiral_total), 4),
            "lead_tokens_min": int(np.min(lead_arr)),
            "lead_tokens_p50": round(float(np.median(lead_arr)), 2),
            "lead_tokens_mean": round(float(np.mean(lead_arr)), 2),
            "lead_tokens_max": int(np.max(lead_arr)),
            "normal_trajectories": normal_total,
            "normal_false_alarms": normal_false_alarms,
            "normal_fpr": round(normal_false_alarms / max(1, normal_total), 4),
            "real_trace_val_trajectories": real_trace_total,
            "real_trace_false_alarms": real_trace_false_alarms,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train and compile Neural Conductor for ANE")
    ap.add_argument(
        "--receipts-dir",
        type=Path,
        default=THIS_DIR.parent / "receipts",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=THIS_DIR / "artifacts" / "h13",
    )
    ap.add_argument("--target", default="H13", choices=["H13", "H14"])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--compiler", type=Path, default=DEFAULT_MIL_HWXC)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args(argv)

    train_trajs, val_trajs = build_dataset(args.receipts_dir)
    train_trajs.extend(simulate_trajectory(250000 + i, "normal", i) for i in range(144))
    # Cover both full entropy and the live two-logit approximation. Never
    # transform captured data or amplify positive windows a second time.
    compact = []
    for tr in train_trajs:
        if tr.regime == "captured":
            continue
        features = tr.features.copy()
        p = 1 / (1 + np.exp(-features[:, 3].astype(float)))
        features[:, 4] = -p * np.log(p) - (1 - p) * np.log(1 - p)
        compact.append(replace(tr, features=features))
    train_trajs.extend(compact)
    Xt, mt, yh8, yh16, ymoe, yroute, wt = extract_windows(train_trajs)
    model, history = train_controller(
        Xt, mt, yh8, yh16, ymoe, yroute, wt, epochs=args.epochs
    )
    metrics = evaluate_model(model, val_trajs, quantize_fp16=True)
    model.temporal = train_temporal(args.receipts_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.out_dir / "weights.npz")
    summary = {
        "train_trajectories": len(train_trajs),
        "val_trajectories": len(val_trajs),
        "train_windows": int(len(Xt)),
        "final_train_loss": round(history[-1]["loss"], 4),
        "short_head_metrics": metrics,
        "temporal_task": "Partial motif continuation proxy and simulated MoE and phase labels. Run live_ane_verify.py for joint metrics.",
    }
    (args.out_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    if not args.skip_compile:
        compile_anec_package(model, args.out_dir, target=args.target, compiler_bin=args.compiler)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
