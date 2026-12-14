# Tier-2 Apple ANE Neural Metacontroller Verification Receipt

**Date:** 2026-12-12  
**Status:** Verified LIVE on Apple Silicon ANE (`apple,t6000-ane`, M1 Max `/dev/accel/accel0`)

**Scope:** Live hardware inference on simulated and replayed telemetry, not
live token steering. All positive labels came from simulations (12 reasoning
spirals and 12 token collapses). The four feature-only traces lacked output
IDs; their historical labels cannot establish the absence of actual events.
The original `lead_tokens_*` keys count trajectory steps, not tokens measured
in a running decoder. This receipt predates the `--tier2-shm` serving path.

## 1. Hardware & Toolchain

- **ANE Target:** Apple M1 Max (`T6001`, `apple,t6000-ane`, `aarch64`, Linux `7.3.0-6-2-egpu-ARCH`).
- **Compiler & Runtime:** `mil-hwxc --target H13 --schedule chain` -> `layer1/program-0.anec` (`composed-chain`, 136,320 B), `layer2/program-0.anec` (`composed-chain`, 136,320 B), `head/program-0.anec` (`h13-source-qualified`, 529,024 B), executed in-process via `libane_python.so` under `/var/tmp/ane-run.lock`.
- **Shared-Memory Control Plane:** `layer-splice/tier2-ane/include/tier2_shm.h` (4 KiB C99 seqlock ABI) <-> `layer-splice/native/splice-core/src/tier2_bridge.zig` <-> `layer-splice/tier2-ane/tier2_ane/shm_bridge.py`.

## 2. Commands Run

```sh
# 1. Train & compile H13 ANEC package (build host):
cd layer-splice/tier2-ane
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 train_and_compile.py --target H13 --epochs 90 --out-dir artifacts/h13

# 2. Zig lock-free poll benchmark (aarch64 M1 Max & x86_64):
cd layer-splice/native/splice-core
zig build -Doptimize=ReleaseFast
./zig-out/bin/tier2-shm-tool bench /tmp/t2.shm 500000

# 3. Live ANE verification + zero GPU contention check (on Apple Silicon ANE host):
cd layer-splice/tier2-ane
python3 live_ane_verify.py --pkg artifacts/h13 --receipts ../receipts --backend ane --iters 300 --out-json /tmp/live_ane_result.json

# 4. Unit + integration tests (both ANE and non-ANE hosts):
cd layer-splice
python3 -m pytest tests/unit/test_tier2_ane.py -v
```

## 3. Measured Live Results

| Metric | Measured Value | Target / Bar |
| --- | --- | --- |
| Live ANE 3-layer latency (`min` / `p50` / `p95`, 300 iters) | **`368.04 us` / `385.71 us` (`0.386 ms`) / `608.58 us`** | `< 3.0 ms` (`< 3000 us`) |
| Numerical parity vs CPU fp32 (120 held-out windows) | `max_abs_logit_diff = 0.01088`, `mean = 0.002584` | `< 0.05` |
| Discrete decision match (ANE fp16 vs CPU fp32) | **`100.0%`** (`moe_k`: 1.0, `route`: 1.0, `spiral`: 1.0) | `100%` |
| Early warnings before simulated reactive labels | **`24 / 24`** | `>= 85%` |
| Simulated lead (`p50` / `mean`) | **`13.5` / `15.17` steps** (`min=1`, `max=45`) | Live 8–16 token target unverified |
| False alarms across normal trajectories (including real) | `3 / 64` | `<= 5%` |
| Historical feature-only alarms (not a validated false-alarm rate) | `0 / 4` | — |
| Kernel ANE hardware counters delta (`ane_stats`) | **`+12,603` jobs**, **`+862,440,440 ns`** | `> 0` |
| GPU contention delta (`agx_stats` + `gpu_memory` + `/proc/self/fd`) | **`0` GPU jobs**, **`0 ns` GPU busy**, **`0 B` VRAM delta**, **`0` DRM fds** | `0%` GPU contention |
| Lock-free Tier-1 Zig `pollAdvisory()` latency (500k iters) | **`2.024 ns/poll`** (aarch64 M1 Max) / **`3.126 ns/poll`** (x86_64) | `< 50 ns` |
| SHM stale-TTL & torn odd-seqlock fail-open | **Passed** (`expired_ttl_failed_open: true`) | Zero stall |
| EMNLP 2026 Eq. 4 MoE weight conservation (`k=4 / 8 / 16`) | `k16 alpha=1.041667` (`sum=1.041667`), `k4 alpha=0.802083` (`sum=0.802083`) | Exact ratio |
| `pytest tests/unit/test_tier2_ane.py` on M1 Max ANE | **`5 passed in 3.02s`** (live ANE test executed) | All pass |
| `pytest tests/unit/test_tier2_ane.py` on x86_64 non-ANE host | **`4 passed, 1 skipped`** (clean hardware skip) | Clean skip |
