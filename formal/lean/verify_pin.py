#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "dfb48e4af2b0e61617d1c6b760552fd71ed33cdbcfa119179c74badc8dfc60ee",
    "layer-splice/native/ls_worker_llamacpp.cpp": "22d261c6952177abe4fd0510bd42fb97d810d2a5c9d278fcabbbdb39dfc76150",
    "layer-splice/native/cuda_verify.h": "f21e2c06b324c2d1e83acbcedf21674b36154227229039efe7f74ad6bc27c48b",
    "layer-splice/native/llama-cuda-verify.patch": "0ef7a13c1a6cf8d3f0048dac963acf23bc51bd180bd8c2798f84c03c2abac2d0",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
