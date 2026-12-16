#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "dfb48e4af2b0e61617d1c6b760552fd71ed33cdbcfa119179c74badc8dfc60ee",
    "layer-splice/native/ls_worker_llamacpp.cpp": "5cda73ffa2dea99c1d6b66252901e6badac382079907c197fc38ca3c57af2221",
    "layer-splice/native/cuda_verify.h": "6846f1ac35e4ff38e31e52dbda1ed14a1942ce19b4a199d018fb2f24a5d0d3ec",
    "layer-splice/native/llama-cuda-verify.patch": "0ef7a13c1a6cf8d3f0048dac963acf23bc51bd180bd8c2798f84c03c2abac2d0",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
