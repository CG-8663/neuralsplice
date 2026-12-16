#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "86fc155d4bccaf366b6d7307ac2b6e60b10987539285c99247a4187c7be7805a",
    "layer-splice/native/cuda_verify.h": "6846f1ac35e4ff38e31e52dbda1ed14a1942ce19b4a199d018fb2f24a5d0d3ec",
    "layer-splice/native/llama-cuda-verify.patch": "0ef7a13c1a6cf8d3f0048dac963acf23bc51bd180bd8c2798f84c03c2abac2d0",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
