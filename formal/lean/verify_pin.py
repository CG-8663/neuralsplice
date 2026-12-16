#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "11daf6d0b01317d0e74dd94d8173d0cdfa5f37e76b456ccc088437c92ea95598",
    "layer-splice/native/cuda_verify.h": "6846f1ac35e4ff38e31e52dbda1ed14a1942ce19b4a199d018fb2f24a5d0d3ec",
    "layer-splice/native/llama-cuda-verify.patch": "d1926a4c5abf307b686c8e5049a6f7625fbcdc27cffc37775734aff82c105a74",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
