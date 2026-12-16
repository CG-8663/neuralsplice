#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "4860ff559b622cb5be9a79417992481729817779025420ba75fc6928df8bb285",
    "layer-splice/native/cuda_verify.h": "6846f1ac35e4ff38e31e52dbda1ed14a1942ce19b4a199d018fb2f24a5d0d3ec",
    "layer-splice/native/llama-cuda-verify.patch": "61b0d76c0e8e5e107a2b11b68c8df7dbfe28b436fa8651c892d034966dd00bf7",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
