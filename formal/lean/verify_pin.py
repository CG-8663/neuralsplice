#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "layer-splice/layersplice/ls_bench.py": "9c590de97fa9de309fdc3a768ea7688318b39ee24a034e8316b2b2676178dc93",
    "layer-splice/native/ls_worker_llamacpp.cpp": "22d261c6952177abe4fd0510bd42fb97d810d2a5c9d278fcabbbdb39dfc76150",
    "layer-splice/native/cuda_verify.h": "f21e2c06b324c2d1e83acbcedf21674b36154227229039efe7f74ad6bc27c48b",
    "layer-splice/native/llama-cuda-verify.patch": "026267a4e635e1c871040cae84bdfdf1ed770299360cf5d3673e799f1d3435a5",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
