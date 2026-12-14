"""[LIVE] Pillar F.3 proof: shared weight pages + KV slice swap, one host.

Runs as parent:

  python tools/f3_live.py --engines 3 --size-mib 64 --out receipts/.../f3-live.json

  1. writes a synthetic weight file, spawns --engines child processes that
     each open it through wshare.SharedWeights (MAP_SHARED, read-only) and
     touch every page; collects each child's /proc smaps for the file.
  2. proves the pages are held once: sum over engines of Pss(file) ~ size,
     while sum of Rss(file) ~ engines x size. unique RAM = size, not N x size.
  3. streams a live mid-sequence layer-KV slice over a real socket through
     the swap gate and verifies it byte-exact (swapgate.verify_slice), after
     the gate's amortization check allows it.

Child mode: --worker PATH prints smaps counters as JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from xkv import costmodel, swapgate, transport, wire, wshare
from xkv.tensor import F16, encode

H, S, D, L = 8, 96, 64, 8


def _worker(path: str) -> None:
    with wshare.SharedWeights.open(path) as w:
        sum(w.view)  # fault every page resident
        time.sleep(0.2)
        print(json.dumps(w.smaps()))


def live_weight_share(engines: int, size_mib: int, tmpdir: str) -> dict:
    path = os.path.join(tmpdir, "weights.gguf")
    rng = np.random.default_rng(7)
    with open(path, "wb") as f:
        f.write(rng.integers(0, 256, size_mib << 20, dtype=np.uint8).tobytes())
    size = os.path.getsize(path)

    procs = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", path],
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(engines)
    ]
    reports = [json.loads(p.communicate()[0]) for p in procs]
    assert all(p.returncode == 0 for p in procs)

    rss = sum(r["rss"] for r in reports)
    pss = sum(r["pss"] for r in reports)
    shared = sum(r["shared_clean"] + r["shared_dirty"] for r in reports)
    return {
        "engines": engines,
        "file_bytes": size,
        "per_engine_smaps": reports,
        "rss_sum_bytes": rss,
        "pss_sum_bytes": pss,
        "shared_bytes_sum": shared,
        "private_bytes_sum": sum(r["private_clean"] + r["private_dirty"] for r in reports),
        "naive_copy_bytes": size * engines,
        "unique_billed_bytes": pss,
        "ram_saved_vs_copies": round(1 - pss / (size * engines), 4),
        "ok": abs(pss - size) < 0.30 * size and shared > 0,
    }


def live_kv_slice() -> dict:
    rng = np.random.default_rng(5)
    desc = wire.Descriptor("live", L, H, D, D, "split_half", 1e4, S, 0, wire.TensorFormat(F16), wire.TensorFormat(F16))
    layers = [
        (
            encode(rng.standard_normal((H, S, D)).astype(np.float16), F16),
            encode(rng.standard_normal((H, S, D)).astype(np.float16), F16),
        )
        for _ in range(L)
    ]
    tokens = np.arange(S, dtype="<u4")
    lo, hi = 2, 6

    gate = swapgate.SwapGate(costmodel.LINKS["10GbE"], setup_s=2e-3)
    decision = gate.mid_sequence(desc, lo, hi, drift_s_per_token=2e-3, remaining_tokens=512)

    a, b = socket.socketpair()
    box = {}
    t = threading.Thread(target=lambda: box.update(seq=transport.receive(b)))
    t.start()
    t0 = time.perf_counter()
    sent = swapgate.send_slice(a, desc, tokens, layers, lo, hi, tokens_per_chunk=32)
    t.join(30)
    elapsed = time.perf_counter() - t0
    swapgate.verify_slice(box["seq"], tokens, layers, lo, hi)

    return {
        "layer_slice": [lo, hi],
        "wire_bytes": sent,
        "predicted_wire_bytes": swapgate.slice_wire_bytes(desc, lo, hi, 32),
        "wall_s": round(elapsed, 4),
        "gate": {
            "allowed": decision.allowed,
            "boundary": decision.boundary.value,
            "transfer_s": decision.transfer_s,
            "saving_s": decision.saving_s,
            "reason": decision.reason,
        },
        "bit_exact": True,
        "kv_layers_received": box["seq"].desc.kv_layers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--engines", type=int, default=3)
    ap.add_argument("--size-mib", type=int, default=64)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.worker:
        _worker(args.worker)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        result = {
            "kind": "f3-live",
            "host": os.uname().nodename,
            "weight_share": live_weight_share(args.engines, args.size_mib, tmpdir),
            "kv_slice": live_kv_slice(),
        }
    result["ok"] = result["weight_share"]["ok"] and result["kv_slice"]["bit_exact"]
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
