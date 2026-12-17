"""Start the llama.cpp worker the way test_managed_live.py does, keep its stderr, and timestamp the lines that matter:
model load, the VERIFY calibration verdict, the admitted verify_limit, ready. Prints seconds since spawn per line.

    python3 admit_probe.py TARGET.gguf [--draft-model DRAFT.gguf] [--n-ctx N] [--timeout S]

Run from native/ (needs ./ls-worker-llamacpp and the layersplice package on the path)."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox as mb

KEYS = ("calibration", "verify_limit", "admitted", "ready", "n_rs_seq", "offloaded", "context", "sched_reserve")

ap = argparse.ArgumentParser()
ap.add_argument("target")
ap.add_argument("--draft-model")
ap.add_argument("--n-ctx", type=int, default=4096)
ap.add_argument("--timeout", type=float, default=600)
args = ap.parse_args()

session = f"admit{os.getpid()}"
w = mb.ChannelWriter.create(session, "in", (1, 2048), "u32")
mb.ChannelWriter.create(session, "out", (1, 1, 262144), "u32").close()
log = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
argv = ["./ls-worker-llamacpp", "--model", args.target, "--layers", "0:-1", "--first", "--last", "--session", session,
        "--chan-in", "in", "--chan-out", "out", "--n-ctx", str(args.n_ctx), "--n-gpu-layers", "99"]
if args.draft_model:
    argv += ["--draft-spec", "draft-dflash2", "--draft-model", args.draft_model, "--draft-n-max", "7", "--draft-chain"]
t0 = time.time()
proc = subprocess.Popen(argv, stderr=log, env=dict(os.environ, LS_WORKER_RESIDENT="1"))
seen = 0
buf = b""
try:
    while time.time() - t0 < args.timeout and proc.poll() is None:
        time.sleep(0.05)
        log.flush()
        data = os.pread(log.fileno(), 1 << 20, seen)
        if not data:
            continue
        seen += len(data)
        buf += data
        *lines, buf = buf.split(b"\n")
        for ln in lines:
            s = ln.decode(errors="replace")
            if any(k in s for k in KEYS):
                print(f"{time.time() - t0:8.2f}s  {s[:170]}", flush=True)
            if "verify_limit" in s:
                raise SystemExit(0)
finally:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    os.unlink(log.name)
