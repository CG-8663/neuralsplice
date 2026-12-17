"""Matched ABBA bench: Strata managed (NextN/MTP) decode vs plain decode.

Same LSP1 wire path and worker as test_strata_cuda_live.py. Two resident
workers — control (--first --last, no drafter) and managed (--mtp MTP_RT) —
each serve the same greedy prompts; requests interleave A/B/B/A on the same
prompt so drift cancels and outputs are directly comparable. Decode wall
time covers the generation loop only (prompt prefill excluded); tok/s =
emitted tokens / decode seconds. Managed offered and accepted come from the
worker's own LSP1_MANAGED stats record, and every managed answer must equal
the control arm's token-for-token.

    STRATA_SRC=... STRATA_BUILD=... MODEL=<pack dir> \\
    NATIVE_GGUF=... PLE_GGUF=... MTP_RT=<rt dir> \\
    python3 bench_strata_managed.py [--tokens 96] [--rounds 3] [--k 3]

Requires the CUDA live-gate inputs; missing inputs fail loudly.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HC_ROOT = Path(__file__).resolve().parents[2]
NATIVE = HC_ROOT / "layer-splice" / "native"
sys.path.insert(0, str(HC_ROOT / "layer-splice"))
from layersplice import mailbox as mb  # noqa: E402

WORKER_BIN = NATIVE / "ls-worker-strata"

STRATA_SRC = os.environ.get("STRATA_SRC", "")
STRATA_BUILD = os.environ.get("STRATA_BUILD", "") or (
    os.path.join(STRATA_SRC, "build") if STRATA_SRC else ""
)
MODEL = os.environ.get("MODEL", "")
NATIVE_GGUF = os.environ.get("NATIVE_GGUF", "")
PLE_GGUF = os.environ.get("PLE_GGUF", "")
MTP_RT = os.environ.get("MTP_RT", "")

N_LAYERS = int(os.environ.get("N_LAYERS", "40"))
N_CTX = int(os.environ.get("N_CTX", "1024"))
WIRE_D = int(os.environ.get("WIRE_D", "10244"))

PROMPTS = [
    # the receipted greedy prompt (receipts/strata-parity.json prompt_ids)
    [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
        151644, 872, 198, 40, 1075, 311, 2003, 1246, 3960, 7456, 3691, 4378,
        304, 264, 718, 2948, 304, 1119, 320, 421, 13, 1210, 198, 1446, 264,
        2797, 3691, 11, 1221, 10352, 279, 4399, 323, 4710, 13, 151645, 198,
        151644, 77091, 198,
    ],
    # a second prompt so acceptance is not tuned to one text
    [
        151644, 872, 198, 14990, 279, 10056, 13, 1246, 3691, 1156, 369, 7166,
        13, 1446, 279, 2446, 304, 1668, 11, 1210, 198, 1446, 264, 2797, 3691,
        11, 1221, 10352, 279, 4399, 323, 4710, 13, 151645, 198, 151644, 77091,
        198,
    ],
]


def need(name):
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} is required; missing inputs fail")
    return value


def tokens(seq):
    return np.asarray(seq, dtype=np.uint32).reshape(1, len(seq))


def argmax_rows(payload, shape):
    return np.frombuffer(payload, dtype=np.uint32).reshape(shape)


class Stage:
    """One resident worker + its LSP1 channels (same shape as the live test)."""

    def __init__(self, session, extra):
        self.session = session
        os.makedirs(mb.session_dir(session), exist_ok=True)
        for name in ("in", "out"):
            try:
                os.unlink(mb.channel_path(session, name))
            except FileNotFoundError:
                pass
        mb.ChannelWriter.create(session, "in", (1, N_CTX), "u32").close()
        mb.ChannelWriter.create(session, "out", (1, N_CTX), "u32").close()
        self.in_w = mb.ChannelWriter.attach(session, "in", timeout_s=10.0)
        self.out_r = mb.ChannelReader.open(session, "out", timeout_s=10.0)
        self.ready = f"/tmp/ls-{session}.ready"
        try:
            os.unlink(self.ready)
        except FileNotFoundError:
            pass
        cmd = [
            str(WORKER_BIN),
            "--model", MODEL,
            "--native", NATIVE_GGUF,
            "--ple-gguf", PLE_GGUF,
            "--layers", f"0:{N_LAYERS}",
            "--session", session,
            "--chan-in", "in",
            "--chan-out", "out",
            "--ready-file", self.ready,
            "--n-ctx", str(N_CTX),
            "--first", "--last",
            *extra,
        ]
        log_path = f"/tmp/ls-{session}.log"
        self.log = open(log_path, "wb")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 1800.0
        while not os.path.exists(self.ready):
            if self.proc.poll() is not None:
                self.log.close()
                raise AssertionError(
                    f"worker died during engine open ({session}); see {log_path}"
                )
            if time.time() > deadline:
                self.proc.kill()
                raise AssertionError(f"worker never wrote ready ({session})")
            time.sleep(0.5)

    def send(self, record, shape, flags=0):
        self.in_w.send_frame(record.tobytes(), tuple(shape), flags)

    def step(self, record, shape, flags=0):
        self.send(record, shape, flags)
        return self.recv()

    def recv(self):
        buf, shape, rflags, _end = self.out_r.recv_frame(600_000_000_000)
        return bytes(buf), shape, rflags

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.in_w.close()
        self.out_r.close()
        self.log.close()


def decode_control(stage, prompt, target):
    """Plain decode: one token per record. Returns (ids, decode_seconds)."""
    # RESET|COMMIT is a control frame: the worker emits no reply, so it must
    # be send-only or the next recv deadlocks (same as the live gate).
    stage.send(tokens([0xFFFFFFFF]), (1, 1), mb.FLAG_RESET | mb.FLAG_COMMIT)
    payload, shape, _f = stage.step(tokens(prompt), (1, len(prompt)))
    out = [int(argmax_rows(payload, shape).reshape(-1)[-1])]
    t0 = time.perf_counter()
    while len(out) < target:
        payload, shape, _f = stage.step(tokens([out[-1]]), (1, 1))
        out.append(int(argmax_rows(payload, shape).reshape(-1)[-1]))
    dt = time.perf_counter() - t0
    return out, dt


def decode_managed(stage, prompt, target, k):
    """Managed decode: FLAG_MANAGED rounds drafted by the pack's NextN head.
    Returns (ids, decode_seconds, offered, accepted, draft_us, verify_us)."""
    stage.send(tokens([0xFFFFFFFF]), (1, 1), mb.FLAG_RESET | mb.FLAG_COMMIT)
    payload, shape, _f = stage.step(tokens(prompt), (1, len(prompt)))
    out = [int(argmax_rows(payload, shape).reshape(-1)[-1])]
    offered = accepted = draft_us = verify_us = 0
    t0 = time.perf_counter()
    while len(out) < target:
        payload, shape, flags = stage.step(
            tokens([out[-1], k]), (1, 2), mb.FLAG_MANAGED
        )
        assert flags & mb.FLAG_MANAGED_DONE == mb.FLAG_MANAGED_DONE, flags
        out += [int(t) for t in argmax_rows(payload, shape).reshape(-1)]
        spayload, _s, _sf = stage.recv()
        stats = np.frombuffer(spayload, dtype=np.uint32)
        assert stats[1] <= stats[0] <= k and stats[2] == stats[0] + 1, stats
        offered += int(stats[0])
        accepted += int(stats[1])
        draft_us += int(stats[3])
        verify_us += int(stats[4])
    dt = time.perf_counter() - t0
    return out, dt, offered, accepted, draft_us, verify_us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    for name in ("STRATA_SRC", "STRATA_BUILD", "MODEL", "NATIVE_GGUF",
                 "PLE_GGUF", "MTP_RT"):
        need(name)

    # build the engine-linked worker the same way the live gate does
    r = subprocess.run(
        ["make", "-C", str(NATIVE), "ls-worker-strata",
         f"STRATA_SRC={STRATA_SRC}", f"STRATA_BUILD={STRATA_BUILD}"],
        capture_output=True, text=True, timeout=3600,
    )
    if r.returncode != 0:
        sys.exit(f"make ls-worker-strata failed:\n{r.stderr[-4000:]}")
    if not WORKER_BIN.exists():
        sys.exit("make produced no ls-worker-strata")

    control = Stage("strata-bench-control", [])
    managed = Stage("strata-bench-managed", ["--mtp", MTP_RT])
    runs = []
    try:
        # warm-up request per arm (graph capture, drafter prefill, GPU clocks),
        # untimed — a full-length decode so no timed run pays first-touch costs
        decode_control(control, PROMPTS[0], args.tokens)
        decode_managed(managed, PROMPTS[0], args.tokens, args.k)

        # ABBA on the same prompt: control, managed, managed, control per round
        for rnd in range(args.rounds):
            prompt_idx = rnd % len(PROMPTS)
            prompt = PROMPTS[prompt_idx]
            for arm in ("control", "managed", "managed", "control"):
                stage = control if arm == "control" else managed
                if arm == "control":
                    ids, dt = decode_control(stage, prompt, args.tokens)
                    runs.append({"arm": arm, "p": prompt_idx, "ids": ids,
                                 "s": dt})
                else:
                    ids, dt, off, acc, dus, vus = decode_managed(
                        stage, prompt, args.tokens, args.k
                    )
                    runs.append({"arm": arm, "p": prompt_idx, "ids": ids,
                                 "s": dt, "offered": off, "accepted": acc,
                                 "draft_us": dus, "verify_us": vus})
    finally:
        control.stop()
        managed.stop()

    # parity: every run on a prompt must return the same token ids
    by_prompt = {}
    for r in runs:
        by_prompt.setdefault(r["p"], []).append(r)
    mismatches = 0
    for p, group in by_prompt.items():
        ref = group[0]["ids"]
        for r in group[1:]:
            if r["ids"] != ref:
                mismatches += 1
                print(f"PARITY MISMATCH prompt={p} arm={r['arm']}")

    def arm_runs(arm):
        return [r for r in runs if r["arm"] == arm]

    def rate(rs):
        return sum(len(r["ids"]) for r in rs) / sum(r["s"] for r in rs)

    ctl, mgd = arm_runs("control"), arm_runs("managed")
    offered = sum(r.get("offered", 0) for r in mgd)
    accepted = sum(r.get("accepted", 0) for r in mgd)
    draft_us = sum(r.get("draft_us", 0) for r in mgd)
    verify_us = sum(r.get("verify_us", 0) for r in mgd)

    print(f"control : {len(ctl)} runs, {rate(ctl):.2f} tok/s")
    print(f"managed : {len(mgd)} runs, {rate(mgd):.2f} tok/s")
    print(f"speedup : {rate(mgd) / rate(ctl):.3f}x")
    print(f"managed offered={offered} accepted={accepted} "
          f"accept_rate={accepted / offered if offered else 0:.3f}")
    if draft_us or verify_us:
        print(f"managed worker-side draft_us={draft_us / 1e6:.3f}s "
              f"verify_us={verify_us / 1e6:.3f}s "
              f"(sum { (draft_us + verify_us) / 1e6:.3f}s over "
              f"{len(mgd)} runs)")
    print(f"parity  : {'OK' if mismatches == 0 else f'{mismatches} MISMATCHES'}")
    for i, r in enumerate(runs):
        extra = (f" offered={r['offered']} accepted={r['accepted']}"
                 f" draft_ms={r.get('draft_us', 0) / 1e3:.1f}"
                 f" verify_ms={r.get('verify_us', 0) / 1e3:.1f}"
                 if r["arm"] == "managed" else "")
        print(f"  [{i}] {r['arm']:7s} p={r['p']} tokens={len(r['ids'])} "
              f"s={r['s']:.3f} tok/s={len(r['ids']) / r['s']:.2f}{extra}")

    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
