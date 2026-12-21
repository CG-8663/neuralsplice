"""Managed decode parity from native/, on any host with a llama.cpp build:

        python3 test_managed_live.py TARGET.gguf [--draft-spec TYPES] [--draft-model DRAFT.gguf]
                                 [--n-gpu-layers N] [--n-ctx N] [--k K] [--n N] [--min-accepted N]
                                 [--prompts N] [--raw] [--prismml-bonsai] [-- WORKER FLAGS]

Needs ./ls-worker-llamacpp built against llama-common (./ls-worker-prismml for
--prismml-bonsai), the splice-core binary and llama-tokenize (LLAMA_TOKENIZE,
or $LLAMA_BUILD/bin/llama-tokenize).

Reference: a worker with no drafter attached, decoding one token per record. The
managed worker must return the same raw IDs through LSP1_MANAGED rounds, through
its own plain decode, across a rollback, through `splice-core drive
--managed-decode` and through the HTTP door (`serve --managed-decode`, three
requests on one resident worker). Any difference fails. Extra worker flags
follow `--`.

`--prismml-bonsai` drives ./ls-worker-prismml with --draft-spec draft-mtp
(defaulted when omitted) and requires multi-row VERIFY admission
(verify_limit > 1), positive offered/accepted proposals, and a managed
round whose stats show a rejected suffix verified in one batch
(rows > accepted + 1). A worker that claims a batch but runs scalar fails.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox as mb

CHAT = "<|im_start|>user\n{} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPTS = [
    "Explain the difference between a mutex and a semaphore to a junior developer, with a short "
    "real-world analogy and a two-sentence code-level example.",
    "Repeat this sentence exactly five times, one per line: The quick brown fox jumps over the lazy "
    "dog while the engineer verifies every token against the target model.",
    "Write a Python function that checks whether a string is a palindrome, then show three example calls.",
]
REPEAT = 1  # the prompt whose answer repeats itself: n-gram drafters need it to offer anything
STATS = 6  # LSP1_MANAGED_STATS: offered, accepted, rows, draft_us, verify_us, commit_us
RESET = [0xFFFFFFFF]


VERIFY_LIMIT_RE = re.compile(r"^ls-worker-llamacpp: verify_limit=(-?\d+)$", re.MULTILINE)


def worker_argv(args, session, chan_in, chan_out, extra):
    binary = getattr(args, "binary", "./ls-worker-llamacpp")
    return [binary, "--model", args.target, "--layers", "0:-1", "--first", "--last",
            "--session", session, "--chan-in", chan_in, "--chan-out", chan_out, "--n-ctx", str(args.n_ctx),
            "--n-gpu-layers", str(args.n_gpu_layers), *extra, *args.worker]


def configure_mode(args):
    """Opt-in PrismML Bonsai: ./ls-worker-prismml with the in-target MTP drafter."""
    args.binary = "./ls-worker-prismml" if args.prismml_bonsai else "./ls-worker-llamacpp"
    if args.prismml_bonsai:
        args.draft_spec = args.draft_spec or "draft-mtp"
        assert args.draft_spec == "draft-mtp", "--prismml-bonsai requires --draft-spec draft-mtp"
        assert not args.draft_model, "--prismml-bonsai tests the embedded NextN head"
        assert not {"--draft-model", "--draft-spec"} & set(args.worker), "pass draft options before --"


def parse_verify_limit(text):
    """Return the worker's startup verify width; fail closed on an absent or conflicting report."""
    limits = [int(v) for v in VERIFY_LIMIT_RE.findall(text)]
    assert limits, "worker never reported verify_limit"
    assert len(set(limits)) == 1, f"conflicting verify_limit reports: {limits}"
    return limits[0]


def require_batched_verify(text, rounds):
    """Fail closed unless multi-row VERIFY was admitted and a round verified a rejected suffix.

    `rounds` holds each LSP1_MANAGED round's (offered, accepted, rows) stats. Scalar
    prefix verification stops at the correction row, so rows == accepted + 1; a batch
    that rejected inside its rows keeps rows > accepted + 1, proving the suffix was
    verified together rather than inferred from offered proposals.
    """
    assert "ls-worker-prismml: PTQ1_0" in text, "worker did not load a PTQ1_0 target"
    limit = parse_verify_limit(text)
    assert limit > 1, f"multi-row verify not admitted: verify_limit={limit}"
    offered = sum(o for o, _, _ in rounds)
    accepted = sum(a for _, a, _ in rounds)
    assert offered > 0 and accepted > 0, (offered, accepted)
    for o, a, r in rounds:
        assert 0 <= a <= o and a + 1 <= r <= o + 1 <= limit, (o, a, r)
    proof = [(o, a, r) for o, a, r in rounds if a < o and r > a + 1]
    assert proof, f"scalar-only or fully-accepted rounds, no batched rejected suffix: verify_limit={limit} {rounds}"
    return proof


class Worker:
    def __init__(self, session, args, extra):
        self.session = session
        self.w = mb.ChannelWriter.create(session, "in", (1, 2048), "u32")
        mb.ChannelWriter.create(session, "out", (1, 1, 262144), "u32").close()
        self.r = mb.ChannelReader.open(session, "out", timeout_s=5)
        self.log = tempfile.TemporaryFile()
        env = os.environ.copy()
        env.pop("LS_WORKER_RESIDENT", None)  # allow orderly shutdown and cache counter flush
        self.proc = subprocess.Popen(worker_argv(args, session, "in", "out", extra), stderr=self.log, env=env)

    def text(self):
        return os.pread(self.log.fileno(), self.log.tell(), 0).decode(errors="replace")

    def _alive(self, op):
        """Retry a mailbox op in short waits; a worker that refused or died never answers."""
        while True:
            try:
                return op(int(10e9))
            except TimeoutError:
                if self.proc.poll() is not None:
                    raise AssertionError("worker exited:\n" + self.text()[-2000:]) from None

    def send(self, ids, flags=0):
        # send_frame times out before it writes, so a retry cannot send twice.
        self._alive(lambda t: self.w.send_frame(np.array(ids, np.uint32).tobytes(), (1, len(ids)), flags, t))

    def recv(self):
        buf, shape, flags, _ = self._alive(self.r.recv_frame)
        return np.frombuffer(buf, np.uint32).tolist(), shape, flags

    def start(self, prompt):
        self.send(RESET, mb.FLAG_COMMIT | mb.FLAG_RESET)
        self.send(prompt)
        return self.recv()[0][:1]

    def plain(self, prompt, n):
        out = self.start(prompt)
        while len(out) < n:
            self.send(out[-1:])
            out += self.recv()[0][:1]
        return out

    def round(self, anchor, k):
        """One LSP1_MANAGED round: (tokens, stats). The record must describe itself."""
        self.send([anchor, k], mb.FLAG_MANAGED)
        ids, shape, flags = self.recv()
        assert flags & mb.FLAG_MANAGED_DONE == mb.FLAG_MANAGED_DONE, f"no managed ack, flags={flags:#x}"
        toks = ids[:shape[1]]
        stats, sshape, _ = self.recv()
        assert sshape[:2] == (1, STATS), sshape
        offered, accepted, rows = stats[:3]
        assert offered <= k and accepted <= offered and len(toks) == accepted + 1, (k, stats, toks)
        assert len(toks) <= rows <= offered + 1, (stats, toks)
        assert (flags >> 16) <= len(toks), "EOG ordinal past the emitted prefix"
        return toks, stats

    def managed(self, prompt, n, k, rollback=False, trace=None):
        out, total = self.start(prompt), np.zeros(STATS, np.int64)
        rounds = 0
        while len(out) < n:
            toks, stats = self.round(out[-1], min(k, n - len(out) - 1))
            if trace is not None:
                trace.append(tuple(int(x) for x in stats[:3]))
            out += toks
            total += stats
            rounds += 1
            if rollback and rounds % 3 == 0 and len(toks) > 1:
                # A watchdog rewind: retract the last token and trim the row under it.
                out.pop()
                self.send([1], mb.FLAG_COMMIT)
        return out, total, rounds

    def finish_chonk(self, mtp):
        self.send(RESET, mb.FLAG_COMMIT | mb.FLAG_RESET | mb.FLAG_END_OF_SESSION)
        assert self.proc.wait(timeout=60) == 0, self.text()[-2000:]
        log = self.text()
        assert re.search(rf"Chonk device=(CUDA0|Vulkan0) cache_mib=[1-9]\d* n_rs_seq={2 if mtp else 0}\b", log)
        stats = chonk_stats(log, mtp)
        print("MTP-2" if mtp else "serial", json.dumps(stats, sort_keys=True), flush=True)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=30)
        mb.destroy(self.session)


def chonk_stats(log, mtp):
    records = re.findall(r"^MOE_CACHE_STATS (.+)$", log, re.MULTILINE)
    assert len(records) == 1, f"expected one target cache, got {len(records)}"
    stats = json.loads(records[0])
    assert stats["hits"] > 0 and stats["gpu_misses"] > 0 and stats["h2d_bytes"] > 0, stats
    assert stats["cpu_misses"] == 0 and stats["lookups"] == stats["hits"] + stats["gpu_misses"], stats
    if mtp:
        assert 0 < stats["prefetch_issued"] <= stats["gpu_misses"], stats
        assert 0 < stats["prefetch_bytes"] <= stats["h2d_bytes"], stats
    else:
        assert stats["prefetch_issued"] == stats["prefetch_bytes"] == 0, stats
    return stats


def tokenize(model, text):
    tool = os.environ.get("LLAMA_TOKENIZE") or str(Path(os.environ.get("LLAMA_BUILD", ""), "bin", "llama-tokenize"))
    out = subprocess.run([tool, "-m", model, "-p", text, "--ids", "--log-disable"],
                         capture_output=True, text=True, check=True).stdout
    return [int(t) for t in re.findall(r"-?\d+", out.strip().splitlines()[-1])]


def drive(args, extra, prompt):
    """The door's own driver against a fresh managed worker."""
    session = f"managed-drive-{os.getpid()}"
    core = "splice-core/zig-out/bin/splice-core"
    drv = subprocess.Popen(
        [core, "drive", "--session", session, "--prompt-ids", ",".join(map(str, prompt)),
         "--n-decode", str(args.n), "--timeout", "1800", "--managed-decode", "--spec-k", str(args.k),
         "--chans", "drv2a:u32:1x2048;b2drv:u32:1x262144"], stderr=subprocess.PIPE, text=True)
    worker = subprocess.Popen(worker_argv(args, session, "drv2a", "b2drv", extra), stderr=subprocess.DEVNULL)
    try:
        err = drv.communicate(timeout=1800)[1]
        assert drv.returncode == 0, err
    finally:
        worker.terminate()
        worker.wait(timeout=30)
        mb.destroy(session)
    ids = re.search(r"tokens: ([0-9 ]+)", err)
    managed = re.search(r"managed: .*", err)
    assert ids and managed, err
    tokens = list(map(int, ids[1].split()))
    spec = re.search(r"spec: (\d+)/(\d+) drafts accepted", err)
    return tokens, (int(spec[1]), int(spec[2])) if spec else (0, 0), managed[0]


def serve(args, extra, prompts, expected):
    """The HTTP door over one resident managed worker: IDs per request, then its counters."""
    session = f"managed-door-{os.getpid()}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    with tempfile.TemporaryDirectory() as tmp:
        door = subprocess.Popen(
            ["splice-core/zig-out/bin/splice-core", "serve", "--session", session, "--listen", addr,
             "--in", "drv2a", "--out", "b2drv", "--timeout", "1800", "--managed-decode", "--spec-k", str(args.k),
             "--chans", "drv2a:u32:1x2048;b2drv:u32:1x262144"], stderr=subprocess.DEVNULL)
        worker = subprocess.Popen(
            worker_argv(args, session, "drv2a", "b2drv", ["--ready-file", f"{tmp}/ready", *extra]),
            stderr=subprocess.DEVNULL)
        try:
            while not Path(tmp, "ready").exists():
                assert door.poll() is None and worker.poll() is None, "door or worker exited"
                time.sleep(0.1)
            for i in (REPEAT % len(prompts), 0, REPEAT % len(prompts)):
                body = json.dumps(dict(prompt_token_ids=prompts[i], max_tokens=args.n)).encode()
                with urllib.request.urlopen(f"http://{addr}/v1/completions", body, timeout=1800) as r:
                    choice = json.load(r)["choices"][0]
                got = choice["token_ids"]
                assert got and got == expected[i][:len(got)], f"door request for prompt {i}: IDs differ"
                assert len(got) == args.n or choice["finish_reason"] == "stop", choice["finish_reason"]
            with urllib.request.urlopen(f"http://{addr}/v1/splice/stats", timeout=30) as r:
                stats = json.load(r)
        finally:
            for p in (door, worker):
                p.terminate()
                p.wait(timeout=30)
            mb.destroy(session)
    spec, managed = stats["spec"], stats["managed"]
    assert stats["requests"] == 3 and managed["rounds"] > 0 and spec["accepted"] <= spec["offered"], stats
    return spec, managed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--draft-spec", default="")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--n-gpu-layers", type=int, default=0)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--min-accepted", type=int, default=1)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS), help="use the first N prompts (large targets)")
    ap.add_argument("--raw", action="store_true", help="prompts without the ChatML wrapper")
    ap.add_argument("--prismml-bonsai", action="store_true",
                    help="PrismML Bonsai via ./ls-worker-prismml with draft-mtp and batched verify proof")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args = ap.parse_args(argv[:cut])
    args.worker = argv[cut + 1:]
    configure_mode(args)
    chonk = "--chonk-cache-mib" in args.worker
    if chonk:
        assert args.draft_spec == "draft-mtp" and args.draft_model and args.k == 2 and args.n_gpu_layers > 0
    extra = [f for flag, v in (("--draft-spec", args.draft_spec), ("--draft-model", args.draft_model)) if v
             for f in (flag, v)]
    assert extra, "give --draft-spec and/or --draft-model: an in-worker drafter is the point"
    prompts = [tokenize(args.target, p if args.raw else CHAT.format(p)) for p in PROMPTS[:args.prompts]]

    ref = Worker(f"managed-ref-{os.getpid()}", args, [])
    try:
        expected = [ref.plain(p, args.n) for p in prompts]
        if chonk:
            ref.finish_chonk(False)
    finally:
        ref.close()
    if args.prismml_bonsai:
        assert parse_verify_limit(ref.text()) == 1, "Bonsai reference must stay scalar"
    print(f"reference: {len(prompts)} prompts x {args.n} IDs from the drafter-free serial worker", flush=True)

    offered = accepted = 0
    trace = [] if args.prismml_bonsai else None
    w = Worker(f"managed-{os.getpid()}", args, extra)
    try:
        for i, (p, want) in enumerate(zip(prompts, expected)):
            got, total, rounds = w.managed(p, args.n, args.k, trace=trace)
            assert got == want, f"prompt {i}: managed IDs differ at {next(j for j, (a, b) in enumerate(zip(got, want)) if a != b)}"
            assert len(got) == 1 + rounds + total[1], "a token no round accounts for"
            offered += int(total[0])
            accepted += int(total[1])
            print(f"prompt {i}: {args.n}/{args.n} IDs identical, rounds={rounds} offered={total[0]} "
                  f"accepted={total[1]} verify_rows={total[2]} draft_us={total[3]} verify_us={total[4]} commit_us={total[5]}", flush=True)
            # K = 0 is a plain step through the same op; the tapped target alone must not move either.
            assert w.managed(p, args.n, 0)[0] == want and w.plain(p, args.n) == want, f"prompt {i}: plain IDs differ"
            assert w.managed(p, args.n, args.k, rollback=True)[0] == want, f"prompt {i}: IDs differ after a rollback"
        assert "in-worker drafter admitted" in w.text(), w.text()[-2000:]
        if args.prismml_bonsai:
            proof = require_batched_verify(w.text(), trace)
            print(f"bonsai batch proof: verify_limit={parse_verify_limit(w.text())} "
                  f"rejected-suffix rounds={len(proof)} first={proof[0]}", flush=True)
        if chonk:
            assert offered > accepted > 0, "need both accepted and rejected MTP proposals"
            w.finish_chonk(True)
        for line in w.text().splitlines():
            if "economics" in line:
                print("gate:", line, flush=True)
    finally:
        w.close()
    assert accepted >= args.min_accepted and accepted <= offered, (accepted, offered)

    tokens, (d_acc, d_off), line = drive(args, extra, prompts[REPEAT % len(prompts)])
    assert tokens == expected[REPEAT % len(prompts)], "splice-core drive --managed-decode IDs differ"
    assert d_acc <= d_off
    print(f"drive: {args.n}/{args.n} IDs identical, spec {d_acc}/{d_off}, {line}")
    spec, managed = serve(args, extra, prompts, expected)
    assert spec["offered"] >= args.min_accepted, spec
    print(f"door: 3 requests, IDs identical, /v1/splice/stats spec={spec} managed={managed}")
    print(f"PASS managed decode: {len(prompts)} prompts x {args.n} raw IDs identical to the drafter-free serial worker "
          f"(managed, K=0, plain, rollback, drive, door); offered={offered} accepted={accepted}")


if __name__ == "__main__":
    main()
