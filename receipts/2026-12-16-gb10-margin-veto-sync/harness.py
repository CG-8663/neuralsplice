"""Recorded-target harness: run the real run_spec_pipeline against a real draft worker (CPU) and a fake
target that answers from a committed greedy stream. Tokens out are exact by construction; what it measures
is the round structure (which rounds ran, what they accepted) for any gate."""
import json
import os
import subprocess
import sys
import time

import numpy as np

from layersplice import mailbox as mb
from layersplice import ls_bench
from layersplice.ls_bench import Chan, ModelDrafter

NONE = 0xFFFFFFFF


class Target:
    """drv_in and stage_out in one: the target's KV is a count of rows, all of them the true prefix."""

    def __init__(self, prompt, tokens, gaps):
        self.stream = list(prompt) + list(tokens)
        self.n_prompt = len(prompt)
        self.gaps = gaps            # gaps[k] is the margin behind tokens[k + 1]
        self.fed = 0
        self.q = []
        self.ep = self

    def _at(self, i):
        return self.stream[i] if i < len(self.stream) else NONE

    def _gap(self, i):
        k = i - self.n_prompt - 1
        return self.gaps[k] if 0 <= k < len(self.gaps) else 10.0

    def produce(self, arr, flags=0, end=False):
        row = [int(x) for x in np.asarray(arr).reshape(-1)]
        if flags & mb.FLAG_COMMIT:
            self.fed -= row[0]
            return
        if flags & ls_bench.VERIFY:
            good = True
            amax, gaps = [], []
            for k, t in enumerate(row):
                good = good and (self.fed + k >= len(self.stream) or t == self.stream[self.fed + k])
                amax.append(self._at(self.fed + k + 1) if good else NONE)
                gaps.append(self._gap(self.fed + k + 1) if good else 10.0)
            self.fed += len(row)
            self.q.append((np.array([amax], dtype=np.uint32), 0))
            if flags & ls_bench.SEND_LOGITS:
                self.q.append(np.array(gaps, dtype=np.float16))
            return
        for k, t in enumerate(row):
            assert self.fed + k >= len(self.stream) or t == self.stream[self.fed + k], \
                f"target fed {t} at {self.fed + k}, stream has {self._at(self.fed + k)}"
        self.fed += len(row)
        self.q.append((np.array([[self._at(self.fed)]], dtype=np.uint32), 0))

    def consume(self, timeout_s):
        return self.q.pop(0)

    def recv_frame(self, timeout_ns):
        g = self.q.pop(0)
        return g.tobytes(), g.shape, 0, False


class DraftWorker:
    def __init__(self, worker, model, layers, width, threads=8):
        self.sid = f"h{os.getpid()}x{int(time.time() * 1e3) % 100000}"
        for ch in ("d2w", "w2d"):
            mb.ChannelWriter.create(self.sid, ch, (1, width), "u32").close()
        ready = f"/tmp/ls-rd-{self.sid}"
        self.log = open(f"/tmp/ls-draft-{self.sid}.log", "w")
        self.proc = subprocess.Popen(
            [worker, "--model", model, "--session", self.sid, "--layers", f"0:{layers}", "--chan-in", "d2w",
             "--chan-out", "w2d", "--first", "--last", "--n-ctx", "8192", "--n-gpu-layers", "0",
             "--threads", str(threads), "--n-rs-seq", "0", "--ready-file", ready,
             "--report", f"/tmp/ls-d-{self.sid}.json"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 600
        while not os.path.exists(ready):
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"draft worker did not start, see {self.log.name}")
            time.sleep(0.2)
        os.unlink(ready)

    def drafter(self, draft_op=True):
        return ModelDrafter(Chan(mb.ChannelWriter.attach(self.sid, "d2w")),
                            Chan(mb.ChannelReader.open(self.sid, "w2d")), draft_op=draft_op)

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def run(worker, model, layers, prompt, tokens, gaps, veto=None, probe_every=0, n_draft=3, pipeline=None,
        rounds_log=None):
    w = DraftWorker(worker, model, layers, len(prompt))
    try:
        tgt = Target(prompt, tokens, gaps)
        if rounds_log and os.path.exists(rounds_log):
            os.unlink(rounds_log)
        out = (pipeline or ls_bench.run_spec_pipeline)(
            tgt, tgt, [list(prompt)], list(prompt), len(tokens), n_draft=n_draft, drafter=w.drafter(),
            want_gaps=True, veto=veto, rounds_log=rounds_log, probe_every=probe_every)
        assert out[0] == list(tokens), "replayed tokens differ from the committed stream"
        return out
    finally:
        w.close()
