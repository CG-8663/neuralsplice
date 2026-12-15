"""llama.cpp through `xkv_llama_tool serve` (tools/xkv_llama_tool.cpp): one loaded model and context.

The tool answers PREFILL, DECODE and LOCAL requests on stdin with one JSON line
each. kv_type (f16, bf16, f32 or q8_0) is the type of the K and V cache, with flash
attention on. XKV_NGL, XKV_NCTX, XKV_THREADS and XKV_NUBATCH in the environment configure it.
The KV crosses the process boundary through a per-request Linux memfd or a private portable file.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .. import precision, wire
from . import ggml_state

PREFILL, DECODE, LOCAL = 1, 2, 3


class LlamaServe:
    def __init__(self, tool: str, model: str, kv_type: str = "f16"):
        self.model_id = Path(model).name
        try:
            self.weight_precision = precision.from_gguf(model)
        except (OSError, ValueError, struct.error, IndexError):
            self.weight_precision = None
        self._anonymous = sys.platform == "linux" and hasattr(os, "memfd_create") and Path("/proc/self/fd").is_dir()
        self._scratch = None if self._anonymous else tempfile.TemporaryDirectory(prefix="xkv-")
        self.state = "" if self._anonymous else str(Path(self._scratch.name) / "sequence.state")
        try:
            self.proc = subprocess.Popen(
                [tool, "serve", model, kv_type, kv_type, "on"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        except OSError:
            if self._scratch:
                self._scratch.cleanup()
            raise

    @contextmanager
    def _state(self):
        # A fresh inode keeps prior exported tensor views valid across requests.
        if getattr(self, "_anonymous", False):
            with os.fdopen(os.memfd_create("xkv"), "w+b") as f:
                self.state = f"/proc/{os.getpid()}/fd/{f.fileno()}"
                yield f
        else:
            try:
                with open(self.state, "w+b") as f:
                    yield f
            finally:
                Path(self.state).unlink(missing_ok=True)

    def _call(self, op: int, tokens=(), first: int = 0, n_gen: int = 0) -> dict:
        ids = np.ascontiguousarray(tokens, "<u4")
        path = self.state.encode()
        self.proc.stdin.write(struct.pack("<5I", op, first, n_gen, len(ids), len(path)) + ids.tobytes() + path)
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited with {self.proc.wait()}")
        return json.loads(line)

    def prefill(self, tokens) -> tuple[dict, mmap.mmap]:
        """The returned read-only mapping owns the lifetime of the exported state."""
        with self._state() as f:
            r = self._call(PREFILL, tokens)
            if not r["state_bytes"] or os.fstat(f.fileno()).st_size != r["state_bytes"]:
                raise ValueError("invalid exported state size")
            return r, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def remote(self, seq: wire.Sequence, n_gen: int) -> dict:
        """Load a received sequence and decode n_gen tokens, the first being the prefill node's.

        margins[i] belongs to tokens[i]; the prefill node's token has none here."""
        if seq.states:
            raise NotImplementedError("loading a hybrid model's recurrent state into llama.cpp")
        t0 = time.perf_counter()
        n = seq.desc.n_tokens
        # GGML stores one rotation for all keys and another for all values.
        rotations = {(k.hadamard, v.hadamard) for k, v in zip(seq.k, seq.v, strict=True)}
        if len(rotations) != 1:
            raise ValueError("llama.cpp requires uniform per-layer K/V rotations")
        state = ggml_state.GgmlSeqState(
            0, seq.desc.pos0 + np.arange(n, dtype=np.int32), False, *rotations.pop(), seq.k, seq.v
        )
        with self._state() as f:
            f.writelines(ggml_state.emit_parts(state))
            f.flush()
            size = f.tell()
            emit_ms = (time.perf_counter() - t0) * 1e3
            r = self._call(DECODE, first=seq.desc.next_token, n_gen=n_gen)
        detail = {"emit_ms": emit_ms, "import_ms": r["import_ms"], "state_bytes": size}
        return {**r, "margins": [None, *r["margins"]], "detail": detail}

    def local(self, tokens, n_gen: int) -> dict:
        return self._call(LOCAL, tokens, n_gen=n_gen)

    def close(self) -> None:
        try:
            self.proc.communicate()
        finally:
            if self._scratch:
                self._scratch.cleanup()
