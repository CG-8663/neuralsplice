"""smoke backend — a deterministic pure-Python toy transformer.

No torch, no numpy: it exists so the worker protocol (frame plumbing,
parts attn|mlp, hop cursor, EOS, argmax emission) is exercisable end-to-end
on any host before a GPU engine backend lands. Weights come from a seeded
xorshift so stage-split and single-stage runs agree bit-for-bit — the
same parity argument the real backends make with real kernels.

Model shape (override via --model JSON): n_layer=8, n_embd=8, n_vocab=32.

    embed   h[s] = E[ids[s]]
    attn_i  h += W_a[i] @ rmsnorm(h)            (own KV is vacuous here)
    mlp_i   h += W_m2[i] @ tanh(W_m1[i] @ rmsnorm2(h))
    head    logits = W_h @ rmsnorm(h_last); argmax
"""

from __future__ import annotations

import json
import math
import struct

_DEFAULTS = {"n_layer": 8, "n_embd": 8, "n_vocab": 32, "seed": 0x9E3779B9}


def _rng(seed: int):
    s = seed & 0xFFFFFFFF or 1
    while True:
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        yield s


def _mat(seed: int, rows: int, cols: int):
    g = _rng(seed)
    return [[((next(g) % 2000) - 1000) / 2048.0 for _ in range(cols)]
            for _ in range(rows)]


def _matvec(w, v):
    return [sum(wi * vi for wi, vi in zip(row, v)) for row in w]


def _rmsnorm(v):
    ms = sum(x * x for x in v) / len(v)
    inv = 1.0 / math.sqrt(ms + 1e-5)
    return [x * inv for x in v]


class Stage:
    def __init__(self, cfg: dict, lo: int, hi: int, parts: str):
        self.cfg = cfg
        self.n_layer = cfg["n_layer"]
        self.n_embd = cfg["n_embd"]
        self.n_vocab = cfg["n_vocab"]
        self.h_dtype_name = "fp32"
        self.parts = parts
        self.lo, self.hi = lo, hi
        seed = cfg["seed"]
        # weights are indexed by ABSOLUTE layer id: split stages compute the
        # same numbers a single stage would.
        self.w_attn = [_mat(seed ^ (0xA17 + l), self.n_embd, self.n_embd)
                       for l in range(self.n_layer)]
        self.w_m1 = [_mat(seed ^ (0xB13 + l), self.n_embd, self.n_embd)
                     for l in range(self.n_layer)]
        self.w_m2 = [_mat(seed ^ (0xC29 + l), self.n_embd, self.n_embd)
                     for l in range(self.n_layer)]
        self.emb = _mat(seed ^ 0xE0B, self.n_vocab, self.n_embd)
        self.head = _mat(seed ^ 0x1EAD, self.n_vocab, self.n_embd)
        # virtual pos mirrors ls_worker_generic's pos: COMMIT trim is
        # validated against it even though smoke owns no KV buffers.
        self.pos = 0

    # --- protocol -------------------------------------------------------

    def decode_hidden(self, buf: bytes, shape):
        s, d = int(shape[1]), int(shape[2])
        p = int(shape[0]) or 1
        vals = struct.unpack_from("<%df" % (p * s * d), buf)
        planes = [[list(vals[(pi * s + i) * d:(pi * s + i + 1) * d])
                   for i in range(s)] for pi in range(p)]
        # Canonical wire fold (wire_layout contract): [1,S,D] materialized,
        # [2,S,D] = p0+p1 (value + carried residual), [3,S,D] = p0.
        if p == 2:
            planes[0] = [[a + b for a, b in zip(r0, r1)]
                         for r0, r1 in zip(planes[0], planes[1])]
        elif p == 3:
            pass  # plane0 is the written residual
        elif p != 1:
            raise ValueError(
                f"smoke: hidden record has {p} planes; canonical wire "
                "layout is [1,S,D], [2,S,D], or [3,S,D]")
        return planes[0]

    def encode_hidden(self, h) -> bytes:
        flat = [x for row in h for x in row]
        return struct.pack("<%df" % len(flat), *flat)

    def embed_tokens(self, ids):
        return [[self.emb[t][d] for d in range(self.n_embd)] for t in ids]

    def _attn(self, h, layer_abs):
        w = self.w_attn[layer_abs]
        return [[x + d for x, d in zip(row, _matvec(w, _rmsnorm(row)))]
                for row in h]

    def _mlp(self, h, layer_abs):
        w1, w2 = self.w_m1[layer_abs], self.w_m2[layer_abs]
        out = []
        for row in h:
            u = [math.tanh(x) for x in _matvec(w1, _rmsnorm(row))]
            out.append([x + d for x, d in zip(row, _matvec(w2, u))])
        return out

    def kv_reset(self):
        self.pos = 0

    def kv_trim(self, n):
        if n > self.pos:
            raise RuntimeError("commit trim underflow")
        self.pos -= n

    def forward(self, h):
        self.pos += len(h)
        for l in range(self.lo, self.hi):
            if self.parts in ("all", "attn"):
                h = self._attn(h, l)
            if self.parts in ("all", "mlp"):
                h = self._mlp(h, l)
        return h

    def step_component(self, h, hop_i):
        if hop_i == 0:
            self.pos += len(h)
        l = self.lo + hop_i
        if self.parts == "attn":
            return self._attn(h, l)
        if self.parts == "mlp":
            return self._mlp(h, l)
        return self.forward(h)

    def argmax_last(self, h):
        logits = _matvec(self.head, _rmsnorm(h[-1]))
        best = max(range(len(logits)), key=lambda i: logits[i])
        f16 = struct.pack("<" + "e" * len(logits), *logits)
        return best, f16

    def kv_export_records(self):
        # smoke owns no KV; the stream still must emit 2*n_owned u16 records
        n = self.hi - self.lo
        for _ in range(2 * n):
            yield b"\x00" * (self.n_embd * 2), (1, self.n_embd)

    def kv_import(self, records):
        return 0


def load(model_path, lo, hi, parts, **kw):
    cfg = dict(_DEFAULTS)
    if model_path not in ("smoke", "smoke:tiny"):
        with open(model_path) as f:
            cfg.update(json.load(f))
    assert 0 <= lo < hi <= cfg["n_layer"]
    return Stage(cfg, lo, hi, parts)
