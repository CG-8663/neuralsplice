"""Width-certified shared-page reads over a vLLM paged KV layer.

vllm_paged.gather/scatter give per-sequence layout correctness; this module
adds the dispatch half of astra mechanism #5. Given a shared_page span plan
it walks spans in token order, fetches each certified block once, and serves
identical rows to every reader in the block's group — where a private
implementation scans the same pages once per query.

The math is unchanged on purpose: rows arrive per query in the query's own
token order and any consumer (attention included) sees the same tile order,
scale, mask and rounding as the per-query reference. Only the fetch pattern
differs, so per-query outputs are bitwise equal to private scans and the
only variable under test is memory traffic. Cache hits already satisfying
the reads kill the case — that verdict lives in shared_page.account, not in
row delivery.
"""

from __future__ import annotations

import numpy as np

from .. import rope, shared_page
from ..tensor import F8E4M3, EncodedTensor
from . import vllm_paged


class SharedReader:
    """Fetches paged blocks on demand and counts physical fetches.

    `fetches[b]` is how many times block b crossed the fetch boundary; a
    certified shared block appears in the schedule once per span, so a
    correct dispatch fetches it once for the whole reader group.
    """

    def __init__(self, kv_layer: np.ndarray):
        self.layer = kv_layer
        self.fetches: dict[int, int] = {}

    def fetch(self, block: int) -> np.ndarray:
        self.fetches[block] = self.fetches.get(block, 0) + 1
        return self.layer[block]

    @property
    def total_fetches(self) -> int:
        return sum(self.fetches.values())


def shared_gather(kv_layer: np.ndarray,
                  spans: list[shared_page.Span],
                  block_tables, lengths,
                  encoding: str,
                  k_scale=1.0, v_scale=1.0,
                  reader: SharedReader | None = None):
    """Per-query (K, V) from a shared-page dispatch.

    Returns one (k, v) pair of [H, n, D] EncodedTensors per query, built
    span-major so each certified block is fetched once. Bitwise identical
    to running vllm_paged.gather per query over the same layer.
    """
    if reader is None:
        reader = SharedReader(kv_layer)
    _, h, block_size, two_d = kv_layer.shape
    if kv_layer.dtype != vllm_paged._DTYPES[encoding]:
        raise TypeError(f"{encoding} cache must be "
                        f"{np.dtype(vllm_paged._DTYPES[encoding])}, got {kv_layer.dtype}")
    d = two_d // 2
    shared_page.column_counts(block_tables, block_size, lengths)  # same table checks
    # Preallocate per-query outputs and write rows in place: a view list +
    # concatenate re-reads every byte a second time, which makes the shared
    # path slower than the private scans it is meant to beat.
    # Contiguous per-query outputs: writing alternating far-apart buffers
    # per block defeats write-combining; one arena keeps each query's rows
    # page-local while span-major fetch order is preserved.
    arena = np.empty((len(lengths), h, max(lengths), two_d), dtype=kv_layer.dtype)
    outs = [arena[q, :, :n, :] for q, n in enumerate(lengths)]
    for span in spans:
        for group in span.groups:
            for j, block in enumerate(group.blocks):
                data = reader.fetch(block)
                c = span.c0 + j
                for q in group.readers:
                    n_rows = min(block_size, lengths[q] - c * block_size)
                    outs[q][:, c * block_size:c * block_size + n_rows, :] = data[:, :n_rows, :]
    out = []
    for q, n in enumerate(lengths):
        rows = outs[q]  # [H, S, 2D], token order
        pair = []
        for part, scale in ((rows[..., :d], k_scale), (rows[..., d:], v_scale)):
            data = {"x": np.ascontiguousarray(part)}
            if encoding == F8E4M3:
                data["scale"] = vllm_paged._scales(scale, h)
            pair.append(EncodedTensor(encoding, (h, n, d), rope.HF, 0, data))
        out.append((pair[0], pair[1]))
    return out


def _decode_block(rows: np.ndarray, encoding: str, k_scale, v_scale):
    """One block's [H, BS, 2D] rows as decoded float32 K and V [H, BS, D]."""
    h, bs, two_d = rows.shape
    d = two_d // 2
    k_data = {"x": np.ascontiguousarray(rows[..., :d])}
    v_data = {"x": np.ascontiguousarray(rows[..., d:])}
    if encoding == F8E4M3:
        k_data["scale"] = vllm_paged._scales(k_scale, h)
        v_data["scale"] = vllm_paged._scales(v_scale, h)
    k = EncodedTensor(encoding, (h, bs, d), rope.HF, 0, k_data)
    v = EncodedTensor(encoding, (h, bs, d), rope.HF, 0, v_data)
    return k.decode(), v.decode()


def _tile_update(state, q: np.ndarray, k_tile: np.ndarray, v_tile: np.ndarray,
                 n_rows: int, scale: float) -> None:
    """One online-softmax step over a KV tile, in place.

    state = [m, l, O]: running max [H, M, 1], unnormalized weight sum
    [H, M, 1], unnormalized output accumulator [H, M, D]. This is the exact
    LSE merge applied incrementally: identical tiles in identical order give
    bitwise-identical accumulators, so a shared tile consumed by B readers
    keeps each reader bitwise-equal to its own serial pass.
    """
    m, l, o = state
    s = np.einsum("hmd,hsd->hms", q, k_tile[:, :n_rows]) * scale
    m_new = np.maximum(m, s.max(axis=-1, keepdims=True))
    alpha = np.exp(m - m_new)
    p = np.exp(s - m_new)
    o *= alpha
    o += np.einsum("hms,hsd->hmd", p, v_tile[:, :n_rows])
    l *= alpha
    l += p.sum(axis=-1, keepdims=True)
    m[:] = m_new


def fused_attention(kv_layer: np.ndarray,
                    spans: list[shared_page.Span],
                    block_tables, lengths,
                    queries: np.ndarray,
                    encoding: str,
                    k_scale=1.0, v_scale=1.0,
                    reader: SharedReader | None = None):
    """Fused shared-page attention: Hydragen/RelayAttention decomposition.

    Queries [B, H, M, D] float32; returns [B, H, M, D] float32 attention
    output. The KV tile is pinned at one paged block for every query and
    every width, so each reader accumulates the identical rescaling
    sequence a B=1 serial pass would — the bit-parity guard from the
    arXiv brief. A certified block is fetched once and its tile updates all
    readers in its group (the shared-prefix GEMM); private tail blocks
    update the same per-reader state (the suffix pass). The final O/l is
    the exact merge — no pruning, no approximation.

    Per-reader score work stays per-query on purpose: the mechanism shares
    DRAM reads, and batching the score GEMM is a kernel detail that must
    not change per-query rounding.
    """
    if reader is None:
        reader = SharedReader(kv_layer)
    _, _, block_size, two_d = kv_layer.shape
    if kv_layer.dtype != vllm_paged._DTYPES[encoding]:
        raise TypeError(f"{encoding} cache must be "
                        f"{np.dtype(vllm_paged._DTYPES[encoding])}, got {kv_layer.dtype}")
    shared_page.column_counts(block_tables, block_size, lengths)
    q32 = np.ascontiguousarray(queries, dtype=np.float32)
    if q32.ndim != 4 or q32.shape[0] != len(block_tables):
        raise ValueError(f"queries must be [B, H, M, D] for {len(block_tables)} "
                         f"readers, got {q32.shape}")
    h, m_q, d = q32.shape[1:]
    scale = np.float32(1.0) / np.sqrt(np.float32(d))
    states = [[np.full((h, m_q, 1), -np.inf, np.float32),
               np.zeros((h, m_q, 1), np.float32),
               np.zeros((h, m_q, d), np.float32)]
              for _ in block_tables]
    for span in spans:
        seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for group in span.groups:
            for j, block in enumerate(group.blocks):
                if block not in seen:
                    seen[block] = _decode_block(reader.fetch(block),
                                                encoding, k_scale, v_scale)
                k_t, v_t = seen[block]
                c = span.c0 + j
                for q in group.readers:
                    n_rows = min(block_size, lengths[q] - c * block_size)
                    _tile_update(states[q], q32[q], k_t, v_t, n_rows, scale)
    return np.stack([st[2] / st[1] for st in states])


def batch_gather(kv_layer: np.ndarray, block_tables, lengths,
                 encoding: str, k_scale=1.0, v_scale=1.0,
                 reader: SharedReader | None = None):
    """The live multi-query gather over a paged layer.

    Plans the certified-width spans once and dispatches through
    `shared_gather` wherever the tables prove read sharing (a span group of
    width >= 2); a batch with no certified sharing runs the per-query
    `vllm_paged.gather` path instead, so it pays only for the plan. Returns
    one (k, v) pair per query — bitwise identical to W private gathers in
    either arm.
    """
    spans = shared_page.plan_spans(block_tables, kv_layer.shape[2], lengths)
    if any(s.width >= 2 for s in spans):
        return shared_gather(kv_layer, spans, block_tables, lengths,
                             encoding, k_scale, v_scale, reader=reader)
    return [vllm_paged.gather(kv_layer, block_tables[q], lengths[q],
                              encoding, k_scale, v_scale)
            for q in range(len(block_tables))]


def attention_rows(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Reference softmax attention over whole rows, float32 throughout.

    q [H, M, D], k and v [H, S, D] (decoded); returns [H, M, D]. Both arms
    of the row-equivalence gate run this exact function over their gathered
    rows, so identical inputs give bitwise-identical outputs.
    """
    scores = np.einsum("hmd,hsd->hms", q.astype(np.float32),
                       k.astype(np.float32)) / np.sqrt(q.shape[-1], dtype=np.float32)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("hms,hsd->hmd", weights, v.astype(np.float32))
