"""Coda (arXiv:2612.22688) send-side mechanisms for the XKV hop.

Two pieces of the Coda design, adapted to XKV's wire:

- Evicted-only coalesced DMA. Coda decouples the algorithmic KV page size
  (what sparse attention selects) from the system-level transfer block:
  page-aligned KV segments let fragmented page-size DMAs coalesce into
  segment-sized transfers. Here: only EVICTED pages (KV already pushed to
  the host tier) ride the wire; resident pages never transfer, and runs of
  consecutive evicted pages coalesce into one segment-sized descriptor
  instead of one descriptor per page.

- LPT mixed draft-verify scheduling. Self-speculative decoding drafts with
  the target model itself, so one forward pass can draft some requests
  while verifying others. Over a draft-verify iteration of gamma+1 steps
  (identical all-draft compute per step), the requests switched to verify
  are jobs sized by their NET fetch time (KV fetch minus the extra verify
  compute), the steps are identical bins, and longest-processing-time-first
  assignment (sort descending, drop each into the least-loaded step) is the
  classic bound: it minimizes the exposed fetch time of the heaviest step
  versus round-robin, which lets one huge KV load stall a whole step.

Both pieces are pure: the wire layer turns the returned descriptors into
frames; the scheduler hands the per-step verify lists to the serving loop.
"""

from __future__ import annotations

from dataclasses import dataclass

PAGE_BYTES = 16 * 1024
SEGMENT_TOKENS = 256


@dataclass(frozen=True)
class DmaSegment:
    """One coalesced DMA: the consecutive evicted pages [first, first+n)."""

    first_page: int
    n_pages: int

    @property
    def n_bytes(self) -> int:
        return self.n_pages * PAGE_BYTES


def coalesce_evicted_dma(evicted_pages, pages_per_segment: int = 1):
    """Coalesce consecutive evicted pages into segment-sized DMA transfers.

    evicted_pages: iterable of page ids the host tier holds (EVICTED only —
    resident pages are never transferred, and a resident page between two
    evicted runs breaks the run rather than riding along).

    pages_per_segment: how many algorithmic pages one DMA carries (Coda's
    segment covers SEGMENT_TOKENS tokens; derive it from the per-token
    page geometry at the call site — e.g. PAGE_BYTES * k per page).

    Returns the DmaSegment list in ascending page order. Consecutive evicted
    pages merge; gaps from resident pages split the runs. Byte parity with
    per-page transfer is the caller's invariant: the pages concatenate in
    the same order either way.
    """
    runs: list[DmaSegment] = []
    for page in sorted(set(evicted_pages)):
        if runs and page == runs[-1].first_page + runs[-1].n_pages:
            prev = runs[-1]
            if prev.n_pages + 1 <= pages_per_segment:
                runs[-1] = DmaSegment(prev.first_page, prev.n_pages + 1)
                continue
        runs.append(DmaSegment(page, 1))
    return runs


def net_fetch_time(evicted_bytes: int, link_bytes_per_s: float,
                   verify_extra_compute_s: float = 0.0) -> float:
    """Coda's net fetch time: KV fetch traffic over the measured link
    bandwidth, minus the extra verification compute the step would spend
    anyway (that part hides behind the all-draft baseline)."""
    if link_bytes_per_s <= 0:
        raise ValueError("link_bytes_per_s must be positive")
    return evicted_bytes / link_bytes_per_s - verify_extra_compute_s


def lpt_mixed_schedule(net_fetch, gamma: int):
    """Assign each request's single verify step by longest-processing-time
    first over gamma+1 identical bins.

    net_fetch: {request: net fetch seconds} — KV fetch minus extra verify
    compute per request (see net_fetch_time). Requests are jobs; the
    gamma+1 steps are identical bins sized by the all-draft compute.

    Returns [{"step": s, "verify": [request, ...]}, ...] of length
    gamma+1, in step order. Every request verifies exactly once and drafts
    in the other gamma steps — the schedule is lossless against the
    standard draft-then-verify iteration by construction.
    """
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    steps: list[dict] = [{"step": s, "verify": [], "load": 0.0}
                         for s in range(gamma + 1)]
    for request, t in sorted(net_fetch.items(), key=lambda kv: -kv[1]):
        bin_ = min(steps, key=lambda s: s["load"])
        bin_["verify"].append(request)
        bin_["load"] += max(t, 0.0)
    return [{"step": s["step"], "verify": s["verify"]} for s in steps]


@dataclass(frozen=True)
class StepModel:
    """Coda's linear step-latency model: a fixed per-step cost plus a
    drafting request's cost linear in its sparse KV subset size and a
    verifying request's cost linear in verified tokens x context length.
    Coefficients arrive from NNLS profiling at the call site."""

    fixed_s: float
    draft_s_per_sparse_page: float
    verify_s_per_token_ctx: float

    def draft_s(self, sparse_pages: int) -> float:
        return self.fixed_s + self.draft_s_per_sparse_page * sparse_pages

    def verify_s(self, tokens: int, ctx: int) -> float:
        return self.fixed_s + self.verify_s_per_token_ctx * tokens * ctx


def request_net_fetch(evicted_bytes: int, gamma: int, ctx: int,
                      sparse_pages: int, link_bytes_per_s: float,
                      model: StepModel) -> float:
    """Net fetch for one request: its evicted KV fetch time minus the extra
    compute that verifying (gamma+1 tokens over ctx) adds over drafting its
    sparse subset. The fixed per-step cost cancels in the delta — the
    all-draft baseline spends it either way."""
    extra_verify = model.verify_s(gamma + 1, ctx) - model.draft_s(sparse_pages)
    return net_fetch_time(evicted_bytes, link_bytes_per_s, extra_verify)
