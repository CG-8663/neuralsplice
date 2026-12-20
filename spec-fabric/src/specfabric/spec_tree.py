"""I/O-aware cost-pruned speculative tree construction.

A speculative draft is not free: every proposed token is a verify row, and
the committed receipts put the marginal price of one row at about half a
plain decode step on the consumer cards NeuralSplice has managed-decode
receipts for (docs/moe-verify-cost-model.md — fitted `cost ~ 0.50 +
0.47 * rows`, max residual 8.5%; the constants are parameters here, not
law). On top of that, each candidate's committed top-k table travels the
SF1 wire and each *branch expansion* costs the proposer a conditional
query — llama.cpp `/completion` with cache_prompt, an in-process forward,
whatever the oracle charges. That query price is the I/O this module is
aware of: a branch is only worth exploring when the acceptance mass it
can add exceeds the rows its nodes will occupy plus the query spent to
find them.

The algorithm is the standard expected-acceptance tree (SpecInfer-style):
a node's value is its path probability — the probability that the target
accepts the entire prefix leading to it — and the kept set is grown
greedily, best path-mass first, while the speedup proxy

    expected_tokens(kept) / (fixed_cost + row_cost * |kept| + expand_cost * queries)

still improves. `expand` is the only engine seam: `expand(prefix) ->
top-k table` returns the drafter's committed next-token distribution
conditioned on that prefix, so the same pruner works against an HTTP
drafter, an in-process model, or a test oracle. The output is the pruned
tree plus the single best expected-accept chain for the linear SF1
DraftStep wire — tree verification (one forward over a masked tree) is
a later wire; today the pruner's job is picking which chain a chain-wire
should carry, and how deep.

Honesty notes: path probability is the product of per-position draft
probs — an independence approximation the speculative-sampling
literature uses for tree layout, not a measured acceptance model.
Nothing here is a speedup claim; there is no receipt.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from .protocol import DraftStep, ProtocolError, VocabFingerprint

# Verify-round cost fit committed in docs/moe-verify-cost-model.md
# (RTX 5060 Ti + RTX 3090 receipts, Qwen4-35B-A3B): cost_ratio ~= a + b*rows.
# Parameter, not law — GB10 is a different regime and callers may refit.
DEFAULT_FIXED_COST = 0.50
DEFAULT_ROW_COST = 0.47

# A branch query that costs nothing would let the tree sprawl to the node
# budget on every round; default prices one conditional-table fetch at a
# hundredth of a plain step so the proxy still prefers reuse over queries.
DEFAULT_EXPAND_COST = 0.01

TopKTable = tuple[tuple[int, float], ...]
"""One position's committed candidates: (token, probability) pairs."""
ExpandFn = Callable[[tuple[int, ...]], Sequence[tuple[int, float]]]


@dataclass(frozen=True)
class TreeCost:
    """Prices one speculative round in plain-step units.

    - `fixed_cost`: per-round verify overhead independent of row count.
    - `row_cost`: marginal price of one verified row (one tree node).
    - `expand_cost`: price of one conditional top-k query (draft-side I/O:
      an HTTP round trip, a forward pass, a cache lookup — whatever the
      oracle charges to branch).
    - `max_nodes`: verify-row budget for the round (the target scores at
      most this many draft positions).
    - `max_depth`: longest emitted chain (protocol depth cap).
    - `max_expansions`: bound on conditional queries spent building the
      tree — the draft-side I/O budget, independent of the row budget.
    - `branch_width`: how many candidates one expansion may add (the
      oracle's top-k is the tree's only branching material).
    """

    fixed_cost: float = DEFAULT_FIXED_COST
    row_cost: float = DEFAULT_ROW_COST
    expand_cost: float = DEFAULT_EXPAND_COST
    max_nodes: int = 8
    max_depth: int = 8
    max_expansions: int = 4
    branch_width: int = 4


@dataclass(slots=True)
class TreeNode:
    """One kept draft candidate. `path_prob` is the probability the target
    accepts the whole root->node path (independence approximation)."""

    token: int
    parent: int  # index into PrunedTree.nodes; -1 for the root
    depth: int
    path_prob: float
    children: tuple[int, ...] = ()


@dataclass(slots=True)
class PrunedTree:
    """The kept node set plus the bookkeeping a receipt needs to audit it."""

    nodes: list[TreeNode]
    expansions: int          # conditional queries actually spent
    pruned: int              # candidate nodes evaluated and not kept
    frontier_exhausted: bool  # stopped because nothing more was worth keeping
    # top-k table each expansion produced, keyed by the expanded node's
    # index — every kept node's children were drawn from tables[node_idx]
    # of its parent, so a chain's committed tables are all present.
    tables: dict[int, TopKTable] = field(default_factory=dict)

    def _path_score(self, idx: int) -> float:
        """Expected accepted tokens along the root->idx chain: the sum of
        path probs over the chain's positions (bonus excluded)."""
        score, cur = 0.0, idx
        while cur > 0:
            score += self.nodes[cur].path_prob
            cur = self.nodes[cur].parent
        return score

    def best_chain(self) -> tuple[int, ...]:
        """Node indices of the root-to-leaf chain maximizing expected
        accepted tokens — the single chain a linear draft wire carries.

        For a linear wire the verifier scores the emitted chain's prefix
        positions; expected acceptance along a chain of length L is
        sum_i P(prefix_i fully accepted) = sum of path probs. The winning
        leaf is the kept node maximizing that running sum.
        """
        if len(self.nodes) <= 1:
            return ()
        best_idx = max(range(1, len(self.nodes)), key=self._path_score)
        chain: list[int] = []
        cur = best_idx
        while cur > 0:
            chain.append(cur)
            cur = self.nodes[cur].parent
        return tuple(reversed(chain))


def _round_cost(kept: int, expansions: int, cost: TreeCost) -> float:
    """Round price in plain-step units. A round offering `kept` draft
    nodes scores kept+1 rows on the target: one per draft position plus
    the bonus row whose argmax emits the extra token — that is the
    `verify_rows` the committed fit counts."""
    return cost.fixed_cost + cost.row_cost * (kept + 1) + cost.expand_cost * expansions


def _proxy(kept_mass: float, kept: int, expansions: int, cost: TreeCost) -> float:
    """Expected emitted tokens per plain-step: the speedup proxy.

    With zero kept nodes there is no verify round at all — the baseline is
    plain decode, one token per step, ratio 1.0. The first draft row pays
    for itself almost always; depth is where the pruning bites — a chain
    extension survives only while its path-mass contribution beats the
    marginal row it occupies.
    """
    if kept == 0:
        return 1.0
    return (1.0 + kept_mass) / _round_cost(kept, expansions, cost)


def build_spec_tree(
    expand: ExpandFn,
    *,
    cost: TreeCost = TreeCost(),
) -> PrunedTree:
    """Grow the cost-pruned speculation tree.

    `expand(prefix)` returns the drafter's committed next-token table for
    the sequence ending in `prefix` — (token, probability) pairs. The root
    calls it once with an empty prefix; each expansion pays
    `cost.expand_cost`. Nodes are kept best-mass-first while the speedup
    proxy improves; the tree stops growing when the frontier is empty, a
    budget binds, or the next-best candidate cannot pay for its row.

    Deterministic: equal-mass frontier entries break ties by token id,
    so a deterministic oracle yields a byte-identical tree.
    """
    if cost.max_nodes < 1:
        raise ValueError("max_nodes must be >= 1")
    if cost.max_expansions < 0:
        raise ValueError("max_expansions must be >= 0")
    if cost.branch_width < 1:
        raise ValueError("branch_width must be >= 1")
    if not 0.0 <= cost.fixed_cost or not 0.0 < cost.row_cost:
        raise ValueError("fixed_cost >= 0 and row_cost > 0 are required")

    nodes: list[TreeNode] = [TreeNode(token=-1, parent=-1, depth=0, path_prob=1.0)]
    tables: dict[int, TopKTable] = {}
    kept_mass = 0.0
    expansions = 0
    pruned = 0

    # frontier entries: (-path_prob, token, parent_index, depth) — heap is
    # a min-heap, so negate mass; token id breaks ties deterministically.
    frontier: list[tuple[float, int, int, int]] = []

    def expand_into(parent_idx: int, prefix: tuple[int, ...]) -> None:
        nonlocal expansions
        if expansions >= cost.max_expansions:
            return
        table = tuple(
            (int(token), float(prob))
            for token, prob in list(expand(prefix))[: cost.branch_width]
        )
        expansions += 1
        tables[parent_idx] = table
        parent_prob = nodes[parent_idx].path_prob
        depth = nodes[parent_idx].depth + 1
        for token, prob in table:
            if not isinstance(prob, float) or not math.isfinite(prob) or prob <= 0:
                continue
            # (-mass, token, parent, depth); mass = p(parent) * p(token|prefix)
            heapq.heappush(frontier, (-(parent_prob * prob), token, parent_idx, depth))

    expand_into(0, ())

    frontier_exhausted = True
    while frontier:
        mass_neg, token, parent_idx, depth = heapq.heappop(frontier)
        path_prob = -mass_neg
        if depth > cost.max_depth:
            continue
        rows_now = len(nodes) - 1  # non-root nodes are the verify rows
        if rows_now >= cost.max_nodes:
            # the verify-row budget is spent; everything left is pruned
            pruned += 1 + len(frontier)
            frontier_exhausted = False
            break
        old_proxy = _proxy(kept_mass, rows_now, expansions, cost)
        new_proxy = _proxy(kept_mass + path_prob, rows_now + 1, expansions, cost)
        if new_proxy <= old_proxy:
            # this row does not pay for itself; same or worse for every
            # weaker frontier entry below it — stop, don't sprawl
            pruned += 1 + len(frontier)
            break
        node_idx = len(nodes)
        nodes.append(TreeNode(token=token, parent=parent_idx, depth=depth,
                              path_prob=path_prob))
        kept_mass += path_prob
        # widen the parent entry (children is immutable on the frozen-ish
        # node list; rebuild the parent's tuple)
        parent = nodes[parent_idx]
        nodes[parent_idx] = TreeNode(
            token=parent.token, parent=parent.parent, depth=parent.depth,
            path_prob=parent.path_prob, children=(*parent.children, node_idx))
        # expand this node only when its own subtree could still pay: if
        # the best possible child (mass <= path_prob) already fails the
        # proxy under optimistic assumptions, skip the query entirely —
        # that skip is the I/O the pruner saves.
        if expansions < cost.max_expansions and depth < cost.max_depth:
            optimistic = _proxy(
                kept_mass + path_prob, rows_now + 2, expansions + 1, cost)
            if optimistic > new_proxy:
                prefix = _prefix_tokens(nodes, node_idx)
                expand_into(node_idx, prefix)
    else:
        frontier_exhausted = True

    return PrunedTree(nodes=nodes, expansions=expansions, pruned=pruned,
                      frontier_exhausted=frontier_exhausted, tables=tables)


def _prefix_tokens(nodes: list[TreeNode], idx: int) -> tuple[int, ...]:
    chain: list[int] = []
    cur = idx
    while cur > 0:
        chain.append(nodes[cur].token)
        cur = nodes[cur].parent
    return tuple(reversed(chain))


class TreePrunedDraft:
    """A DraftEngine-shaped proposer that emits the pruned tree's best
    chain as a linear sampled DraftStep.

    `oracle(context)` returns the drafter's next-token distribution
    conditioned on that exact token sequence — the conditional-query seam
    every I/O-aware cost lives behind. A remote drafter implements it as
    a `cache_prompt`-amortized `/completion` call; an in-process drafter
    forwards one position; the tests implement it as a lookup. Raw oracle
    probs drive path-mass ranking; the *emitted* step renormalizes each
    chain table into the committed q the sampled wire contract expects.
    """

    def __init__(
        self,
        oracle: Callable[[tuple[int, ...]], Sequence[tuple[int, float]]],
        *,
        vocab: VocabFingerprint,
        name: str = "tree-pruned-draft",
        cost: TreeCost = TreeCost(),
    ) -> None:
        self.vocab = vocab
        self.name = name
        self._oracle = oracle
        self._cost = cost

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        ctx = tuple(int(t) for t in context)
        cost = replace(self._cost, max_depth=min(depth, self._cost.max_depth))
        tree = build_spec_tree(lambda prefix: self._oracle(ctx + prefix), cost=cost)
        chain = tree.best_chain()
        if not chain:
            raise ProtocolError("spec tree produced no draft tokens")
        tokens: list[int] = []
        selected: list[float] = []
        tables: list[tuple[tuple[int, float], ...]] = []
        for idx in chain:
            node = tree.nodes[idx]
            raw = dict(tree.tables[node.parent])
            norm = math.fsum(raw.values())
            if norm <= 0.0:
                raise ProtocolError("oracle table has no probability mass")
            committed = {t: p / norm for t, p in raw.items()}
            if node.token not in committed:
                raise ProtocolError("kept node missing from its parent table")
            tokens.append(node.token)
            selected.append(math.log(committed[node.token]))
            tables.append(tuple(sorted(
                ((t, math.log(p)) for t, p in committed.items()),
                key=lambda kv: (-kv[1], kv[0]))))
        return DraftStep(
            step_id=step_id,
            vocab=self.vocab,
            tokens=tuple(tokens),
            selected_logprobs=tuple(selected),
            topk=tuple(tables),
            engine=self.name,
        )
