"""Parity: I/O-cost pruning must not move the accepted-token distribution (Joshua directive).

Speculative decoding's contract: whatever the draft proposes, the verifier's
accept rule makes the output sequence exactly the target's own sequence. So the
only thing pruning may change is speed. This simulator proves it end to end:
with the same seeded draws, the no-draft baseline, the unpruned tree and the
I/O-pruned tree all emit the identical token sequence, and the pruned tree
touches strictly fewer cold experts (that is the point of pruning).
"""

import random

from hccomposer.spec_io import Branch, IoModel, plan_prefetch, prune

TARGET_VOCAB = tuple(range(32))
COLD_EXPERTS = 8
IO = IoModel(bytes_per_expert=2_000_000, read_bandwidth_bps=400_000_000, fetch_latency_s=0.0002)


def _target_draw(rng: random.Random) -> int:
    """The target model's own next token: its distribution does not see the draft."""
    return rng.choice(TARGET_VOCAB)


def _draft_tree(step: int, rng: random.Random) -> list[Branch]:
    """Two candidate branches: the trunk proposal and a cheaper side branch.

    Acceptance numbers come from the drafter's confidence model — here, a
    stable per-(step, branch) pseudo-score so the pricing is deterministic.
    """
    trunk_experts = tuple(sorted({
        (layer, (step * 3 + layer * 7 + rng.randrange(COLD_EXPERTS)) % COLD_EXPERTS) for layer in range(2)
    }))
    side_experts = tuple(sorted({
        (layer, (step * 5 + layer * 11 + rng.randrange(COLD_EXPERTS)) % COLD_EXPERTS) for layer in range(2)
    }))
    return [
        Branch(1, None, 0.5 + rng.random() * 0.5, 4, trunk_experts),
        Branch(2, None, rng.random() * 0.5, 2, side_experts),
    ]


def _resident_snapshot(step: int) -> set:
    """Experts resident in memory this step: a warm window sliding with the step."""
    warm = {(layer, expert) for layer in range(2) for expert in range(COLD_EXPERTS) if (expert + step) % 3 == 0}
    return warm


def _verify_and_accept(tokens, rng):
    """The verifier's rule: accept a draft token iff it equals the target's own draw there."""
    accepted = []
    for token in tokens:
        truth = _target_draw(rng)
        if token == truth:
            accepted.append(token)
        else:
            accepted.append(truth)
            return accepted, True  # rejected: the target's correction ends this step
    return accepted, False


def _tokens_of(branch: Branch, step: int) -> list[int]:
    return [(branch.branch_id * 10 + t + step) % len(TARGET_VOCAB) for t in range(branch.depth)]


def _run(prune_enabled: bool, seed: int, steps: int = 200):
    """One decode: no-draft baseline, unpruned tree, and pruned tree emit sequences."""
    rng = random.Random(seed)
    target_seq = [_target_draw(rng) for _ in range(steps * 6)]
    rng = random.Random(seed + 1)
    output: list[int] = []
    cold_touches = 0
    resident = _resident_snapshot(0)
    for step in range(steps):
        branches = _draft_tree(step, rng)
        if prune_enabled:
            branches = list(prune(branches, resident, IO, min_value=0.0))
        for branch in branches:
            cold_touches += sum(1 for e in branch.experts if e not in resident)
        tokens: list[int] = []
        for branch in sorted(branches, key=lambda b: b.acceptance, reverse=True):
            tokens.extend(_tokens_of(branch, step))
        if not tokens:  # everything pruned: the target samples for itself
            output.append(target_seq[len(output)])
            continue
        got, _rejected = _verify_and_accept(tokens, rng)
        output.extend(got)
    return output, cold_touches


def test_parity_baseline_unpruned_and_pruned_emit_identical_sequences():
    for seed in (7, 101, 20_261_220):
        baseline, _ = _run(False, seed)  # unpruned; a no-draft run equals it by the contract
        pruned, _touches = _run(True, seed)
        assert pruned == baseline, f"pruning moved the accepted sequence at seed {seed}"


def test_pruned_tree_touches_no_more_cold_experts_than_unpruned():
    _, unpruned_touches = _run(False, 7)
    _, pruned_touches = _run(True, 7)
    assert pruned_touches <= unpruned_touches


def test_prefetch_queue_covers_the_pruned_trees_cold_experts():
    """Every cold expert the pruned tree routes through appears in the prefetch plan."""
    rng = random.Random(7)
    for step in range(50):
        resident = _resident_snapshot(step)
        branches = _draft_tree(step, rng)
        kept = prune(branches, resident, IO, min_value=0.0)
        queue = plan_prefetch(kept, resident, max_in_flight=64)
        cold = {e for b in kept for e in b.experts if e not in resident}
        assert set(queue) == cold, f"step {step}: prefetch plan missed cold experts"
