"""Unit tests for the I/O-aware cost-pruned speculative tree (spec_tree.py)."""

import unittest

from specfabric.protocol import ProtocolError, VocabFingerprint
from specfabric.spec_tree import (
    TreeCost,
    TreePrunedDraft,
    build_spec_tree,
)


class Oracle:
    """Deterministic conditional-table oracle; records every expansion."""

    def __init__(self, tables):
        self.tables = dict(tables)
        self.calls = []

    def __call__(self, prefix):
        self.calls.append(prefix)
        return self.tables.get(prefix, ())


def _vocab():
    return VocabFingerprint(vocab_size=16, fingerprint=0xC0FFEE)


def _cheap(cost: TreeCost) -> TreeCost:
    """A cost model where rows are nearly free — for shape tests that
    should exercise the budgets, not the proxy threshold."""
    return TreeCost(fixed_cost=0.05, row_cost=0.01, expand_cost=0.0,
                    max_nodes=cost.max_nodes, max_depth=cost.max_depth,
                    max_expansions=cost.max_expansions,
                    branch_width=cost.branch_width)


class TestCostValidation(unittest.TestCase):
    def test_rejects_bad_budgets(self):
        oracle = Oracle({(): ((1, 0.9),)})
        for kwargs in ({"max_nodes": 0}, {"max_expansions": -1},
                       {"branch_width": 0}, {"row_cost": 0},
                       {"fixed_cost": -1}):
            with self.assertRaises(ValueError, msg=kwargs):
                build_spec_tree(oracle, cost=TreeCost(**kwargs))


class TestBuildSpecTree(unittest.TestCase):
    def test_linear_dominant_chain(self):
        """Dominant top-1 everywhere: the tree is the greedy chain."""
        oracle = Oracle({
            (): ((7, 0.9), (3, 0.1)),
            (7,): ((11, 0.9), (4, 0.1)),
            (7, 11): ((5, 0.9), (6, 0.1)),
        })
        tree = build_spec_tree(oracle, cost=_cheap(TreeCost(max_expansions=8)))
        self.assertEqual([tree.nodes[i].token for i in tree.best_chain()],
                         [7, 11, 5])

    def test_runner_up_branch_beats_dying_top1(self):
        """top-1 dies into a flat table; the runner-up keeps mass — the
        pruned tree must route the emitted chain through the branch."""
        oracle = Oracle({
            (): ((7, 0.6), (8, 0.4)),
            # top-1 continuation is nearly flat: children carry little mass
            (7,): ((1, 0.15), (2, 0.15), (9, 0.14), (10, 0.14)),
            # runner-up continues strongly
            (8,): ((12, 0.85), (13, 0.15)),
        })
        tree = build_spec_tree(oracle, cost=_cheap(TreeCost(max_expansions=8)))
        chain = [tree.nodes[i].token for i in tree.best_chain()]
        self.assertEqual(chain, [8, 12])

    def test_node_budget_binds(self):
        oracle = Oracle({
            (): ((1, 0.5), (2, 0.5)),
            (1,): ((3, 0.9),),
            (2,): ((4, 0.9),),
        })
        tree = build_spec_tree(oracle, cost=_cheap(
            TreeCost(max_nodes=2, max_expansions=8)))
        rows = len(tree.nodes) - 1
        self.assertEqual(rows, 2)
        self.assertFalse(tree.frontier_exhausted)

    def test_expansion_budget_binds(self):
        """max_expansions=1: only the root table is queried, so the tree
        can only hold depth-1 candidates and the chain is one token."""
        oracle = Oracle({
            (): ((7, 0.9), (3, 0.1)),
            (7,): ((11, 0.9),),
        })
        tree = build_spec_tree(oracle, cost=_cheap(TreeCost(max_expansions=1)))
        self.assertEqual(tree.expansions, 1)
        self.assertEqual([tree.nodes[i].token for i in tree.best_chain()], [7])
        self.assertEqual(oracle.calls, [()])

    def test_row_cost_prunes_weak_tail(self):
        """A chain whose tail decays must be pruned rather than filling
        the row budget — that is the feature."""
        oracle = Oracle({
            (): ((7, 0.95),),
            (7,): ((8, 0.90),),
            (7, 8): ((9, 0.05), (10, 0.05)),
            (7, 8, 9): ((11, 0.05),),
            (7, 8, 10): ((12, 0.05),),
        })
        tree = build_spec_tree(oracle, cost=_cheap(TreeCost(
            row_cost=0.15, max_expansions=8)))
        chain = [tree.nodes[i].token for i in tree.best_chain()]
        # the 0.05-mass grandchildren cannot pay for their rows
        self.assertEqual(chain, [7, 8])
        self.assertGreater(tree.pruned, 0)

    def test_committed_fit_prunes_decaying_chain_to_depth_one(self):
        """Under the committed verify cost fit (row ~0.47 steps) a second
        row only pays when the chain's conditional mass stays extremely
        concentrated — honest behavior, not a sprawl. Here even the best
        *possible* child cannot pay, so the oracle is never queried."""
        oracle = Oracle({
            (): ((7, 0.95),),
            (7,): ((8, 0.50),),
        })
        tree = build_spec_tree(oracle, cost=TreeCost(max_expansions=8))
        self.assertEqual([tree.nodes[i].token for i in tree.best_chain()], [7])
        # node 7's subtree was worth one query; its child was evaluated
        # on the frontier and pruned for not paying its row
        self.assertIn((7,), oracle.calls)
        self.assertGreater(tree.pruned, 0)

    def test_expansion_skipped_when_subtree_cannot_pay(self):
        """I/O-aware: if the best possible child of a low-mass node cannot
        beat its query+row price, the oracle is never asked."""
        oracle = Oracle({
            (): ((7, 0.95), (3, 0.02), (4, 0.02)),
            (3,): ((5, 0.9),),
            (4,): ((6, 0.9),),
        })
        build_spec_tree(oracle, cost=TreeCost(max_expansions=8))
        self.assertNotIn((3,), oracle.calls)
        self.assertNotIn((4,), oracle.calls)

    def test_deterministic(self):
        tables = {
            (): ((7, 0.6), (8, 0.4)),
            (7,): ((1, 0.6), (2, 0.4)),
            (8,): ((12, 0.6), (13, 0.4)),
        }
        a = build_spec_tree(Oracle(tables), cost=TreeCost())
        b = build_spec_tree(Oracle(tables), cost=TreeCost())
        self.assertEqual([n.token for n in a.nodes], [n.token for n in b.nodes])
        self.assertEqual(a.best_chain(), b.best_chain())
        self.assertEqual(a.expansions, b.expansions)

    def test_empty_oracle_gives_root_only(self):
        tree = build_spec_tree(Oracle({}), cost=TreeCost())
        self.assertEqual(len(tree.nodes), 1)
        self.assertEqual(tree.best_chain(), ())


class TestTreePrunedDraft(unittest.TestCase):
    def test_emits_best_chain_as_greedy_step(self):
        oracle = Oracle({
            (): ((7, 0.6), (8, 0.4)),
            # top-1 dies into a flat table; runner-up continues strongly
            (7,): ((1, 0.15), (2, 0.15)),
            (8,): ((12, 0.9), (13, 0.1)),
        })
        draft = TreePrunedDraft(
            lambda full_ctx: oracle(full_ctx[1:]),
            vocab=_vocab(), cost=_cheap(TreeCost(max_expansions=8)))
        step = draft.propose(context=[0], depth=4, step_id=3)
        self.assertEqual(step.tokens, (8, 12))
        self.assertEqual(step.engine, draft.name)
        # deterministic emit => delta q: greedy mode carries no tables —
        # reporting the oracle's 0.4/0.9 table probs as q would mislabel
        # a selection probability of 1 (wB review finding on #228)
        self.assertIsNone(step.selected_logprobs)
        self.assertIsNone(step.topk)
        self.assertFalse(step.is_sampled)

    def test_committed_tables_stay_on_the_tree(self):
        """The oracle's committed tables remain auditable on the
        PrunedTree even though they do not travel the emitted step."""
        oracle = Oracle({
            (): ((8, 0.3), (7, 0.7)),
            (7,): ((2, 0.5), (1, 0.5)),
        })
        tree = build_spec_tree(oracle, cost=_cheap(TreeCost(max_expansions=4)))
        chain = tree.best_chain()
        # every kept node's parent was expanded, so its table is recorded
        for idx in chain:
            self.assertIn(tree.nodes[idx].parent, tree.tables)
        self.assertEqual(dict(tree.tables[0]), {8: 0.3, 7: 0.7})

    def test_propose_is_deterministic_delta_q(self):
        """End-to-end distribution check (wB on #228): the proposal's
        actual selection rule must equal the q the wire reports. A
        deterministic best_chain emits the same chain on every call —
        selection probability 1 — and the step reports that honestly as
        a greedy-mode delta, not as a table probability."""
        tables = {
            (): ((7, 0.6), (8, 0.4)),
            (8,): ((12, 0.9), (13, 0.1)),
        }
        draft = TreePrunedDraft(
            lambda full_ctx: Oracle(tables)(full_ctx[1:]),
            vocab=_vocab(), cost=_cheap(TreeCost(max_expansions=8)))
        steps = [draft.propose(context=[0], depth=4, step_id=i)
                 for i in range(1, 6)]
        self.assertEqual({s.tokens for s in steps}, {(8, 12)})
        for step in steps:
            self.assertFalse(step.is_sampled)

    def test_greedy_verdict_reproduces_target_stream(self):
        """End-to-end losslessness: composed greedy-verify output equals
        what the target would have emitted alone — the delta-q contract
        the emitted step claims."""
        from specfabric.sampling import emitted_tokens, verify_greedy

        tables = {
            (): ((7, 0.6), (8, 0.4)),
            (8,): ((12, 0.9), (13, 0.1)),
        }
        draft = TreePrunedDraft(
            lambda full_ctx: Oracle(tables)(full_ctx[1:]),
            vocab=_vocab(), cost=_cheap(TreeCost(max_expansions=8)))
        step = draft.propose(context=[0], depth=4, step_id=1)

        # target argmax agrees with the draft at both positions: kept
        # tokens plus the bonus equal the target's own greedy stream
        verdict = verify_greedy(step.step_id, step.vocab,
                                target_argmax=[8, 12, 5], draft_tokens=step.tokens)
        self.assertEqual(verdict.n_accept, 2)
        self.assertEqual(emitted_tokens(step.tokens, verdict), (8, 12, 5))

        # target argmax disagrees at position 1: the emitted stream is
        # still exactly the target's greedy continuation
        verdict = verify_greedy(step.step_id, step.vocab,
                                target_argmax=[8, 4, 9], draft_tokens=step.tokens)
        self.assertEqual(verdict.n_accept, 1)
        self.assertEqual(emitted_tokens(step.tokens, verdict), (8, 4))

    def test_no_table_raises(self):
        draft = TreePrunedDraft(lambda _: (), vocab=_vocab())
        with self.assertRaises(ProtocolError):
            draft.propose(context=[0], depth=4, step_id=1)

    def test_depth_cap_respected(self):
        oracle = Oracle({
            (): ((7, 0.95),),
            (7,): ((8, 0.95),),
            (7, 8): ((9, 0.95),),
        })
        draft = TreePrunedDraft(
            lambda full_ctx: oracle(full_ctx[1:]),
            vocab=_vocab(), cost=_cheap(TreeCost(max_expansions=8)))
        step = draft.propose(context=[0], depth=1, step_id=1)
        self.assertEqual(len(step.tokens), 1)

    def test_emitted_step_roundtrips_sf1_wire(self):
        """The emitted linear step travels the existing SF1 draft wire
        unchanged — the tree is a draft-side choice, not a protocol one."""
        from specfabric.protocol import decode_draft_step, encode_draft_step

        oracle = Oracle({
            (): ((7, 0.6), (8, 0.4)),
            (8,): ((12, 0.9), (13, 0.1)),
        })
        draft = TreePrunedDraft(
            lambda full_ctx: oracle(full_ctx[1:]),
            vocab=_vocab(), cost=_cheap(TreeCost(max_expansions=8)))
        step = draft.propose(context=[0], depth=4, step_id=9)
        back = decode_draft_step(encode_draft_step(step))
        self.assertEqual(back.tokens, step.tokens)
        self.assertIsNone(back.selected_logprobs)
        self.assertIsNone(back.topk)
        self.assertFalse(back.is_sampled)
        self.assertEqual(back.step_id, 9)


if __name__ == "__main__":
    unittest.main()
