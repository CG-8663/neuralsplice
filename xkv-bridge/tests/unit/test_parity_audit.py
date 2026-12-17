"""parity_audit: literal token equality plus verified near-tie flip classification."""

from xkv import node


def run(tokens, margins=None):
    n = len(tokens)
    return {"tokens": tokens, "margins": margins if margins is not None else [1.0] * n}


def test_equal_runs_are_tokens_equal():
    out = node.parity_audit(run([1, 2, 3]), run([1, 2, 3]))
    assert out["tokens_equal"] is True
    assert out["first_difference"] is None
    assert out["tie_flip"] is False


def test_length_mismatch_is_not_tokens_equal():
    out = node.parity_audit(run([1, 2]), run([1, 2, 3]))
    assert out["tokens_equal"] is False


def test_single_flip_at_zero_margin_is_a_tie_flip():
    # The m1max-host 48K case: both engines near-indifferent, one picks the other token,
    # then the sequences resynchronize.
    remote = run([7, 8, 9, 10, 11, 12], [None, 0.2, 0.3, 0.1, 0.039, 0.4])
    local = run([7, 8, 9, 10, 99, 12], [0.04, 0.2, 0.3, 0.1, 0.0, 0.4])
    out = node.parity_audit(remote, local)
    assert out["tokens_equal"] is False
    assert out["first_difference"] == 4
    assert out["tie_flip"] is True
    assert out["min_margin"] == 0.0
    assert out["resync_at"] == 5


def test_flip_at_a_large_margin_is_a_divergence():
    remote = run([1, 2, 3], [1.0, 1.0, 1.0])
    local = run([1, 2, 4], [1.0, 1.0, 2.5])
    out = node.parity_audit(remote, local)
    assert out["first_difference"] == 2
    assert out["tie_flip"] is False
    assert out["min_margin"] == 1.0
    assert out["resync_at"] is None


def test_margin_epsilon_boundary():
    a = run([1, 5], [0.3, 0.25])
    b = run([1, 6], [0.3, 0.3])
    assert node.parity_audit(a, b)["tie_flip"] is False  # 0.25 is not < 0.25
    b["margins"][1] = 0.249
    assert node.parity_audit(a, b)["tie_flip"] is True


def test_missing_margins_never_claim_a_tie():
    a = {"tokens": [1, 2], "margins": []}
    b = {"tokens": [1, 3], "margins": []}
    out = node.parity_audit(a, b)
    assert out["first_difference"] == 1
    assert out["tie_flip"] is False
    assert out["min_margin"] is None


def test_none_margin_on_one_side_uses_the_other():
    # A remote run has no margin for the prefill node's first token.
    remote = run([9, 2], [None, 1.0])
    local = run([8, 2], [0.1, 1.0])
    out = node.parity_audit(remote, local)
    assert out["first_difference"] == 0
    assert out["tie_flip"] is True
    assert out["min_margin"] == 0.1
