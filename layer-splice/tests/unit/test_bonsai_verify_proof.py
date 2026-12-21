"""Evidence checks for the opt-in PrismML Bonsai live parity mode."""
from types import SimpleNamespace

import pytest

from native.test_managed_live import configure_mode, parse_verify_limit, require_batched_verify, worker_argv

BATCHED = "ls-worker-prismml: PTQ1_0\nls-worker-llamacpp: verify_limit=4\n"
SCALAR = "ls-worker-prismml: PTQ1_0\nls-worker-llamacpp: verify_limit=1\n"


def test_parse_verify_limit_requires_one_consistent_report():
    assert parse_verify_limit("startup\n" + BATCHED + "ready\n") == 4
    with pytest.raises(AssertionError):
        parse_verify_limit("startup without admission")
    with pytest.raises(AssertionError):
        parse_verify_limit(BATCHED + SCALAR)


def test_honest_batched_rejected_suffix_is_proven_by_rows():
    rounds = [(3, 1, 4), (2, 2, 3), (1, 0, 2)]
    assert require_batched_verify(BATCHED, rounds) == [(3, 1, 4), (1, 0, 2)]


def test_one_batched_rejected_suffix_survives_mixed_scalar_rounds():
    rounds = [(2, 2, 3), (3, 1, 2), (2, 0, 3)]
    assert require_batched_verify(BATCHED, rounds) == [(2, 0, 3)]


def test_claimed_batch_running_scalar_only_fails_closed():
    # A scalar prefix verify stops at the correction row: rows == accepted + 1.
    rounds = [(3, 1, 2), (2, 0, 1), (2, 2, 3)]
    with pytest.raises(AssertionError):
        require_batched_verify(BATCHED, rounds)


def test_scalar_admission_fails_even_with_batch_like_rows():
    with pytest.raises(AssertionError):
        require_batched_verify(SCALAR, [(3, 1, 4)])


def test_missing_or_conflicting_admission_fails_closed():
    with pytest.raises(AssertionError):
        require_batched_verify("no verify_limit line\n", [(3, 1, 4)])
    with pytest.raises(AssertionError):
        require_batched_verify(BATCHED + SCALAR, [(3, 1, 4)])


def test_offers_and_accepts_must_both_be_positive():
    with pytest.raises(AssertionError):
        require_batched_verify(BATCHED, [(2, 0, 3)])
    with pytest.raises(AssertionError):
        require_batched_verify(BATCHED, [(0, 0, 1), (2, 2, 3)])


def test_all_accepted_rounds_do_not_prove_a_rejected_suffix():
    with pytest.raises(AssertionError):
        require_batched_verify(BATCHED, [(2, 2, 3), (3, 3, 4)])


def test_non_ternary_target_cannot_prove_bonsai():
    with pytest.raises(AssertionError):
        require_batched_verify("ls-worker-llamacpp: verify_limit=4\n", [(3, 1, 4)])


def test_impossible_round_stats_fail_closed():
    for bad in [(2, 3, 3), (2, 1, 1), (2, 1, 4), (2, 0, 0), (4, 2, 5)]:
        with pytest.raises(AssertionError):
            require_batched_verify(BATCHED, [bad, (3, 1, 4)])


def test_bonsai_mode_defaults_draft_mtp_and_selects_prismml_worker():
    args = SimpleNamespace(prismml_bonsai=True, draft_spec="", draft_model="", worker=[])
    configure_mode(args)
    assert (args.binary, args.draft_spec) == ("./ls-worker-prismml", "draft-mtp")
    explicit = SimpleNamespace(prismml_bonsai=True, draft_spec="draft-mtp", draft_model="", worker=[])
    configure_mode(explicit)
    assert explicit.draft_spec == "draft-mtp"
    explicit.worker = ["--draft-spec", "ngram-simple"]
    with pytest.raises(AssertionError):
        configure_mode(explicit)
    with pytest.raises(AssertionError):
        configure_mode(SimpleNamespace(prismml_bonsai=True, draft_spec="ngram-simple", draft_model=""))
    with pytest.raises(AssertionError):
        configure_mode(SimpleNamespace(prismml_bonsai=True, draft_spec="draft-mtp", draft_model="external.gguf"))


def test_other_modes_keep_llamacpp_worker_and_draft_spec():
    args = SimpleNamespace(prismml_bonsai=False, draft_spec="ngram-simple")
    configure_mode(args)
    assert (args.binary, args.draft_spec) == ("./ls-worker-llamacpp", "ngram-simple")


def test_prismml_bonsai_argv_carries_draft_mtp():
    args = SimpleNamespace(binary="./ls-worker-prismml", target="bonsai.gguf", n_ctx=2048,
                           n_gpu_layers=99, worker=["--draft-n-max", "4"])
    argv = worker_argv(args, "sess", "in", "out", ["--draft-spec", "draft-mtp"])
    assert argv[0] == "./ls-worker-prismml"
    assert argv.count("--draft-spec") == 1
    assert argv[argv.index("--draft-spec") + 1] == "draft-mtp"
    assert argv[-2:] == ["--draft-n-max", "4"]
