"""Unit tests for tools/xkv_abba_diffcheck.py's audit functions (agent).

The tool is a hardware harness, not a package module; load it by path.
"""

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "xkv_abba_diffcheck.py"


@pytest.fixture(scope="module")
def abba():
    spec = importlib.util.spec_from_file_location("xkv_abba_diffcheck", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def leg(tokens, margins, tops=None):
    return {"tokens": list(tokens), "margins": list(margins),
            "tops": tops or [None] * len(tokens)}


def test_cmp_pair_equal(abba):
    r = leg([10, 11, 12], [None, 1.0, 0.5])
    l = leg([10, 11, 12], [None, 0.9, 0.6])
    out = abba.cmp_pair(r, l, 3)
    assert out["tokens_equal"] is True
    assert out["n_diff"] == 0 and out["first_difference"] is None
    assert out["resync_at"] is None and out["divergences"] == []


def test_cmp_pair_single_divergence_and_resync(abba):
    r = leg([10, 11, 12, 13], [None, 1.0, 0.04, 2.0])
    l = leg([10, 11, 99, 13], [None, 1.0, 0.0, 2.0])
    out = abba.cmp_pair(r, l, 4)
    assert out["tokens_equal"] is False
    assert out["n_diff"] == 1 and out["first_difference"] == 2
    assert out["resync_at"] == 3
    d = out["divergences"][0]
    assert d["remote_token"] == 12 and d["local_token"] == 99
    assert d["local"]["margin"] == 0.0 and d["remote"]["margin"] == 0.04


def test_cmp_pair_divergence_records_top5(abba):
    tops = [None] * 3
    tops[1] = ([7, 8], [1.0, 0.0])
    r = leg([5, 6, 7], [None, 0.0, 1.0], tops)
    l = leg([5, 8, 7], [None, 0.0, 1.0], tops)
    out = abba.cmp_pair(r, l, 3)
    d = out["divergences"][0]
    assert d["remote"]["top5_ids"] == [7, 8]
    assert d["remote"]["top5_logits"] == [1.0, 0.0]


def test_cmp_pair_never_resyncs(abba):
    r = leg([1, 2], [None, 1.0])
    l = leg([3, 4], [None, 1.0])
    out = abba.cmp_pair(r, l, 2)
    assert out["tokens_equal"] is False
    assert out["first_difference"] == 0 and out["resync_at"] is None


def test_tie_audit_flags_exact_zero_margin_only(abba):
    l = leg([1, 2, 3], [None, 0.0, 0.32])
    assert abba.tie_audit(l) == [1]


def test_tie_audit_honors_eps(abba, monkeypatch):
    monkeypatch.setattr(abba, "TIE_EPS", 0.25)
    l = leg([1, 2, 3], [None, 0.2, 0.32])
    assert abba.tie_audit(l) == [1]
