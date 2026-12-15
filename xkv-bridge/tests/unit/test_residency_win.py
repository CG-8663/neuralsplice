"""residency_win: a tail that is not a strict subsequence is skipped, not priced."""

import sys
from pathlib import Path

TOOLS = Path(__file__).parents[2] / "tools"
sys.path.insert(0, str(TOOLS))  # cost_table lives beside the tool, not in a package

import residency_win  # noqa: E402


def test_tail_rows_price_only_strict_subsequences(capsys):
    all_rows = residency_win.rows()
    assert all(0 < r["tail_tokens"] < r["n_tokens"] for r in all_rows)
    assert all(0 < r["hit_bytes"] < r["full_bytes"] for r in all_rows)

    # --tail 16384: the 4096-token rows have no resident prefix, so they are
    # skipped instead of priced on a negative tail_offset_tokens (which would
    # inflate hit_bytes past the full stream and lie in the receipt).
    big = residency_win.rows(tail=16384)
    assert capsys.readouterr().err  # the skip is announced, not silent
    assert {r["n_tokens"] for r in big} == {n for n in {r["n_tokens"] for r in all_rows} if n > 16384}
    assert all(r["hit_bytes"] < r["full_bytes"] for r in big)
