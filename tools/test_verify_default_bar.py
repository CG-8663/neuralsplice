import json

import verify_default_bar as bar

HELDOUT = [json.loads(p.read_text()) for p in (bar.RECEIPT / "heldout-reference.json", bar.RECEIPT / "heldout-rows.json")]
VER_5060 = {2: 13.6, 3: 17.0, 4: 21.5}
COST_5060 = {"mono": 9.2, "ver": VER_5060, "switch": 3.5, "ring_tax": 0.008}


def test_5060_costs_reproduce_the_receipt_and_miss_only_the_prompt_floor():
    pooled, per = bar.replay(*HELDOUT, **COST_5060)
    # gate_sim.py's own "noclamp n=5" line on these streams: pooled 1.073, worst 0.966.
    assert round(pooled, 3) == 1.073
    assert round(min(per.values()), 3) == 0.966
    assert bar.verdict(pooled, per) == [f"hreason-2 {per['hreason-2']:.3f} < 0.97"]


def test_half_the_verify_overhead_passes_the_bar():
    cheap = {**COST_5060, "ver": {w: 9.2 + 0.5 * (ms - 9.2) for w, ms in VER_5060.items()}}
    pooled, per = bar.replay(*HELDOUT, **cheap)
    assert pooled >= 1.05 and min(per.values()) >= 0.97
    assert bar.verdict(pooled, per) == []


def test_verdict_bounds_are_inclusive():
    assert bar.verdict(1.05, {"a": 0.97}) == []
    assert bar.verdict(1.049, {"a": 0.97}) == ["pooled 1.049 < 1.05"]
    assert bar.verdict(1.2, {"a": 0.969, "b": 1.3}) == ["a 0.969 < 0.97"]


def test_exit_status_follows_the_held_out_verdict(capsys):
    assert bar.main([]) == 1
    assert bar.main(["--ver", "11.4,13.1,15.35"]) == 0
    assert "held-out bar: PASS" in capsys.readouterr().out
