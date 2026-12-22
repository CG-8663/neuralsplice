"""Synthetic multi-objective engine verification: no GPU or model weights."""
import struct

import pytest

from hccomposer.reward_swap import Measurement, select


def fp32(*values):
    return struct.pack(f">{len(values)}f", *values)


def measurements():
    reference = fp32(1.0, -0.0, 4.0)
    return reference, [
        Measurement("fast", latency_s=1.0, vram_bytes=12, output=reference),
        Measurement("small", latency_s=2.0, vram_bytes=4, output=reference),
        Measurement("dominated", latency_s=3.0, vram_bytes=16, output=reference),
        Measurement("lossy", latency_s=0.1, vram_bytes=1, output=fp32(1.0000001192092896, -0.0, 4.0)),
    ]


def test_reward_swap_uses_the_pareto_frontier_and_never_admits_ulp_drift():
    reference, engines = measurements()
    latency = select(engines, reference_output=reference, reward="latency")
    vram = select(engines, reference_output=reference, reward="vram")

    assert latency.chosen == "fast"
    assert vram.chosen == "small"
    assert latency.frontier == ("fast", "small")
    assert latency.rejected == {"lossy": "0-ULP parity", "dominated": "dominated"}


def test_latency_and_vram_limits_are_hard_gates():
    reference, engines = measurements()
    verdict = select(engines[:2], reference_output=reference, reward="latency", latency_limit_s=1.5, vram_limit_bytes=8)
    assert verdict.chosen is None
    assert verdict.rejected == {"fast": "VRAM limit", "small": "latency limit"}


def test_resource_limits_include_their_exact_boundaries():
    reference = fp32(1.0)
    verdict = select(
        [Measurement("boundary", 1.0, 8, reference)], reference_output=reference,
        reward="latency", latency_limit_s=1.0, vram_limit_bytes=8,
    )
    assert verdict.chosen == "boundary"


@pytest.mark.parametrize("latency,vram", [(0.0, 1), (float("nan"), 1), (float("inf"), 1), (1.0, -1)])
def test_invalid_metrics_cannot_win(latency, vram):
    reference = fp32(1.0)
    verdict = select([Measurement("bad", latency, vram, reference)], reference_output=reference, reward="latency")
    assert verdict.chosen is None and verdict.rejected == {"bad": "invalid metrics"}


def test_equal_objectives_do_not_hide_dominance_or_identical_frontier_entries():
    reference = fp32(1.0)
    verdict = select([
        Measurement("same-time-smaller", 1.0, 4, reference),
        Measurement("same-time-larger", 1.0, 12, reference),
        Measurement("same-memory-slower", 2.0, 4, reference),
        Measurement("identical", 1.0, 4, reference),
        Measurement("zero-vram", 3.0, 0, reference),
    ], reference_output=reference, reward="latency")
    assert verdict.frontier == ("same-time-smaller", "identical", "zero-vram")
    assert verdict.rejected == {"same-time-larger": "dominated", "same-memory-slower": "dominated"}


def test_zero_ulp_requires_nonempty_aligned_raw_fp32_and_exact_sign_bits():
    reference = fp32(1.0, -0.0)
    verdict = select(
        [Measurement("sign", 1.0, 1, fp32(1.0, 0.0)), Measurement("empty", 0.1, 0, b"")],
        reference_output=reference,
        reward="latency",
    )
    assert verdict.chosen is None
    assert verdict.rejected == {"sign": "0-ULP parity", "empty": "0-ULP parity"}
    with pytest.raises(ValueError, match="non-empty FP32"):
        select([], reference_output=b"bad", reward="latency")
