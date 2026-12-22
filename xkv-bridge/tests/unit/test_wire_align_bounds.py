"""Lock wire.py payload truncation to the XkvAlign Lean claims.

q8_0 uses ``n // 32 * 34``. A misaligned row is not a full block. The Lean
oracle states the same inequality; this test fails if the Python encoder
stops truncating or starts rounding up without an explicit contract change.
"""

from xkv.tensor import Q8_0
from xkv.wire import TensorFormat, payload_bytes


def test_q8_aligned_row_is_one_block_and_misaligned_row_drops_it():
    fmt = TensorFormat(Q8_0)
    assert payload_bytes(fmt, 1, 1, 32) == 34
    dropped = payload_bytes(fmt, 1, 1, 31)
    full = ((31 + 31) // 32) * 34
    assert dropped + 34 == full
    assert dropped < full
