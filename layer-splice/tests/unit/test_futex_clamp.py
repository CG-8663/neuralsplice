"""mailbox.py — __ulock_wait timeout clamp (darwin-skipped on linux).

__ulock_wait(us=0) waits forever, so a *timed* wait must never map to 0.
The clamp runs on every platform via _ulock_timeout_us; the futex call
itself only fires on darwin.
"""

from layersplice import mailbox as mb


def test_none_is_wait_forever():
    assert mb._ulock_timeout_us(None) == 0


def test_sub_microsecond_clamps_up():
    # timeout_ns < 1000 used to floor to 0 = wait-forever
    assert mb._ulock_timeout_us(1) == 1
    assert mb._ulock_timeout_us(999) == 1
    assert mb._ulock_timeout_us(1000) == 1


def test_normal_timeouts_convert():
    assert mb._ulock_timeout_us(1_500) == 1
    assert mb._ulock_timeout_us(1_000_000) == 1000
    assert mb._ulock_timeout_us(2_000_000_000) == 2_000_000


def test_huge_timeout_saturates():
    assert mb._ulock_timeout_us(0xFFFFFFFF * 1000) == 0xFFFFFFFF
    assert mb._ulock_timeout_us(10**18) == 0xFFFFFFFF
