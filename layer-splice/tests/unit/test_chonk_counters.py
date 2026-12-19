"""The live parity gate must not mistake a silent cache fallback for a successful GPU run."""
import json

import pytest

from native.test_managed_live import chonk_stats


def record(**changes):
    counts = dict(hits=20, lookups=30, gpu_misses=10, cpu_misses=0, h2d_bytes=40960,
                  prefetch_issued=8, prefetch_bytes=32768)
    counts.update(changes)
    return "MOE_CACHE_STATS " + json.dumps(counts) + "\n"


def test_distinguish_serial_control_and_prefetch():
    serial = record(prefetch_issued=0, prefetch_bytes=0)
    assert chonk_stats(serial, False)["gpu_misses"] == 10
    assert chonk_stats(record(), True)["prefetch_bytes"] == 32768
    with pytest.raises(AssertionError):
        chonk_stats(record(), False)
    with pytest.raises(AssertionError):
        chonk_stats(serial, True)


@pytest.mark.parametrize("log", ["", record() * 2, record(hits=0, lookups=10), record(cpu_misses=1),
                                  record(lookups=31), record(prefetch_issued=11), record(prefetch_bytes=0),
                                  record(prefetch_bytes=40961), record(gpu_misses=0, lookups=20)])
def test_no_receipt_for_inactive_or_inconsistent_cache(log):
    with pytest.raises(AssertionError):
        chonk_stats(log, True)
