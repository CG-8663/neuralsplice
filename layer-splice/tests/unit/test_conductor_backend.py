"""Check the vendor boundary without a device, driver, or model download."""

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.backend import bind_banks  # noqa: E402
from tier2_ane.horizon import Bank, Horizon  # noqa: E402
from tier2_ane.horizon_device import AppleConductorBackend, emit  # noqa: E402


class NumpyBackend:
    engines = 2

    def __init__(self):
        self.active = set()

    @contextmanager
    def resident(self, weights, engine, slot):
        self.active.add((engine, slot))
        try:
            yield lambda x: x @ weights
        finally:
            self.active.remove((engine, slot))


def test_vendor_can_score_two_banks_without_an_apple_driver():
    backend = NumpyBackend()
    prompt = list(range(530))
    banks = [Bank(prompt, i) for i in range(2)]
    with bind_banks(backend, banks) as engines, Horizon(engines) as worker:
        assert backend.active == {(0, 0), (1, 0)}
        ticket = worker.start([268, 269, 270, 271])
        for job in ticket:
            job.result(timeout=2)
        assert worker.finish(ticket, (272,), 2) == (273, 274)
    assert not backend.active


def test_invalid_device_or_pack_does_not_reserve_slot(tmp_path):
    with pytest.raises(ValueError, match='dual'):
        AppleConductorBackend('H17', tmp_path, None, None, dual=True)
    backend = AppleConductorBackend('H18G', tmp_path, None, None, dual=True, pack=tmp_path)
    weights = Bank([2, 3, 4]).weights
    with pytest.raises(ValueError, match='out of range'), backend.resident(weights, 2, 0):
        pytest.fail('accepted third engine')
    emit(tmp_path / '1' / '2', weights, 'macos', None)
    with pytest.raises(ValueError, match='do not match'), backend.resident(-weights, 1, 2):
        pytest.fail('accepted stale weights')
    with pytest.raises(FileNotFoundError, match='program-0.anep'), backend.resident(weights, 1, 2):
        pytest.fail('accepted a pack without an H18G program')
