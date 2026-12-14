"""Protocol tests for the full-pack ANE chain. No device."""

from __future__ import annotations

import numpy as np
import pytest

from layersplice.worker_ane_full import (
    Chain,
    Refuse,
    advisory_after_job,
    eog_flags,
    greedy_ids,
    require_full_pack,
    snapshot_host_state,
)


class Fake:
    def __init__(self, n=3, vocab=8):
        self.progs = [{} for _ in range(n)]
        self.max_len = 16
        self.resident_states = False
        self.states = [{"s": np.zeros(2, np.float16)} for _ in range(n)]
        self.calls = []
        self.closed = False
        self.drains = 0

    def drain(self):
        self.drains += 1

    def reset(self):
        self.drain()
        self.states = [{"s": np.zeros(2, np.float16)} for _ in self.progs]

    def step(self, token, pos, cos, sin, embed, check=None):
        self.calls.append((token, pos))
        for st in self.states:
            st["s"] = st["s"] + 1
        hidden = np.zeros(4, np.float32)
        hidden[token % 4] = 3.0
        hidden[0] += pos * 0.01
        return hidden, [(0.0, 0.1)] * len(self.progs)

    def close(self):
        self.closed = True


def _head():
    return np.eye(4, dtype=np.float32)


def _chain(n=2):
    target = Fake(n)
    draft = Fake(n)
    embed = np.zeros((8, 4), np.float32)
    return Chain(target, embed, _head(), None, None, draft=draft, eos=7), target, draft


def test_full_pack_refuses_a_cut():
    require_full_pack(True, True, 4, 4)
    with pytest.raises(Refuse):
        require_full_pack(True, False, 4, 4)
    with pytest.raises(Refuse):
        require_full_pack(True, True, 4, 2)


def test_greedy_executes_every_program():
    dec = Fake(3)
    gen, execs = greedy_ids(dec, [1, 2], 2, None, None, np.zeros((8, 4)), _head())
    assert len(gen) == 2
    assert execs == [3, 3]


def test_verify_is_serial_and_trim_replays_retained_ids():
    chain, target, _draft = _chain()
    out = chain.verify_serial([1, 2, 3])
    assert out == [1, 2, 3]
    assert [c[0] for c in target.calls] == [1, 2, 3]
    before = target.calls[:]
    chain.trim_target(2)
    replayed = [c[0] for c in target.calls[len(before):]]
    assert replayed == [1]
    assert chain.pos == chain._window_pos + 1


def test_reject_restores_ports():
    chain, target, _draft = _chain()
    chain.verify_serial([1])
    saved = target.states[0]["s"].copy()
    chain.verify_serial([2, 3])
    assert not np.array_equal(target.states[0]["s"], saved)
    chain.trim_target(2)
    assert np.array_equal(target.states[0]["s"], saved)


def test_full_accept_feeds_the_missing_id_once():
    chain, _target, draft = _chain()
    chain.begin_window()
    chain._window_ids = [1, 2]
    chain.history = [1, 2]
    chain.pos = 2
    draft.calls.clear()
    j = chain.accept([1, 2], [1, 2, 5])
    assert j == 2
    assert draft.calls[-1][0] == 5


def test_partial_accept_trims_both():
    chain, _target, _draft = _chain()
    chain.begin_window()
    for tok in (1, 2, 3):
        chain.step_token(tok, chain.pos)
        chain._window_ids.append(tok)
        chain.history.append(tok)
        chain.pos += 1
    chain.draft_k(1, 3)
    j = chain.accept([9, 9, 9], [1, 8, 8])
    assert j == 0
    assert chain.pos == chain._window_pos


def test_resident_state_refuses_export():
    chain, target, _draft = _chain()
    target.resident_states = True
    with pytest.raises(Refuse):
        snapshot_host_state(target)


def test_exact_state_roundtrip_is_not_padded():
    chain, target, _draft = _chain(1)
    target.states = [{"h": np.arange(3, dtype=np.float16)}]
    ports = [(0, "h")]
    blob = chain.export_exact(ports, "pkg")
    assert len(blob) == 32 + 8 + 16 + 4 + 8 + 6 + 32
    target.states = [{"h": np.zeros(3, np.float16)}]
    chain.import_exact(blob, ports, "pkg")
    assert np.array_equal(target.states[0]["h"], np.arange(3, dtype=np.float16))


def test_corrupt_state_leaves_prior_state():
    chain, target, _draft = _chain(1)
    target.states = [{"h": np.arange(3, dtype=np.float16)}]
    ports = [(0, "h")]
    blob = bytearray(chain.export_exact(ports, "pkg"))
    blob[-1] ^= 0xFF
    prior = target.states[0]["h"].copy()
    with pytest.raises(Refuse):
        chain.import_exact(bytes(blob), ports, "pkg")
    assert np.array_equal(target.states[0]["h"], prior)


def test_commit_zero_is_a_noop_and_reset_clears():
    chain, target, draft = _chain()
    chain.verify_serial([1])
    calls = len(target.calls)
    chain.commit(0, False)
    assert len(target.calls) == calls
    chain.commit(0, True)
    assert chain.pos == 0 and chain.history == []
    assert draft.closed is False


def test_abort_releases_the_owner():
    chain, target, draft = _chain()
    chain.close()
    assert target.closed and draft.closed
    chain.close()


def test_advisory_does_not_change_accepted_ids():
    class Side:
        def __init__(self, online=True, changed=True):
            self.online = online
            self.changed = changed
            self.calls = 0
            self.last_advisory = {"proposal": 3}

        def step_once(self):
            self.calls += 1
            if not self.online:
                raise RuntimeError("stopped")
            return self.changed

    ids = [4, 5]
    side = Side()
    assert advisory_after_job(side, job_open=True) is None
    assert side.calls == 0
    assert advisory_after_job(None, job_open=False) is None
    assert advisory_after_job(Side(online=False), job_open=False) is None
    stale = Side(changed=False)
    assert advisory_after_job(stale, job_open=False) is None
    adv = advisory_after_job(side, job_open=False)
    assert adv == {"proposal": 3}
    assert ids == [4, 5]


def test_eog_slot_is_one_based_and_separate_from_end():
    assert eog_flags([1, 7, 2], 7) == 2 << 16
    assert eog_flags([1, 2], 7) == 0


def test_non_f16_port_roundtrips_its_own_dtype():
    chain, target, _draft = _chain(1)
    target.states = [{"n": np.array([7, 8], dtype=np.uint32)}]
    ports = [(0, "n")]
    blob = chain.export_exact(ports, "pkg")
    target.states = [{"n": np.zeros(2, np.uint32)}]
    chain.import_exact(blob, ports, "pkg")
    assert target.states[0]["n"].dtype == np.uint32
    assert np.array_equal(target.states[0]["n"], np.array([7, 8], dtype=np.uint32))


def test_unknown_dtype_is_refused():
    chain, target, _draft = _chain(1)
    target.states = [{"x": np.array([1.0], dtype=np.float64)}]
    with pytest.raises(Refuse):
        chain.export_exact([(0, "x")], "pkg")


def test_draft_trim_replays_instead_of_clearing():
    chain, _target, draft = _chain()
    before = draft.states[0]["s"].copy()
    chain.draft_k(1, 3)
    assert not np.array_equal(draft.states[0]["s"], before)
    chain.trim_draft(2)
    assert np.array_equal(draft.states[0]["s"], before + 1)
    assert chain.draft_pos == 1
