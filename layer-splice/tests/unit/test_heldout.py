"""Recompute the held-out verdict from HTTP times and complete token streams."""

import hashlib
import json
import math
from pathlib import Path

import pytest

RECEIPTS = Path(__file__).resolve().parents[2] / 'receipts'
ARMS = ['native', 'k0', 'k1', 'k2', 'k3', 'online', 'splm', 'lookup',
        'k4', 'k5', 'k6', 'k7', 'k8', 'draft', 'ngram', 'longng']
NATIVE_SPEC = ('draft', 'ngram', 'longng')


def rate(rows, arm):
    times = [r['wall_s'] for r in rows if r['arm'] == arm]
    return len(times) * 128 / sum(times)


@pytest.fixture(scope='module')
def run():
    return json.loads((RECEIPTS / '2026-12-13-neural-reflex-5090-heldout.json').read_text())


def test_new_prompts_frozen_checkpoint(run):
    previous = json.loads((RECEIPTS / '2026-12-13-neural-reflex-5090-yield.json').read_text())
    prompts = run['prompts']
    assert len(prompts) == 10
    rejected = json.loads((RECEIPTS / '2026-12-13-neural-reflex-5090-rejected-control.json').read_text())
    texts = {p['prompt'] for p in prompts.values()}
    assert len(texts) == 10
    for prior in (previous, rejected):
        assert texts.isdisjoint(p['prompt'] for p in prior['prompts'].values())
        assert run['sha256']['fixed.splm'] == prior['sha256']['fixed.splm']
    assert run['sha256']['heldout.py'] == '71a73fa04b0d2a6e755bc2e0b7592f98716538742bb7d828b67508eb74f20053'
    assert 'gates' not in rejected
    assert all(leg['generated'] == 0 for leg in rejected['ngram']['ngram']['cumulative_including_replays'])


@pytest.mark.parametrize(('arm', 'width'), [('ngram', 3), ('longng', 8)])
def test_native_lookup_actually_drafted(run, arm, width):
    config = run['ngram'][arm]
    assert config['size_n'] == config['size_m'] == width
    counts = config['cumulative_including_replays']
    assert [leg['leg'] for leg in counts] == [ARMS.index(arm) + 1, 32 - ARMS.index(arm)]
    assert all(0 < leg['accepted'] <= leg['generated'] for leg in counts)
    for r in run['calls']:
        if r['arm'] == arm and r['domain'] in ('policy_edit', 'contract_busy'):
            assert 0 < r['accepted'] <= r['offered']


def test_complete_paired_streams(run):
    domains, calls, ids = list(run['prompts']), run['calls'], run['token_ids']
    assert len(calls) == 320
    for digest, tokens in ids.items():
        assert len(tokens) == 128 and len(set(tokens)) > 20
        assert digest == hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
    refs = {r['domain']: ids[r['ids_sha256']] for r in calls[:10]}
    for i, arm in enumerate(ARMS + ARMS[::-1]):
        block = calls[i * 10:i * 10 + 10]
        order = domains if i < len(ARMS) else domains[:6][::-1] + domains[6:][::-1]
        for r, domain in zip(block, order, strict=True):
            assert (r['leg'], r['arm'], r['domain']) == (i + 1, arm, domain)
            assert 0 < r['wall_s'] < math.inf
            tokens = ids[r['ids_sha256']]
            misses = [j for j, t in enumerate(tokens) if t != refs[domain][j]]
            assert r['matching'] == 128 - len(misses)
            assert r['first_mismatch'] == (misses[0] if misses else None)


@pytest.mark.parametrize('cohort', ['all', 'edit', 'noncopy'])
@pytest.mark.parametrize('policy', ['online', 'splm', 'lookup'])
def test_promotion_requires_parity_fastest_controls_and_floor(run, cohort, policy):
    domains = set(run['prompts'])
    edit = {'policy_edit', 'contract_busy'}
    selected = {'all': domains, 'edit': edit, 'noncopy': domains - edit}[cohort]
    rows = [r for r in run['calls'] if r['domain'] in selected]
    fixed = max(rate(rows, f'k{k}') for k in range(9))
    control = max(rate(rows, a) for a in ('native', *NATIVE_SPEC))
    cases = [r for r in rows if r['arm'] not in NATIVE_SPEC]
    passed = sum(r['matching'] == 128 for r in cases)
    gate = run['gates'][f'{cohort}-{policy}']
    assert gate['harness_checked'] == len(run['sha256']) == 19 and not gate['harness_mismatch']
    checkpoint = 'fixed.splm' if policy == 'splm' else 'runtime/bin/splice-core'
    assert gate['checkpoint_sha256'] == run['sha256'][checkpoint]
    assert (gate['parity_pass'], gate['parity_total']) == (passed, len(cases))
    speed = rate(rows, policy)
    assert gate['tok_s'] == dict(steered=speed, static_k=fixed, unsteered=control)
    wins = passed == len(cases) and speed > max(control, fixed)
    assert (not gate['reasons']) == wins
    groups = [[r for r in rows if r['domain'] == d] for d in selected]
    floor = all(rate(g, policy) >= rate(g, 'native') for g in groups)
    assert gate['promoted'] == (cohort == 'all' and wins and floor)
