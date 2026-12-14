from copy import deepcopy
from runpy import run_path
from pathlib import Path

qualifies = run_path(str(Path(__file__).with_name('inkling-abba.py')))['qualifies']
valid = {'matched_requests': 24, 'pairs': [
    {'ratio': 1.2, 'online_spec': {'accepted': 3}, 'native_spec': {'draft_n_accepted': 2}}
    for _ in range(4)
]}
assert qualifies('plain', valid)
assert qualifies('ngram3', valid)
failed = deepcopy(valid)
failed['matched_requests'] = 23
assert not qualifies('plain', failed)
failed = deepcopy(valid)
failed['pairs'][0]['ratio'] = 0.99
assert not qualifies('plain', failed)
failed['pairs'][0]['ratio'] = 1.0
assert not qualifies('plain', failed)
failed = deepcopy(valid)
for p in failed['pairs']:
    p['online_spec']['accepted'] = 0
assert not qualifies('plain', failed)
failed = deepcopy(valid)
for p in failed['pairs']:
    p['native_spec']['draft_n_accepted'] = 0
assert qualifies('plain', failed) and not qualifies('ngram3', failed)
boundary = deepcopy(valid)
for p in boundary['pairs']:
    p['online_spec'].clear()
assert not qualifies('plain', boundary)
boundary['pairs'][0]['online_spec']['accepted'] = 1
for p in boundary['pairs']:
    p['native_spec']['draft_n_accepted'] = 0
boundary['pairs'][0]['native_spec']['draft_n_accepted'] = 1
assert qualifies('ngram3', boundary)
