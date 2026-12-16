#!/usr/bin/env python3
"""Which side moves when a managed worker and the serial worker disagree: decode one test_managed_live prompt every way
and print each run's first difference against the drafter-free serial worker (that test's reference).

    cd layer-splice/native && vk-live-probe.py MODEL DRAFT [PROMPT_INDEX] [N]
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
import test_managed_live as t

model, draft = sys.argv[1], sys.argv[2]
idx = int(sys.argv[3]) if len(sys.argv) > 3 else 2
n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
args = SimpleNamespace(target=model, n_ctx=4096, n_gpu_layers=99, worker=[])
prompt = t.tokenize(model, t.CHAT.format(t.PROMPTS[idx]))
drafter = ["--draft-spec", "draft-dflash2", "--draft-model", draft]


def first_diff(a, b):
    j = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return j if j is not None or len(a) == len(b) else min(len(a), len(b))


assert first_diff([1, 2, 3], [1, 2, 3]) is None and first_diff([1, 5, 3], [1, 2, 3]) == 1 and first_diff([1], [1, 2]) == 1


def run(label, extra, env, how):
    saved = dict(os.environ)
    os.environ.update(env)  # Worker() copies os.environ into the worker's environment
    try:
        w = t.Worker(f"probe-{label}-{os.getpid()}", args, extra)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    try:
        ids = how(w)
        notes = [line for line in w.text().splitlines() if "calibration" in line or "verify_limit=" in line]
        return ids, notes
    finally:
        w.close()


print(f"prompt {idx}: {len(prompt)} tokens, {n} decoded", flush=True)
ref, _ = run("ref", [], {}, lambda w: w.plain(prompt, n))
runs = [
    ("ring, no drafter, plain", [], {"LS_Q4_SPLIT_VERIFY": "1"}, lambda w: w.plain(prompt, n)),
    ("drafter + ring, plain", drafter, {}, lambda w: w.plain(prompt, n)),
    ("drafter + ring, managed K=0", drafter, {}, lambda w: w.managed(prompt, n, 0)[0]),
    ("drafter + ring, managed K=3", drafter, {}, lambda w: w.managed(prompt, n, 3)[0]),
    ("drafter, ring off, managed K=3", drafter, {"LS_Q4_SPLIT_VERIFY": "0"}, lambda w: w.managed(prompt, n, 3)[0]),
]
for label, extra, env, how in runs:
    ids, notes = run(label.split(",")[0].replace(" ", ""), extra, env, how)
    j = first_diff(ids, ref)
    print(f"{label:34s} first diff vs serial: {'none' if j is None else j}"
          f"{'' if j is None else f'  ({ids[j] if j < len(ids) else None} vs {ref[j] if j < len(ref) else None})'}", flush=True)
    for line in notes:
        print(f"    {line}", flush=True)
