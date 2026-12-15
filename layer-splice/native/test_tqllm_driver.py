#!/usr/bin/env python3
"""Runs the live gate's arms against test_tqllm_fake_worker, on any host.

Usage: python3 test_tqllm_driver.py ./test_tqllm_fake_worker ../tests/test_tqllm_lsp1_live.py

The stand-in engine's id after a prefix depends on that prefix alone, so the true
continuation is computed here by the same rule. Whatever the gate's own logic gets
wrong shows up on this host, before a live run spends GPU time on it.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest


def load_gate(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))    # layer-splice/, for `layersplice`
    spec = importlib.util.spec_from_file_location("tqllm_gate", path)
    if spec is None or spec.loader is None:
        sys.exit(f"test_tqllm_driver: cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["tqllm_gate"] = module
    spec.loader.exec_module(module)
    return module


def greedy(rows):
    """The stand-in engine's rule (fake_greedy in test_tqllm_fake_worker.cpp)."""
    h = 12345
    for i, r in enumerate(rows):
        h = ((h + (i + 1) * r) * 2654435761) % (1 << 64)
    return h % 150000 + 1000


def continuation(prompt, steps):
    rows, out = list(prompt), []
    for _ in range(steps):
        token = greedy(rows)
        out.append(token)
        rows.append(token)
    return out


def check(gate, want, got, what):
    diff = gate.first_difference(want, got)
    if diff:
        sys.exit(f"test_tqllm_driver: {what} differs, {diff}")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 test_tqllm_driver.py ./test_tqllm_fake_worker ../tests/test_tqllm_lsp1_live.py")
    gate = load_gate(sys.argv[2])
    binary, model, other = sys.argv[1], "stand-in-a.tqfn", "stand-in-b.tqfn"
    lists = gate.prompts()
    want = [continuation(p, gate.STEPS + gate.SPARE) for p in lists]

    names = ("TQLLM_SRC", "TQLLM_WORKER", "TQSERVE_BIN", "MODEL", "MODEL2")
    saved = {k: os.environ.pop(k) for k in names if k in os.environ}
    try:
        gate._inputs()
    except pytest.fail.Exception:
        pass
    else:
        sys.exit("test_tqllm_driver: the gate ran without its inputs")
    finally:
        os.environ.update(saved)

    w = gate.Worker(binary, model, "fresh")
    try:
        for i, p in enumerate(lists):
            check(gate, want[i], gate.fresh_run(w, p, gate.STEPS + gate.SPARE), f"a fresh run, prompt {i}")
    finally:
        w.stop()

    w = gate.Worker(binary, model, "commit")
    try:
        for i, p in enumerate(lists):
            got, trims = gate.commit_run(w, p, want[i], gate.STEPS)
            check(gate, want[i][:len(got)], got, f"a trimmed run, prompt {i}")
            if not {0, 1, 2, 3, 4, gate.DEEP} <= set(trims):
                sys.exit(f"test_tqllm_driver: prompt {i} ran trim depths {sorted(set(trims))}")
    finally:
        w.stop()

    w = gate.Worker(binary, model, "reuse", resident=True)
    try:
        pairs = list(zip(lists, lists[1:] + lists[:1], strict=True))
        reuse = [gate.reuse_run(w, p, q, 8) for p, q in pairs]
        for i, ((p, q), (out1, out2)) in enumerate(zip(pairs, reuse, strict=True)):
            check(gate, out2, gate.fresh_run(w, p + out1 + q, 8), f"a second turn, prompt {i}")
    finally:
        w.stop()

    w = gate.Worker(binary, model, "early")
    try:
        gate.prompt(w, lists[0])
        w.send([1], gate.LSP1_COMMIT)
        why = gate.refused(w, "prompt")
    finally:
        w.stop()
    if why is not True:
        sys.exit(f"test_tqllm_driver: a trim into the prompt was not refused: {why}")

    for second, what in ((other, "with a second model"), ("", "without a second model")):
        bad = gate.state_arm(binary, model, second, lists[0], want[0])
        if bad:
            sys.exit(f"test_tqllm_driver: the state arm {what} failed:\n  " + "\n  ".join(bad))

    print(f"test_tqllm_driver: ok ({len(lists)} prompts: fresh, commit, reuse, refusals, state, fail-closed)")


if __name__ == "__main__":
    main()
