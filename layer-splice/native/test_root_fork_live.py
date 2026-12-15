"""Root-fork parity from native/: python3 test_root_fork_live.py MODEL.gguf

Exercises the exact causal-prefix root fork (astra-10x #12405 Mechanism 1):
LSP1_ROOT_SNAP freezes an owned host image of the seq at a legal boundary;
LSP1_ROOT_RESTORE puts the live seq back on it; LSP1_ROOT_DROP releases it.
Every sibling suffix then scores bit-identically to its cold full-work run.

Protocol (ls-worker-llamacpp): a plain u32 ingest frame emits ONE token;
LSP1_VERIFY frames ingest ids at the current pos and emit the per-position
argmax (vtoks, zero-padded to the record shape) - the only continuation path
this worker build accepts. A verify reply element i is the model's greedy
pick after ingesting ids[:i+1], so the last len(ids) elements of a cold
verify(root+suffix) are the same absolute-position predictions a warm
verify(suffix) after RESTORE must reproduce bit-exactly.

Fixture: Ling-3.0-tiny Q4_K_M (or any dense llama.cpp GGUF), CPU, -ngl 0.
"""
import contextlib
import os
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox

LSP1_RESET = 128
LSP1_VERIFY = 8
ROOT_SNAP = 0x20000
ROOT_RESTORE = 0x40000
ROOT_DROP = 0x80000


def mk_ids(seed: int, n: int) -> list[int]:
    """Deterministic pseudo-prompt: fixed arithmetic sequence, legal IDs for
    any vocab >= ~4k. Token-free to avoid tokenizer drift between engines."""
    return [(seed + i * 7) % 3900 + 64 for i in range(n)]


def mk_suffixes(seed: int, count: int, n: int = 8) -> list[list[int]]:
    return [mk_ids(seed + i * 1000, n) for i in range(count)]




class Worker:
    def __init__(self, model: str, session: str, n_ctx: int = 1024):
        self.session = session
        self.w = mailbox.ChannelWriter.create(session, "rin", (1, 512), "u32")
        mailbox.ChannelWriter.create(session, "rout", (1, 512), "u32")
        self.proc = subprocess.Popen([
            "./ls-worker-llamacpp", "--model", model, "--session", session,
            "--layers", "0:99", "--first", "--last",
            "--chan-in", "rin", "--chan-out", "rout",
            "--n-ctx", str(n_ctx), "--threads", os.environ.get("LS_TEST_THREADS", "4"), "--n-gpu-layers", "0"])
        self.r = mailbox.ChannelReader.open(session, "rout", timeout_s=120)
        self.cap = self.w.info.capacity

    def send(self, ids: list[int], flags: int = 0) -> None:
        # The record must fill channel capacity, but shape[1] is the real
        # token count - padding past it must not reach the model as ids.
        b = struct.pack(f"<{len(ids)}I", *ids)
        b += b"\0" * (self.cap - len(b))
        self.w.send_frame(b, (1, len(ids)), flags)

    def verify(self, ids: list[int]) -> list[int]:
        """Per-position argmax for the input rows (zero-padded reply)."""
        self.send(ids, LSP1_VERIFY)
        frame, _, _, _ = self.r.recv_frame(deadline_ns=240_000_000_000)
        n = len(frame) // 4
        return list(struct.unpack(f"<{n}I", frame[: 4 * n]))[: len(ids)]

    def ctl(self, flags: int, arg: int = 0) -> tuple[int, ...]:
        self.send([arg], flags)
        frame, shape, _, _ = self.r.recv_frame(deadline_ns=120_000_000_000)
        n = (shape[0] or 1) * (shape[1] or 1)
        return struct.unpack(f"<{n}I", frame[: 4 * n])

    def reset(self) -> None:
        """RESET/COMMIT produce only on non-last hops - on a --first --last
        worker the op clears state silently; the next reply proves it."""
        self.send([0], LSP1_RESET)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.w.finish()
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=10)
        mailbox.destroy(self.session)


def run(model: str, root_len: int = 48) -> None:
    root = mk_ids(11, root_len)
    foreign = mk_ids(4242, root_len)  # equal length, disjoint ids
    fk = mk_ids(555, 4)  # foreign sibling suffix
    kids_a, kids_b, kids_c = mk_suffixes(101, 4), mk_suffixes(401, 4), mk_suffixes(701, 2)

    # Cold reference: every sibling as a full independent prefill; the last
    # len(kid) predictions are the suffix positions' argmax.
    cold = Worker(model, f"fork-cold-{os.getpid()}")
    ref_a, ref_b, ref_c = [], [], []
    for kids, refs in ((kids_a, ref_a), (kids_b, ref_b), (kids_c, ref_c)):
        for k in kids:
            cold.reset()
            refs.append(cold.verify(root + k)[-len(k):])
    cold.reset()
    ref_foreign = cold.verify(foreign)[-4:]
    cold.reset()
    ref_fk = cold.verify(foreign + fk)[-4:]
    cold.close()

    w = Worker(model, f"fork-warm-{os.getpid()}")
    # Seed the exact causal root once, then freeze its owned host image.
    _ = w.verify(root)
    assert w.ctl(ROOT_SNAP)[0] == 0, "ROOT_SNAP refused on clean seq"

    # Wave 1: each restored sibling must match its cold full-work argmax.
    for k, ref in zip(kids_a, ref_a, strict=True):
        w.ctl(ROOT_RESTORE)
        assert w.verify(k) == ref, f"sibling diverged at {k[:3]}"

    # Cancel mid-sibling: an in-flight verify is abandoned via RESTORE; the
    # next sibling still scores exactly.
    w.ctl(ROOT_RESTORE)
    w.send(kids_b[0], LSP1_VERIFY)
    _ = w.r.recv_frame(deadline_ns=240_000_000_000)
    w.ctl(ROOT_RESTORE)
    assert w.verify(kids_b[1]) == ref_b[1], "post-cancel sibling diverged"

    # Wave 2: the retained image crosses further waves with no refill.
    for k, ref in zip(kids_b[2:], ref_b[2:], strict=True):
        w.ctl(ROOT_RESTORE)
        assert w.verify(k) == ref, "wave-2 sibling diverged"

    # Image integrity: a divergent ingest on the live seq cannot reach the
    # frozen bytes; restore still lands exactly on the root.
    _ = w.verify(mk_ids(999, 25))
    w.ctl(ROOT_RESTORE)
    for k, ref in zip(kids_c, ref_c, strict=True):
        w.ctl(ROOT_RESTORE)
        assert w.verify(k) == ref, "image corrupted by live-seq drift"

    # Falsifying replay (2609.15030): restoring at N then re-ingesting the
    # boundary token N-1 double-applies it - the poisoned verify must differ
    # from the clean sibling's, proving the boundary discipline is load-bearing.
    w.ctl(ROOT_RESTORE)
    poisoned = w.verify([root[-1], *kids_c[0][1:]])
    assert poisoned != ref_c[0], "double-applied boundary token went undetected"
    w.ctl(ROOT_RESTORE)  # the image itself stays clean through the poisoning
    assert w.verify(kids_c[1]) == ref_c[1], "image corrupted by a poisoned seq"

    # A/B/A/A: alternating sibling revisits stay exact in either order.
    w.ctl(ROOT_RESTORE)
    assert w.verify(kids_a[0]) == ref_a[0], "A after poison diverged"
    w.ctl(ROOT_RESTORE)
    assert w.verify(kids_b[0]) == ref_b[0], "B after A diverged"
    w.ctl(ROOT_RESTORE)
    assert w.verify(kids_a[0]) == ref_a[0], "A revisit diverged"
    w.ctl(ROOT_RESTORE)
    assert w.verify(kids_a[0]) == ref_a[0], "A second revisit diverged"

    # Reversed sibling order: tail-to-head revisits stay exact.
    for k, ref in zip(reversed(kids_a), reversed(ref_a), strict=True):
        w.ctl(ROOT_RESTORE)
        assert w.verify(k) == ref, f"reversed sibling diverged at {k[:3]}"

    # Equal-length foreign prefix: RESET drops the parked image (drop on
    # reset is load-bearing), so restore must refuse; the disjoint root of
    # the same length then re-seeds and forks bit-exactly on its own.
    w.reset()
    assert w.ctl(ROOT_RESTORE)[0] != 0, "restore accepted after reset"
    assert w.verify(foreign)[-4:] == ref_foreign, "foreign prefix contaminated by image"
    assert w.ctl(ROOT_SNAP)[0] == 0, "ROOT_SNAP refused on foreign root"
    w.ctl(ROOT_RESTORE)
    assert w.verify(fk) == ref_fk, "foreign image diverged"

    w.ctl(ROOT_DROP)
    status = w.ctl(ROOT_RESTORE)
    assert status[0] != 0, "restore accepted after ROOT_DROP"
    w.close()

    # Restart: no image crosses a process boundary; a fresh worker refuses.
    fresh = Worker(model, f"fork-restart-{os.getpid()}")
    assert fresh.ctl(ROOT_RESTORE)[0] != 0, "restore accepted on a fresh worker"
    fresh.close()
    print(f"PASS root-fork: 4+3+2 siblings, cancel, drift, replay-falsifier, "
          f"ABAA, reversed, reset-drop, foreign re-fork, drop, restart (root={len(root)})")


if __name__ == "__main__":
    model = sys.argv[1]
    lengths = [int(a) for a in sys.argv[2:]] or [48]
    for n in lengths:
        run(model, n)
