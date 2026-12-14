"""Near-boundary root-fork proof (2609.15030 / wF0 ask): root_n at
ubatch-1, ubatch, ubatch+1 vs unchanged unsplit cold. Minimal variant of
test_root_fork_live.py: one cold sibling reference, one warm
SNAP/RESTORE/verify, bit-exact compare of the suffix argmaxes.

python3 test_root_boundary.py MODEL.gguf ROOT_N [N_CTX]
"""
import contextlib
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox

LSP1_VERIFY = 8
ROOT_SNAP = 0x20000
ROOT_RESTORE = 0x40000


def mk_ids(seed: int, n: int) -> list[int]:
    return [(seed + i * 7) % 3900 + 64 for i in range(n)]


class Worker:
    def __init__(self, model: str, session: str, n_ctx: int):
        self.session = session
        self.w = mailbox.ChannelWriter.create(session, "rin", (1, 2048), "u32")
        mailbox.ChannelWriter.create(session, "rout", (1, 2048), "u32")
        self.proc = subprocess.Popen([
            "./ls-worker-llamacpp", "--model", model, "--session", session,
            "--layers", "0:99", "--first", "--last",
            "--chan-in", "rin", "--chan-out", "rout",
            "--n-ctx", str(n_ctx), "--threads", "4", "--n-gpu-layers", "0"])
        self.r = mailbox.ChannelReader.open(session, "rout", timeout_s=180)
        self.cap = self.w.info.capacity

    def send(self, ids: list[int], flags: int = 0) -> None:
        b = struct.pack(f"<{len(ids)}I", *ids)
        b += b"\0" * (self.cap - len(b))
        self.w.send_frame(b, (1, len(ids)), flags)

    def verify(self, ids: list[int]) -> list[int]:
        self.send(ids, LSP1_VERIFY)
        frame, _, _, _ = self.r.recv_frame(deadline_ns=900_000_000_000)
        n = len(frame) // 4
        return list(struct.unpack(f"<{n}I", frame[: 4 * n]))[: len(ids)]

    def ctl(self, flags: int, arg: int = 0) -> tuple[int, ...]:
        self.send([arg], flags)
        frame, shape, _, _ = self.r.recv_frame(deadline_ns=300_000_000_000)
        n = (shape[0] or 1) * (shape[1] or 1)
        return struct.unpack(f"<{n}I", frame[: 4 * n])

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.w.finish()
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=10)
        mailbox.destroy(self.session)


def run(model: str, root_n: int, n_ctx: int) -> None:
    root = mk_ids(11, root_n)
    kid = mk_ids(101, 8)
    t0 = time.time()

    cold = Worker(model, f"bd-cold-{os.getpid()}", n_ctx)
    ref = cold.verify(root + kid)[-len(kid):]
    cold.close()
    print(f"cold ref {time.time() - t0:.0f}s", flush=True)

    warm = Worker(model, f"bd-warm-{os.getpid()}", n_ctx)
    _ = warm.verify(root)
    st = warm.ctl(ROOT_SNAP)
    assert st[0] == 0, f"ROOT_SNAP refused at root={root_n}: {st}"
    warm.ctl(ROOT_RESTORE)
    got = warm.verify(kid)
    warm.close()

    if got != ref:
        mism = [i for i, (a, b) in enumerate(zip(got, ref, strict=True)) if a != b]
        print(f"FAIL root={root_n}: warm suffix diverged at positions {mism}", flush=True)
        sys.exit(1)
    print(f"PASS root={root_n}: warm==cold bit-exact on {len(kid)} suffix positions "
          f"({time.time() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4096)
