"""300k-message torn-read stress test over the real SHM mailbox.

The seq-word doorbell must carry acquire/release ordering: without it the
spin path on weak memory models (ARM64) lets the consumer observe write_seq
before the payload stores are globally visible — the consumer then reads a
half-written payload (torn read) or loses sync entirely. Producer fills every
64-bit word of each payload with the message counter, so any tear, replay, or
reorder is detected on the consumer side.
"""

import os
import struct
import sys
import time

import pytest

from layersplice.mailbox import ChannelReader, ChannelWriter, destroy

MSGS = int(os.environ.get("LAYERSPLICE_TORN_MSGS", "300000"))
PAYLOAD_WORDS = int(os.environ.get("LAYERSPLICE_TORN_WORDS", "1024"))  # 8KiB
PACK = struct.Struct("<Q").pack


def _consumer(session: str, msgs: int, words: int, ready_fd: int, err_fd: int) -> None:
    import traceback

    try:
        rd = ChannelReader.open(session, "torn")
        os.write(ready_fd, b"R")
        expected = 0
        got = 0
        for _ in range(msgs):
            payload, end = rd.peek()
            words_in = struct.unpack_from(f"<{words}Q", payload)
            first = words_in[0]
            if first != expected:
                distinct = sorted(set(words_in))[:6]
                os.write(
                    err_fd,
                    (
                        f"LOST-SYNC at msg {expected}: got counter {first} "
                        f"seen={rd._seen} write_seq_now={rd._v.u32(64)} "
                        f"read_seq_now={rd._v.u32(128)} distinct={distinct} "
                        f"n_diff={sum(1 for w in words_in if w != first)}\n"
                    ).encode(),
                )
                os._exit(2)
            if not all(w == first for w in words_in):
                torn = next(i for i, w in enumerate(words_in) if w != first)
                os.write(
                    err_fd,
                    f"TORN msg {first}: word {torn} holds {words_in[torn]}\n".encode(),
                )
                os._exit(3)
            expected += 1
            got += 1
            rd.ack()
            del payload
            if end:
                break
        os.write(err_fd, f"OK {got}\n".encode())
        rd._v.close()
        os._exit(0)
    except BaseException:
        try:
            os.write(err_fd, traceback.format_exc().encode())
        finally:
            os._exit(4)


@pytest.mark.timeout(180)
def test_torn_read_stress(tmp_path):
    session = f"torn-{os.getpid()}"
    destroy(session)
    wr = ChannelWriter.create(session, "torn", (1, 1, PAYLOAD_WORDS * 2), "fp32")
    r_fd, w_fd = os.pipe()
    e_r, e_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        os.close(e_r)
        _consumer(session, MSGS, PAYLOAD_WORDS, w_fd, e_w)
    os.close(w_fd)
    os.close(e_w)
    assert os.read(r_fd, 1) == b"R", "consumer failed to init channels"
    os.close(r_fd)
    t0 = time.monotonic()
    send_err = None
    try:
        for i in range(MSGS):
            # 30s ack deadline: a dead/stuck consumer fails fast instead of
            # parking the producer in futex_wait forever
            wr.send(PACK(i) * PAYLOAD_WORDS, last=(i == MSGS - 1), deadline_ns=30_000_000_000)
    except TimeoutError as e:
        send_err = e
    wr._v.close()
    errs = b""
    while True:
        chunk = os.read(e_r, 4096)
        if not chunk:
            break
        errs += chunk
    os.close(e_r)
    _, status = os.waitpid(pid, 0)
    destroy(session)
    dt = time.monotonic() - t0
    err_text = errs.decode()
    assert send_err is None, f"producer stalled: {send_err}; consumer report {err_text!r}"
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, (
        f"consumer failed: {err_text!r} after {dt:.1f}s"
    )
    assert err_text.startswith(f"OK {MSGS}"), f"unexpected report {err_text!r}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
