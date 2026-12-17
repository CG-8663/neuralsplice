"""python3 test_verify_live.py WORKER MODEL LAYERS [--expect-cuda|--expect-recurrent] [worker flags...]"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox as mb


def run(worker, model, layers, *extra):
    session = f"verify-{os.getpid()}"
    w = mb.ChannelWriter.create(session, "in", (1, 128), "u32")
    expect_cuda = "--expect-cuda" in extra or os.getenv("LS_CUDA_VERIFY") == "1"
    recurrent = "--expect-recurrent" in extra
    extra = tuple(arg for arg in extra if arg not in ("--expect-cuda", "--expect-recurrent"))
    llama = Path(worker).name == "ls-worker-llamacpp" or expect_cuda
    mb.ChannelWriter.create(session, "out", (1, 1, 151936) if llama else (1, 128), "u32").close()
    r = mb.ChannelReader.open(session, "out", timeout_s=5)
    cmd = [worker, "--model", model, "--layers", f"0:{layers}", "--first", "--last",
           "--session", session, "--chan-in", "in", "--chan-out", "out", *extra]

    def send(ids, flags=0):
        w.send_frame(np.array(ids, np.uint32).tobytes(), (1, len(ids)), flags, int(180e9))

    def decode(ids, flags=0, *, rows=None):
        send(ids, flags)
        buf, shape, _, _ = r.recv_frame(int(180e9))
        n = rows if rows is not None else (len(ids) if flags & mb.FLAG_VERIFY else 1)
        assert shape[:2] == (1, n), shape
        if flags & mb.FLAG_SEND_LOGITS:
            scores, dims, _, _ = r.recv_frame(int(30e9))
            gaps = np.frombuffer(scores, np.float16, n)
            assert dims[:2] == (1, n) and np.all(np.isfinite(gaps) & (gaps >= 0)), gaps
        return np.frombuffer(buf, np.uint32, n).tolist()

    env = dict(os.environ, LS_DEBUG="1") if recurrent else None
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stderr=log if llama or recurrent else None, env=env) as p:
        try:
            prefix = [40, 1079, 311]
            expected = decode(prefix)
            cuda = llama and re.search(rb"verify_limit=[48]", os.pread(log.fileno(), log.tell(), 0))
            if expect_cuda:
                assert cuda, "expected calibrated CUDA verification"
            if os.getenv("LS_CUDA_VERIFY") == "0":
                assert not cuda
            for _ in range(9):
                expected += decode(expected[-1:])
            send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
            assert decode(prefix) == expected[:1]
            # Keep two rows, discard two wrong tokens, then verify the correct suffix.
            batch = [*expected[:2], int(expected[2] == 0), 7]
            assert decode(batch, mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS)[:2] == expected[1:3]
            send([2], mb.FLAG_COMMIT)
            # Replace the checkpoint and reject every proposal after the anchor.
            assert decode([expected[2], int(expected[3] == 0), 7], mb.FLAG_VERIFY)[:1] == expected[3:4]
            send([2], mb.FLAG_COMMIT)
            # A plain forward invalidates the checkpoint even for a trim into VERIFY.
            assert decode(expected[3:5], mb.FLAG_VERIFY) == expected[4:6]
            assert decode(expected[5:6]) == expected[6:7]
            send([2], mb.FLAG_COMMIT)
            assert decode(expected[4:9], mb.FLAG_VERIFY) == expected[5:10]
            if llama:
                # The watchdog can rewind across a completed VERIFY transaction.
                send([0], mb.FLAG_COMMIT)
                decode(expected[9:10])
                send([4], mb.FLAG_COMMIT)
                assert decode(expected[6:9], mb.FLAG_VERIFY) == expected[7:10]
            if recurrent:
                # A scalar target must not process a known-rejected suffix, or trim it twice.
                send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                assert decode(prefix) == expected[:1]
                flags = mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS | mb.FLAG_VERIFY_PREFIX
                assert decode(batch, flags, rows=2) == expected[1:3]
                send([0], mb.FLAG_COMMIT)
                assert decode(expected[2:6], flags) == expected[3:7]
                send([4], mb.FLAG_COMMIT)
                assert decode(expected[2:3]) == expected[3:4]
                # Prefix VERIFY already stops on rejection. A zero trim needs no fresh KV copy.
                send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                assert decode(prefix) == expected[:1]
                start = log.tell()
                for i in range(4):
                    assert decode(expected[i:i+1], flags) == expected[i+1:i+2]
                    send([0], mb.FLAG_COMMIT)
                copies = os.pread(log.fileno(), log.tell() - start, start).count(b"SNAP ")
                assert copies == 1, copies
                send([3], mb.FLAG_COMMIT)
                assert decode(expected[1:2], flags) == expected[2:3]
            if cuda:
                # Each reset used to destroy and recreate the CUDA graph scheduler.
                start = log.tell()
                assert re.search(rb"verify_limit=[48]", os.pread(log.fileno(), log.tell() - start, start))
                for k in (4, 5, 6) * 3:
                    send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                    assert decode(prefix) == expected[:1]
                    assert decode(expected[:k+1], mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS) == expected[1:k+2]
                # Short adaptive verifies use the same physical shape. Only actual rows may survive.
                send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                assert decode(prefix) == expected[:1]
                offset = 0
                for count in (3, 1, 2, 3):
                    flags = mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS | mb.FLAG_VERIFY_STABLE
                    assert decode(expected[offset:offset+count], flags) == expected[offset+1:offset+1+count]
                    discard = int(count == 2)
                    send([discard], mb.FLAG_COMMIT)
                    offset += count - discard
                assert decode(expected[offset:offset+1], mb.FLAG_VERIFY) == expected[offset+1:offset+2]
                segment = os.pread(log.fileno(), log.tell() - start, start)
                assert b"sched_reserve: reserving" not in segment, segment[-500:]
                assert b"stable VERIFY" in segment
                # Qwen3: ordinary logits after compact VERIFY must still cover the vocab.
                send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                assert decode(prefix) == expected[:1]
                assert decode(expected[:4], mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS) == expected[1:5]
                send(expected[4:5], mb.FLAG_SEND_LOGITS)
                ids, _, _, _ = r.recv_frame(int(30e9))
                scores, dims, _, _ = r.recv_frame(int(30e9))
                assert np.frombuffer(ids, np.uint32, 1)[0] == expected[5]
                assert dims == (1, 1, 151936)
                logits = np.frombuffer(scores, np.float16, dims[2])
                assert logits[expected[5]] == logits.max()
                assert decode(expected[5:9], mb.FLAG_VERIFY) == expected[6:10]
            if llama:
                send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                assert decode(prefix) == expected[:1]
                send([expected[0], 3], mb.FLAG_DRAFT)
                buf, shape, flags, _ = r.recv_frame(int(30e9))
                assert bool(flags & mb.FLAG_DRAFT_PAIR) == (not recurrent)
                assert shape[:2] == (1, 3) and np.frombuffer(buf, np.uint32, 3).tolist() == expected[1:4]
                # Full accept: the final draft token isn't in the worker KV yet.
                if recurrent:
                    assert decode(expected[3:4]) == expected[4:5]
                    send([expected[4], 3], mb.FLAG_DRAFT)
                else:
                    send([expected[4], 3, expected[3]], mb.FLAG_DRAFT | mb.FLAG_DRAFT_PAIR)
                buf, shape, flags, _ = r.recv_frame(int(30e9))
                assert shape[:2] == (1, 3) and np.frombuffer(buf, np.uint32, 3).tolist() == expected[5:8]
                send([2], mb.FLAG_COMMIT)
                assert decode(expected[5:6]) == expected[6:7]
                if not cuda and Path(model).name == "qwen3-draft.gguf":
                    send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                    assert decode(prefix) == expected[:1]
                    send([expected[0], 32], mb.FLAG_DRAFT | mb.FLAG_DRAFT_ADAPTIVE)
                    buf, shape, _, _ = r.recv_frame(int(30e9))
                    assert 0 < shape[1] < 32, shape
                    n = min(9, shape[1])
                    assert np.frombuffer(buf, np.uint32, n).tolist() == expected[1:n+1]
            if (Path(model).name == "Inkling-2-Mini-AD-IQ1_M.gguf"
                    and ("--n-gpu-layers", "0") in zip(extra, extra[1:])):
                receipt = Path(__file__).resolve().parents[1] / "receipts/2026-12-14-inkling-lookup-cpu.json"
                for sample in json.loads(receipt.read_text())["legs"][0]["samples"]:
                    send([0xffffffff], mb.FLAG_COMMIT | mb.FLAG_RESET)
                    ids = sample["input_ids"]
                    for i, want in enumerate(sample["token_ids"]):
                        ids = decode(ids)
                        assert ids == [want], (sample["name"], i, ids, want)
                    # Cross a closed snapshot and regenerate the final token after full replay.
                    send([0], mb.FLAG_COMMIT)
                    send([1], mb.FLAG_COMMIT)
                    assert decode(sample["token_ids"][-2:-1]) == ids
                print("PASS Inkling CPU == native greedy on all six prefixes")
            send([0], mb.FLAG_COMMIT | mb.FLAG_END_OF_SESSION)
            assert p.wait(timeout=30) == 0
            print("PASS greedy == VERIFY + reject + continuation:", expected)
        finally:
            if p.poll() is None:
                p.kill()
            if (llama or recurrent) and p.poll() != 0:
                log.seek(0)
                sys.stderr.buffer.write(log.read()[-2000:])
            w.close()
            r.close()
            mb.destroy(session)


if __name__ == "__main__":
    run(*sys.argv[1:])
