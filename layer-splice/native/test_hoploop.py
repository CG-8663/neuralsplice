import numpy as np, subprocess, os, sys, time
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
from layersplice import mailbox as mb

session = "lsloop1"
cap_h = 2560 * 4 + 4096
mb.make_channel(session, "tok", 8192, np.uint32, 3).close()
mb.make_channel(session, "loop", cap_h, np.float32, 3).close()
mb.make_channel(session, "out2", 8192, np.uint32, 3).close()

ready = "/tmp/ls-lsloop1.ready"
if os.path.exists(ready): os.unlink(ready)
log = open("/tmp/ls-lsloop1.log", "w")
gguf = subprocess.check_output(
    "ls ~/.cache/huggingface/hub/models--bartowski--Qwen_Qwen3-4B-Instruct-2507-GGUF/snapshots/*/Qwen_Qwen3-4B-Instruct-2507-bf16.gguf",
    shell=True, text=True).strip()
cmd = ["native/ls-worker-llamacpp", "--model", gguf,
       "--layers", "0:36", "--session", session,
       "--chan-tok", "tok", "--chan-in", "loop",
       "--chan-out", "loop", "--chan-out2", "out2",
       "--first", "--last", "--hop", "--parts", "all",
       "--n-ctx", "2048", "--n-gpu-layers", "0",
       "--ready-file", ready]
env = dict(os.environ); env["LS_DEBUG"] = "1"; env["LS_KVDBG"] = "1"
p = subprocess.Popen(cmd, cwd=root,
                     stdout=log, stderr=log, env=env)
for _ in range(3000):
    if os.path.exists(ready): break
    time.sleep(0.1)
assert os.path.exists(ready), "worker not ready"
print("worker ready", flush=True)

tok = mb.open_channel(session, "tok")
out2 = mb.open_channel(session, "out2")
expect = [11, 358, 2776, 4460, 311, 3535, 279, 6672]
new, seq, bad = 9707, [9707], 0
for i in range(8):
    tok.produce(np.array([new], dtype=np.uint32))
    arr, flags = out2.consume(300.0)
    new = int(arr.reshape(-1)[0]); seq.append(new)
    ok = "OK" if i < len(expect) and new == expect[i] else f"MISMATCH want={expect[i] if i < len(expect) else '?'}"
    if not ok.startswith("OK"): bad += 1
    print(f"step {i}: argmax={new} {ok}", flush=True)
tok.produce(np.array([[0]], dtype=np.uint32), end=True)
out2.consume(60.0)
p.wait(timeout=60)
print("SEQ:", *seq)
print("PARITY:", "FAIL" if bad else "PASS")
