import sys, time
import numpy as np
from layersplice import mailbox as mb

sid = sys.argv[1] if len(sys.argv) > 1 else "spnd4d"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 50

w = mb.ChannelWriter.attach(sid, "d2w", timeout_s=30)
r = mb.ChannelReader.open(sid, "w2d", timeout_s=30)

tok = np.array([[7]], dtype=np.uint32)
# warm
w.send_frame(tok.tobytes(), (1, 1), 0)
r.recv_frame(deadline_ns=int(30e9))
ts = []
for i in range(n):
    t0 = time.perf_counter()
    w.send_frame(np.array([[i % 50000]], dtype=np.uint32).tobytes(), (1, 1), 0)
    r.recv_frame(deadline_ns=int(30e9))
    ts.append((time.perf_counter() - t0) * 1e3)
ts.sort()
import statistics
print(f"n={n} min={ts[0]:.2f} med={statistics.median(ts):.2f} "
      f"p90={ts[int(n*0.9)]:.2f} max={ts[-1]:.2f} mean={statistics.mean(ts):.2f}")
