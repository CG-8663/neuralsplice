#!/usr/bin/env python3
"""test_ane_e2e.py — host-side end-to-end check of the ls_ane backend.

Runs the real ls-worker-ane binary over real lsp1 mailboxes against
ane_session_mock.py, which speaks the exact ane-session v2 wire protocol
(LOADIDX/LINK/CALL + stride-32 surfaces) with deterministic elementwise
program semantics:

    out[k] = sum(inputs)[k] + salt(name)

The expected block output is computed here by an INDEPENDENT plan
simulator (parses the generated .plan, applies sends/links/recvs in
numpy fp16), so the comparison covers: model/plan parsing, session
subprocess plumbing, LOADIDX/LINK ordering, CALL payload sizing,
stride-32 pack/unpack, f16<->f32 seams, rmsnorm, residual, mailbox I/O,
and the worker's END_OF_SESSION lifecycle.

Usage:
    test_ane_e2e.py --worker native/ls-worker-ane --drv tools/lsp1_drv \
        --packs g=DIR u=DIR s=DIR d=DIR [--synth DIR] [--norm]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ane_session_mock as mock

STRIDE = 32
TOOLS = os.path.dirname(os.path.abspath(__file__))


def synth_packs(root):
    """Tiny synthetic pack family with the real shexp topology:
    gate/up = 2 split-K matvec tiles + 1 same-slice tile + 1 add;
    silu = silu(g) then g*up; down = 2 output tiles. The same-slice
    tile exercises dir-in LINK fan-out. x is 128 logical elems,
    inner 64."""
    packs = {}
    specs = {
        "g": ("mm_gate", [("program-0.anec",
                           [("x", 128, dict(elementOffset=0,
                                            elementCount=64,
                                            physicalElements=64,
                                            tensor="x"))],
                           [("$p.partial0", 64, None)]),
                          ("program-1.anec",
                           # identical input slice to program-0: this
                           # input must arrive via a dir-in LINK, not
                           # the wire
                           [("x", 128, dict(elementOffset=0,
                                            elementCount=64,
                                            physicalElements=64,
                                            tensor="x"))],
                           [("$p.partial2", 64, None)]),
                          ("program-2.anec",
                           [("x", 128, dict(elementOffset=64,
                                            elementCount=64,
                                            physicalElements=64,
                                            tensor="x"))],
                           [("$p.partial1", 64, None)]),
                          ("program-3.anec",
                           [("$p.partial0", 64, None),
                            ("$p.partial1", 64, None),
                            ("$p.partial2", 64, None)],
                           [("$p.product", 64, None)])]),
        "u": ("mm_up", []),
        "s": ("silu_mul", [("program-0.anec",
                            [("gate", 64, None)], [("g", 64, None)]),
                           ("program-1.anec",
                            [("g", 64, None), ("up", 64, None)],
                            [("product", 64, None)])]),
        "d": ("mm_down", [("program-0.anec",
                           [("x", 64, None)],
                           [("product", 128,
                             dict(elementOffset=0, elementCount=64,
                                  physicalElements=64,
                                  tensor="product"))]),
                          ("program-1.anec",
                           [("x", 64, None)],
                           [("product", 128,
                             dict(elementOffset=64, elementCount=64,
                                  physicalElements=64,
                                  tensor="product"))])]),
    }
    up = []
    for f, ins, outs in specs["g"][1]:
        up.append((f,
                   [(n.replace("$p.", "$p2."), c, s) for n, c, s in ins],
                   [(n.replace("$p.", "$p2."), c, s)
                    for n, c, s in outs]))
    specs["u"] = ("mm_up", up)
    for pre, (pack_name, progs) in specs.items():
        od = os.path.join(root, pack_name, "out")
        os.makedirs(od, exist_ok=True)
        man = {"programs": [], "intermediates": []}
        seen_inter = set()
        produced = set()
        for fname, ins, outs in progs:
            open(os.path.join(od, fname), "wb").write(b"\0" * 16)
            prog = {"file": fname, "inputs": [], "outputs": []}
            for n, c, sl in ins:
                wire = sl["elementCount"] if sl else c
                io = {"name": n, "allocationBytes": wire * STRIDE * 2}
                if sl:
                    io["slice"] = sl
                prog["inputs"].append(io)
                if (n.startswith("$") or n in produced) \
                        and n not in seen_inter:
                    man["intermediates"].append(n)
                    seen_inter.add(n)
            for n, c, sl in outs:
                wire = sl["elementCount"] if sl else c
                io = {"name": n, "allocationBytes": wire * STRIDE * 2}
                if sl:
                    io["slice"] = sl
                prog["outputs"].append(io)
            produced.update(n for n, _c, _sl in outs)
            man["programs"].append(prog)
        json.dump(man, open(os.path.join(od, "manifest.json"), "w"))
        packs[pre] = os.path.join(root, pack_name)
    return packs


CONSUMER_LINKS = {}
OUT_LINKED = {}


def load_topology(plan_path):
    CONSUMER_LINKS.clear()
    OUT_LINKED.clear()
    for raw in open(plan_path):
        p = raw.split()
        if p and p[0] == "link":
            cons, in_pos, src = p[1], int(p[2]), p[3]
            spos = int(p[5])
            CONSUMER_LINKS.setdefault(cons, []).append(
                (in_pos, (src, p[4], spos)))
            if p[4] == "out":
                OUT_LINKED.setdefault(src, set()).add(spos)


def oracle(plan_path, x_f16):
    """Simulate the plan's CALL chain in numpy fp16 using mock semantics.
    Returns the logical y vector (fp16)."""
    y_elems = 0
    calls = []
    cur = None
    for raw in open(plan_path):
        p = raw.split("#")[0].split()
        if not p:
            continue
        if p[0] == "y_elems":
            y_elems = int(p[1])
        elif p[0] == "call":
            cur = [p[1], [], []]
            calls.append(cur)
        elif p[0] == "send":
            cur[1].append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "recv":
            cur[2].append((int(p[1]), int(p[2]), int(p[5])))
    y = np.zeros(y_elems, dtype=np.float16)
    stored = {}
    stored_in = {}
    for name, sends, recvs in calls:
        args = {}
        for in_pos, x_off, cnt in sends:
            args[in_pos] = x_f16[x_off:x_off + cnt]
        for in_pos, (sname, d, spos) in CONSUMER_LINKS.get(name, []):
            # dir "in" shares the tile sname consumed on input spos
            args[in_pos] = (stored[(sname, spos)] if d == "out"
                            else stored_in[(sname, spos)])
        for in_pos, tile in args.items():
            stored_in[(name, in_pos)] = tile
        # every exec produces every output port; only wire (recv) ports
        # land in y, but linked-out ports must materialize for consumers
        out_ports = {op: cnt for op, _y, cnt in recvs}
        for op in OUT_LINKED.get(name, ()):
            if op not in out_ports:
                # tile width = the consuming link's tile — same as the
                # recv width for these single-output pack programs
                out_ports[op] = max(args[i].shape[0] for i in args)
        for out_pos, cnt in out_ports.items():
            acc = np.zeros(cnt, dtype=np.float16)
            for ik in sorted(args):
                acc = (acc + args[ik]).astype(np.float16)
            acc = (acc + mock.salt(name)).astype(np.float16)
            stored[(name, out_pos)] = acc
        for out_pos, y_off, cnt in recvs:
            y[y_off:y_off + cnt] = stored[(name, out_pos)]
    return y


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(f"{cmd[0]} failed:\n{r.stdout}\n{r.stderr}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--drv", required=True)
    ap.add_argument("--mock", default=os.path.join(
        TOOLS, "ane_session_mock.py"))
    ap.add_argument("--packs", nargs="*", default=[])
    ap.add_argument("--synth", metavar="DIR")
    ap.add_argument("--norm", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    work = tempfile.mkdtemp(prefix="lsane-e2e-")
    packs = dict(p.split("=", 1) for p in a.packs)
    if not packs:
        packs = synth_packs(a.synth or os.path.join(work, "packs"))
    packs = {k: os.path.abspath(v) for k, v in packs.items()}

    # x_elems = extent of the g pack's sliced 'x' input tensor
    man_g = json.load(open(os.path.join(packs["g"], "out",
                                        "manifest.json")))
    x_elems = 0
    for p in man_g["programs"]:
        for i in p["inputs"]:
            sl = i.get("slice")
            if sl and sl.get("tensor") == "x":
                x_elems = max(x_elems,
                              sl["elementOffset"] + sl["elementCount"])
    if not x_elems:
        raise SystemExit("no sliced x tensor in g pack manifest")

    plan_path = os.path.join(work, "layer-0.plan")
    run([sys.executable, os.path.join(TOOLS, "ls_ane_plan.py"),
         "--packs", f"g={packs['g']}", f"u={packs['u']}",
         f"s={packs['s']}", f"d={packs['d']}",
         "--seam", "s.gate=g", "s.up=u", "d.x=s",
         "--name-prefix", "l0_",
         "--x-elems", str(x_elems), "--out", plan_path])

    model = os.path.join(work, "model")
    os.makedirs(model)
    norm_w = None
    if a.norm:
        rng = np.random.default_rng(7)
        norm_w = rng.random(x_elems, dtype=np.float32) + np.float32(0.5)
        norm_w.tofile(os.path.join(work, "norm.f32"))

    mock_bin = os.path.join(work, "ane-session")
    shutil.copy(os.path.abspath(a.mock), mock_bin)
    os.chmod(mock_bin, 0o755)

    with open(os.path.join(model, "ls_ane.model"), "w") as f:
        f.write(f"""model 1
n_embd {x_elems}
n_vocab 0
n_layer 1
cut_points layer_range mlp shared_expert
session_bin {mock_bin}
lock {os.path.join(work, 'mock.lock')}
residual 1
""")
        if a.norm:
            f.write(f"norm rmsnorm 1e-5 {os.path.join(work, 'norm.f32')}\n")
        else:
            f.write("norm none\n")
        f.write(f"layer 0 {plan_path}\n")

    sess = f"e2e-{os.getpid()}"
    shm = f"/dev/shm/layersplice-{sess}"
    os.makedirs(shm, exist_ok=True)
    cap = 1 << 22
    run([a.drv, "create", f"{shm}/in.shm", "in", str(cap), "3", "3"])
    run([a.drv, "create", f"{shm}/out.shm", "out", str(cap), "3", "3"])

    report = os.path.join(work, "report.json")
    worker = subprocess.Popen(
        [a.worker, "--model", model, "--session", sess,
         "--layers", "0:1", "--chan-in", "in", "--chan-out", "out",
         "--parts", "shared_expert", "--report", report],
        stderr=subprocess.PIPE, text=True)
    try:
        drive(a, work, shm, x_elems, plan_path, norm_w, worker)
    finally:
        worker.kill()
        worker.wait()
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(shm, ignore_errors=True)


def drive(a, work, shm, x_elems, plan_path, norm_w, worker):

    rng = np.random.default_rng(3)
    h = (rng.random(x_elems, dtype=np.float32) - np.float32(0.5)) * np.float32(4)
    h.tofile(os.path.join(work, "in.bin"))
    run([a.drv, "produce", f"{shm}/in.shm", os.path.join(work, "in.bin"),
         "1", "1", str(x_elems), "0"])
    run([a.drv, "consume", f"{shm}/out.shm", os.path.join(work, "got.bin")])

    # expected: x = f16(norm(h)*w) -> plan calls -> y; h_out = h + f32(y)
    xh = h
    if a.norm:
        acc = float(np.sum(h.astype(np.float64) ** 2))
        inv = np.float32(1.0) / np.float32(np.sqrt(
            np.float32(acc / x_elems) + np.float32(1e-5)))
        xh = (h * inv * norm_w).astype(np.float32)
    x_f16 = xh.astype(np.float16)
    load_topology(plan_path)
    y = oracle(plan_path, x_f16)
    expect = (h + y.astype(np.float32)).astype(np.float32)

    got = np.fromfile(os.path.join(work, "got.bin"), dtype=np.float32)
    if got.shape != expect.shape:
        raise SystemExit(f"shape {got.shape} != {expect.shape}")
    if not np.array_equal(got, expect):
        d = np.nonzero(got != expect)[0]
        print(f"MISMATCH at {len(d)}/{got.size} lanes; first {d[:8]}")
        for j in d[:8]:
            print(f"  [{j}] got {got[j]!r} expect {expect[j]!r}")
        raise SystemExit(1)

    # END_OF_SESSION: second record drains the worker
    run([a.drv, "produce", f"{shm}/in.shm", os.path.join(work, "in.bin"),
         "1", "1", str(x_elems), "1"])
    run([a.drv, "consume", f"{shm}/out.shm", os.path.join(work, "got2.bin")])
    got2 = np.fromfile(os.path.join(work, "got2.bin"), dtype=np.float32)
    if not np.array_equal(got2, expect):
        raise SystemExit("EOS record output mismatch")
    rc = worker.wait(timeout=10)
    if rc != 0:
        raise SystemExit(f"worker exit {rc}:\n{worker.stderr.read()}")
    n_calls = sum(1 for r in open(plan_path) if r.startswith("call"))
    print(f"E2E PASS: bit-exact {x_elems} lanes over {n_calls} calls"
          f"{' +rmsnorm' if a.norm else ''}")


if __name__ == "__main__":
    main()
