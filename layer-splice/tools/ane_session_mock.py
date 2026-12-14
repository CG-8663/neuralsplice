#!/usr/bin/env python3
"""ane_session_mock.py — wire-faithful mock of the omarchy-ane `ane-session`
helper (v2 protocol: LOADIDX / LINK / CALL over stdin/stdout pipes).

The mock derives each program's port table from the pack manifest.json that
sits beside the .anec path named in LOADIDX (dirname(anec)/manifest.json).
Instead of executing hardware it applies a deterministic elementwise
function across fp16 stride-32 lanes:

    out[k] = sum(in_i[k] for all inputs i) + salt(name)

which is exactly the math test_ane_e2e.py re-implements as the expected
output. LINK dir="out" semantics follow ane-session v2: the linked input
leaves the CALL payload and the linked output leaves the reply; the
producer's output tile is kept in-session and handed to consumers.

Usage: ane_session_mock.py --lock /tmp/mock.lock
"""
import json
import os
import struct
import sys

import numpy as np

STRIDE = 32  # fp16 lanes, 64 bytes each


def salt(name):
    """Deterministic fp16 constant per program name (FNV-1a -> small
    half value)."""
    h = 0x811C9DC5
    for c in name.encode():
        h = ((h ^ c) * 0x01000193) & 0xFFFFFFFF
    return np.float16((h % 97) / 256.0)


def lanes_to_f16(buf, elems):
    a = np.frombuffer(buf, dtype="<f2", count=elems * STRIDE)
    return a[::STRIDE].copy()


def f16_to_lanes(vals):
    out = np.zeros(vals.shape[0] * STRIDE, dtype="<f2")
    out[::STRIDE] = vals
    return out.tobytes()


class Prog:
    def __init__(self, name, anec, ins, outs):
        man_path = os.path.join(os.path.dirname(anec), "manifest.json")
        man = json.load(open(man_path))
        by_file = {p["file"]: p for p in man["programs"]}
        base = os.path.basename(anec)
        if base not in by_file:
            raise RuntimeError(f"{name}: {base} not in {man_path}")
        pdef = by_file[base]
        self.name = name
        # ins/outs are csv dir-position lists selecting manifest ports.
        self.ins = [pdef["inputs"][int(i)] for i in ins.split(",")]
        self.outs = [pdef["outputs"][int(i)] for i in outs.split(",")]
        self.stored = [None] * len(self.outs)      # last exec's tiles
        self.stored_in = [None] * len(self.ins)    # last exec's consumed inputs
        self.link_in = {}                          # in_pos -> (src, src_pos, dir)
        self.linked_out = set()                    # out positions dir-out


def main():
    lock = None
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--lock" and i + 1 < len(argv):
            lock = argv[i + 1]
    if lock:
        open(lock, "a").close()

    progs = {}
    out = sys.stdout.buffer
    inp = sys.stdin.buffer

    def reply(t):
        out.write(t.encode() + b"\n")
        out.flush()

    for raw in iter(inp.readline, b""):
        line = raw.decode().rstrip("\n")
        if not line:
            continue
        w = line.split()
        cmd = w[0]
        if cmd == "LOCK":
            reply("OK LOCK")
        elif cmd == "UNLOCK":
            reply("OK UNLOCK")
        elif cmd == "PING":
            reply("OK PONG")
        elif cmd == "QUIT":
            reply("OK QUIT")
            return 0
        elif cmd == "LOADIDX":
            name, anec, ins, outs = w[1], w[2], w[3], w[4]
            if name in progs:
                reply(f"ERR LOADIDX {name} already-loaded")
                continue
            try:
                progs[name] = Prog(name, anec, ins, outs)
            except Exception as ex:
                reply(f"ERR LOADIDX {name} {ex}")
                continue
            p = progs[name]
            reply(f"OK LOADIDX {name} {len(p.ins)} {len(p.outs)}")
        elif cmd == "LINK":
            cons_name, in_pos, src_name, d, spos = (
                w[1], int(w[2]), w[3], w[4], int(w[5]))
            cons = progs.get(cons_name)
            src = progs.get(src_name)
            if not cons or not src:
                reply(f"ERR LINK {cons_name} not-loaded")
                continue
            if in_pos in cons.link_in:
                reply(f"ERR LINK {cons_name} in-busy")
                continue
            if not 0 <= in_pos < len(cons.ins):
                reply(f"ERR LINK {cons_name} bad-in-pos")
                continue
            if d == "out":
                if not 0 <= spos < len(src.outs):
                    reply(f"ERR LINK {cons_name} bad-src-pos")
                    continue
                it = cons.ins[in_pos]["allocationBytes"]
                ot = src.outs[spos]["allocationBytes"]
                if it != ot:
                    reply(f"ERR LINK {cons_name} tile-bytes-differ")
                    continue
                src.linked_out.add(spos)
            elif d == "in":
                # dir "in" shares the tile src consumes on input spos
                if not 0 <= spos < len(src.ins):
                    reply(f"ERR LINK {cons_name} bad-src-pos")
                    continue
                it = cons.ins[in_pos]["allocationBytes"]
                ot = src.ins[spos]["allocationBytes"]
                if it != ot:
                    reply(f"ERR LINK {cons_name} tile-bytes-differ")
                    continue
            else:
                reply(f"ERR LINK {cons_name} bad-dir")
                continue
            cons.link_in[in_pos] = (src, spos, d)
            reply(f"OK LINK {cons_name} {in_pos}")
        elif cmd == "CALL":
            name = w[1]
            p = progs.get(name)
            if not p:
                reply(f"ERR CALL {name} not-loaded")
                return 1
            in_pos_unlinked = [
                k for k in range(len(p.ins)) if k not in p.link_in]
            in_wire = sum(p.ins[k]["allocationBytes"]
                          for k in in_pos_unlinked)
            buf = b""
            while len(buf) < in_wire:
                chunk = inp.read(in_wire - len(buf))
                if not chunk:
                    reply(f"ERR CALL {name} short-input")
                    return 1
                buf += chunk
            off = 0
            arg = {}
            for k, iport in enumerate(p.ins):
                nb = iport["allocationBytes"]
                if k in p.link_in:
                    src, spos, d = p.link_in[k]
                    tile = src.stored[spos] if d == "out" else src.stored_in[spos]
                    if tile is None:
                        tile = bytes(nb)
                else:
                    tile = buf[off:off + nb]
                    off += nb
                arg[k] = tile
                p.stored_in[k] = tile
            # deterministic exec: out[k] = sum(inputs)[k] + salt
            for k, oport in enumerate(p.outs):
                elems = oport["allocationBytes"] // (STRIDE * 2)
                acc = np.zeros(elems, dtype=np.float16)
                for ik in sorted(arg):
                    iv = lanes_to_f16(arg[ik], elems)
                    acc = (acc + iv).astype(np.float16)
                acc = (acc + salt(p.name)).astype(np.float16)
                p.stored[k] = f16_to_lanes(acc)
            out_parts = [p.stored[k] for k in range(len(p.outs))
                         if k not in p.linked_out]
            out_wire = sum(len(t) for t in out_parts)
            reply(f"OK CALL {name} 0")
            out.write(b"".join(out_parts))
            out.flush()
        else:
            reply(f"ERR unknown {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
