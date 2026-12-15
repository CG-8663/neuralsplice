#!/usr/bin/env python3
"""Tests for ls_ane_plan.py dir-in link emission and the ane_session_mock
dir-in link semantics (the shared tile is the producer's consumed input,
not an output port).

Run: python3 -m unittest test_ls_ane_plan -v   (from layer-splice/tools/)
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ane_session_mock as mock

TOOLS = os.path.dirname(os.path.abspath(__file__))
STRIDE = 32


def write_pack(root, name, programs):
    """programs: [(fname, ins, outs)]; io entries are (name, count, slice)."""
    od = os.path.join(root, name, "out")
    os.makedirs(od, exist_ok=True)
    man = {"programs": [], "intermediates": []}
    for fname, ins, outs in programs:
        with open(os.path.join(od, fname), "wb") as f:
            f.write(b"\0" * 16)
        prog = {"file": fname, "inputs": [], "outputs": []}
        for n, c, sl in ins + outs:
            io = {"name": n, "allocationBytes": c * STRIDE * 2}
            if sl:
                io["slice"] = sl
            (prog["inputs"] if (n, c, sl) in ins else prog["outputs"]).append(io)
        man["programs"].append(prog)
    with open(os.path.join(od, "manifest.json"), "w") as f:
        json.dump(man, f)
    return os.path.join(root, name)


def gen_plan(tmp, packs, extra=()):
    plan = os.path.join(tmp, "l0.plan")
    r = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "ls_ane_plan.py"),
         "--packs", *[f"{p}={d}" for p, d in packs],
         "--x-elems", "128", "--out", plan, *extra],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(r.stderr or r.stdout)
    return plan


def sl(off, cnt):
    return dict(elementOffset=off, elementCount=cnt,
                physicalElements=cnt, tensor="x")


class TestDirInLinks(unittest.TestCase):
    def test_in_link_spos_is_producer_input_position(self):
        """An identical input slice in one pack must emit a dir-in link to
        the first consumer's INPUT position."""
        with tempfile.TemporaryDirectory() as d:
            t = write_pack(d, "tp", [
                ("program-0.anec",
                 [("x", 64, sl(0, 64)), ("w", 64, sl(0, 64))],
                 [("$p.o0", 64, None), ("emit0", 64, sl(0, 64))]),
                ("program-1.anec",
                 [("$p.o0", 64, None), ("w", 64, sl(0, 64))],
                 [("emit1", 64, sl(64, 64))]),
            ])
            plan = gen_plan(d, [("t", t)])
            lines = plan and open(plan).read().splitlines()
            self.assertIn("link t1 1 t0 in 1", lines)

    def test_in_link_does_not_strip_producer_emit_recv(self):
        """Regression: a dir-in link's spos is an input position; it must
        not remove the producer's wire recv at that (output) index."""
        with tempfile.TemporaryDirectory() as d:
            t = write_pack(d, "tp", [
                ("program-0.anec",
                 [("x", 64, sl(0, 64)), ("w", 64, sl(0, 64))],
                 [("$p.o0", 64, None), ("emit0", 64, sl(0, 64))]),
                ("program-1.anec",
                 [("$p.o0", 64, None), ("w", 64, sl(0, 64))],
                 [("emit1", 64, sl(64, 64))]),
            ])
            plan = gen_plan(d, [("t", t)])
            lines = open(plan).read().splitlines()
            i0 = lines.index("call t0")
            block = [l for l in lines[i0 + 1:] if l.startswith("  ")]
            self.assertIn("  recv 1 0 4096 s32 64", block)


class TestMockDirIn(unittest.TestCase):
    """Drive ane_session_mock over pipes: a dir-in linked input must carry
    the bytes the producer consumed on that input position."""

    def _session(self, progs, anec_dir):
        p = subprocess.Popen(
            [sys.executable, os.path.join(TOOLS, "ane_session_mock.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        for name, prog_file in progs:
            anec = os.path.join(anec_dir, "out", prog_file)
            p.stdin.write(f"LOADIDX {name} {anec} 0 0\n".encode())
            p.stdin.flush()
            self.assertTrue(p.stdout.readline().startswith(b"OK LOADIDX"), name)
        return p

    def _call(self, p, name, wire_tiles):
        p.stdin.write(f"CALL {name}\n".encode())
        p.stdin.flush()
        for t in wire_tiles:
            p.stdin.write(t)
        p.stdin.flush()
        line = p.stdout.readline()
        self.assertTrue(line.startswith(b"OK CALL"), line)
        return line

    def test_dir_in_delivers_consumed_input_tile(self):
        with tempfile.TemporaryDirectory() as d:
            t = write_pack(d, "tp", [
                ("program-0.anec", [("x", 64, sl(0, 64))], [("o", 64, None)]),
                ("program-1.anec", [("x", 64, sl(0, 64))], [("o2", 64, None)]),
            ])
            vals = np.arange(64, dtype=np.float16)
            tile = mock.f16_to_lanes(vals)
            p = self._session([("g0", "program-0.anec"),
                               ("g1", "program-1.anec")], t)
            try:
                p.stdin.write(b"LINK g1 0 g0 in 0\n")
                p.stdin.flush()
                self.assertTrue(p.stdout.readline().startswith(b"OK LINK"))
                self._call(p, "g0", [tile])
                r0 = p.stdout.read(64 * STRIDE * 2)
                np.testing.assert_array_equal(
                    mock.lanes_to_f16(r0, 64), vals + mock.salt("g0"))
                # g1's only input is linked: zero wire bytes are read
                self._call(p, "g1", [])
                r1 = p.stdout.read(64 * STRIDE * 2)
                np.testing.assert_array_equal(
                    mock.lanes_to_f16(r1, 64), vals + mock.salt("g1"))
            finally:
                p.kill()
                p.wait()

    def test_dir_in_rejects_bad_spos(self):
        with tempfile.TemporaryDirectory() as d:
            t = write_pack(d, "tp", [
                ("program-0.anec", [("x", 64, sl(0, 64))], [("o", 64, None)]),
                ("program-1.anec", [("x", 64, sl(0, 64))], [("o2", 64, None)]),
            ])
            p = self._session([("g0", "program-0.anec"),
                               ("g1", "program-1.anec")], t)
            try:
                p.stdin.write(b"LINK g1 0 g0 in 3\n")
                p.stdin.flush()
                self.assertTrue(p.stdout.readline().startswith(b"ERR LINK"))
            finally:
                p.kill()
                p.wait()


if __name__ == "__main__":
    unittest.main()
