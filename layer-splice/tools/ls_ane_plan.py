#!/usr/bin/env python3
"""ls_ane_plan: pack-dir manifests -> one flat ls_ane layer plan.

Reads mil-hwxc.h13-anec-package.v2 pack manifests (<pack>/out/manifest.json)
and emits the flat text plan native/backends/ls_ane.c replays over the
ane-session wire protocol (LOADIDX / LINK / CALL). The resolution is a
single-block, always-link port of omarchy-ane tools/qwen4/session_mlp.py
build_plan(): $-named and manifest-listed intermediates become dir-out
LINKs, identical non-intermediate input slices inside one pack become
dir-in fan-out LINKs, and the caller's --seam rules wire the cross-pack
edges (each consumer input name to the producing pack's last-program
output 0).

Usage:
    ls_ane_plan.py --packs g=mm_gate u=mm_up s=silu_mul d=mm_down \
        --seam s.gate=g s.up=u d.x=s \
        --name-prefix l0_ --out layer-0.plan

A "pack" is (prefix, dir); program session names are
<name-prefix><prefix><program index>. Wire sends carry a stride-32
packed slice of the logical fp16 block input x; wire recvs carry the
raw output surfaces, unpacked stride-32 into the logical fp16 block
output y at the recv's y_off (-1 = read and discard).
"""

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--packs", nargs="+", required=True,
                    metavar="PREFIX=DIR",
                    help="pack prefixes and dirs, e.g. g=mm_gate u=mm_up")
    ap.add_argument("--seam", nargs="*", default=[], metavar="PACK.IN=SRCPACK",
                    help="cross-pack edge: inputs named IN in pack PACK take a "
                         "dir-out link from SRCPACK's last program output 0")
    ap.add_argument("--name-prefix", default="",
                    help="prepended to every session name (unique per layer)")
    ap.add_argument("--x-elems", type=int, required=True,
                    help="logical fp16 elements of the block input x")
    ap.add_argument("--out", required=True, help="plan file to write")
    args = ap.parse_args()

    packs = []
    for spec in args.packs:
        pre, _, d = spec.partition("=")
        od = os.path.join(d, "out")
        man = json.load(open(os.path.join(od, "manifest.json")))
        packs.append((pre, man, od))

    seams = []
    for spec in args.seam:
        lhs, _, src = spec.partition("=")
        cpre, _, iname = lhs.partition(".")
        if not cpre or not iname or not src:
            raise SystemExit(f"bad --seam {spec}: want PACK.IN=SRCPACK")
        seams.append((cpre, iname, src))

    npf = args.name_prefix
    last = {pre: len(man["programs"]) - 1 for pre, man, _ in packs}

    # Resolve each seam to (cons_pack, cons_prog, cons_in_pos,
    # src_name, src_out_pos); the src name needs the src pack's last
    # program index, so collect per-pack program names first.
    cross_at = set()
    cross = []
    pre_of = {pre: pre for pre, _m, _o in packs}
    for cpre, iname, srcpre in seams:
        if srcpre not in pre_of:
            raise SystemExit(f"--seam {cpre}.{iname}={srcpre}: "
                             f"unknown src pack {srcpre}")
        hit = False
        for pre, man, _od in packs:
            if pre != cpre:
                continue
            for i, p in enumerate(man["programs"]):
                for k, inp in enumerate(p["inputs"]):
                    if inp["name"] == iname:
                        cross.append((pre, i, k,
                                      f"{npf}{srcpre}{last[srcpre]}", 0))
                        cross_at.add((pre, i, k))
                        hit = True
        if not hit:
            raise SystemExit(f"--seam {cpre}.{iname}={srcpre}: "
                             f"no input named {iname} in pack {cpre}")

    loads, links, calls = [], [], []
    for pre, man, od in packs:
        progs = man["programs"]
        order = man.get("dispatchPlan", list(range(len(progs))))
        inames = set(man.get("intermediates", []))
        tensor_src = {}
        for i, p in enumerate(progs):
            for k, o in enumerate(p["outputs"]):
                tensor_src[o["name"]] = (i, k)

        def is_inter(t):
            return t.startswith("$") or t in inames

        edges = []
        for i in order:
            for k, inp in enumerate(progs[i]["inputs"]):
                t = inp["name"]
                # An input whose name matches an earlier program's
                # output in this pack is a chained surface, whether or
                # not the manifest's intermediates list declares it.
                if t in tensor_src and tensor_src[t][0] != i:
                    si, spos = tensor_src[t]
                    edges.append((i, k, si, spos))

        linked_in = {i: set() for i in order}
        linked_out = {i: set() for i in order}
        for ci, k, si, spos in edges:
            linked_in[ci].add(k)
            linked_out[si].add(spos)
        for cp, ci, k, sname, spos in cross:
            if cp == pre:
                linked_in[ci].add(k)

        in_edges = []
        first_in = {}
        for i in order:
            for k, inp in enumerate(progs[i]["inputs"]):
                t = inp["name"]
                if (is_inter(t) or k in linked_in[i]
                        or (pre, i, k) in cross_at):
                    continue
                sl = inp.get("slice") or {}
                key = (t, sl.get("elementOffset"),
                       sl.get("elementCount"))
                if key in first_in:
                    si, spos = first_in[key]
                    in_edges.append((i, k, si, spos))
                    linked_in[i].add(k)
                else:
                    first_in[key] = (i, k)

        for cp, ci, k, sname, spos in cross:
            if cp == pre:
                links.append((f"{npf}{pre}{ci}", k, sname, "out", spos))

        for i in order:
            p = progs[i]
            name = f"{npf}{pre}{i}"
            ins, outs = p["inputs"], p["outputs"]
            for ci, k, si, spos in edges:
                if ci == i:
                    links.append((name, k, f"{npf}{pre}{si}", "out",
                                  spos))
            for ci, k, si, spos in in_edges:
                if ci == i:
                    links.append((name, k, f"{npf}{pre}{si}", "in",
                                  spos))
            ins_csv = ",".join(str(k) for k in range(len(ins))) or "0"
            outs_csv = ",".join(str(k) for k in range(len(outs))) or "0"
            loads.append((name, os.path.join(od, p["file"]),
                          ins_csv, outs_csv))
            sends, recvs = [], []
            for k, inp in enumerate(ins):
                if k in linked_in[i]:
                    continue
                t = inp["name"]
                if is_inter(t) or (pre, i, k) in cross_at:
                    raise SystemExit(
                        f"{name} input {k} ({t}) unresolved: "
                        "intermediate/cross edge missing a link")
                sl = inp.get("slice") or {}
                sends.append((k, sl.get("elementOffset", 0),
                              sl.get("elementCount",
                                     inp["allocationBytes"] // 64),
                              inp["allocationBytes"]))
            for k, o in enumerate(outs):
                if k not in linked_out[i]:
                    recvs.append((k, o["allocationBytes"],
                                  o.get("slice", {}).get(
                                      "elementOffset", -1)))
            calls.append((name, sends, recvs))

    # Producer outputs named by dir-out links leave the wire, so their
    # owner's recvs must not expect them. A dir-in link's spos is the
    # producer's INPUT position and strips nothing.
    linked_by_name = {}
    for cons, _k, sname, d, spos in links:
        if d == "out":
            linked_by_name.setdefault(sname, set()).add(spos)
    calls = [(n, s,
              [(pos, b, yo) for pos, b, yo in r
               if pos not in linked_by_name.get(n, set())])
             for n, s, r in calls]

    # Assign y offsets: from the output's own slice elementOffset when
    # present, else append in call order (each 32768B tile = 512 halves).
    y_elems = 0
    fixed_calls = []
    for name, sends, recvs in calls:
        out_recvs = []
        for pos, b, yo in recvs:
            cnt = b // 64  # stride-32 surface: one half per 64B lane
            if yo < 0:
                yo = y_elems
            y_elems = max(y_elems, yo + cnt)
            out_recvs.append((pos, b, yo, cnt))
        fixed_calls.append((name, sends, out_recvs))
    calls = fixed_calls

    with open(args.out, "w") as f:
        f.write(f"# ls_ane plan, generated by ls_ane_plan.py\n")
        f.write(f"v 1\nx_elems {args.x_elems}\ny_elems {y_elems}\n")
        for name, path, ins_csv, outs_csv in loads:
            f.write(f"load {name} {path} {ins_csv} {outs_csv}\n")
        for cons, k, s, d, sp in links:
            f.write(f"link {cons} {k} {s} {d} {sp}\n")
        for name, sends, recvs in calls:
            f.write(f"call {name}\n")
            for pos, off, cnt, b in sends:
                f.write(f"  send {pos} {off} {cnt} s32 {b}\n")
            for pos, b, yo, cnt in recvs:
                f.write(f"  recv {pos} {yo} {b} s32 {cnt}\n")
    print(f"wrote {args.out}: {len(loads)} loads, {len(links)} links, "
          f"{len(calls)} calls, x={args.x_elems} y={y_elems}")


if __name__ == "__main__":
    main()
