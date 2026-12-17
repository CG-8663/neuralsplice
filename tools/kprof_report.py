#!/usr/bin/env python3
"""Aggregate libkprof JSON files (tools/cupti_kprof.cpp) into per-arm kernel-share tables.

Usage: kprof_report.py DIR   (reads DIR/kprof-A-*.json plain and DIR/kprof-B-*.json managed)
CUPTI returns mangled kernel names; the ggml_type enum values below are llama.cpp's.
"""
import collections
import glob
import json
import re
import sys

GGML_TYPE = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
             16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S"}

RULES = [  # (regex on the mangled name, label builder)
    (r"mul_mat_vec_qIL9ggml_type(\d+)ELi(\d+)", lambda m: f"mmvq {GGML_TYPE.get(int(m[1]), 't' + m[1])} ncols={m[2]}"),
    (r"mul_mat_vec_fI", lambda m: "mmvf (GEMV f32/f16)"),
    (r"quantize_q8_1", lambda m: "quantize_q8_1"),
    (r"flash_attn_ext_f16ILi(\d+)ELi\d+ELi(\d+)", lambda m: f"fattn_f16 D={m[1]} ncols={m[2]}"),
    (r"flash_attn_ext_vecILi(\d+)ELi(\d+)", lambda m: f"fattn_vec D={m[1]} ncols={m[2]}"),
    (r"flash_attn_stream_k_fixup", lambda m: "fattn_stream_k_fixup"),
    (r"flash_attn", lambda m: "fattn_other"),
    (r"gated_delta_net", lambda m: "delta-net (gated_delta_net)"),
    (r"ssm_conv|ssm_scan", lambda m: "ssm"),
    (r"rms_norm", lambda m: "rms_norm"),
    (r"mul_mat_q", lambda m: "mmq (batched)"),
    (r"k_get_rows|mul_mat_id|get_rows", lambda m: "moe_id/get_rows"),
    (r"rope", lambda m: "rope"),
    (r"bin_bcast", lambda m: "bin_bcast (add/mul)"),
    (r"unary|silu|swiglu|glu|gelu", lambda m: "unary/glu"),
    (r"soft_max|topk|argsort", lambda m: "softmax/topk"),
    (r"cpy|dup|concat", lambda m: "copy/concat"),
]


def family(name):
    for pat, label in RULES:
        m = re.search(pat, name)
        if m:
            return label(m)
    return "other"


def load(paths):
    agg = collections.defaultdict(lambda: [0, 0, 0])  # launches, ns, regs
    total_ns = total_n = window = 0
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        total_ns += d["total_kernel_ns"]
        total_n += d["total_kernels"]
        window += d["window_ns"]
        for k in d["kernels"]:
            a = agg[family(k["name"])]
            a[0] += k["n"]
            a[1] += k["ns"]
            a[2] = max(a[2], k["reg"])
    return agg, total_ns, total_n, window


def table(label, paths, top=16):
    agg, tot, n, win = load(paths)
    if not tot:
        return f"### {label}: no data ({len(paths)} files)\n"
    head = (f"### {label} ({len(paths)} worker runs; {n} kernels, {tot / 1e6:.1f} ms GPU kernel time, "
            f"{win / 1e6:.1f} ms summed window, {100 * tot / win:.0f}% GPU-busy)")
    rows = ["| kernel family | share | time (ms) | launches | us/launch | regs |", "|---|---:|---:|---:|---:|---:|"]
    for fam, (cnt, ns, reg) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
        rows.append(f"| {fam} | {100 * ns / tot:.1f}% | {ns / 1e6:.2f} | {cnt} | {ns / cnt / 1e3:.1f} | {reg} |")
    return "\n".join([head, ""] + rows) + "\n"


if __name__ == "__main__":
    base = sys.argv[1]
    # Optional second argument names the managed arm's drafter and K; the default is the 5060 Ti receipt's.
    managed = sys.argv[2] if len(sys.argv) > 2 else "ngram-simple, K=3"
    for arm, label in (("A", "A plain decode"), ("B", f"B managed split-VERIFY ({managed})")):
        print(table(label, sorted(glob.glob(f"{base}/kprof-{arm}-*.json"))))
