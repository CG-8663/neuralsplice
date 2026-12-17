#!/usr/bin/env python3
"""Scratch edit of llama-v/ggml/src/ggml-vulkan/ggml-vulkan.cpp: per-query flash attention for verify rows (LS_VK_VERIFY=1)."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
if "ggml_vk_splice_verify_rows" in s:
    print("ALREADY_APPLIED"); sys.exit(0)

helpers = '''// NeuralSplice split VERIFY: a 2-9 row verify batch must reduce like serial single-row decode.
static bool ggml_vk_splice_verify() {
    static const bool on = getenv("LS_VK_VERIFY") && strcmp(getenv("LS_VK_VERIFY"), "1") == 0;
    return on;
}
static void ggml_vk_splice_row(ggml_tensor & t, size_t bytes) {
    t.data = (char *) t.data + bytes;  // ggml keeps data == view_src->data + view_offs
    if (t.view_src) t.view_offs += bytes;
}
static bool ggml_vk_splice_verify_rows(const ggml_tensor * node) {
    const ggml_tensor * q = node->src[0], * mask = node->src[3];
    return ggml_vk_splice_verify() && q->ne[1] > 1 && q->ne[1] <= 9 && q->ne[3] == 1 && mask && mask->ne[1] >= q->ne[1] &&
           mask->ne[2] == 1 && mask->ne[3] == 1 && !ggml_flash_attn_ext_bias_is_indexed(node);
}

'''
anchor = "void ggml_vk_flash_attn(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * q,"
assert s.count(anchor) == 1, "flash_attn anchor"
s = s.replace(anchor, helpers + anchor)

call = "        ggml_vk_flash_attn(ctx, compute_ctx, src0, src1, src2, src3, node->src[4], node);\n"
assert s.count(call) == 1, "call site"
split = '''        if (ggml_vk_splice_verify_rows(node)) {
            // Each query row runs the kernel a single-row decode picks; K/V stay shared.
            for (int64_t i = 0; i < src0->ne[1]; ++i) {
                ggml_tensor q = *src0, m = *src3, out = *node;
                ggml_vk_splice_row(q, i * src0->nb[1]);
                ggml_vk_splice_row(m, i * src3->nb[1]);
                ggml_vk_splice_row(out, i * node->nb[2]);
                q.ne[1] = m.ne[1] = out.ne[2] = 1;
                out.src[0] = &q;
                out.src[3] = &m;
                ggml_vk_flash_attn(ctx, compute_ctx, &q, src1, src2, &m, node->src[4], &out);
            }
            break;
        }
'''
s = s.replace(call, split + call)
p.write_text(s)
print("APPLIED")
