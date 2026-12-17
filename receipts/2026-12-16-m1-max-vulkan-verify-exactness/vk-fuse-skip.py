#!/usr/bin/env python3
"""Scratch edit: with LS_VK_VERIFY=1 the chain fusions skip verify-row nodes (2-9 rows); single-row decode keeps them."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
old = "        if (!ctx->device->disable_fusion) {\n            uint32_t num_adds = ggml_vk_fuse_multi_add(ctx, cgraph, i);"
new = ("        if (!ctx->device->disable_fusion &&\n"
       "            !(ggml_vk_splice_verify() && cgraph->nodes[i]->ne[1] > 1 && cgraph->nodes[i]->ne[1] <= 9)) {\n"
       "            uint32_t num_adds = ggml_vk_fuse_multi_add(ctx, cgraph, i);")
if new in s:
    print("ALREADY_APPLIED"); sys.exit(0)
assert s.count(old) == 1, "fusion chain anchor"
p.write_text(s.replace(old, new))
print("APPLIED")
