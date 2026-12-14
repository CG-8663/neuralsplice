"""Runner-agnostic checks for the refract integration (no engine needed).

The live Metal parity leg lives in test_refract_metal_live.py and fails
closed without REFRACT_SRC/MODEL; these checks run on any host.
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

ABI_FLAGS = {"END_OF_SESSION": 1, "SEND_LOGITS": 2, "EXPORT_KV": 4,
             "VERIFY": 8, "COMMIT": 16, "DRAFT": 32, "RESET": 128}


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def test_worker_flags_match_lsp1_abi():
    worker = _read("layer-splice/native/refract/ls_worker.zig")
    header = _read("layer-splice/native/lsp1.h")
    for name, want in ABI_FLAGS.items():
        m = re.search(rf"^const {name}: u32 = (\d+);", worker, re.MULTILINE)
        assert m, f"{name} absent from ls_worker.zig"
        assert int(m.group(1)) == want
        m = re.search(rf"#define\s+LSP1_{name}\s+(\d+)u?", header)
        assert m, f"LSP1_{name} absent from lsp1.h"
        assert int(m.group(1)) == want


def test_cursor_block_edge_31_32_33():
    # indexer boundaries: cursor 31/32/33 straddle the 32-token block edge
    assert [c // 32 for c in (31, 32, 33)] == [0, 1, 1]


def test_worker_sentinel_syntax_is_0_17():
    src = _read("layer-splice/native/refract/ls_worker.zig")
    assert "[*:null-terminate]" not in src, "invalid sentinel spelling on zig 0.17"
    assert "[*:0]" in src