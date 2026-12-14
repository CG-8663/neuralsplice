"""Live raw-ID gate for the full-pack ANE chain.

Missing ANE_SRC or MODEL fails. A skip is not a pass. This file does not
claim a result it did not compute.
"""

from __future__ import annotations

import os

import pytest

from layersplice.worker_ane_full import Refuse, greedy_ids, load_upstream


def test_live_raw_id_parity():
    ane = os.environ.get("ANE_SRC")
    model = os.environ.get("MODEL")
    if not ane or not model:
        pytest.fail("ANE_SRC and MODEL are required; missing inputs are a failure")
    try:
        h13, dec = load_upstream(ane)
    except Refuse as exc:
        pytest.fail(str(exc))
    if not hasattr(h13, "decode_prompt") or not hasattr(h13, "H13Decoder"):
        pytest.fail("upstream decoder is missing decode_prompt or H13Decoder")
    pkg = os.environ.get("ANE_PKG")
    lib = os.environ.get("ANE_LIB")
    manifest = os.environ.get("ANE_MANIFEST")
    if not pkg or not lib or not manifest:
        pytest.fail("ANE_PKG, ANE_LIB and ANE_MANIFEST are required")
    # The live comparison is the untouched upstream loop against greedy_ids
    # on a second decoder. This host must supply the package. A missing
    # device raises inside H13Decoder and fails the test.
    args = type("A", (), {"no_state_worker": True})()
    import json
    from pathlib import Path
    man = json.loads(Path(manifest).read_text())
    first = h13.H13Decoder(args, man, pkg, lib)
    second = h13.H13Decoder(args, man, pkg, lib)
    try:
        embed, head, (dh, rotary, base) = dec.load_head(model)
        cos, sin = dec.rope_tables(first.max_len, dh, rotary, base)
        prompt = {"prompt_token_ids": [1, 2, 3], "id": "live"}
        ref = h13.decode_prompt(first, prompt, 4, cos, sin, embed, head)
        got, execs = greedy_ids(second, prompt["prompt_token_ids"], 4, cos, sin, embed, head)
        assert got == ref["tokens"]
        assert execs == [len(second.progs)] * len(got)
    finally:
        first.close()
        second.close()
