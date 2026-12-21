"""Cross-lane KVQSA verification: a ParkedRoot's id-list summary must
name the same pages as the xkv wire bitset (xkv-kvqsa-bitset/1). The
composer lane cannot import xkv — the canonical surface is the
kvqsa.py subprocess CLI, so this test drives encode/verify exactly the
way a resume on another box would."""

import json
import re
import subprocess
import sys
from pathlib import Path

from hccomposer.convcache import ENTRY_OVERHEAD_BYTES, ConversationCache

KVQSA_PY = Path(__file__).resolve().parents[2] / "xkv-bridge" / "xkv" / "kvqsa.py"

N_PAGES, PAGE_TOKENS, TOP_K = 128, 16, 8


def _kvqsa(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(KVQSA_PY), *args],
                          capture_output=True, text=True)


def _encode(pages: list[int]) -> str:
    summ = {"page_tokens": PAGE_TOKENS, "n_pages": N_PAGES,
            "top_k": TOP_K, "selected": sorted(pages)}
    out = _kvqsa("encode", json.dumps(summ))
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_parked_pages_verify_against_the_wire_bitset():
    cache = ConversationCache(ENTRY_OVERHEAD_BYTES * 64)
    cache.park("sA", "d1", "apple", list(range(512)),
               kvqsa_pages=[2, 9, 40, 100], kvqsa_page_tokens=PAGE_TOKENS)
    entry = cache.lookup("sA", "d1")

    blob = _encode(list(entry.kvqsa_pages))
    verdict = _kvqsa("verify", json.dumps(list(entry.kvqsa_pages)), blob)
    assert verdict.returncode == 0, verdict.stdout
    out = json.loads(verdict.stdout)
    assert out["ok"] is True
    assert out["schema"] == "kvqsa-bitset/1"
    # resume imports the verified 4 pages, not the 512-token boundary
    assert entry.resumable_tokens == 4 * PAGE_TOKENS


def test_verify_flags_a_drifted_parked_page_set():
    # A parked root whose page ids drifted from what the wire blob says
    # must fail verification by name — a resume importing it would read
    # the wrong KV pages.
    blob = _encode([2, 9, 40, 100])
    drifted = _kvqsa("verify", json.dumps([2, 9, 40, 101]), blob)
    assert drifted.returncode == 1
    out = json.loads(drifted.stdout)
    assert out["ok"] is False
    assert out["missing_in_blob"] == [101]
    assert out["extra_in_blob"] == [100]


def test_wire_encoding_name_matches_oecp_advertisement():
    # oecp state_topology.kvqsa declares the summary wire encoding as a
    # literal in its lane — verify that literal still names the schema
    # the encoder actually emits (xkv-kvqsa-bitset/1).
    discover = (Path(__file__).resolve().parents[2]
                / "oecp" / "oecp" / "discover.py").read_text()
    declared = re.search(r'"summary_encoding":\s*"([^"]+)"', discover)
    assert declared is not None
    blob = _encode([1])
    out = json.loads(_kvqsa("verify", "[1]", blob).stdout)
    assert declared.group(1) == "xkv-" + out["schema"]
