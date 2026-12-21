import struct

import pytest

from oecp.fingerprint import compute_vocab_fingerprint, gguf_attention_facts, gguf_model_facts, read_gguf_metadata


def test_fingerprint_golden_vector():
    # vocab_size=10, eos=[2,5] (sorted), probe=[1,2,3]; expected value computed
    # independently from SPEC.md section 3.2 byte layout.
    assert compute_vocab_fingerprint(10, [5, 2], [1, 2, 3]) == "0x2959710e7f7e7c8a"


def test_fingerprint_eos_order_irrelevant():
    assert compute_vocab_fingerprint(10, [2, 5], [1, 2, 3]) == compute_vocab_fingerprint(10, [5, 2], [1, 2, 3])


def _gguf_bytes() -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 0, 4)  # version, tensor_count, kv_count

    def kv_string(key: str, value: str) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)
        out.extend(struct.pack("<I", 8))
        vb = value.encode()
        out.extend(struct.pack("<Q", len(vb)) + vb)

    def kv_u32(key: str, value: int) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)
        out.extend(struct.pack("<II", 4, value))

    def kv_string_array(key: str, values: list[str]) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)
        out.extend(struct.pack("<IIQ", 9, 8, len(values)))
        for v in values:
            vb = v.encode()
            out.extend(struct.pack("<Q", len(vb)) + vb)

    kv_string("general.architecture", "qwen3")
    kv_string_array("tokenizer.ggml.tokens", ["<unk>", "a", "b", "c"])
    kv_u32("tokenizer.ggml.eos_token_id", 2)
    kv_u32("tokenizer.ggml.bos_token_id", 1)
    return bytes(out)


def test_read_gguf_metadata(tmp_path):
    p = tmp_path / "tiny.gguf"
    p.write_bytes(_gguf_bytes())
    meta = read_gguf_metadata(p)
    assert meta["general.architecture"] == "qwen3"
    assert meta["tokenizer.ggml.tokens"] == ["<unk>", "a", "b", "c"]
    assert meta["tokenizer.ggml.eos_token_id"] == 2


def test_gguf_model_facts(tmp_path):
    p = tmp_path / "tiny.gguf"
    p.write_bytes(_gguf_bytes())
    facts = gguf_model_facts(p)
    assert facts["architecture"] == "qwen3"
    assert facts["vocab_size"] == 4
    assert facts["eos_token_ids"] == [2]
    assert facts["bos_token_id"] == 1


def test_gguf_model_facts_non_gguf(tmp_path):
    p = tmp_path / "not.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 64)
    assert gguf_model_facts(p) == {}


def test_gguf_model_facts_missing_file(tmp_path):
    assert gguf_model_facts(tmp_path / "absent.gguf") == {}


def test_read_gguf_metadata_rejects_non_gguf(tmp_path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"XXXX")
    with pytest.raises(ValueError):
        read_gguf_metadata(p)


def _gguf_hybrid_bytes() -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 0, 4)  # version, tensor_count, kv_count

    def kv_string(key: str, value: str) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)
        out.extend(struct.pack("<I", 8))
        vb = value.encode()
        out.extend(struct.pack("<Q", len(vb)) + vb)

    def kv_u32(key: str, value: int) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)
        out.extend(struct.pack("<II", 4, value))

    kv_string("general.architecture", "gemma3")
    kv_u32("gemma3.block_count", 34)
    kv_u32("gemma3.attention.sliding_window", 1024)
    kv_u32("gemma3.attention.sliding_window_pattern", 6)
    return bytes(out)


def test_gguf_attention_facts_reads_the_hybrid_mask(tmp_path):
    p = tmp_path / "hybrid.gguf"
    p.write_bytes(_gguf_hybrid_bytes())
    facts = gguf_attention_facts(p)
    assert facts == {
        "architecture": "gemma3",
        "n_layer": 34,
        "sliding_window": 1024,
        "sliding_window_pattern": 6,
    }


def test_gguf_attention_facts_dense_and_missing(tmp_path):
    p = tmp_path / "dense.gguf"
    p.write_bytes(_gguf_bytes())  # qwen3, no attention keys
    assert gguf_attention_facts(p) == {"architecture": "qwen3"}
    assert gguf_attention_facts(tmp_path / "absent.gguf") == {}
    non = tmp_path / "not.gguf"
    non.write_bytes(b"NOPE")
    assert gguf_attention_facts(non) == {}
