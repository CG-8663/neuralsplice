"""OECP-1 canonical tokenizer fingerprint (SPEC.md section 3.2).

SHA-256 over the little-endian byte stream
``u32(vocab_size) || u32(len(eos)) || sorted_eos (u32[]) ||
u32(len(probe)) || probe_token_ids (u32[])``, encoded as the first 8
digest bytes little-endian unsigned 64-bit hex (``0x...``).
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

_GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING, _GGUF_ARRAY = 8, 9


def compute_vocab_fingerprint(
    vocab_size: int,
    eos_token_ids: list[int] | tuple[int, ...],
    probe_token_ids: list[int] | tuple[int, ...],
) -> str:
    eos_sorted = sorted(int(e) for e in eos_token_ids)
    probe = [int(t) for t in probe_token_ids]
    buf = bytearray()
    buf += struct.pack("<II", int(vocab_size), len(eos_sorted))
    buf += struct.pack(f"<{len(eos_sorted)}I", *eos_sorted) if eos_sorted else b""
    buf += struct.pack("<I", len(probe))
    buf += struct.pack(f"<{len(probe)}I", *probe) if probe else b""
    digest_u64 = int.from_bytes(hashlib.sha256(buf).digest()[:8], "little")
    return f"0x{digest_u64:016x}"


def _read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype == _GGUF_STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    if vtype == _GGUF_ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if etype == _GGUF_STRING:
            return [f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace") for _ in range(count)]
        size = _GGUF_VALUE_SIZES[etype]
        return _read_typed_array(f, etype, count, size)
    size = _GGUF_VALUE_SIZES[vtype]
    raw = f.read(size)
    return _decode_scalar(vtype, raw)


def _read_typed_array(f: Any, etype: int, count: int, size: int) -> list[Any]:
    # Arrays of strings are handled by the caller; numeric arrays are read raw.
    return [
        struct.unpack(
            "<" + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[etype],
            f.read(size),
        )[0]
        for _ in range(count)
    ]


def _decode_scalar(vtype: int, raw: bytes) -> Any:
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[vtype]
    return struct.unpack(fmt, raw)[0]


def read_gguf_metadata(path: str | Path, wanted: set[str] | None = None) -> dict[str, Any]:
    """Parse the GGUF header metadata of the first shard of a (possibly split) model.

    Only metadata key/values are read; tensor data is never touched, so this
    is cheap even on a multi-hundred-GB file. ``wanted`` limits which keys
    are decoded; ``None`` decodes all (token arrays can be large).
    """
    meta: dict[str, Any] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        _version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        for _ in range(kv_count):
            (klen,) = struct.unpack("<Q", f.read(8))
            key = f.read(klen).decode("utf-8", "replace")
            (vtype,) = struct.unpack("<I", f.read(4))
            if wanted is not None and key not in wanted:
                _skip_gguf_value(f, vtype)
                continue
            meta[key] = _read_gguf_value(f, vtype)
    return meta


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype == _GGUF_STRING:
        f.read(struct.unpack("<Q", f.read(8))[0])
        return
    if vtype == _GGUF_ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if etype == _GGUF_STRING:
            for _ in range(count):
                f.read(struct.unpack("<Q", f.read(8))[0])
        else:
            f.read(_GGUF_VALUE_SIZES[etype] * count)
        return
    f.read(_GGUF_VALUE_SIZES[vtype])


def gguf_model_facts(model_path: str | Path) -> dict[str, Any]:
    """Extract the facts OECP L0 needs from a local GGUF: vocab size, EOS ids,
    architecture. Returns {} keys that are absent rather than raising."""
    wanted = {
        "general.architecture",
        "general.name",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.padding_token_id",
    }
    try:
        meta = read_gguf_metadata(model_path, wanted)
    except (OSError, ValueError, struct.error):
        return {}
    facts: dict[str, Any] = {}
    arch = meta.get("general.architecture")
    if isinstance(arch, str):
        facts["architecture"] = arch
    name = meta.get("general.name")
    if isinstance(name, str):
        facts["general_name"] = name
    tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tokens, list):
        facts["vocab_size"] = len(tokens)
    eos = meta.get("tokenizer.ggml.eos_token_id")
    if isinstance(eos, int):
        facts["eos_token_ids"] = [eos]
    bos = meta.get("tokenizer.ggml.bos_token_id")
    if isinstance(bos, int):
        facts["bos_token_id"] = bos
    pad = meta.get("tokenizer.ggml.padding_token_id")
    if isinstance(pad, int):
        facts["padding_token_id"] = pad
    return facts


def gguf_attention_facts(model_path: str | Path) -> dict[str, Any]:
    """Hybrid SWA/global mask facts for OECP state_topology.kvqsa
    (#15780): sliding window, global-layer pattern, block count. Two
    targeted header reads — tensor data is never touched, and absent
    keys stay absent rather than guessed."""
    try:
        arch_meta = read_gguf_metadata(model_path, {"general.architecture"})
    except (OSError, ValueError, struct.error):
        return {}
    arch = arch_meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return {}
    wanted = {
        f"{arch}.block_count",
        f"{arch}.attention.sliding_window",
        f"{arch}.attention.sliding_window_pattern",
    }
    try:
        meta = read_gguf_metadata(model_path, wanted)
    except (OSError, ValueError, struct.error):
        return {}
    facts: dict[str, Any] = {"architecture": arch}
    n_layer = meta.get(f"{arch}.block_count")
    if isinstance(n_layer, int) and not isinstance(n_layer, bool) and n_layer > 0:
        facts["n_layer"] = n_layer
    window = meta.get(f"{arch}.attention.sliding_window")
    if isinstance(window, int) and not isinstance(window, bool) and window > 0:
        facts["sliding_window"] = window
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    if isinstance(pattern, int) and not isinstance(pattern, bool) and pattern > 0:
        facts["sliding_window_pattern"] = pattern
    return facts
