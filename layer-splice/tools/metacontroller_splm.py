"""SPLM metacontroller weight blob — Python codec.

Exact mirror of native/splice-core/src/splm.zig. Layout (little-endian):

  offset  size  field
  0       4     magic "SPLM"
  4       4     u32 version (=1)
  8       4     u32 in_dim      (features + one-hot action slots)
  12      4     u32 hidden_dim
  16      4     u32 out_dim     (1 = reward score)
  20      4     u32 dtype       (0=f32, 1=f16 weights on disk)
  24      4     u32 raw_feat_dim (leading inputs normalized; 0=none)
  28      4     u32 flags       (bit0: has_norm block appended;
                             bit1: `reserved` carries the oracle-covered
                             action bitmask, bit a = action a covered)
  32      4     u32 header_size (=40)
  36      4     reserved / action_mask (0 unless flags bit1 set)
  40      ...   W1 hidden*in_dim | b1 hidden | W2 out*hidden | b2 out
                (dtype-sized, row-major)
  then, if flags&1: mean[raw_feat_dim] f32 | std[raw_feat_dim] f32

Forward pass (Zig): h = relu(W1 @ x + b1); y = W2 @ h + b2, after
normalizing x[0:raw_feat_dim] by (x - mean) / std.
"""

import struct

import numpy as np

MAGIC = b"SPLM"
VERSION = 1
HEADER_SIZE = 40
FLAG_HAS_NORM = 1
MAX_IN = 128
MAX_HIDDEN = 256
MAX_OUT = 32
F32_MIN_NORMAL = float(np.finfo(np.float32).tiny)
FLAG_HAS_ACTION_MASK = 2


def save(path, w1, b1, w2, b2, raw_feat_dim=0, mean=None, std=None, dtype=np.float32,
         action_mask=None):
    """Write an SPLM v1 blob. dtype np.float32 or np.float16.

    action_mask: bitmask of oracle-covered action ids (bit a = action a
    covered by a training episode). When set, the Zig argmax never selects
    an uncovered action - the Gap-1 uncovered-extrapolation guard."""
    w1 = np.asarray(w1, dtype=dtype)
    b1 = np.asarray(b1, dtype=dtype)
    w2 = np.asarray(w2, dtype=dtype)
    b2 = np.asarray(b2, dtype=dtype)
    hidden, in_dim = w1.shape
    out_dim = w2.shape[0]
    dt = 1 if dtype == np.float16 else 0
    has_norm = mean is not None and std is not None and raw_feat_dim > 0
    flags = FLAG_HAS_NORM if has_norm else 0
    if action_mask is not None:
        flags |= FLAG_HAS_ACTION_MASK
    hdr = struct.pack(
        "<4s9I", MAGIC, VERSION, in_dim, hidden, out_dim, dt,
        raw_feat_dim if has_norm else 0, flags, HEADER_SIZE,
        action_mask if action_mask is not None else 0,
    )
    body = w1.tobytes() + b1.tobytes() + w2.tobytes() + b2.tobytes()
    if has_norm:
        body += np.asarray(mean, dtype=np.float32).tobytes()
        body += np.asarray(std, dtype=np.float32).tobytes()
    with open(path, "wb") as f:
        f.write(hdr + body)


def load(path):
    """Load an SPLM blob -> dict of f32 arrays + dims. Mirrors splm.zig."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER_SIZE:
        raise ValueError("truncated")
    magic, version, in_dim, hidden, out_dim, dt, raw_feat_dim, flags, hsz, action_mask = struct.unpack(
        "<4s9I", data[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise ValueError("bad magic")
    if version != VERSION:
        raise ValueError("unsupported version")
    if hsz != HEADER_SIZE:
        raise ValueError("bad header")
    if in_dim == 0 or hidden == 0 or out_dim == 0:
        raise ValueError("bad dims")
    if in_dim > MAX_IN or hidden > MAX_HIDDEN or out_dim > MAX_OUT or raw_feat_dim > in_dim:
        raise ValueError("bad dims")
    if dt > 1:
        raise ValueError("bad dtype")
    npdt = np.float16 if dt == 1 else np.float32
    esz = np.dtype(npdt).itemsize
    if len(data) < HEADER_SIZE + esz * (hidden * in_dim + hidden + out_dim * hidden + out_dim):
        raise ValueError("truncated")
    off = HEADER_SIZE

    def take(n):
        nonlocal off
        a = np.frombuffer(data[off : off + n * esz], dtype=npdt).astype(np.float32)
        off += n * esz
        return a

    w1 = take(hidden * in_dim).reshape(hidden, in_dim)
    b1 = take(hidden)
    w2 = take(out_dim * hidden).reshape(out_dim, hidden)
    b2 = take(out_dim)
    mean = istd = None
    if flags & FLAG_HAS_NORM and raw_feat_dim > 0:
        if len(data) < off + 8 * raw_feat_dim:
            raise ValueError("truncated")
        mean = np.frombuffer(data[off : off + 4 * raw_feat_dim], np.float32).copy()
        std = np.frombuffer(data[off + 4 * raw_feat_dim : off + 8 * raw_feat_dim], np.float32).copy()
        if (not np.isfinite(mean).all() or not np.isfinite(std).all()
                or (std < 0).any() or ((std != 0) & (std < F32_MIN_NORMAL)).any()):
            raise ValueError("bad norm block")
        istd = np.divide(1.0, std, out=np.ones_like(std), where=std != 0)
    return {
        "w1": w1, "b1": b1, "w2": w2, "b2": b2,
        "in_dim": in_dim, "hidden_dim": hidden, "out_dim": out_dim,
        "raw_feat_dim": raw_feat_dim if (flags & FLAG_HAS_NORM and raw_feat_dim > 0) else 0,
        "mean": mean, "istd": istd,
        "action_mask": action_mask if flags & FLAG_HAS_ACTION_MASK else None,
    }


def forward(model, x):
    """Reference forward pass identical to Splm.forward + normalize."""
    x = np.asarray(x, dtype=np.float32).copy()
    if model["mean"] is not None:
        n = model["raw_feat_dim"]
        x[:n] = (x[:n] - model["mean"]) * model["istd"]
    h = np.maximum(model["w1"] @ x + model["b1"], 0.0)
    return model["w2"] @ h + model["b2"]
