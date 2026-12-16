"""LayerSplice oMLX worker: whole-model dense text stage over LSP1.

The worker owns ONE private BatchedEngine instance (entered once through
``BatchedEngine.start()``), drives the post-transform ``_model`` directly,
and never touches the serving scheduler's pages. Per-session caches come
from the model's own cache factory (``make_prompt_cache``). Every forward
and cache operation runs inside ``get_mlx_executor()`` — the single-thread
MLX executor that serializes Metal access — with ``mx.eval`` before any
emitted IDs.

Input channel (u32, records [1,S,1]):

  plain ingest -> token ids; emit argmax [1,1,1] + EOG flag
  VERIFY       -> [anchor, d1..dK]; emit per-position argmax [1,S,1] + EOG
                  flag; saves pre-anchor state for the commit transaction
  SEND_LOGITS  -> after the argmax record, a second fp16 record: the per-row
                  top-2 logit gaps [1,S] on VERIFY, else the last row's
                  logits [1,1,V] (the door's margin and sampling inputs)
  DRAFT        -> {anchor, K}; emit K argmaxes [1,K,1]; KV ends at d[K-2]
  COMMIT       -> u32 trim; emits nothing. Trims each trimmable cache, or
                  restores the pre-anchor deep snapshot and replays the
                  retained input only. COMMIT(0) is a no-op;
                  RESET+COMMIT(UINT32_MAX) clears all state.
  EXPORT_KV    -> after the forward, stream K then V per layer on
                  --chan-kv (bf16-bits [Hkv,T,D] records) + END sentinel.
                  Dense KV is KVCache-only and native bf16-only; anything
                  else refuses at startup (paged aliases, rotating or
                  quantized caches, side state) or at export.

EOG reporting on emitted records: the first emitted EOG slot (1-based) is
packed into flags bits 16..31, distinct from the END_OF_SESSION bit0.

KV import (--chan-kv-in): the driver produces K/V pairs per layer on a
fresh consumer channel, drained before the input channel opens. All frames
and the END sentinel are validated before the atomic install at cursor T:
keys/values[0,:,:offset,:] on the wire, restored to batch dim + offset T.
The suffix then runs without feeding token T-1 twice.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

END_OF_SESSION = 1
EXPORT_KV = 4
VERIFY = 8
COMMIT = 16
DRAFT = 32
RESET = 128
UINT32_MAX = 0xFFFFFFFF

# Request bits this worker acts on and echoes. END_OF_SESSION travels apart.
SEND_LOGITS = 2
_OPS = {"COMMIT": COMMIT, "DRAFT": DRAFT, "EXPORT_KV": EXPORT_KV, "RESET": RESET, "VERIFY": VERIFY,
        "SEND_LOGITS": SEND_LOGITS}
_IMPLEMENTED = sum(_OPS.values())
# Requests whose reply a driver waits for, or whose state change it relies on.
_REFUSED = {"NEXT_COMPANION": 64, "EXPERT_PLAN": 16384,
            "ROOT_SNAP": 0x20000, "ROOT_RESTORE": 0x40000, "ROOT_DROP": 0x80000}

CAPABILITIES = {
    "engine": "omlx",
    "worker": os.path.basename(__file__),
    "whole_model_only": True,
    "cut_points": {
        "embed": {"stage": "--first", "in": "u32 [1,S] token ids"},
        "lm_head": {"stage": "--last", "emits": "argmax u32 (+fp16 logits on SEND_LOGITS)"},
        "sample": {"modes": ["greedy-argmax"]},
        "kv_export": {"chan": "--chan-kv", "flag": "EXPORT_KV"},
        "kv_import": {"chan": "--chan-kv-in"},
        # The DRAFT and VERIFY wire ops are implemented (wire_ops). A
        # managed-decode claim needs a receipt with offered and accepted
        # counts on lossless parity (#12960); oMLX has none, so neither is
        # advertised.
        "draft": False,
        "verify": False,
        "commit": {"flag": "COMMIT", "effect": "cache trim, or snapshot restore and replay"},
    },
    "wire_ops": sorted(_OPS),
    "refused_flags": sorted(_REFUSED),
}

_DTYPE_BYTES = {1: np.float16, 2: np.uint16, 3: np.float32, 4: np.uint32}
_MX_BITS = {"bfloat16": ("uint16", np.uint16), "float16": ("uint16", np.uint16),
            "float32": ("uint32", np.uint32)}


def _recv(ch, timeout_s=600.0):
    """One frame -> (np array, flags without EOS, end) for the channel."""
    got = ch.consume(timeout_s)
    if got is None:
        raise TimeoutError("lsp1 consume timeout")
    data, shape, flags = got
    # The door writes one-id records as {1,1,0}; lsp1.c ignores zero dims (ABI §2).
    shape = tuple(d for d in shape if d) or (1,)
    arr = np.frombuffer(data, dtype=_DTYPE_BYTES[ch.dtype]).reshape(shape)
    return arr, flags & ~END_OF_SESSION, bool(flags & END_OF_SESSION)


def _send(ch, arr, flags=0, end=False, dtype=np.uint32):
    arr = np.ascontiguousarray(arr, dtype=dtype)
    ch.produce(arr.tobytes(), tuple(arr.shape), flags=flags, end=end)


def _eog_flags(top, stop_ids):
    """First emitted EOG slot (1-based) into flag bits 16..31."""
    for index, token in enumerate(top.flat, 1):
        if int(token) in stop_ids:
            return index << 16
    return 0


def _reply_flags(flags, top, stop_ids):
    """Echo only the ops this worker ran. A driver reads an echoed hint
    (VERIFY_PREFIX, VERIFY_STABLE, DRAFT_PAIR, DRAFT_ADAPTIVE) as support,
    and request bits 16..31 would land on the EOG ordinal."""
    return (flags & _IMPLEMENTED) | _eog_flags(top, stop_ids)


def _refuse_unanswerable(flags):
    """Die on a request the driver would otherwise wait on forever."""
    asked = sorted(name for name, bit in _REFUSED.items() if flags & bit)
    if asked:
        raise RuntimeError(f"worker_omlx does not implement {', '.join(asked)}")


def _sha_files(paths):
    h = hashlib.sha256()
    for p in paths:
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(os.path.basename(p).encode())
    return h.hexdigest()[:16]


def _model_sha(model_path):
    h = hashlib.sha256()
    for name in ("config.json", "tokenizer.json", "generation_config.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        p = os.path.join(model_path, name)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(f.read())
    try:
        manifest = sorted(
            (n, os.path.getsize(os.path.join(model_path, n)))
            for n in os.listdir(model_path)
            if n.endswith((".safetensors", ".gguf", ".bin")))
    except OSError:
        manifest = []
    h.update(json.dumps(manifest).encode())
    return h.hexdigest()[:16]


def _engine_hash(omlx_src):
    try:
        return subprocess.check_output(
            ["git", "-C", omlx_src, "rev-parse", "--short", "HEAD"],
            text=True).strip()
    except Exception:
        return "unknown"


def _deep_copy(value):
    """Host-copy one state element (mx array -> tagged np dict)."""
    import mlx.core as mx
    if isinstance(value, mx.array):
        dt = str(value.dtype).rsplit(".", 1)[-1]
        if dt in _MX_BITS:
            bits_dt, np_dt = _MX_BITS[dt]
            return {"__mx": dt,
                    "bits": np.asarray(value.view(getattr(mx, bits_dt)))}
        return {"__mx": dt, "bits": np.asarray(value)}
    if isinstance(value, (list, tuple)):
        return type(value)(_deep_copy(v) for v in value)
    if isinstance(value, dict):
        return {k: _deep_copy(v) for k, v in value.items()}
    return value


def _deep_mx(value):
    """Inverse of _deep_copy for restore."""
    import mlx.core as mx
    if isinstance(value, dict) and "__mx" in value:
        bits = mx.array(value["bits"])
        dt = value["__mx"].rsplit(".", 1)[-1]
        return bits.view(getattr(mx, dt)) if dt in _MX_BITS else bits
    if isinstance(value, (list, tuple)):
        return type(value)(_deep_mx(v) for v in value)
    if isinstance(value, dict):
        return {k: _deep_mx(v) for k, v in value.items()}
    return value


class Worker:
    """Whole-model dense LSP1 worker on a private BatchedEngine."""

    def __init__(self, args):
        self.args = args
        self.base = 0            # imported prefix length (KV handoff)
        self.ids = []            # ids ingested in this process
        self.verify_snap = None  # (state, snap_pos) or None
        self.boundary_snaps = {} # total pos -> untrimmable states
        self.counters = {
            "records": 0, "tokens_ingested": 0, "argmaxes_emitted": 0,
            "verify_calls": 0, "commits": 0, "trims": 0,
            "drafts_emitted": 0, "resets": 0, "cancellations": 0,
            "kv_export_layers": 0, "kv_import_layers": 0,
            "kv_export_bytes": 0, "replay_tokens": 0,
        }
        self._load_engine()
        self._open_channels()
        self._session_state()

    @property
    def total(self):
        return self.base + len(self.ids)

    # -- engine ---------------------------------------------------------

    def _load_engine(self):
        import asyncio
        import mlx.core as mx
        import mlx_lm.models.cache as mcache
        from omlx.engine.batched import BatchedEngine
        from omlx.engine_core import get_mlx_executor

        self._mx = mx
        self._mcache = mcache
        self._ex = get_mlx_executor()

        eng = BatchedEngine(self.args.model)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(eng.start())
        finally:
            loop.close()
        self.engine = eng
        self.model = self.engine._model
        self.tok = self.engine._tokenizer
        if self.model is None or getattr(self.model, "model", None) is None \
                or not hasattr(self.model.model, "layers"):
            raise RuntimeError(
                "post-transform model lacks .model.layers; refusing")
        if self.args.n_layers not in (None, len(self.model.model.layers)):
            raise RuntimeError(
                f"--layers 0:{self.args.n_layers} is not the whole model "
                f"({len(self.model.model.layers)} layers)")
        self.stop_ids = set(
            self.engine._engine.engine.scheduler._get_stop_tokens())
        inner = self.model.model
        self.meta = {
            "worker": os.path.basename(__file__),
            "engine": "omlx",
            "loader": "BatchedEngine.start",
            "executor": "get_mlx_executor",
            "loader_class": type(self.engine).__name__,
            "model_class": type(self.model).__name__,
            "inner_model_class": type(inner).__name__,
            "n_layers": len(inner.layers),
            "model": self.args.model,
            "model_sha256": _model_sha(self.args.model),
            "tokenizer_sha256": _sha_files(
                [os.path.join(self.args.model, "tokenizer.json")]),
            "omlx_src": self.args.omlx_src,
            "engine_hash": _engine_hash(self.args.omlx_src),
            "stop_ids": len(self.stop_ids),
        }

    def _run_mlx(self, fn):
        """All forward/cache ops serialize on get_mlx_executor()."""
        return self._ex.submit(fn).result()

    # -- channels -------------------------------------------------------

    def _open_channels(self):
        from layersplice import lsp1py

        a = self.args
        os.makedirs(lsp1py.session_dir(a.session), exist_ok=True)

        def producer(name, capacity, dtype):
            # Under the frozen contract the driver creates every channel, and
            # creating one again truncates the file it has mapped. The
            # standalone gate creates none, so the worker makes its own.
            path = lsp1py.channel_path(a.session, name)
            if os.path.exists(path):
                return lsp1py.Channel.open(path, timeout_s=a.attach_timeout)
            return lsp1py.Channel.create(path, name, capacity, dtype, 3)

        self.out = producer(a.chan_out, a.out_capacity, lsp1py.LSP1_DTYPE_U32)
        self.kv_out = (producer(a.chan_kv, a.kv_capacity, lsp1py.LSP1_DTYPE_BF16)
                       if a.chan_kv else None)
        self.kv_in = (lsp1py.Channel.attach(
            a.session, a.chan_kv_in, timeout_s=a.attach_timeout)
            if a.chan_kv_in else None)

    def _open_input(self):
        from layersplice import lsp1py
        self.inp = lsp1py.Channel.attach(
            self.args.session, self.args.chan_in,
            timeout_s=self.args.attach_timeout)

    # -- caches ---------------------------------------------------------

    def _session_state(self):
        self.caches = self._run_mlx(
            lambda: self._mcache.make_prompt_cache(self.model))
        self.untrimmable = [c for c in self.caches
                            if not getattr(c, "is_trimmable",
                                           lambda: False)()]
        if (self.args.chan_kv or self.args.chan_kv_in):
            # Dense KV is plain-KVCache only: block paged aliases,
            # rotating/quantized caches and side state up front.
            for c in self.caches:
                if type(c).__name__ != "KVCache":
                    raise RuntimeError(
                        f"kv channel requires plain KVCache layers; "
                        f"found {type(c).__name__}")
        self._boundary_note()

    def _snapshot_all(self):
        """Deep snapshot of every cache (host copies; KVCache updates in
        place, so live arrays are copied through a bit-view)."""
        def _do():
            snap = []
            for c in self.caches:
                if type(c).__name__ == "KVCache":
                    self._mx.eval(c.keys, c.values)
                    snap.append(("kv", _deep_copy(c.keys),
                                 _deep_copy(c.values), int(c.offset)))
                else:
                    snap.append(("st", _deep_copy(c.state)))
            return snap
        return self._run_mlx(_do)

    def _restore_all(self, snap):
        def _do():
            for c, (tag, *s) in zip(self.caches, snap):
                if tag == "kv":
                    c.keys = _deep_mx(s[0])
                    c.values = _deep_mx(s[1])
                    c.offset = int(s[2])
                else:
                    c.state = _deep_mx(s[0])
            live = [x for c in self.caches
                    for x in (getattr(c, "keys", None),
                              getattr(c, "values", None)) if x is not None]
            if live:
                self._mx.eval(*live)
        self._run_mlx(_do)

    def _boundary_note(self):
        """Snapshot untrimmable-cache state at the current position."""
        if not self.untrimmable:
            return
        pos = self.total

        def _do():
            self.boundary_snaps[pos] = [
                _deep_copy(c.state) for c in self.untrimmable]
        self._run_mlx(_do)
        if len(self.boundary_snaps) > 256:
            for k in list(self.boundary_snaps):
                if k != 0 and k < pos - 128:
                    del self.boundary_snaps[k]

    def _untrim_restore(self, tgt):
        """Restore untrimmable caches to exactly tgt (boundary snaps are
        taken at every ingest position, so an exact hit is expected).
        Replay is never mixed with trim: a replay forward updates every
        cache, which would double-append to already-trimmed KV layers."""
        if not self.untrimmable:
            return
        if tgt not in self.boundary_snaps:
            raise RuntimeError(
                f"no untrimmable snapshot at pos {tgt}")

        def _do():
            for c, s in zip(self.untrimmable, self.boundary_snaps[tgt]):
                c.state = _deep_mx(s)
        self._run_mlx(_do)
        for k in list(self.boundary_snaps):
            if k > tgt and k != 0:
                del self.boundary_snaps[k]

    # -- forward ----------------------------------------------------------

    def _forward(self, ids, logits=""):
        """ids: list[int] -> (per-position argmax np[S], fp16 extra or None).

        logits="gaps": per-row top-2 logit gaps [1,S]; "row": the last row's
        logits [1,1,V]. Runs entirely on the executor thread; mx.eval
        precedes any emit."""
        mx = self._mx

        def _do():
            out = self.model(mx.array([ids]), cache=self.caches)
            top = mx.argmax(out, axis=-1)
            if logits == "gaps":
                top2 = mx.topk(out, k=2, axis=-1)  # unordered pair: the gap is max - min
                extra = (mx.max(top2, axis=-1) - mx.min(top2, axis=-1)).astype(mx.float16)
            elif logits == "row":
                extra = out[:, -1:, :].astype(mx.float16)
            else:
                extra = None
            mx.eval(top, *([extra] if extra is not None else []))
            return (np.asarray(top[0]).astype(np.uint32),
                    None if extra is None else np.asarray(extra))
        return self._run_mlx(_do)

    def _ingest(self, ids, logits=""):
        top, extra = self._forward(list(ids), logits)
        self.ids.extend(ids)
        self.counters["tokens_ingested"] += len(ids)
        self._boundary_note()
        return top, extra

    # -- commit -----------------------------------------------------------

    def _commit(self, n_trim):
        self.counters["commits"] += 1
        if n_trim == 0:
            self.verify_snap = None
            return
        tgt = self.total - n_trim
        if tgt <= 0:
            self._reset()
            return
        if self.verify_snap is not None and self.untrimmable:
            # Deep-snapshot restore + replay retained input only.
            snap, snap_pos = self.verify_snap
            if snap_pos > tgt:
                raise RuntimeError(
                    "commit trim reaches before the verify anchor")
            self._restore_all(snap)
            retained = self.ids[snap_pos - self.base:tgt - self.base]
            if retained:
                self._forward(list(retained))
                self.counters["replay_tokens"] += len(retained)
            self.ids = self.ids[:tgt - self.base]
            self._boundary_note()
        elif self.untrimmable:
            if tgt < self.base:
                raise RuntimeError(
                    "commit trim reaches into the imported KV prefix")
            for c in self.caches:
                if getattr(c, "is_trimmable", lambda: False)():
                    c.trim(n_trim)
            self._untrim_restore(tgt)
            self.ids = self.ids[:tgt - self.base]
        else:
            for c in self.caches:
                c.trim(n_trim)
            self.ids = self.ids[:tgt - self.base]
            self.base = min(self.base, tgt)
        self.counters["trims"] += n_trim
        self.verify_snap = None

    def _reset(self):
        def _do():
            self.caches = self._mcache.make_prompt_cache(self.model)
        self._run_mlx(_do)
        self.untrimmable = [c for c in self.caches
                            if not getattr(c, "is_trimmable",
                                           lambda: False)()]
        self.base = 0
        self.ids = []
        self.verify_snap = None
        self.boundary_snaps = {}
        self.counters["resets"] += 1
        self._boundary_note()

    # -- record handlers ---------------------------------------------------

    def _on_draft(self, vals):
        anchor, k = int(vals[0]), int(vals[1])
        if not 0 < k <= 4096:
            raise ValueError(f"DRAFT K={k} out of range")

        def _do():
            drafts = []
            t = anchor
            for _ in range(k):
                logits = self.model(self._mx.array([[t]]),
                                    cache=self.caches)
                top = self._mx.argmax(logits, axis=-1)
                self._mx.eval(top)
                t = int(top.item())
                drafts.append(t)
            return drafts
        drafts = self._run_mlx(_do)
        # The anchor plus the first K-1 drafts were ingested (KV ends at
        # drafts[-2]); the last emitted token is not ingested.
        self.ids.extend([anchor] + drafts[:-1])
        self.counters["tokens_ingested"] += k
        self.counters["drafts_emitted"] += 1
        self._boundary_note()
        return np.asarray(drafts, dtype=np.uint32).reshape(1, k, 1)

    def _export_kv(self):
        if self.kv_out is None:
            raise RuntimeError("EXPORT_KV without --chan-kv")

        def _do():
            frames = []
            for c in self.caches:
                self._mx.eval(c.keys, c.values)
                if str(c.keys.dtype).rsplit(".", 1)[-1] != "bfloat16":
                    raise RuntimeError(
                        "kv export refuses non-bf16 cache dtype "
                        f"{c.keys.dtype}")
                frames.append(np.asarray(
                    c.keys[0, :, :c.offset].view(self._mx.uint16)))
                frames.append(np.asarray(
                    c.values[0, :, :c.offset].view(self._mx.uint16)))
            return frames
        frames = self._run_mlx(_do)
        for f in frames:
            _send(self.kv_out, f, dtype=np.uint16)
            self.counters["kv_export_bytes"] += f.nbytes
        _send(self.kv_out, np.zeros(1, dtype=np.uint16), end=True,
              dtype=np.uint16)
        self.counters["kv_export_layers"] = len(self.caches)

    def _import_kv(self):
        """Drain the --chan-kv-in consumer before the input channel opens:
        validate every frame and the END sentinel, then install atomically
        at cursor T (batch dim + offset restored, never feeding T-1)."""
        frames = []
        while True:
            got = self.kv_in.consume(600.0)
            if got is None:
                raise TimeoutError("kv-in consume timeout")
            data, shape, flags = got
            if flags & END_OF_SESSION:
                break
            frames.append(
                np.frombuffer(data, dtype=np.uint16).reshape(shape))
        n_layers = len(self.caches)
        if len(frames) != 2 * n_layers:
            raise RuntimeError(
                f"kv import expected {2 * n_layers} frames, "
                f"got {len(frames)}")
        hkv, T, d = frames[0].shape
        for i, f in enumerate(frames):
            if f.ndim != 3 or f.shape != (hkv, T, d):
                raise RuntimeError(f"kv frame {i} shape {f.shape} invalid")

        def _do():
            for j, c in enumerate(self.caches):
                if (c.keys is not None
                        and str(c.keys.dtype).rsplit(".", 1)[-1] != "bfloat16"):
                    raise RuntimeError(
                        "kv import refuses non-bf16 cache dtype")
                kk = self._mx.array(frames[2 * j]).view(self._mx.bfloat16)
                vv = self._mx.array(frames[2 * j + 1]).view(
                    self._mx.bfloat16)
                c.keys = kk.reshape(1, *kk.shape)
                c.values = vv.reshape(1, *vv.shape)
                c.offset = T
            self._mx.eval(self.caches[0].keys, self.caches[0].values)
        self._run_mlx(_do)
        self.base = T
        self.counters["kv_import_layers"] = n_layers
        self._boundary_note()

    # -- main loop ----------------------------------------------------------

    def serve(self):
        a = self.args
        if self.kv_in is not None:
            self._import_kv()
        self._open_input()
        if a.ready_file:
            open(a.ready_file, "w").write("1")
        while True:
            arr, flags, end = _recv(self.inp)
            _refuse_unanswerable(flags)
            self.counters["records"] += 1
            ids = arr.astype(np.uint32).reshape(-1)
            if flags & RESET and not flags & COMMIT:
                raise RuntimeError("RESET without COMMIT")
            if flags & COMMIT:
                if ids.size == 0:
                    raise RuntimeError("COMMIT record without payload")
                if flags & RESET or int(ids[0]) >= UINT32_MAX:
                    if self.verify_snap is not None:
                        self.counters["cancellations"] += 1
                    self._reset()
                else:
                    self._commit(int(ids[0]))
                if end:
                    break
                continue
            if flags & DRAFT:
                out = self._on_draft(ids)
                _send(self.out, out,
                      flags=_reply_flags(flags, out, self.stop_ids), end=end)
                self.counters["argmaxes_emitted"] += int(out.shape[1])
                if end:
                    break
                continue
            verify = bool(flags & VERIFY)
            if verify:
                # Pre-anchor state: the verify snapshot covers every cache
                # so COMMIT can restore + replay the retained input only.
                self.verify_snap = (self._snapshot_all(), self.total)
                self.counters["verify_calls"] += 1
            want = ("gaps" if verify else "row") if flags & SEND_LOGITS else ""
            top, extra = self._ingest([int(x) for x in ids], want)
            emit = top.reshape(1, -1, 1) if verify \
                else top[-1:].reshape(1, 1, 1)
            eflags = _reply_flags(flags, emit, self.stop_ids)
            _send(self.out, emit, flags=eflags, end=end)
            if extra is not None:  # as worker_mlx: the fp16 record follows its argmax record
                _send(self.out, extra, dtype=np.float16)
            self.counters["argmaxes_emitted"] += int(emit.shape[1])
            if flags & EXPORT_KV:
                self._export_kv()
            if end:
                break

    def report(self):
        if self.args.report:
            payload = dict(self.meta)
            payload["counters"] = self.counters
            payload["seq_len"] = self.total
            payload["ids_ingested"] = len(self.ids)
            with open(self.args.report, "w") as f:
                json.dump(payload, f, indent=1)


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--capabilities" in argv:
        print(json.dumps(CAPABILITIES, indent=1))
        raise SystemExit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--chan-in", required=True)
    ap.add_argument("--chan-out", required=True)
    ap.add_argument("--chan-kv", default="",
                    help="export dense KV here on EXPORT_KV (bf16 bits)")
    ap.add_argument("--chan-kv-in", default="",
                    help="import dense KV here before serving records")
    ap.add_argument("--report", default="")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--loaded-file", default="")
    ap.add_argument("--omlx-src", default=os.environ.get("OMLX_SRC", ""))
    ap.add_argument("--out-capacity", type=int, default=64 * 4096)
    ap.add_argument("--kv-capacity", type=int, default=1 << 26)
    ap.add_argument("--attach-timeout", type=float, default=120.0)
    # The frozen worker contract (adapters.foreign_cmd). This worker owns the
    # whole model on one private engine, so only that one shape is accepted.
    ap.add_argument("--layers", default=None, help="0:N, the whole model")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--parts", default="all")
    args = ap.parse_args(argv)
    whole = re.fullmatch(r"0:(\d+)", args.layers or "")
    if args.parts != "all" or (args.layers is not None and not (whole and args.first and args.last)):
        ap.error("worker_omlx serves the whole model only: --layers 0:N --first --last --parts all")
    args.n_layers = int(whole.group(1)) if whole else None
    return args


def main():
    args = parse_args()
    if args.omlx_src:
        sys.path.insert(0, args.omlx_src)

    w = Worker(args)
    # Warmup on the executor so the first timed record hits compiled
    # kernels; a fresh cache keeps the session caches untouched.
    def _warm():
        logits = w.model(w._mx.array([[1, 2, 3, 4]]),
                         cache=w._mcache.make_prompt_cache(w.model))
        w._mx.eval(logits)
    w._run_mlx(_warm)
    if args.loaded_file:
        open(args.loaded_file, "w").write("1")
    try:
        w.serve()
    finally:
        w.report()


if __name__ == "__main__":
    main()
