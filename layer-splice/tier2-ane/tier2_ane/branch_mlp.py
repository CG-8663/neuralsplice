"""Prompt-trained multi-token drafter. Each row assumes a different first verifier token."""

import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter_ns as clock

import numpy as np

from .horizon import BANDS, WIDTH
from .model import fp16_round, softmax


def _train(contexts, rows, targets, classes):
    """Full-batch cross entropy on causal prompt windows only. Zero is the stop class."""
    x = np.eye(rows + 1, dtype=np.float32)[contexts, :-1].reshape(len(contexts), -1)
    # A common token updates the same embedding in many otherwise distinct windows.
    scale = 1 / max(1, float(x.sum(axis=0).max()) / 4)
    rng = np.random.default_rng(14529)
    hidden = min(2560, 20 * rows)
    gain = 1024 / hidden
    steps = targets.shape[1]
    w1 = rng.standard_normal((x.shape[1], hidden), dtype=np.float32) * (0.1 * gain ** 0.5)
    w2 = rng.standard_normal((hidden, hidden), dtype=np.float32) * (2 / hidden) ** 0.5
    w3 = rng.standard_normal((hidden, steps * classes), dtype=np.float32) / hidden ** 0.5
    truth = np.eye(classes, dtype=np.float32)[targets]
    # Emphasize the current token so a known branch can restart after an unseen suffix.
    x[:, -rows:] *= 2
    for _ in range(32):
        a = np.maximum(x @ w1, 0)
        b = np.maximum(a @ w2, 0)
        p = softmax((b @ w3).reshape(truth.shape))
        error = (p - truth).reshape(len(x), -1) * scale
        db = (error @ w3.T) * (b > 0)
        da = (db @ w2.T) * (a > 0)
        w3 -= 0.05 * (b.T @ error) / steps
        w2 -= 0.025 * (a.T @ db) / steps
        w1 -= 0.25 * gain * (x.T @ da) / steps
    w1[-rows:] *= 2  # Fold the input scale into the weights for both backends.
    # Both arms consume exactly the same quantized parameters; CPU uses BLAS, not fp16 emulation.
    return tuple(fp16_round(w) for w in (w1, w2, w3))


class BranchMLP:
    def __init__(self, prompt, width):
        tokens = prompt[-WIDTH:]
        self.index = {token: i for i, token in enumerate(dict.fromkeys(tokens))}
        self.ids = tuple(self.index)
        self.rows = (len(self.ids) + 31) // 32 * 32
        self.classes = (len(self.ids) + 32) // 32 * 32
        self.steps = width * 2  # A full acceptance consumes width slots before we can propose again.
        self.shape = (self.rows, BANDS * self.rows)
        indices = np.array([self.index[t] for t in tokens])
        contexts = np.lib.stride_tricks.sliding_window_view(np.pad(indices, (BANDS - 1, 0), constant_values=-1), BANDS)
        targets = np.lib.stride_tricks.sliding_window_view(np.pad(indices[1:] + 1, (0, self.steps)), self.steps)
        self.weights = _train(contexts, self.rows, targets, self.classes)
        if not all(np.isfinite(w).all() for w in self.weights):
            raise ValueError('non-finite trained parameters')

    def inputs(self, history, first=None, out=None):
        if out is None:
            out = np.empty(self.shape if first is None else (1, self.shape[1]), dtype=np.float32)
        out.fill(0)
        for lag, token in enumerate(reversed(history[-(BANDS - 1):]), 2):
            if token in self.index:
                out[:, (BANDS - lag) * self.rows + self.index[token]] = 1
        choices = range(len(self.ids)) if first is None else [self.index[first]]
        out[np.arange(len(choices)), (BANDS - 1) * self.rows + np.asarray(choices)] = 1
        return out

    def cpu(self, x):
        w1, w2, w3 = self.weights
        return np.maximum(np.maximum(x @ w1, 0) @ w2, 0) @ w3

    def pick(self, scores, committed, limit):
        if limit <= 0 or committed[0] not in self.index:
            return ()
        row = 0 if len(scores) == 1 else self.index[committed[0]]
        logits = scores[row].reshape(self.steps, self.classes).astype(np.float32)
        if not np.isfinite(logits).all():
            raise ValueError('non-finite branch scores')
        probs = softmax(logits)
        span = []
        for p in probs:
            i = int(p.argmax())
            if not 1 <= i <= len(self.ids) or p[i] < 0.5:
                break
            span.append(self.ids[i - 1])
        skip = len(committed) - 1
        if tuple(span[:skip]) != committed[1:]:
            return ()
        return tuple(span[skip:skip + limit])


class BranchWorker:
    """One submission per GPU round. Join both arms rather than dropping the slower one's work."""

    def __init__(self, net, arm, project, audit=False):
        self.net, self.arm, self.project, self.audit = net, arm, project, audit
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.times = []
        self.spans = []
        self.intersections = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()

    def _score(self, suffix, first=None):
        start = clock()
        if self.arm == 'mlp_ane':
            result = self.project(suffix)
        else:
            result = nullcontext(self.net.cpu(self.net.inputs(suffix, first)))
        return start, clock(), result

    def start(self, history):
        self.suffix = tuple(history[-(BANDS - 1):])
        if self.arm != 'mlp_late':
            return self.pool.submit(self._score, self.suffix)
        return None

    def finish(self, job, committed, limit, ready=None):
        if job is None:
            if committed[0] not in self.net.index or limit <= 0:
                return ()
            start, end, result = self._score(self.suffix, committed[0])
        else:
            start, end, result = job.result()
            if ready is not None:
                self.intersections.append(max(0, min(ready, end) - start) / 1000)
        self.times.append((end - start) / 1000)
        with result as scores:
            span = self.net.pick(scores, committed, limit)
            if self.audit and self.arm == 'mlp_ane':
                cpu = self.net.cpu(self.net.inputs(self.suffix))
                np.testing.assert_allclose(scores, cpu, rtol=0.02, atol=0.05, equal_nan=False)
                if span != self.net.pick(cpu, committed, limit):
                    raise RuntimeError('ANE proposal differs from CPU')
            return span


def emit_mlp(root, net):
    """One MIL graph and one Core ML blob with three aligned records."""
    blob = bytearray(64)
    struct.pack_into('<II', blob, 0, len(net.weights), 2)
    rows, cols = net.shape
    lines = ['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
             f'  func main<ios18>(tensor<fp16, [{rows}, {cols}]> x) {{',
             '    bool f = const()[name = string("f"), val = bool(false)];']
    prev = 'x'
    for i, weight in enumerate(net.weights):
        offset = len(blob)
        payload = weight.astype('<f2').tobytes()
        blob.extend(struct.pack('<IIQQ40x', 0xDEADBEEF, 1, len(payload), offset + 64))
        blob.extend(payload)
        k, n = weight.shape
        wtype = f'tensor<fp16, [{k}, {n}]>'
        ytype = f'tensor<fp16, [{rows}, {n}]>'
        lines.append(f'    {wtype} w{i} = const()[name = string("w{i}"), val = {wtype}'
                     f'(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({offset})))];')
        lines.append(f'    {ytype} z{i} = matmul(transpose_x = f, transpose_y = f, x = {prev}, y = w{i})'
                     f'[name = string("z{i}")];')
        prev = f'z{i}'
        if i < 2:
            lines.append(f'    {ytype} a{i} = relu(x = z{i})[name = string("a{i}")];')
            prev = f'a{i}'
    (root / 'weights.bin').write_bytes(blob)
    mil = root / 'model.mil'
    mil.write_text('\n'.join([*lines, f'  }} -> ({prev});', '}', '']))
    return mil
