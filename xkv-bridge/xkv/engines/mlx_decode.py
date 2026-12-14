"""MLX (mlx-lm) as a decode engine: XKV sequences become mlx-lm caches; greedy decode with logit margins."""

from __future__ import annotations

import time

from .. import precision, wire
from . import mlx_cache

PREFILL_STEP = 2048  # mlx-lm's prefill_step_size


def greedy(model, cache, inputs, n: int, step: int = PREFILL_STEP) -> tuple[list[int], list[float], list[float]]:
    """Feed inputs (in chunks of step tokens), then greedy-decode n tokens.

    Returns the tokens, the top-1 minus top-2 logit behind each, and the
    milliseconds of each model call that produced a token (the first includes
    the last input chunk).
    """
    import mlx.core as mx

    x = list(inputs)
    while len(x) > step:
        model(mx.array(x[:step])[None], cache=cache)
        mx.eval([c.state for c in cache])
        x = x[step:]
    out, margins, ms = [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        logits = model(mx.array(x)[None], cache=cache)[0, -1]
        top2 = mx.topk(logits, 2)
        t, a, b = mx.argmax(logits), mx.max(top2), mx.min(top2)
        mx.eval(t, a, b)
        ms.append((time.perf_counter() - t0) * 1e3)
        out.append(t.item())
        margins.append((a - b).item())
        x = [out[-1]]
    return out, margins, ms


class MlxDecoder:
    """One mlx-lm model in dtype; the KV it receives is cast to the same dtype.

    Local prefill runs in chunks of prefill_step tokens: a smaller step keeps each GPU submit short."""

    # Q8_0 expansion moved a local fp16 tie by 0.125 logits in the paired
    # 4B trial. This is an empirical replay trigger, not an error bound.
    q8_replay_margin = 0.125

    def __init__(self, model, model_id: str, dtype, prefill_step: int = PREFILL_STEP):
        import mlx.core as mx

        self.mx, self.model, self.model_id, self.dtype, self.step = mx, model, model_id, dtype, prefill_step

    @staticmethod
    def load(model_dir: str, dtype: str = "float16", prefill_step: str = str(PREFILL_STEP)) -> MlxDecoder:
        import mlx.core as mx
        from mlx_lm import load

        model = load(model_dir)[0]
        model.set_dtype(getattr(mx, dtype))
        d = MlxDecoder(model, model_dir.rstrip("/").rsplit("/", 1)[-1], getattr(mx, dtype), int(prefill_step))
        try:
            d.weight_precision = precision.from_hf_dir(model_dir)
        except (OSError, ValueError):
            d.weight_precision = None
        return d

    def remote(self, seq: wire.Sequence, n_gen: int) -> dict:
        t0 = time.perf_counter()
        cache = mlx_cache.from_sequence(seq, self.dtype)
        self.mx.eval([c.state for c in cache])
        load_ms = (time.perf_counter() - t0) * 1e3
        first = seq.desc.next_token
        tokens, margins, step_ms = greedy(self.model, cache, [first], n_gen - 1)
        return {
            "tokens": [first, *tokens],
            "margins": [None, *margins],
            "step_ms": step_ms,
            "detail": {"load_ms": load_ms},
        }

    def local(self, tokens, n_gen: int) -> dict:
        from mlx_lm.models.cache import make_prompt_cache

        t0 = time.perf_counter()
        cache = make_prompt_cache(self.model)
        out, margins, ms = greedy(self.model, cache, [int(t) for t in tokens], n_gen, self.step)
        prefill_ms = (time.perf_counter() - t0) * 1e3 - sum(ms[1:])
        return {"tokens": out, "margins": margins, "step_ms": ms[1:], "prefill_ms": prefill_ms}
