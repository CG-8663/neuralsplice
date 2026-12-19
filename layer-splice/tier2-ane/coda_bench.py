"""Replay the first full-attention group as a top-k sparse target alongside independent GPU decode.

    python horizon_bench.py --backend macos --model "$MODEL" --text "$TEXT" \
        --coda 32768 65536 131072 --tokens 16 --pairs 2

The stock Qwen3.5 model is dense. This measures a sparse layer, not dense-model parity or throughput.
"""

import hashlib
import json
from time import perf_counter_ns as clock

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

from tier2_ane.coda import Coda, exact_topk

PAGE = 128
BUDGET = 16


def _capture(model, prompt, contexts):
    """Produce real post-RoPE Q/K and V in bounded chunks, stopping before the first dense SDPA."""
    net = model.language_model.model
    index = net.fa_idx
    a = net.layers[index].self_attn
    heads = a.num_attention_heads // a.num_key_value_heads
    if a.head_dim != 256:
        raise ValueError('requires width-256 attention')
    cache = make_prompt_cache(model)
    keys, values = [], []
    offset = 0
    for end in contexts:
        while offset < end:
            n = min(512, end - offset)
            ids = [prompt[i % len(prompt)] for i in range(offset, offset + n)]
            h = net.embed_tokens(mx.array([ids], dtype=mx.uint32))
            for i in range(index):
                h = net.layers[i](h, cache=cache[i])
            x = net.layers[index].input_layernorm(h)
            shape = (1, n, a.num_key_value_heads, a.head_dim)
            k = a.k_norm(a.k_proj(x).reshape(shape)).transpose(0, 2, 1, 3)
            keys.append(mx.contiguous(a.rope(k[:, :1], offset=offset)))
            values.append(mx.contiguous(a.v_proj(x).reshape(shape).transpose(0, 2, 1, 3)[:, :1]))
            mx.eval(keys[-1], values[-1], [c.state for c in cache[:index]])
            offset += n
        q = a.q_proj(x[:, -PAGE:]).reshape(1, PAGE, a.num_attention_heads, -1)
        q = a.q_norm(q[:, :, :heads, :a.head_dim]).transpose(0, 2, 1, 3)
        q = a.rope(q, offset=end - PAGE)
        k, v = mx.concatenate(keys, axis=2), mx.concatenate(values, axis=2)
        mx.eval(q, k, v)
        yield end, index, a.scale, q, k, v


def _attention(q, k, v, indices, scale):
    indices = mx.array(indices, dtype=mx.int32)
    keys = mx.take(k, indices, axis=2)
    values = mx.take(v, indices, axis=2)
    return mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale)


def _run(model, prompt, sample, summaries, queries, ctx, selector, conductor=None, schedule=None):
    end, _, scale, q, k, v = sample
    cache = make_prompt_cache(model)
    model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=cache)
    mx.eval([c.state for c in cache])
    token = prompt[-1]
    sink = np.arange(PAGE, dtype=np.int32)
    tail = end - PAGE + sink
    digest = hashlib.sha256()
    elapsed = kv = rescored = hits = wasted = 0
    ahead = None
    decisions = []
    step = 0
    for i, query in enumerate(queries, PAGE - len(queries)):
        t = clock()
        if conductor is not None:
            conductor.live.kv_pending = 0 if ahead is None else 1
            conductor.live.phase = i % PAGE
            conductor.live.kv_pressure = min(1.0, len(summaries) / 1024)
            decision = conductor.decide_page(()) if schedule is None else schedule[step]
            budget = min(decision.budget, len(summaries))
            decisions.append(decision)
            step += 1
        else:
            budget = BUDGET
        if selector:
            if ahead is not None and ahead[1] == budget:
                ticket, _ = ahead
            else:
                wasted += ahead is not None
                ticket = selector.start(query, budget)
            ahead = None
        # This is a separate, real decode stream. No future target query is read from that stream.
        prediction = mx.argmax(model(mx.array([[token]], dtype=mx.uint32), cache=cache))
        mx.async_eval(prediction)
        if not selector:
            pages = exact_topk(summaries, query, budget)
        token = prediction.item()
        boundary = clock()
        if selector:
            pages = selector.finish(ticket, query, **ctx)
            if pages is None:
                pages = exact_topk(summaries, query, budget)
            else:
                rescored += selector.last_rescored
                hits += 1
        if conductor is not None:
            conductor.note_selection(pages, len(summaries))
            if selector and decision.prefetch >= 1 and i + 1 < len(queries):
                # The replay knows the next query; production would predict it.
                started = selector.start(queries[i + 1], budget)
                if started is not None:
                    ahead = (started, budget)
        # Sink and causal tail are outside the contest. The GPU reads only selected rows, in original order.
        body = ((pages[:, None] + 1) * PAGE + sink).ravel()
        indices = np.concatenate((sink, body, tail[:i + 1]))
        output = _attention(q[:, :, i:i + 1], k, v, indices, scale)
        mx.eval(output)
        done = clock()
        kv += done - boundary
        elapsed += done - t
        digest.update(np.asarray(pages, dtype='<i8'))
        digest.update(np.asarray(mx.contiguous(output).view(mx.uint8)))
        digest.update(int(token).to_bytes(4, 'little'))
    arm = 'cpu' if not selector else 'conductor' if conductor is not None else 'coda'
    result = dict(arm=arm, queries=len(queries), hits=hits, rescored=rescored,
                  exposed_kv_us=kv / len(queries) / 1000, combined_us=elapsed / len(queries) / 1000,
                  pages_output_ids_sha256=digest.hexdigest())
    if conductor is not None:
        result['decisions'] = decisions
        result['wasted_prefetch'] = wasted
        result['evictable'] = len(conductor.evictable())
    return result


def benchmark(model, prompt, backend, args):
    if not 1 <= args.tokens <= PAGE:
        raise ValueError('choose 1 to 128 queries in the last page')
    from tier2_ane.conductor import Conductor, Policy

    for sample in _capture(model, prompt, sorted(set(args.coda))):
        end, layer, _, q, keys, _ = sample
        setup = clock()
        blocks = keys[0, 0, PAGE:-PAGE].reshape(-1, PAGE, 256)
        summaries = np.asarray(mx.mean(blocks.astype(mx.float32), axis=1))
        queries = np.asarray(q[0, :, -args.tokens:].transpose(1, 0, 2).astype(mx.float32))
        ctx = dict(request=0, layer=layer, group=0, generation=end)
        with Coda(backend, summaries, **ctx) as coda:
            setup_ms = (clock() - setup) / 1e6
            reference = None
            runs = []
            policy = Policy(prompt)
            schedule = None
            for i, selector in enumerate([None, coda] + [None, coda, coda, None] * args.pairs):
                run = _run(model, prompt, sample, summaries, queries, ctx, selector)
                if reference is None:
                    reference = run['pages_output_ids_sha256']
                if run['pages_output_ids_sha256'] != reference:
                    raise RuntimeError(f'{end}: selected pages, attention bytes or concurrent decode IDs differ')
                if i >= 2:
                    runs.append(run)
            print(json.dumps(dict(context=end, layer=layer, group=0, page_size=PAGE, selected=BUDGET,
                                  candidates=len(summaries), setup_ms=setup_ms, runs=runs)), flush=True)
            # Conductor arm: adaptive certified budget + prefetch-1 rescore + eviction ledger.
            # The recorded schedule is replayed on both cpu and coda sides so digests still prove parity.
            reference = None
            runs = []
            with Conductor(policy, None) as conductor:
                for i, selector in enumerate([None, coda] + [None, coda, coda, None] * args.pairs):
                    run = _run(model, prompt, sample, summaries, queries, ctx, selector,
                               conductor=conductor, schedule=schedule)
                    if schedule is None:
                        schedule = run['decisions']
                    run.pop('decisions', None)
                    if reference is None:
                        reference = run['pages_output_ids_sha256']
                    if run['pages_output_ids_sha256'] != reference:
                        raise RuntimeError(f'{end}: conducted pages, attention bytes or concurrent decode IDs differ')
                    if i >= 2:
                        runs.append(run)
            print(json.dumps(dict(context=end, layer=layer, group=0, page_size=PAGE,
                                  selected=[d.budget for d in schedule], candidates=len(summaries),
                                  prefetch=[d.prefetch for d in schedule], runs=runs)), flush=True)
