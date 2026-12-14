import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess as sp
import sys
import time
import urllib.request as http
from pathlib import Path

root = Path.cwd()
model = root / 'models/Inkling-2-Mini-UD-Q4_K_XL.gguf'
stock = root / 'stock-build/bin/llama-server'
core = root / 'bench-core'
code = root / 'bench-hc'
worker = code / 'layer-splice/native/ls-worker-llamacpp'
output = root / 'results/inkling-abba'
threads = 4
context = 512
max_tokens = 24
names = ('python', 'math', 'copy', 'prose', 'list', 'retrieval')
controls = ('plain', 'ngram3', 'ngram8')


def rpc(port, route, body=None):
    raw = None if body is None else json.dumps(body).encode()
    req = http.Request(f'http://127.0.0.1:{port}/{route}', raw, {'Content-Type': 'application/json'})
    with http.urlopen(req, timeout=120) as r:
        return json.load(r)


def terminate(p):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=15)
    except sp.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=5)


def wait_ready(p, port, native, log):
    until = time.monotonic() + 130
    while time.monotonic() < until and p.poll() is None:
        try:
            status = rpc(port, 'health' if native else 'v1/splice/ready')
            if (status.get('status') == 'ok' if native else status.get('ready') is True):
                return
        except OSError:
            time.sleep(0.15)
    raise RuntimeError(log.read_text()[-5000:])


def assert_gpu_worker(p, native, log, tag):
    if not native:
        worker_log = Path(f'/tmp/splice-splice{p.pid}-stage0.log')
        assert worker_log.is_file(), worker_log
        log = output / f'{tag}-worker.log'
        log.write_text(worker_log.read_text())
    assert re.search(r'offloaded 49/49 layers to GPU', log.read_text()), log


@contextlib.contextmanager
def serve(arm, tag):
    assert sp.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip() == ''
    native = arm != 'online'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               XDG_RUNTIME_DIR=str(output / tag), HOME=str(output / tag))
    env.pop('LS_CUDA_VERIFY', None)
    env.pop('LS_SNAP_STATE', None)
    env.pop('LD_LIBRARY_PATH', None)
    (output / tag).mkdir(mode=0o700)
    if native:
        cmd = [str(stock), '-lv', '4', '--model', str(model), '--host', '127.0.0.1', '--port', str(port),
               '--n-gpu-layers', '99', '--parallel', '1', '--ctx-size', str(context), '--threads', str(threads),
               '--threads-batch', str(threads), '--temp', '0', '--seed', '1']
        if arm == 'plain':
            cmd += ['--spec-type', 'none']
        else:
            n = arm.removeprefix('ngram')
            cmd += ['--spec-type', 'ngram-simple', '--spec-ngram-simple-size-n', n,
                    '--spec-ngram-simple-size-m', n, '--spec-ngram-simple-min-hits', '1']
    else:
        env.update(SPLICE_CORE_BIN=str(core), LS_LLAMACPP_BIN=str(root / 'bench-worker-4'),
                   LS_LLAMACPP_CPU_BIN=str(root / 'no-cpu-worker'),
                   LS_TOKENIZER_BIN=str(root / 'bench-tokenizer-cpu'),
                   LS_LLAMA_SERVER_BIN=str(stock), LD_LIBRARY_PATH=str(root / 'verify-build/bin'),
                   PYTHONPATH=f'{code}/layer-splice:{code}/xkv-bridge')
        cmd = [sys.executable, '-m', 'layersplice.splice_cli', 'serve', '--model', str(model), '--port', str(port),
               '--metacontroller', 'online', '--meta-max-k', '8', '--splice-only', '--n-ctx', str(context),
               '--ready-wait', '105', '--respawn-wait', '90']
    log = output / f'{tag}.log'
    (output / f'{tag}.argv.json').write_text(json.dumps(cmd))
    with log.open('wb') as f:
        p = sp.Popen(cmd, env=env, stdout=f, stderr=sp.STDOUT, start_new_session=True)
        try:
            wait_ready(p, port, native, log)
            gpu = sp.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
            # The weight tensor set is ~16.4 GiB. A CPU route or another GPU process must not silently count.
            gpu_lines = [line for line in gpu.strip().splitlines() if line]
            assert len(gpu_lines) == 1 and int(gpu_lines[0].split(',')[1]) > 16000, gpu
            yield port, gpu.strip()
            assert_gpu_worker(p, native, log, tag)
        finally:
            terminate(p)


def complete(port, arm, tokens, length):
    if arm == 'online':
        reply = rpc(port, 'v1/completions', dict(prompt_token_ids=tokens, max_tokens=length, temperature=0, stream=False))
        result = reply['choices'][0]
        actual = result.get('token_ids', reply.get('token_ids'))
        counters = {}
    else:
        result = rpc(port, 'completion', dict(prompt=tokens, n_predict=length, return_tokens=True, temperature=0,
                                               seed=1, cache_prompt=False, stream=False))
        actual = result['tokens']
        counters = result.get('timings', {})
    assert isinstance(actual, list) and 0 < len(actual) <= length and all(isinstance(t, int) and t >= 0 for t in actual), actual
    return actual, {k: counters[k] for k in ('draft_n', 'draft_n_accepted') if k in counters}


def sample(arm, tag, prompts, warm, reverse=False):
    with serve(arm, tag) as (port, gpu):
        complete(port, arm, warm, 8)
        before = rpc(port, 'v1/splice/stats')['spec'] if arm == 'online' else {}
        rows = []
        for name in (names[::-1] if reverse else names):
            t0 = time.perf_counter_ns()
            ids, spec = complete(port, arm, prompts[name], max_tokens)
            dt = time.perf_counter_ns() - t0
            rows.append(dict(name=name, input_ids=prompts[name], token_ids=ids, wall_ns=dt, speculative=spec))
        after = rpc(port, 'v1/splice/stats')['spec'] if arm == 'online' else {}
        spec = {k: after[k] - before[k] for k in after}
    receipt = dict(arm=arm, rows=rows, gpu=gpu, speculative_delta=spec)
    (output / f'{tag}.json').write_text(json.dumps(receipt))
    print('ARM', tag, sum(row['wall_ns'] for row in rows) / 1e9, spec, flush=True)
    return receipt


def filehash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    output.mkdir(mode=0o700)
    corpus = json.loads((root / 'inkling-prompts.json').read_text())
    assert len(corpus) == len(names)
    with serve('plain', 'freeze') as (port, _):
        def tokens(text):
            return rpc(port, 'tokenize', {'content': text, 'add_special': True})['tokens']
        prompts = {name: tokens(text) for name, text in zip(names, corpus, strict=True)}
        warm = tokens('Describe the ocean in one sentence:')
    assert all(0 < len(ids) <= context - max_tokens for ids in prompts.values())
    (output / 'frozen.json').write_text(json.dumps(dict(prompts=prompts, warmup=warm, n_predict=max_tokens, n_ctx=context,
                                                       sha256={str(p.relative_to(root)): filehash(p) for p in
                                                               (stock, model, core, worker, code/'layer-splice/native/ls-tokenizer', root/'inkling-abba.py',
                                                                root/'bench-tokenizer-cpu', root/'bench-worker-4',
                                                                root/'inkling-prompts.json', root/'stock-build/bin/libggml-cuda.so',
                                                                root/'verify-build/bin/libggml-cuda.so')})))
    summary = {}
    stock_ref = {}
    for control in controls:
        pairs = []
        for i in range(4):
            order = (control, 'online') if i % 2 == 0 else ('online', control)
            runs = {arm: sample(arm, f'{control}-{i+1}-{arm}', prompts, warm, bool(i % 2)) for arm in order}
            a, b = runs[control], runs['online']
            left = {row['name']: row['token_ids'] for row in a['rows']}
            right = {row['name']: row['token_ids'] for row in b['rows']}
            if control == 'plain' and not stock_ref:
                stock_ref = left
            mismatches = [name for name in names if left[name] != stock_ref[name] or right[name] != stock_ref[name]]
            ca, cb = [sum(row['wall_ns'] for row in r['rows']) for r in (a, b)]
            pairs.append(dict(order=order, mismatches=mismatches, baseline_ns=ca, online_ns=cb, ratio=ca/cb,
                              online_spec=b['speculative_delta'], native_spec={k: sum(row['speculative'].get(k, 0) for row in a['rows'])
                                                                              for k in ('draft_n', 'draft_n_accepted')}))
        summary[control] = dict(pairs=pairs, matched_requests=sum(len(names) - len(p['mismatches']) for p in pairs),
                                median_paired_ratio=statistics.median(p['ratio'] for p in pairs),
                                aggregate_ratio=sum(p['baseline_ns'] for p in pairs) / sum(p['online_ns'] for p in pairs))
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print('CONTROL', control, summary[control], flush=True)
    return int(not all(qualifies(control, s) for control, s in summary.items()))


def qualifies(control, s):
    return (s['matched_requests'] == 24
            and all(p['ratio'] > 1 for p in s['pairs'])
            and any(p['online_spec'].get('accepted', 0) > 0 for p in s['pairs'])
            and (control == 'plain' or any(p['native_spec']['draft_n_accepted'] > 0 for p in s['pairs'])))


if __name__ == '__main__':
    sys.exit(main())
