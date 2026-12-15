#!/usr/bin/env python3
"""DFlash2 native-spec ABBA bench for Qwen4-35B-A3B (Spark GB10 receipt).

Arms:
  natorig : build-ls llama-server, no speculation
  dflash2 : same + -md <draft.gguf> --spec-type draft-dflash2 --spec-draft-n-max N

Completions use a frozen prompt set with the same chat-template wrapper as
the frozen5/frozen4q3 harnesses. Token ids are recorded for greedy parity.

Env:
  DF2_ROOT       scratch root holding frozen3-prompts.json (default /tmp/nsbench)
  DF2_SERVER     llama-server binary (default $DF2_ROOT/../llama-q4/build-ls/bin/llama-server)
  DF2_MODEL      target GGUF
  DF2_DRAFT      DFlash2 drafter GGUF
  DF2_PROMPTS    prompts JSON with a "prompts" object {name: question}
  DF2OUT         output dir under DF2_ROOT (default dflash2)
  DF2_NMAX       --spec-draft-n-max (default 4; foobarbif README: clamp 3-4
                 for the 256-expert MoE, never set --spec-draft-p-min > 0)
  DF2_MAXTOK     max_tokens per completion (default 256)
  DF2_REPS       reps per arm per prompt (default 2)
  DF2_ORDER      comma-separated arm order (default natorig,dflash2,dflash2,natorig)
  DF2_PORT       first port (default 18310)
  DF2_CTX        server context (default 8192)
"""
import json, os, statistics, subprocess as sp, sys, time
import urllib.request as u
from pathlib import Path

ROOT = Path(os.environ.get('DF2_ROOT', '/tmp/nsbench'))
OUT = ROOT / os.environ.get('DF2OUT', 'dflash2')
OUT.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get('DF2_MODEL')
DRAFT = os.environ.get('DF2_DRAFT')
SRV = os.environ.get(
    'DF2_SERVER', str(ROOT / '../llama-q4/build-ls/bin/llama-server'))
PROMPTS = json.loads(Path(os.environ.get(
    'DF2_PROMPTS', str(ROOT / 'frozen3-prompts.json'))).read_text())['prompts']
N_MAX = os.environ.get('DF2_NMAX', '4')
MAX_TOKENS = int(os.environ.get('DF2_MAXTOK', '256'))
PORT_BASE = int(os.environ.get('DF2_PORT', '18310'))
if not MODEL or not DRAFT:
    sys.exit('set DF2_MODEL and DF2_DRAFT to GGUF paths')

PIN = dict(LS_CUDA_VERIFY='1', LS_Q4_SPLIT_VERIFY='1', LS_Q4_FA256='1')


def wrap(q):
    return ('<|im_start|>user\n' + q + ' /no_think<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def envm(extra):
    return (os.environ | dict(
        PATH='/usr/bin:/bin',
        LD_LIBRARY_PATH=str(Path(SRV).parent),
        HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='0',
        LLAMA_ARG_THREADS='4', LLAMA_ARG_THREADS_BATCH='4',
        XDG_RUNTIME_DIR=str(OUT),
    ) | PIN | extra)


def get(url, data=None, timeout=600):
    req = u.Request(url, json.dumps(data).encode(), {'Content-Type': 'application/json'}) if data \
        else u.Request(url)
    with u.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def boot(arm, port):
    cmd = [str(SRV), '-m', MODEL, '-ngl', '999', '-fa', 'on',
           '-c', os.environ.get('DF2_CTX', '8192'), '--host', '127.0.0.1',
           '--port', str(port), '--alias', arm]
    if arm == 'dflash2':
        cmd += ['-md', DRAFT, '--spec-type', 'draft-dflash2',
                '--spec-draft-n-max', N_MAX]
    log = open(OUT / f'server-{arm}-{port}.log', 'wb')
    p = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT,
                 env=envm({}), start_new_session=True)
    base = f'http://127.0.0.1:{port}'
    deadline = time.monotonic() + 900
    while p.poll() is None and time.monotonic() < deadline:
        try:
            get(base + '/v1/models', timeout=10)
            return base, p, log
        except OSError:
            time.sleep(0.3)
    p.kill()
    raise RuntimeError(f'{arm} failed to boot')


def run_arm(arm, port):
    base, p, log = boot(arm, port)
    rows = []
    try:
        for rep in range(int(os.environ.get('DF2_REPS', '2'))):
            for name, q in PROMPTS.items():
                t0 = time.monotonic()
                d = get(base + '/v1/completions', {
                    'model': arm, 'prompt': wrap(q),
                    'max_tokens': MAX_TOKENS, 'temperature': 0,
                    'return_tokens': True})
                wall = time.monotonic() - t0
                tm = d.get('timings', {})
                ch = d['choices'][0]
                rows.append(dict(
                    arm=arm, rep=rep, name=name,
                    tok_s=tm.get('predicted_per_second'),
                    n=tm.get('predicted_n'), wall=wall,
                    draft_n=tm.get('draft_n'),
                    draft_acc=tm.get('draft_n_accepted'),
                    ids=ch.get('token_ids') or ch.get('tokens'),
                    text=ch.get('text', '')[-400:]))
                print(f'{arm} r{rep} {name}: '
                      f'{tm.get("predicted_per_second", 0):.2f} tok/s '
                      f'acc {tm.get("draft_n_accepted")}/{tm.get("draft_n")}',
                      flush=True)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except sp.TimeoutExpired:
            p.kill()
        log.close()
    return rows


def main():
    order = os.environ.get('DF2_ORDER', 'natorig,dflash2,dflash2,natorig').split(',')
    all_rows = []
    port = PORT_BASE
    for arm in order:
        all_rows += run_arm(arm, port)
        port += 1
    out = OUT / 'rows.jsonl'
    with out.open('w') as f:
        for r in all_rows:
            f.write(json.dumps(r) + '\n')
    for arm in ('natorig', 'dflash2'):
        xs = [r['tok_s'] for r in all_rows if r['arm'] == arm and r['tok_s']]
        if xs:
            print(f'{arm}: median {statistics.median(xs):.2f} tok/s '
                  f'(n={len(xs)}, mean {statistics.mean(xs):.2f})')
    by_key = {}
    for r in all_rows:
        by_key.setdefault((r['rep'], r['name']), {})[r['arm']] = r.get('ids')
    scored = {k: {a: v for a, v in v.items() if v} for k, v in by_key.items()}
    scored = {k: v for k, v in scored.items() if len(v) >= 2}
    same = sum(1 for v in scored.values()
               if len({json.dumps(x) for x in v.values()}) == 1)
    print(f'parity: {same}/{len(scored)} (rep,name) groups with ids on >=2 arms identical '
          f'({len(scored)}/{len(by_key)} groups had ids on >=2 arms)')


if __name__ == '__main__':
    sys.exit(main())
