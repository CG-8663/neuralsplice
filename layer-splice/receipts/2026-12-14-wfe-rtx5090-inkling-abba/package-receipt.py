import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

stage = Path(__file__).resolve().parent
results = stage / 'pulled/results'
base = stage / 'receipt-hc/layer-splice/receipts/2026-12-14-wfe-rtx5090-inkling-abba'
abba = results / 'inkling-abba'
summary = json.loads((abba / 'summary.json').read_text())
frozen = json.loads((abba / 'frozen.json').read_text())
assert frozen['sha256']['inkling-abba.py'] == hashlib.sha256((stage / 'inkling-abba.py').read_bytes()).hexdigest()
assert frozen['sha256']['models/Inkling-2-Mini-UD-Q4_K_XL.gguf'] == 'e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3'
assert frozen['n_ctx'] == 512 and frozen['n_predict'] == 24 and len(frozen['prompts']) == 6
read = lambda p: json.loads(p.read_text())
stock_reference = {row['name']: row['token_ids'] for row in read(abba / 'plain-1-plain.json')['rows']}
raw = []
worker_limits = set()
for control, s in summary.items():
    assert len(s['pairs']) == 4
    verdict = []
    for i, p in enumerate(s['pairs'], 1):
        assert p['order'] == ([control, 'online'] if i % 2 else ['online', control])
        arms = [read(abba / f'{control}-{i}-{arm}.json') for arm in (control, 'online')]
        assert all(len(a['rows']) == 6 and len(a['gpu'].splitlines()) == 1 for a in arms)
        assert all(row['input_ids'] == frozen['prompts'][row['name']] for a in arms for row in a['rows'])
        bad = {row['name'] for a in arms for row in a['rows'] if row['token_ids'] != stock_reference[row['name']]}
        assert bad == set(p['mismatches'])
        verdict.append(6 - len(bad))
        t0, t1 = [sum(row['wall_ns'] for row in a['rows']) for a in arms]
        assert (t0, t1) == (p['baseline_ns'], p['online_ns']) and math.isclose(p['ratio'], t0/t1)
        wlog = (abba / f'{control}-{i}-online-worker.log').read_text()
        limits = re.findall(r'verify_limit=(\d+)', wlog)
        assert 'offloaded 49/49 layers to GPU' in wlog and limits
        worker_limits.update(map(int, limits))
        assert 'offloaded 49/49 layers to GPU' in (abba / f'{control}-{i}-{control}.log').read_text()
        raw.extend(dict(control=control, pair=i, **a) for a in arms)
    assert sum(verdict) == s['matched_requests']
assert set(summary) == {'plain', 'ngram3', 'ngram8'} and len(raw) == 24
assert '36/36 rows bit-identical' in (results / 'inkling-benchmark-build-logits.log').read_text()
assert '21/36 rows bit-identical' in (results / 'router-qwen4.log').read_text()
assert 'PASS greedy == VERIFY + reject + continuation' in (results / 'inkling-recurrent-gate.log').read_text()
termination = read(stage / 'inactive')
assert termination['status'] == 'Inactive'

base.mkdir(parents=True, exist_ok=True)
(base / 'raw-abba.json.gz').write_bytes(gzip.compress(json.dumps(raw, separators=(',', ':')).encode(), mtime=0))
logs = {p.name: p.read_text() for p in abba.glob('*.log')}
(base / 'abba-logs.json.gz').write_bytes(gzip.compress(json.dumps(logs, separators=(',', ':')).encode(), mtime=0))
for f in ('frozen.json', 'summary.json'):
    shutil.copyfile(abba / f, base / f)
for f in ('inkling-abba.py', 'inkling-prompts.json', 'test_abba_gates.py', 'trace-rows.cpp', 'probe-router.cpp',
          'bench-worker-4', 'bench-tokenizer-cpu', 'package-receipt.py'):
    shutil.copyfile(stage / f, base / f)
for glob in ('*.sha256', '*.rc', '*verdicts.txt', 'inkling-recurrent-gate.log', 'inkling-abba-run.log'):
    for p in results.glob(glob):
        shutil.copyfile(p, base / p.name)
for f in ('baseline-cloud.sh', 'test_cuda_ple_fattn.cpp', 'check-ple-fa.sh', 'probe-relative-rope.cpp',
          'check-relative-rope.sh', 'check-router.sh'):
    shutil.copyfile(stage / f, base / f)
for f in ('ple-fa-pin.patch', 'relative-rope-pin.patch', 'router-pin.patch'):
    (base / f'{f}.gz').write_bytes(gzip.compress((stage / f).read_bytes(), mtime=0))
for glob in ('ple-fa*.log', 'relative-rope*.log', 'router*.log', 'inkling-benchmark-build-logits.log',
             'inkling-abba-bootstrap*.log', 'stock-server-build.log', 'bench-worker-build.log'):
    for p in results.glob(glob):
        (base / f'{p.name}.gz').write_bytes(gzip.compress(p.read_bytes(), mtime=0))
report = {
    'scope': 'Private experimental CUDA patches and receipts; production admission and default deployment unchanged.',
    'previous_operator_receipt': 'd7c062184c9cacac13591f16e8e41e87b6fb4b11',
    'device': 'Single RTX 5090 SM120; x86_64 Linux',
    'pinned_stock_llama_cpp': 'fb8774a79f7138415cb6d48d5fc85c632bfcdc0f',
    'pinned_worker_and_controller': '99ec5da81a03262ca92adf6987e9aa15c55f9cd4',
    'full_logits': {'inkling': '36/36', 'qwen4': '21/36; ABBA declined'},
    'live_inkling_recurrent_48_slots_verify_commit_replay': 'PASS',
    'benchmarked_worker_verify_limits': sorted(worker_limits),
    'benchmark': 'Four paired ABBA comparisons per native control; six fixed held-out prompts; request wall time excluding load and warm-up; one GPU model process in every arm; live online Neural Reflex does not imply multi-row Inkling VERIFY is enabled.',
    'pairs_vs_unmodified_llama_server': summary,
    'online_spec_totals_all_controls': {key: sum(p['online_spec'][key] for s in summary.values() for p in s['pairs']) for key in ('offered', 'accepted')},
    'runner_rc': int((results / 'inkling-abba.rc').read_text().strip().split('=')[-1]),
    'teardown': {**termination, 'cents_per_hour': 65, 'estimated_compute_usd': round(termination['elapsed_s'] * 0.65 / 3600, 3),
                 'watchdog_minutes': 90, 'jarvis_ml_8091_touched': False},
}
base.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
(base / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(base.iterdir()) if f.name != 'SHA256SUMS'))
print(json.dumps({k: {'matched': v['matched_requests'], 'aggregate': v['aggregate_ratio'], 'median': v['median_paired_ratio']}
                  for k, v in summary.items()}, indent=2))
