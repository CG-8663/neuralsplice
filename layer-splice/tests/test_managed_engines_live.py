"""Live gate: `splice-door serve` routes an MLX pack through managed decode on
each mlx-family engine, end to end, and every token equals mlx-lm's own greedy.

For each engine in ENGINES the supervisor's own dry-run plan is launched as is
(door + target worker + draft worker; the native-baseline trial is skipped):

- the plan routes specsplit on that engine, its draft on the same engine, and
  the door names the engine (`--engine`);
- the door answers three prompts built to repeat themselves, [P, greedy(P), P],
  with exactly mlx-lm's greedy ids (mlx_lm.generate.generate_step, a separate
  process: the reference is not the worker under test);
- /v1/splice/stats reports mode=managed-decode, the engine, offered > 0 and
  0 < accepted <= offered, so drafts were proposed, verified and rolled back.

Inputs (all required; a missing one fails, this gate does not skip):

    MLX_PY=<python with mlx + mlx-lm>  MODEL=<MLX/HF pack dir>
    DRAFT=<same-tokenizer pack dir>    SPLICE_CORE_BIN=<splice-core>
    ENGINES=mlx-lm,omlx  (default)     OMLX_SRC=<oMLX checkout> for omlx

    python3 -m pytest -q layer-splice/tests/test_managed_engines_live.py
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from layersplice import adapters, mailbox as mb  # noqa: E402

N_NEW = 48
PROMPTS = ["Count from one to twenty in words:", "def fibonacci(n):\n    return",
           "The quick brown fox jumps over"]
REFERENCE = r"""
import json, sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
model, tok = load(sys.argv[1])
n = int(sys.argv[2])
def greedy(ids, k):
    return [int(t) for (t, _), _ in zip(generate_step(mx.array(ids), model, max_tokens=k), range(k))]
out = []
for text in json.loads(sys.argv[3]):
    p = tok.encode(text)
    ids = p + greedy(p, 24) + p  # the prompt repeats itself, so a draft can land
    out.append({"ids": ids, "ref": greedy(ids, n)})
print(json.dumps(out))
"""


def _need(name):
    value = os.environ.get(name, "")
    if not value:
        pytest.fail(f"{name} is required; the live gate does not skip")
    return value


def _engines():
    return [e for e in os.environ.get("ENGINES", "mlx-lm,omlx").split(",") if e]


@pytest.fixture(scope="module")
def reference():
    out = subprocess.run([_need("MLX_PY"), "-c", REFERENCE, _need("MODEL"), str(N_NEW), json.dumps(PROMPTS)],
                         capture_output=True, text=True, timeout=1800, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _plan(engine, port):
    """The supervisor's own plan with only `engine` spawnable among the mlx family."""
    env = dict(os.environ)
    for other in ("omarchy-mlx", "mlx-lm", "omlx", "mlx-serve", "phosphene"):
        env[f"LS_{other.upper().replace('-', '_')}_PY"] = (
            _need("MLX_PY") if other == engine else "/nonexistent")
    door = shutil.which("splice-door") or pytest.fail("splice-door is not installed")
    out = subprocess.run([door, "serve", "--model", _need("MODEL"), "--draft", _need("DRAFT"),
                          "--spec-k", "4", "--metacontroller", "online", "--no-persist-state",
                          "--port", str(port), "--dry-run"],
                         env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout), env


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as r:
        return json.load(r)


@pytest.mark.parametrize("engine", _engines())
def test_managed_decode_on_the_engine_is_token_exact(engine, reference):
    if engine == "omlx":
        _need("OMLX_SRC")
    _need("SPLICE_CORE_BIN")
    port = _free_port()
    d, env = _plan(engine, port)
    stages, door = d["plan"]["stages"], d["door"]
    assert [s["engine"] for s in stages] == [engine, engine], stages
    assert Path(stages[0]["argv"][1]).name == Path(adapters.SPECS[engine]["worker"]).name
    assert door[door.index("--engine") + 1] == engine
    assert door[door.index("--spec-k") + 1] == "4" and "--drafter" in door
    procs = []
    try:
        procs.append(subprocess.Popen(door, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True))
        out_chan = stages[0]["argv"][stages[0]["argv"].index("--chan-out") + 1]
        deadline = time.monotonic() + 120
        while not os.path.exists(mb.channel_path(d["session"], out_chan)):
            assert procs[0].poll() is None and time.monotonic() < deadline, "door exited or made no channels"
            time.sleep(0.1)
        for st in stages:
            procs.append(subprocess.Popen(st["argv"], env=env | st["env"], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True))
        deadline = time.monotonic() + 900
        for st in stages:
            while not os.path.exists(st["ready_file"]):
                assert all(p.poll() is None for p in procs), "a worker or the door exited"
                assert time.monotonic() < deadline, "workers never became ready"
                time.sleep(0.5)
        for case in reference:
            body = json.dumps(dict(prompt_token_ids=case["ids"], max_tokens=N_NEW, temperature=0)).encode()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/completions", body, timeout=900) as r:
                got = json.load(r)["choices"][0]["token_ids"]
            assert got == case["ref"], f"{engine}: managed ids diverge from mlx-lm greedy"
        stats = _get(port, "/v1/splice/stats")
        spec = stats["spec"]
        assert (stats["mode"], stats["engine"], stats["requests"]) == ("managed-decode", engine, len(reference))
        assert spec["offered"] > 0 and 0 < spec["accepted"] <= spec["offered"], spec
        print(f"{engine}: {len(reference)} prompts token-exact, {spec['accepted']}/{spec['offered']} drafts accepted")
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=30)
        mb.destroy(d["session"])
        for st in stages:
            Path(st["ready_file"]).unlink(missing_ok=True)
