"""NeuralSplice E2E verification: live multi-host runs of all pillars on real lab hardware.

Runs on a driver host with ssh access to the lab peers (measured run: driver = any
host that reaches the DGX Spark at PREFILL_ADDR and the 16-inch M1 Max at DECODE_SSH).
All long-running services are killed on exit. Emits per-pillar JSON receipts under
OUT plus a merged summary.

Pillars (each prints a gate table; the merged verdict needs all true):
  1_xkv        llama.cpp prefill-node on the prefill host streams KV over XKV to an
               MLX decode service on the decode host. Gates: every remote run's
               first_difference null, or the divergence is a near-tie on BOTH
               sides (remote and local margins both < 1.25 at the flip, i.e.
               cross-quantization greedy noise), and remote ready_s beats local.
               A divergence where either side was confident is a real parity
               miss, not noise.
  2_router     `hccomposer route` over live llama-servers on both hosts. Gates: an
               empty parity ledger gates the xkv mode to the single-engine fallback;
               the live parity run executes the real slot handoff; a forced request
               through the mode label completes across hosts.
  3_specfabric `bench_lan` draft->verify across hosts. Gates: token_parity true,
               lossless true; speedup recorded (composed < baseline is the known
               llama.cpp HTTP verify cost until per-position logits land).
  4_endpoint   the unified NeuralSplice front door (`splice serve`) over the same route file as P2.
               Gates: /v1/models lists "splice" plus every mode label;
               /v1/completions and /v1/chat/completions answer both buffered
               JSON and streamed SSE (data: frames ending in [DONE]);
               /v1/splice/status and /v1/splice/plan answer; a forced request
               through the xkv mode label executes the cross-host handoff.

usage:
  python tools/splice_e2e_verify.py --repo REPO --out RECEIPT_DIR \
      --prefill-ssh <prefill-host> --prefill-addr <prefill-ip> \
      --decode-ssh <decode-host> --decode-addr <decode-ip> \
      --prefill-py <py> --decode-py <py> \
      --llama-src <dir> --llama-build <dir> --gguf <path> \
      --config-json <path> --hf-dir <dir> --corpus-glob '<glob>' \
      --decode-llama-server <path> --decode-gguf <path> [--pillars 1,2,3,4]
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CHILDREN = []


def log(m):
    print(f"[splice-e2e {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sh(host, cmd, timeout=900):
    full = cmd if host is None else f"ssh -o ConnectTimeout=10 -o BatchMode=yes {shlex.quote(host)} {shlex.quote(cmd)}"
    p = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", (p.stderr or "")[-800:]


def spawn(host, cmd, logpath):
    # sh -c so shell builtins like `cd` inside cmd work under nohup; setsid puts the
    # whole tree in one process group so cleanup's group kill reaches the real server,
    # not just the sh wrapper of a compound command
    remote = f"nohup setsid sh -c {shlex.quote(cmd)} > {shlex.quote(logpath)} 2>&1 < /dev/null & echo $!"
    full = remote if host is None else f"ssh -o ConnectTimeout=10 -o BatchMode=yes {shlex.quote(host)} {shlex.quote(remote)}"
    # The remote command backgrounds itself and echoes the setsid leader's pid;
    # run() returns as soon as the wrapper exits, and the echoed pid is the one
    # cleanup must kill — recording the wrapper's own pid leaves the real
    # service running (a stale server can then answer the next run's probes).
    r = subprocess.run(full, shell=True, capture_output=True, text=True)
    pid = int(r.stdout.strip().splitlines()[-1])
    CHILDREN.append((host, pid))
    return pid


def cleanup():
    for host, pid in CHILDREN:
        c = f"kill -- -{pid} 2>/dev/null; kill {pid} 2>/dev/null; rm -f /dev/shm/splice-xslots/*.bin /dev/shm/splice-sslots/*.bin; rmdir /dev/shm/splice-xslots /dev/shm/splice-sslots 2>/dev/null"
        subprocess.run(c if host is None else f"ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(c)}",
                       shell=True, capture_output=True)


def wait_http(url, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3):
                return True
        except Exception:
            try:
                with urllib.request.urlopen(url + "/v1/health", timeout=3):
                    return True
            except Exception:
                time.sleep(1)
    return False


def wait_health(host, port, timeout=300):
    """/health over ssh: llama-server binds its listen port before the model finishes loading."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, _, _ = sh(host, f"curl -sf -m3 http://127.0.0.1:{port}/health", timeout=15)
        if rc == 0:
            return True
        time.sleep(2)
    return False


def wait_listen(host, port, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc, o, _ = sh(host, f"ss -tln | grep -q ':{port} ' && echo UP", timeout=15)
        if rc == 0 and "UP" in o:
            return True
        time.sleep(2)
    return False


def stage(host, repo, dest):
    rc, _, e = sh(host, f"mkdir -p {shlex.quote(dest)}")
    assert rc == 0, e
    p = subprocess.run(f"rsync -az --delete {shlex.quote(repo)}/ {shlex.quote(host)}:{shlex.quote(dest)}/",
                       shell=True, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, f"rsync {host}: {p.stderr[-200:]}"


def post_json(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


NEAR_TIE_MARGIN = 1.25


def p1_evaluate(rec):
    """Score a service-sweep record: every remote run needs a local baseline, and
    then passes parity when first_difference is null or when BOTH sides' margins
    at the flip are below NEAR_TIE_MARGIN (cross-quantization near-tie noise). A
    confident disagreement on either side, or a remote run with no local
    comparison, is a real parity miss."""
    parity, wins, near_tie = [], [], []
    for r in rec["runs"]:
        rem = r.get("remote")
        if not rem:
            continue
        # the sweep records remote and local on the same (n_tokens, rep) row;
        # the baseline must come from that row — never another repeat's
        loc = r.get("local")
        if not loc:
            # a remote run with no local baseline proves neither parity nor the
            # ready-time win — count it as failed on both
            parity.append(False)
            wins.append(False)
            near_tie.append({"n": r["n_tokens"], "at": None, "remote_margin": None,
                             "local_margin": None, "near_tie": False,
                             "missing_local_baseline": True})
            continue
        fd = rem.get("first_difference")
        if fd is None:
            parity.append(True)
        else:
            rm = rem["margins"][fd]
            lm = loc.get("margins", [None] * 999)[fd] if fd < len(loc.get("margins", [])) else None
            tie = (rm is not None and rm < NEAR_TIE_MARGIN) and (lm is not None and lm < NEAR_TIE_MARGIN)
            parity.append(tie)
            near_tie.append({"n": r["n_tokens"], "at": fd, "remote_margin": rm, "local_margin": lm,
                             "near_tie": tie})
        wins.append(rem["timings"]["ready_s"] < loc["timings"]["ready_s"])
    return {"ok": bool(parity) and all(parity) and all(wins),
            "parity_runs": parity, "near_tie_divergences": near_tie,
            "ready_wins": wins, "summary": rec.get("summary"), "receipt": "p1-sweep.json"}


def parse_sse_frames(text):
    """Parse an SSE response body into (frames, done): every data: payload before
    the terminal data: [DONE] must decode as JSON; anything after [DONE] — a
    second [DONE] included — makes the stream invalid."""
    frames, done = [], False
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if done:
            raise ValueError("SSE data frame after [DONE]")
        if body == "[DONE]":
            done = True
        else:
            frames.append(json.loads(body))
    return frames, done


def pillar1_xkv(a):
    """Verified live 2026-12-10: GB10 llama.cpp Q8_0 prefill -> Apple MLX 4bit decode."""
    log("P1: stage + build xkv_llama_tool on prefill host")
    stage(a.prefill_ssh, a.repo, a.prefill_repo)
    if a.decode_ssh:
        stage(a.decode_ssh, a.repo, a.decode_repo)
    rc, o, e = sh(a.prefill_ssh,
        f"cd {a.prefill_repo}/xkv-bridge/tools && [ -x ./xkv_llama_tool ] || "
        f"g++ -O2 -std=c++17 xkv_llama_tool.cpp -o xkv_llama_tool "
        f"-I{a.llama_src}/include -I{a.llama_src}/src -I{a.llama_src}/ggml/include "
        f"-L{a.llama_build} -lllama -Wl,-rpath,{a.llama_build}", timeout=600)
    assert rc == 0, f"build: {e}"
    log("P1: prefill-node")
    spawn(a.prefill_ssh,
        f"cd {a.prefill_repo} && LD_LIBRARY_PATH={a.llama_build} "
        f"XKV_NGL=99 XKV_NCTX={a.nctx} XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge "
        f"{a.prefill_py} xkv-bridge/tools/xkv_disagg.py prefill-node "
        f"{a.prefill_repo}/xkv-bridge/tools/xkv_llama_tool {a.gguf} {a.config_json} {a.p1_prefill_port} {a.kv_type} "
        f"--bind {a.prefill_addr} --allow {a.decode_addr}",
        "/tmp/splice-p1-prefill.log")
    assert wait_listen(a.prefill_ssh, a.p1_prefill_port), "prefill-node never listened"
    log("P1: MLX decode service")
    spawn(a.decode_ssh,
        f"cd {a.decode_repo} && PYTHONPATH=xkv-bridge {a.decode_py} -m xkv.service "
        f"{a.p1_decode_port} mlx {a.mlx} float16 512 --allow-prefill {a.prefill_addr}:{a.p1_prefill_port}",
        "/tmp/splice-p1-decode.log")
    assert wait_listen(a.decode_ssh, a.p1_decode_port, 420), "decode service never listened"
    log("P1: prompts + service-sweep")
    rc, o, e = sh(a.decode_ssh,
        f"cat {a.corpus_glob} > /tmp/splice-corpus.txt 2>/dev/null; "
        f"cd {a.decode_repo} && PYTHONPATH=xkv-bridge {a.decode_py} xkv-bridge/tools/xkv_disagg.py prompts "
        f"{a.hf_dir} /tmp/splice-corpus.txt /tmp/splice-prompts.npz " + " ".join(map(str, a.lengths)))
    assert rc == 0, f"prompts: {e}"
    rc, o, e = sh(a.decode_ssh,
        f"cd {a.decode_repo} && PYTHONPATH=xkv-bridge {a.decode_py} xkv-bridge/tools/xkv_disagg.py service-sweep "
        f"http://127.0.0.1:{a.p1_decode_port} remote={a.prefill_addr}:{a.p1_prefill_port} "
        f"/tmp/splice-prompts.npz {a.repeat} {a.n_gen}", timeout=3600)
    assert rc == 0, f"sweep: {e}"
    rec = json.loads(o[o.index("{"):])
    (a.out / "p1-sweep.json").write_text(json.dumps(rec, indent=1))
    return p1_evaluate(rec)


def pillar2_router(a):
    """Verified live 2026-12-10: gated -> single:apple; forced xkv executes the slot handoff."""
    work = "/tmp/splice-p2"
    log("P2: engines up")
    spawn(a.prefill_ssh,
        f"mkdir -p /dev/shm/splice-xslots && LD_LIBRARY_PATH={a.llama_build} {a.llama_build}/llama-server "
        f"-m {a.gguf} -ngl 99 -c 32768 --parallel 1 --cache-ram 0 --no-cache-prompt "
        f"--slot-save-path /dev/shm/splice-xslots --host 0.0.0.0 --port {a.p2_engine_port}",
        "/tmp/splice-p2-remote.log")
    spawn(a.prefill_ssh,
        f"cd {a.prefill_repo} && PYTHONPATH=composer/src {a.prefill_py} -m hccomposer.cli slot-relay "
        f"/dev/shm/splice-xslots --bind 0.0.0.0 --allow {a.decode_addr} --port {a.p2_relay_port}",
        "/tmp/splice-p2-relay.log")
    spawn(a.decode_ssh,
        f"mkdir -p /dev/shm/splice-sslots && {a.decode_llama_server} -m {a.decode_gguf} "
        f"-ngl 99 -c 32768 --parallel 1 --cache-ram 0 --no-cache-prompt "
        f"--slot-save-path /dev/shm/splice-sslots --device {a.decode_device} --host 127.0.0.1 --port {a.p2_local_port}",
        "/tmp/splice-p2-local.log")
    assert wait_http(f"http://{a.prefill_addr}:{a.p2_engine_port}"), "remote engine down"
    assert wait_http(f"http://127.0.0.1:{a.p2_local_port}") if a.decode_ssh is None else wait_health(a.decode_ssh, a.p2_local_port), "local engine down"
    assert wait_listen(a.prefill_ssh, a.p2_relay_port, 120), "relay down"

    log("P2: plan + route files")
    plan = {
        "model": a.model_shape,
        "engines": {e: f"{e}.json" for e in a.bench_files},
        "links": {"prefill-decode": "link.json"},
        "modes": a.modes,
    }
    route = {"plan": "plan.json", "ledger": "ledger", "engines": a.route_engines}
    rc, _, e = sh(a.decode_ssh, f"mkdir -p {work}/identity {work}/ledger")
    assert rc == 0, e
    p = subprocess.run(f"rsync -az {shlex.quote(str(a.inputs))}/ {shlex.quote(a.decode_ssh)}:{work}/",
                       shell=True, capture_output=True, text=True)
    assert p.returncode == 0, f"inputs rsync: {p.stderr[-200:]}"
    body = json.dumps(plan, indent=1) + "\nXEOF\ncat > route.json <<'XEOF'\n" + json.dumps(route, indent=1)
    rc, _, e = sh(a.decode_ssh, f"cd {work} && cat > plan.json <<'XEOF'\n{body}\nXEOF")
    assert rc == 0, e

    log("P2: router up")
    spawn(a.decode_ssh,
        f"cd {work} && PYTHONPATH={a.decode_repo}/composer/src {a.decode_py} -m hccomposer.cli route "
        f"route.json --bind 127.0.0.1 --port {a.p2_route_port}",
        "/tmp/splice-p2-route.log")
    rc, o, _ = sh(a.decode_ssh, "sleep 3; ss -tln | grep -c ':47730 ' || true", timeout=30)

    log("P2: request while ledger is empty (xkv must gate to single)")
    url = f"http://127.0.0.1:{a.p2_route_port}/v1/completions"
    def request(prompt, model="composer", mt=8):
        cmd = ("curl -s -m300 " + shlex.quote(url) + " -H 'Content-Type: application/json' -d "
               + shlex.quote(json.dumps({"prompt": prompt, "max_tokens": mt, "model": model, "temperature": 0})))
        rc, o, e = sh(a.decode_ssh, cmd, timeout=320)
        assert rc == 0, e
        return json.loads(o)
    r1 = request("Summarize this in one word.")
    gated_ok = r1["composer"]["mode"] == f"single:{a.local_engine_name}"

    log("P2: live parity gate (executes real slot handoffs)")
    ident = next((m["identity"] for m in a.modes if m.get("identity")), None)
    rc, o, e = sh(a.decode_ssh,
        f"cd {work} && PYTHONPATH={a.decode_repo}/composer/src {a.decode_py} -m hccomposer.cli parity "
        f"--reference http://127.0.0.1:{a.p2_local_port} --reference-model qwen3-4b "
        f"--candidate http://127.0.0.1:{a.p2_route_port} --candidate-model {shlex.quote(a.xkv_label)} "
        f"--mode {shlex.quote(a.xkv_label)} --identity {ident} --ledger ledger", timeout=1800)
    assert rc == 0, f"parity: {e}"
    parity_rec = json.loads(o[o.index("{"):])
    (a.out / "p2-parity.json").write_text(json.dumps(parity_rec, indent=1))

    log("P2: forced request through the xkv mode label (live cross-host handoff)")
    r2 = request("Write a haiku about networks.", model=a.xkv_label, mt=32)
    (a.out / "p2-route.json").write_text(json.dumps({"gated": r1, "forced": r2}, indent=1))
    forced_ok = r2["composer"]["mode"] == a.xkv_label and r2["composer"]["forced"] and r2.get("choices")
    return {"ok": gated_ok and bool(forced_ok) and parity_rec.get("prompts"),
            "gated_mode": r1["composer"]["mode"], "gated_list": r1["composer"].get("gated"),
            "parity_passed": parity_rec.get("passed"), "parity_reasons": parity_rec.get("reasons"),
            "forced_mode": r2["composer"]["mode"], "receipt": "p2-route.json"}


def pillar3_specfabric(a):
    log("P3: bench_lan draft -> verify across hosts")
    rc, o, e = sh(a.decode_ssh,
        f"cd {a.decode_repo} && PYTHONPATH=spec-fabric/src {a.decode_py} -m specfabric.drivers.bench_lan "
        f"--draft-url http://{a.prefill_addr}:{a.p2_engine_port} "
        f"--verify-url http://127.0.0.1:{a.p2_local_port} "
        f"--n-tokens 48 --depth 4 --label splice-e2e --out /tmp/splice-p3-bench.json",
        timeout=1200)
    assert rc == 0, f"bench_lan: {e}"
    rc, o, _ = sh(a.decode_ssh, "cat /tmp/splice-p3-bench.json")
    rec = json.loads(o)
    (a.out / "p3-bench.json").write_text(json.dumps(rec, indent=1))
    return {"ok": rec.get("token_parity") is True and rec.get("lossless") is True,
            "parity_tokens_checked": rec.get("parity_tokens_checked"),
            "speedup": rec.get("speedup"), "baseline_tok_s": rec.get("baseline_tok_s"),
            "composed_tok_s": rec.get("composed_tok_s"), "receipt": "p3-bench.json"}


def p4_evaluate(receipt, required_models, xkv_label):
    """Score the front-door receipt: every advertised field must be present and
    well-formed — HTTP error bodies and missing mode labels do not pass."""
    failures = []
    model_ids = {m.get("id") for m in receipt.get("models", {}).get("data", [])}
    for wanted in required_models:
        if wanted not in model_ids:
            failures.append(f"/v1/models missing {wanted!r}")
    comp = receipt.get("completions_buffered", {})
    chat = receipt.get("chat_buffered", {})
    buffered_ok = bool(comp.get("choices")) and comp["choices"][0].get("text") is not None \
        and bool(comp.get("usage")) \
        and bool(chat.get("choices")) \
        and chat["choices"][0].get("message", {}).get("content") is not None \
        and bool(chat.get("usage"))
    if not buffered_ok:
        failures.append("buffered completions/chat missing choices/text/usage")
    cstream = receipt.get("completions_streamed", [])
    kstream = receipt.get("chat_streamed", [])

    def stream_ok(frames, text_of):
        choices = [f["choices"][0] for f in frames if f.get("choices")]
        return any(text_of(c) for c in choices) and any(c.get("finish_reason") for c in choices)

    streamed_ok = stream_ok(cstream, lambda c: c.get("text")) \
        and stream_ok(kstream, lambda c: (c.get("delta") or {}).get("content")
                      if isinstance(c.get("delta") or {}, dict) else None)
    if not streamed_ok:
        failures.append("streamed completions/chat missing delta frames or a finish frame")
    status = receipt.get("status", {})
    if not status.get("engines") or not status.get("modes") \
            or any("mode" not in m or "runnable" not in m for m in status["modes"]) \
            or any("healthy" not in e for e in status["engines"].values()):
        failures.append("/v1/splice/status missing engines/modes fields")
    plan = receipt.get("plan", {})
    if not plan.get("chosen") or not plan.get("modes"):
        failures.append("/v1/splice/plan missing chosen/modes")
    xkv = receipt.get("completions_xkv", {})
    xkv_ok = (xkv.get("splice", {}).get("mode") == xkv_label and
              xkv["splice"]["composer"].get("forced") is True and
              xkv["splice"]["composer"]["stages"].get("kv_bytes", 0) > 0)
    if not xkv_ok:
        failures.append("forced xkv request did not execute the handoff")
    return {"ok": not failures, "failures": failures,
            "mode": comp.get("splice", {}).get("mode"), "models": sorted(model_ids),
            "buffered_ok": buffered_ok, "streamed_ok": streamed_ok, "xkv_ok": xkv_ok}


def pillar4_endpoint(a):
    """Exercise the unified NeuralSplice front door (splice serve)."""
    work = "/tmp/splice-p2"
    base = f"http://127.0.0.1:{a.p4_splice_port}"
    log("P4: splice front door up")
    # --splice-repo points at a checkout that contains splice_server.py
    rc, o, e = sh(a.decode_ssh,
        f"test -f {a.splice_repo}/composer/src/hccomposer/splice_server.py && echo present", timeout=30)
    assert "present" in o, (f"splice_server.py not found under {a.splice_repo} on the decode host "
                            f"(pass --splice-repo)")
    spawn(a.decode_ssh,
        f"cd {work} && PYTHONPATH={a.splice_repo}/composer/src {a.decode_py} -m hccomposer.cli "
        f"serve route.json --bind 127.0.0.1 --port {a.p4_splice_port}",
        "/tmp/splice-p4-front.log")
    assert wait_listen(a.decode_ssh, a.p4_splice_port, 60), "splice front door never listened"

    def get(path):
        rc, o, e = sh(a.decode_ssh, f"curl -fsS -m60 {shlex.quote(base + path)}", timeout=90)
        assert rc == 0, f"{path}: HTTP error or empty reply ({e.strip() or o[:200]})"
        return json.loads(o)

    def post(path, payload, timeout=400):
        cmd = ("curl -fsS -m" + str(timeout - 10) + " " + shlex.quote(base + path)
               + " -H 'Content-Type: application/json' -d " + shlex.quote(json.dumps(payload)))
        rc, o, e = sh(a.decode_ssh, cmd, timeout=timeout)
        assert rc == 0, f"{path}: HTTP error ({e.strip() or o[:200]})"
        return json.loads(o)

    def post_sse(path, payload, timeout=400):
        payload = dict(payload, stream=True)
        cmd = ("curl -fsS -N -m" + str(timeout - 10) + " " + shlex.quote(base + path)
               + " -H 'Content-Type: application/json' -d " + shlex.quote(json.dumps(payload)))
        rc, o, e = sh(a.decode_ssh, cmd, timeout=timeout)
        assert rc == 0, f"{path}: HTTP error ({e.strip() or o[:200]})"
        frames, done = parse_sse_frames(o)
        assert frames and done, f"{path}: stream ended without frames/[DONE]"
        return frames

    receipt = {}
    receipt["models"] = get("/v1/models")
    receipt["completions_buffered"] = post("/v1/completions",
        {"prompt": "Say OK.", "max_tokens": 8, "model": "splice", "temperature": 0})
    receipt["completions_streamed"] = post_sse("/v1/completions",
        {"prompt": "Say OK.", "max_tokens": 8, "model": "splice", "temperature": 0})
    receipt["chat_buffered"] = post("/v1/chat/completions",
        {"messages": [{"role": "user", "content": "Say OK."}],
         "max_tokens": 8, "model": "splice", "temperature": 0})
    receipt["chat_streamed"] = post_sse("/v1/chat/completions",
        {"messages": [{"role": "user", "content": "Say OK."}],
         "max_tokens": 8, "model": "splice", "temperature": 0})
    receipt["status"] = get("/v1/splice/status")
    receipt["plan"] = get("/v1/splice/plan?prompt_tokens=2048&max_tokens=16")

    log("P4: forced xkv request through the front door (live handoff)")
    receipt["completions_xkv"] = post("/v1/completions",
        {"prompt": "Write a haiku about networks.", "max_tokens": 32,
         "model": a.xkv_label, "temperature": 0})

    (a.out / "p4-splice.json").write_text(json.dumps(receipt, indent=1))
    required = {"splice", a.xkv_label, f"single:{a.local_engine_name}"}
    verdict = p4_evaluate(receipt, required, a.xkv_label)
    verdict["splice_branch"] = a.splice_branch
    verdict["receipt"] = "p4-splice.json"
    return verdict


VALID_PILLARS = {"1", "2", "3", "4"}


def select_pillars(text):
    """Split a --pillars value into (selected, bad); rejects empty fields and
    anything outside 1,2,3,4 so typos never silently run a partial suite."""
    selected = [s.strip() for s in text.split(",")]
    return [s for s in selected if s in VALID_PILLARS], [s for s in selected if s not in VALID_PILLARS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--inputs", required=True, type=Path,
                   help="dir holding bench-<engine>.json receipts, link.json and identity/ for the plan")
    p.add_argument("--prefill-ssh", default="spark")
    p.add_argument("--prefill-addr", required=True)
    p.add_argument("--decode-ssh", default=None)
    p.add_argument("--decode-addr", required=True)
    p.add_argument("--prefill-repo", default="/tmp/splice-e2e-repo")
    p.add_argument("--decode-repo", default="/tmp/splice-e2e-repo")
    p.add_argument("--prefill-py", required=True,
                   help="python on the prefill host with the xkv/tokenizer deps installed")
    p.add_argument("--decode-py", required=True,
                   help="python on the decode host (e.g. a mlx-omarchy venv)")
    p.add_argument("--llama-src", required=True, help="llama.cpp checkout on the prefill host")
    p.add_argument("--llama-build", required=True,
                   help="llama.cpp build bin dir on the prefill host (carries llama-server)")
    p.add_argument("--gguf", required=True, help="GGUF path on the prefill host")
    p.add_argument("--config-json", required=True, help="HF config.json matching --gguf")
    p.add_argument("--mlx", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    p.add_argument("--hf-dir", required=True,
                   help="HF snapshot dir on the decode host (prompt builder tokenizes with it)")
    p.add_argument("--corpus-glob", required=True,
                   help="shell glob of corpus files on the prefill host, e.g. '<llama-src>/docs/*.md'")
    p.add_argument("--decode-llama-server", required=True,
                   help="llama-server binary on the decode host")
    p.add_argument("--decode-gguf", required=True, help="GGUF path on the decode host")
    p.add_argument("--decode-device", default="Vulkan1")
    p.add_argument("--local-engine-name", default="apple")
    p.add_argument("--xkv-label", default="xkv:spark->apple via prefill-decode")
    p.add_argument("--model-shape", type=json.loads,
                   default={"n_layers": 36, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2})
    p.add_argument("--bench-files", type=json.loads, default={"apple": "bench-apple.json", "spark": "bench-spark.json"})
    p.add_argument("--modes", type=json.loads, default=[
        {"type": "single", "engine": "apple"},
        {"type": "xkv", "prefill": "spark", "decode": "apple", "link": "prefill-decode",
         "layer_pipelined": False, "handoff_s": 0.05, "identity": "identity/xkv-spark-apple.json"}])
    p.add_argument("--route-engines", type=json.loads, default=None,
                   help="route.json engines table; default wires 'apple' to the decode "
                        "loopback door and 'spark' to --prefill-addr")
    p.add_argument("--lengths", type=int, nargs="+", default=[1023, 4095])
    p.add_argument("--nctx", type=int, default=8192)
    p.add_argument("--kv-type", default="f16")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--n-gen", type=int, default=32)
    p.add_argument("--pillars", default="1,2,3,4")
    p.add_argument("--splice-repo", default=None,
                   help="checkout on the decode host that contains hccomposer/splice_server.py; "
                        "defaults to --decode-repo")
    p.add_argument("--splice-branch", default="main",
                   help="informational: which branch --splice-repo tracks, recorded in the receipt")
    for name, port in (("p1-prefill", 47640), ("p1-decode", 47650), ("p2-engine", 47720),
                       ("p2-local", 47721), ("p2-relay", 47722), ("p2-route", 47730),
                       ("p4-splice", 47740)):
        p.add_argument(f"--{name}-port", type=int, default=port)
    a = p.parse_args()
    selected, bad = select_pillars(a.pillars)
    if bad or not selected:
        p.error(f"invalid --pillars {a.pillars!r}: every selection must be one of 1,2,3,4 "
                f"(got {bad or ['<empty>']})")
    a.splice_repo = a.splice_repo or a.decode_repo
    a.route_engines = a.route_engines or {
        "apple": {"url": "http://127.0.0.1:47721", "model": "qwen3-4b",
                  "slot_dir": "/dev/shm/splice-sslots"},
        "spark": {"url": f"http://{a.prefill_addr}:47720", "model": "qwen3-4b",
                  "relay": f"http://{a.prefill_addr}:47722"}}
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "prefill": a.prefill_ssh, "decode": a.decode_ssh, "pillars": {}}
    try:
        if "1" in selected:
            result["pillars"]["1_xkv"] = pillar1_xkv(a)
        if "2" in selected:
            result["pillars"]["2_router"] = pillar2_router(a)
        if "3" in selected:
            result["pillars"]["3_specfabric"] = pillar3_specfabric(a)
        if "4" in selected:
            result["pillars"]["4_endpoint"] = pillar4_endpoint(a)
    finally:
        cleanup()
    result["ok"] = bool(result["pillars"]) and all(v.get("ok") for v in result["pillars"].values())
    (a.out / "splice-e2e.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
