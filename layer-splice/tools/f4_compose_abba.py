#!/usr/bin/env python3
"""Pillar F.4: live multi-engine component-composition ABBA vs monoliths.

Runs real-prompt decode through (a) standalone monolith engines and
(b) composed lsp1 worker pipelines (layer split / per-layer attn-mlp hop),
on the same box, ABBA-ordered, with an injected GPU-contention leg and a
live re-plan arm.

Zero mocks: every number is a live process decode over the lsp1 SHM ABI.
Raw decoded text is inspected — an empty choices[].text or empty token
stream fails the rung loudly (protocol failure, not a valid result).

Usage: f4_compose_abba.py <family> <pass> <outdir>

Env (required unless noted):
  LS_F4_SRV      stock llama-server binary
  LS_F4_CLI      stock llama-cli binary (GPU hog)
  LS_F4_WORKER   primary lsp1 worker spec
  LS_F4_WORKER_ALT alternate lsp1 worker spec; required by the replan arm and
                 must differ from LS_F4_WORKER (a command spec is allowed)
  LS_F4_MODELS   GGUF model dir
  LS_F4_LSDIR    layer-splice checkout (for layersplice.mailbox)
  LS_F4_PROMPTS  real-prompt corpus JSON (same schema as spec-bench)
  LS_F4_IDS      dir containing ids-<fam>-<prompt-id>.json (optional)
  LS_F4_CORE     splice-core binary (optional; falls back to PATH or
                 $LS_F4_LSDIR/native/splice-core/zig-out/bin)
  LS_F4_XKV      xkv-bridge checkout dir for the wshare CLI (optional;
                 default $LS_F4_LSDIR/../xkv-bridge)
"""
import json, os, shlex, shutil, struct, subprocess, sys, threading, time, urllib.request

import numpy as np

E = os.environ
HOST = dict(port=int(E.get("LS_F4_PORT", "8290")),
            stock_srv=E["LS_F4_SRV"],
            stock_cli=E["LS_F4_CLI"],
            worker=E["LS_F4_WORKER"],
            worker_alt=E.get("LS_F4_WORKER_ALT", ""),
            models=E["LS_F4_MODELS"])
sys.path.insert(0, E["LS_F4_LSDIR"])
from layersplice import mailbox as mb  # noqa: E402

N_PREDICT = 128
SPLIT_K = 18
FAMS = {
 "qwen8b": dict(target="Qwen_Qwen3-8B-Q4_K_M.gguf", draft="Qwen3-0.6B-Q8_0.gguf",
                t_layers=36, d_layers=28, vocab=151936, n_embd=4096),
 "llama8b": dict(target="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                 draft="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                 t_layers=32, d_layers=16, vocab=128256, n_embd=4096),
 "qwen3": dict(target="Qwen3-4B-Q4_K_M.gguf", draft="Qwen3-0.6B-Q8_0.gguf",
               t_layers=36, d_layers=28, vocab=151936, n_embd=2560),
 "llama32": dict(target="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                 draft="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                 t_layers=28, d_layers=16, vocab=128256, n_embd=3072),
 "qwen25": dict(target="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
                draft="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
                t_layers=36, d_layers=24, vocab=151936, n_embd=2048),
}
PROMPT_IDS = ["code-humaneval-1", "json-extract-1", "math-gsm8k-1", "prose-expl-1"]


def post(path, body, timeout=600, port=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port or HOST['port']}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_vram(max_mb=1500, budget_s=600):
    """amdgpu holds VRAM ~5min after a GPU proc dies; gate arms on reclaim."""
    import glob
    t0 = time.monotonic()
    last, stable = None, 0
    while time.monotonic() - t0 < budget_s:
        used = max((int(open(f).read()) for f in
                    glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")),
                   default=0)
        if used < max_mb * 1e6:
            return used
        if last is not None and used >= last - 32e6:
            stable += 1
            if stable >= 2:
                return used
        else:
            stable = 0
        last = used
        time.sleep(10)
    return used


def wait_dead(p, s=30):
    try:
        p.wait(timeout=s)
    except Exception:
        p.kill()


def start_server(model, draft=None):
    cmd = [HOST["stock_srv"], "-m", f"{HOST['models']}/{model}", "-ngl", "99",
           "-c", "8192", "-t", "12", "--port", str(HOST["port"]),
           "--flash-attn", "on"]
    if draft:
        cmd += ["-md", f"{HOST['models']}/{draft}", "--spec-type", "draft-simple",
                "-ngld", "99"]
    for attempt in range(4):
        if attempt:
            time.sleep(30)  # amdgpu reclaim lag after previous proc dies
        log = open("/tmp/f4-srv.log", "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=log)
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{HOST['port']}/health",
                                       timeout=2)
                time.sleep(2)  # confirm OUR proc lives post-health
                if p.poll() is not None:
                    break
                return p
            except Exception:
                if p.poll() is not None:
                    break
                time.sleep(0.5)
    raise RuntimeError("server never healthy after retries, see /tmp/f4-srv.log")


def run_srv_prompts(prompts):
    out = []
    for pr in prompts:
        t0 = time.perf_counter()
        r = post("/completion", {"prompt": pr["text"], "n_predict": N_PREDICT,
                                 "temperature": 0.0, "cache_prompt": False})
        t = r["timings"]
        # Pillar-F gate: reject empty decoded text even when token count > 0
        # (a choices[].text of "" is a protocol failure, not a valid result).
        if not (r.get("content") or "").strip():
            raise RuntimeError(f"empty decoded text on {pr['id']} "
                               f"(predicted_n={t['predicted_n']})")
        out.append(dict(id=pr["id"], decode_tps=t["predicted_per_second"],
                        content=r["content"],
                        elapsed=round(time.perf_counter()-t0, 1)))
    return out


# ---------- composed worker pipeline (test_split-style, timing + capture) ---

class Chan:
    def __init__(self, ep):
        self.ep = ep
    def produce(self, arr, end=False, flags=0):
        arr = np.ascontiguousarray(arr)
        self.ep.send_frame(arr.tobytes(), tuple(arr.shape),
                           (mb.FLAG_END_OF_SESSION if end else 0) | flags)
    def consume(self, timeout_s):
        buf, shape, flags, _ = self.ep.recv_frame(int(timeout_s * 1e9))
        return np.frombuffer(buf, dtype=np.uint32).reshape(shape), flags


def worker_argv(spec):
    """Worker command from a path or shell-style spec."""
    if os.path.exists(spec):
        return [spec]
    argv = shlex.split(spec)
    if not argv:
        raise RuntimeError("empty lsp1 worker spec")
    return argv


def worker_identity(spec):
    argv = worker_argv(spec)
    return (os.path.realpath(argv[0]), tuple(argv[1:]))


def engine_label(spec):
    argv = worker_argv(spec)
    if "--engine" in argv:
        i = argv.index("--engine")
        if i + 1 < len(argv):
            return argv[i + 1]
    base = os.path.basename(argv[0])
    for prefix in ("ls-worker-", "ls_worker_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    return base.removesuffix(".py")


def replan_workers(prompt_index, primary, alternate):
    """Stage workers for the live replan rung.

    The arm must prove an engine switch, not just a process restart: prompts
    before the injected hog use primary->alternate, later prompts use
    alternate->primary. Identical specs fail closed rather than producing a
    same-engine result mislabeled as a swap.
    """
    if not alternate or not alternate.strip():
        raise RuntimeError("replan requires LS_F4_WORKER_ALT")
    if worker_identity(primary) == worker_identity(alternate):
        raise RuntimeError("replan requires distinct engine specs")
    if engine_label(primary) == engine_label(alternate):
        raise RuntimeError("replan requires two distinct engines")
    return (alternate, primary) if prompt_index >= 2 else (primary, alternate)


def replan_segments(prompts, primary, alternate):
    """Resident-worker segments for the real engine flip at prompt 2."""
    if len(prompts) <= 2:
        raise RuntimeError("replan requires prompts on both sides of the switch")
    return [(prompts[:2], "a", None, replan_workers(0, primary, alternate)),
            (prompts[2:], "b", 0, replan_workers(2, primary, alternate))]


def spawn(worker, model, layers, chan_in, chan_out, session, first, last,
          tag, ngl, parts="all", threads=12, extra=None):
    log = open(f"/tmp/f4-{session}-{tag}.log", "w")
    cmd = worker_argv(worker) + ["--model", model, "--layers", layers,
           "--session", session, "--chan-in", chan_in,
           "--chan-out", chan_out, "--ready-file", f"/tmp/f4-{session}-{tag}.ready"]
    if first:
        cmd.append("--first")
    if last:
        cmd.append("--last")
    cmd += ["--n-ctx", "8192", "--parts", parts,
            "--n-gpu-layers", str(ngl), "--threads", str(threads)]
    if extra:
        cmd += extra
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def mk_channels(session, n_ctx, n_embd, vocab, component):
    chans = [("a_in", (1, n_ctx), "u32"),
             ("a2b", (1, n_ctx, n_embd), "fp32"),
             ("b_out", (1, n_ctx), "u32")]
    if component:
        chans += [("tok", (1, n_ctx), "u32"),
                  ("b2a", (1, n_ctx, n_embd), "fp32")]
    mb.session_dir(session)
    for name, shape, dt in chans:
        try:
            os.unlink(mb.channel_path(session, name))
        except FileNotFoundError:
            pass
        mb.ChannelWriter.create(session, name, shape, dt).close()


def run_split_resident(cfg, prompts, session, hog_at=None, workers=None):
    """Resident-worker split: spawn a/b once per segment, KV-reset per prompt.

    Root cause of the pass-1 replan failure: per-rung respawn collides
    with injected GPU contention -- a second Vulkan process's createDevice
    races/fails while the hog holds renderD128 (ErrorInitializationFailed
    in the retry log), and the ready-wait's `dead` check then kills the
    surviving peer mid-init. Production keeps workers resident and resets
    KV per request (door does resetWorkerKv before every request), so the
    replan arm does the same: reset via [0xFFFFFFFF] RESET|COMMIT, which
    the worker forwards downstream stage-to-stage. Contention still lands
    mid-arm at prompt 2 -- the drift measurement is unchanged, only the
    artificial respawn hazard is removed. A replan caller can pass the two
    stage specs as `workers`; the workers stay resident across that segment.
    """
    wa, wb = workers or (HOST["worker"], HOST["worker"])
    model = f"{HOST['models']}/{cfg['target']}"
    n_layers, n_embd = cfg["t_layers"], cfg["n_embd"]
    mk_channels(session, 8192, n_embd, cfg["vocab"], False)
    for tag in ("a", "b"):
        try:
            os.unlink(f"/tmp/f4-{session}-{tag}.ready")
        except FileNotFoundError:
            pass
    pa = spawn(wa, model, f"0:{SPLIT_K}", "a_in", "a2b",
               session, True, False, "a", 99, "all", 12)
    pb = spawn(wb, model, f"{SPLIT_K}:{n_layers}", "a2b", "b_out",
               session, False, True, "b", 99, "all", 12)
    parts = {"a": f"{engine_label(wa)}:all:0:{SPLIT_K}:ngl99",
             "b": f"{engine_label(wb)}:all:{SPLIT_K}:{n_layers}:ngl99"}
    need = [f"/tmp/f4-{session}-{t}.ready" for t in ("a", "b")]
    t0 = time.monotonic()
    while not all(os.path.exists(r) for r in need):
        dead = pa.poll() is not None or pb.poll() is not None
        if time.monotonic() - t0 > 300 or dead:
            pa.kill()
            pb.kill()
            return [dict(id=pr["id"], error="worker died/not ready",
                         engines=parts) for pr, _ in prompts]
        time.sleep(0.1)
    a_in = Chan(mb.ChannelWriter.attach(session, "a_in"))
    b_out = Chan(mb.ChannelReader.open(session, "b_out"))
    rows = []
    hog = GpuHog(cfg) if hog_at is not None else None
    try:
        for i, (pr, ids) in enumerate(prompts):
            if hog is not None and i == hog_at:
                hog.__enter__()
            rst = np.array([[0xFFFFFFFF]], dtype=np.uint32)
            a_in.produce(rst, flags=mb.FLAG_RESET | mb.FLAG_COMMIT)
            seq, decode_t0 = list(ids), None
            err = None
            try:
                for step in range(N_PREDICT):
                    new = seq if step == 0 else [seq[-1]]
                    a_in.produce(np.array([new], dtype=np.uint32))
                    arr, _ = b_out.consume(180.0)
                    if step == 0:
                        decode_t0 = time.perf_counter()
                    seq.append(int(arr.reshape(-1)[0]))
                wall = time.perf_counter() - decode_t0
            except Exception as e:  # resident death: record, keep rungs honest
                err = f"resident decode failed: {e}"
                wall = 0.0
            got = seq[len(ids):]
            if err:
                rows.append(dict(id=pr["id"], error=err, engines=parts))
            elif not got or all(t == 0 for t in got):
                rows.append(dict(id=pr["id"], error="empty decoded token stream",
                                 engines=parts))
            else:
                rows.append(dict(id=pr["id"], decode_tps=round(len(got)/wall, 2),
                                 toks=got, n_decode=len(got), engines=parts,
                                 elapsed=round(time.monotonic() - t0, 1)))
    finally:
        try:
            a_in.produce(np.array([[0]], dtype=np.uint32), end=True)
        except Exception:
            pass
        wait_dead(pa)
        wait_dead(pb)
        if hog is not None and hog.p:
            hog.__exit__()
    return rows


def run_door_spec(cfg, prompts, session, port, spec_k=4):
    """Speculative decode through the real door + driver spec pipeline.

    Serves: door (splice-core) --spec-k --drafter, monolith target worker on
    drv2a/b2drv, draft model worker on d2w/w2d. POSTs prompt_token_ids to
    /v1/completions and times decode from the door's own stream. This is
    the production spec path mono_spec's --model-draft competes with.
    """
    wait_vram(1500, 420)
    n_embd = cfg["n_embd"]
    core = splice_core_bin()
    chans = ("drv2a:u32:1x8192;b2drv:u32:1x64;"
             "d2w:u32:1x8192;w2d:u32:1x64")
    # door emits text deltas only via --detokenize-url; a CPU llama-server
    # on the draft model serves the shared qwen3 vocab
    detok_port = HOST["port"] + 9
    for s in (session, session + "p"):
        shutil.rmtree(f"/dev/shm/layersplice-{s}", ignore_errors=True)

    def door_argv(sess, prt):
        return [core, "serve", "--session", sess, "--in", "drv2a",
                "--out", "b2drv", "--chans", chans, "--listen",
                f"127.0.0.1:{prt}", "--model", cfg["target"],
                "--detokenize-url",
                f"http://127.0.0.1:{detok_port}/detokenize",
                "--spec-k", str(spec_k), "--drafter", "d2w:w2d",
                "--draft-op", "--timeout", "300"]

    # Protocol probe on a throwaway session+port: post one request with no
    # workers attached and confirm the door produces to BOTH drv2a and
    # d2w. A stale door build speaks an older specsplit protocol (no
    # RESET, nothing to the drafter pair) and the real arm would wedge
    # for the full request timeout. Separate session so leftover probe
    # frames never reach the real workers.
    def _wseq(sess, name):
        with open(f"/dev/shm/layersplice-{sess}/{name}.shm", "rb") as f:
            return struct.unpack_from("<I", f.read(68), 64)[0]

    psess = session + "p"
    pdoor = subprocess.Popen(
        door_argv(psess, port + 8),
        stdout=open(f"/tmp/f4-{session}-pdoor.log", "w"),
        stderr=subprocess.STDOUT)
    try:
        posted = False
        ok = False
        sse = [None]  # tri-state: pending / saw SSE / buffered-only
        pdead = time.monotonic() + 30
        while time.monotonic() < pdead and not ok:
            if pdoor.poll() is not None:
                break
            ready = all(
                os.path.exists(f"/dev/shm/layersplice-{psess}/{n}.shm")
                for n in ("drv2a", "b2drv", "d2w", "w2d"))
            if ready and not posted:
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port + 8}/health", timeout=1)
                    def _probe():
                        try:
                            r = urllib.request.urlopen(
                                urllib.request.Request(
                                    f"http://127.0.0.1:{port + 8}"
                                    "/v1/completions",
                                    data=json.dumps({
                                        "prompt_token_ids": [1, 2, 3, 4],
                                        "max_tokens": 1,
                                        "stream": True}).encode(),
                                    headers={
                                        "Content-Type": "application/json"}),
                                timeout=15)
                            # a build that predates streamed deltas answers
                            # buffered JSON instead of SSE even on error
                            sse[0] = (
                                "text/event-stream"
                                in (r.headers.get("Content-Type") or "")
                                or b"data:" in r.read(4096))
                        except Exception:
                            sse[0] = False
                    threading.Thread(target=_probe, daemon=True).start()
                    posted = True
                except Exception:
                    pass
            elif posted and _wseq(psess, "drv2a") > 0 \
                    and _wseq(psess, "d2w") > 0:
                ok = True
            time.sleep(0.25)
        if ok and posted:
            sdead = time.monotonic() + 15
            while sse[0] is None and time.monotonic() < sdead:
                time.sleep(0.25)
            ok = sse[0] is True
        if not ok:
            return [dict(id=pr["id"],
                         error="door failed specsplit protocol probe "
                               "(no produce to drafter pair, or no SSE "
                               "deltas) - stale splice-core build?",
                         engines={}) for pr, _ in prompts]
    finally:
        pdoor.terminate()
        try:
            pdoor.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pdoor.kill()
        shutil.rmtree(f"/dev/shm/layersplice-{psess}", ignore_errors=True)
    detok_log = open("/tmp/f4-detok.log", "w")
    pdtk = subprocess.Popen(
        [HOST["stock_srv"], "-m", f"{HOST['models']}/{cfg['draft']}",
         "-ngl", "0", "-c", "128", "--port", str(detok_port)],
        stdout=detok_log, stderr=detok_log)
    for _ in range(240):
        if pdtk.poll() is not None:
            break
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{detok_port}/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.5)
    if pdtk.poll() is not None:
        detok_log.close()
        return [dict(id=pr["id"], error="detok server died",
                     engines={}) for pr, _ in prompts]
    door = subprocess.Popen(
        door_argv(session, port),
        stdout=open(f"/tmp/f4-{session}-door.log", "w"),
        stderr=subprocess.STDOUT)
    chan_wait = time.monotonic() + 30
    while not all(os.path.exists(f"/dev/shm/layersplice-{session}/{n}.shm")
                  for n in ("drv2a", "b2drv", "d2w", "w2d")):
        if time.monotonic() > chan_wait or door.poll() is not None:
            door.terminate()
            return [dict(id=pr["id"], error="door chans not created",
                         engines={}) for pr, _ in prompts]
        time.sleep(0.1)
    for tag in ("a", "d"):
        if os.path.exists(f"/tmp/f4-{session}-{tag}.ready"):
            os.unlink(f"/tmp/f4-{session}-{tag}.ready")
    pa = spawn(HOST["worker"], f"{HOST['models']}/{cfg['target']}",
               f"0:{cfg['t_layers']}", "drv2a", "b2drv", session,
               True, True, "a", 99, "all", 12)
    pd = spawn(HOST["worker"], f"{HOST['models']}/{cfg['draft']}",
               f"0:{cfg['d_layers']}", "d2w", "w2d", session,
               True, True, "d", 99, "all", 8)
    try:
        # A request posted while a worker is still mid-load wedges the
        # pipeline: the door produces but nobody is consuming yet.
        need = [f"/tmp/f4-{session}-{t}.ready" for t in ("a", "d")]
        wdeadline = time.monotonic() + 420
        while not all(os.path.exists(p) for p in need):
            if (time.monotonic() > wdeadline or pa.poll() is not None
                    or pd.poll() is not None):
                return [dict(id=pr["id"], error="spec worker died/not ready",
                             engines={}) for pr, _ in prompts]
            time.sleep(0.2)
        deadline = time.monotonic() + 300
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                       timeout=2)
                break
            except Exception:
                if time.monotonic() > deadline or door.poll() is not None:
                    return [dict(id=pr["id"], error="door not ready",
                                 engines={}) for pr, _ in prompts]
                time.sleep(0.5)
        rows = []
        for pr, ids in prompts:
            # stream:true so first-chunk->last-chunk spans decode only,
            # matching llama-server timings.predicted_per_second.
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=json.dumps({"prompt_token_ids": ids,
                                 "max_tokens": N_PREDICT,
                                 "temperature": 0.0, "stream": True}).encode(),
                headers={"Content-Type": "application/json"})
            t_first = t_last = None
            n_out = 0
            txt_parts = []
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw in resp:
                        if not raw.startswith(b"data:"):
                            continue
                        payload = raw[5:].strip()
                        if payload == b"[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except Exception:
                            continue
                        ch = (chunk.get("choices") or [{}])[0]
                        # door builds predate the completions-shaped chunk:
                        # older ones stream chat-shaped {"delta":{"content"}}
                        delta = ch.get("text") or (
                            ch.get("delta") or {}).get("content") or ""
                        u = chunk.get("usage") or {}
                        if u.get("completion_tokens"):
                            n_out = u["completion_tokens"]
                        if delta:
                            if t_first is None:
                                t_first = time.perf_counter()
                            t_last = time.perf_counter()
                            n_out += 0 if u.get("completion_tokens") else 1
                            txt_parts.append(delta)
            except Exception as e:
                rows.append(dict(id=pr["id"], error=f"door stream: {e}",
                                 engines={}))
                continue
            wall = time.perf_counter() - t0
            txt = "".join(txt_parts)
            if not txt.strip() or t_first is None or t_last == t_first:
                rows.append(dict(id=pr["id"], error="empty door text",
                                 engines={}, n_decode=n_out))
            else:
                decode_s = t_last - t_first
                rows.append(dict(id=pr["id"],
                                 decode_tps=round((n_out - 1)/decode_s, 2),
                                 content=txt, n_decode=n_out,
                                 elapsed=round(wall, 1)))
        return rows
    finally:
        door.terminate()
        wait_dead(pa)
        wait_dead(pd)
        wait_dead(door)
        wait_dead(pdtk)
        detok_log.close()


def splice_core_bin():
    """Locate the splice-core binary without a machine-specific default."""
    cands = (E.get("LS_F4_CORE"),
             shutil.which("splice-core"),
             os.path.join(E["LS_F4_LSDIR"], "native", "splice-core",
                          "zig-out", "bin", "splice-core"))
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("splice-core not found; set LS_F4_CORE or build "
                       "$LS_F4_LSDIR/native/splice-core")


def _wshare_py():
    """xkv-bridge F.3 helpers, driven as a subprocess.

    The lane boundary (tools/boundaries.py) forbids importing xkv here,
    so wshare.py exposes the same operations over argv/stdout JSON."""
    p = os.path.join(E.get("LS_F4_XKV",
                           os.path.join(E["LS_F4_LSDIR"], "..", "xkv-bridge")),
                     "xkv", "wshare.py")
    if not os.path.exists(p):
        raise RuntimeError(f"wshare CLI not found at {p}; set LS_F4_XKV")
    return p


def _wshare_run(*args):
    r = subprocess.run([sys.executable, _wshare_py(), *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"wshare {args[0]} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def prewarm_weights(model):
    """Fault the GGUF resident once via MAP_SHARED before workers spawn.

    Both composed workers mmap the same file; a warm page cache turns the
    second worker's load into a cache hit instead of a second cold pass.
    The --hold child keeps the shared mapping pinned for the leg; release
    it with release_prewarm(). Returns (Popen, ms).
    """
    p = subprocess.Popen([sys.executable, _wshare_py(), "prewarm",
                          model, "--hold"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True)
    try:
        ms = json.loads(p.stdout.readline())["ms"]
    except Exception:
        p.kill()
        p.wait()
        raise RuntimeError(f"wshare prewarm did not report for {model}")
    return p, ms


def release_prewarm(weights):
    if weights:
        weights.terminate()
        weights.wait()


def admit_workers(table, workers, model):
    """join_checked each live worker pid: manifest admission proves the
    pids really file-map this inode (not a caller claim). {tag: prior}."""
    out = {}
    for tag, p in workers.items():
        r = json.loads(_wshare_run("join-checked", table, p.pid, model, tag))
        out[tag] = r["prior"]
    return out


def workers_smaps(workers, model):
    return {tag: json.loads(_wshare_run("smaps", p.pid, model))
            for tag, p in workers.items()}


def leave_workers(table, workers, model):
    for tag in workers:
        try:
            _wshare_run("leave", table, model, tag)
        except Exception:
            pass


def run_composed_prompt_gated(cfg, pr, ids, mode, session, workers=None):
    """VRAM-stable gate + one retry on worker-death for each rung."""
    for attempt in range(2):
        wait_vram(1500, 420)
        r = run_composed_prompt(cfg, pr, ids, mode,
                                session + ("" if attempt == 0 else "r"),
                                workers=workers)
        if not any(k in r.get("error", "") for k in ("died", "timeout")):
            return r
        print(f"rung {pr['id']}: {r['error']}, retrying after settle", flush=True)
        time.sleep(20)
    return r


def run_composed_prompt(cfg, pr, ids, mode, session, workers=None):
    """One composed decode rung. mode: mono|split|component"""
    model = f"{HOST['models']}/{cfg['target']}"
    n_layers, n_embd = cfg["t_layers"], cfg["n_embd"]
    # F.3: fault the shared weight pages resident once; the workers then map
    # the same inode warm, and ShareTable manifests which live pids hold it.
    weights, prewarm_ms, table = None, None, None
    if not E.get("LS_F4_NO_WSHARE"):
        weights, prewarm_ms = prewarm_weights(model)
        table = E.get("LS_F4_SHARETAB", "/tmp/f4-sharetab.json")
    mk_channels(session, 8192, n_embd, cfg["vocab"], mode == "component")
    for tag in ("a", "b"):
        try:
            os.unlink(f"/tmp/f4-{session}-{tag}.ready")
        except FileNotFoundError:
            pass
    parts = {}
    if mode == "component":
        pa = spawn(HOST["worker"], model, f"0:{n_layers}", "b2a", "a2b", session,
                   True, False, "a", 99, "attn", 12,
                   ["--hop", "--chan-tok", "tok"])
        pb = spawn(HOST["worker"], model, f"0:{n_layers}", "a2b", "b2a", session,
                   False, True, "b", 99, "mlp", 12,
                   ["--hop", "--chan-out2", "b_out"])
        parts = {"a": f"{engine_label(HOST['worker'])}:attn:0:{n_layers}:ngl99",
                 "b": f"{engine_label(HOST['worker'])}:mlp:0:{n_layers}:ngl99"}
        in_ch = "tok"
    elif mode == "mono":
        pa = spawn(HOST["worker"], model, f"0:{n_layers}", "a_in", "b_out",
                   session, True, True, "a", 99, "all", 12)
        pb = None
        parts = {"a": f"{engine_label(HOST['worker'])}:all:0:{n_layers}:ngl99"}
        in_ch = "a_in"
    else:
        wa, wb = workers or (HOST["worker"], HOST["worker"])
        pa = spawn(wa, model, f"0:{SPLIT_K}", "a_in", "a2b", session,
                   True, False, "a", 99, "all", 12)
        pb = spawn(wb, model, f"{SPLIT_K}:{n_layers}", "a2b", "b_out",
                   session, False, True, "b", 99, "all", 12)
        parts = {"a": f"{engine_label(wa)}:all:0:{SPLIT_K}:ngl99",
                 "b": f"{engine_label(wb)}:all:{SPLIT_K}:{n_layers}:ngl99"}
        in_ch = "a_in"
    need = [f"/tmp/f4-{session}-a.ready"] + ([f"/tmp/f4-{session}-b.ready"] if pb else [])
    workers = {"a": pa} | ({"b": pb} if pb else {})
    wsh = {"prewarm_ms": round(prewarm_ms, 1)} if weights else {}
    t0 = time.monotonic()
    while not all(os.path.exists(r) for r in need):
        dead = pa.poll() is not None or (pb is not None and pb.poll() is not None)
        if time.monotonic() - t0 > 300 or dead:
            pa.kill()
            if pb: pb.kill()
            if table: leave_workers(table, workers, model)
            release_prewarm(weights)
            return dict(id=pr["id"], error="worker died/not ready",
                        engines=parts, wshare=wsh)
        time.sleep(0.1)
    if table:
        try:
            wsh["admitted"] = admit_workers(table, workers, model)
            wsh["smaps"] = workers_smaps(workers, model)
        except Exception as ex:
            wsh["admit_error"] = str(ex)
    a_in = Chan(mb.ChannelWriter.attach(session, in_ch))
    b_out = Chan(mb.ChannelReader.open(session, "b_out"))
    seq, decode_t0 = list(ids), None
    try:
        for step in range(N_PREDICT):
            new = seq if step == 0 else [seq[-1]]
            a_in.produce(np.array([new], dtype=np.uint32))
            try:
                arr, _ = b_out.consume(180.0)
            except TimeoutError:
                return dict(id=pr["id"], error="decode timeout at step %d" % step,
                            engines=parts)
            if step == 0:
                decode_t0 = time.perf_counter()  # post-prefill
            seq.append(int(arr.reshape(-1)[0]))
        wall = time.perf_counter() - decode_t0
        a_in.produce(np.array([[0]], dtype=np.uint32), end=True)
    finally:
        wait_dead(pa)
        if pb: wait_dead(pb)
        if table: leave_workers(table, workers, model)
        release_prewarm(weights)
    got = seq[len(ids):]
    if not got or all(t == 0 for t in got):
        return dict(id=pr["id"], error="empty decoded token stream",
                    engines=parts, wshare=wsh)
    return dict(id=pr["id"], decode_tps=round(len(got) / wall, 2),
                toks=got, n_decode=len(got), engines=parts,
                elapsed=round(time.monotonic() - t0, 1), wshare=wsh)


class GpuHog:
    """injected contention: a greedy stock llama-cli decode on the same GPU."""
    def __init__(self, cfg):
        self.p = None
        self.cfg = cfg
    def __enter__(self):
        cmd = [HOST["stock_cli"], "-m", f"{HOST['models']}/{self.cfg['target']}",
               "-ngl", "99", "-c", "4096", "-t", "8", "-fa", "on",
               "-p", "Explain transformers in extreme technical detail.",
               "-n", "2000", "--temp", "0.0"]
        self.p = subprocess.Popen(cmd, stdout=open("/tmp/f4-hog.log", "w"),
                                  stderr=subprocess.STDOUT)
        time.sleep(20)  # let it reach steady-state decode
        return self
    def __exit__(self, *_):
        wait_dead(self.p)


def token_parity(toks, ref):
    """Full-stream parity verdict; a shared prefix is not parity."""
    if toks == ref:
        return "exact"
    n = min(len(toks), len(ref))
    diff = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), n)
    if len(toks) != len(ref) and diff == n:
        return f"len@{len(toks)}!={len(ref)}"
    return f"diff@{diff}"


def load_prompts(fam, picked):
    allp = json.load(open(E["LS_F4_PROMPTS"]))
    idsdir = E.get("LS_F4_IDS", "/tmp")
    out = []
    for pr in allp:
        if pr["id"] in picked:
            f = f"{idsdir}/ids-{fam}-{pr['id']}.json"
            out.append((pr, json.load(open(f)) if os.path.exists(f) else None))
    return out


def main():
    fam, passno, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    cfg = dict(FAMS[fam])
    if not os.path.exists(f"{HOST['models']}/{cfg['draft']}"):
        alt = cfg["draft"].replace("Q8_0", "Q4_0")
        if os.path.exists(f"{HOST['models']}/{alt}"):
            cfg["draft"] = alt  # same draft for every spec arm: honest compare
    os.makedirs(outdir, exist_ok=True)
    prompts = load_prompts(fam, PROMPT_IDS)

    if any(ids is None for _, ids in prompts):
        srv = start_server(cfg["target"])
        prompts = [(pr, ids or post("/tokenize", {"content": pr["text"]})["tokens"])
                   for pr, ids in prompts]
        wait_dead(srv)

    rep = {"family": fam, "pass": passno, "harness": "f4_compose_abba",
           "n_predict": N_PREDICT, "split_k": SPLIT_K, "results": {}}
    prev = f"{outdir}/f4-{fam}-pass{passno}.json"
    if os.path.exists(prev):
        rep["results"] = json.load(open(prev)).get("results", {})
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None

    def do_arm(name, fn):
        print(f"== {name}", flush=True)
        rep["results"][name] = fn()
        json.dump(rep, open(f"{outdir}/f4-{fam}-pass{passno}.json", "w"), indent=1)

    order = (["mono_srv", "mono_spec", "worker_mono", "split2", "door_spec", "comp", "split2_cont", "replan"]
             if passno == 1 else
             ["replan", "split2_cont", "comp", "door_spec", "split2", "worker_mono", "mono_spec", "mono_srv"])

    for arm in order:
        if only and arm not in only:
            continue
        print(f"arm {arm}: waiting for VRAM reclaim", flush=True)
        wait_vram(1500, 600)
        if arm == "mono_srv":
            srv = start_server(cfg["target"])
            try: do_arm(arm, lambda: run_srv_prompts([p for p, _ in prompts]))
            finally: wait_dead(srv)
        elif arm == "mono_spec":
            srv = start_server(cfg["target"], cfg["draft"])
            try: do_arm(arm, lambda: run_srv_prompts([p for p, _ in prompts]))
            finally: wait_dead(srv)
        elif arm == "worker_mono":
            do_arm(arm, lambda: [run_composed_prompt_gated(cfg, pr, ids, "mono", f"f4m{i}")
                                 for i, (pr, ids) in enumerate(prompts)])
        elif arm == "split2":
            do_arm(arm, lambda: [run_composed_prompt_gated(cfg, pr, ids, "split", f"f4s{i}")
                                 for i, (pr, ids) in enumerate(prompts)])
        elif arm == "comp":
            do_arm(arm, lambda: [run_composed_prompt_gated(cfg, pr, ids, "component", f"f4c{i}")
                                 for i, (pr, ids) in enumerate(prompts)])
        elif arm == "split2_cont":
            with GpuHog(cfg):
                do_arm(arm, lambda: [run_composed_prompt_gated(cfg, pr, ids, "split", f"f4h{i}")
                                     for i, (pr, ids) in enumerate(prompts)])
        elif arm == "replan":
            # Resident workers avoid the contention-spawn hazard while the
            # stage assignment still flips real engines at the same boundary.
            # Segment two starts before the hog enters, so no worker spawns
            # while contention is active. Missing or duplicate engines fail
            # closed before either resident pair starts.
            def run_replan():
                rows = []
                for seg, suffix, hog_at, workers in replan_segments(
                        prompts, HOST["worker"], HOST["worker_alt"]):
                    rows += run_split_resident(
                        cfg, seg, f"f4r{suffix}", hog_at=hog_at,
                        workers=workers)
                return rows
            do_arm(arm, run_replan)
        elif arm == "door_spec":
            do_arm(arm, lambda: run_door_spec(cfg, prompts, "f4d", HOST["port"] + 7))

    # token-level parity: composed arms vs worker_mono reference stream
    ref = {x["id"]: x.get("toks") for x in rep["results"].get("worker_mono", [])
           if "error" not in x}
    for arm, rows in rep["results"].items():
        if arm in ("mono_srv", "mono_spec", "worker_mono"):
            continue
        for x in rows:
            if "error" in x or not ref.get(x["id"]):
                x["parity"] = "no_ref"
                continue
            x["parity"] = token_parity(x["toks"], ref[x["id"]])
    json.dump(rep, open(f"{outdir}/f4-{fam}-pass{passno}.json", "w"), indent=1)
    print("wrote", f"{outdir}/f4-{fam}-pass{passno}.json")


if __name__ == "__main__":
    main()
