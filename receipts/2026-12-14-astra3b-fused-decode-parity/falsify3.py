import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SRV       = "PATCHED-LLAMA-SERVER"
SRV_STOCK = "STOCK-LLAMA-SERVER"
MODEL = "MODEL.gguf"
PORT = 18777
UB = 128
OUT = "./evidence"

DISTINCT = [
    "Write a haiku about the ocean.",
    "Explain what a hash table is in two sentences.",
    "List three benefits of regular exercise.",
    "Describe the difference between TCP and UDP.",
]
ROOT = "The following is a technical document about memory hierarchies in modern computers. " * 12
SUFFIXES = [
    "\n\nQuestion: What is a cache line?\n\nAnswer:",
    "\n\nQuestion: Explain TLB shootdowns briefly.\n\nAnswer:",
    "\n\nQuestion: Why does row-buffer locality matter?\n\nAnswer:",
    "\n\nQuestion: Describe NUMA effects on latency.\n\nAnswer:",
]
SHARED = [ROOT + s for s in SUFFIXES]
EOS_PROMPTS = [
    "One word: the color of the sky is",
    "Finish this list: 2, 4, 6,",
    "The capital of France is",
    "Q: hot or cold? Ice is",
]

def launch(srv_bin, npar, env_extra=None, ublog=None):
    env = dict(os.environ); env.update(env_extra or {})
    err = open(ublog, "wb") if ublog else subprocess.DEVNULL
    p = subprocess.Popen([srv_bin, "-m", MODEL, "--port", str(PORT), "--ctx-size", "4096",
                          "--parallel", str(npar), "-ngl", "0", "--threads", "8",
                          "-b", str(UB), "-ub", str(UB)],
                         stdout=subprocess.DEVNULL, stderr=err, env=env)
    for _ in range(240):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).status == 200: break
        except Exception: pass
        time.sleep(0.5)
    else:
        p.kill(); sys.exit(f"server did not boot: {srv_bin} np{npar}")
    return p

def tokenize(text):
    body = {"content": text}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/tokenize",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=30)
    return json.loads(r.read())["tokens"]

def prompt_of_len(n, seed=0):
    tail = tokenize(f"\n\nQuestion {seed}: answer briefly.\n\nAnswer:")
    base = tokenize("word ")
    rep = (n - len(tail)) // len(base); rem = (n - len(tail)) % len(base)
    toks = base * rep + base[:rem] + tail
    assert len(toks) == n, (len(toks), n)
    return toks

def req(prompt, rid, npred=64, delay=0.0):
    if delay: time.sleep(delay)
    body = {"prompt": prompt, "temperature": 0, "n_predict": npred,
            "return_tokens": True, "cache_prompt": False}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=300)
    d = json.loads(r.read()); d["_wall"] = time.time() - t0
    return rid, d

def fire(prompts, delays=None, npred=64):
    delays = delays or [0.0] * len(prompts)
    with ThreadPoolExecutor(len(prompts)) as ex:
        futs = [ex.submit(req, p, i, npred, delays[i]) for i, p in enumerate(prompts)]
        return {rid: d for fut in futs for rid, d in [fut.result()]}

def sig(d):
    t = d.get("tokens")
    assert t is not None and len(t) > 0, f"empty/missing token ids: keys={sorted(d.keys())}"
    assert not d.get("truncated"), "response truncated"
    return {"ids": t, "stop": d.get("stop_type"), "trunc": d.get("truncated"), "n": len(t)}

def leg(d):
    s = sig(d)
    return {"ids": s["ids"], "stop": s["stop"], "trunc": s["trunc"], "n": s["n"],
            "wall": round(d["_wall"], 3), "timings": d.get("timings")}

def compare(tag, serial, batched, manifest):
    ok = True
    for i in sorted(serial):
        s, b = sig(serial[i]), sig(batched[i])
        same = s == b
        ok &= same
        manifest.setdefault(tag, {})[str(i)] = {"ser": leg(serial[i]), "bat": leg(batched[i]), "identical": same}
        eos_s = "eos" if s["stop"] == "eos" else s["stop"]
        print(f"  [{tag}] seq{i}: {'IDENTICAL' if same else 'DIFF'} "
              f"(n={s['n']}/{b['n']} stop={eos_s}/{b['stop']})", flush=True)
        if not same:
            st, bt = s["ids"], b["ids"]
            for j, (a, bb) in enumerate(zip(st, bt)):
                if a != bb:
                    print(f"      first id divergence at pos {j}: {a} vs {bb}")
                    break
            else:
                print(f"      length/stop mismatch: ser={s['n']} bat={b['n']}")
    return ok

def pctl(xs, p):
    xs = sorted(xs); return xs[min(len(xs)-1, int(len(xs)*p))]

def perf_row(name, legs):
    walls = [l["wall"] for l in legs]
    toks  = [l["timings"]["predicted_per_token_ms"] for l in legs if l.get("timings")]
    ttft  = [l["timings"]["prompt_ms"] + l["timings"]["predicted_per_token_ms"]
             for l in legs if l.get("timings")]
    job = max(walls)
    print(f"  PERF {name}: job_wall={job:.2f}s ttft~{pctl(ttft,0.5):.0f}ms "
          f"p95_tok={pctl(toks,0.95):.0f}ms legs={[round(w,2) for w in walls]}", flush=True)
    return {"job_wall": job, "ttft_med_ms": pctl(ttft, 0.5), "p95_tok_ms": pctl(toks, 0.95)}

def main():
    manifest = {}
    ser = {}

    # ================= arm 0: UNTOUCHED binary np1 (the reference) =================
    print("=== ser-stock: untouched binary np1 ===", flush=True)
    srv = launch(SRV_STOCK, 1)
    try:
        ser["distinct"] = fire(DISTINCT)
        ser["shared"]   = fire(SHARED)
        edge_prompts = [prompt_of_len(UB-1,0), prompt_of_len(UB,1),
                        prompt_of_len(UB+1,2), prompt_of_len(UB+1,3)]
        edge2_prompts = [prompt_of_len(UB+1,s) for s in (11,22,33,44)]
        ser["edge"]     = fire(edge_prompts)
        ser["edge2"]    = fire(edge2_prompts)
        ser["eos"]      = fire(EOS_PROMPTS, npred=256)
        ser["stagger"]  = fire([DISTINCT[0], DISTINCT[1], DISTINCT[2], prompt_of_len(UB+1,9)],
                               delays=[0,0,0,0.6])
        perf_row("ser-stock np1", [leg(ser["distinct"][i]) for i in range(4)])
    finally:
        srv.kill(); srv.wait(); time.sleep(1.0)

    # ================= arm 1: patched binary np1 (must equal ser-stock) =================
    print("=== ser-patched: patched binary np1 ===", flush=True)
    srv = launch(SRV, 1)
    try:
        ok = True
        for name in ("distinct", "edge", "edge2", "stagger", "eos"):
            prompts = {"distinct": DISTINCT, "edge": edge_prompts, "edge2": edge2_prompts,
                       "stagger": [DISTINCT[0], DISTINCT[1], DISTINCT[2], prompt_of_len(UB+1,9)],
                       "eos": EOS_PROMPTS}[name]
            delays = [0,0,0,0.6] if name == "stagger" else None
            out = fire(prompts, delays=delays, npred=256 if name == "eos" else 64)
            ok &= compare(f"patched-np1/{name}", ser[name], out, manifest)
        print(f"  patched-np1 vs untouched-np1: {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        srv.kill(); srv.wait(); time.sleep(1.0)

    # ================= arm 2: fused par4 =================
    print("=== fused par4 ===", flush=True)
    srv = launch(SRV, 4, ublog="./srv4-phase2.log")
    try:
        ok = True
        for rep in range(2):
            ok &= compare(f"fused/distinct/r{rep}", ser["distinct"], fire(DISTINCT), manifest)
            ok &= compare(f"fused/shared/r{rep}",   ser["shared"],   fire(SHARED),   manifest)
            out = fire(list(reversed(DISTINCT)))
            ok &= compare(f"fused/distinct-rev/r{rep}", ser["distinct"],
                          {len(DISTINCT)-1-k: v for k, v in out.items()}, manifest)
        ok &= compare("fused/edge",    ser["edge"],    fire(edge_prompts),  manifest)
        ok &= compare("fused/edge2",   ser["edge2"],   fire(edge2_prompts), manifest)
        ok &= compare("fused/eos",     ser["eos"],     fire(EOS_PROMPTS, npred=256), manifest)
        ok &= compare("fused/stagger", ser["stagger"],
                      fire([DISTINCT[0], DISTINCT[1], DISTINCT[2], prompt_of_len(UB+1,9)],
                           delays=[0,0,0,0.6]), manifest)
        perf = {"fused-par4": perf_row("fused par4", [leg(d) for d in fire(DISTINCT).values()])}
        print(f"  fused: {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        srv.kill(); srv.wait(); time.sleep(1.0)

    # ================= arm 3: stock par4 (kill switch) =================
    print("=== stock par4 (LLAMA_FUSED_DECODE=0) ===", flush=True)
    srv = launch(SRV, 4, env_extra={"LLAMA_FUSED_DECODE": "0"})
    try:
        sok = True
        for name in ("distinct", "edge", "edge2", "eos"):
            prompts = {"distinct": DISTINCT, "edge": edge_prompts,
                       "edge2": edge2_prompts, "eos": EOS_PROMPTS}[name]
            sok &= compare(f"stock/{name}", ser[name],
                           fire(prompts, npred=256 if name == "eos" else 64), manifest)
        perf["stock-par4"] = perf_row("stock par4", [leg(d) for d in fire(DISTINCT).values()])
        print(f"  stock par4 vs serial: {'PASS' if sok else 'DIFF (expected - control)'}", flush=True)
    finally:
        srv.kill(); srv.wait(); time.sleep(1.0)

    # ================= arm 4: seq-shard par4 (exact-control executor) =================
    print("=== seq-shard par4 (LLAMA_SEQ_SHARD=1) ===", flush=True)
    srv = launch(SRV, 4, env_extra={"LLAMA_SEQ_SHARD": "1"})
    try:
        kok = True
        for name in ("distinct", "edge", "edge2"):
            prompts = {"distinct": DISTINCT, "edge": edge_prompts, "edge2": edge2_prompts}[name]
            kok &= compare(f"shard/{name}", ser[name], fire(prompts), manifest)
        perf["shard-par4"] = perf_row("shard par4", [leg(d) for d in fire(DISTINCT).values()])
        print(f"  shard par4 vs serial: {'PASS' if kok else 'FAIL'}", flush=True)
    finally:
        srv.kill(); srv.wait()

    os.makedirs(OUT, exist_ok=True)
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    json.dump({"ser": {k: {str(i): leg(d) for i, d in v.items()} for k, v in ser.items()},
               "perf": perf}, open(f"{OUT}/serial-and-perf.json", "w"), indent=1)
    print("=== manifest + perf saved to", OUT, "===")

if __name__ == "__main__":
    main()
