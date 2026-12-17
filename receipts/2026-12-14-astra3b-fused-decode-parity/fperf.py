# Paired perf harness for agent: streaming requests on ONE monotonic group clock,
# raw per-leg arrays saved, untouched np4 stock comparator, warmed blocks.
import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SRV       = "PATCHED-LLAMA-SERVER"
SRV_STOCK = "STOCK-LLAMA-SERVER"
MODEL = "MODEL.gguf"
PORT = 18777
UB = 128
OUT = "./evidence"
REPS = 3

DISTINCT = [
    "Write a haiku about the ocean.",
    "Explain what a hash table is in two sentences.",
    "List three benefits of regular exercise.",
    "Describe the difference between TCP and UDP.",
]

def launch(srv_bin, npar, env_extra=None):
    env = dict(os.environ); env.update(env_extra or {})
    p = subprocess.Popen([srv_bin, "-m", MODEL, "--port", str(PORT), "--ctx-size", "4096",
                          "--parallel", str(npar), "-ngl", "0", "--threads", "8",
                          "-b", str(UB), "-ub", str(UB)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    for _ in range(240):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).status == 200: break
        except Exception: pass
        time.sleep(0.5)
    else:
        p.kill(); sys.exit(f"no boot: {srv_bin} np{npar}")
    return p

def stream_req(prompt, rid, t0):
    """One streaming request; all timestamps on the shared monotonic epoch."""
    body = {"prompt": prompt, "temperature": 0, "n_predict": 64, "stream": True,
            "return_tokens": True, "cache_prompt": False, "timings_per_token": True}
    submit_ts = time.monotonic() - t0
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=300)
    chunks = []          # (ts, n_tokens_in_chunk)
    ids = []
    stop_type = None; trunc = None
    buf = b""
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        payload = line[5:].strip()
        if payload == b"[DONE]": break
        ts = time.monotonic() - t0
        d = json.loads(payload)
        ntok = len(d["tokens"]) if isinstance(d.get("tokens"), list) and d["tokens"] else 1
        chunks.append([round(ts, 6), ntok])
        if isinstance(d.get("tokens"), list):
            ids.extend(d["tokens"])
        if d.get("stop"):
            stop_type = d.get("stop_type"); trunc = d.get("truncated")
    return rid, {"ids": ids, "stop": stop_type, "trunc": trunc, "n": len(ids),
                 "submit_ts": round(submit_ts, 6), "chunks": chunks}

def fire_paired(prompts):
    """One group clock; group wall = last chunk ts on that clock."""
    t0 = time.monotonic()
    with ThreadPoolExecutor(len(prompts)) as ex:
        futs = [ex.submit(stream_req, p, i, t0) for i, p in enumerate(prompts)]
        legs = {rid: d for fut in futs for rid, d in [fut.result()]}
    wall = max(c[0] for l in legs.values() for c in l["chunks"][-1:])
    return legs, round(wall, 4)

def leg_stats(leg):
    ts = [c[0] for c in leg["chunks"]]
    ttft = ts[0] - leg["submit_ts"] if ts else None
    lat = []
    for i in range(1, len(leg["chunks"])):
        dt, n = leg["chunks"][i][0] - leg["chunks"][i-1][0], leg["chunks"][i][1]
        lat.extend([dt / n] * n)
    return ttft, lat

def pctl(xs, p):
    xs = sorted(xs); return xs[min(len(xs)-1, int(len(xs)*p))] if xs else None

def run_arm(name, srv_bin, npar, env, ser_ids):
    print(f"=== {name} ===", flush=True)
    srv = launch(srv_bin, npar, env)
    recs = {}
    try:
        fire_paired(DISTINCT)  # warm block, untimed
        ok = True
        for rep in range(REPS):
            legs, wall = fire_paired(DISTINCT)
            ttfts, all_lat = [], []
            recs[f"r{rep}"] = {}
            for i in sorted(legs):
                l = legs[i]
                ttft, lat = leg_stats(l)
                ttfts.append(ttft); all_lat.extend(lat)
                same = ser_ids is None or l["ids"] == ser_ids[i]
                ok &= same
                recs[f"r{rep}"][str(i)] = {**l, "wall_group": wall, "ttft": round(ttft, 6),
                                           "tok_lat": [round(x,6) for x in lat],
                                           "identical": same}
                if not same:
                    print(f"    [{name}/r{rep}] seq{i} ids != serial reference", flush=True)
            print(f"  {name} r{rep}: group_wall={wall}s ttft(med)={pctl(ttfts,0.5)*1000:.0f}ms "
                  f"p95_tok={pctl(all_lat,0.95)*1000:.0f}ms n_tok_lat={len(all_lat)}", flush=True)
        print(f"  {name}: {'IDENTICAL' if ok else 'DIFF'} vs serial reference", flush=True)
    finally:
        srv.kill(); srv.wait(); time.sleep(1.0)
    return recs, ok

def main():
    manifest = json.load(open(f"{OUT}/manifest.json"))
    perf = {"_method": "one monotonic group clock per rep; stream chunks timestamped client-side; "
                       "ttft=first-chunk - submit; tok_lat=per-chunk delta/token-count; "
                       "warm block before timed reps; untouched binaries for stock arms"}

    # serial reference ids come from the untouched np1 arm itself
    ser_legs, _ = run_arm("stock-np1", SRV_STOCK, 1, {}, None)
    ser_ids = {i: ser_legs["r0"][str(i)]["ids"] for i in range(4)}
    perf["stock-np1"] = ser_legs

    for name, b, n, e in [
        ("stock-np4",      SRV_STOCK, 4, {}),
        ("killswitch-np4", SRV,       4, {"LLAMA_FUSED_DECODE": "0"}),
        ("fused-np4",      SRV,       4, {}),
        ("shard-np4",      SRV,       4, {"LLAMA_SEQ_SHARD": "1"}),
    ]:
        recs, _ = run_arm(name, b, n, e, ser_ids)
        perf[name] = recs

    for arm in perf:
        if arm.startswith("_"): continue
        manifest[f"perf/{arm}"] = perf[arm]
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    print("=== perf manifest updated ===")

if __name__ == "__main__":
    main()
