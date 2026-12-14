import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from falsify3 import launch, sig, leg, SRV, SRV_STOCK, PORT, OUT

STOPW = [
    "The quick brown fox jumps over the lazy dog. Then",
    "Once upon a time there was a king. He ruled",
    "The recipe calls for flour, sugar, and eggs. First",
    "Mount Everest is the tallest mountain on Earth. It",
]
STOP = ["."]

def req(p, rid):
    body = {"prompt": p, "temperature": 0, "n_predict": 200,
            "return_tokens": True, "cache_prompt": False, "stop": STOP}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=300)
    d = json.loads(r.read()); d["_wall"] = time.time() - t0
    return rid, d

def fire():
    with ThreadPoolExecutor(4) as ex:
        return {rid: d for rid, d in [f.result() for f in [ex.submit(req, p, i) for i, p in enumerate(STOPW)]]}

def compare(tag, serial, batched, manifest):
    ok = True
    for i in sorted(serial):
        s, b = sig(serial[i]), sig(batched[i])
        same = s == b; ok &= same
        manifest.setdefault(tag, {})[str(i)] = {"ser": leg(serial[i]), "bat": leg(batched[i]), "identical": same}
        print(f"  [{tag}] seq{i}: {'IDENTICAL' if same else 'DIFF'} (n={s['n']}/{b['n']} stop={s['stop']}/{b['stop']})", flush=True)
        if not same:
            for j, (a, bb) in enumerate(zip(s["ids"], b["ids"])):
                if a != bb: print(f"      first id divergence at pos {j}: {a} vs {bb}"); break
            else: print(f"      length/stop mismatch: ser={s['n']} bat={b['n']}")
    return ok

manifest = json.load(open(f"{OUT}/manifest.json"))
sperf = json.load(open(f"{OUT}/serial-and-perf.json"))

print("=== stopw ser-stock np1 ===", flush=True)
srv = launch(SRV_STOCK, 1)
try:
    ser = fire()
finally:
    srv.kill(); srv.wait(); time.sleep(1.0)
sperf["ser"]["stopw"] = {str(i): leg(d) for i, d in ser.items()}

print("=== stopw fused par4 ===", flush=True)
srv = launch(SRV, 4)
try:
    ok = compare("fused/stopw", ser, fire(), manifest)
    print(f"  fused stopw: {'PASS' if ok else 'FAIL'}", flush=True)
finally:
    srv.kill(); srv.wait(); time.sleep(1.0)

print("=== stopw stock par4 (FUSED_DECODE=0) ===", flush=True)
srv = launch(SRV, 4, env_extra={"LLAMA_FUSED_DECODE": "0"})
try:
    ok = compare("stock/stopw", ser, fire(), manifest)
    print(f"  stock stopw: {'PASS' if ok else 'DIFF'}", flush=True)
finally:
    srv.kill(); srv.wait()

json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
json.dump(sperf, open(f"{OUT}/serial-and-perf.json", "w"), indent=1)
print("=== manifest updated ===")
