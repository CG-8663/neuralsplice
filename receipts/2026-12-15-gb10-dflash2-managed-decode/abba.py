#!/usr/bin/env python3
"""Qwen4-35B-A3B Q4_K_M + DFlash2 on DGX Spark GB10: prompt panel, ABBA, managed decode.

S = stock llama-server (clean fb8774a7), one token per step: the greedy reference and the stock speed.
A = ls-worker-llamacpp with no drafter, plain decode through `splice-core drive`.
B = the same worker binary with the DFlash2 drafter attached, `splice-core drive --managed-decode`.
Every S, A and B leg must return the reference's token IDs.

    abba.py                  run the panel into $R/panel-<pid>, then write its receipt.json
    abba.py --summarize DIR  rebuild DIR/receipt.json from DIR/rows.json and DIR/reference.json
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

HOME = Path.home()
HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("R", HOME / "scratch/agent-ns-proof2"))
MODEL = Path(os.environ.get("MODEL", HOME / "models/gguf/Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf"))
DRAFT = Path(os.environ.get("DRAFT", HOME / "scratch/agent-q4/dflash2-Q8_0.gguf"))
PANEL = Path(os.environ.get("PANEL", HERE / "panel-prompts.json"))
N_DECODE = int(os.environ.get("N_DECODE", 192))
SPEC_K = int(os.environ.get("SPEC_K", 3))
PAIRS = int(os.environ.get("PAIRS", 4))
STOCK = Path(os.environ.get("STOCK", R / "llama-s/build/bin"))
HC = R / "ns/layer-splice/native"
CORE = HC / "splice-core/zig-out/bin/splice-core"
WORKER = Path(os.environ.get("WORKER_BIN", HC / "ls-worker-llamacpp"))
PORT = 18477
NGL = "99"
# Other hosts set the device name the loader logs and the stock server's minimum GPU-resident MiB (#101, #3090).
EXPECT_DEVICE = os.environ.get("EXPECT_DEVICE", "GB10")
STOCK_MIB_MIN = int(os.environ.get("STOCK_MIB_MIN", 15000))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LS_ENGINE="llamacpp")
for k in ("LS_Q4_SPLIT_VERIFY", "LS_NO_Q4_SPLIT_VERIFY", "LS_CUDA_VERIFY"):
    ENV.pop(k, None)
# B_ENV="K=V,K=V" adds worker environment to the managed arm only (tuning runs; the receipt run sets none).
B_ENV = dict(kv.split("=", 1) for kv in os.environ.get("B_ENV", "").split(",") if kv)
DRAFTER = shlex.split(os.environ.get("DRAFTER_FLAGS", "")) or ["--draft-spec", "draft-dflash2", "--draft-model", str(DRAFT)]
ARMS = {
    "A": (["--metacontroller", "off"], [], ENV),
    "B": (["--managed-decode", "--spec-k", str(SPEC_K)], DRAFTER, dict(ENV, **B_ENV)),
}
SPLIT_ON = "Qwen4 split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on"
ADMITTED = "in-worker drafter admitted"


def require_device(text, label):
    if "no usable GPU" in text or EXPECT_DEVICE not in text or "offloaded 42/42 layers" not in text:
        raise AssertionError(f"{label}: {EXPECT_DEVICE} with 42/42 offloaded layers not confirmed")


VERIFY_ROWS = os.environ.get("VERIFY_ROWS", "4")


def require_admission(text, arm, label):
    split = SPLIT_ON in text and f"verify_limit={VERIFY_ROWS}" in text
    if arm == "A" and (split or ADMITTED in text or "verify_limit=1" not in text):
        raise AssertionError(f"{label}: the plain leg ran split VERIFY or a drafter")
    if arm == "B" and not (split and ADMITTED in text):
        raise AssertionError(f"{label}: the managed leg did not admit split VERIFY and the drafter")


def parse_drive(text):
    ids = re.search(r"^tokens:([0-9 ]*)$", text, re.M)  # empty when the first token is EOG
    timing = re.search(r"prefill ([0-9.]+)s  decode ([0-9.]+)s \(([0-9.]+) tok/s\)", text)
    spec = re.search(r"spec: (\d+)/(\d+) drafts accepted", text)
    man = re.search(r"managed: rounds=(\d+) verify_rows=(\d+) draft_us=(\d+) verify_us=(\d+) commit_us=(\d+)", text)
    if not ids or not timing:
        raise AssertionError("missing native tokens or timing")
    row = {"ids": [int(x) for x in ids[1].split()], "prefill_s": float(timing[1]), "decode_s": float(timing[2]),
           "accepted": int(spec[1]) if spec else 0, "offered": int(spec[2]) if spec else 0}
    for i, key in enumerate(("rounds", "verify_rows", "draft_us", "verify_us", "commit_us")):
        row[key] = int(man[i + 1]) if man else 0
    return row


_sample = parse_drive("tokens: 1 2 3\nprefill 0.100s  decode 2.000s (1.5 tok/s)\nspec: 9/12 drafts accepted\n"
                      "managed: rounds=5 verify_rows=17 draft_us=10 verify_us=20 commit_us=3\n")
assert _sample["ids"] == [1, 2, 3] and _sample["accepted"] == 9 and _sample["verify_rows"] == 17
assert parse_drive("tokens:\nprefill 0.100s  decode 0.000s (0.0 tok/s)\n")["rounds"] == 0


def matches(ids, ref, n_decode):
    """Stock stops at end of generation and returns that token; drive stops before emitting it."""
    return ids == ref or (len(ref) < n_decode and ids == ref[:-1])


assert matches([1, 2], [1, 2, 9], 8) and matches([1, 2], [1, 2], 2) and not matches([1, 2], [1, 2, 9], 3)
assert not matches([1, 3], [1, 2, 9], 8)


def lines(data):
    """JSON with one row (list) or one prompt (dict) per line: token IDs stay off the diff's line count."""
    if isinstance(data, list):
        return "[\n" + ",\n".join(json.dumps(r) for r in data) + "\n]\n"
    return "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n"


assert json.loads(lines([{"a": [1, 2]}, {"b": 3}])) == [{"a": [1, 2]}, {"b": 3}] and lines([{"a": 1}, {"b": 2}]).count("\n") == 4
assert json.loads(lines({"p": {"ids": [1]}, "q": {}})) == {"p": {"ids": [1]}, "q": {}}


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def drm_compute_ns(fdinfos):
    """GPU compute time of one process from its DRM fdinfo texts (Apple has no nvidia-smi, and its driver
    reports no buffer memory there). Each DRM client counts once, whichever fds share it."""
    clients = {}
    for text in fdinfos:
        client = re.search(r"^drm-client-id:\s*(\d+)", text, re.M)
        if client:
            clients[client[1]] = sum(int(ns) for ns in re.findall(r"^drm-engine-compute:\s*(\d+)\s*ns", text, re.M))
    return sum(clients.values())


assert drm_compute_ns(["drm-driver:\taurora\ndrm-client-id:\t7\ndrm-engine-compute:\t1500 ns\ndrm-total-system:\t0\n",
                       "drm-client-id:\t7\ndrm-engine-compute:\t1500 ns\n", "pos:\t0\n"]) == 1500


def require_gpu(pid, label):
    """The timed stock pass must run on the GPU: its resident MiB (nvidia-smi), else its DRM compute
    time. Compute time is zero until the server decodes, and a host with an NVIDIA card next to the
    GPU under test reports 0 MiB for a server on the other device (m1-max: RTX 5060 Ti next to the
    Apple M1 Max under Vulkan). When residency does not prove it, return the DRM check for the
    caller to run once the first reply is in."""
    mib = None
    if shutil.which("nvidia-smi"):
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout
        mib = {int(a): int(b) for a, b in (line.split(",") for line in apps.strip().splitlines())}.get(pid, 0)
        if mib >= STOCK_MIB_MIN:
            return None
    def check():
        texts = []
        for fd in Path(f"/proc/{pid}/fdinfo").iterdir():
            try:
                texts.append(fd.read_text(errors="replace"))
            except OSError:
                pass
        if drm_compute_ns(texts) <= 0:
            raise AssertionError(f"{label}: stock server ran no GPU compute (DRM fdinfo; nvidia-smi MiB={mib})")
    return check


def stock_leg(out, label, prompts, verbose):
    """One stock llama-server pass over the panel. verbose logs the loader's device lines (below the
    default verbosity in fb8774a7) and is not timed; a timed pass proves the GPU through nvidia-smi."""
    log_path = out / f"{label}.server.log"
    argv = [str(STOCK / "llama-server"), "-m", str(MODEL), "-ngl", NGL, "--fit", "off", "-c", "4096",
            "--host", "127.0.0.1", "--port", str(PORT), "-np", "1"] + (["-lv", "4"] if verbose else [])
    with log_path.open("w") as log:
        proc = subprocess.Popen(argv, cwd=STOCK, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 300
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{label}: stock server exited {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"{label}: stock server readiness")
            time.sleep(1)
        if verbose:
            require_device(log_path.read_text(errors="replace"), label)
            gpu_check = None
        else:
            # The verbose pass logs "CUDA0 model buffer size = 20164 MiB" for this target; the rest is CUDA_Host.
            gpu_check = require_gpu(proc.pid, label)
        rows = []
        for p in prompts:
            chat = post("/apply-template", {"messages": [{"role": "user", "content": p["text"]}]})["prompt"]
            ids = post("/tokenize", {"content": chat, "add_special": False, "parse_special": True})["tokens"]
            # ignore_eos would bias EOG to -inf and change greedy picks: let stock stop where it stops.
            reply = post("/completion", {"prompt": ids, "n_predict": N_DECODE, "temperature": 0,
                                          "cache_prompt": False, "return_tokens": True})
            if not 1 <= len(reply["tokens"]) <= N_DECODE:
                raise AssertionError(f"{label} {p['id']}: stock returned {len(reply['tokens'])} tokens")
            t = reply["timings"]
            rows.append({"label": label, "arm": "S", "prompt": p["id"], "domain": p["domain"], "prompt_ids": ids,
                         "ids": reply["tokens"], "text": reply.get("content", ""), "n_decode": t["predicted_n"],
                         "decode_s": t["predicted_ms"] / 1000})
            if gpu_check is not None:
                gpu_check()
                gpu_check = None
        return rows
    finally:
        stop(proc)


def run_one(out, label, arm, prompt, prompt_ids, n_decode):
    from layersplice import mailbox
    drive_flags, worker_flags, env = ARMS[arm]
    session = f"proof2-{label}-{prompt}-{os.getpid()}"
    ready = Path(f"ls-{session}.ready")
    log = out / f"{label}-{prompt}.worker.log"
    ready.unlink(missing_ok=True)
    with log.open("w") as worker_log:
        proc = subprocess.Popen([
            str(WORKER), "--model", str(MODEL), "--session", session,
            "--layers", "0:-1", "--first", "--last", "--chan-in", "drv2a", "--chan-out", "b2drv",
            "--n-ctx", "4096", "--n-gpu-layers", NGL, "--ready-file", str(ready), *worker_flags,
        ], cwd=HC, env=env, stdout=worker_log, stderr=subprocess.STDOUT)
        try:
            # prefill_s must measure ingest, not worker init: the drive's
            # produce lands in an empty channel and consumeStep would wait
            # through model load + drafter calibration (33 s on M1 Max).
            deadline = time.monotonic() + 1200
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"{label}: worker exited {proc.returncode} before ready")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{label}: worker readiness")
                time.sleep(0.2)
            result = subprocess.run([
                str(CORE), "drive", "--session", session,
                "--prompt-ids", ",".join(map(str, prompt_ids)), "--n-decode", str(n_decode),
                "--timeout", "300", "--chans", "drv2a:u32:1x2048;b2drv:u32:1x262144",
                "--stop-on-eog", *drive_flags,
            ], cwd=HC, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
            (out / f"{label}-{prompt}.drive.log").write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(f"{label} {prompt}: drive exited {result.returncode}\n{result.stdout[-800:]}")
        finally:
            stop(proc)
            mailbox.destroy(session)
            ready.unlink(missing_ok=True)
    text = log.read_text(errors="replace")
    require_device(text, f"{label} {prompt}")
    require_admission(text, arm, f"{label} {prompt}")
    row = parse_drive(result.stdout)
    row.update({"label": label, "arm": arm, "prompt": prompt, "n_decode": len(row["ids"])})
    return row


def pooled(sel):
    s = sum(r["decode_s"] for r in sel)
    return sum(r["n_decode"] for r in sel) / s if s else 0


def seconds(sel):
    return sum(r["decode_s"] for r in sel)


def fastest(sel):
    """Each prompt's fastest leg. A co-tenant only ever slows a leg, so this is the least disturbed one."""
    best = {}
    for r in sel:
        if r["prompt"] not in best or rate(r) < rate(best[r["prompt"]]):
            best[r["prompt"]] = r
    return list(best.values())


def rate(r):
    return r["decode_s"] / r["n_decode"] if r["n_decode"] else 0


def arm_stats(a, b):
    """Plain vs managed over one selection of rows. speedup is plain seconds over managed seconds."""
    rounds = sum(r["rounds"] for r in b)
    return {"plain_tok_s": round(pooled(a), 2), "managed_tok_s": round(pooled(b), 2),
            "speedup": round(seconds(a) / seconds(b), 4) if seconds(b) else 0,
            "offered": sum(r["offered"] for r in b), "accepted": sum(r["accepted"] for r in b), "rounds": rounds,
            # accepted draft tokens per round, and target tokens emitted per round (accepted + 1)
            "accept_len": round(sum(r["accepted"] for r in b) / rounds, 3) if rounds else 0,
            "tokens_per_round": round(sum(r["accepted"] for r in b) / rounds + 1, 3) if rounds else 0}


def summarize(out):
    rows = json.loads((out / "rows.json").read_text())
    refs = json.loads((out / "reference.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    bad = [f"{r['label']} {r['prompt']}" for r in rows
           if not (r["ids"] == refs[r["prompt"]]["ids"] if r["arm"] == "S"
                   else matches(r["ids"], refs[r["prompt"]]["ids"], meta["n_decode"]))]
    s = [r for r in rows if r["arm"] == "S" and r["label"] != "S0"]
    a = [r for r in rows if r["arm"] == "A"]
    b = [r for r in rows if r["arm"] == "B"]
    prompts = list(refs)
    per_prompt = {p: arm_stats([r for r in a if r["prompt"] == p], [r for r in b if r["prompt"] == p]) for p in prompts}
    for p in prompts:
        per_prompt[p]["stock_tok_s"] = round(pooled([r for r in s if r["prompt"] == p]), 2)
        per_prompt[p]["tokens"] = next(r["n_decode"] for r in a if r["prompt"] == p)
        # Secondary: the median leg of each arm, which one contended leg cannot move.
        mid = {arm: statistics.median(r["n_decode"] / r["decode_s"] if r["decode_s"] else 0 for r in sel if r["prompt"] == p) for arm, sel in (("A", a), ("B", b))}
        per_prompt[p]["median_leg_speedup"] = round(mid["B"] / mid["A"], 4) if mid["A"] else 0
        fb, fa = pooled(fastest([r for r in b if r["prompt"] == p])), pooled(fastest([r for r in a if r["prompt"] == p]))
        per_prompt[p]["fastest_leg_speedup"] = round(fb / fa, 4) if fa else 0
    domains = sorted({r["domain"] for r in rows})
    b_us = {k: sum(r[k] for r in b) for k in ("draft_us", "verify_us", "commit_us")}
    receipt = dict(meta, **{
        "token_parity": {"legs": len(rows), "identical": len(rows) - len(bad), "differing": bad,
                         "rule": "raw token IDs equal to the first stock llama-server pass; a drive leg stops "
                                 "before the end-of-generation token stock returns"},
        "stock_tok_s": round(pooled(s), 2), **arm_stats(a, b),
        "speedup_vs_stock": round(pooled(b) / pooled(s), 4),
        "plain_vs_stock": round(pooled(a) / pooled(s), 4),
        "managed_ms_per_round": {k[:-3]: round(v / 1000 / max(1, sum(r["rounds"] for r in b)), 3) for k, v in b_us.items()},
        "pairs": [dict(pair=i, **arm_stats([r for r in a if r["label"] == f"A{i}"], [r for r in b if r["label"] == f"B{i}"]))
                  for i in range(1, meta["pairs"] + 1)],
        "domains": {d: arm_stats([r for r in a if r["domain"] == d], [r for r in b if r["domain"] == d]) for d in domains},
        "per_prompt": per_prompt,
        "min_prompt_speedup": min(v["speedup"] for v in per_prompt.values()),
        # Secondary, added after the runs: the same pooled figures over each prompt's fastest leg per arm.
        "fastest_leg": {"stock_tok_s": round(pooled(fastest(s)), 2), "plain_tok_s": round(pooled(fastest(a)), 2),
                        "managed_tok_s": round(pooled(fastest(b)), 2),
                        "speedup": round(pooled(fastest(b)) / pooled(fastest(a)), 4),
                        "speedup_vs_stock": round(pooled(fastest(b)) / pooled(fastest(s)), 4)},
        "legs_tok_s": {label: round(pooled([r for r in rows if r["label"] == label]), 2)
                       for label in dict.fromkeys(r["label"] for r in rows)},
    })
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(R / "ns"), *args], capture_output=True, text=True, check=True).stdout.strip()


def main():
    sys.path.insert(0, str(HC.parent))
    prompts = json.loads(PANEL.read_text())
    out = R / f"panel-{os.getpid()}"
    out.mkdir()
    order = [f"{arm}{i}" for i in range(1, PAIRS + 1) for arm in ("AB" if i % 2 else "BA")]  # A1 B1 B2 A2 ...
    if os.environ.get("ORDER"):  # e.g. "B1 A1 A2 B2 B3 A3 A4 B4 B5 A5 A6 B6": the same legs, a chosen order
        custom = os.environ["ORDER"].split()
        assert sorted(custom) == sorted(order), f"ORDER must name exactly {sorted(order)}"
        order = custom
    meta = {
        "what": "stock llama-server vs NeuralSplice managed decode (LSP1_MANAGED, in-worker DFlash2 drafter)",
        "host": os.uname().nodename, "device": EXPECT_DEVICE, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": git("rev-parse", "HEAD"), "tree_dirty": git("status", "--porcelain", "--untracked-files=no") != "",
        "model": MODEL.name, "model_sha256": sha256(MODEL), "drafter": os.environ.get("DRAFTER_NAME", DRAFT.name), "drafter_sha256": sha256(DRAFT) if DRAFT.exists() else None,
        "panel": PANEL.name, "panel_sha256": sha256(PANEL), "prompts": len(prompts), "n_decode": N_DECODE,
        "spec_k": SPEC_K, "pairs": PAIRS, "order": ["S0", "S1", *order, "S2"], "managed_env": B_ENV,
        "runtime_sha256": (R / "logs/runtime.sha256").read_text().split("\n"),
        "sampling": "greedy, chat template, stop at end of generation",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("META " + json.dumps({k: meta[k] for k in ("commit", "tree_dirty", "model", "drafter", "order", "managed_env")}), flush=True)

    s0 = stock_leg(out, "S0", prompts, verbose=True)
    refs = {r["prompt"]: {"prompt_ids": r["prompt_ids"], "ids": r["ids"], "text": r["text"]} for r in s0}
    rows = []
    (out / "reference.json").write_text(lines(refs))
    print("REFERENCE " + " ".join(f"{k}:{len(v['ids'])}" for k, v in refs.items()), flush=True)

    def save(new):
        for r in new:
            r.pop("prompt_ids", None)
            r.pop("text", None)
            if not (r["ids"] == refs[r["prompt"]]["ids"] if r["arm"] == "S" else matches(r["ids"], refs[r["prompt"]]["ids"], N_DECODE)):
                (out / "rows.json").write_text(lines(rows + [r]))
                raise AssertionError(f"{r['label']} {r['prompt']}: token IDs differ from the stock greedy reference")
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "ids"}), flush=True)
        (out / "rows.json").write_text(lines(rows))

    save(s0)  # the verbose pass: reference only, its timing is not used
    save(stock_leg(out, "S1", prompts, verbose=False))
    for label in ("warm-A", "warm-B"):
        warm = run_one(out, label, label[-1], prompts[0]["id"], refs[prompts[0]["id"]]["prompt_ids"], 16)
        if not warm["ids"] or warm["ids"] != refs[prompts[0]["id"]]["ids"][:len(warm["ids"])]:
            raise AssertionError(f"{label}: warm-up differs from the stock reference")
    for label in order:
        for p in prompts:
            row = run_one(out, label, label[0], p["id"], refs[p["id"]]["prompt_ids"], N_DECODE)
            row["domain"] = p["domain"]
            save([row])
    save(stock_leg(out, "S2", prompts, verbose=False))
    receipt = summarize(out)
    print("RECEIPT " + json.dumps({k: receipt[k] for k in (
        "token_parity", "stock_tok_s", "plain_tok_s", "managed_tok_s", "speedup", "speedup_vs_stock",
        "accept_len", "tokens_per_round", "min_prompt_speedup")}), flush=True)
    return 1 if receipt["token_parity"]["differing"] else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summarize"]:
        r = summarize(Path(sys.argv[2]))
        print(json.dumps({k: r[k] for k in ("token_parity", "stock_tok_s", "plain_tok_s", "managed_tok_s", "speedup")}))
    else:
        sys.exit(main())
