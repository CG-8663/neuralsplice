#!/usr/bin/env python3
"""Qwen4-35B-A3B Q4_K_M on DGX Spark GB10: held-out 8-prompt panel, 4-pair ABBA, main's opt-in worker.

A = plain decode, LS_Q4_SPLIT_VERIFY unset: today's default.
B = composite online (history lookup, K<=3) with LS_Q4_SPLIT_VERIFY=1 (split VERIFY + ring): the
    candidate default.
C = plain decode with LS_Q4_SPLIT_VERIFY=1, one leg before the ABBA: parity and the ring's cost on
    plain decode.
Every leg must equal the stock llama-server greedy reference token for token.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

HOME = Path.home()
R = HOME / "scratch/wFP-q4ho"
OUT = R / f"panel-{os.getpid()}"
OUT.mkdir()
MODEL = HOME / "models/gguf/cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf"
BUILD = R / "llama-s/build/bin"  # unpatched stock fb8774a7 reference
HC = R / "ns/layer-splice/native"  # neuralsplice main checkout
CORE = HC / "splice-core/zig-out/bin/splice-core"
WORKER = HC / "ls-worker-llamacpp"  # main's opt-in worker on clean fb8774a7 + main's llama-cuda-verify.patch
PROMPTS = json.loads((R / "ns/receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json").read_text())
N_DECODE = 128
PORT = 18476
NGL = "99"
EXPECT_DEVICE = "GB10"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LS_ENGINE="llamacpp")
for k in ("LS_Q4_SPLIT_VERIFY", "LS_NO_Q4_SPLIT_VERIFY", "LS_CUDA_VERIFY"):
    ENV.pop(k, None)
ARMS = {
    "A": ("off", ENV),                                  # today's default: no split VERIFY
    "B": ("online", dict(ENV, LS_Q4_SPLIT_VERIFY="1")),  # candidate default
    "C": ("off", dict(ENV, LS_Q4_SPLIT_VERIFY="1")),
}
ON = "Qwen4 split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on"
sys.path.insert(0, str(HC.parent))
from layersplice import mailbox


def require_device(text, label):
    if "no usable GPU" in text or EXPECT_DEVICE not in text or "offloaded 42/42 layers" not in text:
        raise AssertionError(f"{label}: {EXPECT_DEVICE} with 42/42 offloaded layers not confirmed")


def require_admission(text, arm, label):
    split = ON in text and "verify_limit=4" in text
    if arm == "A" and (split or "calibration" in text or "verify_limit=1" not in text):
        raise AssertionError(f"{label}: opt-out leg ran split VERIFY or calibration")
    if arm in "BC" and not split:
        raise AssertionError(f"{label}: default leg did not admit calibrated split VERIFY")


def require_gpu_buffers(text, label, min_mib=6000):
    # GB10 is unified memory and nvidia-smi reports no per-process usage, so read the loader's CUDA0 buffers.
    mib = sum(float(m) for m in re.findall(r"CUDA0 model buffer size =\s*([0-9.]+) MiB", text))
    if mib < min_mib:
        raise AssertionError(f"{label}: CUDA0 model buffers {mib:.0f} MiB, expected >= {min_mib}")
    return mib


def parse_drive(text):
    ids_match = re.search(r"^tokens:([0-9 ]*)$", text, re.M)   # empty when the first token is EOG
    timing = re.search(r"prefill ([0-9.]+)s  decode ([0-9.]+)s \(([0-9.]+) tok/s\)", text)
    spec = re.search(r"spec: (\d+)/(\d+) drafts accepted", text)
    meta = re.search(r"ngram=(\d+) mono=(\d+)", text)
    if not ids_match or not timing:
        raise AssertionError("missing native tokens or timing")
    return {
        "ids": [int(x) for x in ids_match[1].split()],
        "prefill_s": float(timing[1]), "decode_s": float(timing[2]), "tok_s": float(timing[3]),
        "accepted": int(spec[1]) if spec else 0, "offered": int(spec[2]) if spec else 0,
        "ngram_steps": int(meta[1]) if meta else 0, "mono_steps": int(meta[2]) if meta else 0,
    }


sample = "tokens: 1 2 3\nprefill 0.100s  decode 2.000s (32.0 tok/s)\nspec: 9/12 drafts accepted\nmeta: mode=online steps=5 ngram=2 mono=3 pref=0/5\n"
assert parse_drive(sample)["ids"] == [1, 2, 3] and parse_drive(sample)["mono_steps"] == 3
assert parse_drive("tokens:\nprefill 0.100s  decode 0.000s (0.0 tok/s)\n")["ids"] == []


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def stock_references():
    with (OUT / "reference-server.log").open("w") as log:
        proc = subprocess.Popen([
            str(BUILD / "llama-server"), "-m", str(MODEL), "-ngl", NGL, "--fit", "off", "-c", "4096",
            "--host", "127.0.0.1", "--port", str(PORT), "-np", "1",
            "-lv", "4",  # the loader's device and offload lines are below the default verbosity
        ], cwd=BUILD, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 150
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"reference server exited {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("reference server readiness")
            time.sleep(1)
        log_text = (OUT / "reference-server.log").read_text(errors="replace")
        require_device(log_text, "reference")
        (OUT / "reference-gpu-mib.txt").write_text(str(require_gpu_buffers(log_text, "reference")))
        refs = {}
        for p in PROMPTS:
            chat = post("/apply-template", {"messages": [{"role": "user", "content": p["text"]}]})["prompt"]
            ids = post("/tokenize", {"content": chat, "add_special": False, "parse_special": True})["tokens"]
            reply = post("/completion", {"prompt": ids, "n_predict": N_DECODE, "temperature": 0,
                                          "cache_prompt": False, "return_tokens": True})
            # Stock stops at end-of-generation; drive decodes all N_DECODE tokens. ignore_eos would bias
            # EOG to -inf and change greedy picks, so compare the stock prefix plus cross-leg identity.
            if not 1 <= len(reply["tokens"]) <= N_DECODE:
                raise AssertionError(f"{p['id']}: reference length {len(reply['tokens'])}")
            refs[p["id"]] = {"prompt_ids": ids, "reference_ids": reply["tokens"], "reference_text": reply.get("content", "")}
        return refs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_one(label, arm, prompt_id, prompt_ids, n_decode):
    mode, env = ARMS[arm]
    session = f"wfp-q4p-{label}-{prompt_id}-{os.getpid()}"
    ready = Path(f"/tmp/ls-{session}.ready")
    log = OUT / f"{label}-{prompt_id}.worker.log"
    ready.unlink(missing_ok=True)
    with log.open("w") as worker_log:
        proc = subprocess.Popen([
            str(WORKER), "--model", str(MODEL), "--session", session,
            "--layers", "0:40", "--first", "--last", "--chan-in", "drv2a", "--chan-out", "b2drv",
            "--n-ctx", "4096", "--n-gpu-layers", NGL, "--ready-file", str(ready),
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
            command = [
                str(CORE), "drive", "--session", session,
                "--prompt-ids", ",".join(map(str, prompt_ids)), "--n-decode", str(n_decode),
                "--timeout", "150", "--chans", "drv2a:u32:1x512;b2drv:u32:1x248320",
                "--metacontroller", mode, "--stop-on-eog",
            ]
            if mode == "online":
                command += ["--meta-max-k", "3"]
            result = subprocess.run(command, cwd=HC, env=env, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=180)
            (OUT / f"{label}-{prompt_id}.drive.log").write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(f"{label} {prompt_id} drive exited {result.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            mailbox.destroy(session)
    text = log.read_text(errors="replace")
    require_device(text, f"{label} {prompt_id}")
    require_gpu_buffers(text, f"{label} {prompt_id}")
    require_admission(text, arm, f"{label} {prompt_id}")
    parsed = parse_drive(result.stdout)
    if len(parsed["ids"]) > n_decode or parsed["decode_s"] >= 19:
        raise AssertionError(f"{label} {prompt_id} wrong token count or over-cap decode")
    parsed.update({"label": label, "arm": arm, "prompt": prompt_id, "n_decode": len(parsed["ids"]),
                   "ring_refused": text.count("ring trim")})
    return parsed


refs = stock_references()
(OUT / "reference.json").write_text(json.dumps(refs, indent=1))
print("REFERENCE " + " ".join(f"{k}:{hashlib.sha256(json.dumps(v['reference_ids']).encode()).hexdigest()[:12]}"
                              for k, v in refs.items()), flush=True)
first = PROMPTS[0]["id"]
for label, arm in (("warm-A", "A"), ("warm-B", "B")):
    warm = run_one(label, arm, first, refs[first]["prompt_ids"], 16)
    if warm["ids"] != refs[first]["reference_ids"][:len(warm["ids"])] or not warm["ids"]:
        raise AssertionError(f"{label} warm-up diverged from stock reference")

print("REFERENCE_LENGTHS " + " ".join(f"{k}:{len(v['reference_ids'])}" for k, v in refs.items()), flush=True)
rows = []
first_ids = {}
for label, arm in (("C1", "C"), ("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A"),
                   ("A3", "A"), ("B3", "B"), ("B4", "B"), ("A4", "A")):
    for p in PROMPTS:
        row = run_one(label, arm, p["id"], refs[p["id"]]["prompt_ids"], N_DECODE)
        row["domain"] = p["domain"]
        ref = refs[p["id"]]["reference_ids"]
        # stock stops at end of generation and may return the EOG token; drive stops before emitting it
        stopped = len(ref) < N_DECODE
        if not (row["ids"] == ref or (stopped and row["ids"] == ref[:-1])):
            raise AssertionError(f"{label} {p['id']} differs from stock greedy reference")
        if row["ids"] != first_ids.setdefault(p["id"], row["ids"]):
            raise AssertionError(f"{label} {p['id']} diverged from the first leg after the stock stop")
        row["stock_len"] = len(ref)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
        (OUT / "rows.json").write_text(json.dumps(rows, indent=1))


def pooled(sel):
    return sum(r["n_decode"] for r in sel) / sum(r["decode_s"] for r in sel)


def seconds(sel):
    return sum(r["decode_s"] for r in sel)


a = [r for r in rows if r["arm"] == "A"]
b = [r for r in rows if r["arm"] == "B"]
c = [r for r in rows if r["arm"] == "C"]
pairs = []
for i in range(1, 5):
    ai = [r for r in a if r["label"] == f"A{i}"]
    bi = [r for r in b if r["label"] == f"B{i}"]
    pairs.append({"pair": i, "plain_tok_s": pooled(ai), "splice_tok_s": pooled(bi), "speedup": seconds(ai) / seconds(bi)})
domains = {}
for d in sorted({r["domain"] for r in rows}):
    ad = [r for r in a if r["domain"] == d]
    bd = [r for r in b if r["domain"] == d]
    domains[d] = {"plain_tok_s": pooled(ad), "splice_tok_s": pooled(bd), "speedup": seconds(ad) / seconds(bd),
                  "accepted": sum(r["accepted"] for r in bd), "offered": sum(r["offered"] for r in bd),
                  "ngram_steps": sum(r["ngram_steps"] for r in bd), "mono_steps": sum(r["mono_steps"] for r in bd)}
summary = {
    "target": "NVIDIA RTX 5060 Ti CUDA sm_120, full offload 42/42",
    "model_sha256": "baab1b276429c3c7146dc6b130ea4312f5439fdac6ac34b5ecedbc35a9d45cd0",
    "neuralsplice_pr": "#31 289a4db default-on (A opts out) + splice-core bd078f8 + patch v6; held-out prompts",
    "panel": f"{len(PROMPTS)} prompts x {N_DECODE} tokens, chat template, greedy",
    "plain_optout_tok_s": pooled(a), "splice_default_tok_s": pooled(b), "plain_default_tok_s": pooled(c),
    "speedup": seconds(a) / seconds(b), "plain_default_vs_optout": seconds(a) / 4 / seconds(c),
    "pairs": pairs, "domains": domains,
    "token_parity": f"{len(rows)}/{len(rows)} prompt-legs identical to stock llama-server, stopping where it stops",
    "per_prompt": {p["id"]: {"plain_s": sum(r["decode_s"] for r in a if r["prompt"] == p["id"]),
                             "splice_s": sum(r["decode_s"] for r in b if r["prompt"] == p["id"]),
                             "tokens": next(r["n_decode"] for r in a if r["prompt"] == p["id"])} for p in PROMPTS},
    "stock_lengths": {k: len(v["reference_ids"]) for k, v in refs.items()},
    "ring_refused": sum(r["ring_refused"] for r in b + c),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print("SUMMARY " + json.dumps(summary), flush=True)
