#!/usr/bin/env python3
"""Multi-model verification matrix harness.

Compare split workers to an uncut LSP1 worker (floor). The reference is
in-process for smoke and a repeat uncut worker for other engines. This is
a mailbox parity test, NOT a native standalone/direct-passthrough benchmark.
Only report a timing winner between split and floor if all tokens match.

Usage:
  python3 tools/model_verify_matrix.py --engine smoke --model cfg.json \
      --family qwen3 --layers 8 --prompt-ids 3,5,7 --steps 4 \
      --receipt out.json

  # multi-family from a JSON matrix file; entries whose engine/model is
  # missing are recorded skipped, never failed:
  python3 tools/model_verify_matrix.py --matrix matrix.json --receipt r.json

At least one row must run. Missing inputs may skip; worker errors fail.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)

from layersplice import adapters, auto_router  # noqa: E402
from layersplice import lsp1py as lp  # noqa: E402

CAP_TOK = 1 << 16
CAP_H = 1 << 22


def _chan(sid, name, cap, dtype):
    return lp.Channel.create(lp.channel_path(sid, name), name, cap,
                             dtype, 3)


def _wait_ready(paths, procs, timeout):
    t0 = time.monotonic()
    while not all(os.path.exists(p) for p in paths):
        for proc in procs:
            if proc.poll() is not None:
                raise RuntimeError(f"worker exited before ready: {proc.returncode}")
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"workers not ready: {paths}")
        time.sleep(0.05)


def _spawn(engine, model, layers, session, chan_in, chan_out, *,
           first=False, last=False, ready="", engine_args=None,
           log_dir="/tmp"):
    if engine in adapters.SPECS:
        argv, env = adapters.foreign_cmd(
            engine, model=model, layers=layers, session=session,
            chan_in=chan_in, chan_out=chan_out, first=first, last=last,
            ready=ready, extra_flags=engine_args or [])
    else:
        # non-SPECS name => ls_worker_gpu backend (smoke/vllm/sglang/emmy)
        argv = [sys.executable,
                os.path.join(SRC, "layersplice", "ls_worker_gpu.py"),
                "--engine", engine, "--model", model, "--layers", layers,
                "--session", session, "--chan-in", chan_in,
                "--chan-out", chan_out, "--parts", "all"]
        if first:
            argv.append("--first")
        if last:
            argv.append("--last")
        if ready:
            argv += ["--ready-file", ready]
        for arg in engine_args or []:
            argv += ["--engine-arg", arg]
        env = dict(os.environ)
    env["PYTHONPATH"] = SRC
    name = os.path.basename(chan_out)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"mvm-{session}-{name}.log"), "w") as log:
        return subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)


def _drive(a_in, out, prompt_ids, n_steps, timeout):
    tokens = []
    t0 = time.monotonic()
    for step in range(n_steps):
        new = prompt_ids if not step else tokens[-1:]
        a_in.produce(struct.pack(f"<{len(new)}I", *new),
                     shape=(1, len(new)), end=step == n_steps - 1)
        record = out.consume(timeout)
        if record is None:
            raise TimeoutError(f"no output at step {step}")
        tokens.append(struct.unpack("<I", record[0])[0])
    return tokens, (time.monotonic() - t0) * 1000


def _decode(entry, prompt_ids, n_steps, cut, log_dir, timeout):
    layers = int(entry["layers"])
    stages = [(0, layers, "in", "out")] if cut is None else [
        (0, cut, "in", "mid"), (cut, layers, "mid", "out")]
    sid = "mvm-" + uuid.uuid4().hex
    directory = os.fsdecode(lp.session_dir(sid))
    procs, readies = [], []
    try:
        with _chan(sid, "in", CAP_TOK, lp.LSP1_DTYPE_U32) as a_in, \
             _chan(sid, "out", CAP_TOK, lp.LSP1_DTYPE_U32) as out:
            if cut is not None:
                _chan(sid, "mid", CAP_H, lp.LSP1_DTYPE_FP32).close()
            for lo, hi, src, dst in stages:
                ready = os.path.join(directory, dst + ".ready")
                readies.append(ready)
                procs.append(_spawn(entry["engine"], entry["model"], f"{lo}:{hi}",
                                    sid, src, dst, first=lo == 0, last=hi == layers,
                                    engine_args=entry.get("engine_args"),
                                    ready=ready, log_dir=log_dir))
            _wait_ready(readies, procs, timeout)
            tokens, ms = _drive(a_in, out, prompt_ids, n_steps, timeout)
            for p in procs:
                if p.wait(timeout=timeout):
                    raise RuntimeError(f"worker exited with status {p.returncode}")
            return tokens, ms
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        shutil.rmtree(directory)


def _smoke_ref(model, prompt_ids, n_steps):
    """In-process standalone reference for the smoke backend: full range
    in one Stage, fp32 wire round-trip on the boundary hidden (the same
    materialization the mailboxes impose)."""
    from layersplice.engines import smoke
    with open(model) as fh:
        cfg = json.load(fh)
    st = smoke.Stage(dict(cfg), 0, cfg["n_layer"], "all")
    seq = list(prompt_ids)
    out = []
    for step in range(n_steps):
        ids = seq if step == 0 else [seq[-1]]
        h = st.forward(st.embed_tokens(ids))
        h = st.decode_hidden(st.encode_hidden(h), (1, len(ids), st.n_embd))
        tok, _ = st.argmax_last(h)
        seq.append(tok)
        out.append(tok)
    return out


def _measure(entry, prompts, n_steps, cut, receipt_dir, timeout):
    arms = {}
    for arm in ("ref", "split", "floor"):
        tokens, times = [], []
        for prompt in prompts:
            if arm == "ref" and entry["engine"] == "smoke":
                t0 = time.monotonic()
                toks = _smoke_ref(entry["model"], prompt, n_steps)
                ms = (time.monotonic() - t0) * 1000
            else:
                toks, ms = _decode(entry, prompt, n_steps, cut if arm == "split" else None,
                                   receipt_dir, timeout)
            tokens.append(toks)
            times.append(ms)
        arms[arm] = {"tokens": tokens, "ms": sum(times) / len(times)}
    return arms


def _available(engine, model):
    if not os.path.exists(model):
        return False
    if engine in adapters.SPECS:
        return auto_router.probe_engines()[engine]["spawnable"]
    return engine in ("smoke", "sglang", "vllm", "emmy")


def run_family(entry, receipt_dir="/tmp", timeout=60):
    """One matrix row. Returns the receipt dict."""
    eng = entry["engine"]
    model = entry["model"]
    n_layers = int(entry["layers"])
    prompts = entry.get("prompts") or [[int(t) for t in
                                       entry["ids"].split(",")]]
    n_steps = int(entry.get("steps", 4))
    cut = n_layers // 2 if entry.get("cut") is None else int(entry["cut"])
    if n_steps < 1 or not 0 < cut < n_layers or not all(prompts):
        raise ValueError("need positive steps, an interior cut and nonempty prompts")
    if not _available(eng, model):
        return {"family": entry["family"], "skipped": f"missing engine or model: {eng} {model}"}

    arms = _measure(entry, prompts, n_steps, cut, receipt_dir, timeout)
    ok_split = arms["split"]["tokens"] == arms["ref"]["tokens"]
    ok_floor = arms["floor"]["tokens"] == arms["ref"]["tokens"]
    parity = ok_split and ok_floor
    winner = min(("floor", "split"), key=lambda arm: arms[arm]["ms"]) if parity else None
    return {
        "family": entry["family"], "engine": eng, "model": model,
        "layers": n_layers, "cut": cut, "steps": n_steps,
        "n_prompts": len(prompts),
        "arms": arms,
        "floor_kind": "uncut_lsp1_worker",
        "parity": parity,
        "split_parity": ok_split, "floor_ok": ok_floor,
        "winner": winner,
    }


def _parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", help="JSON list of family entries")
    p.add_argument("--family", default="adhoc")
    p.add_argument("--engine")
    p.add_argument("--model")
    p.add_argument("--layers", type=int)
    p.add_argument("--cut", type=int)
    p.add_argument("--prompt-ids", dest="ids")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--engine-arg", action="append", default=[])
    p.add_argument("--receipt", required=True)
    p.add_argument("--timeout", type=int, default=60)
    args = p.parse_args()

    if args.matrix:
        with open(args.matrix) as fh:
            entries = json.load(fh)
    else:
        if not (args.engine and args.model and args.layers and args.ids):
            p.error("--engine/--model/--layers/--prompt-ids required "
                    "(or --matrix)")
        entries = [{"family": args.family, "engine": args.engine,
                    "model": args.model, "layers": args.layers,
                    "cut": args.cut, "ids": args.ids, "steps": args.steps,
                    "engine_args": args.engine_arg}]

    return args, entries


def main():
    args, entries = _parse_args()
    receipt = {"tool": "model_verify_matrix", "families": []}
    for e in entries:
        try:
            receipt["families"].append(
                run_family(e, receipt_dir=os.path.dirname(
                    os.path.abspath(args.receipt)),
                    timeout=args.timeout))
        except Exception as ex:
            receipt["families"].append(
                {"family": e.get("family", "?"), "error": str(ex)})
    measured = [f for f in receipt["families"] if "skipped" not in f]
    receipt["ok"] = bool(measured) and all(f.get("parity") for f in measured)
    out = os.path.abspath(args.receipt)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(receipt, fh, indent=2)
    for f in receipt["families"]:
        if "error" in f:
            print(f"{f['family']:16} ERROR {f['error']}")
        elif "skipped" in f:
            print(f"{f['family']:16} SKIPPED {f['skipped'][:60]}")
        else:
            print(f"{f['family']:16} parity={f['parity']} "
                  f"winner={f['winner']} "
                  f"ref={f['arms']['ref']['ms']:.0f}ms "
                  f"split={f['arms']['split']['ms']:.0f}ms "
                  f"floor={f['arms']['floor']['ms']:.0f}ms")
    rc = 0 if receipt["ok"] else 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
