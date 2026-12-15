"""Disaggregated prefill with real engines: one llama.cpp prefills and streams XKV, another decodes.

usage:
  python xkv_disagg.py prompts HF_DIR CORPUS OUT.npz LENGTH...
  python xkv_disagg.py prefill-node TOOL MODEL CONFIG PORT [KV_TYPE] [--bind LOCAL_IP --allow DECODE_IP]
  python xkv_disagg.py decode-node TOOL MODEL HOST PORT PROMPTS.npz REPEAT N_GEN
  python xkv_disagg.py service-sweep URL PREFILL PROMPTS.npz REPEAT N_GEN
  python xkv_disagg.py project RECEIPT.json CONFIG SOFTWARE_GIB_S [PATH [KV_TYPE]]

The prefill node runs `xkv_llama_tool serve` (xkv.engines.llama_serve) with a KV_TYPE
cache (default f16; q8_0 sends Q8_0 blocks unchanged, with llama.cpp's Hadamard rotation unless
LLAMA_ATTN_ROT_DISABLE=1) and flash attention. A hybrid model's recurrent state goes with the KV;
XKV_NGL, XKV_NCTX, XKV_THREADS and XKV_NUBATCH set it.
The decode side is llama.cpp in this process (decode-node) or a decode service
(xkv.service) at URL (service-sweep). For every prompt length it rotates the
order of these runs, REPEAT times:

  remote  send the prompt ids to the prefill node, receive the KV over XKV,
          load it, decode N_GEN tokens (the first one comes from the prefill node);
  local   prefill and decode N_GEN tokens on the decode node itself.

PREFILL is HOST:PORT for one remote path, or NAME=HOST:PORT,NAME=HOST:PORT for
several prefill nodes, each a remote path under its name (an A/B of two KV types).
Each remote run records first_difference, the first token where it differs from
the local run, plus the parity_audit fields (tie_flip, min_margin, resync_at):
a first difference at a verified near-tie is a greedy tie flip, not a transport
error. Timings are xkv.node.run_remote / run_local: wall clock on the decode
node from the request, every hand-off on the path included; service-sweep adds
client_s, the HTTP round trip. Stop prefill nodes locally after the sweep. Prints one JSON receipt.
"""

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from xkv import costmodel, node, wire
from xkv.engines.llama_serve import LlamaServe


def sweep(run, prompts: str, repeat: int, n_gen: int, remotes: tuple[str, ...] = ("remote",)) -> dict:
    """run(kind, tokens, n_gen), kind one of remotes or "local", returns one run's result."""
    if n_gen < 2:
        raise ValueError("n_gen must be at least 2: ready time is the decode node's own second token")
    kinds = (*remotes, "local")
    sets = np.load(prompts)
    lengths = sorted(int(k[1:]) for k in sets.files)
    warm = sets[f"n{lengths[0]}"]
    for kind in kinds:
        run(kind, warm, 2)
    runs = []
    for n in lengths:
        tokens = sets[f"n{n}"]
        for rep in range(repeat):
            s = rep % len(kinds)
            out = {kind: run(kind, tokens, n_gen) for kind in kinds[s:] + kinds[:s]}
            for kind in remotes:
                audit = node.parity_audit(out[kind], out["local"])
                out[kind].update(
                    first_difference=audit["first_difference"], tie_flip=audit["tie_flip"],
                    min_margin=audit["min_margin"], resync_at=audit["resync_at"],
                )  # fmt: skip
            runs.append({"n_tokens": n, "rep": rep, **out})
    summary = _summary(runs, lengths, remotes)
    return {"repeat": repeat, "n_gen": n_gen, "lengths": lengths, "runs": runs, "summary": summary}


def decode_node(tool, model, addr, prompts, repeat, n_gen) -> dict:
    engine = LlamaServe(tool, model, os.environ.get("XKV_KV_TYPE", "f16"))
    try:
        return sweep(
            lambda kind, tokens, n: (
                node.run_remote(engine, addr, tokens, n) if kind == "remote" else node.run_local(engine, tokens, n)
            ),
            prompts, repeat, n_gen,
        )  # fmt: skip
    finally:
        engine.close()


def service_run(url: str, prefills: dict[str, str], prefix_tokens: int = 0):
    """A sweep run() that POSTs to a decode service; a remote run names its prefill node.

    `prefix_tokens` marks the leading tokens of every remote prompt as a shared
    prefix the service may hold resident; repeat requests then stream only the tail.
    """

    def run(kind, tokens, n_gen):
        req = {"prompt": [int(t) for t in tokens], "n_gen": n_gen, "prefill": prefills.get(kind)}
        if prefix_tokens and kind in prefills:
            req["prefix_tokens"] = prefix_tokens
        t0 = time.perf_counter()
        post = urllib.request.Request(
            f"{url}/v1/decode", json.dumps(req).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(post, timeout=3600) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{kind} run of {len(tokens)} tokens: HTTP {e.code}: {e.read().decode()}") from None
        out["timings"]["client_s"] = time.perf_counter() - t0
        return out

    return run


def _prefills(arg: str) -> dict[str, str]:
    """HOST:PORT, or NAME=HOST:PORT,NAME=HOST:PORT -> {name: "host:port"}."""
    return dict(p.split("=", 1) if "=" in p else ("remote", p) for p in arg.split(","))


def _median(runs: list[dict], kind: str, f) -> float:
    return float(np.median([f(r[kind]["timings"]) for r in runs]))


def _summary(runs: list[dict], lengths: list[int], remotes: tuple[str, ...]) -> dict:
    rows = []
    for n in lengths:
        at = [r for r in runs if r["n_tokens"] == n]
        row = {"n_tokens": n, "runs": len(at)}
        for kind in (*remotes, "local"):
            row[f"{kind}_ttft_s"] = _median(at, kind, lambda t: t["ttft_s"])
            row[f"{kind}_ready_s"] = _median(at, kind, lambda t: t["ready_s"])
        for kind in remotes:
            row[f"{kind}_kv_s"] = _median(at, kind, lambda t: t["kv_s"])
            row[f"{kind}_stream_s"] = _median(at, kind, lambda t: t["kv_s"] - t["ttft_s"])
            row[f"{kind}_token_exact_runs"] = sum(r[kind]["first_difference"] is None for r in at)
            row[f"{kind}_tie_flip_runs"] = sum(r[kind].get("tie_flip") is True for r in at)
        rows.append(row)
    return {
        "rows": rows,
        "crossover_tokens": {k: {m: _crossover(rows, k, f"{m}_s") for m in ("ttft", "ready")} for k in remotes},
    }


def _crossover(rows: list[dict], kind: str, key: str) -> int | None:
    """The smallest length from which the remote path stays faster than local for every longer length."""
    best = None
    for row in reversed(rows):
        if row[f"{kind}_{key}"] >= row[f"local_{key}"]:
            break
        best = row["n_tokens"]
    return best


def project(receipt: dict, config: str, software_gib_s: float, path: str = "remote", kv_type: str = "f16") -> dict:
    """Replace the measured KV stream (descriptor to last byte) of remote path `path` with a faster link's transfer.

    The transfer takes the longer of the link's wire ceiling and the measured
    XKV software rate; every other stage keeps its measured median. TTFT
    does not change: the descriptor is a few hundred bytes. kv_type is the
    path's KV format; a hybrid model's recurrent state is counted too.
    """
    c, fmt = node.model_config(config), wire.TensorFormat(kv_type)
    out = {"software_GiB_s": software_gib_s, "path": path, "kv_type": kv_type}
    for key in ("10GbE", "100GbE"):
        link = costmodel.LINKS[key]
        rows = []
        for row in receipt["summary"]["rows"]:
            n = row["n_tokens"]
            nbytes = costmodel.stream_bytes(node.descriptor(c, n, k=fmt), node.CHUNK_TOKENS)
            transfer = max(link.transfer_s(nbytes), nbytes / (software_gib_s * 2**30))
            ready = row[f"{path}_ready_s"] - row[f"{path}_stream_s"] + transfer
            rows.append(
                {
                    "n_tokens": n,
                    "stream_bytes": nbytes,
                    "transfer_s": transfer,
                    "remote_ready_s": ready,
                    "local_ready_s": row["local_ready_s"],
                }
            )
        out[key] = {"rows": rows, "ready_crossover_tokens": _crossover(rows, "remote", "ready_s")}
    return out


def make_prompts(hf_dir: str, corpus: str, out: str, lengths: list[int]) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir)
    body = tok(Path(corpus).read_text())["input_ids"]
    head = "Summarize the following text in three sentences.\n\n"

    def chat(k: int) -> list[int]:
        msg = [{"role": "user", "content": head + tok.decode(body[:k])}]
        return list(tok.apply_chat_template(msg, add_generation_prompt=True, return_dict=False))

    sets = {}
    for n in lengths:
        k = n - len(chat(0))
        if k <= 0 or k > len(body):
            raise ValueError(f"cannot build a {n}-token prompt from {len(body)} corpus tokens")
        ids = chat(k)
        while len(ids) > n:  # decode-encode boundaries can add a token
            k -= len(ids) - n
            ids = chat(k)
        sets[f"n{len(ids)}"] = np.asarray(ids, np.uint32)
    np.savez(out, **sets)


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if "--stop" in args:
        raise SystemExit("stop prefill nodes locally, not over TCP")
    if cmd == "prompts":
        make_prompts(args[0], args[1], args[2], [int(a) for a in args[3:]])
    elif cmd == "prefill-node":
        import argparse

        p = argparse.ArgumentParser()
        p.add_argument("args", nargs="+")
        p.add_argument("--bind", default="127.0.0.1")
        p.add_argument("--allow", action="append", default=[], metavar="PEER_IP")
        opts = p.parse_args(args)
        args = opts.args
        engine = LlamaServe(args[0], args[1], *args[4:5])
        try:
            node.serve_prefill(engine, args[2], socket.create_server((opts.bind, int(args[3]))), allow=opts.allow)
        finally:
            engine.close()
    elif cmd in ("decode-node", "service-sweep"):
        if cmd == "decode-node":
            tool, model, host, port, prompts, repeat, n_gen = args[:7]
            addrs = [(host, int(port))]
            receipt = decode_node(tool, model, addrs[0], prompts, int(repeat), int(n_gen))
        else:
            url, prefill, prompts, repeat, n_gen = args[:5]
            prefills = _prefills(prefill)
            prefix_tokens = int(args[5]) if len(args) > 5 else 0
            receipt = sweep(
                service_run(url, prefills, prefix_tokens), prompts, int(repeat), int(n_gen), tuple(prefills)
            )
        print(json.dumps(receipt, indent=1))
    elif cmd == "project":
        receipt = json.loads(Path(args[0]).read_text())
        print(json.dumps(project(receipt, args[1], float(args[2]), *args[3:5]), indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
