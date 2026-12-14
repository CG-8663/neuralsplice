"""NeuralSplice dogfooding harness: real agent-shaped traffic at the front door.

For every workload item the harness asks the door twice — once as
`model: "splice"` (AUTO routes it, specfabric legs carry a token-level
parity check) and once as the strongest runnable `single:*` baseline —
then writes a receipt: per-request decode tok/s both ways, the speedup,
the parity verdict, and any composer fallback. A failed token-level
parity check is a corruption and exits 1. A text divergence with no
token check is reported separately: quantized-KV continuous batching
(llama.cpp --parallel, q8_0 cache, flash attention) can flip a greedy
near-tie, so a text difference is a flag to read, not proof of
corruption. The door unreachable or not ready exits 2.

usage:
  python tools/dogfood.py [--door http://127.0.0.1:18092]
      [--baseline single:llamacpp-127.0.0.1-8080]
      [--prompts items.jsonl] [--repeats N] [--out receipts/]
      [--stream]

A prompts file is one JSON object per line: {"prompt": "...", "chat":
[...] or "messages": [...], "max_tokens": 128} — "chat"/"messages" items
go to /v1/chat/completions, everything else to /v1/completions.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Agent-shaped defaults: a code edit, a triage answer, a summarize, and a
# short command choice — the shapes dogfooding traffic actually sends.
WORKLOAD = [
    {"name": "edit", "prompt": "Refactor this function to remove the "
     "duplicated retry logic while keeping the timeout behaviour: "
     "def fetch(url, tries=3): ...", "max_tokens": 192},
    {"name": "triage", "messages": [
        {"role": "user", "content": "CI failed on the fmt job after this "
         "diff — one line answer: what do I check first?"}],
     "max_tokens": 64},
    {"name": "summarize", "prompt": "Summarize this log excerpt in two "
     "sentences: worker A pulled 4 layers, verify passed 31/31 tokens, "
     "fallback engaged once after connect reset.", "max_tokens": 96},
    {"name": "choose", "messages": [
        {"role": "user", "content": "Reply with exactly one word: "
         "rebase or merge — the PR has three fixup commits."}],
     "max_tokens": 16},
]


def _post(url: str, body: dict[str, Any], timeout: float) -> tuple[float, dict[str, Any]]:
    started = time.perf_counter()
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        payload = json.loads(resp.read())
    return time.perf_counter() - started, payload


def _get(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def _body(item: dict[str, Any], model: str, parity: bool = False) -> tuple[str, dict[str, Any]]:
    """(endpoint, request body). A messages/chat item goes to chat
    completions; the door reads its model field for the route.

    temperature 0 pins both legs greedy so text_match compares like with
    like — the door already refuses anything else, but a sampled baseline
    would otherwise invent "divergences" the spec path never made."""
    body: dict[str, Any] = {"model": model, "max_tokens": item.get("max_tokens", 128), "temperature": 0}
    if parity:
        body["parity"] = True
        # ask the door for each emitted token's target top-2 — the margins
        # tell a measured near-tie apart from a clean divergence
        body["logprobs"] = True
    if item.get("messages") or item.get("chat"):
        body["messages"] = item.get("messages") or item.get("chat")
        return "/v1/chat/completions", body
    body["prompt"] = item.get("prompt", "")
    return "/v1/completions", body


def _margins(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Top-2 margin stats from the splice leg's logprobs.content — the
    thinnest argmax race in the generation bounds how reproducible the
    text could ever be."""
    choice = (payload.get("choices") or [{}])[0]
    content = (choice.get("logprobs") or {}).get("content") or []
    margins = []
    for entry in content:
        tops = entry.get("top_logprobs") or []
        if len(tops) >= 2:
            margins.append(round(tops[0]["logprob"] - tops[1]["logprob"], 4))
    if not margins:
        return None
    thinnest = min(range(len(margins)), key=margins.__getitem__)
    return {
        "n_scored": len(margins),
        "median_margin": round(statistics.median(margins), 4),
        "min_margin": margins[thinnest],
        "min_margin_token": thinnest,
        "near_tie_rate": round(sum(m < 0.1 for m in margins) / len(margins), 3),
    }


def _text_of(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message")
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(choice.get("text", ""))


def _baseline(door: str, item: dict[str, Any], timeout: float) -> str:
    """Strongest runnable single mode for this request's shape — the
    planner's own estimate, restricted to single:* so the fallback a
    caller gets by hand is what the receipt compares against."""
    plan = _get(f"{door}/v1/splice/plan?prompt_tokens=64"
                f"&max_tokens={item.get('max_tokens', 128)}", timeout)
    best, best_est = None, math.inf
    for mode in plan["modes"]:
        if not mode["mode"].startswith("single:") or not mode["runnable"]:
            continue
        est = mode["estimate_s"]["total"]
        if est < best_est:
            best, best_est = mode["mode"], est
    if best is None:
        raise SystemExit("dogfood: no runnable single:* mode — check /v1/splice/status")
    return best


def run(args: argparse.Namespace) -> int:
    door = args.door.rstrip("/")
    try:
        ready = _get(f"{door}/v1/splice/ready", 5.0)
    except (OSError, ValueError) as error:
        print(f"dogfood: door unreachable: {error}", file=sys.stderr)
        return 2
    if not ready.get("ready"):
        print(f"dogfood: door not ready: {ready}", file=sys.stderr)
        return 2
    if args.prompts:
        items = [json.loads(line) for line in Path(args.prompts).read_text().splitlines()
                 if line.strip()]
    else:
        items = WORKLOAD
    items = items * args.repeats
    rows = []
    corruptions = 0
    divergences = 0
    for i, item in enumerate(items):
        name = item.get("name", f"req-{i}")
        baseline = args.baseline or _baseline(door, item, args.timeout)
        row: dict[str, Any] = {"name": name, "baseline": baseline}
        try:
            splice_s, splice_payload = _post(
                f"{door}{_body(item, args.splice_model, parity=True)[0]}",
                _body(item, args.splice_model, parity=True)[1], args.timeout)
            base_s, base_payload = _post(
                f"{door}{_body(item, baseline)[0]}",
                _body(item, baseline)[1], args.timeout)
        except urllib.error.HTTPError as error:
            row["error"] = f"HTTP {error.code}: {error.read()[:200]!r}"
            rows.append(row)
            continue
        except (OSError, ValueError) as error:
            row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
            continue
        splice_info = splice_payload.get("splice", {})
        splice_toks = splice_payload.get("usage", {}).get("completion_tokens", 0)
        base_toks = base_payload.get("usage", {}).get("completion_tokens", 0)
        splice_text, base_text = _text_of(splice_payload), _text_of(base_payload)
        if args.self_check:
            # determinism floor: the baseline against itself. A splice
            # divergence inside the baseline's own run-to-run noise is
            # not evidence of anything — report the floor next to it.
            try:
                _, base2_payload = _post(
                    f"{door}{_body(item, baseline)[0]}",
                    _body(item, baseline)[1], args.timeout)
                base2_text = _text_of(base2_payload)
            except (urllib.error.HTTPError, OSError, ValueError) as error:
                row["baseline_self_error"] = f"{type(error).__name__}: {error}"
            else:
                row["baseline_self_match"] = base2_text == base_text
                if not row["baseline_self_match"]:
                    row["baseline_self_diverge_at"] = next(
                        (i for i, (a, b) in enumerate(
                            zip(base2_text, base_text, strict=False)) if a != b),
                        min(len(base2_text), len(base_text)))
        parity = splice_info.get("parity") or {}
        checked = bool(parity.get("checked", "match" in parity))
        text_match = splice_text == base_text
        # first offset where the texts split — a mid-stream flip reads as
        # a near-tie; an empty or truncated splice text reads as a bug
        diverge_at = next(
            (i for i, (a, b) in enumerate(zip(splice_text, base_text, strict=False)) if a != b),
            min(len(splice_text), len(base_text)))
        row.update({
            "mode": splice_info.get("mode"),
            "splice_s": round(splice_s, 3), "baseline_s": round(base_s, 3),
            "speedup": round(base_s / splice_s, 3) if splice_s else None,
            "splice_tok_s": round(splice_toks / splice_s, 1) if splice_s else None,
            "baseline_tok_s": round(base_toks / base_s, 1) if base_s else None,
            "parity_checked": checked,
            "text_match": text_match,
            "splice_finish": (splice_payload.get("choices") or [{}])[0].get("finish_reason"),
            "baseline_finish": (base_payload.get("choices") or [{}])[0].get("finish_reason"),
        })
        margins = _margins(splice_payload)
        if margins:
            row["margins"] = margins
        if not text_match:
            row["diverge_at"] = diverge_at
            row["splice_text_len"] = len(splice_text)
            row["baseline_text_len"] = len(base_text)
        if splice_info.get("composer", {}).get("fallback"):
            row["fallback"] = splice_info["composer"]["fallback"]
        if checked and parity.get("match") is False:
            corruptions += 1
            row["corruption"] = parity
        elif not text_match:
            divergences += 1
        rows.append(row)
    speedups = [r["speedup"] for r in rows if r.get("speedup")]
    receipt = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "door": door, "splice_model": args.splice_model, "requests": len(rows),
        "corruptions": corruptions,
        "text_divergences": divergences,
        "errors": sum(1 for r in rows if r.get("error")),
        "speedup_geomean": round(math.exp(
            sum(math.log(s) for s in speedups) / len(speedups)), 3) if speedups else None,
        "speedup_median": round(statistics.median(speedups), 3) if speedups else None,
        "rows": rows,
    }
    self_matches = [r["baseline_self_match"] for r in rows
                    if "baseline_self_match" in r]
    if self_matches:
        receipt["baseline_self_agreement"] = round(
            sum(self_matches) / len(self_matches), 3)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"dogfood-{receipt['created_at'].replace(':', '')}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    keys = ["requests", "corruptions", "text_divergences", "errors",
            "speedup_geomean", "speedup_median", "baseline_self_agreement"]
    print(json.dumps({k: receipt[k] for k in keys if k in receipt}, indent=2))
    print(f"receipt: {path}", file=sys.stderr)
    return 0 if not corruptions else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="dogfood",
        description="point agent-shaped traffic at the NeuralSplice front door and "
                    "receipt the speedup + parity")
    parser.add_argument("--door", default="http://127.0.0.1:18092")
    parser.add_argument("--splice-model", default="splice",
                        help="model field on the measured leg — 'splice' lets "
                             "AUTO route; a mode label forces that mode "
                             "(parity-gated modes still answer when forced)")
    parser.add_argument("--baseline",
                        help="single:* mode the receipt compares against; "
                             "default picks the planner's best per request")
    parser.add_argument("--prompts", type=Path,
                        help="jsonl of {prompt|messages, max_tokens}; default "
                             "is the built-in agent workload")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--self-check", action="store_true",
                        help="run the baseline leg a second time per request "
                             "and receipt its self-agreement — the "
                             "determinism floor a divergence is read against")
    parser.add_argument("--out", type=Path, default=Path("receipts"))
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
