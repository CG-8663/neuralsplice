"""agent P0 #12273/#12280 ABBA harness: xkv cross-engine split vs standalone hosts.

Extends xkv_disagg.sweep's rotation (arm order rotates per rep, warm-up on the
shortest prompt, first-difference parity) to four arms:

  A  llama.cpp CUDA standalone               POST /completion, buffered
  B  llama.cpp Metal standalone              POST /completion, buffered
  BP mlx-lm standalone (Studio, in process)   tools/wg1/bp_mlx.py, merged after
  C  public NeuralSplice API xkv split        POST {router}/v1/completions

Every HTTP arm runs client-side from the driving host so wall clocks are
uniform. Parity is recorded per arm pair; the receipt names the first
differing token, never silently averages past it.

For a grouped job use {"job": <repository_job.py output>, "arm": {"kind":
"llama", "url": "...", "width": 4}, "out": "native.json"}. Start with an empty
job cache. Use reference=<native receipt path> to compare full arrays; without
a reference, only structural checks run. min_cache maps request IDs to minimum
measured hit lengths. For serial pressure controls use slots=[0,1] and
placement=sticky or lru with the native RAM cache disabled on every arm.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path


def _first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def _post_json(url, body, timeout=3600):
    """POST JSON, wait for the full reply. Returns (wall_s, reply)."""
    t0 = time.perf_counter()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        reply = json.load(r)
    return time.perf_counter() - t0, reply


def _valid_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(t) is int and 0 <= t < 2**32 for t in ids)


def _evidence(wall, reply, ids, finish):
    if not _valid_ids(ids):
        raise ValueError("missing or invalid raw output IDs")
    t = dict(reply.get("timings") or {})
    for k in ("cache_n", "prompt_n", "root_epoch", "root_restore_ms", "fills", "restored_n", "boundary_logits"):
        if k in reply:
            if k in t and t[k] != reply[k]:
                raise ValueError(f"conflicting {k}")
            t[k] = reply[k]
    return {
        "ttft_s": None,  # a buffered response cannot measure first-token latency
        "wall_s": wall, "tokens": ids, "n_gen_actual": len(ids), "finish": finish,
        "server_timings": t, "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n"),
        "id_slot": reply.get("id_slot"), "truncated": reply.get("truncated", False),
    }


def run_llama(url, tokens, n_gen, *, cache_prompt=False, id_slot=None):
    body = {
        "prompt": [int(t) for t in tokens],
        "n_predict": n_gen,
        "temperature": 0.0,
        "seed": 0,
        "cache_prompt": cache_prompt,
        "return_tokens": True,
    }
    if id_slot is not None:
        body["id_slot"] = id_slot
    wall, reply = _post_json(url + "/completion", body)
    return _evidence(wall, reply, reply.get("tokens"), reply.get("stop_type"))


def run_router(url, tokens, n_gen, model, *, cache_prompt=False, session=None, root_prefix=None):
    body = {
        "prompt": [int(t) for t in tokens],
        "max_tokens": n_gen,
        "temperature": 0.0,
        "model": model,
        "return_tokens": True,
        "cache_prompt": cache_prompt,
    }
    if session is not None:
        body.update(session=session, root_prefix=root_prefix)
    wall, reply = _post_json(url + "/v1/completions", body)
    choice = reply["choices"][0]
    ids = choice.get("token_ids", reply.get("token_ids", reply.get("ids")))
    return _evidence(wall, reply, ids, choice.get("finish_reason")) | {"text": choice["text"]}


def run_xkv_service(url, tokens, n_gen):
    """Decode-service receipt path: carries token ids + stage timings."""
    body = {"prompt": [int(t) for t in tokens], "n_gen": n_gen, "prefill": None}
    wall, reply = _post_json(url + "/v1/decode", body)
    t = reply.get("timings") or {}
    return {
        "ttft_s": t.get("ttft_s"),
        "wall_s": wall,
        "tokens": [int(x) for x in reply.get("tokens") or []],
        "n_gen_actual": len(reply.get("tokens") or []),
        "server_timings": t,
        "kv_bytes": reply.get("kv_bytes"),
    }


def sweep(cfg):
    import numpy as np
    sets = np.load(cfg["prompts"])
    lengths = sorted(int(k[1:]) for k in sets.files)
    n_gen = cfg["n_gen"]
    arms = cfg["arms"]  # ordered: warm-up uses the first arm
    refs = cfg.get("references", {})
    warm = sets[f"n{lengths[0]}"]
    for name in arms:
        _dispatch(arms[name], warm, 4)
    runs = []
    for n in lengths:
        tokens = sets[f"n{n}"]
        names = list(arms)
        for rep in range(cfg.get("repeat", 3)):
            s = rep % len(names)
            order = names[s:] + names[:s]
            out = {}
            for name in order:
                try:
                    out[name] = _dispatch(arms[name], tokens, n_gen)
                except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
                    out[name] = {"error": f"{type(e).__name__}: {e}"[:200]}
                    print(f"{name} n={n}: {out[name]['error']}", flush=True)
            for name, ref in refs.items():
                row, base = out[name], out[ref]
                row["reference"] = ref
                if row.get("tokens") and base.get("tokens"):
                    row["first_difference"] = _first_difference(row["tokens"], base["tokens"])
                else:
                    row["parity_error"] = "missing candidate or reference IDs"
            runs.append({"n_tokens": n, "rep": rep, **out})
        print(f"n={n} done", flush=True)
    return {"n_gen": n_gen, "lengths": lengths, "repeat": cfg.get("repeat", 3), "runs": runs}


def _dispatch(arm, tokens, n_gen):
    cache = arm.get("cache_prompt", False)
    if arm["kind"] == "llama":
        return run_llama(arm["url"], tokens, n_gen, cache_prompt=cache, id_slot=arm.get("id_slot"))
    if arm["kind"] == "router":
        return run_router(arm["url"], tokens, n_gen, arm["model"], cache_prompt=cache,
                          session=arm.get("session"), root_prefix=arm.get("root_prefix"))
    if arm["kind"] == "merged":
        return arm["results"][str(len(tokens))]
    raise ValueError(f"unknown arm kind {arm['kind']}")


def _ids(value, url):
    if isinstance(value, str):
        _, reply = _post_json(url + "/tokenize", {
            "content": value, "add_special": False, "parse_special": True,
        })
        value = reply["tokens"]
    if not _valid_ids(value):
        raise ValueError("expected a nonempty token sequence")
    return value


def _prepare(job, url):
    if type(job["n_gen"]) is not int or job["n_gen"] <= 0:
        raise ValueError("expected positive n_gen")
    roots = {name: _ids(value, url) for name, value in job["roots"].items()}
    if "root_n" in job:
        n = job["root_n"]
        if n <= 0 or any(len(root) < n for root in roots.values()):
            raise ValueError("repository shorter than the requested root")
        roots = {name: root[:n] for name, root in roots.items()}
    waves = [[t | {"suffix": _ids(t["suffix"], url)} for t in wave] for wave in job["waves"]]
    if "max_suffix" in job and any(len(t["suffix"]) > job["max_suffix"] for w in waves for t in w):
        raise ValueError("suffix exceeds the job budget")
    prepared = {"roots": roots, "waves": waves, "n_gen": job["n_gen"]}
    # Keep the referee fields: a dropped palindrome flag silently skips the
    # manifest check, and a dropped budget makes the SHA cover None.
    for key in ("palindrome", "root_n", "max_suffix"):
        if key in job:
            prepared[key] = job[key]
    return prepared


def _request(arm, job, group, release, index, task):
    start = time.monotonic_ns()
    tokens = job["roots"][task["root"]] + task["suffix"]
    row = {"id": task["id"], "group": group, "release_ns": release, "start_ns": start,
           "root": task["root"], "input_n": len(tokens),
           "prompt_sha": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
    if "session" in arm:
        row["requested_root_n"] = len(job["roots"][task["root"]])
        arm = arm | {"session": f"{arm['session']}:{task['root']}", "root_prefix": row["requested_root_n"]}
    if "slots" in arm:
        slot = arm["slots"][index % len(arm["slots"])]
        arm = arm | {"id_slot": slot}
        row["requested_slot"] = slot
    try:
        row.update(_dispatch(arm, tokens, job["n_gen"]))
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
    row["end_ns"] = time.monotonic_ns()
    return row


def _pressure_slot(arm, root, leases):
    slots = arm["slots"]
    if arm["placement"] == "sticky":
        return leases.setdefault(root, slots[len(leases) % len(slots)])
    if arm["placement"] != "lru":
        raise ValueError("unknown placement")
    if root in leases:
        slot = leases.pop(root)
    elif len(leases) < len(slots):
        slot = slots[len(leases)]
    else:
        slot = leases.pop(next(iter(leases)))
    leases[root] = slot
    return slot


def _run_waves(job, arm):
    waves = job["waves"]
    if "placement" in arm and (arm["kind"] != "llama" or max(map(len, waves)) != 1):
        raise ValueError("pressure placement requires a serial native trace")
    rows, leases = [], {}
    with ThreadPoolExecutor(max_workers=arm.get("width", max(map(len, waves)))) as pool:
        for group, wave in enumerate(waves):
            release = time.monotonic_ns()
            route = arm
            if "placement" in arm:
                route = arm | {"slots": [_pressure_slot(arm, wave[0]["root"], leases)]}
            pending = [pool.submit(_request, route, job, group, release, i, t) for i, t in enumerate(wave)]
            rows.extend(f.result() for f in pending)
    return rows


def _manifest_error(job):
    """An outer palindrome replays the first half's requests in reverse.
    Each first-half wave is mirrored by one second-half wave in reverse
    wave order, and inside a mirrored pair the (root, suffix) requests are
    reversed too. IDs are not compared: they only need to be unique per
    half, which run_job already enforces."""
    waves = job["waves"]
    n = len(waves)
    if n < 2 or n % 2:
        return "outer palindrome needs an even positive wave count"
    half = n // 2
    first = [(t.get("root"), tuple(t.get("suffix") or ())) for w in waves[:half] for t in w]
    second = [(t.get("root"), tuple(t.get("suffix") or ())) for w in waves[half:] for t in w]
    if first != second[::-1]:
        return "second half is not the reversed first half"
    return None


def run_job(job, arm):
    """Charge tokenization once per root and suffix; never sum overlapping calls."""
    start = time.monotonic_ns()
    job = _prepare(job, arm.get("tokenizer_url", arm["url"]))
    ready = time.monotonic_ns()
    waves = job["waves"]
    ids = [t["id"] for wave in waves for t in wave]
    if job.get("palindrome"):
        # The second half revisits the first half's IDs in reverse: uniqueness
        # is per half, not global.
        half = len(waves) // 2
        unique_ok = (
            len(waves) >= 2 and len(waves) % 2 == 0 and all(waves)
            and len(set(t["id"] for w in waves[:half] for t in w)) == sum(len(w) for w in waves[:half])
            and len(set(t["id"] for w in waves[half:] for t in w)) == sum(len(w) for w in waves[half:])
        )
    else:
        unique_ok = ids and len(set(ids)) == len(ids) and all(waves)
    if not unique_ok:
        raise ValueError("expected nonempty waves with unique request IDs")
    if arm["kind"] not in ("llama", "router"):
        raise ValueError("a live endpoint is required")
    arm = {"cache_prompt": True, **arm}
    rows = _run_waves(job, arm)
    end = max(r["end_ns"] for r in rows)
    wall = (end - start) / 1e9
    latency = sorted((r["end_ns"] - r["release_ns"]) / 1e9 for r in rows)
    result = {"rows": rows, "n_gen": job["n_gen"], "cache_prompt": arm["cache_prompt"],
              "arm": {k: arm[k] for k in ("kind", "slots", "placement", "width", "id_slot") if k in arm},
              "inputs": job, "ready_ns": ready,
              "start_ns": start, "end_ns": end, "wall_s": wall,
              "p50_s": latency[(len(rows) - 1) // 2], "p95_s": latency[(95 * len(rows) - 1) // 100]}
    manifest = json.dumps(
        {"roots": job.get("roots"), "waves": job["waves"], "n_gen": job["n_gen"],
         "root_n": job.get("root_n"), "max_suffix": job.get("max_suffix")},
        sort_keys=True, separators=(",", ":"))
    result["inputs_sha256"] = hashlib.sha256(manifest.encode()).hexdigest()
    # Only a manifest-declared outer palindrome is checked; legacy jobs stay valid.
    if job.get("palindrome"):
        palindrome = _manifest_error(job)
        if palindrome:
            result["errors"] = [palindrome]
            return result
    for field in ("cache_n", "prompt_n"):
        if all(type(r.get(field)) is int for r in rows):
            result[field] = sum(r[field] for r in rows)
    result["errors"] = job_errors(result, result)
    if not result["errors"]:
        result["useful_ids_s"] = sum(len(r["tokens"]) for r in rows) / wall
    return result


def _finish_error(finish, size, limit):
    if finish in ("length", "limit"):
        return None if size == limit else "short length stop"
    if finish not in ("stop", "eos") or size > limit:
        return "invalid stop or output length"
    return None


def _cache_error(row):
    cached, evaluated = row.get("cache_n"), row.get("prompt_n")
    if not all(type(n) is int and n >= 0 for n in (cached, evaluated)) or cached + evaluated != row["input_n"]:
        return "inconsistent prompt accounting"
    t = row["server_timings"]
    # Replaying token N-1 into state at N silently advances recurrent layers twice.
    if "restored_n" in t and t["restored_n"] != cached:
        return "restore cursor differs from evaluated boundary"
    if evaluated == 0 and (t.get("boundary_logits") is not True or t.get("restored_n") != cached):
        return "full hit without boundary logits"
    return None


def _lease_error(row):
    if "requested_root_n" not in row:
        return None
    t = row["server_timings"]
    epoch, fills = t.get("root_epoch"), t.get("fills")
    if type(epoch) is not int or epoch < 1 or type(fills) is not int or fills not in (0, 1):
        return "missing or invalid root epoch/fill evidence"
    if t.get("root_n") != row["requested_root_n"]:
        return "root boundary mismatch"
    if not fills and row["cache_n"] < row["requested_root_n"]:
        return "lease hit replayed part of the root"
    return None


def _row_error(row, limit):
    if row.get("error") or row.get("truncated") or not _valid_ids(row.get("tokens")):
        return row.get("error") or "truncated or missing IDs"
    if row.get("requested_slot", row.get("id_slot")) != row.get("id_slot"):
        return "slot mismatch"
    return _cache_error(row) or _lease_error(row) or _finish_error(row.get("finish"), len(row["tokens"]), limit)


def _comparison(ref, row, limit, required):
    error = _row_error(ref, limit) or _row_error(row, limit)
    if error:
        return error
    if ref["prompt_sha"] != row["prompt_sha"]:
        return "request mismatch"
    if row["cache_n"] < required:
        return "missing promised cache hit"
    diff = _first_difference(ref["tokens"], row["tokens"])
    if diff is not None:
        return f"first differing token {diff}"
    if (ref["finish"] in ("stop", "eos")) != (row["finish"] in ("stop", "eos")):
        return "different finish"
    return None


def _arm_error(arm, order, limit):
    rows = arm.get("rows", [])
    if arm.get("n_gen") != limit or [(r["group"], r["id"]) for r in rows] != order:
        return "incomplete or reordered arm"
    if not arm["cache_prompt"] and any(r.get("cache_n") for r in rows):
        return "cache-off control reported a hit"
    return None


def _stock_reference_error(reference):
    """The numerical reference is untouched native serial greedy on the same
    inputs: no speculation, no cache_prompt, no root lease, one width."""
    arm = reference.get("arm") or {}
    if reference.get("self_reference"):
        return "reference run compared against itself"
    if arm.get("width") not in (None, 1):
        return "reference must be serial (width 1)"
    if arm.get("kind") not in ("llama", "router"):
        return "reference must be a native endpoint receipt"
    rows = reference.get("rows") or []
    if any(r.get("cache_n", 0) for r in rows):
        return "reference must be cache-off serial greedy"
    if reference.get("signoff") != "stock-serial-greedy":
        return "reference lacks the stock-serial-greedy signoff"
    return None


def promotion_errors(reference, candidate, *, min_cache=None):
    """Promotion is stricter than a structural pass. The reference must be a
    distinct receipt that was signed off as untouched stock serial greedy,
    and it must carry the same inputs as the candidate. Self-reference is
    refused before any row is compared."""
    if reference is candidate or reference.get("self_reference"):
        return ["reference must be a distinct stock serial receipt"]
    stock = _stock_reference_error(reference)
    if stock:
        return [stock]
    return job_errors(reference, candidate, min_cache=min_cache)


def job_errors(reference, candidate, *, min_cache=None):
    """A warm claim needs measured hits, not merely cache_prompt=true.
    This is the structural check: same inputs, complete row set, matching
    token streams. It never promotes on its own; main() runs
    promotion_errors for that."""
    if not reference.get("rows") or reference.get("inputs") != candidate.get("inputs"):
        return ["absent arm or different inputs"]
    job = reference["inputs"]
    order = [(i, task["id"]) for i, wave in enumerate(job["waves"]) for task in wave]
    for arm in (reference, candidate):
        error = _arm_error(arm, order, job["n_gen"])
        if error:
            return [error]
    required = min_cache or {}
    if required.keys() - {task_id for _, task_id in order}:
        return ["unknown cache-hit request"]
    errors = []
    for ref, row in zip(reference["rows"], candidate["rows"], strict=True):
        error = _comparison(ref, row, job["n_gen"], required.get(row["id"], 0))
        if error:
            errors.append(f"{row['id']}: {error}")
    return errors


def merge_bp(receipt, bp_path):
    bp = json.loads(Path(bp_path).read_text())
    for run in receipt["runs"]:
        key = str(run["n_tokens"])
        if key in bp:
            run["BP"] = bp[key]
    return receipt


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    if "job" in cfg:
        receipt = run_job(cfg["job"], cfg["arm"])
        reference = json.loads(Path(cfg["reference"]).read_text()) if "reference" in cfg else None
        if reference is None:
            # Structural errors still fail the run. Without a reference the
            # receipt keeps its own rows and exits nonzero naming the reason.
            receipt["reference_pending"] = True
            receipt["compared_to_reference"] = False
            receipt["errors"] = receipt["errors"] + [
                "promotion requires a signed-off stock serial reference receipt"]
        else:
            receipt["errors"] = promotion_errors(reference, receipt, min_cache=cfg.get("min_cache"))
            receipt["compared_to_reference"] = True
        if receipt["errors"]:
            receipt.pop("useful_ids_s", None)
    else:
        receipt = sweep(cfg)
    if cfg.get("bp_receipt"):
        receipt = merge_bp(receipt, cfg["bp_receipt"])
    out = cfg["out"]
    Path(out).write_text(json.dumps(receipt, indent=1))
    print(f"wrote {out}")
    if receipt.get("errors"):
        raise SystemExit("job failed: " + "; ".join(receipt["errors"]))


if __name__ == "__main__":
    main()
