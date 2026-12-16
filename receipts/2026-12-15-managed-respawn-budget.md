# `splice up MODEL --draft-spec`: the live start that failed, and its cause

2026-12-15, x86 CPU host, llama.cpp `fb8774a` + `llama-ls-partial.patch`, qwen3-0.6b Q4_K_M,
`--draft-spec ngram-simple`. Correctness only; no speed claim.

## What failed

The first of three live starts answered its first request with HTTP 500 after about six minutes. The worker's log ended
at its admission line, both replacement workers stopped before theirs, and `/health` said `respawn_fails: 2`.

## Cause

Three steps, each measured below.

1. **The request outran `--timeout 300`.** The host had a load average of 80 to 120 on 24 cores and a second
   door was loading the same model. The same 64-token request took 4.6 to 122.8 s here at load 56 to 115
   (median 12.4 s, 68 requests).
2. **The door restarts the worker when a request's budget runs out.** It kills the worker with SIGKILL, so the
   worker's log says nothing. The door's log said nothing either.
3. **The replacement had 30 s to become ready; the first worker had 120 s.** `splice-door serve` passed
   `--respawn-wait 30` to the door while giving the first worker `--ready-wait 120`. A replacement reloads the
   model and, with a drafter, reruns the admission probe. Worker startup here took 3.4 to 34.5 s
   (median 4.9 s, 34 fresh starts). Both replacements were killed at 30 s, and the door answered 500.

The session's clock fits: the plain door's request ended 165 s after it started, the managed request then
ran 300 s to its deadline, and two 30 s waits plus backoff end at the logged failure time, within a second.
The plain door never restarted its worker (its log has three lines), so its request finished inside one budget.

## Reproduction

`--timeout 3` makes any long request outrun its budget; the old cap is forced with `--respawn-wait 1`.

```sh
splice-door serve --model qwen3-0.6b-q4km.gguf --draft-spec ngram-simple --port P --timeout 3 --respawn-wait 1
# then: POST /v1/completions, max_tokens 1500
```

| | before | after, same flags | after, default flags |
|---|---|---|---|
| door `--respawn-wait` | 1 (stands in for 30 under load) | 1 | 120, from `--ready-wait` |
| long request | 500 `pipeline`, 6.8 s | 500 `pipeline`, 6.8 s | 504 `deadline`, 15.4 s |
| `respawn_fails` | 2 | 2 | 0 |
| next request (2 tokens) | 500 | 500 | 200, `' Paris.'` |
| door log | nothing | `door: request failed (Timeout); restarting the worker`, `door: worker restart 1/2 failed (WorkerNotReady)`, `2/2` | `door: request failed (Timeout); restarting the worker`, then each replacement's `in-worker drafter admitted` |
| who killed the first worker | `kill(worker, SIGKILL)` from the door (strace) | same | same |

Before the change the door stayed broken: every later request failed the same way, because no worker could
get ready in the cap.

## Change

- `splice-door serve`: `--respawn-wait` defaults to `--ready-wait`. A replacement repeats the first worker's
  startup and gets the same budget. An explicit `--respawn-wait` still wins. The door returns as soon as the
  ready file appears, so a healthy restart is no slower.
- `splice-core serve`: one stderr line when a failed request makes it restart the worker, and one for each
  restart that fails, with the error name.

## Checks

- `layer-splice/tests/unit/test_managed_supervisor.py::test_a_replacement_worker_gets_the_first_workers_ready_budget`:
  six cases (managed and plain; default, `--ready-wait 300`, explicit `--respawn-wait 45`). Four failed before
  the change with `30.0 == 120` and `30.0 == 300`.
- 34 fresh `splice up MODEL --draft-spec ngram-simple` starts before the change, two requests each, under
  strace: 68 of 68 answered 200, the second answer equal to the first, `respawn_fails` 0. The failure needs
  a request slower than its budget; ordinary starts do not show it.
- `pytest tools formal`: 83 passed. composer: 449 passed. layer-splice (non-live): 346 passed, 6 skipped.
  spec-fabric and xkv-bridge: passed. `make -C layer-splice/native test`: pass.
  `zig build test -Doptimize=ReleaseFast`: 794/794.

## Not covered

- The door still restarts a worker that is slow but alive. After a blown budget it cannot tell whether a reply
  is still on its way, so it rebuilds the channels.
- The original 300 s request was not replayed at that load; the 300 s figure comes from the session's clock.
