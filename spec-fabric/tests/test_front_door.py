"""Front door (spec-fabric M3): the unified OpenAI-compatible port.

Coverage:
  - specfabric routes run a real SF1 session (unix socket, VerifyServer +
    DraftClient) and emit verifier-exact token streams
  - greedy output equals the reference engine's argmax oracle exactly
  - OpenAI response shapes for /v1/completions and /v1/chat/completions,
    streaming SSE included
  - non-specfabric models proxy to the composer router; "auto" goes through
    the decide_only decision and can land on a specfabric mode
  - error surfaces are OpenAI-shaped and honest (400/503, never fake data)
"""

import hashlib
import http.server
import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import specfabric.adapters as adapters
from specfabric.adapters import (
    LocalReferenceDraft,
    LocalReferenceVerify,
    VOCAB_SIZE,
    _reference_logits,
)
import specfabric.front_door as fd_mod
from specfabric.front_door import (
    DoorError,
    FrontDoor,
    FrontDoorConfig,
    SpecLegs,
    load_config,
    make_server,
)

LEGS = SpecLegs(draft_url="draft://local", verify_url="verify://local")


def fake_tokenize(_url: str, text: str) -> list[int]:
    return [3, 1, 4]


def fake_detokenize(_url: str, tokens) -> str:
    return " ".join(f"t{t}" for t in tokens)


def expected_greedy(prompt: list[int], n: int) -> list[int]:
    """The target's own greedy continuation, computed straight from the
    reference logits — the oracle a lossless spec run must equal."""
    out: list[int] = []
    last = prompt[-1]
    for i in range(n):
        logits = _reference_logits(len(prompt) - 1 + i, last, VOCAB_SIZE)
        last = max(sorted(logits), key=lambda t: logits[t])
        out.append(last)
    return out


def local_door(**cfg) -> FrontDoor:
    cfg.setdefault("spec", LEGS)
    config = FrontDoorConfig(
        engine_tokenize=fake_tokenize,
        engine_detokenize=fake_detokenize,
        **cfg,
    )
    return FrontDoor(
        config,
        draft_factory=lambda legs: LocalReferenceDraft(seed=4),
        verify_factory=lambda legs: LocalReferenceVerify(greedy=True),
    )


class FakeRouter(http.server.BaseHTTPRequestHandler):
    """Composer route stub: decides specfabric when asked, else executes
    a single mode and returns the router's OpenAI-shaped reply."""

    bodies: list[dict] = []
    decide_mode = "single:main"
    reply_shape = "openai"  # "openai" (real router) or "native" (raw llama.cpp)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path == "/v1/completions":
            FakeRouter.bodies.append(body)
            if body.get("decide_only"):
                out = {"mode": self.decide_mode, "forced": False,
                       "prompt_tokens": 3, "gated": [], "unavailable": []}
                if self.decide_mode.startswith("specfabric:"):
                    out["endpoints"] = {"d": LEGS.draft_url, "t": LEGS.verify_url}
                    out["specfabric"] = {
                        "draft": {"engine": "d", "url": LEGS.draft_url},
                        "target": {"engine": "t", "url": LEGS.verify_url},
                    }
            elif self.reply_shape == "native":
                out = {"content": "router text", "stop": True, "model": "single:main",
                       "tokens_evaluated": len(body.get("prompt", "")), "tokens_predicted": 2,
                       "composer": {"mode": "single:main"}}
            else:
                # what hccomposer Router.complete actually returns: the engine's
                # OpenAI reply plus the composer decision block
                out = {"model": "single:main",
                       "choices": [{"index": 0, "text": "router text",
                                    "finish_reason": "length"}],
                       "usage": {"prompt_tokens": len(body.get("prompt", "")),
                                 "completion_tokens": 2,
                                 "total_tokens": len(body.get("prompt", "")) + 2},
                       "composer": {"mode": "single:main"}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *a):
        pass


class RouterFixture:
    def __enter__(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeRouter)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class TestSpecRoute(unittest.TestCase):
    def test_spec_completion_is_verifier_exact(self):
        door = local_door()
        resp, label = door.complete({"model": "specfabric", "prompt": "hi", "max_tokens": 8})
        prompt = fake_tokenize("", "hi")
        expected = expected_greedy(prompt, 8)
        self.assertEqual(label, "specfabric")
        self.assertEqual(resp["object"], "text_completion")
        text = resp["choices"][0]["text"]
        self.assertEqual(text, fake_detokenize("", expected))
        self.assertEqual(resp["usage"]["completion_tokens"], 8)
        self.assertEqual(resp["usage"]["prompt_tokens"], 3)

    def test_chat_completion_shape_and_template(self):
        applied: list[list] = []

        def apply_template(_url, messages):
            applied.append(list(messages))
            return "rendered-prompt"

        door = local_door(apply_template=apply_template)
        resp, _ = door.complete({
            "model": "specfabric", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(resp["object"], "chat.completion")
        msg = resp["choices"][0]["message"]
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(len(applied), 1)

    def test_chat_template_fallback_when_engine_lacks_it(self):
        def no_template(_url, _m):
            raise DoorError(404, "no route")

        door = local_door(apply_template=no_template)
        resp, _ = door.complete({
            "model": "specfabric", "max_tokens": 2,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(resp["object"], "chat.completion")

    def test_streaming_sse(self):
        door = local_door()
        chunks: list[str] = []
        door.stream({"model": "specfabric", "prompt": "hi",
                     "max_tokens": 6, "stream": True}, chunks.append)
        payload = "".join(chunks)
        self.assertIn("data: ", payload)
        self.assertTrue(payload.endswith("data: [DONE]\n\n"))
        frames = [json.loads(line[6:]) for line in payload.splitlines()
                  if line.startswith("data: {")]
        self.assertTrue(any(f["choices"][0]["finish_reason"] for f in frames))
        text = "".join(f["choices"][0]["text"] for f in frames
                       if f["choices"][0].get("text"))
        expected = expected_greedy(fake_tokenize("", "hi"), 6)
        # deltas detokenize per emitted batch, so batch boundaries lose the
        # fake detok's separator — compare token content, not spacing
        self.assertEqual(text.replace(" ", ""), "".join(f"t{t}" for t in expected))

    def _stream_text(self, door: FrontDoor, body: dict) -> tuple[str, str, list[dict]]:
        chunks: list[str] = []
        door.stream(body, chunks.append)
        frames = [json.loads(line[6:]) for line in "".join(chunks).splitlines()
                  if line.startswith("data: {")]
        text = "".join(f["choices"][0]["text"] for f in frames
                       if f["choices"][0].get("text"))
        finish = next(f["choices"][0]["finish_reason"] for f in frames
                      if f["choices"][0].get("finish_reason"))
        return text, finish, frames

    def test_stream_deltas_are_bounded_by_max_tokens(self):
        """Regression: a batch larger than the remaining cap must not leak
        past it over SSE (ABC over SSE vs AB buffered, max_tokens=2)."""
        door = local_door()
        text, finish, _ = self._stream_text(door, {
            "model": "specfabric", "prompt": "hi",
            "max_tokens": 2, "stream": True,
        })
        expected = expected_greedy(fake_tokenize("", "hi"), 2)
        self.assertEqual(text.replace(" ", ""), "".join(f"t{t}" for t in expected))
        resp, _ = door.complete({"model": "specfabric", "prompt": "hi", "max_tokens": 2})
        self.assertEqual(text.replace(" ", ""),
                         resp["choices"][0]["text"].replace(" ", ""))
        self.assertEqual(finish, "length")

    def test_stream_deltas_are_bounded_by_stop_strings(self):
        """Regression: stop must cut the emitted delta too, across batch
        boundaries (stop 'B' gave ABC over SSE vs A buffered)."""
        expected = expected_greedy(fake_tokenize("", "hi"), 8)
        door = local_door()
        stop = f"t{expected[1]}"
        text, finish, _ = self._stream_text(door, {
            "model": "specfabric", "prompt": "hi", "max_tokens": 8,
            "stop": [stop], "stream": True,
        })
        resp, _ = door.complete({
            "model": "specfabric", "prompt": "hi", "max_tokens": 8,
            "stop": [stop],
        })
        self.assertEqual(text, resp["choices"][0]["text"])
        self.assertNotIn(stop, text)
        self.assertEqual(finish, "stop")

    def test_stream_emits_before_generation_ends(self):
        """Regression: deltas reach the sink while the session runs, not
        after the backend completes."""
        door = local_door()
        events: list[str] = []
        run_spec = door.run_spec

        def wrapped(legs, prompt_ids, max_tokens, on_emit=None, margins_out=None):
            def emitting(ids):
                events.append("emit")
                if on_emit is not None:
                    return on_emit(ids)
            out = run_spec(legs, prompt_ids, max_tokens, emitting, margins_out=margins_out)
            events.append("done")
            return out

        door.run_spec = wrapped  # type: ignore[method-assign]
        door.stream({"model": "specfabric", "prompt": "hi",
                     "max_tokens": 6, "stream": True},
                    lambda s: events.append("send"))
        self.assertEqual(events[-1], "send")  # [DONE] is a send too
        # a frame reached the sink before the session returned
        self.assertLess(events.index("send"), events.index("done"))

    def test_stream_final_frame_and_usage(self):
        """finish_reason comes from the run and include_usage emits the
        usage chunk (hardcoded 'stop', missing usage)."""
        door = local_door()
        frames: list[str] = []
        door.stream({
            "model": "specfabric", "prompt": "hi", "max_tokens": 4,
            "stream": True, "stream_options": {"include_usage": True},
        }, frames.append)
        parsed = [json.loads(line[6:]) for line in "".join(frames).splitlines()
                  if line.startswith("data: {")]
        finish_frames = [f for f in parsed
                         if f["choices"] and f["choices"][0].get("finish_reason")]
        self.assertEqual(finish_frames[-1]["choices"][0]["finish_reason"], "length")
        usage_frames = [f for f in parsed if f["choices"] == []]
        self.assertEqual(len(usage_frames), 1)
        self.assertEqual(usage_frames[0]["usage"]["completion_tokens"], 4)

    def test_split_stop_prefix_never_leaks(self):
        """Regression: stop 'END' split across batches must not leak
        its prefix — buffered and streamed both answer 'hello '."""
        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, engine_tokenize=fake_tokenize,
                engine_detokenize=lambda _u, ids: "".join(chr(t) for t in ids)),
        )

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            if on_emit is not None:
                on_emit([ord(c) for c in "hello E"])
                on_emit([ord(c) for c in "NDignored"])
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        body = {"model": "specfabric", "prompt": "hi", "max_tokens": 20,
                "stop": ["END"]}
        resp, _ = door.complete(body)
        self.assertEqual(resp["choices"][0]["text"], "hello ")
        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
        text, finish, _ = self._stream_text(door, {**body, "stream": True})
        self.assertEqual(text, "hello ")
        self.assertEqual(finish, "stop")

    def test_unfinished_stop_prefix_flushes_at_session_end(self):
        """A trailing partial stop match that never completes is withheld
        mid-stream but flushed when the session ends."""
        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, engine_tokenize=fake_tokenize,
                engine_detokenize=lambda _u, ids: "".join(chr(t) for t in ids)),
        )

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            if on_emit is not None:
                on_emit([ord(c) for c in "hello E"])
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        body = {"model": "specfabric", "prompt": "hi", "max_tokens": 20,
                "stop": ["END"]}
        resp, _ = door.complete(body)
        self.assertEqual(resp["choices"][0]["text"], "hello E")
        text, _, _ = self._stream_text(door, {**body, "stream": True})
        self.assertEqual(text, "hello E")

    def test_eos_flushes_a_withheld_stop_prefix(self):
        """Regression: an eos ending output must not drop a withheld
        partial-stop suffix — 'hello E' survives, not 'hello '."""
        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, eos_token=999, engine_tokenize=fake_tokenize,
                engine_detokenize=lambda _u, ids: "".join(
                    "" if t == 999 else chr(t) for t in ids)),
        )

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            if on_emit is not None:
                on_emit([ord(c) for c in "hello E"])
                on_emit([999])  # invisible eos ends the run
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        body = {"model": "specfabric", "prompt": "hi", "max_tokens": 20,
                "stop": ["END"]}
        resp, _ = door.complete(body)
        self.assertEqual(resp["choices"][0]["text"], "hello E")
        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
        text, finish, _ = self._stream_text(door, {**body, "stream": True})
        self.assertEqual(text, "hello E")
        self.assertEqual(finish, "stop")

    def test_eos_and_stop_strings(self):
        prompt = fake_tokenize("", "hi")
        expected = expected_greedy(prompt, 8)
        door = local_door(eos_token=expected[2])
        resp, _ = door.complete({"model": "specfabric", "prompt": "hi", "max_tokens": 8})
        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
        self.assertEqual(resp["usage"]["completion_tokens"], 3)

        door = local_door()
        resp, _ = door.complete({
            "model": "specfabric", "prompt": "hi", "max_tokens": 8,
            "stop": [f"t{expected[4]}"],
        })
        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")

    def test_detok_calls_stay_bounded(self):
        """Regression: detokenize ran on the whole emitted list per batch —
        O(T^2) per request and a full-history round-trip each time. The
        incremental path must bound every call to GUARD + batch while the
        text stays byte-identical to the full-detok oracle."""
        calls = []

        def recording_detok(_u, ids):
            ids = list(ids)
            calls.append(len(ids))
            return "".join(chr(t) for t in ids)

        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, engine_tokenize=fake_tokenize,
                engine_detokenize=recording_detok),
        )
        batch = [ord(c) for c in "abcd"]
        n_batches = 12
        it = iter(range(n_batches))

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            for _ in it:
                if on_emit is not None:
                    on_emit(batch)
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        resp, _ = door.complete({"model": "specfabric", "prompt": "x",
                                 "max_tokens": 100})
        oracle = "".join(chr(t) for t in batch * n_batches)
        self.assertEqual(resp["choices"][0]["text"], oracle)
        # every call after warmup is bounded by GUARD + one batch; a
        # full-list detok at batch 12 would carry 48 tokens
        self.assertTrue(calls)
        self.assertLessEqual(max(calls), 8 + len(batch))

    def test_detok_merge_boundary_is_exact(self):
        """A multi-token UTF-8 sequence split across batches: the windowed
        decode must splice the merge, not emit a replacement char."""
        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, engine_tokenize=fake_tokenize,
                engine_detokenize=lambda _u, ids: bytes(ids).decode(
                    "utf-8", errors="replace")),
        )
        batches_seq = [[ord(c) for c in "abcdefghij"], [0xC3], [0xA9],
                       [ord(c) for c in "tail!"]]
        it = iter(batches_seq)

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            for b in it:
                if on_emit is not None:
                    on_emit(b)
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        resp, _ = door.complete({"model": "specfabric", "prompt": "x",
                                 "max_tokens": 100})
        self.assertEqual(resp["choices"][0]["text"],
                         "abcdefghij" + "é" + "tail!")

    def test_detok_unclean_boundary_falls_back_exact(self):
        """When the overlap window decodes differently than the stored text
        (the window starts mid-merge), the probe must refuse the splice and
        fall back to a full decode — still byte-identical to the oracle."""
        calls = []

        def recording_detok(_u, ids):
            ids = list(ids)
            calls.append(list(ids))
            return bytes(ids).decode("utf-8", errors="replace")

        door = FrontDoor(
            FrontDoorConfig(
                spec=LEGS, engine_tokenize=fake_tokenize,
                engine_detokenize=recording_detok),
        )
        # [0xC3, 0xA9] merges to 'é'; padding pushes the pair's second byte
        # outside any GUARD window, so the next batch's probe decodes
        # [0xA9, ...] = '\ufffd...' which mismatches the stored 'é' tail and
        # forces the fallback full decode
        seq = [[0xC3], [0xA9]] + [[ord(c)] for c in "12345678"] + [[ord("!")]]
        it = iter(seq)

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            for b in it:
                if on_emit is not None:
                    on_emit(b)
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        resp, _ = door.complete({"model": "specfabric", "prompt": "x",
                                 "max_tokens": 100})
        self.assertEqual(resp["choices"][0]["text"],
                         "é" + "12345678" + "!")
        # the boundary mismatch forced one full-list fallback (all 10
        # tokens), which resynced the window so later batches bound again
        self.assertIn(10, [len(c) for c in calls])
        self.assertLessEqual(len(calls[-1]), 9)

    def test_unsupported_fields_refused(self):
        door = local_door()
        for body in ({"model": "specfabric", "prompt": "x", "n": 2},
                     {"model": "specfabric", "prompt": "x", "top_logprobs": 5},
                     {"model": "specfabric", "prompt": "x", "logprobs": "yes"},
                     {"model": "specfabric", "prompt": "x", "max_tokens": 0},
                     {"model": "specfabric", "prompt": "x", "max_tokens": True}):
            with self.assertRaises((DoorError,)):
                door.complete(body)


class TestRouterIntegration(unittest.TestCase):
    def test_non_spec_model_proxies_to_router(self):
        with RouterFixture() as router:
            door = local_door(router=router.url)
            resp, label = door.complete(
                {"model": "single:main", "prompt": "abc", "max_tokens": 4})
            self.assertEqual(label, "single:main")
            self.assertEqual(resp["choices"][0]["text"], "router text")
            self.assertEqual(resp["choices"][0]["finish_reason"], "length")
            self.assertEqual(resp["composer"]["mode"], "single:main")
            # the router's OpenAI usage must flow through, not zero out
            self.assertEqual(resp["usage"]["completion_tokens"], 2)
            self.assertEqual(resp["usage"]["prompt_tokens"], 3)

    def test_proxy_forwards_sampling_params_to_router(self):
        FakeRouter.bodies.clear()
        try:
            with RouterFixture() as router:
                door = local_door(router=router.url)
                door.complete({"model": "single:main", "prompt": "abc", "max_tokens": 4,
                               "temperature": 0, "top_p": 1, "stop": ["\n\n"],
                               "seed": 7, "logit_bias": {"1": -1}})
            sent = FakeRouter.bodies[-1]
            self.assertEqual(sent["temperature"], 0)
            self.assertEqual(sent["top_p"], 1)
            self.assertEqual(sent["stop"], ["\n\n"])
            self.assertEqual(sent["seed"], 7)
            self.assertNotIn("logit_bias", sent)
        finally:
            FakeRouter.bodies.clear()

    def test_native_llama_reply_shape_still_maps(self):
        FakeRouter.reply_shape = "native"
        try:
            with RouterFixture() as router:
                door = local_door(router=router.url)
                resp, _ = door.complete(
                    {"model": "single:main", "prompt": "abc", "max_tokens": 4})
                self.assertEqual(resp["choices"][0]["text"], "router text")
                self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
                self.assertEqual(resp["usage"]["completion_tokens"], 2)
        finally:
            FakeRouter.reply_shape = "openai"

    def test_auto_decides_via_router_then_executes_spec(self):
        FakeRouter.decide_mode = "specfabric:d->t via lan"
        try:
            with RouterFixture() as router:
                door = local_door(router=router.url)
                resp, label = door.complete(
                    {"model": "auto", "prompt": "hi", "max_tokens": 6})
                self.assertEqual(label, "specfabric:d->t via lan")
                prompt = fake_tokenize("", "hi")
                self.assertEqual(
                    resp["choices"][0]["text"],
                    fake_detokenize("", expected_greedy(prompt, 6)),
                )
        finally:
            FakeRouter.decide_mode = "single:main"

    def test_auto_non_spec_decision_proxies(self):
        with RouterFixture() as router:
            door = local_door(router=router.url)
            resp, label = door.complete({"model": "composer", "prompt": "x", "max_tokens": 2})
            self.assertEqual(label, "single:main")
            self.assertEqual(resp["choices"][0]["text"], "router text")

    def test_spec_without_router_needs_pinned_legs(self):
        config = FrontDoorConfig(
            spec=None, engine_tokenize=fake_tokenize, engine_detokenize=fake_detokenize)
        door = FrontDoor(config)
        with self.assertRaises(DoorError) as ctx:
            door.complete({"model": "specfabric", "prompt": "x", "max_tokens": 2})
        self.assertEqual(ctx.exception.status, 503)

    def test_unrouted_label_needs_router(self):
        door = local_door()
        with self.assertRaises(DoorError) as ctx:
            door.complete({"model": "single:main", "prompt": "x", "max_tokens": 2})
        self.assertEqual(ctx.exception.status, 503)


class TestHttpSurface(unittest.TestCase):
    def setUp(self):
        self.door = local_door()
        self.server = make_server(self.door, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_health_and_models(self):
        with urllib.request.urlopen(self.url + "/health") as resp:
            self.assertEqual(json.load(resp)["status"], "ok")
        with urllib.request.urlopen(self.url + "/v1/models") as resp:
            models = json.load(resp)["data"]
        self.assertTrue(any(m["id"] == "specfabric" for m in models))

    def test_invalid_stream_options(self):
        status, _ = self._post("/v1/completions", {"prompt": "hi", "stream_options": 1})
        self.assertEqual(status, 400)

    def test_completions_over_http(self):
        status, resp = self._post("/v1/completions", {
            "model": "specfabric", "prompt": "hi", "max_tokens": 4})
        self.assertEqual(status, 200)
        self.assertEqual(resp["object"], "text_completion")

    def test_chat_over_http(self):
        status, resp = self._post("/v1/chat/completions", {
            "model": "specfabric", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(resp["object"], "chat.completion")

    def test_stream_over_http(self):
        req = urllib.request.Request(
            self.url + "/v1/completions",
            data=json.dumps({"model": "specfabric", "prompt": "hi",
                             "max_tokens": 3, "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
            payload = resp.read().decode()
        self.assertIn("data: [DONE]", payload)

    def test_error_shapes(self):
        status, body = self._post("/v1/completions", {"max_tokens": 4})
        self.assertEqual(status, 400)
        self.assertIn("error", body)
        status, body = self._post("/v1/nope", {})
        self.assertEqual(status, 404)
        status, body = self._post("/v1/completions", {
            "model": "specfabric", "prompt": "x", "max_tokens": -1})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()


class TestSpliceWire(unittest.TestCase):
    """The fields the composer splice front door consumes."""

    def test_spec_legs_override_runs_the_named_engines(self):
        door = local_door(
            spec=None,
            allowed_engines={"draft://x", "verify://y"},
        )
        resp, _ = door.complete({
            "model": "specfabric", "prompt": "hi", "max_tokens": 4,
            "spec_legs": {"draft_url": "draft://x", "verify_url": "verify://y"},
        })
        prompt = fake_tokenize("", "hi")
        self.assertEqual(
            resp["choices"][0]["text"],
            fake_detokenize("", expected_greedy(prompt, 4)),
        )

    def test_spec_legs_outside_the_configured_set_refused(self):
        """Regression: a request cannot point the door at
        engines it never configured."""
        door = local_door()  # only draft://local, verify://local allowed
        with self.assertRaises(DoorError) as ctx:
            door.complete({
                "model": "specfabric", "prompt": "hi", "max_tokens": 4,
                "spec_legs": {"draft_url": "draft://local",
                              "verify_url": "http://169.254.169.254/meta"},
            })
        self.assertEqual(ctx.exception.status, 403)
        # nothing configured at all -> no request-named legs either
        bare = local_door(spec=None)
        with self.assertRaises(DoorError) as ctx:
            bare.complete({
                "model": "specfabric", "prompt": "hi", "max_tokens": 4,
                "spec_legs": {"draft_url": "draft://x", "verify_url": "verify://y"},
            })
        self.assertEqual(ctx.exception.status, 403)

    def test_token_ids_are_returned_for_parity(self):
        door = local_door()
        resp, _ = door.complete({"model": "specfabric", "prompt": "hi", "max_tokens": 6})
        prompt = fake_tokenize("", "hi")
        self.assertEqual(resp["token_ids"], expected_greedy(prompt, 6))

    def test_logprobs_request_yields_committed_ids_only(self):
        door = local_door()
        resp, _ = door.complete(
            {"model": "specfabric", "prompt": "hi", "max_tokens": 6, "logprobs": 2})
        prompt = fake_tokenize("", "hi")
        content = resp["choices"][0]["logprobs"]["content"]
        self.assertEqual([c["id"] for c in content], expected_greedy(prompt, 6))
        self.assertNotIn("logprob", content[0])

    def test_logprobs_carries_per_position_top2(self):
        door = local_door()
        table = ((11, -0.2), (22, -1.8))

        def batches(_legs, _prompt_ids, _max_tokens, on_emit=None, margins_out=None):
            if margins_out is not None:
                margins_out.extend([table, table])
            if on_emit is not None:
                on_emit([11, 22])
            return []

        door.run_spec = batches  # type: ignore[method-assign]
        resp, _ = door.complete(
            {"model": "specfabric", "prompt": "hi", "max_tokens": 2, "logprobs": 2})
        content = resp["choices"][0]["logprobs"]["content"]
        self.assertEqual([c["id"] for c in content], [11, 22])
        self.assertEqual(content[0]["logprob"], -0.2)
        self.assertEqual(content[0]["top_logprobs"],
                         [{"id": 11, "logprob": -0.2}, {"id": 22, "logprob": -1.8}])


class TestVerifyEngineDispatch(unittest.TestCase):
    """Gap-2 wiring: verify_engine="mlx" builds the in-process batched
    verifier against the draft endpoint's vocab, and verify_url-as-model-path
    never sees an HTTP call."""

    def _door(self, legs: SpecLegs) -> FrontDoor:
        config = FrontDoorConfig(
            spec=legs, engine_tokenize=fake_tokenize, engine_detokenize=fake_detokenize)
        return FrontDoor(config)

    def test_mlx_verify_uses_its_own_tokenizer_vocab(self):
        """The mlx verifier's (vocab, fingerprint) come from its own model
        directory — deriving them from the draft endpoint made the
        tokenizer-match guard vacuous."""
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text(json.dumps({"vocab_size": 151936}))
            Path(d, "tokenizer.json").write_bytes(b'{"tokenizer": "x"}')
            want_fp = int.from_bytes(
                hashlib.sha256(b'{"tokenizer": "x"}').digest()[:8], "little")
            legs = SpecLegs("http://draft:8144", d, verify_engine="mlx")
            door = self._door(legs)
            seen = {}
            class FakeMlx:
                def __init__(self, path, vocab, fp):
                    seen.update(path=path, vocab=vocab, fp=fp)
            with mock.patch.object(fd_mod, "_derive_vocab") as dv, \
                 mock.patch.object(fd_mod, "MlxVerifyGreedy", FakeMlx):
                engine = door._default_verify(legs)
            self.assertIsInstance(engine, FakeMlx)
            dv.assert_not_called()
            self.assertEqual(seen, {"path": d, "vocab": 151936, "fp": want_fp})

    def test_mlx_draft_declares_verify_tokenizer_vocab(self):
        """The draft declares the verifier-derived fingerprint too (the
        mlx_lan scheme) so the SF1 handshake has a real value to compare."""
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text(json.dumps({"vocab_size": 32000}))
            Path(d, "vocab.json").write_bytes(b"{}")
            want_fp = int.from_bytes(
                hashlib.sha256(b"{}").digest()[:8], "little")
            legs = SpecLegs("http://draft:8144", d, verify_engine="mlx")
            door = self._door(legs)
            with mock.patch.object(fd_mod, "_derive_vocab") as dv, \
                 mock.patch.object(fd_mod, "LlamaCppDraft") as fake_draft:
                door._default_draft(legs)
            dv.assert_not_called()
            fake_draft.assert_called_once_with(
                "http://draft:8144", 32000, want_fp, depth=4, cover=mock.ANY)

    def test_default_verify_stays_http(self):
        legs = SpecLegs("http://draft:8144", "http://verify:8145")
        door = self._door(legs)
        with mock.patch.object(fd_mod, "_derive_vocab", return_value=(32000, 99)) as dv, \
             mock.patch.object(fd_mod, "LlamaCppVerifyGreedy") as fake:
            door._default_verify(legs)
        dv.assert_called_once_with("http://verify:8145")
        fake.assert_called_once_with("http://verify:8145", 32000, 99, eos_token=None)

    def test_tok_url_routes_engine_calls_to_draft(self):
        legs = SpecLegs("http://draft:8144", "/models/target-4bit", verify_engine="mlx")
        self.assertEqual(legs.tok_url, "http://draft:8144")
        self.assertEqual(LEGS.tok_url, LEGS.verify_url)

    def test_config_loader_carries_verify_engine(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"spec": {"draft_url": "http://d:1", "verify_url": "/m",
                                "verify_engine": "mlx"}}, f)
        cfg = load_config(f.name)
        self.assertEqual(cfg.spec.verify_engine, "mlx")
        self.assertEqual(cfg.spec.tok_url, "http://d:1")

    def test_mlx_model_loads_once_per_path_not_per_request(self):
        """run_spec builds a verifier per request; the expensive model load
        must be cached per model path while every instance keeps its own
        prompt cache and fed-ledger (per-session state)."""
        fake_load = mock.Mock(return_value=("MODEL", "TOK"))
        fake_cache = mock.Mock(side_effect=lambda model: ["CACHE", model])
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.load = fake_load
        models_mod = types.ModuleType("mlx_lm.models")
        cache_mod = types.ModuleType("mlx_lm.models.cache")
        cache_mod.make_prompt_cache = fake_cache
        models_mod.cache = cache_mod
        adapters._MLX_MODELS.clear()
        try:
            with mock.patch.dict(sys.modules, {
                "mlx_lm": mlx_lm, "mlx_lm.models": models_mod,
                "mlx_lm.models.cache": cache_mod,
            }):
                a = adapters.MlxVerifyGreedy("/models/target-4bit", 32000, 7)
                b = adapters.MlxVerifyGreedy("/models/target-4bit", 32000, 7)
            fake_load.assert_called_once_with("/models/target-4bit")
            self.assertIs(a._model, b._model)
            self.assertIsNot(a._cache, b._cache)
            self.assertEqual(a.vocab.vocab_size, 32000)
        finally:
            adapters._MLX_MODELS.clear()

    def test_request_rejects_unknown_verify_engine(self):
        door = self._door(SpecLegs("http://d:1", "http://v:2"))
        body = {"model": "specfabric", "prompt": "x",
                "spec_legs": {"draft_url": "http://d:1",
                              "verify_url": "http://v:2",
                              "verify_engine": "bogus"}}
        with self.assertRaises(DoorError) as ctx:
            door.validate(body)
        self.assertEqual(ctx.exception.status, 400)

    def test_request_accepts_known_verify_engines(self):
        door = self._door(SpecLegs("http://d:1", "http://v:2"))
        for engine in ("", "mlx", "llamacpp"):
            door.validate({"model": "specfabric", "prompt": "x",
                           "spec_legs": {"draft_url": "http://d:1",
                                         "verify_url": "http://v:2",
                                         "verify_engine": engine}})

    def test_config_loader_rejects_unknown_verify_engine(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"spec": {"draft_url": "http://d:1", "verify_url": "/m",
                                "verify_engine": "vllm"}}, f)
        with self.assertRaises(ValueError):
            load_config(f.name)
    def test_llamacpp_verify_uses_draft_vocab_and_gguf_path(self):
        legs = SpecLegs("http://draft:8144", "/models/target-Q4_K_M.gguf",
                        verify_engine="llamacpp")
        door = self._door(legs)
        seen = {}
        class FakeLcp:
            def __init__(self, path, vocab, fp):
                seen.update(path=path, vocab=vocab, fp=fp)
        with mock.patch.object(fd_mod, "_derive_vocab", return_value=(32000, 99)) as dv, \
             mock.patch.object(fd_mod, "LlamaCppPyVerifyGreedy", FakeLcp):
            engine = door._default_verify(legs)
        self.assertIsInstance(engine, FakeLcp)
        dv.assert_called_once_with("http://draft:8144")
        self.assertEqual(seen, {"path": "/models/target-Q4_K_M.gguf",
                                "vocab": 32000, "fp": 99})
        self.assertEqual(legs.tok_url, "http://draft:8144")

    def test_engines_for_reuses_engines_across_requests(self):
        legs = SpecLegs("http://draft:8144", "http://verify:8145")
        door = self._door(legs)
        draft_calls = []
        verify_calls = []
        door._draft_factory = lambda l: draft_calls.append(l) or object()
        door._verify_factory = lambda l: verify_calls.append(l) or object()
        v1, d1 = door._engines_for(legs)
        v2, d2 = door._engines_for(legs)
        self.assertIs(v1, v2)
        self.assertIs(d1, d2)
        self.assertEqual(len(verify_calls), 1)
        self.assertEqual(len(draft_calls), 1)


class TestVerifyEngineHints(unittest.TestCase):
    """Door-side mechanism hints: requests name engine identity (URL), the
    door config decides whether verify runs over HTTP or in-process."""

    def test_leg_hint_swaps_http_verify_for_in_process(self):
        door = local_door(
            verify_engine_hints={"verify://local": ("llamacpp", "/models/t.gguf")})
        legs = door._leg_hint(SpecLegs("draft://local", "verify://local"))
        self.assertEqual(legs.verify_engine, "llamacpp")
        self.assertEqual(legs.verify_url, "/models/t.gguf")
        self.assertEqual(legs.draft_url, "draft://local")
        # in-process verify tokenizes via the draft leg
        self.assertEqual(legs.tok_url, "draft://local")

    def test_leg_hint_leaves_unhinted_and_explicit_legs_alone(self):
        door = local_door(
            verify_engine_hints={"verify://local": ("llamacpp", "/models/t.gguf")})
        legs = door._leg_hint(SpecLegs("draft://local", "http://other:1"))
        self.assertEqual(legs.verify_engine, "")
        named = SpecLegs("draft://local", "verify://local", verify_engine="mlx")
        self.assertIs(door._leg_hint(named), named)

    def test_resolve_applies_the_hint_to_request_named_legs(self):
        door = local_door(
            verify_engine_hints={"verify://local": ("llamacpp", "/models/t.gguf")})
        seen = []
        door._verify_factory = (
            lambda legs: seen.append(legs) or LocalReferenceVerify(greedy=True))
        door.complete({
            "model": "specfabric", "prompt": "hi", "max_tokens": 4,
            "spec_legs": {"draft_url": "draft://local",
                          "verify_url": "verify://local"},
        })
        self.assertEqual(
            [(l.verify_url, l.verify_engine) for l in seen],
            [("/models/t.gguf", "llamacpp")],
        )

    def test_load_config_engine_objects(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"engines": [
                "http://d:1",
                {"url": "http://v:2/", "verify_engine": "llamacpp",
                 "model_path": "/models/t.gguf"},
            ]}, f)
            f.flush()
            cfg = load_config(f.name)
        self.assertEqual(cfg.allowed_engines, frozenset({"http://d:1", "http://v:2"}))
        self.assertEqual(
            cfg.verify_engine_hints,
            {"http://v:2": ("llamacpp", "/models/t.gguf")})
