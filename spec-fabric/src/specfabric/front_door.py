"""OpenAI-compatible front door (spec-fabric M3).

One drop-in HTTP port that serves the whole composed fabric:

- ``model: "specfabric"`` (or a ``specfabric:`` mode label) runs the
  asymmetric speculative session itself: tokenize on the target engine,
  then the real SF1 wire — a per-request VerifyServer on a unix socket
  with a DraftClient caller — so exactly-once dedup and the committed-q
  losslessness path are the same code the drivers and tests exercise.
- Every other model label is proxied to the ``hc-composer route``
  service, which plans and executes ``single`` and ``xkv`` (prefill ->
  KV handoff -> decode) modes.
- ``model: "auto"``/``"composer"`` asks the router for a *decision only*
  (``decide_only: true``); a chosen ``specfabric:`` label runs locally
  with the endpoints the decision names, anything else is proxied back
  to the router for execution.

Lane boundary: stdlib only. The composer is consulted over its HTTP
route API; xkv transfers happen inside the routed xkv execution — no
hccomposer or xkv imports.

Endpoints:
  GET  /health                -> {"status": "ok"}
  GET  /v1/models             -> router's model list + "specfabric"
  POST /v1/completions        -> OpenAI text completion (stream optional)
  POST /v1/chat/completions   -> OpenAI chat completion (stream optional)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .http_limits import LimitedHandler, LimitedServer
from typing import Any

from .adapters import (
    DraftEngine,
    LlamaCppDraft,
    LlamaCppPyVerifyGreedy,
    LlamaCppVerifyGreedy,
    MlxVerifyGreedy,
    SockDraftProxy,
    mlx_model_vocab,
    VerifyEngine,
    llama_apply_template,
    llama_detokenize,
    llama_tokenize,
    llama_vocab,
)
from .protocol import ProtocolError
from .verify_server import DraftClient, VerifyServer

AUTO_MODELS = frozenset({"auto", "composer"})

_SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "stop",
    "presence_penalty", "frequency_penalty", "repeat_penalty",
)

# Dispatch values a request or config may name for a leg: "" routes the
# endpoint's own HTTP wire, "mlx" and "llamacpp" build in-process batched verifiers.
# Anything else silently fell back to HTTP — which hid typos and let a
# request smuggle in behavior the door never configured.
KNOWN_VERIFY_ENGINES = frozenset({"", "mlx", "llamacpp"})


class DoorError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _post_json(url: str, body: Mapping[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as error:
        try:
            detail = json.loads(error.read())
        except ValueError:
            detail = {"error": {"message": str(error)}}
        raise DoorError(error.code, json.dumps(detail)) from None
    except OSError as error:
        raise DoorError(502, f"{url}: {error}") from None


def _derive_vocab(base_url: str) -> tuple[int, int]:
    try:
        return llama_vocab(base_url)
    except ProtocolError as error:
        raise DoorError(502, str(error)) from None
    except OSError as error:
        raise DoorError(502, f"{base_url}/props: {error}") from None


def _get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as error:
        raise DoorError(error.code, f"{url}: HTTP {error.code}") from None
    except OSError as error:
        raise DoorError(502, f"{url}: {error}") from None


class _Detok:
    """Incremental detokenize over a stateless endpoint.

    A full-list detokenize per SF1 batch is O(T^2) over a request and
    reships the whole history every round-trip. Keep the last full text and
    re-probe only a bounded overlap: decode the last GUARD emitted tokens,
    and when that decode is a suffix of the stored text the window boundary
    is merge-clean, so decode window + new tokens and splice. When it is
    not — a multi-token sequence merged across the boundary — double the
    overlap and retry; at the head of the list the window is the full
    decode, so the result is always exact. An empty window decode is never
    trusted: a zero-width run could hide a merge, so it just grows.
    """

    _GUARD = 8

    def __init__(
        self,
        detokenize: Callable[[str, Sequence[int]], str],
        url: str,
    ) -> None:
        self._detok = detokenize
        self._url = url
        self._n = 0
        self._text = ""

    def full(self, tokens: Sequence[int]) -> str:
        """detokenize(tokens), computed incrementally; tokens is append-only."""
        n = len(tokens)
        if n == self._n:
            return self._text
        if n < self._n:
            self._n = 0
            self._text = ""
        overlap = min(self._GUARD, self._n)
        while True:
            if overlap >= self._n:
                self._text = self._detok(self._url, list(tokens))
                break
            k = self._n - overlap
            head = self._detok(self._url, tokens[k : self._n])
            if head and self._text.endswith(head):
                tail = self._detok(self._url, tokens[k:])
                self._text = self._text[: len(self._text) - len(head)] + tail
                break
            overlap *= 2
        self._n = n
        return self._text


@dataclass(frozen=True)
class SpecLegs:
    """The two engines a specfabric route runs: who drafts, who verifies."""

    draft_url: str
    verify_url: str
    draft_engine: str = ""
    verify_engine: str = ""

    @property
    def tok_url(self) -> str:
        """HTTP engine that tokenizes/templates for these legs.

        An in-process verify engine (verify_engine="mlx"|"llamacpp") keeps
        a local model path in verify_url, so the draft endpoint serves as
        the wire surface for tokenize, template and detokenize."""
        return self.draft_url if self.verify_engine in ("mlx", "llamacpp") else self.verify_url


@dataclass(frozen=True)
class FrontDoorConfig:
    router: str | None = None          # hc-composer route base URL
    mode: str = "greedy"               # SF1 verify mode
    depth: int = 4                     # draft depth per step
    seed: int = 1234                   # verifier RNG stream (sampled mode)
    cover: float = 0.9                 # committed top-k mass (sampled drafts)
    draft_proxy: str | None = None     # "host:port" of a spec-fabric draft proxy (SF1 socket)
    spec: SpecLegs | None = None       # static legs, used when the router does not name a specfabric mode
    eos_token: int | None = None       # stop condition for the spec loop
    # Engine base URLs this door may send request data to. Pinned spec legs
    # are always allowed; requests that name `spec_legs` must stay inside
    # this set — a request can never point the door at a foreign host.
    allowed_engines: frozenset[str] = frozenset()
    # url -> (verify_engine kind, model path): an engine whose verify leg
    # this door runs in-process rather than over HTTP. Requests still name
    # the engine's URL; the door owns the mechanism.
    verify_engine_hints: dict[str, tuple[str, str]] = field(default_factory=dict)
    engine_tokenize: Callable[[str, str], list[int]] = field(
        default=llama_tokenize, repr=False, compare=False
    )
    engine_detokenize: Callable[[str, Sequence[int]], str] = field(
        default=llama_detokenize, repr=False, compare=False
    )
    apply_template: Callable[[str, Sequence[Mapping[str, Any]]], str] = field(
        default=llama_apply_template, repr=False, compare=False
    )


class FrontDoor:
    def __init__(
        self,
        config: FrontDoorConfig,
        draft_factory: Callable[[SpecLegs], DraftEngine] | None = None,
        verify_factory: Callable[[SpecLegs], VerifyEngine] | None = None,
    ) -> None:
        self._cfg = config
        self._draft_factory = draft_factory or self._default_draft
        self._verify_factory = verify_factory or self._default_verify
        self._engines: dict[SpecLegs, tuple[VerifyEngine, DraftEngine]] = {}
        self._allowed = frozenset(config.allowed_engines) | (
            frozenset({config.spec.draft_url, config.spec.verify_url})
            if config.spec is not None else frozenset()
        )

    def _leg_hint(self, legs: SpecLegs) -> SpecLegs:
        hint = self._cfg.verify_engine_hints.get(legs.verify_url.rstrip("/"))
        if hint is None or legs.verify_engine:
            return legs
        engine, model_path = hint
        return SpecLegs(legs.draft_url, model_path, legs.draft_engine, engine)

    # ---- engine factories -------------------------------------------------

    def _default_draft(self, legs: SpecLegs) -> DraftEngine:
        # With an in-process mlx verifier both sides declare the fingerprint
        # of the verifier's own tokenizer (same scheme as the mlx_lan
        # driver) — deriving it from the draft endpoint made the handshake's
        # tokenizer-match check vacuous.
        vocab, fp = (mlx_model_vocab(legs.verify_url)
                     if legs.verify_engine == "mlx"
                     else _derive_vocab(legs.draft_url))
        if self._cfg.draft_proxy:
            host, port = self._cfg.draft_proxy.rsplit(":", 1)
            return SockDraftProxy(host, int(port), vocab, fp, depth=self._cfg.depth)
        return LlamaCppDraft(
            legs.draft_url, vocab, fp, depth=self._cfg.depth, cover=self._cfg.cover
        )

    def _default_verify(self, legs: SpecLegs) -> VerifyEngine:
        if legs.verify_engine == "mlx":
            vocab, fp = mlx_model_vocab(legs.verify_url)
            return MlxVerifyGreedy(legs.verify_url, vocab, fp)
        if legs.verify_engine == "llamacpp":
            vocab, fp = _derive_vocab(legs.draft_url)
            return LlamaCppPyVerifyGreedy(legs.verify_url, vocab, fp)
        vocab, fp = _derive_vocab(legs.verify_url)
        return LlamaCppVerifyGreedy(legs.verify_url, vocab, fp, eos_token=self._cfg.eos_token)

    def _engines_for(self, legs: SpecLegs) -> tuple[VerifyEngine, DraftEngine]:
        """One engine pair per legs: in-process verifiers keep their model
        loaded and their KV warm across requests."""
        if legs not in self._engines:
            self._engines[legs] = (self._verify_factory(legs), self._draft_factory(legs))
        return self._engines[legs]

    # ---- routing ----------------------------------------------------------

    def _decide(self, prompt: str, max_tokens: int, model: str) -> dict[str, Any]:
        """decide_only query to the composer router."""
        if self._cfg.router is None:
            raise DoorError(503, "no composer router configured and no spec legs pinned")
        return _post_json(
            f"{self._cfg.router}/v1/completions",
            {"prompt": prompt, "max_tokens": max_tokens, "model": model, "decide_only": True},
            timeout=30.0,
        )

    def _resolve(
        self, prompt: str, max_tokens: int, model: str, legs: SpecLegs | None = None
    ) -> tuple[str, SpecLegs | None]:
        """Returns (mode_label, spec legs) — legs is None when the caller should proxy."""
        if model in AUTO_MODELS:
            decision = self._decide(prompt, max_tokens, "composer")
            label = decision["mode"]
            if label.startswith("specfabric:"):
                spec = decision["specfabric"]
                return label, self._leg_hint(
                    SpecLegs(spec["draft"]["url"], spec["target"]["url"]))
            return label, None
        if model == "specfabric" or model.startswith("specfabric:"):
            if legs is not None:
                return model, self._leg_hint(legs)
            if self._cfg.spec is not None:
                return model, self._leg_hint(self._cfg.spec)
            decision = self._decide(prompt, max_tokens, model if model != "specfabric" else "composer")
            if "specfabric" in decision:
                spec = decision["specfabric"]
                return decision["mode"], self._leg_hint(
                    SpecLegs(spec["draft"]["url"], spec["target"]["url"]))
            raise DoorError(503, "the router did not resolve a specfabric route; pin spec legs in the front-door config")
        return model, None  # type: ignore[return-value]

    # ---- spec-fabric execution --------------------------------------------

    def run_spec(
        self,
        legs: SpecLegs,
        prompt_ids: Sequence[int],
        max_tokens: int,
        on_emit: Callable[[list[int]], bool | None] | None = None,
        margins_out: list[tuple[tuple[int, float], ...] | None] | None = None,
    ) -> list[int]:
        """One SF1 speculative session over a real unix-socket wire.
        `on_emit` returning False ends the session early. When
        `margins_out` is given it gains, per emitted token, the verdict's
        position top-k table (or None when the engine sends none) — the
        near-tie diagnostics the logprobs surface reports."""
        verify, draft = self._engines_for(legs)
        emitted: list[int] = []

        async def session() -> None:
            server = await VerifyServer(
                verify, mode=self._cfg.mode, seed=self._cfg.seed
            ).start_unix(sock_path)
            try:
                client = DraftClient(draft)
                # A step always emits >= 1 token (the verifier's bonus), so
                # max_tokens steps is a hard bound; the emit callback ends the
                # session the moment the request is satisfied.
                steps = max_tokens

                def emit(_step_no, _step, _verdict, toks) -> bool:
                    emitted.extend(int(t) for t in toks)
                    if margins_out is not None:
                        tables = _verdict.position_topk or ()
                        margins_out.extend(tables[i] if i < len(tables) else None
                                           for i in range(len(toks)))
                    if on_emit is not None and on_emit(list(toks)) is False:
                        return False
                    if self._cfg.eos_token is not None and self._cfg.eos_token in toks:
                        return False
                    return len(emitted) < max_tokens

                await client.run(
                    f"unix:{sock_path}", list(prompt_ids), steps=steps,
                    depth=self._cfg.depth, on_emit=emit,
                )
            finally:
                server.close()
                await server.wait_closed()

        with tempfile.TemporaryDirectory(prefix="sf1-") as private:
            sock_path = os.path.join(private, "engine.sock")
            asyncio.run(session())
        return emitted

    # ---- OpenAI surface ---------------------------------------------------

    def _prompt_from(self, body: Mapping[str, Any], verify_url: str | None) -> str:
        if "prompt" in body and isinstance(body["prompt"], str):
            return body["prompt"]
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise DoorError(400, "request needs a 'prompt' string or a non-empty 'messages' list")
        if verify_url is not None:
            try:
                return self._cfg.apply_template(verify_url, messages)
            except (DoorError, ProtocolError, OSError):
                pass  # engines without /apply-template: fall through to the plain join
        parts = []
        for m in messages:
            role = m.get("role", "user")
            parts.append(f"{role}: {m.get('content', '')}")
        return "\n".join(parts) + "\nassistant:"

    def complete(
        self, body: Mapping[str, Any], emit: Callable[[str], None] | None = None
    ) -> tuple[dict[str, Any], str]:
        """Non-streaming request. Returns (openai_response, mode_label).
        `emit`, when given, receives each bounded text delta as it is produced."""
        text, label, finish, usage, meta, token_ids, margins = self._run(body, emit=emit)
        if self._is_chat(body):
            resp = {
                "id": f"chatcmpl-{int(time.time() * 1000):x}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "auto"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }],
                "usage": usage,
            }
        else:
            resp = {
                "id": f"cmpl-{int(time.time() * 1000):x}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": body.get("model", "auto"),
                "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                "usage": usage,
            }
        if meta:
            resp["composer"] = meta
        if token_ids is not None:
            resp["token_ids"] = token_ids
            if body.get("logprobs"):
                # the fabric commits whole tokens, not sampled probs: report the
                # ids in llama.cpp's content shape, and each position's target
                # top-2 when the verify engine sent it — the parity gate's
                # near-tie margin check needs the same two tokens both sides.
                content: list[dict[str, Any]] = []
                for i, t in enumerate(token_ids):
                    entry: dict[str, Any] = {"id": t}
                    table = margins[i] if i < len(margins) else None
                    if table:
                        probs = [{"id": tok, "logprob": lp} for tok, lp in table]
                        entry["logprob"] = next((lp for tok, lp in table if tok == t), probs[0]["logprob"])
                        entry["top_logprobs"] = probs
                    content.append(entry)
                resp["choices"][0]["logprobs"] = {"content": content}
        return resp, label

    def stream(self, body: Mapping[str, Any], send: Callable[[str], None]) -> None:
        """Streaming request: every SSE frame goes through `send` the moment
        its delta is produced, not after the backend finishes."""
        sent_delta: list[bool] = []
        is_chat = self._is_chat(body)
        model = str(body.get("model", "auto"))
        obj = "chat.completion.chunk" if is_chat else "text_completion.chunk"
        created = int(time.time())
        cid = f"chatcmpl-{created:x}"

        def frame(delta_text: str | None, finish: str | None = None) -> str:
            choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
            if is_chat:
                choice["delta"] = {} if delta_text is None else {"content": delta_text}
            else:
                choice["text"] = delta_text or ""
            return "data: " + json.dumps({
                "id": cid,
                "object": obj, "created": created, "model": model,
                "choices": [choice],
            }) + "\n\n"

        def emit(delta: str) -> None:
            sent_delta.append(True)
            send(frame(delta))

        resp, label = self.complete(body, emit=emit)
        if not sent_delta:
            text = resp["choices"][0].get("text") or \
                (resp["choices"][0].get("message") or {}).get("content") or ""
            if text:
                send(frame(text))
        send(frame(None, resp["choices"][0]["finish_reason"]))
        opts = body.get("stream_options") or {}
        if opts.get("include_usage"):
            send("data: " + json.dumps({
                "id": cid, "object": obj, "created": created, "model": model,
                "choices": [], "usage": resp["usage"],
            }) + "\n\n")
        if body.get("splice_meta"):
            # private extension for the Splice executor: streams lose
            # token_ids, so carry them in a meta frame before [DONE]
            send("data: " + json.dumps({
                "object": "specfabric.meta", "mode": label,
                "token_ids": resp.get("token_ids"),
                "logprobs": resp["choices"][0].get("logprobs"),
            }) + "\n\n")
        send("data: [DONE]\n\n")

    def _is_chat(self, body: Mapping[str, Any]) -> bool:
        return "messages" in body

    def validate(self, body: Mapping[str, Any]) -> None:
        """Reject malformed or disallowed requests before generation or
        response headers start."""
        max_tokens = body.get("max_tokens", 16)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise DoorError(400, "max_tokens must be a positive integer")
        for bad in ("top_logprobs", "n"):
            if bad in body and body[bad] not in (None, 1, False):
                raise DoorError(400, f"{bad} is not supported by the fabric front door")
        lp = body.get("logprobs")
        if lp is not None and not isinstance(lp, (bool, int)):
            raise DoorError(400, "logprobs must be a boolean or an integer")
        if "prompt" not in body and not (
            isinstance(body.get("messages"), list) and body["messages"]
        ):
            raise DoorError(400, "request needs a 'prompt' string or a non-empty 'messages' list")
        if isinstance(body.get("spec_legs"), dict):
            raw = body["spec_legs"]
            foreign = {str(raw.get("draft_url")), str(raw.get("verify_url"))} - self._allowed
            if foreign:
                raise DoorError(
                    403,
                    f"spec_legs names engines this door did not configure: {sorted(foreign)}",
                )
            known = KNOWN_VERIFY_ENGINES | {
                e for legs in (self._cfg.spec,)
                if legs is not None
                for e in (legs.draft_engine, legs.verify_engine)
            }
            engine = str(raw.get("verify_engine", ""))
            if engine not in known:
                raise DoorError(
                    400,
                    f"unknown verify_engine {engine!r}; this door knows "
                    f"{sorted(e for e in known if e)} or ''",
                )

    def _run(
        self,
        body: Mapping[str, Any],
        emit: Callable[[str], None] | None = None,
    ) -> tuple[str, str, str, dict[str, int], dict[str, Any], list[int] | None, list[Any]]:
        self.validate(body)
        max_tokens = int(body.get("max_tokens", 16))
        model = str(body.get("model", "auto"))
        legs_override: SpecLegs | None = None
        if isinstance(body.get("spec_legs"), dict):
            raw = body["spec_legs"]
            legs_override = SpecLegs(
                str(raw["draft_url"]), str(raw["verify_url"]),
                str(raw.get("draft_engine", "")), str(raw.get("verify_engine", "")),
            )
        verify_url: str | None = None
        if legs_override is not None:
            verify_url = legs_override.tok_url
        elif (model == "specfabric" or model.startswith("specfabric:")) and self._cfg.spec:
            verify_url = self._cfg.spec.tok_url
        prompt = self._prompt_from(body, verify_url)
        label, legs = self._resolve(prompt, max_tokens, model, legs_override)
        if legs is None:
            # non-specfabric route: the composer router executes it
            reply = self._proxy_completion(prompt, max_tokens, model, body)
            text, label, finish, usage, meta = self._from_router_reply(reply, model, emit)
            return text, label, finish, usage, meta, None, []

        stop = body.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        stop = list(stop or [])
        emitted: list[int] = []
        text = ""
        finish = "length"
        prompt_ids = self._cfg.engine_tokenize(legs.tok_url, prompt)
        detok = _Detok(self._cfg.engine_detokenize, legs.tok_url)

        def on_tokens(ids: list[int]) -> bool:
            """Bound the raw SF1 batch before it becomes output or a delta:
            max_tokens cap, eos, then stop strings across the whole text.
            A trailing partial stop match is withheld until the next batch
            resolves it — a stop string split across batches never leaks its
            prefix. Buffered and streamed output stay identical."""
            nonlocal finish, text
            if finish != "length":
                return False
            remaining = max_tokens - len(emitted)
            if remaining <= 0:
                return False
            piece = [int(t) for t in ids][:remaining]
            if self._cfg.eos_token is not None and self._cfg.eos_token in piece:
                piece = piece[: piece.index(self._cfg.eos_token) + 1]
            emitted.extend(piece)
            full = detok.full(emitted)
            cut = min((full.find(s) for s in stop if full.find(s) >= 0), default=-1)
            if cut >= 0:
                kept = full[:cut]
            else:
                # withhold any suffix that is a proper prefix of a stop
                # string — it may complete in the next batch
                keep = len(full) - max(
                    (n for s in stop for n in range(1, min(len(s), len(full)) + 1)
                     if n < len(s) and full.endswith(s[:n])),
                    default=0)
                kept = full[:keep]
            out = kept[len(text):]
            if out:
                text = kept
                if emit is not None:
                    emit(out)
            if cut >= 0 or (self._cfg.eos_token is not None
                            and self._cfg.eos_token in piece):
                finish = "stop"
                return False
            return len(emitted) < max_tokens

        margins: list[tuple[tuple[int, float], ...] | None] = []
        self.run_spec(legs, prompt_ids, max_tokens, on_tokens, margins_out=margins)
        del margins[len(emitted):]  # on_tokens may have withheld a tail batch
        # flush anything still withheld: a partial-stop suffix withheld when
        # the session ended (step cap, eos, or early stop) belongs in the
        # output unless a stop string now matches
        full = detok.full(emitted)
        cut = min((full.find(s) for s in stop if full.find(s) >= 0), default=-1)
        kept = full if cut < 0 else full[:cut]
        out = kept[len(text):]
        if out:
            text = kept
            if emit is not None:
                emit(out)
        if cut >= 0:
            finish = "stop"
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(emitted),
            "total_tokens": len(prompt_ids) + len(emitted),
        }
        return text, label, finish, usage, {}, list(emitted), margins

    def _proxy_completion(self, prompt: str, max_tokens: int, model: str,
                          request: Mapping[str, Any]) -> dict[str, Any]:
        if self._cfg.router is None:
            raise DoorError(
                503,
                f"route {model!r} needs the composer router; no router configured",
            )
        body: dict[str, Any] = {"prompt": prompt, "max_tokens": max_tokens}
        if model not in AUTO_MODELS:
            body["model"] = model
        for key in _SAMPLING_KEYS:
            if key in request:
                body[key] = request[key]
        return _post_json(f"{self._cfg.router}/v1/completions", body, timeout=600.0)

    def _from_router_reply(
        self, reply: dict[str, Any], model: str, emit: Callable[[str], None] | None
    ) -> tuple[str, str, str, dict[str, int], dict[str, Any]]:
        """Map the composer router's reply to OpenAI fields. The router
        forwards OpenAI-shaped `choices`/`usage` from the engine; native
        llama.cpp `content`/`tokens_*` fields are the fallback."""
        choice = (reply.get("choices") or [{}])[0]
        text = str(choice.get("text") or reply.get("content", ""))
        finish = str(choice.get("finish_reason")
                     or ("stop" if reply.get("stop") else "length"))
        u = reply.get("usage") or {}
        usage = {
            "prompt_tokens": int(u.get("prompt_tokens",
                                       reply.get("tokens_evaluated", 0))),
            "completion_tokens": int(u.get("completion_tokens",
                                           reply.get("tokens_predicted", 0))),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        used = str(reply.get("model")
                   or (reply.get("composer") or {}).get("mode") or model)
        if emit is not None and text:
            emit(text)
        return text, used, finish, usage, {"mode": used, **(reply.get("composer") or {})}


def _reply(handler: BaseHTTPRequestHandler, status: int, payload: Mapping[str, Any]) -> None:
    data = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def make_server(door: FrontDoor, bind: str, port: int) -> ThreadingHTTPServer:
    class Handler(LimitedHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/health":
                _reply(self, 200, {"status": "ok"})
            elif self.path == "/v1/models":
                data = [{"id": "specfabric", "object": "model"}]
                if door._cfg.router:
                    try:
                        upstream = _get_json(f"{door._cfg.router}/v1/models", timeout=5.0)
                        data = [{"id": m["id"], "object": "model"}
                                for m in upstream.get("data", []) if "id" in m]
                        if not any(m["id"] == "specfabric" for m in data):
                            data.append({"id": "specfabric", "object": "model"})
                    except DoorError:
                        pass
                _reply(self, 200, {"object": "list", "data": data})
            else:
                _reply(self, 404, {"error": {"code": 404, "message": f"no route for {self.path}"}})

        def do_POST(self) -> None:
            self.close_connection = True
            committed = False
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                _reply(self, 404, {"error": {"code": 404, "message": f"no route for {self.path}"}})
                return
            try:
                body = self.read_object(DoorError)
                if self.path == "/v1/chat/completions" and "messages" not in body:
                    raise DoorError(400, "chat completions need a 'messages' list")
                if body.get("stream"):
                    door.validate(body)  # 4xx before the 200 goes out
                    committed = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def send(data: str) -> None:
                        chunk = data.encode()
                        self.wfile.write(
                            f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()

                    try:
                        door.stream(body, send)
                    except Exception as error:
                        # the 200 already went out — the stream contract
                        # still owes the client an error frame and [DONE],
                        # whatever raised mid-session (IncompleteRead,
                        # llama_cpp RuntimeError, ...)
                        status = getattr(error, "status", 502)
                        send("data: " + json.dumps({
                            "error": {"code": status, "message": str(error)},
                        }) + "\n\n")
                        send("data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    resp, _label = door.complete(body)
                    committed = True
                    _reply(self, 200, resp)
            except Exception as error:
                if not committed:
                    status = getattr(error, "status", 502)
                    _reply(self, status, {"error": {"code": status, "message": str(error)}})

        def log_message(self, format: str, *args: object) -> None:
            pass

    return LimitedServer((bind, port), Handler)


def load_config(path: str | os.PathLike) -> FrontDoorConfig:
    """A front-door config file pins the router URL and (optionally) static spec legs.

    {"router": "http://h:p", "spec": {"draft_url", "verify_url", "verify_engine"(""|"mlx"), "draft_proxy",
    "mode", "depth", "seed", "cover", "eos_token"},
    "engines": ["http://h:p", ...]}
    "engines" lists every engine base URL a request may name in `spec_legs`;
    pinned spec legs are always allowed. An entry may also be an object
    {"url", "verify_engine", "model_path"} — the URL joins the allowlist and
    the door swaps that engine's HTTP verify leg for the named in-process
    engine ("mlx"|"llamacpp") backed by model_path.
    """
    raw = json.loads(open(path).read())
    spec_raw = raw.get("spec") or {}
    spec = None
    if spec_raw.get("draft_url") and spec_raw.get("verify_url"):
        spec = SpecLegs(
            str(spec_raw["draft_url"]), str(spec_raw["verify_url"]),
            str(spec_raw.get("draft_engine", "")), str(spec_raw.get("verify_engine", "")),
        )
        if spec.verify_engine not in KNOWN_VERIFY_ENGINES:
            raise ValueError(
                f"spec.verify_engine {spec.verify_engine!r} is not a known "
                f"verify engine ({sorted(e for e in KNOWN_VERIFY_ENGINES if e)})"
            )
    return FrontDoorConfig(
        router=(raw.get("router") or None),
        mode=str(raw.get("mode", spec_raw.get("mode", "greedy"))),
        depth=int(raw.get("depth", spec_raw.get("depth", 4))),
        seed=int(raw.get("seed", spec_raw.get("seed", 1234))),
        cover=float(raw.get("cover", spec_raw.get("cover", 0.9))),
        draft_proxy=(raw.get("draft_proxy") or spec_raw.get("draft_proxy") or None),
        spec=spec,
        eos_token=(raw.get("eos_token") if raw.get("eos_token") is not None
                   else spec_raw.get("eos_token")),
        allowed_engines=frozenset(
            str(u["url"] if isinstance(u, dict) else u).rstrip("/")
            for u in (raw.get("engines") or [])
        ),
        verify_engine_hints={
            str(u["url"]).rstrip("/"): (str(u["verify_engine"]), str(u["model_path"]))
            for u in (raw.get("engines") or [])
            if isinstance(u, dict) and u.get("verify_engine")
        },
    )
