"""Planner handoffs are explicit, independent of KV placement or decode policy."""
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_router import AUTO, PROMPT, XKV, call, lab, serving  # noqa: F401

from hccomposer.cli import _splice_needs_router
from hccomposer.handoff import HandoffRouter, Node
from hccomposer.router import RouteError, load_router, make_server
from hccomposer.splice_server import Splice

CHAT = {"model": "handoff", "messages": [{"role": "user", "content": "implement the change"}], "max_tokens": 24}


def answer(text):
    return {"choices": [{"message": {"content": text, "reasoning_content": "hidden"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10}}


def configure(lab, monkeypatch, confidence=0.9):
    calls = []

    class Score(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/systemone"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(("score", body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"answers": {"route": {"choice": "quick", "confidence": confidence}},
                                         "usage": {"cost_usd": 0.001}}).encode())

    def plan(body):
        calls.append(("large", body))
        reply = answer("direct" if body["messages"] == CHAT["messages"] else "plan only")
        # The lab's chat handler adapts text-completion engines to chat shape.
        choice = reply["choices"][0]
        choice["text"] = choice.pop("message")["content"]
        return reply

    monkeypatch.setattr(lab.engines["b60"], "complete", plan)
    score_url = lab.stack.enter_context(serving(ThreadingHTTPServer(("127.0.0.1", 0), Score)))
    config = {
        "plan": "plan.json", "ledger": "ledger",
        "engines": {"apple": {"url": lab.urls["apple"], "model": "coder", "managed": True},
                    "b60": {"url": lab.urls["b60"], "model": "reasoner"}},
        "handoff": {"planner": {"engine": "b60", "usd_per_million": 1},
                    "scorer": {"model": "decision", "url": score_url + "/v1/systemone"},
                    "workers": {"quick": {"engine": "apple", "description": "routine edits", "usd_per_million": 0.5}},
                    "threshold": 0.9},
    }
    route = lab.root / "route.json"
    route.write_text(json.dumps(config))
    return route, calls


@pytest.mark.parametrize("stream", [False, True])
def test_serve_uses_native_chat_of_each_selected_tier(lab, monkeypatch, stream):
    route, calls = configure(lab, monkeypatch)
    assert _splice_needs_router(json.loads(route.read_text()))
    router = load_router(route)
    with serving(make_server(router, "127.0.0.1", 0)) as url:
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as reply:
            assert "handoff" in {m["id"] for m in json.load(reply)["data"]}
        body = json.dumps({**CHAT, "stream": stream}).encode()
        with urllib.request.urlopen(url + "/v1/chat/completions", body, timeout=5) as reply:
            wire = reply.read().decode()
        assert "plan only" not in wire and "hidden" not in wire
        if stream:
            frames = [line[6:] for line in wire.splitlines() if line]
            assert len(frames) == 3 and frames[-1] == "[DONE]"
            assert json.loads(frames[0])["choices"][0]["delta"]["content"].strip()
            meta = json.loads(frames[1])["handoff"]
        else:
            meta = json.loads(wire)["handoff"]
        assert (meta["target"], meta["confidence"]) == ("quick", 0.9)
        assert [e["model"] for e in meta["stages"]] == ["reasoner", "decision", "coder"]
        assert meta["cost_usd"] > 0.001 and meta["latency_ms"] >= 0
        assert calls[1][1]["state"]["plan"] == "plan only"
        assert calls[1][1]["questions"]["route"]["criteria"]["quick"] == "routine edits"
        assert lab.engines["apple"].last_path == "/v1/chat/completions"
        assert not lab.log and not router._roots
        # Normal completions still take the existing planner and executor.
        status, result = call(url, {"model": AUTO, "prompt": PROMPT, "max_tokens": 5})
        assert status == 200 and result["model"] == "single:apple"
        assert len(calls) == 2


@pytest.mark.parametrize("condition", ["low", "unhealthy", "quarantine"])
def test_splice_falls_back_without_bypassing_admission(lab, monkeypatch, condition):
    path, calls = configure(lab, monkeypatch, confidence=0.89 if condition == "low" else 1)
    router = load_router(path)
    if condition == "unhealthy":
        lab.engines["apple"].healthy = False
    if condition == "quarantine":
        router._quarantined.add("apple")
    frames = []
    Splice(router).stream(CHAT, frames.append)
    assert frames[-1] == "data: [DONE]\n\n" and len(frames) == 3
    assert json.loads(frames[0][6:])["choices"][0]["delta"]["content"] == "direct"
    meta = json.loads(frames[1][6:])["handoff"]
    assert meta["reason"] == ("low_confidence" if condition == "low" else "worker_failed")
    assert calls[-1][1]["messages"] == CHAT["messages"]
    assert lab.engines["apple"].last_path is None
    assert not any(lock.locked() for lock in router._locks.values())


@pytest.mark.parametrize("override", [{"roles": ["decode"]}, {"xkv": True}, {"model": "handoff"}])
def test_invalid_tier_rejected_at_load(lab, monkeypatch, override):
    path, _ = configure(lab, monkeypatch)
    config = json.loads(path.read_text())
    config["engines"]["apple"].update(override)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="handoff"):
        load_router(path)


def test_unconfigured_handoff_never_templates_or_tokenizes_on_an_unrelated_engine(lab):
    router, _ = lab.router()
    splice = Splice(router, apply_template=lambda *_: pytest.fail("unexpected template"))
    for call in (lambda: splice.complete(CHAT), lambda: splice.stream(CHAT, lambda _: None),
                 lambda: router.complete({"model": "handoff", "prompt": PROMPT})):
        with pytest.raises(RouteError) as exc:
            call()
        assert exc.value.status == 404
    assert not any(engine.tokenized for engine in lab.engines.values())


def test_existing_real_model_id_keeps_its_route_without_handoff_config(lab):
    router, _ = lab.router(specs={"apple": {"model": "handoff"}})
    assert not router.uses_handoff("handoff")
    assert router.complete({"model": "handoff", "prompt": PROMPT})["model"] == "single:apple"


@pytest.mark.parametrize("bad", [True, "1", 1.1, -0.1, float("nan"), float("inf")])
def test_invalid_score_is_not_a_delegation(bad):
    router = HandoffRouter(Node("reasoner", answer), {"fast": Node("coder", answer)}, None)
    assert router.decide({"choice": "fast", "confidence": bad}).target == "planner"
    with pytest.raises(ValueError, match="threshold"):
        HandoffRouter(router.planner, router.workers, None, threshold=bad)


def test_in_process_scorer_multi_tier_and_fallback(lab):
    router, _ = lab.router()
    seen = []

    def run(body):
        seen.append(body)
        return answer(body["model"])

    def ane(body):
        return {"choice": "balanced", "confidence": 0.99}

    workers = {"quick": Node("tiny", run), "balanced": Node("medium", run)}
    router.handoff = HandoffRouter(Node("big", run), workers, Node("ane", ane))
    splice = Splice(router)
    reply = splice.complete(CHAT)
    assert [body["model"] for body in seen] == ["big", "medium"]
    assert seen[-1]["messages"][-2] == {"role": "assistant", "content": "big"}
    assert reply["handoff"]["target"] == "balanced"
    assert "hidden" not in json.dumps(reply)
    assert router.handoff.decide({"choice": "unlisted", "confidence": 1}).target == "planner"
    with pytest.raises(RouteError) as error:
        splice.complete({**CHAT, "session": "native", "root_prefix": 12})
    assert error.value.status == 400 and len(seen) == 2
    normal = router.complete({"prompt": PROMPT, "model": AUTO, "max_tokens": 5})
    assert XKV in normal["composer"]["gated"] and len(seen) == 2
