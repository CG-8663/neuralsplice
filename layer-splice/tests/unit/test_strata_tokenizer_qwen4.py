import json

import pytest

from layersplice.qwen4_chat import Qwen4Chat

TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"key": {"type": "string"}, "count": {"type": "integer"}}}}}
CALL = "<tool_call>\n<function=lookup>\n<parameter=key>\n001\n</parameter>\n<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
CHAT = Qwen4Chat()


def parse(text, **kwargs):
    return CHAT.parse({"content": text, "tools": [TOOL], **kwargs})["message"]


def test_parallel_calls_only_from_visible_channel():
    msg = parse(CALL + "</think>before" + CALL + CALL + " after\n")
    assert msg["reasoning_content"] == CALL
    assert msg["content"] == "before after\n"
    calls = msg["tool_calls"]
    assert len(calls) == len({c["id"] for c in calls}) == 2
    for call in calls:
        assert call["type"] == "function" and call["function"]["name"] == "lookup"
        assert json.loads(call["function"]["arguments"]) == {"key": "001", "count": 3}


@pytest.mark.parametrize("kw", [{"tools": []}, {"tool_choice": "none"}])
def test_unoffered_tool_markup_is_not_a_call(kw):
    assert parse(CALL, reasoning_effort="none", **kw) == {"role": "assistant", "content": CALL}


@pytest.mark.parametrize("text", [CALL[:-1], CALL.replace("=lookup", "=other"), CALL.replace("\n3\n", "\noops\n")])
def test_partial_unknown_or_malformed_calls_not_executable(text):
    assert parse(text, reasoning_effort="off") == {"role": "assistant", "content": text}


def test_truncated_reasoning_never_enters_content():
    assert parse("private " + CALL) == {"role": "assistant", "reasoning_content": "private " + CALL, "content": ""}


@pytest.mark.parametrize("kwargs", [{"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}])
def test_off_controls_preserve_code_whitespace(kwargs):
    text = "   a\n  b\n"
    assert parse(text, **kwargs) == {"role": "assistant", "content": text}
    prompt = CHAT.render({"messages": [{"role": "user", "content": "hi"}], **kwargs})
    assert prompt["prompt"].endswith("<think></think>")
    assert not prompt["template_meta"]["thinking_prefilled_open"]


@pytest.mark.parametrize("kwargs", [{"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}},
                                    {"chat_template_kwargs": []}, {"chat_template_kwargs": {"enable_thinking": "false"}}])
def test_bad_controls_fail_closed(kwargs):
    with pytest.raises(ValueError):
        CHAT.render({"messages": [], **kwargs})
