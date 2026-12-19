"""HTTP/OpenAI chat boundary on the vendored :mod:`qwen4_encoding` renderer."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from .qwen4_encoding import (
    IMAGE_PAD,
    Qwen4ChatEncoder,
    THINK_C,
    THINK_O,
    VISION_END,
    VISION_START,
)

THINK_OPEN = THINK_O
THINK_CLOSE = THINK_C
VISION_PLACEHOLDER = f"{VISION_START}{IMAGE_PAD}{VISION_END}"
TOOL_MARK = "<tool_call>"

_EFFORT_ALIASES = {
    "none": "off",
    "minimal": "low",
    "medium": "high",
    "max": "xhigh",
}


def _normalize_effort_raw(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"unexpected reasoning_effort type: {type(raw).__name__}")
    text = raw.strip().lower()
    return _EFFORT_ALIASES.get(text, text)


def _chat_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    enable_thinking = kwargs.get("enable_thinking", body.get("enable_thinking"))
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}")
    raw_effort = _normalize_effort_raw(kwargs.get("reasoning_effort", body.get("reasoning_effort")))
    effort = Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, raw_effort)
    preserve = kwargs.get("preserve_thinking", body.get("preserve_thinking", True))
    if preserve is None:
        preserve = True
    else:
        if not isinstance(preserve, bool):
            raise ValueError("preserve_thinking must be a boolean")
    add_generation_prompt = bool(body.get("add_generation_prompt", True))
    return {
        "enable_thinking": enable_thinking,
        "reasoning_effort": effort,
        "raw_reasoning_effort": raw_effort,
        "preserve_thinking": preserve,
        "add_generation_prompt": add_generation_prompt,
    }


def _tools_by_name(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    offered = body.get("tools")
    if not isinstance(offered, list) or not offered:
        return {}
    if body.get("tool_choice") == "none":
        return {}
    by_name: dict[str, dict[str, Any]] = {}
    for tool in offered:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("expected OpenAI function tools")
        fn = tool.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError("expected a named OpenAI function tool")
        by_name[fn["name"]] = tool
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if choice.get("type") != "function" or name not in by_name:
            raise ValueError("tool_choice must name an offered function")
        return {name: by_name[name]}
    if choice not in ("auto", "required", None):
        raise ValueError("unrecognized tool_choice")
    return by_name


def _function_call(block: str, tools: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    text = block.strip()
    fn_key = "<function="
    if not text.startswith(fn_key):
        return None
    name_end = text.find(">", len(fn_key))
    if name_end == -1:
        return None
    name = text[len(fn_key) : name_end]
    if name not in tools or not text.endswith("</function>"):
        return None
    parameters = tools[name]["function"].get("parameters") or {}
    props = parameters.get("properties", {})
    end = len(text) - len("</function>")
    args: dict[str, Any] = {}
    pos = name_end + 1
    while pos < end:
        while pos < end and text[pos].isspace():
            pos += 1
        if pos >= end:
            break
        if not text.startswith("<parameter=", pos):
            return None
        pos += len("<parameter=")
        key_end = text.find(">", pos, end)
        if key_end == -1:
            return None
        key = text[pos:key_end]
        if key in args:
            return None
        pos = key_end + 1
        close = text.find("</parameter>", pos, end)
        if close == -1:
            return None
        raw = text[pos:close]
        if raw.startswith("\n"):
            raw = raw[1:]
        if raw.endswith("\n"):
            raw = raw[:-1]
        kind = props.get(key, {}).get("type")
        if kind == "string" or (isinstance(kind, list) and "string" in kind):
            value: Any = raw
        else:
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                if kind in ("number", "integer", "object", "array", "boolean", "null"):
                    return None
                value = raw
            else:
                if kind == "integer" and type(value) is not int:
                    return None
        args[key] = value
        pos = close + len("</parameter>")
    return {
        "id": "call_" + uuid4().hex,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        },
    }


def _extract_tool_calls(text: str, tools: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    if not tools:
        return [], text
    calls: list[dict[str, Any]] = []
    parts: list[str] = []
    cursor = 0
    start, close = TOOL_MARK, "</tool_call>"
    while True:
        i = text.find(start, cursor)
        if i == -1:
            break
        j = text.find(close, i + len(start))
        if j == -1:
            break
        call = _function_call(text[i + len(start) : j], tools)
        if call is None:
            parts.append(text[cursor : j + len(close)])
        else:
            parts.append(text[cursor:i])
            calls.append(call)
        cursor = j + len(close)
    parts.append(text[cursor:])
    return calls, "".join(parts)


class Qwen4Chat:
    def __init__(self, tokenizer=None):
        self.encoder = Qwen4ChatEncoder(tokenizer)

    def apply(self, body: dict[str, Any]) -> str:
        return self.apply_response(body)["prompt"]

    def apply_response(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.render(body)

    def render(self, body: dict[str, Any], *, tokenize: bool = False) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected non-empty chat messages")
        if not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages):
            raise ValueError("expected chat messages with roles")
        opts = _chat_kwargs(body)
        for m in messages:
            if isinstance(m.get("content"), list) and any(not isinstance(part, str) and
                    (not isinstance(part, dict) or part.get("type") != "text") for part in m["content"]):
                raise ValueError("non-text content requires a multimodal backend")
        tools = list(_tools_by_name(body).values())
        segments = self.encoder.encode(
            messages,
            tools,
            add_generation_prompt=opts["add_generation_prompt"],
            enable_thinking=opts["enable_thinking"],
            reasoning_effort=opts["raw_reasoning_effort"],
            preserve_thinking=opts["preserve_thinking"],
        )
        gen_prefill = opts["add_generation_prompt"]
        effort = opts["reasoning_effort"]
        out: dict[str, Any] = {
            "template_meta": {
                "reasoning_effort": effort,
                "thinking_prefilled_open": gen_prefill and effort != "off",
                "thinking_prefilled_closed": gen_prefill and effort == "off",
            }
        }
        if tokenize:
            out["token_ids"] = self.encoder.to_tokens(segments)
        else:
            out["prompt"] = "".join(s.text for s in segments)
        return out

    def parse(self, body: dict[str, Any]) -> dict[str, Any]:
        if "content" not in body:
            raise ValueError("parse-chat requires content")
        text = body["content"]
        if not isinstance(text, str):
            raise ValueError("expected generated text")
        opts = _chat_kwargs(body)
        thinking = opts["add_generation_prompt"] and opts["reasoning_effort"] != "off"
        if text.startswith(THINK_OPEN):
            thinking, text = True, text[len(THINK_OPEN):]
        message = {"role": "assistant"}
        if thinking:
            reason, _, text = text.partition(THINK_CLOSE)
            if reason:
                message["reasoning_content"] = reason
        calls, content = _extract_tool_calls(text, _tools_by_name(body))
        message["content"] = content if content or not calls else None
        if calls:
            message["tool_calls"] = calls
        return {"message": message}
