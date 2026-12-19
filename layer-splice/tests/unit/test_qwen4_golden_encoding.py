"""Frozen Qwen4 protocol examples from the encoder revision identified in NOTICE."""
import json
import os
from pathlib import Path

import pytest

from layersplice.qwen4_chat import Qwen4Chat
from layersplice.strata_tokenizer_srv import StrataTokenizer

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GOLDEN = json.loads((FIXTURES / "qwen4_golden.json").read_text())
INPUTS = json.loads((FIXTURES / "qwen4_golden_inputs.json").read_text())


def case(name):
    body = INPUTS["cases"][name].copy()
    if body.get("tools") == "@weather_tools":
        body["tools"] = INPUTS["weather_tools"]
    if "preserve_thinking" in body:
        body["chat_template_kwargs"] = {"preserve_thinking": body.pop("preserve_thinking")}
    return body


@pytest.mark.parametrize("name", INPUTS["cases"])
def test_model_prompt(name):
    if name == "image":
        with pytest.raises(ValueError, match="multimodal"):
            Qwen4Chat().render(case(name))
    else:
        assert Qwen4Chat().render(case(name))["prompt"] == GOLDEN[name]["string"]


@pytest.fixture(scope="module")
def tokenizer():
    path = os.environ.get("LS_QWEN4_TOKENIZER")
    if not path:
        pytest.skip("set LS_QWEN4_TOKENIZER to the Compact pack tokenizer for exact ID parity")
    return StrataTokenizer(Path(path))


@pytest.mark.parametrize("name", [n for n in INPUTS["cases"] if n != "image"])
def test_model_token_ids(tokenizer, name):
    assert tokenizer.chat.render(case(name), tokenize=True)["token_ids"] == GOLDEN[name]["ids"]
