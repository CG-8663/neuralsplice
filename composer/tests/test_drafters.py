"""Discover from real card shapes, without contacting the Hub or downloading weights."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from hccomposer import drafters

BASE = "thinkingmachines/Inkling-2-Mini"
DRAFT = "RedHatAI/Inkling-2-Mini-speculator.dflash2"
MIRROR = f"tags:\n- gguf\n- quantized\nbase_model:\n- {BASE}"
CARD = f"base_model_relation: drafter\nbase_model: {BASE}\ntags:\n  - dflash2"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(drafters.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("unexpected Hub call"))


def _snapshot(root, repo, fields, rev="pin"):
    folder = root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    folder.mkdir(parents=True)
    if fields:
        (folder / "README.md").write_text(f"---\n{fields}\n---\n")
    return folder


def test_pinned_mirror_and_quantized_child_with_blob_symlinks(tmp_path):
    mirror = _snapshot(tmp_path, "ggml-org/Inkling-2-Mini-GGUF", MIRROR)
    target = mirror / "target.gguf"
    blob = tmp_path / "blob"
    blob.touch()
    target.symlink_to(blob)
    primary = _snapshot(tmp_path, DRAFT, CARD) / "bf16.gguf"
    primary.symlink_to(blob)
    child = _snapshot(tmp_path, DRAFT + "-FP8", f"base_model_relation: quantized\nbase_model: {DRAFT}") / "fp8.gguf"
    child.touch()
    _snapshot(tmp_path, "owner/finetune", f"base_model: {DRAFT}\ntags: [fine-tune]").joinpath("bad.gguf").touch()
    paths = {row["gguf"] for row in drafters.discover(target)}
    assert paths == {str(primary), str(child)}


@pytest.mark.parametrize("revision, relation, matches", [
    ("a" * 40, "quantized", True),
    ("b" * 40, "quantized", False),
    ("a" * 40, "finetune", False),
])
def test_gguf_only_snapshot_requires_pinned_quantization(tmp_path, monkeypatch, revision, relation, matches):
    repo = "unsloth/Inkling-2-Mini-GGUF"
    target = _snapshot(tmp_path, repo, "", "a" * 40) / "target.gguf"
    target.touch()
    local = _snapshot(tmp_path, DRAFT, CARD) / "local.gguf"
    local.touch()

    def response(url, timeout):
        if "/revision/" in url:
            assert urlsplit(url).path == f"/api/models/{repo}/revision/" + "a" * 40
            data = {"id": repo, "sha": revision, "cardData": {"base_model": [BASE]},
                    "tags": ["gguf", f"base_model:{relation}:{BASE}"]}
            return io.BytesIO(json.dumps(data).encode())
        return io.BytesIO(b"[]")

    monkeypatch.setattr(drafters.urllib.request, "urlopen", response)
    assert [r["gguf"] for r in drafters.discover(target)] == ([str(local)] if matches else [])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert drafters.discover(target) == []
    assert drafters.discover(target, hf_repo=BASE)[0]["gguf"] == str(local)


def test_conflicting_revision_does_not_inherit_a_matching_card(tmp_path):
    a = _snapshot(tmp_path, DRAFT, CARD, "a") / "draft.gguf"
    b = _snapshot(tmp_path, DRAFT, CARD, "b") / "draft.gguf"
    wrong = _snapshot(tmp_path, DRAFT, CARD.replace(BASE, "other/model"), "c") / "wrong.gguf"
    for p in (a, b, wrong):
        p.touch()
    assert {row["gguf"] for row in drafters.discover(BASE)} == {str(a), str(b)}


def test_live_list_shape_requires_relation_and_exact_base(tmp_path, monkeypatch):
    good = {"base_model_relation": "drafter", "base_model": [BASE], "tags": [None, "EAGLE-3"]}
    payload = [
        {"id": "a/eagle", "cardData": good, "sha": "pin"},
        {"id": DRAFT, "cardData": {**good, "tags": ["dflash2"]}},
        {"id": "a/lookalike", "cardData": {"base_model": BASE}, "tags": ["dflash2"]},
        {"id": "a/other", "cardData": {**good, "base_model": BASE + "-other"}},
        {"id": "a/unknown", "cardData": {**good, "tags": ["dspark"]}},
        {"id": "../bad", "cardData": good}, {"cardData": good}, {"id": "a/b", "cardData": None}, 17,
    ]

    def response(url, timeout):
        assert parse_qs(urlsplit(url).query) == {
            "filter": ["base_model:drafter:" + BASE], "cardData": ["true"], "full": ["true"],
        }
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(drafters.urllib.request, "urlopen", response)
    path = _snapshot(tmp_path, "a/eagle", "") / "local.gguf"
    path.touch()
    _snapshot(tmp_path, "a/eagle", "", "old").joinpath("stale.gguf").touch()
    assert [(r["repo"], r["spec"], r["gguf"]) for r in drafters.discover(BASE)] == [
        ("a/eagle", "draft-eagle3", str(path)), (DRAFT, "draft-dflash2", ""),
    ]


def test_cached_card_and_cardless_pinned_rival_both_reach_the_probe(tmp_path, monkeypatch):
    first = _snapshot(tmp_path, DRAFT, CARD) / "first.gguf"
    rival = _snapshot(tmp_path, "a/eagle", "") / "rival.gguf"
    first.touch()
    rival.touch()
    data = {"base_model_relation": "drafter", "base_model": BASE, "tags": ["eagle3"]}
    hits = [{"id": "a/eagle", "sha": "pin", "cardData": data}]
    monkeypatch.setattr(drafters.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(json.dumps(hits).encode()))
    assert {r["gguf"] for r in drafters.discover(BASE)} == {str(first), str(rival)}


@pytest.mark.parametrize("response", [b"invalid JSON", b"{}", b"null", b"[]", None])
def test_hub_unavailable_preserves_plain_fallback(monkeypatch, response):
    def fetch(url, timeout):
        if response is None:
            raise TimeoutError
        return io.BytesIO(response)

    monkeypatch.setattr(drafters.urllib.request, "urlopen", fetch)
    assert drafters.discover(BASE) == []


def test_offline_loose_gguf_and_invalid_ids_do_not_make_requests(tmp_path, monkeypatch):
    model = tmp_path / "private.gguf"
    model.touch()
    assert drafters.discover(model) == []
    assert drafters.discover(model, hf_repo="../evil/repo") == []
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert drafters.discover(BASE) == []
    draft = _snapshot(tmp_path, DRAFT, CARD) / "weights.gguf"
    draft.touch()
    assert drafters.discover(model, hf_repo=BASE)[0]["gguf"] == str(draft)
