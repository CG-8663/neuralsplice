"""OECP-1 section 3.1: parallelism is per model and never enables a cut."""

import pytest

from oecp import discover, verify

TP = {"tp_size": 4, "vendors": ["nvidia", "amd"], "exactness_scope": "engine"}


@pytest.fixture
def caps(monkeypatch):
    models = [{"id": "plain"}, {"id": "sharded", "parallelism": TP}]
    monkeypatch.setattr(discover, "http_get", lambda *_a, **_kw: {"data": models})
    monkeypatch.setattr(discover, "probe_tokenize", lambda *_: None)
    monkeypatch.setattr(discover, "_gpu_summary", dict)
    monkeypatch.setattr(verify, "_get_json", lambda *_: {"oecp_version": "1.0"})
    return discover.build_capabilities("http://example.invalid", "example")


def test_parallelism_is_per_model_and_advisory(caps):
    plain, sharded = caps["models"]
    assert "parallelism" not in plain
    assert sharded["parallelism"] == TP
    assert sharded["features"] == plain["features"]
    assert sharded["exactness"] == plain["exactness"]
    assert caps["supported_levels"] == [0]
    res = verify.Result()
    verify.t0_1("", caps, res, 1)
    assert res.tests["T0.1"] == verify.PASS


@pytest.mark.parametrize("bad", [
    None, [], {}, {"tp_size": 1, "vendors": ["amd"]},
    *(dict(TP, tp_size=n) for n in (True, 0, -1, 4.0, "4", 1)),
    *(dict(TP, vendors=v) for v in ([], "amd", [None], [" "], ["amd", "amd"])),
    *(dict(TP, exactness_scope=s) for s in (None, [], "cross_engine")),
])
def test_t0_1_rejects_malformed_descriptor_on_second_model(caps, bad):
    caps["models"][1]["parallelism"] = bad
    res = verify.Result()
    verify.t0_1("", caps, res, 1)
    assert res.tests["T0.1"] == verify.FAIL
    assert "sharded" in res.details["T0.1"]
    assert "parallelism" in res.details["T0.1"]
