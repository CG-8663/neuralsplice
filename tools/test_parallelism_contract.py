"""Keep the independent OECP, composer and worker lanes on the same wire contract."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_parallelism_wire_contract(monkeypatch):
    for source in ("composer/src", "layer-splice/tools", "oecp"):
        monkeypatch.syspath_prepend(str(ROOT / source))
    import validate_capabilities as vc
    from hccomposer.discovery import _parallelism_by_model
    from oecp.parallelism import parse_parallelism

    spec = (ROOT / "docs/standard/SPEC.md").read_text(encoding="utf-8")
    example = spec.split("### 3.1 Capability Discovery", 1)[1].split("```json", 1)[1].split("```", 1)[0]
    tp = json.loads(example)["models"][0]["parallelism"]
    for group in (tp, dict(tp, vendors=["amd", "nvidia"]), dict(tp, tp_size=1, exactness_scope="unverified")):
        assert parse_parallelism(group) == group
        assert _parallelism_by_model([{"id": "m", "parallelism": group}]) == {"m": group}
        assert vc.canonicalize("m", {"parallelism": group})["parallelism"] == group

    for bad in (None, {}, dict(tp, tp_size=True), dict(tp, tp_size=0), dict(tp, tp_size=2.0),
                dict(tp, vendors=["amd", "AMD"]), dict(tp, vendors=[" amd"]), dict(tp, vendors=[{}]),
                dict(tp, vendors=[]), dict(tp, exactness_scope="cross_engine")):
        with pytest.raises(ValueError, match="parallelism"):
            parse_parallelism(bad)
        assert not _parallelism_by_model([{"id": "m", "parallelism": bad}])
        assert vc.canonicalize("m", {"parallelism": bad})["violations"]
