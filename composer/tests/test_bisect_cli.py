"""splice bisect shells out to the xkv diagnostic and can annotate a certified borderline layer."""

import hashlib
import json
from pathlib import Path

from hccomposer.cli import main


def _trace(engine: str, salt: str, *, flip: str | None = None) -> dict:
    stages = []
    for name in ("embed", "layer:0", "logits"):
        raw = f"{name}-{salt if name != flip else engine}".encode()
        stages.append({"name": name, "op": name, "hash": hashlib.sha256(raw).hexdigest()})
    return {"version": "bitexact.trace.v1", "causal": True, "engine": engine, "stages": stages}


def _write(path: Path, obj: dict) -> str:
    path.write_text(json.dumps(obj))
    return str(path)


def test_splice_bisect_names_the_first_diverging_stage(tmp_path: Path, capsys):
    left = _write(tmp_path / "cuda.json", _trace("cuda", "same"))
    right = _write(tmp_path / "metal.json", _trace("metal", "same", flip="layer:0"))
    assert main(["bisect", left, right]) == 1
    found = json.loads(capsys.readouterr().out)
    assert found["stage"] == "layer:0"
    assert found["probes"] <= found["probe_cap"] == 2
    assert "borderline_certified" not in found


def test_splice_bisect_marks_a_certified_borderline_and_refuses_an_open_one(tmp_path: Path, capsys):
    left = _write(tmp_path / "cuda.json", _trace("cuda", "same"))
    right = _write(tmp_path / "metal.json", _trace("metal", "same", flip="layer:0"))
    proof = {
        "certunda": {
            "version": "certunda.border.v1",
            "rounding": "bitpattern",
            "k_c": 16,
            "running_max": "integer-base-2",
            "layers": [{"name": "layer:0", "outputs": 8, "borderline": 1, "certified": True}],
        }
    }
    path = _write(tmp_path / "proof.json", proof)
    assert main(["bisect", left, right, "--proof", path]) == 1
    found = json.loads(capsys.readouterr().out)
    assert found["diverged_borderline"] is True
    assert found["borderline_certified"] is True
    proof["certunda"]["layers"][0]["certified"] = False
    path = _write(tmp_path / "open.json", proof)
    assert main(["bisect", left, right, "--proof", path]) == 1
    refused = json.loads(capsys.readouterr().out)
    assert refused["admitted"] is False
    assert "not certified" in refused["error"]
