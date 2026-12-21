"""Composer tests for zero-flag IQ4_XS + q8_0 INT8 KV and Strata INT8 KV CLI wiring."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from hccomposer import cli, discovery, recommend


def _write_gguf(path: Path, file_type: int | None) -> Path:
    kvs = []
    kb = b"general.architecture"
    vb = b"qwen4exp"
    kvs.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb)
    if file_type is not None:
        fk = b"general.file_type"
        kvs.append(struct.pack("<Q", len(fk)) + fk + struct.pack("<II", 4, file_type))
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return path


def test_detect_gguf_quant_and_is_iq4_xs(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "weights.gguf", 30)
    assert cli.detect_gguf_quant(iq4) == "IQ4_XS"
    assert cli.is_iq4_xs_gguf(iq4)

    q4km = _write_gguf(tmp_path / "weights-IQ4_XS-override.gguf", 15)
    assert cli.detect_gguf_quant(q4km) == "Q4_K_M"
    assert not cli.is_iq4_xs_gguf(q4km)

    fb = _write_gguf(tmp_path / "Qwen4-35B-A3B-IQ4_XS.gguf", None)
    assert cli.detect_gguf_quant(fb) == "IQ4_XS"
    assert cli.is_iq4_xs_gguf(fb)

    strata = tmp_path / "Qwen4-35B.strata"
    strata.write_bytes(b"STRATA\x00" + b"\x00" * 32)
    assert not cli.is_iq4_xs_gguf(strata)


def test_up_model_zero_flag_iq4_xs_enables_q8_0_kv_and_dflash2_discovery(
    tmp_path: Path, monkeypatch, capsys
):
    iq4 = _write_gguf(tmp_path / "Qwen4-35B-IQ4_XS.gguf", 30)
    draft = _write_gguf(tmp_path / "Qwen4-35B-DFlash2-Q8_0.gguf", 7)
    launched: list[list[str]] = []

    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/splice-door" if name == "splice-door" else None)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda _w: "")
    monkeypatch.setattr(
        cli.drafters,
        "discover",
        lambda _model, hf_repo="": [
            {"spec": "draft-dflash2", "repo": "local/dflash2", "gguf": str(draft), "state": "pending probe"}
        ],
    )
    monkeypatch.setattr(cli, "_launch_door", lambda cmd: launched.append(cmd) or 0)

    rc = cli._up_model([str(iq4), "--n-ctx", "245760"])
    assert rc == 0
    assert len(launched) == 1
    cmd = launched[0]
    assert "--cache-type-k" in cmd and cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert "--cache-type-v" in cmd and cmd[cmd.index("--cache-type-v") + 1] == "q8_0"
    assert "--n-ctx" in cmd and cmd[cmd.index("--n-ctx") + 1] == "245760"
    assert "--draft-candidate" in cmd
    idx = cmd.index("--draft-candidate")
    assert cmd[idx + 1 : idx + 3] == ["draft-dflash2", str(draft)]
    assert "IQ4_XS" in capsys.readouterr().err


def test_up_model_explicit_fp16_opt_out_and_strata_kv_int8(tmp_path: Path, monkeypatch):
    iq4 = _write_gguf(tmp_path / "Qwen4-35B-IQ4_XS.gguf", 30)
    strata = tmp_path / "Qwen4-35B.strata"
    strata.write_bytes(b"STRATA\x00" + b"\x00" * 32)
    launched: list[list[str]] = []

    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/splice-door" if name == "splice-door" else None)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda _w: "")
    monkeypatch.setattr(cli.drafters, "discover", lambda _m, hf_repo="": [])
    monkeypatch.setattr(cli, "_launch_door", lambda cmd: launched.append(cmd) or 0)

    assert cli._up_model([str(iq4), "--kv", "fp16"]) == 0
    assert "--kv" in launched[-1] and launched[-1][launched[-1].index("--kv") + 1] == "fp16"
    assert "--cache-type-k" not in launched[-1]

    assert cli._up_model([str(strata), "--kv-int8"]) == 0
    assert "--kv-int8" in launched[-1]

    with pytest.raises(SystemExit) as exc:
        cli._up_model([str(iq4), "--kv-int8", "--kv", "fp16"])
    assert exc.value.code == 2


def test_recommend_and_discovery_kv_helpers(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "Qwen4-35B-IQ4_XS.gguf", 30)
    wf = recommend.detect_weight_format(iq4)
    assert wf.fmt == "gguf"
    assert "IQ4_XS" in wf.note

    tk, tv = discovery.probe_llamacpp_kv_types({"cache_type_k": "Q8_0", "cache_type_v": "q8_0"})
    assert (tk, tv) == ("q8_0", "q8_0")
    assert discovery.probe_llamacpp_kv_types({}) == ("", "")
