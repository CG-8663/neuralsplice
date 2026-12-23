"""Metadata-driven PrismML PTQ1_0 routing and in-worker draft-mtp serving."""
import json
import shlex
import sys

import pytest
from test_auto_router import _engines, _mk_gguf

from layersplice import adapters, auto_router, splice_cli

TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]


def _model(path, *, file_type=38, nextn=0):
    # Block count includes NextN prediction blocks; profile_gguf subtracts them.
    layers = 64 + nextn
    extra = [*TOKENS, ("general.file_type", 4, file_type)]
    if nextn:
        extra.append(("qwen3.nextn_predict_layers", 4, nextn))
    _mk_gguf(path, n_layers=layers, hidden=5120, heads=40, inter=25600,
             vocab=3, extra=extra)
    return path


def _bin(path):
    path.symlink_to(sys.executable)
    return str(path)


@pytest.fixture
def workers(tmp_path, monkeypatch):
    bins = tmp_path / "bins"
    bins.mkdir()
    prism = _bin(bins / "ls-worker-prismml")
    llama = _bin(bins / "ls-worker-llamacpp")
    tokenizer = _bin(bins / "ls-tokenizer")
    monkeypatch.setattr(adapters, "NATIVE", str(tmp_path / "no-native"))
    for key, value in {
        "LS_PRISMML_BIN": prism,
        "LS_LLAMACPP_BIN": llama,
        "LS_LLAMACPP_CPU_BIN": llama,
        "LS_TOKENIZER_BIN": tokenizer,
        "LS_LLAMA_SERVER_BIN": llama,
        "SPLICE_CORE_BIN": sys.executable,
        "SPLICE_NO_PERSIST": "1",
    }.items():
        monkeypatch.setenv(key, value)
    return {"prism": prism, "llama": llama, "tokenizer": tokenizer}


def _dry_run(capsys, *argv):
    rc = splice_cli.main(["serve", *argv, "--dry-run"])
    said = capsys.readouterr()
    return rc, (json.loads(said.out) if rc == 0 and said.out.strip() else None), said.err


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_gguf_file_type_metadata_routes_only_prismml_to_ptq1(tmp_path, workers):
    # Names are deliberately misleading: routing reads general.file_type only.
    ptq = _model(tmp_path / "Plain-Q4_K_M.gguf", file_type=143, nextn=1)
    stock = _model(tmp_path / "Ternary-Bonsai-PTQ1_0.gguf", file_type=38)
    profile = auto_router.profile_model(str(ptq))
    assert (profile.file_type, profile.quant_bits) == (143, 1.75)
    assert auto_router.profile_model(str(stock)).file_type == 38

    both = _engines(("llamacpp", "llamacpp-cpu", "prismml"))
    with pytest.raises(ValueError, match="no qualified layer-range split"):
        auto_router.decide(profile, both, budget_gb=1e-9)
    r = auto_router.decide(profile, both)
    assert (r.engine, r.verify) == ("prismml", True)
    assert any("llamacpp skipped" in why and "file_type=143" in why for why in r.reasons)

    r = auto_router.decide(auto_router.profile_model(str(stock)), both)
    assert (r.engine, r.verify) == ("llamacpp", True)
    assert any("prismml skipped" in why and "general.file_type" in why for why in r.reasons)


@pytest.mark.parametrize("file_type", [141, 142])
def test_pq2_packs_keep_the_prismml_worker(tmp_path, file_type):
    path = _model(tmp_path / "pq2.gguf", file_type=file_type)
    route = auto_router.decide(auto_router.profile_model(str(path)), _engines(("llamacpp", "prismml")))
    assert route.engine == "prismml"


def test_stock_gguf_never_routes_to_prismml_when_it_is_the_only_engine(tmp_path, workers):
    stock = _model(tmp_path / "stock.gguf", file_type=4)
    r = auto_router.decide(auto_router.profile_model(str(stock)), _engines(("prismml",)))
    assert not r.engine
    assert any("prismml skipped" in why for why in r.reasons)


def test_ptq1_without_prismml_worker_fails_without_stock_fallback(tmp_path, workers, monkeypatch, capsys):
    ptq = _model(tmp_path / "ptq.gguf", file_type=143, nextn=1)
    monkeypatch.delenv("LS_PRISMML_BIN", raising=False)
    rc, out, err = _dry_run(capsys, "--model", str(ptq), "--draft-spec", "draft-mtp")
    assert rc == 1 and out is None
    assert "ls-worker-prismml" in err and "PTQ1_0" in err and "file_type=143" in err


def test_ptq1_with_draft_mtp_builds_the_real_prismml_worker_and_door_argv(tmp_path, workers, capsys,
                                                                          monkeypatch):
    # The test pins the legacy full offload (99), so budgeting must not apply:
    # a GPU host's real probe would budget the tiny fixture down to 0 layers.
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    ptq = _model(tmp_path / "bonsai-ptq1.gguf", file_type=143, nextn=1)
    rc, out, err = _dry_run(capsys, "--model", str(ptq), "--draft-spec", "draft-mtp")
    assert rc == 0, err
    (stage,) = out["plan"]["stages"]
    argv = stage["argv"]
    assert stage["engine"] == "prismml"
    assert argv[0] == workers["prism"]
    assert _flag(argv, "--layers") == "0:64"
    assert _flag(argv, "--n-ctx") == "8192"
    assert _flag(argv, "--n-gpu-layers") == "99"
    assert _flag(argv, "--draft-spec") == "draft-mtp"
    assert "--draft-model" not in argv

    door = out["door"]
    assert _flag(door, "--engine") == "prismml"
    assert "--managed-decode" in door and _flag(door, "--metacontroller") == "off"
    assert shlex.split(_flag(door, "--worker-cmd")) == argv
    assert out["native_candidates"] == []
    assert out["tokenizer"] is not None and out["tokenizer"][0] == workers["tokenizer"]


def test_stock_gguf_with_draft_mtp_stays_on_stock_llamacpp(tmp_path, workers, capsys):
    stock = _model(tmp_path / "stock-mtp.gguf", file_type=38, nextn=1)
    rc, out, err = _dry_run(capsys, "--model", str(stock), "--draft-spec", "draft-mtp")
    assert rc == 0, err
    (stage,) = out["plan"]["stages"]
    assert stage["engine"] == "llamacpp"
    assert stage["argv"][0] == workers["llama"]
    assert _flag(stage["argv"], "--draft-spec") == "draft-mtp"
    assert _flag(out["door"], "--engine") == "llamacpp"


@pytest.mark.parametrize("file_type", [38, 143])
def test_embedded_draft_mtp_needs_nextn_metadata(tmp_path, workers, capsys, file_type):
    plain = _model(tmp_path / "no-mtp.gguf", file_type=file_type, nextn=0)
    rc, out, err = _dry_run(capsys, "--model", str(plain), "--draft-spec", "draft-mtp")
    assert rc == 2 and out is None
    assert "NextN metadata" in err and "nextn_predict_layers" in err


def test_explicit_drafter_options_are_preserved_and_not_replaced_by_mtp(tmp_path, workers, capsys):
    ptq = _model(tmp_path / "ptq.gguf", file_type=143, nextn=0)
    rc, out, err = _dry_run(capsys, "--model", str(ptq), "--draft-spec", "ngram-simple")
    assert rc == 0, err
    argv = out["plan"]["stages"][0]["argv"]
    assert _flag(argv, "--draft-spec") == "ngram-simple"
    assert "draft-mtp" not in argv
    assert out["plan"]["stages"][0]["engine"] == "prismml"

    head = _model(tmp_path / "head.gguf", file_type=143, nextn=1)
    rc, out, err = _dry_run(capsys, "--model", str(ptq), "--draft-spec", "draft-mtp",
                            "--draft-model", str(head))
    assert rc == 0, err
    argv = out["plan"]["stages"][0]["argv"]
    assert _flag(argv, "--draft-spec") == "draft-mtp"
    assert _flag(argv, "--draft-model") == str(head)
    assert shlex.split(_flag(out["door"], "--worker-cmd")) == argv


def test_ptq1_without_draft_spec_routes_to_prismml_without_stock_servers(tmp_path, workers, capsys):
    ptq = _model(tmp_path / "ptq.gguf", file_type=143, nextn=1)
    rc, out, err = _dry_run(capsys, "--model", str(ptq))
    assert rc == 0, err
    assert out["plan"]["stages"][0]["engine"] == "prismml"
    assert out["native_candidates"] == []
