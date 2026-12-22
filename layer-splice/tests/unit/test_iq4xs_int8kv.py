"""Unit tests for IQ4_XS + q8_0 INT8 KV and Strata Q4 INT8 KV wiring."""

from __future__ import annotations

import argparse
import io
import json
import stat
import struct
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from layersplice import auto_router, persist_state, splice_cli


def _gguf_kv_str(key: str, value: str) -> bytes:
    kb = key.encode("utf-8")
    vb = value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _gguf_kv_u32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, value)


def _write_gguf(path: Path, *, arch: str = "qwen4exp", file_type: int | None = 30) -> Path:
    kvs = [
        _gguf_kv_str("general.architecture", arch),
        _gguf_kv_u32(f"{arch}.block_count", 40),
        _gguf_kv_u32(f"{arch}.embedding_length", 2048),
        _gguf_kv_u32(f"{arch}.attention.head_count", 16),
        _gguf_kv_u32(f"{arch}.attention.head_count_kv", 2),
        _gguf_kv_u32(f"{arch}.attention.key_length", 256),
        _gguf_kv_u32(f"{arch}.feed_forward_length", 512),
        _gguf_kv_u32(f"{arch}.vocab_size", 248320),
    ]
    if file_type is not None:
        kvs.append(_gguf_kv_u32("general.file_type", file_type))
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return path


def test_profile_gguf_detects_iq4_xs_header_and_filename_fallback(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "model-a.gguf", file_type=30)
    p = auto_router.profile_gguf(str(iq4))
    assert p.file_type == 30
    assert p.quant_name == "IQ4_XS"
    assert p.quant_bits == 4.25
    assert auto_router.is_iq4_xs(p)

    q4km = _write_gguf(tmp_path / "model-IQ4_XS-misnamed.gguf", file_type=15)
    p_q4 = auto_router.profile_gguf(str(q4km))
    assert p_q4.file_type == 15
    assert p_q4.quant_name == "Q4_K_M"
    assert not auto_router.is_iq4_xs(p_q4)

    fallback = _write_gguf(tmp_path / "Qwen4-35B-A3B-IQ4_XS.gguf", file_type=None)
    p_fb = auto_router.profile_gguf(str(fallback))
    assert p_fb.file_type == -1
    assert p_fb.quant_name == "IQ4_XS"
    assert auto_router.is_iq4_xs(p_fb)


def test_resolve_kv_cache_zero_flag_iq4_xs_and_overrides(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "qwen4-iq4_xs.gguf", file_type=30)
    prof = auto_router.profile_gguf(str(iq4))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)

    # Zero-flag IQ4_XS enables q8_0 INT8 KV on both worker and native llama-server arm.
    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(prof, route, argparse.Namespace())
    assert w_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    assert n_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"]
    assert meta == {"k": "q8_0", "v": "q8_0", "auto": True}

    # Explicit --kv fp16 opts out.
    w_fp16, n_fp16, meta_fp16 = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv="fp16", kv_int8=False, cache_type_k="", cache_type_v="")
    )
    assert w_fp16 == []
    assert n_fp16 == []
    assert meta_fp16 == {"k": "f16", "v": "f16", "auto": False}

    # Conflicting flags raise cleanly.
    with pytest.raises(ValueError, match="conflicts"):
        splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(kv="fp16", kv_int8=True))


def test_serve_dry_run_iq4_xs_wires_worker_managed_arm_and_native_reference(
    tmp_path: Path, monkeypatch
):
    iq4 = _write_gguf(tmp_path / "Qwen4-35B-IQ4_XS.gguf", file_type=30)
    fake_core = tmp_path / "splice-core"
    fake_core.write_text("#!/bin/sh\nexit 0\n")
    fake_core.chmod(0o755)
    fake_llama_srv = tmp_path / "llama-server"
    fake_llama_srv.write_text("#!/bin/sh\nexit 0\n")
    fake_llama_srv.chmod(0o755)

    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: str(fake_core))
    monkeypatch.setattr(splice_cli, "find_llama_server", lambda: str(fake_llama_srv))
    monkeypatch.setattr(splice_cli, "find_tokenizer", lambda: ("", ""))
    monkeypatch.setattr(
        auto_router,
        "probe_engines",
        lambda: {
            "llamacpp": {
                "spawnable": True,
                "kind": "bin",
                "verify": True,
                "kv_precisions": ("fp16", "int8"),
            }
        },
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = splice_cli.main([
            "serve",
            "--model", str(iq4),
            "--n-ctx", "245760",
            "--dry-run",
            "--no-persist-state",
        ])
    assert rc == 0
    doc = json.loads(buf.getvalue())
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}

    stage_argv = doc["plan"]["stages"][0]["argv"]
    assert "--cache-type-k" in stage_argv
    assert stage_argv[stage_argv.index("--cache-type-k") + 1] == "q8_0"
    assert stage_argv[stage_argv.index("--cache-type-v") + 1] == "q8_0"
    assert stage_argv[stage_argv.index("--n-ctx") + 1] == "245760"

    # Native llama-server reference matches KV precision and enables flash attention.
    assert doc["native_candidates"]
    native0 = doc["native_candidates"][0]
    assert native0[native0.index("--cache-type-k") + 1] == "q8_0"
    assert native0[native0.index("--cache-type-v") + 1] == "q8_0"
    assert native0[native0.index("--flash-attn") + 1] == "on"

    # Managed DFlash2 arm inherits the q8_0 KV flags from plan.
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    arm_args, arm_plan = splice_cli.managed_arm(
        argparse.Namespace(
            n_ctx=245760, spec_k=0, draft_spec="", draft_model="",
            chonk_cache_mib=None, metacontroller="online",
            mc_state="", router_state="", component_profile="",
            meta_trace="", meta_max_k=None,
        ),
        route,
        doc["plan"],
        "draft-dflash2",
        str(tmp_path / "dflash2-q8_0.gguf"),
    )
    managed_argv = arm_plan["stages"][0]["argv"]
    assert managed_argv[managed_argv.index("--cache-type-k") + 1] == "q8_0"
    assert managed_argv[managed_argv.index("--cache-type-v") + 1] == "q8_0"
    assert managed_argv[managed_argv.index("--draft-spec") + 1] == "draft-dflash2"
    assert arm_args.draft_spec == "draft-dflash2"


def test_strata_q4_kv_int8_capability_probe_and_refusal(tmp_path: Path):
    pack = tmp_path / "Qwen4-35B.strata"
    pack.write_bytes(b"STRATA\x00" + b"\x00" * 64)
    prof = auto_router.profile_strata(str(pack))
    route = auto_router.Route(mode="monolith", engine="strata-q4", verify=True)

    # Linked binary advertising int8 KV precision succeeds and emits --kv-int8.
    linked_int8 = tmp_path / "ls-worker-strata-q4-int8"
    linked_int8.write_text(
        "#!/bin/sh\n"
        "echo engine=strata\n"
        "echo 'engine_bind=linked (q4lite)'\n"
        "echo 'cap=verify supported'\n"
        "echo 'cap=kv_precision supported (fp16, int8)'\n"
    )
    linked_int8.chmod(stat.S_IRWXU)
    linked, verify, precs = auto_router._probe_bin_capability_details(str(linked_int8))
    assert linked is True
    assert verify is True
    assert precs == ("fp16", "int8")

    engines_ok = {"strata-q4": {"spawnable": True, "verify": True, "kv_precisions": precs}}
    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=True), engines=engines_ok
    )
    assert w_flags == ["--kv-int8"]
    assert n_flags == []
    assert meta == {"k": "int8", "v": "int8", "auto": False}

    # Older binary lacking cap=kv_precision int8 cleanly refuses --kv-int8 with fallback guidance.
    linked_fp16_only = tmp_path / "ls-worker-strata-q4-fp16"
    linked_fp16_only.write_text(
        "#!/bin/sh\n"
        "echo engine=strata\n"
        "echo 'engine_bind=linked (q4lite)'\n"
        "echo 'cap=verify supported'\n"
    )
    linked_fp16_only.chmod(stat.S_IRWXU)
    linked2, verify2, precs2 = auto_router._probe_bin_capability_details(str(linked_fp16_only))
    assert linked2 is True and verify2 is True and precs2 == ("fp16",)
    engines_old = {"strata-q4": {"spawnable": True, "verify": True, "kv_precisions": precs2}}
    with pytest.raises(ValueError, match="ls-worker-llamacpp"):
        splice_cli.resolve_kv_cache(
            prof, route, argparse.Namespace(kv_int8=True), engines=engines_old
        )

    # Asymmetric K/V is rejected cleanly on strata-q4.
    with pytest.raises(ValueError, match="symmetric"):
        splice_cli.resolve_kv_cache(
            prof,
            route,
            argparse.Namespace(kv_int8=False, kv="", cache_type_k="q8_0", cache_type_v="f16"),
            engines=engines_ok,
        )


def test_admission_path_separates_fp16_and_int8_kv(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "m.gguf", file_type=30)
    prof = auto_router.profile_gguf(str(iq4))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    env = {"SPLICE_STATE_DIR": str(tmp_path / "state")}
    base = argparse.Namespace(
        model=str(iq4), metacontroller="online", meta_max_k=None, spec_k=0,
        draft="", draft_spec="", draft_model="", draft_candidate=[],
        alt_target="", hot_experts=0, n_ctx=8192, splice_only=False,
        kv_int8=False, kv="", cache_type_k="", cache_type_v="",
    )
    q8 = argparse.Namespace(**{**vars(base), "cache_type_k": "q8_0", "cache_type_v": "q8_0"})
    assert persist_state.admission_path(prof, route, base, env=env) != persist_state.admission_path(
        prof, route, q8, env=env
    )


@pytest.mark.parametrize("stderr,want", [
    ("ls-worker-llamacpp: unknown arg", ("fp16",)),
    ("ls-worker-llamacpp: required: --model --session --layers lo:hi", ("fp16", "int8")),
])
def test_llama_worker_kv_probe(tmp_path: Path, stderr, want):
    worker = tmp_path / "ls-worker-llamacpp"
    worker.write_text(f"#!/bin/sh\necho '{stderr}' >&2\nexit 1\n")
    worker.chmod(stat.S_IRWXU)
    assert auto_router._probe_llama_kv(str(worker)) == want


def test_stale_llama_worker_serves_f16_on_zero_flag_and_refuses_explicit(tmp_path: Path, capsys):
    prof = auto_router.profile_gguf(str(_write_gguf(tmp_path / "m-IQ4_XS.gguf", file_type=30)))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    stale = {"llamacpp": {"kv_precisions": ("fp16",)}}
    worker, native, meta = splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(), stale)
    assert (worker, native) == ([], [])
    assert meta == {"k": "f16", "v": "f16", "auto": False}
    assert "rebuild" in capsys.readouterr().err
    with pytest.raises(ValueError, match="rebuild"):
        splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(kv_int8=True), stale)
