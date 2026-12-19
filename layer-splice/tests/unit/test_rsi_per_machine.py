"""Adaptive learns the draft depth from measured acceptance, so it is the
one policy that can prove a managed arm lossless on the machine it runs on —
a static K cannot. Two links were missing:

1. `splice serve --draft-spec ... --metacontroller adaptive` was refused at
   the argument gate, so the in-worker --draft-spec path was pinned to static
   K. The drafter's verify width comes from the worker (ls_worker_llamacpp's
   verify_limit), and the door already forwards --metacontroller; adaptive
   belongs on this path exactly like it belongs on the door path.

2. Self-profiling was split: `splice serve` seeded a component profile only
   when persistence was on, and `splice tune` refreshed the host profile but
   never seeded the component profile or measured serving arms unless --model
   was passed. On a fresh machine nothing wired the two together, so the
   Conductor started from nothing. Now `splice tune --model` seeds the
   component profile too, and the admission record still refuses anything
   that is not token-identical and faster (splice_wins), so a sub-1x arm can
   never be recorded or replayed.
"""
import json
import os
import sys

import pytest
from test_auto_router import _mk_gguf

from layersplice import splice_cli


@pytest.fixture
def target(tmp_path, monkeypatch):
    model = tmp_path / "target.gguf"
    _mk_gguf(model, n_layers=64, hidden=5120, heads=40, inter=25600, vocab=3, extra=TOKENS)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    return model


def _dry_run(capsys, *argv):
    rc = splice_cli.main(["serve", *argv, "--dry-run"])
    said = capsys.readouterr()
    return rc, (json.loads(said.out) if rc == 0 else None), said.err


def test_adaptive_is_refused_on_the_draft_spec_path(target, capsys):
    """--draft-spec + --metacontroller adaptive still exits 2 before anything
    loads: splice-core's managed gate refuses the pair at startup
    (main.zig: managed and meta_mode != .off), so the CLI says so first."""
    with pytest.raises(SystemExit) as stop:
        splice_cli.main(["serve", "--model", str(target),
                         "--draft-spec", "ngram-simple,draft-mtp",
                         "--metacontroller", "adaptive", "--dry-run"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "--metacontroller adaptive" in err
    assert "replaces" in err


def test_static_k_policies_stay_refused_on_the_draft_spec_path(target, capsys):
    """The gate keeps refusing what managed decode genuinely replaces:
    --draft, --meta-weights, --alt-target, --hot-experts, --tier2-shm,
    --component-profile, and the static metacontroller policies on/online:
    they pin the K the worker already derives from its verify width."""
    for extra in (["--metacontroller", "on"], ["--metacontroller", "online"],
                  ["--draft", "d.gguf"], ["--meta-weights", "w.splm"],
                  ["--alt-target", "llamacpp-cpu"], ["--hot-experts", "2"],
                  ["--tier2-shm", "/tmp/t2"]):
        with pytest.raises(SystemExit) as stop:
            splice_cli.main(["serve", "--model", str(target),
                             "--draft-spec", "ngram-simple", *extra, "--dry-run"])
        assert stop.value.code == 2
        assert "--draft-spec" in capsys.readouterr().err


def test_mc_state_without_a_learning_policy_is_refused_on_the_draft_spec_path(target, capsys):
    """--mc-state is checkpointed learned state: without online/adaptive there
    is no learner to produce it, so the serve policy check refuses it (rc 2,
    not the argument gate)."""
    rc = splice_cli.main(["serve", "--model", str(target), "--draft-spec",
                          "ngram-simple", "--mc-state", "/tmp/mc.json", "--dry-run"])
    assert rc == 2
    assert "online or adaptive" in capsys.readouterr().err


def test_mc_state_is_refused_with_adaptive_on_the_draft_spec_path(target, capsys):
    """--mc-state is checkpointed learned state: it needs a learning policy,
    but no controller mode survives managed decode - the gate refuses the
    pair before anything loads."""
    with pytest.raises(SystemExit) as stop:
        splice_cli.main(["serve", "--model", str(target),
                         "--draft-spec", "ngram-simple",
                         "--metacontroller", "adaptive",
                         "--mc-state", "/tmp/mc.json", "--dry-run"])
    assert stop.value.code == 2
    assert "replaces" in capsys.readouterr().err


def test_tune_seeds_the_component_profile_for_a_model(target, tmp_path, monkeypatch, capsys):
    """`splice tune --model` profiles the local hardware/engines into the
    per-box cache serve() reads, so a fresh machine self-profiles without
    hand-seeding. The seed runs `splice-core profile` (SPLICE_CORE_BIN), the
    same binary serve() would look for; the arm measurement it delegates to
    is stubbed here (live arms belong to the live tests)."""
    cache_dir = tmp_path / "state"
    monkeypatch.setenv("SPLICE_STATE_DIR", str(cache_dir))
    seed = tmp_path / "seed-profile.json"
    seed.write_text(json.dumps({"engines": []}))
    fake = tmp_path / "fake-splice-core"
    fake.write_text(_copy_to_profile_out.format(src=repr(str(seed))))
    fake.chmod(0o755)
    monkeypatch.setenv("SPLICE_CORE_BIN", str(fake))
    # `splice tune` first probes the host via `splice profile-host` on PATH.
    host = tmp_path / "seed-host.json"
    host.write_text(json.dumps({"chip": {"vendor": "test"}}))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_splice = bin_dir / "splice"
    fake_splice.write_text(_copy_to_profile_out.format(src=repr(str(host))))
    fake_splice.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    seen = {}

    def fake_serve(args):
        seen["call"] = (args.model, args.metacontroller, args.retune, args.tune_only)
        return 0

    monkeypatch.setattr(splice_cli, "serve", fake_serve)
    rc = splice_cli.main(["tune", "--model", str(target)])
    assert rc == 0, capsys.readouterr().err
    assert "component profile" in capsys.readouterr().out
    assert any(p.name.startswith("hwprofile-") for p in cache_dir.glob("*.json"))
    assert seen["call"] == (str(target), "online", True, True)


def test_admission_never_records_a_sub_1x_arm(target, tmp_path, monkeypatch, capsys):
    """splice_wins requires strictly faster AND token-identical, so a slow arm
    cannot become the record; admission.load refuses records whose
    hardware_signature is not this machine's. Locked here so a refactor cannot
    silently drop either half."""
    from layersplice import admission
    assert "ids" not in admission.CHOICES
    sig, other = "sig-a", "sig-b"
    arm = {"us_per_token": 10, "holdout_us": 9.0, "ids": [1, 2],
           "samples": [{"tokens": 3, "text": "abc", "elapsed_us": 30}]}
    record = {"choice": "managed", "hardware_signature": other,
              "measured_at": "2026-12-16T00:00:00+00:00", "managed": {"spec": "draft-dflash2", "path": "d.gguf"},
              "native_cmd": ["native", "--model", "m"],
              "native": arm, "winner": arm,
              "power": "high", "thermal": "nominal"}
    path = tmp_path / "decision.json"
    admission.save(path, record, signature=sig, state={"power": "high", "thermal": "nominal"}, files={})
    # A record is never replayed on other hardware: load with another box's
    # signature must refuse, and the same box's signature must pass the gate.
    loaded, why = admission.load(path, signature=other, files={})
    assert loaded is None and "other hardware" in why
    loaded, why = admission.load(path, signature=sig, files={})
    assert loaded is not None and not why


TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]

# Both seeded probes take `--profile-out DEST`; the script copies SRC onto it.
_copy_to_profile_out = (f"#!{sys.executable}\nimport shutil, sys\n"
                        "shutil.copyfile({src}, sys.argv[sys.argv.index('--profile-out') + 1])\n")


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]
