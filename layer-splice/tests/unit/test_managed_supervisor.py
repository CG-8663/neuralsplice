"""`splice-door serve --draft-spec/--draft-model`: the supervisor's side of
managed decode. The worker hosts the drafter (ls_managed.h) and the door
drives one MANAGED record per round (--managed-decode); this file pins the
command lines the supervisor builds for both, and what it refuses."""
import json
import re
import sys

import pytest
from test_auto_router import _mk_gguf

from layersplice import splice_cli

TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
# The 72-slot Nano hybrid layout (release_models.NANO_PATTERN); llama.cpp
# fuses [-E] into the preceding mixer, so a GGUF carries 40 blocks, one per
# mixer, plus one appended NextN block per nextn layer.
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _mk_nemochonk(path, nextn, extra=TOKENS):
    """A NemoChonk GGUF whose per-layer vectors match release_models.gguf_fields."""
    blocks = re.findall(r"[M*][-E]?", NANO_PATTERN) + ["*E"] * nextn
    _mk_gguf(path, "nemochonk", len(blocks), 3072, 262144, 512, 10, 16,
             [int("*" in b) for b in blocks], [12288 if "-" in b else 0 for b in blocks],
             [("nemochonk.nextn_predict_layers", 4, nextn), ("nemochonk.attention.key_length", 4, 256),
              ("nemochonk.expert_feed_forward_length", 4, [4096 if "E" in b else 0 for b in blocks]),
              ("nemochonk.moe_latent_size", 4, 768), ("nemochonk.expert_shared_count", 4, 1),
              ("nemochonk.attention.indexer.top_k", 4, 2048), ("general.file_type", 4, 38), *extra])


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A dense 64-layer GGUF with a same-vocab draft beside it: without
    --draft-spec this pair routes to the two-worker specsplit."""
    model, draft = tmp_path / "target.gguf", tmp_path / "draft.gguf"
    _mk_gguf(model, n_layers=64, hidden=5120, heads=40, inter=25600, vocab=3, extra=TOKENS)
    _mk_gguf(draft, vocab=3, extra=TOKENS)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    return model


def _dry_run(capsys, *argv):
    rc = splice_cli.main(["serve", *argv, "--dry-run"])
    said = capsys.readouterr()
    return rc, (json.loads(said.out) if rc == 0 else None), said.err


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_draft_spec_starts_one_worker_with_the_drafter_and_a_managed_door(target, capsys):
    model = target.with_name("target-mtp.gguf")
    _mk_gguf(model, n_layers=65, hidden=5120, heads=40, inter=25600, vocab=3,
             extra=[*TOKENS, ("qwen3.nextn_predict_layers", 4, 1)])
    rc, out, err = _dry_run(capsys, "--model", str(model), "--draft-spec", "ngram-simple,draft-mtp")
    assert rc == 0
    (stage,) = out["plan"]["stages"]  # the draft GGUF beside the target is not spawned as a second worker
    assert _flag(stage["argv"], "--draft-spec") == "ngram-simple,draft-mtp"
    assert "--draft-model" not in stage["argv"]
    door = out["door"]
    assert "--managed-decode" in door
    assert _flag(door, "--metacontroller") == "off"
    assert not {"--drafter", "--spec-k", "--alt-target", "--meta-weights", "--mc-state"} & set(door)
    # The door respawns the worker from this line: the drafter must survive a respawn.
    assert "--draft-spec ngram-simple,draft-mtp" in _flag(door, "--worker-cmd")
    # An explicit door contract: no stock llama-server may take the port.
    assert out["native_candidates"] == []
    assert "managed decode" in err


def test_draft_model_and_depth_reach_the_worker_and_the_door(target, capsys):
    draft = target.with_name("draft.gguf")
    rc, out, _ = _dry_run(capsys, "--model", str(target), "--draft-spec", "draft-simple",
                          "--draft-model", str(draft), "--spec-k", "3")
    assert rc == 0
    argv = out["plan"]["stages"][0]["argv"]
    assert (_flag(argv, "--draft-spec"), _flag(argv, "--draft-model")) == ("draft-simple", str(draft))
    assert _flag(out["door"], "--spec-k") == "3"


@pytest.fixture
def chonk(target):
    head = target.with_name("mtp.gguf")
    _mk_nemochonk(target, nextn=0)
    _mk_nemochonk(head, nextn=1)
    return ["--model", str(target), "--draft-model", str(head), "--chonk-cache-mib", "4096"]


def test_chonk_limits_managed_rounds_and_respawns_with_cache(chonk, capsys, monkeypatch):
    # The pinned expectation is n-gpu-layers > 0 (legacy full offload): budgeting
    # must not apply, or a GPU host's real probe budgets the fixture down to 0.
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    rc, out, err = _dry_run(capsys, *chonk)
    assert rc == 0, err
    (stage,) = out["plan"]["stages"]
    argv = stage["argv"]
    assert _flag(argv, "--draft-spec") == "draft-mtp" and _flag(argv, "--draft-model") == chonk[3]
    assert _flag(argv, "--chonk-cache-mib") == "4096" and int(_flag(argv, "--n-gpu-layers")) > 0
    assert "--chonk-cache-mib 4096" in _flag(out["door"], "--worker-cmd")
    assert "--managed-decode" in out["door"] and _flag(out["door"], "--spec-k") == "2"
    assert not out["native_candidates"]


@pytest.mark.parametrize("extra", [
    ["--chonk-cache-mib", "0"], ["--chonk-cache-mib", "-1"], ["--chonk-cache-mib", str(1 << 50)],
    ["--n-ctx", "258"], ["--spec-k", "3"], ["--draft-spec", "draft-simple"], ["--draft-model", ""],
    ["--hot-experts", "2"], ["--alt-target", "other.gguf"],
])
def test_chonk_refuses_incompatible_settings(chonk, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        _dry_run(capsys, *chonk, *extra)
    assert exc.value.code == 2


def test_chonk_refuses_wrong_trunk_and_head(chonk, capsys, target):
    rc, _, err = _dry_run(capsys, *chonk, "--draft-model", str(target))
    assert rc == 2 and "matching NemoChonk MTP" in err
    rc, _, err = _dry_run(capsys, *chonk, "--model", str(target.with_name("draft.gguf")))
    assert rc == 2 and "NemoChonk trunk" in err


def test_chonk_refuses_truncated_head(chonk, capsys, tmp_path):
    (tmp_path / "mtp.gguf").write_bytes(b"GGUF")
    rc, _, err = _dry_run(capsys, *chonk)
    assert rc == 2 and "invalid --draft-model" in err


def test_chonk_never_falls_back_to_cpu(chonk, capsys, monkeypatch):
    engines = splice_cli.auto_router.probe_engines()
    monkeypatch.setattr(splice_cli.auto_router, "probe_engines", lambda: {"llamacpp-cpu": engines["llamacpp-cpu"]})
    rc, _, err = _dry_run(capsys, *chonk)
    assert rc == 2 and "one GPU worker" in err


def test_without_draft_spec_nothing_changes(target, capsys):
    rc, out, _ = _dry_run(capsys, "--model", str(target))
    assert rc == 0
    assert "--managed-decode" not in out["door"]
    assert _flag(out["door"], "--metacontroller") == "adaptive"  # the default with a draft model
    assert len(out["plan"]["stages"]) == 2  # specsplit with the discovered draft
    assert not any("--draft-spec" in stage["argv"] for stage in out["plan"]["stages"])


def test_the_adaptive_default_takes_a_state_path_and_yields_to_learned_weights(target, capsys, tmp_path):
    state = tmp_path / "reflex.json"
    rc, out, _ = _dry_run(capsys, "--model", str(target), "--mc-state", str(state))
    assert rc == 0
    assert (_flag(out["door"], "--metacontroller"), _flag(out["door"], "--mc-state")) == ("adaptive", str(state))
    # Named SPLM weights mean the operator chose the on policy's learned head.
    rc, out, _ = _dry_run(capsys, "--model", str(target), "--meta-weights", str(tmp_path / "w.splm"))
    assert rc == 0
    assert _flag(out["door"], "--metacontroller") == "on"


@pytest.mark.parametrize("extra", [
    ["--metacontroller", "on"],
    ["--metacontroller", "online"],
    ["--draft", "draft.gguf"],
    ["--meta-weights", "w.splm"],
    ["--alt-target", "llamacpp-cpu"],
    ["--hot-experts", "2"],
    ["--tier2-shm", "/tmp/t2"],
])
def test_draft_spec_refuses_what_the_managed_door_replaces(target, capsys, extra):
    with pytest.raises(SystemExit) as stop:
        splice_cli.main(["serve", "--model", str(target), "--draft-spec", "ngram-simple", *extra, "--dry-run"])
    assert stop.value.code == 2
    assert "--draft-spec" in capsys.readouterr().err


def test_a_missing_draft_model_is_refused_before_anything_starts(target, capsys):
    rc, _, err = _dry_run(capsys, "--model", str(target), "--draft-model", str(target.with_name("gone.gguf")))
    assert rc == 2
    assert "gone.gguf" in err


@pytest.mark.parametrize("flags, seconds", [
    ([], 120),  # --ready-wait's default (LS_PLE_PREWARM=off pinned below)
    (["--ready-wait", "300"], 300),
    (["--ready-wait", "300", "--respawn-wait", "45"], 45),
])
@pytest.mark.parametrize("managed", [["--draft-spec", "ngram-simple"], []])
def test_a_replacement_worker_gets_the_first_workers_ready_budget(target, capsys, monkeypatch, managed, flags, seconds):
    # A request that outruns --timeout makes the door kill and restart the worker. The restart
    # reloads the model and, with a drafter, reruns its admission probe: on a loaded host the
    # first worker took 34 s of its 120 s, and both replacements were killed at the old 30 s cap.
    monkeypatch.setenv("LS_PLE_PREWARM", "off")
    rc, out, _ = _dry_run(capsys, "--model", str(target), *managed, *flags)
    assert rc == 0
    assert float(_flag(out["door"], "--respawn-wait")) == seconds


@pytest.mark.parametrize("pw, seconds", [
    (None, 120.0), ("detached", 120.0), ("3", 120.0), ("background", 120.0),
    ("populate", 300.0), ("2", 300.0),
    ("willneed", 120.0), ("1", 120.0), ("off", 120.0), ("0", 120.0), ("none", 120.0),
])
def test_prewarm_populate_extends_the_default_ready_budget(target, capsys, monkeypatch, pw, seconds):
    # ple_prewarm=2 faults the lazy PLE table synchronously during model load
    # (98-151 s cold): only that explicit mode extends the default ready
    # budget. The worker default is off; detached populates in the background
    # so readiness does not wait for it either.
    if pw is None:
        monkeypatch.delenv("LS_PLE_PREWARM", raising=False)
    else:
        monkeypatch.setenv("LS_PLE_PREWARM", pw)
    rc, out, _ = _dry_run(capsys, "--model", str(target))
    assert rc == 0
    assert float(_flag(out["door"], "--respawn-wait")) == seconds


def test_an_explicit_ready_wait_beats_the_prewarm_floor(target, capsys, monkeypatch):
    monkeypatch.delenv("LS_PLE_PREWARM", raising=False)
    rc, out, _ = _dry_run(capsys, "--model", str(target), "--ready-wait", "60")
    assert rc == 0
    assert float(_flag(out["door"], "--respawn-wait")) == 60.0


def test_draft_spec_needs_the_whole_model_on_one_llamacpp_worker(target, capsys):
    # A budget below the weights forces a layer-range split, which has no single worker to host the drafter.
    rc, _, err = _dry_run(capsys, "--model", str(target), "--draft-spec", "ngram-simple", "--budget-gb", "0.00000001")
    assert rc == 2
    assert "one llama.cpp worker" in err
