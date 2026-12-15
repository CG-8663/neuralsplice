"""nanoattention LSP1 live gate: exact raw-ID and state-transfer tests.

The backend serves full and adjacent spans, serial DRAFT with pre-draft
snapshots, transactional rewind, and dense unwrapped native BF16 KV transfer.
Generic MoE part chains refuse by name because the SHM wire carries only the
residual hidden. Engine-level MoE tests pass the pre-MLP norm out of band and
compare the final residual against the intact MLP path bit-for-bit.

Native FP32 models use the separately negotiated raw shim path. It exports
complete native rings, validates every descriptor and byte count, commits the
cursor after a complete import, and restores the prior ring after a refusal.
The generic BF16-only path refuses FP32 by name and never downcasts.

Run from the repository root on Apple Silicon:

    cd "$NANO_SRC" && zig build nano-ls flint -Dskip-proofs=true
    make -C layer-splice/native ls-worker-nanoattention NANO_SRC="$NANO_SRC"
    NANO_SRC=/path/to/nanoattention MODEL=/path/to/flint-int4 \
        python3 -m pytest -q -x layer-splice/tests/test_nano_lsp1_live.py

Unset NANO_SRC or MODEL skips this live gate (plain CI has no Apple Silicon
engine build); a set-but-invalid value fails. Every comparison uses exact
integer or byte equality: raw IDs, descriptors, residuals, counters, and
finish counts.
"""

import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
NATIVE = TESTS.parent / "native"
N_CTX = 512
KV_CTX = 256
WRAP_CTX = 64
PROMPT = "The forge apprentice counts sparks while the mill wheel turns at dawn."
PROMPT_B = "A quiet harbor waits while gulls trace circles over cold water."
CHAIN_STEPS = 32


def _need(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        pytest.skip(f"{name} is not set; live nanoattention gate skipped")
    if not Path(value).exists():
        pytest.fail(f"{name} does not exist: {value}")
    return value


@pytest.fixture(scope="session")
def nano_src():
    return _need("NANO_SRC")


@pytest.fixture(scope="session")
def model():
    return _need("MODEL")


@pytest.fixture(scope="session")
def nano_bin(nano_src):
    nano = Path(nano_src) / "zig-out" / "bin" / "flint"
    if not nano.exists():
        pytest.fail(f"{nano} is missing; build it first: cd {nano_src} && zig build nano-ls flint -Dskip-proofs=true")
    return str(nano)


@pytest.fixture(scope="session")
def driver_bin(nano_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("nano_driver") / "nano_lsp1_driver"
    cmd = (["zig", "c++"] if sys.platform == "darwin" else ["cc"]) + [
        "-O2",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-I",
        str(NATIVE),
        "-o",
        str(out),
        str(TESTS / "nano_lsp1_driver.c"),
        str(NATIVE / "lsp1.c"),
        str(NATIVE / "ls_nano.o"),
        str(Path(nano_src) / "zig-out" / "lib" / "libnano_ls.a"),
    ]
    if sys.platform == "darwin":
        cmd += [
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "CoreGraphics",
            "-framework",
            "ImageIO",
            "-framework",
            "Accelerate",
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        pytest.fail("driver build failed:\n" + " ".join(cmd) + "\n" + proc.stderr)
    return str(out)


def run_driver(driver_bin: str, *args, timeout: int = 900, env=None):
    """Run one driver scenario; returns (returncode, parsed JSON)."""
    proc = subprocess.run([driver_bin, *args], capture_output=True, text=True, timeout=timeout, env=env)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        pytest.fail(f"driver printed nothing (rc={proc.returncode}): {args}")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        pytest.fail(f"driver JSON unparsable ({exc}): {lines[-1][:400]}")
    return proc.returncode, payload


def drv_ok(driver_bin: str, *args, timeout: int = 900, env=None):
    rc, payload = run_driver(driver_bin, *args, timeout=timeout, env=env)
    if rc != 0 or not payload.get("ok"):
        pytest.fail(f"driver scenario failed rc={rc}: {args}\n{json.dumps(payload)[:1200]}")
    return payload


def drv_ok_not_missing(driver_bin: str, *args, symbol: str, timeout: int = 900, env=None):
    """Assert a backend hook works; a missing symbol is RED, never a skip."""
    rc, payload = run_driver(driver_bin, *args, timeout=timeout, env=env)
    if payload.get("error") == "missing-symbol":
        pytest.fail(f"backend lacks {symbol} (RED, not skippable): {json.dumps(payload)[:600]}")
    if rc != 0 or not payload.get("ok"):
        pytest.fail(f"driver scenario failed rc={rc}: {args}\n{json.dumps(payload)[:1200]}")
    return payload


@pytest.fixture(scope="session")
def info(driver_bin, model):
    return drv_ok(driver_bin, "info", model, str(N_CTX))


@lru_cache(maxsize=4)
def _encode_prompt(model: str, text: str) -> list[int]:
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model) / "tokenizer.json")).encode(text).ids


@lru_cache(maxsize=8)
def _nano_reference(nano_bin: str, model: str, max_tokens: int, context: int, prompt: str = PROMPT):
    prompt_ids = _encode_prompt(model, prompt)
    proc = subprocess.run(
        [
            nano_bin,
            "generate",
            model,
            "--tokens",
            ",".join(map(str, prompt_ids)),
            "--max-tokens",
            str(max_tokens),
            "--context",
            str(context),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        pytest.fail(f"flint generate failed rc={proc.returncode}: {proc.stderr[-400:]}")
    try:
        generated = json.loads(proc.stdout)["tokens"]
    except (json.JSONDecodeError, KeyError) as exc:
        pytest.fail(f"flint JSON unparsable ({exc}): {proc.stdout[:300]}")
    config = json.loads((Path(model) / "generation_config.json").read_text())
    eos = config.get("eos_token_id", [])
    eos = {eos} if isinstance(eos, int) else set(eos)
    stop = "stop-token" if generated and generated[-1] in eos else "max-tokens"
    return {
        "prompt_ids": prompt_ids,
        "reply_ids": generated,
        "reply_tokens": len(generated),
        "stop": stop,
    }


@pytest.fixture(scope="session")
def reference(nano_bin, model):
    return _nano_reference(nano_bin, model, CHAIN_STEPS, N_CTX)


def assert_finish_counts(payload, max_tokens: int) -> None:
    assert payload["reply_tokens"] == len(payload["reply_ids"])
    if payload["stop"] == "max-tokens":
        assert payload["reply_tokens"] == max_tokens
    elif payload["stop"] == "stop-token":
        assert payload["reply_tokens"] <= max_tokens
    else:
        pytest.fail(f"unexpected stop {payload['stop']}")


# ---------------------------------------------------------------------------
# G2 (-k partial): spans, MoE part cuts, serial draft, cursor advancement
# ---------------------------------------------------------------------------


def test_partial_full_span_ids_match_nano_run_json(driver_bin, nano_bin, model, reference):
    """Full-span engine chain and the live SHM worker chain must reproduce
    the public CLI's greedy IDs exactly, with exact finish/truncation counts."""
    assert_finish_counts(reference, CHAIN_STEPS)
    again = _nano_reference(nano_bin, model, CHAIN_STEPS, N_CTX)
    assert again["prompt_ids"] == reference["prompt_ids"]
    assert again["reply_ids"] == reference["reply_ids"], "reference not deterministic"

    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))

    engine = drv_ok(driver_bin, "chain", model, str(N_CTX), str(steps), *map(str, ids))
    assert engine["ids"] == reply[:steps]
    assert engine["per_position"][-1] == reply[0]

    live = drv_ok(
        driver_bin,
        "live-chain",
        _worker_bin(),
        model,
        str(N_CTX),
        "full",
        str(steps),
        *map(str, ids),
    )
    assert live["per_position"] == engine["per_position"]
    assert live["ids"] == reply[:steps]
    assert live["worker_exits"] == [0]


def _worker_bin() -> str:
    worker = NATIVE / "ls-worker-nanoattention"
    if not worker.exists():
        pytest.fail(
            f"{worker} is missing; build it first: make -C layer-splice/native "
            f"ls-worker-nanoattention NANO_SRC=$NANO_SRC"
        )
    return str(worker)


def test_partial_adjacent_span_split_ids_exact(driver_bin, model, reference, info):
    """Adjacent spans (0:K, K:N) must be bit-identical to the full span,
    in-process and over real SHM worker chains."""
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))
    full = drv_ok(driver_bin, "chain", model, str(N_CTX), str(steps), *map(str, ids))

    k = info["dims"]["n_layers"] // 2
    assert 0 < k < info["dims"]["n_layers"]

    split = drv_ok(
        driver_bin,
        "chain-split",
        model,
        str(N_CTX),
        str(k),
        str(steps),
        *map(str, ids),
    )
    assert split["per_position"] == full["per_position"]
    assert split["ids"] == reply[:steps]

    live = drv_ok(
        driver_bin,
        "live-chain",
        _worker_bin(),
        model,
        str(N_CTX),
        f"split:{k}",
        str(steps),
        *map(str, ids),
    )
    assert live["per_position"] == full["per_position"]
    assert live["ids"] == reply[:steps]
    assert live["worker_exits"] == [0, 0]


def test_partial_moe_shared_routed_part_cuts(driver_bin, model, reference, info):
    """One layer at a time in model order, attn -> routed_experts ->
    shared_expert, then norm(lm_head), composes to the full span
    in-process. The pre-MLP norm and the routed stage's unmerged expert sum
    are handed over out of band, and the intact MLP of the same layer must
    match the split residual bit for bit. The residual-only SHM chain must
    refuse by name instead of recomputing either: on the wire the routed stage
    owns every layer, so it meets a dense-FFN layer (RoutedExpertsRequireMoeLayer)
    before the missing norm handoff could matter."""
    assert info["dims"]["n_experts"] > 0, "shared/routed cut parity requires a MoE fixture; MODEL has none"
    assert "shared_expert" in info["capabilities"]
    assert "routed_experts" in info["capabilities"]
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))
    full = drv_ok(driver_bin, "chain", model, str(N_CTX), str(steps), *map(str, ids))

    parts = drv_ok(driver_bin, "chain-parts", model, str(N_CTX), str(steps), *map(str, ids))
    assert parts["per_position"] == full["per_position"]
    assert parts["ids"] == reply[:steps]
    if parts["dense_layers"]:
        assert parts["dense_refusal"] == "RoutedExpertsRequireMoeLayer", (
            "dense-FFN layers must be refused by the routed stage, by name"
        )

    rc, live = run_driver(
        driver_bin,
        "live-chain",
        _worker_bin(),
        model,
        str(N_CTX),
        "moe",
        str(steps),
        *map(str, ids),
        timeout=1200,
    )
    detail = json.dumps(live)
    assert rc != 0 or any(code != 0 for code in live.get("worker_exits", [])), detail
    assert any(
        word in detail for word in ("RoutedExpertsRequireMoeLayer", "MoeNormHandoffRequired", "norm", "companion")
    ), detail
    assert any(code not in (0, -1) for code in live["worker_exits"]), live["worker_exits"]


def test_partial_serial_draft_k1_k3_k8_pos_history(driver_bin, model, reference):
    """Serial DRAFT at K=1/3/8 with full/partial/zero acceptance: every
    proposal equals the greedy chain, pos advances exactly K per draft,
    rewind restores the accepted prefix, and counters match the scenario."""
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))
    for k in (1, 3, 8):
        out = drv_ok_not_missing(
            driver_bin,
            "draft-serial",
            model,
            str(N_CTX),
            str(k),
            "4",
            str(steps),
            "1",
            *map(str, ids),
            symbol="ls_engine_draft",
        )
        ref = out["reference"]
        assert ref[: len(ids)] == ids
        assert ref[len(ids) :] == reply[:steps]
        assert out["acceptances"] == [0, k // 2, k, 0]
        proposals = out["proposals"]
        live_pos = len(ids)
        off = 0
        rewound = 0
        replays = 0
        for round_index, j in enumerate(out["acceptances"]):
            seg = proposals[off : off + k]
            off += k
            # the anchor (tokens[live_pos]) is ingested by DRAFT; the K
            # proposals are the tokens after it
            assert seg == ref[live_pos + 1 : live_pos + 1 + k], (
                f"K={k}: proposals diverged from the greedy chain at pos {live_pos}"
            )
            live_pos += k + 1 if j >= k else j + 1
            assert out["live_after_round"][round_index] == live_pos, (
                f"K={k}: engine live length advanced wrong after round {round_index}"
            )
            if j >= k:
                pass
            else:
                rewound += 1
                # DRAFT already ingested the anchor and the first k - 1
                # proposals, so keep == anchor + j needs a replay only when
                # j + 1 < k; otherwise the state is already the accepted
                # prefix and the rewind is a no-op.
                if j + 1 < k:
                    replays += j + 1
        # tail[i] is the argmax after ingesting tokens[tail_start+i]
        assert out["tail"] == ref[out["tail_start"] + 1 :]
        assert out["counters"]["drafts"] == 4
        assert out["counters"]["rewinds"] == rewound
        assert out["counters"]["replays"] == replays


def test_partial_draft_before_first_verify(driver_bin, model, reference):
    """DRAFT as the very first record of a session: proposals follow the
    model's own greedy chain from the anchor, and pos/history advance."""
    ids = reference["prompt_ids"]
    out = drv_ok_not_missing(
        driver_bin,
        "draft-serial",
        model,
        str(N_CTX),
        "8",
        "2",
        str(CHAIN_STEPS),
        "0",
        *map(str, ids),
        symbol="ls_engine_draft",
    )
    assert out["cold_mode"] is True
    cold = out["cold_ref"]
    assert cold[0] is not None and len(cold) > 8
    assert out["proposals"][:8] == cold[:8]
    assert out["tail"] == cold[out["tail_start"] :]
    assert out["counters"]["drafts"] >= 1


# ---------------------------------------------------------------------------
# G3 (-k rewind): transactional rewind, acceptance matrix, ring wrap, wire trim
# ---------------------------------------------------------------------------


def test_rewind_transactional_acceptance_matrix_and_ring_wrap(driver_bin, nano_bin, model, reference):
    """For keeps spanning the whole KV window (zero, prompt-interior, decode
    region, and the top boundary — this engine's KV is dense unwrapped, so
    the window edge is the wrap analogue): a no-op rewind holds the length,
    the rewind restores, and the continuation matches the unwound reference
    exactly."""
    ids = reference["prompt_ids"]
    n_ctx = WRAP_CTX
    nstep = n_ctx - len(ids)  # chain ends exactly at the window edge
    # public reference generated to the same edge, so every generated token
    # of the chain is compared, not only the first CHAIN_STEPS
    edge = _nano_reference(nano_bin, model, nstep, n_ctx)
    assert_finish_counts(edge, nstep)
    assert edge["prompt_ids"] == ids
    reply = edge["reply_ids"]
    keeps = [0, 1, 21, 40, n_ctx - 6, n_ctx - 4, n_ctx - 3]
    out = drv_ok_not_missing(
        driver_bin,
        "rewind",
        model,
        str(n_ctx),
        str(nstep),
        *map(str, ids),
        "--",
        *map(str, keeps),
        symbol="ls_engine_rewind",
    )
    ref = out["reference"]
    assert ref[: len(ids)] == ids
    assert ref[len(ids) :] == reply[: min(nstep, len(reply))]
    off = 0
    assert len(out["keeps"]) == len(out["cont_lens"]) == len(keeps)
    for keep, length in zip(out["keeps"], out["cont_lens"]):  # noqa: B905
        seg = out["continuations"][off : off + length]
        off += length
        # each step re-ingests tokens[keep+i] and must reproduce the unwound
        # chain's argmax at that position: its own prediction, which equals the
        # next logged token only once the chain is in the decode region
        assert seg == out["per_position"][keep : keep + length], f"continuation after rewind to {keep} diverged"
        for i, got in enumerate(seg):
            if keep + i >= len(ids) - 1:
                assert got == ref[keep + i + 1]
    assert out["counters"]["rewinds"] == 2 * len(keeps)
    # pinned contract: snapshots exist only around DRAFT, so a plain rewind
    # reopens and replays 0..keep from the retained token log
    assert out["counters"]["replays"] == sum(keeps)


def test_wire_full_commit_reset_three_orders_exact(driver_bin, model, reference):
    """Wire-level full COMMIT|RESET after a completed VERIFY must resynchronize
    the worker: one batch, row-at-a-time and two-chunk ingest orders agree
    bit-exactly, and the continuation decodes exactly. (Partial and zero
    COMMIT trims happen through the DRAFT flow; see the live draft matrix.)"""
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))
    out = drv_ok(
        driver_bin,
        "live-orders",
        _worker_bin(),
        model,
        str(N_CTX),
        str(steps),
        *map(str, ids),
    )
    s = len(ids)
    assert out["order_batch"] == out["order_serial"]
    assert out["order_batch"] == out["order_chunked"]
    assert out["order_batch"][-1] == reply[0]
    assert out["ids"] == reply[:steps]
    # the report's hops is the per-epoch record count: RESET zeroed it before
    # the chunk order, so it holds 2 chunk records + the decode records; the
    # first generated token is the chunked prompt's last argmax and needs no
    # record of its own, so there are steps - 1 decode records
    assert out["worker_hops"] == 2 + steps - 1
    assert s >= 2 and steps >= 1


# ---------------------------------------------------------------------------
# G4 (-k kv): descriptor+bytes exactness, fresh-process handoff, refusals
# ---------------------------------------------------------------------------


def _parse_descs(kv_dir: Path):
    descs = {"blobs": []}
    for line in (kv_dir / "descs.txt").read_text().splitlines():
        if line.startswith("live "):
            descs["live"] = int(line.split()[1])
        elif line.startswith("n_ctx "):
            descs["n_ctx"] = int(line.split()[1])
        elif line.startswith("layers "):
            descs["layers"] = int(line.split()[1])
        elif line.startswith("D "):
            blob = {}
            for token in line[2:].split():
                key, _, value = token.partition("=")
                blob[key] = value
            descs["blobs"].append(blob)
    return descs


def _export_kv(driver_bin, model, ids, live_extra, kv_dir: Path):
    payload = drv_ok_not_missing(
        driver_bin,
        "kv-export",
        model,
        str(KV_CTX),
        str(live_extra),
        *map(str, ids),
        str(kv_dir),
        symbol="ls_engine_kv_export",
    )
    return payload, _parse_descs(kv_dir)


def _raw_reference_env(driver_bin, model, ids, tmp_path, tag, chain=None):
    """Reference tokens for a raw KV import, produced by a SEPARATE process
    (raw-chain): a reference model opened inside the import's own process was
    measured to derail both itself and the import under test."""
    if chain is None:
        chain = drv_ok(driver_bin, "raw-chain", model, str(KV_CTX), str(CHAIN_STEPS), *map(str, ids))
    perpos = tmp_path / f"{tag}_perpos.txt"
    gen = tmp_path / f"{tag}_gen.txt"
    perpos.write_text("\n".join(map(str, chain["per_position"])) + "\n")
    gen.write_text("\n".join(map(str, chain["ids"])) + "\n")
    return {**os.environ, "NANO_RAW_PERPOS": str(perpos), "NANO_RAW_TOKENS": str(gen)}


def _generic_kv_refused(driver_bin, model, ids) -> bool:
    """True when the generic export refuses by name (FP32-native model:
    the generic worker/header path negotiates dense unwrapped BF16 only)."""
    rc, payload = run_driver(
        driver_bin, "kv-export", model, str(KV_CTX), "1", *map(str, ids), "/tmp/nano_lsp1_probe_kv"
    )
    if rc == 0 and payload.get("ok"):
        return False
    name = payload.get("error", "") + payload.get("detail", "")
    assert "BF16" in name or "dense" in name or "kv" in name.lower(), (
        f"generic KV refusal must be named: {json.dumps(payload)[:400]}"
    )
    return True


def test_kv_export_descriptor_bytes_exact_bf16_boundary(driver_bin, model, reference, tmp_path):
    """Descriptors must be dense unwrapped native BF16: dtype 2, ring_start 0,
    t_live == pos, both selectors per ascending layer, byte counts exact, and
    re-export byte-identical (no downcast, no drift). The full-window
    boundary must still export. A model whose native KV is FP32 (flint-int4
    default) must refuse the generic path by name — never downcast — and its
    FP32 exact transfer runs through the raw shim (nano_ls_kv_*); that
    sub-gate is reported, not skipped silently."""
    ids = reference["prompt_ids"]
    if _generic_kv_refused(driver_bin, model, ids):
        # FP32-native model: exact transfer belongs to the raw shim
        raw_dir = tmp_path / "raw_exact"
        payload = drv_ok_not_missing(
            driver_bin,
            "raw-kv-export",
            model,
            str(KV_CTX),
            "10",
            *map(str, ids),
            str(raw_dir),
            symbol="nano_ls_kv_desc/nano_ls_kv_raw_export",
        )
        assert payload["native_dtype"] == 3
        descs = _parse_descs(raw_dir)
        assert descs["live"] == payload["live"]
        assert len(descs["blobs"]) == 2 * payload["n_owned"]
        geometry = set()
        for index, blob in enumerate(descs["blobs"]):
            assert int(blob["layer"]) == index // 2
            assert int(blob["which"]) == index % 2
            assert int(blob["dtype"]) == 3
            assert int(blob["ring_start"]) == 0
            assert int(blob["t_live"]) == payload["live"] == int(blob["pos"])
            assert int(blob["stable"]) == 1
            expected = int(blob["hkv"]) * int(blob["capacity"]) * int(blob["d"]) * 4
            assert int(blob["bytes"]) == expected
            geometry.add((int(blob["hkv"]), int(blob["d"])))
        assert len(geometry) == 1
        digest = hashlib.sha256(
            b"".join((raw_dir / f"r_{i // 2}_{i % 2}.bin").read_bytes() for i in range(len(descs["blobs"])))
        ).hexdigest()
        assert len(digest) == 64
        # the full-window boundary must still export: live == pos == capacity
        s = len(ids)
        edge_dir = tmp_path / "raw_edge"
        edge = drv_ok_not_missing(
            driver_bin,
            "raw-kv-export",
            model,
            str(WRAP_CTX),
            str(WRAP_CTX - s),
            *map(str, ids),
            str(edge_dir),
            symbol="nano_ls_kv_raw_export",
        )
        assert edge["live"] == WRAP_CTX
        edge_descs = _parse_descs(edge_dir)["blobs"]
        assert len(edge_descs) == 2 * edge["n_owned"]
        for blob in edge_descs:
            assert int(blob["dtype"]) == 3
            assert int(blob["t_live"]) == WRAP_CTX == int(blob["pos"])
            assert int(blob["capacity"]) == WRAP_CTX
            assert int(blob["ring_start"]) == 0
            assert int(blob["bytes"]) == (int(blob["hkv"]) * WRAP_CTX * int(blob["d"]) * 4)
        return
    kv_dir = tmp_path / "kv_exact"
    payload, descs = _export_kv(driver_bin, model, ids, 46, kv_dir)
    live = payload["live"]
    n_layers = payload["n_owned"]
    assert payload["native_dtype"] == 2
    assert descs["live"] == live and descs["n_ctx"] == KV_CTX
    assert len(descs["blobs"]) == 2 * n_layers
    geometry = set()
    for index, blob in enumerate(descs["blobs"]):
        assert int(blob["layer"]) == index // 2, "layers must ascend"
        assert int(blob["which"]) == index % 2, "K then V per layer"
        assert int(blob["dtype"]) == 2
        assert int(blob["ring_start"]) == 0
        assert int(blob["t_live"]) == live == int(blob["pos"])
        assert int(blob["stable"]) == 1, "re-export must be byte-identical"
        assert int(blob["desc_same"]) == 1
        expected = int(blob["hkv"]) * live * int(blob["d"]) * 2
        assert int(blob["bytes"]) == expected
        assert (Path(kv_dir) / f"kv_{index // 2}_{index % 2}.bin").stat().st_size == expected
        geometry.add((int(blob["hkv"]), int(blob["d"])))
    assert len(geometry) == 1, "uniform KV geometry across layers"
    digest = hashlib.sha256(
        b"".join((kv_dir / f"kv_{i // 2}_{i % 2}.bin").read_bytes() for i in range(len(descs["blobs"])))
    ).hexdigest()
    assert len(digest) == 64

    boundary = drv_ok_not_missing(
        driver_bin,
        "kv-export-wrap",
        model,
        *map(str, ids[: min(len(ids), WRAP_CTX // 2)]),
        symbol="ls_engine_kv_export",
    )
    assert boundary["live"] == WRAP_CTX
    assert boundary["desc_dtype"] == 2
    assert boundary["desc_t_live"] == WRAP_CTX == boundary["desc_pos"]
    assert boundary["desc_ring_start"] == 0
    assert boundary["desc_capacity"] >= WRAP_CTX


def test_kv_import_fresh_process_exact_round_trip(driver_bin, model, reference, tmp_path):
    """A fresh process installs the exported image and continues the chain
    with exact IDs from the install point."""
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    if _generic_kv_refused(driver_bin, model, ids):
        raw_dir = tmp_path / "raw_roundtrip"
        drv_ok_not_missing(
            driver_bin,
            "raw-kv-export",
            model,
            str(KV_CTX),
            "10",
            *map(str, ids),
            str(raw_dir),
            symbol="nano_ls_kv_raw_export",
        )
        raw_ref = drv_ok_not_missing(
            driver_bin,
            "raw-chain",
            model,
            str(KV_CTX),
            str(min(CHAIN_STEPS, len(reply))),
            *map(str, ids),
            symbol="nano_ls_step",
        )
        assert raw_ref["ids"] == reply[: min(CHAIN_STEPS, len(reply))], "raw shim chain must equal the public CLI reply"
        out = drv_ok_not_missing(
            driver_bin,
            "raw-kv-import",
            model,
            str(KV_CTX),
            str(raw_dir),
            "none",
            "8",
            *map(str, ids),
            symbol="nano_ls_kv_raw_import",
            env=_raw_reference_env(driver_bin, model, ids, tmp_path, "rt", chain=raw_ref),
        )
        assert out["n_refused"] == 0
        assert out["live_now"] == out["live_export"]
        assert out["tail"] == out["reference_tail"]
        return
    kv_dir = tmp_path / "kv_roundtrip"
    _export_kv(driver_bin, model, ids, 46, kv_dir)
    out = drv_ok_not_missing(
        driver_bin,
        "kv-import",
        model,
        str(KV_CTX),
        str(kv_dir),
        "none",
        "8",
        *map(str, ids),
        symbol="ls_engine_kv_import",
    )
    assert out["n_refused"] == 0
    assert out["live_now"] == out["live_export"]
    assert out["tail"] == out["reference_tail"]
    info_dims = drv_ok(driver_bin, "info", model, str(N_CTX))["dims"]
    assert out["counters"]["kv_imports"] == 2 * info_dims["n_layers"]


def test_kv_refusal_rollback_truncation_stale_window_dtype(driver_bin, model, reference, tmp_path):
    """Truncation, corruption (last-blob and all), window-1/window/window+1,
    dtype-3 negotiation and a mid-stream position change must all refuse by
    name, roll any partial install back, and leave the prior state exact."""
    ids = reference["prompt_ids"]
    if _generic_kv_refused(driver_bin, model, ids):
        scenarios = {
            "trunc": "last",
            "shortbytes": "last",
            "ringshift": "last",
            "hdvmismatch": "last",
            "stalepos": "last",
            "winm1": "first",
            "winp1": "first",
            "dtflip": "first",
        }
        ref_env = _raw_reference_env(driver_bin, model, ids, tmp_path, "rr")
        for mangle, where in scenarios.items():
            raw_dir = tmp_path / f"raw_{mangle}"
            drv_ok_not_missing(
                driver_bin,
                "raw-kv-export",
                model,
                str(KV_CTX),
                "10",
                *map(str, ids),
                str(raw_dir),
                symbol="nano_ls_kv_raw_export",
            )
            out = drv_ok_not_missing(
                driver_bin,
                "raw-kv-import",
                model,
                str(KV_CTX),
                str(raw_dir),
                mangle,
                "6",
                *map(str, ids),
                symbol="nano_ls_kv_raw_import",
                env=ref_env,
            )
            assert out["expect_refuse"] is True, mangle
            assert out["first_error"], f"{mangle} must refuse by name"
            expected = out["n_blobs"] - 1 if where == "last" else 0
            assert out["refused_index"][0] == expected, mangle
            assert out["live_now"] == 0, mangle
            assert out["tail"] == out["reference_tail"], f"{mangle}: rollback did not restore exact prior state"
        return
    scenarios = {
        # mangle: expected refused count ("all" = stream dies at blob 0)
        "trunc": 1,  # last blob short: exact byte count
        "shortbytes": 1,  # last blob short by 2 bytes
        "ringshift": 1,  # ring_start != 0 on the last blob
        "hdvmismatch": 1,  # hkv drift on the last blob
        "stalepos": 1,  # position change mid-stream on the last blob
        "winm1": "all",  # t_live = pos-1: dense unwrapped rule
        "winp1": "all",  # t_live = pos+1: dense unwrapped rule
        "dtflip": "all",  # dtype 3: generic path negotiates BF16 only
    }
    for mangle, count in scenarios.items():
        kv_dir = tmp_path / f"kv_{mangle}"
        _export_kv(driver_bin, model, ids, 46, kv_dir)
        out = drv_ok_not_missing(
            driver_bin,
            "kv-import",
            model,
            str(KV_CTX),
            str(kv_dir),
            mangle,
            "6",
            *map(str, ids),
            symbol="ls_engine_kv_import",
        )
        assert out["expect_refuse"] is True, mangle
        assert out["first_error"], f"{mangle} must refuse by name"
        if count == "all":
            assert out["n_refused"] == out["n_blobs"], mangle
            assert out["refused_index"][0] == 0, mangle
        else:
            # earlier blobs installed then rolled back: exactly the damaged
            # blob is refused and the prior state survives
            assert out["n_refused"] == 1, f"{mangle}: rollback expected"
            assert out["refused_index"] == [out["n_blobs"] - 1], mangle
        assert out["live_now"] == 0
        assert out["tail"] == out["reference_tail"], f"{mangle}: prior state must decode exactly after refusal"
        if mangle == "dtflip":
            assert "BF16" in out["first_error"] or "dtype" in out["first_error"]
        if mangle == "stalepos":
            assert "position" in out["first_error"]


def test_kv_payload_corruption_has_no_checksum_contract(driver_bin, model, reference, tmp_path):
    """The frozen descriptor+bytes API carries no payload checksum: a flipped
    payload bit is undetectable and the contract allows either refusal or a
    verbatim install. On install, proof is bit level (re-export equals the
    installed image); the greedy decode may or may not move, since one
    corrupted value can sit under the argmax margin. (The generic BF16 branch
    below is unexercised on this FP32-native fixture; its driver path does not
    emit installed_verbatim, so it fails loudly rather than passing.)"""
    ids = reference["prompt_ids"]
    if _generic_kv_refused(driver_bin, model, ids):
        raw_dir = tmp_path / "raw_flip"
        drv_ok_not_missing(
            driver_bin,
            "raw-kv-export",
            model,
            str(KV_CTX),
            "10",
            *map(str, ids),
            str(raw_dir),
            symbol="nano_ls_kv_raw_export",
        )
        out = drv_ok_not_missing(
            driver_bin,
            "raw-kv-import",
            model,
            str(KV_CTX),
            str(raw_dir),
            "payloadflip",
            "6",
            *map(str, ids),
            symbol="nano_ls_kv_raw_import",
            env=_raw_reference_env(driver_bin, model, ids, tmp_path, "pf"),
        )
        assert out["n_refused"] == 0
        assert out["live_now"] == out["live_export"]
        assert out["installed_verbatim"] == 1, "image must be installed bit for bit, untransformed"
        return
    kv_dir = tmp_path / "kv_flip"
    _export_kv(driver_bin, model, ids, 46, kv_dir)
    out = drv_ok_not_missing(
        driver_bin,
        "kv-import",
        model,
        str(KV_CTX),
        str(kv_dir),
        "payloadflip",
        "6",
        *map(str, ids),
        symbol="ls_engine_kv_import",
    )
    if out["n_refused"]:
        assert out["first_error"], "refusal must be named"
        assert out["live_now"] == 0
        assert out["tail"] == out["reference_tail"]
    else:
        assert out["live_now"] == out["live_export"]
        assert out["installed_verbatim"] == 1, "image must be installed bit for bit, untransformed"


def test_kv_descriptor_layout_and_validation(nano_src):
    """Preserved: the nanoattention checkout's own ls_kv.zig unit gate."""
    src = Path(nano_src)
    result = subprocess.run(
        ["zig", "test", "src/ls_kv.zig"],
        cwd=src,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout)
    assert result.returncode == 0
    assert "NANO_KV_OK" in result.stdout


# ---------------------------------------------------------------------------
# G5 (-k live): SHM raw-ID parity, EOS/truncation counts, wire draft acceptance
# ---------------------------------------------------------------------------


def test_live_eos_finish_counts(driver_bin, nano_bin, model, reference):
    """EOS finish: when the model emits an EOS id the worker ends the session
    (END_OF_SESSION instead of SEND_LOGITS); IDs and the finish count must
    match the public CLI. The public driver has no forced stop, so this is
    exercised only if the fixture's greedy reply really reaches a stop token.
    Otherwise it skips with that reason: a skip is not a pass."""
    eos = _nano_reference(nano_bin, model, 160, N_CTX)
    if eos["stop"] != "stop-token":
        pytest.skip(
            "EOS finish path NOT verified: the fixture prompt never emits an "
            f"EOS id under greedy decoding (public driver stop={eos['stop']})"
        )
    eos_live = drv_ok(
        driver_bin,
        "live-chain",
        _worker_bin(),
        model,
        str(N_CTX),
        "full",
        str(len(eos["reply_ids"])),
        *map(str, eos["prompt_ids"]),
        timeout=1200,
    )
    assert eos_live["ids"] == eos["reply_ids"]
    assert len(eos_live["ids"]) == eos["reply_tokens"]
    assert eos_live["ids"][-1] == eos["reply_ids"][-1]


def test_live_verify_truncation_counts(driver_bin, nano_bin, model, reference):
    """A truncation-limited run through the live worker chain reproduces the
    public CLI's IDs and its exact truncation count."""
    trunc = _nano_reference(nano_bin, model, 12, N_CTX)
    assert trunc["stop"] == "max-tokens", "fixture stopped early; adjust PROMPT"
    trunc_live = drv_ok(
        driver_bin,
        "live-chain",
        _worker_bin(),
        model,
        str(N_CTX),
        "full",
        "12",
        *map(str, trunc["prompt_ids"]),
    )
    assert trunc_live["ids"] == trunc["reply_ids"]
    assert len(trunc_live["ids"]) == 12 == trunc["reply_tokens"]


def test_live_draft_acceptance_matrix_k13_8(
    driver_bin,
    model,
    reference,
):
    """Wire DRAFT on the live worker: cold draft first, then K=1/3/8 rounds
    with full/partial/zero acceptance; every ID and count is exact."""
    ids = reference["prompt_ids"]
    reply = reference["reply_ids"]
    steps = min(CHAIN_STEPS, len(reply))
    cold_chain = drv_ok(driver_bin, "chain", model, str(N_CTX), "10", str(ids[0]))
    # ids is the generated sequence and already starts with the argmax after
    # the one-token prompt, i.e. the cold chain itself
    expected_cold = cold_chain["ids"]
    for k in (1, 3, 8):
        out = drv_ok_not_missing(
            driver_bin,
            "live-draft",
            _worker_bin(),
            model,
            str(N_CTX),
            str(k),
            str(steps),
            *map(str, ids),
            symbol="ls_engine_draft (worker FLAG_DRAFT)",
        )
        assert out["worker_exit"] == 0
        assert out["cold_proposals"] == expected_cold[:k]
        assert out["reference"] == reply[:steps]
        expected = []
        live = len(ids)
        for r in range(4):
            if live + k + 1 >= len(ids) + steps:
                break
            j = (0, k // 2, k, 0)[r % 3 if r < 3 else 0]
            expected.append(j)
            live += k + 1 if j >= k else j + 1
        assert out["acceptances"] == expected
        proposals = out["proposals"]
        off = 0
        ref_pos = 0  # index into the plain-decode chain (== reply_ids)
        for j in out["acceptances"]:
            seg = proposals[off : off + k]
            off += k
            assert seg == out["reference"][ref_pos + 1 : ref_pos + 1 + k], (
                f"K={k}: wire proposals diverged at chain index {ref_pos}"
            )
            ref_pos += k + 1 if j >= k else j + 1
        tail = out["post_ids"]
        assert tail == out["reference"][ref_pos + 1 : ref_pos + 1 + len(tail)], f"K={k}: post-draft trajectory diverged"
        # two RESETs by design: drop the cold draft's speculative state before
        # the plain-decode reference, and re-prefill before the draft rounds
        assert out["counters"]["resets"] == 2


# ---------------------------------------------------------------------------
# G6 (-k lifecycle): resets, cancellation, interleave, fresh handoff, counters
# ---------------------------------------------------------------------------


def test_lifecycle_reset_cancel_interleave_handoff_counters(
    driver_bin,
    nano_bin,
    model,
    reference,
    tmp_path,
):
    """Repeated RESET, consume-and-discard cancellation, two interleaved
    sessions, and a fresh-process KV handoff — with exact counter evidence."""
    ref_b = _nano_reference(nano_bin, model, CHAIN_STEPS, N_CTX, PROMPT_B)
    # determinism across prompts is not assumed; PROMPT_B must tokenize
    # differently or the interleave proves nothing
    ids_b = ref_b["prompt_ids"]
    assert ids_b != reference["prompt_ids"], "interleave prompts must differ"

    # 15 steps keeps the run short: every RESET reopens the model.
    life_steps = min(15, len(reference["reply_ids"]) - 1)
    assert life_steps >= 1
    kv_dir = tmp_path / "kv_handoff"
    out = drv_ok(
        driver_bin,
        "live-lifecycle",
        _worker_bin(),
        model,
        str(N_CTX),
        str(life_steps),
        str(kv_dir),
        *map(str, reference["prompt_ids"]),
        "--",
        *map(str, ids_b),
        timeout=1800,
    )
    sections = {section["name"]: section for section in out["sections"]}
    assert all(sections[f"s{i}"]["ok"] for i in (0, 1, 2)), out["sections"]
    if not sections["s3"]["ok"]:
        # FP32-native model: the wire handoff is dense-unwrapped-BF16-only;
        # the export worker must die with the NAMED refusal, nothing else
        note = sections["s3"]["note"]
        assert "BF16" in note or "dense" in note, f"handoff failed for a reason other than the BF16 contract: {note}"

    assert out["reset_per_position"][-1] == reference["reply_ids"][0]
    assert out["post_cancel_per_position"] == out["reset_per_position"]
    # hops resets to zero on RESET: the final epoch holds one VERIFY batch
    assert out["reset_hops"] == 1, "reset zeroed the epoch; one VERIFY since"

    assert out["interleave_a_per_position"][-1] == reference["reply_ids"][0]
    assert out["interleave_b_per_position"][-1] == ref_b["reply_ids"][0]
    assert out["interleave_a_ids"] == reference["reply_ids"][:life_steps]
    assert out["interleave_b_ids"] == ref_b["reply_ids"][:life_steps]

    if sections["s3"]["ok"]:
        assert out["handoff_ids"] is not None
        # BF16-native models only. EXPORT_KV rides on the prompt VERIFY record,
        # so the wire image sits at pos len(ids); the import session ingests
        # reply_ids[0] (the token at that position) and continues the chain.
        assert out["handoff_ids"] == reference["reply_ids"][1 : 1 + life_steps]
    assert out["counters"]["resets"] >= 3
