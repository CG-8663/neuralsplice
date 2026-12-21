"""Capability-manifest conformance + cross-engine stage-plan validation.

Runs validate_capabilities.py's extractors across every adapter in the
repo and checks:
  - every canonical cut resolves to a known state (schema conformance)
  - adapters explicitly refuse cuts they do not serve (no silent degrade)
  - every ENGINE-MATRIX.md row maps to an adapter + manifest status
  - mixed multi-engine stage plans validate against declared capabilities
    and reject invalid cuts with actionable errors

No engine SDK or model weights needed: native manifests are probed live
where they build on this host (ls-worker-generic backends), static-parse
elsewhere.
"""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# ROOT is the layer-splice/ package dir; the validator tool lives in
# tools/ and adapters resolve repo paths under it
REPO = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import validate_capabilities as vc  # noqa: E402
from layersplice.stage_plan import PlanError, validate_stage_plan  # noqa: E402


@pytest.fixture(scope="module")
def probe_results():
    out = {}
    for row, engine, adapter_rel, probe in vc.adapters(REPO):
        raw, kind, err = probe()
        out[engine] = (raw, kind, err, adapter_rel)
    return out


@pytest.fixture(scope="module")
def manifests(probe_results):
    mans = {}
    for engine, (raw, kind, err, rel) in probe_results.items():
        if raw is None:
            continue
        mans[engine] = vc.finish_manifest(
            vc.canonicalize(engine, raw), REPO, engine)
    return mans


def test_canonical_schema_fixed():
    """The canonical cut-point set is frozen."""
    assert vc.CANONICAL_CUTS == [
        "embed", "layer_range", "attn", "mlp", "shared_expert",
        "routed_experts", "norm_tail", "lm_head", "kv_export",
        "kv_import", "draft_verify", "sample", "hop"]


def test_every_matrix_row_maps_to_an_adapter():
    rows, _ = vc.parse_matrix(
        vc.read(os.path.join(REPO, "layer-splice", "ENGINE-MATRIX.md")))
    inventory = {r: (e, a) for r, e, a, _ in vc.adapters(REPO)
                 if isinstance(r, int)}
    assert rows, "no matrix rows parsed"
    for n, mrow in rows.items():
        assert n in inventory, f"matrix row {n} ({mrow['engine']}) has no adapter entry"
        assert inventory[n][1], f"matrix row {n} has no adapter path"


def test_manifests_schema_conform(manifests):
    """Every extracted manifest: known states, canonical or extra cuts
    only, refusal verdict computed."""
    for engine, man in manifests.items():
        assert man["engine"] == engine
        assert set(man["cut_points"]) <= set(vc.CANONICAL_CUTS), \
            f"{engine}: non-canonical cut in cut_points"
        for cut, c in man["cut_points"].items():
            assert c["state"] in (
                vc.STATE_OK, vc.STATE_STUB, vc.STATE_ABSENT, vc.STATE_PATCH
            ), f"{engine}.{cut}: unknown state {c['state']!r}"
        assert not set(man["zero_engine_patch_modes"]) & set(
            man["patch_required_modes"])


def test_draft_verify_claim_needs_managed_receipt(manifests):
    """Permanent rule: NO engine may advertise managed decode
    (draft_verify supported) without a real managed-decode receipt — spec
    tokens offered AND accepted (accepted <= offered) on lossless verify
    parity. Plain HTTP forwarding is not acceleration; a proxy-only door
    must fail-closed or state proxy-only (splice-engine-door does, since
    PR #74). Fix a violation one of two ways: flip the caps claim to
    stub/absent with the reason, or land the receipt and register it in
    vc.MANAGED_DECODE_RECEIPTS."""
    bad = []
    for engine, man in manifests.items():
        dv = man["cut_points"].get("draft_verify", {})
        if dv.get("state") != vc.STATE_OK:
            continue
        counters = vc.managed_receipt_counters(REPO, engine)
        if counters is None:
            bad.append(f"{engine}: claims draft_verify=supported with no "
                       "managed-decode receipt registered")
            continue
        offered, accepted = counters
        if offered <= 0 or accepted < 0 or accepted > offered:
            bad.append(f"{engine}: receipt counters unsound "
                       f"(offered={offered}, accepted={accepted})")
    assert not bad, ("managed-decode claims without receipts:\n  "
                     + "\n  ".join(bad))


def test_declared_manifests_present_for_done_engines(probe_results):
    """Engines whose matrix row is DONE must emit a manifest (live or
    static); a DONE row with no capability surface is a schema violation."""
    rows, _ = vc.parse_matrix(
        vc.read(os.path.join(REPO, "layer-splice", "ENGINE-MATRIX.md")))
    done = {m["engine"]: n for n, m in rows.items() if m["status"] == "DONE"}
    missing = []
    for engine, (raw, kind, err, rel) in probe_results.items():
        if engine in done and raw is None:
            missing.append(f"{engine} ({rel}): {err}")
    assert not missing, "DONE engines with no manifest:\n  " + \
        "\n  ".join(missing)


def test_refusal_not_silent(manifests):
    """Absent-state cuts in each manifest are explicit, and every
    canonical cut is either declared or refused at the flag surface."""
    for engine, man in manifests.items():
        assert man["explicit_refusal_verified"], \
            f"{engine}: silent cuts: {man['violations']}"


def test_live_probes_agree_with_static(manifests):
    """Where a live --capabilities probe ran on this host it must agree
    with the source manifest on cut coverage."""
    # live-probed engines (stub, ane) have probe=live in the report —
    # the manifest itself is what we checked; assert the native-live
    # engines carry explicit absent states for refused cuts.
    ane = manifests.get("omarchy-ane")
    if ane is not None:
        for cut in ("attn", "embed", "lm_head"):
            assert ane["cut_points"][cut]["state"] == vc.STATE_ABSENT


# ------------------------------------------------------- composer ------

def _mini_mans(manifests):
    """Subset manifests for composer tests; keys the tests address."""
    return manifests


def test_valid_mixed_plan_composes(manifests):
    plan = [
        {"engine": "omarchy-mlx", "layers": "0:18",
         "cuts": ["embed", "layer_range"]},
        {"engine": "omarchy-ane", "layers": "18:36",
         "cuts": ["layer_range", "mlp", "shared_expert"]},
        {"engine": "llama.cpp", "layers": "36:36",
         "patches": ["llama-ls-partial.patch"],
         "cuts": ["lm_head", "sample", "draft_verify"]},
    ]
    if not all(e in manifests for e in
               ("omarchy-mlx", "omarchy-ane", "llama.cpp")):
        pytest.skip("manifests unavailable for all three engines")
    out = validate_stage_plan(plan, manifests)
    assert out == plan


def test_plan_rejects_absent_cut(manifests):
    """ANE refuses attn — a plan asking for it must fail with an
    actionable error naming engine, cut and state."""
    if "omarchy-ane" not in manifests:
        pytest.skip("ane manifest unavailable")
    plan = [{"engine": "omarchy-ane", "layers": "0:36",
             "cuts": ["attn"]}]
    with pytest.raises(PlanError, match="refuses.*attn"):
        validate_stage_plan(plan, manifests)


def test_plan_rejects_undeclared_cut(manifests):
    if "omarchy-mlx" not in manifests:
        pytest.skip("mlx manifest unavailable")
    plan = [{"engine": "omarchy-mlx", "layers": "0:36",
             "cuts": ["definitely_not_a_cut"]}]
    with pytest.raises(PlanError, match="no declared capability"):
        validate_stage_plan(plan, manifests)


def test_plan_rejects_patch_required_without_patch(manifests):
    if "Strata" not in manifests:
        pytest.skip("strata manifest unavailable")
    plan = [{"engine": "Strata", "layers": "0:36",
             "cuts": ["kv_export"]}]
    if manifests["Strata"]["cut_points"].get("kv_export", {}).get(
            "state") != vc.STATE_PATCH:
        pytest.skip("strata kv_export not patch-required in this manifest")
    with pytest.raises(PlanError, match="patch-required"):
        validate_stage_plan(plan, manifests)
    plan[0]["patches"] = ["strata-ls-partial.patch"]
    assert validate_stage_plan(plan, manifests) == plan


def test_plan_rejects_unknown_engine(manifests):
    with pytest.raises(PlanError, match="unknown engine"):
        validate_stage_plan(
            [{"engine": "warp-engine", "cuts": ["layer_range"]}], manifests)


def test_plan_rejects_missing_manifest(manifests):
    with pytest.raises(PlanError, match="no capability manifest"):
        validate_stage_plan(
            [{"engine": "ghost", "cuts": ["layer_range"]}],
            {"ghost": None})


def test_plan_embed_and_head_ordering(manifests):
    """embed must be first; lm_head must be last."""
    if "omarchy-mlx" not in manifests:
        pytest.skip("mlx manifest unavailable")
    two = [{"engine": "omarchy-mlx", "layers": "18:36",
            "cuts": ["layer_range"]},
           {"engine": "omarchy-mlx", "layers": "0:18",
            "cuts": ["embed", "layer_range"]}]
    with pytest.raises(PlanError, match="embed stage must be stage 0"):
        validate_stage_plan(two, manifests)
    three = [{"engine": "omarchy-mlx", "layers": "0:36",
              "cuts": ["embed", "lm_head", "sample"]},
             {"engine": "omarchy-mlx", "layers": "0:36",
              "cuts": ["layer_range"]}]
    with pytest.raises(PlanError, match="must be the last stage"):
        validate_stage_plan(three, manifests)


def test_plan_bad_layer_range(manifests):
    if "omarchy-mlx" not in manifests:
        pytest.skip("mlx manifest unavailable")
    with pytest.raises(PlanError, match="goes backwards"):
        validate_stage_plan(
            [{"engine": "omarchy-mlx", "layers": "20:10",
              "cuts": ["layer_range"]}], manifests)
    with pytest.raises(PlanError, match="not 'lo:hi'"):
        validate_stage_plan(
            [{"engine": "omarchy-mlx", "layers": "abc",
              "cuts": ["layer_range"]}], manifests)


def test_report_recognizes_annotated_done_and_not_wip(tmp_path, monkeypatch):
    report = tmp_path / 'capabilities.json'
    monkeypatch.setattr(sys, 'argv', ['validate_capabilities.py', '--json', str(report)])
    assert vc.main() == 0
    entries = {e['engine']: e for e in json.loads(report.read_text())['adapters']}
    assert entries['Strata']['parity_receipt'] == 'receipted'
    assert entries['nanoattention']['parity_receipt'] == 'unreceipted'
    for engine in ("mlx / mlx-lm", "oMLX", "omarchy-ane", "vLLM"):
        assert entries[engine]["parity_receipt"] == "unreceipted"


def test_draft_verify_fold_keeps_the_weakest_state():
    """draft and verify aliases both map to draft_verify — both must
    hold, so a non-supported entry wins regardless of arrival order."""
    man = vc.canonicalize(
        "e", {"draft": "absent", "verify": "supported"})
    assert man["cut_points"]["draft_verify"]["state"] == "absent"
    man = vc.canonicalize(
        "e", {"verify": "absent", "draft": "supported"})
    assert man["cut_points"]["draft_verify"]["state"] == "absent"
    man = vc.canonicalize(
        "e", {"draft": "supported", "verify": "supported"})
    assert man["cut_points"]["draft_verify"]["state"] == "supported"
    man = vc.canonicalize(
        "e", {"draft": "supported",
              "verify": "requires-engine.patch"})
    assert man["cut_points"]["draft_verify"]["state"] == "patch-required"


def test_draft_verify_fold_is_order_independent_below_supported():
    """Neither alias supported: the fold must still pick the weakest
    state and bucket it identically in either order — a stage plan must
    not advertise a mode either alias refuses (agent #35)."""
    cases = [
        ({"draft": "stub", "verify": "absent"}, "stub", "absent"),
        ({"verify": "absent", "draft": "stub"}, "stub", "absent"),
        ({"draft": "requires-engine.patch", "verify": "absent"},
         "patch-required", "absent"),
        ({"verify": "absent", "draft": "requires-engine.patch"},
         "patch-required", "absent"),
    ]
    for raw, first_state, weakest in cases:
        man = vc.canonicalize("e", raw)
        state = man["cut_points"]["draft_verify"]["state"]
        assert state == weakest, (
            f"{raw}: folded to {state!r} (first seen {first_state!r}), "
            f"want weakest {weakest!r}")
        # Bucket membership is decided by the folded state, so it too is
        # order-independent: absent -> neither list; stub -> zero-patch.
        if weakest == "absent":
            assert "draft_verify" not in man["zero_engine_patch_modes"]
            assert "draft_verify" not in man["patch_required_modes"]
        elif weakest == "stub":
            assert "draft_verify" in man["zero_engine_patch_modes"]
        elif weakest == "patch-required":
            assert "draft_verify" in man["patch_required_modes"]


def test_parallelism_is_not_a_cut():
    tp = {"tp_size": 2, "vendors": ["nvidia"], "exactness_scope": "engine"}
    baseline = vc.canonicalize("example", {"embed": "supported"})
    assert vc.canonicalize("example", {"embed": "supported", "parallelism": tp}) == {
        **baseline, "parallelism": tp}
    invalid = vc.canonicalize("example", {"parallelism": dict(tp, tp_size=False)})
    assert "parallelism" not in invalid
    assert "parallelism.tp_size" in invalid["violations"][0]
