"""The offload gate admits only an exact pair whose live sum beats both endpoints."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xkv.admit import AdmissionError, binds, refusal

# the CLI subprocess must run from any cwd (splice_verify_pr drives pytest
# from the repo root); resolve the script off this file's location
ADMIT_CLI = str(Path(__file__).resolve().parents[2] / "xkv" / "admit.py")

HASH = "246826bfa93e7216843331994fa40d5b2ff28c7fb9baef84a2df8603720e0643"


def proof(**over):
    record = {
        "pair": {
            "prefill_model_id": "pre",
            "decode_model_id": "dec",
            "prefill_weight": {"scheme": "float", "type": "BF16", "content_hash": HASH},
            "decode_weight": {"scheme": "float", "type": "BF16", "content_hash": HASH},
            "state_abi": {
                "n_layer": 2, "n_head_kv": 2, "head_dim": 8, "head_dim_v": 8,
                "rope_style": "split_half", "k_encoding": "f16", "v_encoding": "f16",
                "state_shapes": {},
            },
        },
        "verification": {
            "weight_identity": "content-hash",
            "tokens_equal": True,
            "state_equal": True,
            "recurrent_equal": True,
            "continuation_equal": True,
            "layout": "identity",
            "requantized": False,
            "kl_tolerance": 0,
        },
        "measured": {
            "source": "live-client",
            "prompt_lo": 1,
            "prompt_hi": 64,
            "pfast_s": 0.4,
            "export_s": 0.1,
            "wire_s": 0.1,
            "import_s": 0.1,
            "dfast_s": 0.2,
            "queue_s": 0.0,
            "overlap_s": 0.0,
            "ta_s": 2.0,
            "tb_s": 3.0,
        },
    }
    for key, value in over.items():
        record[key] = value
    return record


def observed(**over):
    base = {
        "model_id": "pre",
        "decode_model_id": "dec",
        "n_layer": 2,
        "n_head_kv": 2,
        "head_dim": 8,
        "head_dim_v": 8,
        "rope_style": "split_half",
        "k_encoding": "f16",
        "v_encoding": "f16",
        "layer_formats": False,
        "state_shapes": {},
        "weight_hash": HASH,
        "decode_weight_hash": HASH,
        "tokens_equal": True,
        "recurrent_ok": True,
        "clocks_consistent": True,
    }
    base.update(over)
    return base


def _border(**over):
    block = {
        "version": "certunda.border.v1",
        "rounding": "bitpattern",
        "k_c": 16,
        "running_max": "integer-base-2",
        "layers": [{"name": "layer:0", "outputs": 1000, "borderline": 40, "certified": True}],
    }
    block.update(over)
    return block


def test_a_winning_exact_pair_is_admitted():
    assert refusal(proof(), prompt_tokens=16) is None
    assert refusal(proof(certunda=_border()), prompt_tokens=8) is None


def test_an_uncertified_or_double_rounded_borderline_layer_is_not_admitted():
    bad = _border()
    bad["layers"] = [{**bad["layers"][0], "certified": False}]
    assert "not certified" in _why(proof(certunda=bad), prompt_tokens=8)
    cast = _border(rounding="via-fp32")
    assert "FP32" in _why(proof(certunda=cast), prompt_tokens=8)
    wide = _border(k_c=64)
    assert "k_c" in _why(proof(certunda=wide), prompt_tokens=8)


def _why(record, **kwargs) -> str:
    got = refusal(record, **kwargs)
    assert isinstance(got, str)
    return got


def test_missing_and_label_only_pairs_are_not_admitted():
    assert refusal(None, prompt_tokens=16) == "unverified pair"
    labeled = proof()
    labeled["verification"] = {**labeled["verification"], "weight_identity": "label"}
    assert "content hash" in _why(labeled, prompt_tokens=16)


def test_requantize_and_kl_are_not_admitted():
    bad = proof()
    bad["verification"] = {**bad["verification"], "requantized": True}
    assert "requantized" in _why(bad, prompt_tokens=16)
    tolerated = proof()
    tolerated["verification"] = {**tolerated["verification"], "kl_tolerance": 0.01}
    assert "KL" in _why(tolerated, prompt_tokens=16)


def test_unequal_tokens_or_recurrent_state_are_not_admitted():
    bad = proof()
    bad["verification"] = {**bad["verification"], "tokens_equal": False}
    assert "tokens_equal" in _why(bad, prompt_tokens=16)
    recurrent = proof()
    recurrent["verification"] = {**recurrent["verification"], "recurrent_equal": False}
    assert "recurrent_equal" in _why(recurrent, prompt_tokens=16)


def test_a_layout_permutation_needs_an_applied_inverse():
    bare = proof()
    bare["verification"] = {**bare["verification"], "layout": {"permutation": "ggml"}}
    assert "inverse" in _why(bare, prompt_tokens=16)
    ok = proof()
    ok["verification"] = {
        **ok["verification"],
        "layout": {"permutation": "ggml", "inverse": "hf"},
        "inverse_applied": True,
    }
    assert refusal(ok, prompt_tokens=16) is None


def test_equal_to_the_faster_endpoint_is_not_admitted():
    tied = proof()
    tied["measured"] = {**tied["measured"], "pfast_s": 2.0, "export_s": 0, "wire_s": 0,
                        "import_s": 0, "dfast_s": 0, "queue_s": 0, "overlap_s": 0, "ta_s": 2.0, "tb_s": 4.0}
    assert refusal(tied, prompt_tokens=16) == "unverified pair: measured crossover does not win"


def test_overlap_is_subtracted_once_and_cannot_exceed_the_sum():
    slow = proof()
    slow["measured"] = {**slow["measured"], "pfast_s": 1.0, "export_s": 0.5, "wire_s": 0.5,
                        "import_s": 0.2, "dfast_s": 0.2, "queue_s": 0.1, "overlap_s": 0.6,
                        "ta_s": 2.0, "tb_s": 2.0}
    assert refusal(slow, prompt_tokens=16) is None  # 2.5 - 0.6 = 1.9 < 2
    assert "overlap exceeds" in _why(proof(), prompt_tokens=8, live={"overlap_s": 5.0})


def test_a_live_queue_that_loses_is_not_admitted():
    assert refusal(proof(), prompt_tokens=16, live={"queue_s": 5.0}) == "offload does not beat both endpoints alone"


def test_a_length_outside_the_measured_bucket_is_not_admitted():
    assert "bucket" in _why(proof(), prompt_tokens=128)


def test_complete_live_timing_must_account_for_the_client_clock():
    live = {
        "pfast_s": 0.01, "export_s": 0.01, "wire_s": 0.01, "import_s": 0.01,
        "dfast_s": 0.01, "queue_s": 0.0, "overlap_s": 0.0, "client_e2e_s": 0.05,
    }
    assert refusal(proof(), prompt_tokens=8, live=live, complete=True) is None
    assert "account" in _why(proof(), prompt_tokens=8, live={**live, "client_e2e_s": 1.0}, complete=True)


def test_a_live_wall_that_loses_is_not_admitted():
    assert "wall" in _why(proof(), prompt_tokens=8, live={"client_wall_s": 9.0})


def test_weight_labels_do_not_bind_a_different_hash():
    other = "a" * 64
    mismatch = binds(proof(), observed(weight_hash=other))
    assert isinstance(mismatch, str) and mismatch.startswith("unverified pair: weight_hash")
    assert refusal(proof(), prompt_tokens=8, observed=observed(weight_hash=other)) == (
        "unverified pair: weight_hash mismatch"
    )


def test_cli_refuses_an_unverified_pair_and_admits_a_winning_one():
    cli = sys.executable, ADMIT_CLI, "check"
    denied = subprocess.run(cli, input=json.dumps({"proof": None, "prompt_tokens": 4}),
                            capture_output=True, text=True, check=False)
    assert denied.returncode == 1
    assert json.loads(denied.stdout)["admitted"] is False
    allowed = subprocess.run(cli, input=json.dumps({"proof": proof(), "prompt_tokens": 4}),
                             capture_output=True, text=True, check=False)
    assert allowed.returncode == 0
    assert json.loads(allowed.stdout) == {"admitted": True, "reason": None}


def test_admission_error_is_not_a_successful_release():
    with pytest.raises(AdmissionError):
        raise AdmissionError("unverified pair")
