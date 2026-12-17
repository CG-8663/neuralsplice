import copy
import threading

import pytest
from abba_harness import abba


def test_http_evidence(monkeypatch):
    def post(url, body):
        assert body["return_tokens"] and body["cache_prompt"] and "id_slot" not in body
        if url.endswith("/completion"):
            return 0.4, {
                "tokens": [7, 99],
                "stop_type": "eos",
                "id_slot": 2,
                "timings": {"cache_n": 1, "prompt_n": 2, "prompt_ms": 110},
            }
        return 0.6, {
            "choices": [{"text": "same", "finish_reason": "stop"}],
            "token_ids": [7, 98],
        }

    monkeypatch.setattr(abba, "_post_json", post)
    raw = abba.run_llama("native", [2, 3, 4], 3, cache_prompt=True)
    assert raw["ttft_s"] is None and (
        raw["cache_n"],
        raw["prompt_n"],
        raw["id_slot"],
    ) == (1, 2, 2)
    public = abba.run_router("door", [2, 3, 4], 3, "local", cache_prompt=True)
    assert public["tokens"] == [7, 98] and public["finish"] == "stop"
    assert abba._first_difference(raw["tokens"], public["tokens"]) == 1
    assert abba._first_difference([7, 99], [7]) == 1


def test_text_job_charges_tokenization_and_freezes_ids(monkeypatch):
    def post(url, body):
        if url.endswith("/tokenize"):
            assert body["parse_special"] and not body["add_special"]
            return 0.1, {"tokens": list(body["content"].encode())}
        assert body["prompt"] == [97, 98, 63]
        return 0.1, {
            "tokens": [99],
            "stop_type": "limit",
            "timings": {"prompt_n": 3, "cache_n": 0},
        }

    monkeypatch.setattr(abba, "_post_json", post)
    job = {
        "roots": {"code": "abcd"},
        "root_n": 2,
        "n_gen": 1,
        "waves": [[{"id": "q", "root": "code", "suffix": "?"}]],
    }
    arm = {"kind": "llama", "url": "local"}
    result = abba.run_job(job, arm)
    assert result["start_ns"] <= result["ready_ns"] <= result["rows"][0]["start_ns"]
    assert result["inputs"]["roots"]["code"] == [97, 98]
    assert result["inputs"]["waves"][0][0]["suffix"] == [63]
    assert not result["errors"]
    with pytest.raises(ValueError):
        abba.run_job(job | {"root_n": 5}, arm)


def test_empty_text_is_not_raw_id_evidence(monkeypatch):
    monkeypatch.setattr(abba, "_post_json", lambda *_: (0.3, {"choices": [{"text": "hello"}]}))
    with pytest.raises(ValueError, match="raw output IDs"):
        abba.run_router("door", [2], 1, "local")


def test_job_evidence(monkeypatch):
    barrier = threading.Barrier(4, timeout=5)
    waves = [[{"id": f"{wave}-{i}", "root": "r", "suffix": [wave, i]} for i in range(4)] for wave in range(4)]
    job = {"roots": {"r": [2, 3, 4]}, "waves": waves, "n_gen": 3}

    def post(url, body):
        barrier.wait()
        wave, i = body["prompt"][-2:]
        assert body["cache_prompt"] and body["id_slot"] == i
        return 0.01, {
            "tokens": [i, 99],
            "stop_type": "eos",
            "id_slot": i,
            "timings": {"prompt_n": 2 if wave else 5, "cache_n": 3 if wave else 0},
        }

    monkeypatch.setattr(abba, "_post_json", post)
    run = abba.run_job(job, {"kind": "llama", "url": "local", "slots": [0, 1, 2, 3]})
    assert len(run["rows"]) == 16 and run["cache_n"] == 36 and run["prompt_n"] == 44
    assert abba.job_errors(run, run) == []
    for i in range(1, 4):
        assert max(r["end_ns"] for r in run["rows"] if r["group"] == i - 1) <= min(
            r["start_ns"] for r in run["rows"] if r["group"] == i
        )
    for change in (
        {"tokens": [0]},
        {"tokens": [0, 98]},
        {"finish": "limit"},
        {"error": "timeout"},
        {"prompt_n": 5},
        {"cache_n": None},
        {"prompt_sha": "changed"},
        {"tokens": []},
    ):
        other = copy.deepcopy(run)
        other["rows"][4].update(change)
        assert abba.job_errors(run, other)
    other = copy.deepcopy(run)
    other["rows"][4].update(cache_n=0, prompt_n=5)
    assert abba.job_errors(run, other, min_cache={"1-0": 3})
    other["rows"].pop()
    assert abba.job_errors(run, other)
    assert abba.job_errors(run, {})


def _stock_rows(monkeypatch):
    job = {
        "roots": {"a": [1]},
        "waves": [[{"root": "a", "suffix": [2], "id": "q1"},
                   {"root": "a", "suffix": [2], "id": "q2"}],
                  [{"root": "a", "suffix": [2], "id": "q3"},
                   {"root": "a", "suffix": [2], "id": "q4"}]],
        "n_gen": 2,
        "palindrome": True,
    }
    arm = {"kind": "llama", "url": "local"}

    def honest_post(url, body, *_):
        # root "a" is one token plus a one-token suffix, so the stub reports
        # the accounting a real cache-off server would: every input evaluated.
        evaluated = len(body["prompt"])
        return 0.1, {
            "tokens": [9],
            "stop_type": "eos",
            "timings": {"cache_n": 0, "prompt_n": evaluated},
        }

    monkeypatch.setattr(abba, "_post_json", honest_post)
    return abba.run_job(job, arm)


def test_promotion_requires_a_distinct_stock_reference(monkeypatch, tmp_path):
    import json as _json
    import sys as _sys

    result = _stock_rows(monkeypatch)
    cfg = tmp_path / "j.json"
    out = tmp_path / "o.json"
    cfg.write_text(_json.dumps({"job": result["inputs"], "arm": {"kind": "llama", "url": "local", "cache_prompt": False}, "out": str(out)}))
    monkeypatch.setattr(_sys, "argv", ["abba.py", str(cfg)])
    with pytest.raises(SystemExit, match="promotion requires"):
        abba.main()
    signed = copy.deepcopy(result)
    signed["arm"]["width"] = 1
    signed["signoff"] = "stock-serial-greedy"
    # rows already carry the stub's cache_n=0 / prompt_n=3 accounting
    assert not abba.promotion_errors(signed, result, min_cache={})
    # structural-only self-check: same inputs, same token stream
    assert not abba.job_errors(signed, result)
    # self-reference: a run compared to itself cannot promote
    assert abba.promotion_errors(signed, signed, min_cache={})
    self_ref = copy.deepcopy(signed)
    self_ref["self_reference"] = True
    assert abba.promotion_errors(self_ref, result, min_cache={})
    unsigned = copy.deepcopy(signed)
    unsigned.pop("signoff")
    assert abba.promotion_errors(unsigned, result, min_cache={})
    wide = copy.deepcopy(signed)
    wide["arm"]["width"] = 4
    assert abba.promotion_errors(wide, result, min_cache={})
    warm = copy.deepcopy(signed)
    for row in warm["rows"]:
        row["cache_n"] = 1
        row["prompt_n"] = row["prompt_n"] - 1
    assert abba.promotion_errors(warm, result, min_cache={})


def test_outer_palindrome_is_manifest_checked(monkeypatch):
    # Valid outer palindrome: the second half replays the first half's
    # requests in reverse. IDs are unique inside each half. The `broken`
    # job then breaks the reversal, so the manifest check must name it.
    job = {
        "roots": {"a": [1]},
        "waves": [[{"root": "a", "suffix": [2], "id": "x1"},
                   {"root": "a", "suffix": [3], "id": "x2"}],
                  [{"root": "a", "suffix": [4], "id": "x3"},
                   {"root": "a", "suffix": [5], "id": "x4"}],
                  [{"root": "a", "suffix": [5], "id": "x9"},
                   {"root": "a", "suffix": [4], "id": "x8"}],
                  [{"root": "a", "suffix": [3], "id": "x7"},
                   {"root": "a", "suffix": [2], "id": "x6"}]],
        "n_gen": 2,
        "palindrome": True,
    }
    monkeypatch.setattr(
        abba,
        "_post_json",
        lambda *_: (
            0.1,
            {"tokens": [9], "stop_type": "eos", "timings": {"cache_n": 0, "prompt_n": 3}},
        ),
    )
    good = abba.run_job(job, {"kind": "llama", "url": "local"})
    assert not any("palindrome" in e for e in good["errors"])
    assert good["inputs_sha256"]
    # Break the reversal: the mirrored wave must not match.
    broken = copy.deepcopy(job)
    broken["waves"][2] = [{"root": "a", "suffix": [2], "id": "x9"},
                          {"root": "a", "suffix": [4], "id": "x8"}]
    broken_out = abba.run_job(broken, {"kind": "llama", "url": "local"})
    assert any("palindrome" in e or "reversed" in e for e in broken_out["errors"])


def test_reject_incomplete_reference_and_unknown_hit(monkeypatch):
    job = {
        "roots": {"a": [1]},
        "waves": [[{"root": "a", "suffix": [2], "id": "q"}]],
        "n_gen": 2,
    }
    arm = {"kind": "llama", "url": "local"}
    monkeypatch.setattr(
        abba,
        "_post_json",
        lambda *_: (
            0.1,
            {
                "tokens": [9],
                "stop_type": "eos",
                "timings": {"cache_n": 1, "prompt_n": 1},
            },
        ),
    )
    result = abba.run_job(job, arm)
    assert abba.job_errors(result, result, min_cache={"unknown": 1})
    invalid = copy.deepcopy(result)
    invalid["rows"][0]["tokens"] = [True]
    assert abba.job_errors(invalid, invalid)
    invalid = copy.deepcopy(result)
    invalid["inputs"]["waves"][0].append({"root": "a", "suffix": [3], "id": "missing"})
    assert abba.job_errors(invalid, invalid)
    with pytest.raises(ValueError, match="suffix"):
        abba.run_job(job | {"max_suffix": 0}, arm)
    with pytest.raises(ValueError, match="n_gen"):
        abba.run_job(job | {"n_gen": -1}, arm)


def test_pressure_slots_and_budget(monkeypatch):
    roots = {r: [i] for i, r in enumerate("abc")}
    waves = [[{"id": str(i), "root": r, "suffix": [i]}] for i, r in enumerate("abacba")]
    job = {"roots": roots, "waves": waves, "root_n": 1, "max_suffix": 1, "n_gen": 1}

    def post(url, body):
        assert body["seed"] == 0 and body["cache_prompt"]
        return 0.1, {
            "tokens": [0],
            "stop_type": "eos",
            "id_slot": body["id_slot"],
            "timings": {"cache_n": 0, "prompt_n": 2},
        }

    monkeypatch.setattr(abba, "_post_json", post)
    arm = {"kind": "llama", "url": "local", "slots": [0, 1]}
    for mode, slots in [("sticky", [0, 1, 0, 0, 1, 0]), ("lru", [0, 1, 0, 1, 0, 1])]:
        run = abba.run_job(job, arm | {"placement": mode})
        assert [r["requested_slot"] for r in run["rows"]] == slots
        assert not run["errors"]
        assert run["wall_s"] == (run["end_ns"] - run["start_ns"]) / 1e9
        assert run["useful_ids_s"] == 6 / run["wall_s"]
        latencies = sorted((r["end_ns"] - r["release_ns"]) / 1e9 for r in run["rows"])
        assert run["p50_s"] == latencies[2] and run["p95_s"] == latencies[-1]
    for change in (
        {"waves": []},
        {"waves": waves + [[]]},
        {"waves": waves + waves},
        {"root_n": 0},
        {"n_gen": 0},
        {"roots": {"a": [2**32]}},
    ):
        with pytest.raises(ValueError):
            abba.run_job(job | change, arm)
    with pytest.raises(ValueError, match="serial"):
        abba.run_job(job | {"waves": [waves[0] + waves[1]]}, arm | {"placement": "lru"})


def test_public_root_session(monkeypatch):
    def post(url, body):
        assert url == "door/v1/completions"
        assert body["session"] == "attempt-1:a" and body["root_prefix"] == 2
        assert body["prompt"] == [3, 4, 6] and body["return_tokens"]
        return 0.1, {
            "choices": [{"text": "ok", "token_ids": [7], "finish_reason": "stop"}],
            "timings": {"cache_n": 2, "prompt_n": 1, "fills": 0, "root_epoch": 2, "root_n": 2},
        }

    monkeypatch.setattr(abba, "_post_json", post)
    job = {
        "roots": {"a": [3, 4]},
        "waves": [[{"id": "q", "root": "a", "suffix": [6]}]],
        "n_gen": 2,
    }
    run = abba.run_job(job, {"kind": "router", "url": "door", "model": "m", "session": "attempt-1"})
    assert not run["errors"] and run["rows"][0]["server_timings"]["root_epoch"] == 2


def test_hybrid_recovery_boundary():
    row = {
        "tokens": [7],
        "finish": "stop",
        "input_n": 5,
        "cache_n": 5,
        "prompt_n": 0,
        "server_timings": {},
    }
    assert abba._row_error(row, 2)
    row["server_timings"] = {"restored_n": 5, "boundary_logits": True}
    assert not abba._row_error(row, 2)
    row.update(cache_n=4, prompt_n=1)
    assert abba._row_error(row, 2)
    row["server_timings"] = {"restored_n": 4}
    assert not abba._row_error(row, 2)


def test_cache_off_rejects_hidden_hits(tmp_path, monkeypatch):
    import json
    import sys

    cfg = tmp_path / "job.json"
    out = tmp_path / "out.json"
    cfg.write_text(
        json.dumps(
            {
                "arm": {"kind": "llama", "url": "local", "cache_prompt": False},
                "job": {
                    "roots": {"a": [0]},
                    "waves": [[{"id": "q", "root": "a", "suffix": [9]}]],
                    "n_gen": 2,
                },
                "out": str(out),
            }
        )
    )

    def post(url, body):
        assert not body["cache_prompt"]
        return 0.1, {
            "tokens": [1, 3],
            "stop_type": "limit",
            "timings": {"cache_n": 1, "prompt_n": 1},
        }

    monkeypatch.setattr(abba, "_post_json", post)
    monkeypatch.setattr(sys, "argv", ["abba.py", str(cfg)])
    with pytest.raises(SystemExit, match="cache-off"):
        abba.main()
    receipt = json.loads(out.read_text())
    assert receipt["errors"] and "useful_ids_s" not in receipt and receipt["rows"][0]["tokens"] == [1, 3]


def test_lease_without_physical_reuse_is_not_a_hit(monkeypatch):
    timings = {"root_epoch": 1, "root_n": 64, "fills": 0, "cache_n": 4, "prompt_n": 69}

    def post(url, body):
        return 0.1, {
            "choices": [{"text": "ok", "token_ids": [9], "finish_reason": "stop"}],
            "timings": timings,
        }

    monkeypatch.setattr(abba, "_post_json", post)
    job = {"roots": {"a": [1] * 64}, "waves": [[{"id": "q", "root": "a", "suffix": [2] * 9}]], "n_gen": 2}
    arm = {"kind": "router", "url": "door", "model": "composer", "session": "probe"}
    result = abba.run_job(job, arm)
    assert result["errors"] and "useful_ids_s" not in result
    timings["fills"] = 1
    assert not abba.run_job(job, arm)["errors"]
    timings.update(fills=0, cache_n=64, prompt_n=9)
    assert not abba.run_job(job, arm)["errors"]
    del timings["root_epoch"]
    assert abba.run_job(job, arm)["errors"]
    for field, value in [
        ("root_epoch", 0),
        ("root_epoch", True),
        ("root_n", 63),
        ("fills", False),
        ("fills", 2),
    ]:
        timings.update(root_epoch=1, root_n=64, fills=0)
        timings[field] = value
        assert abba.run_job(job, arm)["errors"]
