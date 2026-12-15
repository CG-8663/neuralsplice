import json
import os
import sys
import time

import pytest
from splice_e2e_verify import CHILDREN, cleanup, parse_sse_frames, p1_evaluate, p4_evaluate, select_pillars, spawn


def run(n, remote=None, local=None, rep=0):
    r = {"n_tokens": n, "rep": rep}
    if remote is not None:
        r["remote"] = remote
    if local is not None:
        r["local"] = local
    return r


def remote(fd=None, margins=None, ready=1.0):
    return {"first_difference": fd, "margins": margins or [],
            "timings": {"ready_s": ready}}


def local(margins=None, ready=2.0):
    return {"margins": margins or [], "timings": {"ready_s": ready}}


# -- local spawn (the recorded pid must be the service's own pgid) --------


def test_local_spawn_records_the_setsid_leader(tmp_path):
    pid = spawn(None, "sleep 120", str(tmp_path / "spawn.log"))
    try:
        # the echoed pid arrives before the child's setsid exec lands;
        # poll until it leads its own group so cleanup's `kill -- -pid`
        # is proven to reach the service, not a wrapper
        for _ in range(40):
            if os.getpgid(pid) == pid:
                break
            time.sleep(0.05)
        assert os.getpgid(pid) == pid
    finally:
        cleanup()
    # the reparented corpse is reaped by init; give it a moment
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"service pid {pid} survived cleanup")


def test_cleanup_survives_a_dead_child():
    CHILDREN.append((None, 2**22))  # pid that cannot exist
    cleanup()  # must not raise


# -- --pillars selection (invalid selection must not pass) --------

def test_select_pillars_accepts_all():
    selected, bad = select_pillars("1,2,3,4")
    assert selected == ["1", "2", "3", "4"] and not bad


def test_select_pillars_accepts_subset():
    selected, bad = select_pillars("2,4")
    assert selected == ["2", "4"] and not bad


@pytest.mark.parametrize("text", ["1,x", "9", "1,,2", "", "  ", "1,", "0", "xkv"])
def test_select_pillars_rejects_unknown_and_empty(text):
    selected, bad = select_pillars(text)
    assert bad


def test_main_rejects_invalid_pillars_before_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "splice_e2e_verify.py", "--repo", str(tmp_path), "--out", str(tmp_path / "o"),
        "--inputs", str(tmp_path), "--prefill-addr", "127.0.0.1",
        "--decode-addr", "127.0.0.1", "--pillars", "1,9"])
    with pytest.raises(SystemExit) as exc:
        import splice_e2e_verify
        splice_e2e_verify.main()
    assert exc.value.code != 0
    assert not (tmp_path / "o" / "splice-e2e.json").exists()


# -- P1 near-tie gate (either side confident = real miss) --------

def test_p1_exact_parity_passes():
    rec = {"runs": [run(1023, remote=remote(), local=local()),
                    run(4095, remote=remote(), local=local())]}
    assert p1_evaluate(rec)["ok"] is True


def test_p1_near_tie_on_both_sides_passes():
    rec = {"runs": [run(1023,
                        remote=remote(fd=5, margins=[9.9] * 5 + [0.48] + [2.0] * 26),
                        local=local(margins=[9.9] * 5 + [1.03] + [2.0] * 26))]}
    out = p1_evaluate(rec)
    assert out["ok"] is True and out["near_tie_divergences"][0]["near_tie"] is True


def test_p1_confident_remote_miss_fails_even_when_local_near_tie():
    # the pre-fix gate accepted EITHER side < 1.25; remote at 1.75 with local at
    # 0.5 is a real divergence, not shared near-tie noise
    rec = {"runs": [run(4095,
                        remote=remote(fd=7, margins=[9.9] * 7 + [1.75] + [2.0] * 24),
                        local=local(margins=[9.9] * 7 + [0.50] + [2.0] * 24))]}
    out = p1_evaluate(rec)
    assert out["ok"] is False
    assert out["near_tie_divergences"][0]["near_tie"] is False


def test_p1_confident_both_sides_fails():
    rec = {"runs": [run(4095,
                        remote=remote(fd=7, margins=[9.9] * 7 + [1.75] + [2.0] * 24),
                        local=local(margins=[9.9] * 7 + [2.22] + [2.0] * 24))]}
    assert p1_evaluate(rec)["ok"] is False


def test_p1_divergence_without_local_run_fails():
    rec = {"runs": [run(4095, remote=remote(fd=3, margins=[1.0] * 4))]}
    assert p1_evaluate(rec)["ok"] is False


def test_p1_exact_parity_without_local_baseline_fails():
    # a remote run with first_difference null but no local run
    # used to pass with ready_wins: [] — a missing baseline is not parity
    rec = {"runs": [run(1023, remote=remote())]}
    out = p1_evaluate(rec)
    assert out["ok"] is False and out["ready_wins"] == [False]
    assert out["near_tie_divergences"][0]["missing_local_baseline"] is True


def test_p1_baseline_comes_from_the_same_row_not_another_repeat():
    # indexing locals by n_tokens overwrote repeat 0's baseline
    # with repeat 1's; each run must pair remote with ITS OWN row's local.
    # rep 0 diverges at token 4: its own local is near-tie (0.5) but rep 1's
    # local is confident (3.0). Pairing rep 0 with rep 1's local misreads the
    # miss — and vice versa.
    rep0 = run(128, rep=0,
               remote=remote(fd=4, margins=[9.9] * 4 + [1.6] + [2.0] * 27, ready=1.0),
               local=local(margins=[9.9] * 4 + [0.5] + [2.0] * 27, ready=2.0))
    rep1 = run(128, rep=1,
               remote=remote(ready=1.0),
               local=local(margins=[9.9] * 4 + [3.0] + [2.0] * 27, ready=2.0))
    out = p1_evaluate({"runs": [rep0, rep1]})
    # rep 0 fails: remote was confident (1.6), even though its local was a tie
    assert out["ok"] is False
    assert out["parity_runs"] == [False, True]
    assert out["ready_wins"] == [True, True]


def test_p1_ready_regression_fails_despite_parity():
    rec = {"runs": [run(1023, remote=remote(ready=3.0), local=local(ready=1.0))]}
    assert p1_evaluate(rec)["ok"] is False


def test_p1_empty_runs_fails():
    assert p1_evaluate({"runs": []})["ok"] is False


# -- SSE framing (streamed replies must be verified) --------------

def test_sse_frames_parse_and_require_done():
    body = ('data: {"choices": [{"text": " hi"}]}\n\n'
            'data: {"choices": [{"text": "", "finish_reason": "length"}]}\n\n'
            "data: [DONE]\n\n")
    frames, done = parse_sse_frames(body)
    assert len(frames) == 2 and done is True


def test_sse_missing_done_flagged():
    frames, done = parse_sse_frames('data: {"choices": [{"text": " hi"}]}\n\n')
    assert frames and done is False


def test_sse_malformed_frame_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_sse_frames("data: {not json}\n\n")


def test_sse_data_after_done_rejected():
    body = ('data: [DONE]\n\n'
            'data: {"choices": [{"text": "late"}]}\n\n')
    with pytest.raises(ValueError):
        parse_sse_frames(body)


def test_sse_duplicate_done_rejected():
    body = ('data: {"choices": [{"text": " hi"}]}\n\n'
            "data: [DONE]\n\ndata: [DONE]\n\n")
    with pytest.raises(ValueError):
        parse_sse_frames(body)


# -- P4 front-door receipt verdict (error bodies must not pass) --

XKV = "xkv:spark->apple via prefill-decode"
REQUIRED = {"splice", XKV, "single:apple"}


def good_p4_receipt():
    return {
        "models": {"data": [{"id": "splice"}, {"id": "single:apple"}, {"id": XKV}]},
        "completions_buffered": {"choices": [{"text": " hi"}], "usage": {"total_tokens": 5},
                                 "splice": {"mode": "single:apple"}},
        "completions_streamed": [{"choices": [{"text": " hi", "finish_reason": None}]},
                                 {"choices": [{"text": "", "finish_reason": "length"}]}],
        "chat_buffered": {"choices": [{"message": {"content": "OK."}}], "usage": {"total_tokens": 3}},
        "chat_streamed": [{"choices": [{"delta": {"content": "OK."}, "finish_reason": None}]},
                          {"choices": [{"delta": {}, "finish_reason": "stop"}]}],
        "status": {"engines": {"apple": {"healthy": True}, "spark": {"healthy": True}},
                   "modes": [{"mode": "single:apple", "runnable": True},
                             {"mode": XKV, "runnable": True}]},
        "plan": {"chosen": "single:apple", "modes": [{"mode": "single:apple"}]},
        "completions_xkv": {"splice": {"mode": XKV,
                                      "composer": {"forced": True,
                                                   "stages": {"kv_bytes": 1033220}}}},
    }


def test_p4_good_receipt_passes():
    assert p4_evaluate(good_p4_receipt(), REQUIRED, XKV)["ok"] is True


def test_p4_error_status_fails():
    r = good_p4_receipt()
    r["status"] = {"error": {"message": "engine unreachable", "code": 502}}
    out = p4_evaluate(r, REQUIRED, XKV)
    assert out["ok"] is False and any("status" in f for f in out["failures"])


def test_p4_error_plan_fails():
    r = good_p4_receipt()
    r["plan"] = {"error": "upstream 500"}
    assert p4_evaluate(r, REQUIRED, XKV)["ok"] is False


def test_p4_missing_mode_label_fails():
    r = good_p4_receipt()
    r["models"] = {"data": [{"id": "splice"}]}
    out = p4_evaluate(r, REQUIRED, XKV)
    assert out["ok"] is False and any("models" in f for f in out["failures"])


def test_p4_missing_handoff_fails():
    r = good_p4_receipt()
    r["completions_xkv"] = {"splice": {"mode": "single:apple", "composer": {"forced": False}}}
    assert p4_evaluate(r, REQUIRED, XKV)["ok"] is False


def test_p4_empty_receipt_fails():
    assert p4_evaluate({}, REQUIRED, XKV)["ok"] is False


def test_p4_stream_without_finish_frame_fails():
    # deltas + [DONE] without a terminal finish_reason is not a
    # completed stream
    r = good_p4_receipt()
    r["completions_streamed"] = [{"choices": [{"text": " hi", "finish_reason": None}]}]
    assert p4_evaluate(r, REQUIRED, XKV)["ok"] is False
    r = good_p4_receipt()
    r["chat_streamed"] = [{"choices": [{"delta": {"content": "OK."}, "finish_reason": None}]}]
    assert p4_evaluate(r, REQUIRED, XKV)["ok"] is False


def test_p4_finish_reason_null_everywhere_fails():
    r = good_p4_receipt()
    r["completions_streamed"] = [{"choices": [{"text": " hi"}]},
                                 {"choices": [{"text": "", "finish_reason": "length"}]}]
    assert p4_evaluate(r, REQUIRED, XKV)["ok"] is True


def test_p4_role_only_chat_delta_fails():
    # a delta carrying only {"role": "assistant"} is not content —
    # the streamed check must read delta.content, not the delta dict's truthiness
    r = good_p4_receipt()
    r["chat_streamed"] = [{"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
                          {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
    out = p4_evaluate(r, REQUIRED, XKV)
    assert out["ok"] is False and out["streamed_ok"] is False
