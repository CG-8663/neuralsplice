import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_engine import make_stack

from oecp.verify import build_receipt, run_verify


@pytest.fixture()
def stack():
    base, upstream, adapter = make_stack()
    yield base
    adapter.shutdown()
    upstream.shutdown()


def test_verify_pass_on_conforming_shim(stack):
    res, caps = run_verify(stack, None, steps=4, timeout=10)
    assert res.tests["T0.1"] == "pass"
    assert res.tests["T0.2"] == "pass"
    assert res.tests["T0.3"] == "pass"
    assert res.tests["T0.4"] == "pass"
    for tid in ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
        assert res.tests[tid] == "skip"
    receipt = build_receipt(stack, caps, res, 4)
    assert receipt["verdict"] == "PASS"
    assert receipt["schema"] == "oecp-conformance-v1"
    assert receipt["engine"]["name"] == "fake-engine"


def test_verify_fails_on_dead_endpoint():
    res, caps = run_verify("http://127.0.0.1:1", None, steps=4, timeout=2)
    assert res.tests["T0.1"] == "fail"
    receipt = build_receipt("http://127.0.0.1:1", caps, res, 4)
    assert receipt["verdict"] == "FAIL"


def test_verify_main_exit_codes(stack, capsys):
    from oecp.verify import main

    assert main(["--endpoint", stack, "--steps", "4", "--timeout", "10"]) == 0
    out = capsys.readouterr().out
    assert "verdict: PASS" in out
    assert main(["--endpoint", "http://127.0.0.1:1", "--timeout", "2"]) == 1
