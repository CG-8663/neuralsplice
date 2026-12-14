"""TensorFold MTP live gate.

Run from the heterogeneous-composer root:

    TF_SRC=... MODEL=... MTP=... python3 -m pytest -q -x layer-splice/tests/test_tensorfold_mtp_live.py

Missing TF_SRC, MODEL, or MTP fails. This file does not skip. A target-only
verdict does not stand in for an MTP verdict, and the reverse is also false.
"""

import os

import pytest


def _need(name):
    value = os.environ.get(name, "")
    if not value:
        pytest.fail(f"{name} is required; missing inputs fail")
    if not os.path.exists(value):
        pytest.fail(f"{name} does not exist")
    return value


def test_tensorfold_mtp_live_inputs():
    tf_src = _need("TF_SRC")
    model = _need("MODEL")
    mtp = _need("MTP")
    # The live raw-ID gate is a separate process over real SHM. This host
    # check only admits the three paths. The parity run is the command in
    # the module docstring; do not treat a path check as a passing receipt.
    assert os.path.isdir(tf_src)
    assert os.path.exists(model)
    assert os.path.exists(mtp)
    pytest.fail(
        "live raw-ID parity was not executed: the Metal MTP path and the "
        "128-token serial-greedy comparison are not run by a path check"
    )
