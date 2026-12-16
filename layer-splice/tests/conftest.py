"""Suite-wide fixtures.

The SHM-mailbox tests load ``native/liblsp1.so`` through ctypes. On a fresh
checkout that file does not exist until ``make -C native`` runs, and the
failure surfaces as an opaque OSError mid-test. Build it here once per
session so ``pytest`` works before a manual make; hosts without a C
toolchain still fail the dependent tests honestly.
"""

import os
import shutil
import subprocess

import pytest

# Set before test collection imports NumPy; children inherit the same budget.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

# Unit tests must never read or write the operator's real per-box state
# (~/.local/state/neuralsplice). Persistence tests opt back in explicitly.
os.environ.setdefault("SPLICE_NO_PERSIST", "1")

# The omarchy MLX build refuses CPU tensor fallback in release builds when
# the Apple GPU ICD is absent, which turns every mlx.core op into a
# RuntimeError on non-Apple CI hosts. Allow the fallback here so the pure
# parity tests run anywhere; on Apple hardware the GPU is found anyway.
os.environ.setdefault("MLX_OMARCHY_ALLOW_NON_APPLE", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_NATIVE = os.path.normpath(os.path.join(_HERE, os.pardir, "native"))
_LIB = os.path.join(_NATIVE, "liblsp1.so")


@pytest.fixture(scope="session", autouse=True)
def _liblsp1_built():
    if os.environ.get("LSP1_LIB"):
        return
    if not (shutil.which("make") and (shutil.which("cc") or shutil.which("gcc"))):
        return
    # Let make check timestamps: a pre-existing liblsp1.so can be stale.
    subprocess.run(
        ["make", "-C", _NATIVE, "liblsp1.so"],
        check=True, capture_output=True, text=True)
