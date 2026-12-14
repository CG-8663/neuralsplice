"""Exercise the worker's path resolver without requiring Metal or a model."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("c++"), reason="needs a C++17 compiler")
def test_metallib_follows_worker_not_cwd(tmp_path):
    backend = Path(__file__).resolve().parents[2] / "native/backends"
    worker = tmp_path / "bin/worker"
    worker.parent.mkdir()
    subprocess.run(["c++", "-std=c++17", "-I", backend, "-x", "c++", "-",
                    "-o", worker, *(["-ldl"] if sys.platform == "linux" else [])],
                   input='#include "splash_module.hpp"\n#include <iostream>\n'
                         'int main() { std::cout << splash_module_path(); }',
                   text=True, check=True)
    decoy = tmp_path / "build/splash.metallib"
    decoy.parent.mkdir()
    decoy.touch()
    module = worker.parent / "build/splash.metallib"
    module.parent.mkdir()
    module.touch()

    def resolve(override=""):
        env = dict(os.environ, SPLASH_METALLIB=override)
        return Path(subprocess.check_output([worker], cwd=tmp_path, env=env, text=True))

    assert resolve() == module.resolve()
    sibling = worker.parent / "splash.metallib"
    sibling.touch()
    assert resolve() == sibling.resolve()
    assert resolve(str(decoy)) == decoy
