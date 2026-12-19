"""One constant matvec per bank, with a dense fp16 row at the start of each surface."""

from __future__ import annotations

import ctypes as ct
import os
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .ane_compiler import make_blobfile
from .ane_runtime import _LibANEBinding, _PreparedStage, find_libane_python
from .horizon import WIDTH

MIL = '''program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 256]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    tensor<fp16, [256, 256]> w = const()[name = string("w"),
      val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 256]> y = matmul(transpose_x = f, transpose_y = f, x = x, y = w)[name = string("y")];
  } -> (y);
}
'''


def emit(root: Path, bank, target: str, compiler: Path) -> Path:
    """Emit only the two chip-native Linux formats or the source for Apple's compiler."""
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    mil = root / 'model.mil'
    mil.write_text(MIL)
    blob = bytearray(make_blobfile(bank.weights))
    struct.pack_into('<II', blob, 0, 1, 2)
    (root / 'weights.bin').write_bytes(blob)
    if target == 'macos':
        return mil
    suffix = {'H17': 'hwx', 'H18G': 'anep'}[target]
    out = root / 'compiled'
    args = [compiler, '--target', target, '--mil', mil, '--model-root', root, '--output', out]
    if target == 'H18G':
        # libane_h18res converts the compiler's embedded vector into a writable input at retain.
        seed = root / 'seed.fp16'
        seed.write_bytes(bytes(WIDTH * 2))
        args.extend(['--input', seed])
    subprocess.run(args, check=True, timeout=60)
    program = out / f'program-0.{suffix}'
    if not program.is_file():
        raise RuntimeError(f'compiler did not produce {program}')
    return program


@contextmanager
def linux_projection(program: Path, device: int):
    library = find_libane_python()
    if library is None:
        raise RuntimeError('set LIBANE_PYTHON_SO to the ABI-3/H18-resident build')
    binding = _LibANEBinding(library, device)
    # The H17 HWX __FVMLIB output reserves 128 KiB even for the 512-byte logical row.
    output_bytes = 0x20000 if program.suffix == '.hwx' else 0x4000
    stage = _PreparedStage(binding, program, 0x4000, output_bytes)

    def project(x):
        stage.in_view[:] = x
        stage.run()
        return stage.out_view.copy()  # The next submit reuses the DMA staging buffer.

    try:
        yield project
    finally:
        stage.close()


@contextmanager
def mac_projection(mil: Path, dylib: Path):
    lib = ct.CDLL(os.fspath(dylib.resolve()))
    lib.horizon_open.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.horizon_open.restype = ct.c_void_p
    vector = np.ctypeslib.ndpointer(dtype=np.float16, shape=(WIDTH,), flags='C_CONTIGUOUS')
    lib.horizon_eval.argtypes = [ct.c_void_p, vector, vector]
    lib.horizon_eval.restype = ct.c_int
    lib.horizon_close.argtypes = [ct.c_void_p]
    lib.horizon_close.restype = None
    handle = lib.horizon_open(os.fsencode(mil), os.fsencode(mil.with_name('weights.bin')))
    if not handle:
        raise RuntimeError('Apple ANE compile/load failed')

    def project(x):
        scores = np.empty(WIDTH, dtype=np.float16)
        if lib.horizon_eval(handle, x, scores):
            raise RuntimeError('Apple ANE evaluation failed')
        return scores

    try:
        yield project
    finally:
        lib.horizon_close(handle)
