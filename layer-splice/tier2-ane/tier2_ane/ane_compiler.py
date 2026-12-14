"""MIL emitter and mil-hwxc ANEC package compiler for TemporalNeuralController."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np

from .model import HIDDEN_DIM, INPUT_DIM, TemporalNeuralController

DEFAULT_MIL_HWXC = Path(
    os.environ.get("ANE_COMPILER_BIN")
    or Path.home() / "src/mil-hwx-compiler/build/mil-hwxc"
)


def make_blobfile(weights_f32: np.ndarray) -> bytes:
    """Create a CoreML BLOBFILE with the 128-byte header mil-hwxc reads at offset 64."""
    payload = np.asarray(weights_f32, dtype=np.float16).astype("<f2").tobytes(order="C")
    header = bytearray(128)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(payload), 128)
    return bytes(header) + payload


def _mil_matmul_relu(blob_name: str, rows: int = 1, width: int = INPUT_DIM) -> str:
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{rows}, {width}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, [{width}, {width}]> W = const()[name = string("W"), val = tensor<fp16, [{width}, {width}]>(BLOBFILE(path = string("@model_path/{blob_name}"), offset = uint64(64)))];
    tensor<fp16, [{rows}, {width}]> h = matmul(x = x, y = W, transpose_x = f, transpose_y = t)[name = string("h")];
    tensor<fp16, [{rows}, {width}]> y = relu(x = h)[name = string("y")];
  }} -> (y);
}}
"""


def _mil_matmul_linear(blob_name: str) -> str:
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [1, {HIDDEN_DIM}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, [{HIDDEN_DIM}, {HIDDEN_DIM}]> W = const()[name = string("W"), val = tensor<fp16, [{HIDDEN_DIM}, {HIDDEN_DIM}]>(BLOBFILE(path = string("@model_path/{blob_name}"), offset = uint64(64)))];
    tensor<fp16, [1, {HIDDEN_DIM}]> y = matmul(x = x, y = W, transpose_x = f, transpose_y = t)[name = string("y")];
  }} -> (y);
}}
"""


def compile_anec_package(
    model: TemporalNeuralController,
    out_dir: str | Path,
    *,
    target: str = "H13",
    compiler_bin: str | Path = DEFAULT_MIL_HWXC,
) -> Path:
    """Compile the temporal projection, or all three layers for legacy packages."""
    compiler = Path(compiler_bin)
    if not compiler.is_file():
        raise FileNotFoundError(f"mil-hwxc binary not found at {compiler}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_root = out / "blobs"
    model_root.mkdir(exist_ok=True)

    model.save(out / "weights.npz")

    specs = [
        ("layer1", "w1.bin", model.W1, _mil_matmul_relu("w1.bin"), ["--schedule", "chain"]),
        ("layer2", "w2.bin", model.W2, _mil_matmul_relu("w2.bin"), ["--schedule", "chain"]),
        ("head", "w3.bin", model.W3, _mil_matmul_linear("w3.bin"), []),
    ]

    if model.temporal:
        specs = [("temporal", "temporal.bin", model.temporal.projection,
                  _mil_matmul_relu("temporal.bin", 64, 1024), ["--schedule", "chain"])]

    program_meta = {}
    for stage, blob_name, w_arr, mil_src, extra_flags in specs:
        (model_root / blob_name).write_bytes(make_blobfile(w_arr))
        mil_path = out / f"{stage}.mil"
        mil_path.write_text(mil_src)
        stage_out = out / stage
        if stage_out.exists():
            shutil.rmtree(stage_out)
        cmd = [
            str(compiler),
            "--mil",
            str(mil_path),
            "--model-root",
            str(model_root),
            "--target",
            target,
            "--output",
            str(stage_out),
            *extra_flags,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"mil-hwxc failed on {stage} (target={target}): {res.stderr.strip()}"
            )
        man = json.loads((stage_out / "manifest.json").read_text())
        if len(man.get("programs", [])) != 1:
            raise RuntimeError(f"Expected 1 program for {stage}, got {len(man.get('programs', []))}")
        pinfo = man["programs"][0]
        program_meta[stage] = {
            "anec": f"{stage}/{pinfo['file']}",
            "encoder": pinfo["encoder"],
            "operation": pinfo["operation"],
            "taskDescriptors": pinfo["taskDescriptors"],
            "in_bytes": pinfo["inputs"][0]["allocationBytes"],
            "out_bytes": pinfo["outputs"][0]["allocationBytes"],
            "logical_bytes": pinfo["inputs"][0]["logicalBytes"],
            "in_nchw": pinfo["inputs"][0].get("nchw", [1, 1, 1, INPUT_DIM, INPUT_DIM * 2, INPUT_DIM * 2]),
            "out_nchw": pinfo["outputs"][0].get("nchw", [1, 1, 1, HIDDEN_DIM, HIDDEN_DIM * 2, HIDDEN_DIM * 2]),
        }

    meta = {
        "schema": "splice.tier2-ane-package.v2" if model.temporal else "splice.tier2-ane-package.v1",
        "target": target,
        "input_dim": 1024 if model.temporal else INPUT_DIM,
        "hidden_dim": 1024 if model.temporal else HIDDEN_DIM,
        "weights": "weights.npz",
        "stages": program_meta,
    }
    (out / "tier2_package.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out
