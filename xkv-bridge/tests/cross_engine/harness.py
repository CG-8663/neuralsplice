"""Shared helpers for the two-engine runs: an f32 MLX model and the llama.cpp tool."""

import json
import os
import subprocess

import mlx.core as mx
from mlx_lm import load


def load_f32(hf_dir: str):
    model = load(hf_dir)[0]
    model.set_dtype(mx.float32)
    return model


def llama(tool, *args, env=None):
    r = subprocess.run(
        [tool, *map(str, args)], capture_output=True, text=True, check=True, env={**os.environ, **(env or {})}
    )
    return json.loads(r.stdout)
