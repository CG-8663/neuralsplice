"""Run in native/ with LLAMA_SRC, LLAMA_BUILD set to a PrismML checkout and shared build.

Needs ls-worker-prismml, splice-core, llama-tokenize and the fork's gguf-py dependencies.
The seeded GDN + attention + NextN model tests execution and parity, not trained acceptance or speed.
"""
import ctypes
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def write_fixture(path):
    sys.path.insert(0, str(Path(os.environ["LLAMA_SRC"]) / "gguf-py"))
    gguf = importlib.import_module("gguf")

    suffix = "dylib" if sys.platform == "darwin" else "so"
    lib = ctypes.CDLL(str(Path(os.environ["LLAMA_BUILD"]) / "bin" / f"libggml-base.{suffix}"))
    quantize = lib.quantize_row_ptq1_0_ref
    quantize.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64
    quantize.restype = None
    ptq = gguf.GGMLQuantizationType.PTQ1_0
    block, size = gguf.GGML_QUANT_SIZES[ptq]
    writer = gguf.GGUFWriter(path, "qwen35")
    writer.add_name("Seeded PTQ1 GDN and NextN test")
    writer.add_file_type(143)
    writer.add_quantization_version(2)
    for key, value in {
        "context_length": 1024, "embedding_length": 128, "block_count": 3, "nextn_predict_layers": 1,
        "feed_forward_length": 256, "attention.head_count": 2, "attention.head_count_kv": 1,
        "attention.key_length": 64, "attention.value_length": 64, "full_attention_interval": 2,
        "rope.dimension_count": 64, "ssm.conv_kernel": 4, "ssm.inner_size": 128, "ssm.state_size": 64,
        "ssm.time_step_rank": 2, "ssm.group_count": 1,
    }.items():
        writer.add_uint32("qwen35." + key, value)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_dimension_sections([8] * 4)
    tokens = ["<unk>", "<s>", "</s>", *(f"<0x{i:02X}>" for i in range(256)), "▁", *(chr(i) for i in range(33, 127))]
    tokens.extend(f"<pad{i}>" for i in range(384 - len(tokens)))
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_types([2, 3, 3] + [6] * 256 + [1] * (len(tokens) - 259))
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    rng = np.random.default_rng(242)

    def tensor(name, *shape, ternary=False):
        x = rng.normal(0, 0.04, shape).astype(np.float32)
        if "norm" in name:
            x.fill(1.0)
        if name.endswith("ssm_a"):
            x.fill(-0.8)
        if name == "output":
            # A shared, smaller set of likely tokens makes partial accepts observable on random weights.
            x[280:286] *= 8
        if not name.endswith((".bias", "ssm_a")):
            name += ".weight"
        if ternary:
            assert x.shape[1] % block == 0
            packed = np.empty((x.shape[0], x.shape[1] // block * size), dtype=np.uint8)
            quantize(x.ctypes.data, packed.ctypes.data, x.size)
            writer.add_tensor(name, packed, raw_dtype=ptq)
        else:
            writer.add_tensor(name, x)

    tensor("token_embd", len(tokens), 128, ternary=True)
    tensor("output_norm", 128)
    tensor("output", len(tokens), 128, ternary=True)
    for i in range(3):
        prefix = f"blk.{i}."
        tensor(prefix + "attn_norm", 128)
        tensor(prefix + "post_attention_norm", 128)
        tensor(prefix + "ffn_gate", 256, 128, ternary=True)
        tensor(prefix + "ffn_up", 256, 128, ternary=True)
        tensor(prefix + "ffn_down", 128, 256, ternary=True)
        if i == 0:
            tensor(prefix + "attn_qkv", 256, 128, ternary=True)
            tensor(prefix + "attn_gate", 128, 128, ternary=True)
            tensor(prefix + "ssm_conv1d", 256, 4)
            tensor(prefix + "ssm_dt.bias", 2)
            tensor(prefix + "ssm_a", 2)
            tensor(prefix + "ssm_beta", 2, 128)
            tensor(prefix + "ssm_alpha", 2, 128)
            tensor(prefix + "ssm_norm", 64)
            tensor(prefix + "ssm_out", 128, 128, ternary=True)
        else:
            tensor(prefix + "attn_q", 256, 128, ternary=True)
            tensor(prefix + "attn_k", 64, 128, ternary=True)
            tensor(prefix + "attn_v", 64, 128, ternary=True)
            tensor(prefix + "attn_output", 128, 128, ternary=True)
            tensor(prefix + "attn_q_norm", 64)
            tensor(prefix + "attn_k_norm", 64)
    tensor("blk.2.nextn.eh_proj", 128, 256)
    tensor("blk.2.nextn.enorm", 128)
    tensor("blk.2.nextn.hnorm", 128)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "seeded.gguf"
        write_fixture(target)
        subprocess.run([sys.executable, "test_managed_live.py", target, "--prismml-bonsai", "--n-ctx", "1024",
                        "--k", "2", "--n", "24", "--prompts", "2", "--", "--threads", "2", "--draft-n-max", "2"],
                       env={**os.environ, "LS_ECON_OFF": "1"}, check=True, timeout=120)
