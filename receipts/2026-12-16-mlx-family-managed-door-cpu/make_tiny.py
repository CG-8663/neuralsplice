"""A tiny random-weight Qwen3 pack mlx-lm loads like any HF/MLX model dir."""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models import qwen3

out, tok_src = Path(sys.argv[1]), Path(sys.argv[2])
attn = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
cfg = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_size=128, num_hidden_layers=4,
           intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           rms_norm_eps=1e-6, vocab_size=151936, max_position_embeddings=4096, rope_theta=1e6,
           tie_word_embeddings=True, torch_dtype="float32")
mx.random.seed(7)
model = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
# Peaky logits: wide weights give large top-1 margins, so argmax is not decided by rounding.
model.update(tree_map(lambda w: mx.random.normal(w.shape) * 0.6 if w.ndim == 2 else w, model.parameters()))
# A weak o_proj makes the next token mostly a function of the current one, so drafts can land.
for layer in model.model.layers:
    layer.self_attn.o_proj.weight = layer.self_attn.o_proj.weight * (attn / 0.6)
out.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(out / "model.safetensors"), dict(tree_flatten(model.parameters())))
(out / "config.json").write_text(json.dumps(cfg, indent=1))
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
          "added_tokens.json", "generation_config.json"):
    if (tok_src / f).exists():
        shutil.copy(tok_src / f, out / f)
print(out)
