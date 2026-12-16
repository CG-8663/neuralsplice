# mlx-lm and oMLX under the managed door, token-exact (CPU, 2026-12-16)

`splice-door serve` on an MLX pack now routes draft and verify through the door on the
mlx family. This receipt runs the live gate
`layer-splice/tests/test_managed_engines_live.py` once per engine. Each run launches the
supervisor's own dry-run plan: the door, the target worker and the draft worker. It skips
the native-baseline trial, which only decides whether to keep the door.

| engine | worker | ids vs mlx-lm greedy | mode | offered | accepted |
|---|---|---|---|---|---|
| oMLX | `worker_omlx.py` (oMLX `BatchedEngine`) | 144/144 | managed-decode | 148 | 104 |
| mlx-lm | `worker_mlx.py` | 144/144 | managed-decode | 109 | 70 |

Accepted counts below offered mean rejections. Each rejection was rolled back by a COMMIT
trim, and every emitted id still equals the reference. Counts vary between runs because the
online controller picks the draft depth.

The packs are random-weight Qwen3 models (`make_tiny.py`, hashes in `summary.json`). This is a
protocol and parity receipt. It is not a speed result and not a hardware result. It does not
flip any `draft_verify` manifest claim (#12960).

Before this branch, oMLX could not serve the door at all:
1. The oMLX route spawned `worker_mlx.py`, not oMLX.
2. `worker_omlx.py` crashed on the door's `{1,1,0}` control records.
3. `worker_omlx.py` refused SEND_LOGITS, which the steered path asks for every round.

Rerun (all inputs required):

```sh
MLX_PY=<venv python with mlx[cpu]+mlx-lm (+oMLX deps)> MODEL=tiny-qwen3 DRAFT=tiny-qwen3-draft \
SPLICE_CORE_BIN=layer-splice/native/splice-core/zig-out/bin/splice-core OMLX_SRC=<omlx checkout> \
ENGINES=omlx,mlx-lm python -m pytest -q -s layer-splice/tests/test_managed_engines_live.py
```
