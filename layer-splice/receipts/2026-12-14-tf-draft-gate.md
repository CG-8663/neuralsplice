# TensorFold draft gate

The generic worker no longer treats every DRAFT record as a hard protocol error before the engine is asked. `ls_engine_draft` is an optional hook. A missing hook returns -1. The worker then exits with `FLAG_DRAFT unsupported` and does not invent proposals from the target head.

The TensorFold adapter implements that hook and refuses with `draft unsupported: MTP head absent`. That is the explicit unsupported path. It is not an MTP implementation.

`tests/unit/test_flag_draft.py`: 4 passed. The stub backend still dies on DRAFT.

The live raw-ID parity command was not run. This host has no Qwen3.5 checkpoint and is not the Darwin Metal build host. `tests/test_tensorfold_mtp_live.py` fails closed when `TF_SRC`, `MODEL`, or `MTP` is unset, and it does not treat a path check as a passing receipt.
