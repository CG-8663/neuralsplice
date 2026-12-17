# GB10 verify-kernel static profile (#13295 profile-first step)

SASS/resource analysis of the NeuralSplice verify path in the patched
llama.cpp CUDA backend (`llama-cuda-verify.patch` on fb8774a7,
`libggml-cuda.so`, 153 `sm_121a` cubins) ahead of the matched ABBA panel.

- `gb10-verify-kernels.md` — findings: the patch adds no kernels, only a
  `verify_cols` template bool on `mul_mat_vec_q`/`mul_mat_vec_q_moe`; verify
  variants use fewer registers and less shared memory than the plain
  multi-column launch; per-launch SASS is ~32% smaller with the cost moved
  to z-plane weight re-reads served by L1/L2.
- `res45.txt` — `cuobjdump -res-usage` dump for cubin 45 (the Q4_K
  `mul_mat_vec_q` template family used by the Q4_K_M target).

Regenerate: `cuobjdump -xelf all libggml-cuda.so.1` to split cubins,
`cuobjdump -res-usage <cubin>` and `nvdisasm -c <cubin>` per function.
The full 21 MB nvdisasm listing (`sass45.txt`) is reproducible on the host
and intentionally not committed.

An nsys timeline of one managed-decode round (verify/draft/commit GPU-time
split) is queued behind the panel windows on the host GPU lock.
