# Coreglass x-ray: xray

Tools: cuda-xray:analyze, cuda-xray:analyze

## Compiler pressure / caveats
- [analyze] mul_mat_vec_q: local_memory_spill_heuristic [ok] — Heuristic (local/spill): No register spills, stack frame, or LDL/STL local-memory ops detected.
- [analyze] mul_mat_vec_q: global_coalescing_heuristic [medium] — Heuristic (coalescing): 100% of global memory ops are <=32-bit with zero 128-bit/async/TMA transfers. Consider vectorized 128-bit loads (float4/int4/ld.global.v
- [analyze] mul_mat_vec_q: 154 registers — occupancy cliff risk on sm_86
- [analyze] mul_mat_vec_q: 148 registers — occupancy cliff risk on sm_86
- [analyze] mul_mat_vec_q: 139 registers — occupancy cliff risk on sm_86

## Bottleneck attribution
| share | value | component | label | note | src |
|---|---|---|---|---|---|
| – | 154 registers | gpu | mul_mat_vec_q | 154 regs, occupancy 25.0 | `iq3xxs-w5-8.json` |
| – | 148 registers | gpu | mul_mat_vec_q | 148 regs, occupancy 25.0 | `iq3xxs-w5-8.json` |
| – | 139 registers | gpu | mul_mat_vec_q | 139 regs, occupancy 25.0 | `iq3xxs-w5-8.json` |

prov: measured = parsed counter; modeled = derived by a stated rule. No stand-in values: a missing ceiling renders as 'no ceiling'.
