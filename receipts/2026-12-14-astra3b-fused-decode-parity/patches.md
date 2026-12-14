# Patches

Complete working-tree diff of llama-fork vs `97523346a` — the exact
tested state (includes the earlier-receipted GGML_USE_REF gate and the
barrier spin-then-yield hunk). `LLAMA_FUSED_DECODE=0` restores stock dispatch.

```diff
diff --git a/common/common.cpp b/common/common.cpp
index 657dcdbf5..b3e422b69 100644
--- a/common/common.cpp
+++ b/common/common.cpp
@@ -2334,6 +2334,9 @@ llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
         if (t.decision_order != 0) {
             llama_batch_ext_set_decision_order(res, idx, (llama_decision_order) t.decision_order);
         }
+        if (t.phase != 0) {
+            llama_batch_ext_set_phase(res, idx, t.phase);
+        }
     }
 
     return res;
diff --git a/common/common.h b/common/common.h
index cc6eef833..46593f19a 100644
--- a/common/common.h
+++ b/common/common.h
@@ -1107,6 +1107,7 @@ struct common_batch {
         llama_embd   state; // non-owning view of the data passed to set_embd_state(), data == NULL if none
         std::vector<llama_seq_id> seq_ids_extra; // see add_seq()
         int32_t      decision_order = 0; // see llama_batch_ext_set_decision_order()
+        int8_t       phase = 0;         // row phase: 0 = unknown, 1 = sampled decode row, 2 = non-decode
         int32_t      embd_row = -1; // see add_embd_row(), -1 if none
         int32_t      state_row = -1; // see set_embd_state_row(), -1 if none
     };
diff --git a/ggml/src/ggml-cpu/ggml-cpu.c b/ggml/src/ggml-cpu/ggml-cpu.c
index 40e93ccab..c28e04c48 100644
--- a/ggml/src/ggml-cpu/ggml-cpu.c
+++ b/ggml/src/ggml-cpu/ggml-cpu.c
@@ -606,8 +606,21 @@ void ggml_barrier(struct ggml_threadpool * tp) {
     }
 
     // wait for other threads
-    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
-        ggml_thread_cpu_relax();
+    // Hybrid spin-then-yield: pure spin burns a core for the whole barrier
+    // window, which under a concurrently loaded pool (custom ops that block
+    // in-kernel for ~2 ms, e.g. ANE ioctl waits) turns every graph node
+    // boundary into a full-width CPU tax. Spin briefly (peers that arrive
+    // fast still pay ~nothing), then yield the timeslice instead of
+    // monopolizing the core. The exit fence below is unchanged.
+    {
+        uint32_t spins = 0;
+        while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
+            if (++spins <= 2048u) {
+                ggml_thread_cpu_relax();
+            } else {
+                sched_yield();
+            }
+        }
     }
 
     // exit barrier (full seq-cst fence)
@@ -1470,7 +1483,7 @@ UseGgmlGemm2:;
 
         // these checks are needed to avoid crossing dim1 boundaries
         // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
-        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
+        if (params->use_ref || (nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
             num_rows_per_vec_dot = 1;
         }
         ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);
diff --git a/ggml/src/ggml-cpu/ggml-cpu.cpp b/ggml/src/ggml-cpu/ggml-cpu.cpp
index 297834001..6531e3b6c 100644
--- a/ggml/src/ggml-cpu/ggml-cpu.cpp
+++ b/ggml/src/ggml-cpu/ggml-cpu.cpp
@@ -7,6 +7,7 @@
 #include "amx/amx.h"
 
 #include <cctype>
+#include <cstdlib>
 #include <string>
 #include <vector>
 
@@ -229,7 +230,7 @@ ggml_backend_t ggml_backend_cpu_init(void) {
     ctx->work_size           = 0;
     ctx->abort_callback      = NULL;
     ctx->abort_callback_data = NULL;
-    ctx->use_ref             = false;
+    ctx->use_ref             = getenv("GGML_USE_REF") != nullptr;
 
     ggml_backend_t cpu_backend = new ggml_backend {
         /* .guid    = */ ggml_backend_cpu_guid(),
diff --git a/ggml/src/ggml-cpu/repack.cpp b/ggml/src/ggml-cpu/repack.cpp
index 9282ca299..4e914b01a 100644
--- a/ggml/src/ggml-cpu/repack.cpp
+++ b/ggml/src/ggml-cpu/repack.cpp
@@ -15,9 +15,150 @@
 #include <cstring>
 #include <cassert>
 #include <cstdio>  // for GGML_ASSERT
+#include <atomic>
+#include <vector>
+#include <cstdlib>
 
 #include "repack.h"
 
+#if defined(__AVX2__)
+// ASTRA-3b: fused multi-row q4_K_8x8_q8_K GEMV. Weight tile is unpacked once
+// per (x,b,sb) and applied to N independent single-token decode rows; each
+// row keeps the stock ggml_gemv_q4_K_8x8_q8_K op order and independent
+// accumulators, so results are bit-identical to N stock nr=1 calls.
+// Dispatched only when op_params[0] marks all rows as independent decode rows.
+#define ASTRA3B_F32Cx8_REARRANGE_LOAD(x, arrangeMask) \
+    _mm256_cvtph_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) x), arrangeMask))
+static void astra3b_gemv_q4Kx8_fused_rows(int n, char * dst_base, size_t dst_row_stride,
+                                          const void * vx, const char * src1_base,
+                                          size_t src1_row_stride, int64_t dst_col_off,
+                                          int N, int nc) {
+    // src1 rows are contiguous block_q8_K (flagged ops quantize per row via
+    // from_float, identical to the serial nrows==1 path).
+    const int nb = n / QK_K;
+    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
+    __m128i deltamask = _mm_set_epi8(15,14,7,6,13,12,5,4,11,10,3,2,9,8,1,0);
+    __m128i scalemask = _mm_set_epi8(7,7,3,3,6,6,2,2,5,5,1,1,4,4,0,0);
+    __m256i finalpermutemask = _mm256_set_epi32(7,5,3,1,6,4,2,0);
+    const __m256i m4b = _mm256_set1_epi8(0x0F);
+    const int64_t b_nb = n / QK_K;
+
+    const block_q4_Kx8 * b_ptr_start = (const block_q4_Kx8 *)vx;
+
+    for (int64_t x = 0; x < nc / 8; x++) {
+        const block_q4_Kx8 * b_ptr = b_ptr_start + (x * b_nb);
+        __m256 acc_row[8], acc_min_rows[8];
+        for (int y = 0; y < N; y++) { acc_row[y] = _mm256_setzero_ps(); acc_min_rows[y] = _mm256_setzero_ps(); }
+
+        for (int64_t b = 0; b < nb; b++) {
+            const __m256 col_scale_f32 = ASTRA3B_F32Cx8_REARRANGE_LOAD(b_ptr[b].d, deltamask);
+            const __m256 col_dmin_f32  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b_ptr[b].dmin)));
+
+            __m256  row_scale_f32[8];
+            __m256i q8s[8], iacc_b[8], iacc_min_b[8];
+            for (int y = 0; y < N; y++) {
+                const block_q8_K * a_ptr = (const block_q8_K *)(src1_base + y * src1_row_stride) + b;
+                row_scale_f32[y] = _mm256_set1_ps(a_ptr->d);
+                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)(a_ptr->bsums));
+                q8s[y] = _mm256_castsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
+                q8s[y] = _mm256_permute2f128_si256(q8s[y], q8s[y], 0);
+                iacc_b[y] = _mm256_setzero_si256(); iacc_min_b[y] = _mm256_setzero_si256();
+            }
+
+            for (int sb = 0; sb < QK_K / 64; sb++) {
+                const __m256i r0 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + sb*256));
+                const __m256i r1 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 32 + sb*256));
+                const __m256i r2 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 64 + sb*256));
+                const __m256i r3 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 96 + sb*256));
+                const __m256i r4 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs +128 + sb*256));
+                const __m256i r5 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs +160 + sb*256));
+                const __m256i r6 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs +192 + sb*256));
+                const __m256i r7 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs +224 + sb*256));
+
+                const __m256i w00a=_mm256_and_si256(r0,m4b), w00b=_mm256_and_si256(r1,m4b);
+                const __m256i w01a=_mm256_and_si256(r2,m4b), w01b=_mm256_and_si256(r3,m4b);
+                const __m256i w02a=_mm256_and_si256(r4,m4b), w02b=_mm256_and_si256(r5,m4b);
+                const __m256i w03a=_mm256_and_si256(r6,m4b), w03b=_mm256_and_si256(r7,m4b);
+                const __m256i w10a=_mm256_and_si256(_mm256_srli_epi16(r0,4),m4b), w10b=_mm256_and_si256(_mm256_srli_epi16(r1,4),m4b);
+                const __m256i w11a=_mm256_and_si256(_mm256_srli_epi16(r2,4),m4b), w11b=_mm256_and_si256(_mm256_srli_epi16(r3,4),m4b);
+                const __m256i w12a=_mm256_and_si256(_mm256_srli_epi16(r4,4),m4b), w12b=_mm256_and_si256(_mm256_srli_epi16(r5,4),m4b);
+                const __m256i w13a=_mm256_and_si256(_mm256_srli_epi16(r6,4),m4b), w13b=_mm256_and_si256(_mm256_srli_epi16(r7,4),m4b);
+
+                uint32_t utmp_0[4], utmp_1[4];
+                memcpy(utmp_0, b_ptr[b].scales + 24*sb, 12);
+                utmp_0[3] = ((utmp_0[2]>>4)&kmask2)|(((utmp_0[1]>>6)&kmask3)<<4);
+                const uint32_t uaux_0 = utmp_0[1]&kmask1;
+                utmp_0[1] = (utmp_0[2]&kmask2)|(((utmp_0[0]>>6)&kmask3)<<4);
+                utmp_0[2] = uaux_0; utmp_0[0] &= kmask1;
+                memcpy(utmp_1, b_ptr[b].scales + 12 + sb*24, 12);
+                utmp_1[3] = ((utmp_1[2]>>4)&kmask2)|(((utmp_1[1]>>6)&kmask3)<<4);
+                const uint32_t uaux_1 = utmp_1[1]&kmask1;
+                utmp_1[1] = (utmp_1[2]&kmask2)|(((utmp_1[0]>>6)&kmask3)<<4);
+                utmp_1[2] = uaux_1; utmp_1[0] &= kmask1;
+
+                const __m128i mins_and_scales_0 = _mm_set_epi32(utmp_0[3],utmp_0[2],utmp_0[1],utmp_0[0]);
+                const __m256i scales_0 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(mins_and_scales_0, scalemask));
+                const __m128i mins_and_scales_1 = _mm_set_epi32(utmp_1[3],utmp_1[2],utmp_1[1],utmp_1[0]);
+                const __m256i scales_1 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(mins_and_scales_1, scalemask));
+                const __m256i mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(mins_and_scales_0,78), _mm_shuffle_epi32(mins_and_scales_1,78)));
+
+                for (int y = 0; y < N; y++) {
+                    const block_q8_K * a_ptr = (const block_q8_K *)(src1_base + y * src1_row_stride) + b;
+                    __m256i lhs_vec_00 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a_ptr->qs + sb*64)));
+                    __m256i lhs_vec_01 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a_ptr->qs + 16 + sb*64)));
+                    __m256i lhs_vec_10 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a_ptr->qs + 32 + sb*64)));
+                    __m256i lhs_vec_11 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a_ptr->qs + 48 + sb*64)));
+                    lhs_vec_00 = _mm256_permute2f128_si256(lhs_vec_00,lhs_vec_00,0);
+                    lhs_vec_01 = _mm256_permute2f128_si256(lhs_vec_01,lhs_vec_01,0);
+                    lhs_vec_10 = _mm256_permute2f128_si256(lhs_vec_10,lhs_vec_10,0);
+                    lhs_vec_11 = _mm256_permute2f128_si256(lhs_vec_11,lhs_vec_11,0);
+
+                    __m256i iacc_0 = _mm256_setzero_si256(), iacc_1 = _mm256_setzero_si256();
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(w00a,_mm256_shuffle_epi32(w00b,177),170), _mm256_shuffle_epi32(lhs_vec_00,0)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w00a,177),w00b,170), _mm256_shuffle_epi32(lhs_vec_00,85)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(w01a,_mm256_shuffle_epi32(w01b,177),170), _mm256_shuffle_epi32(lhs_vec_00,170)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w01a,177),w01b,170), _mm256_shuffle_epi32(lhs_vec_00,255)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(w02a,_mm256_shuffle_epi32(w02b,177),170), _mm256_shuffle_epi32(lhs_vec_01,0)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w02a,177),w02b,170), _mm256_shuffle_epi32(lhs_vec_01,85)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(w03a,_mm256_shuffle_epi32(w03b,177),170), _mm256_shuffle_epi32(lhs_vec_01,170)));
+                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w03a,177),w03b,170), _mm256_shuffle_epi32(lhs_vec_01,255)));
+                    iacc_0 = _mm256_madd_epi16(iacc_0, scales_0);
+
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(w10a,_mm256_shuffle_epi32(w10b,177),170), _mm256_shuffle_epi32(lhs_vec_10,0)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w10a,177),w10b,170), _mm256_shuffle_epi32(lhs_vec_10,85)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(w11a,_mm256_shuffle_epi32(w11b,177),170), _mm256_shuffle_epi32(lhs_vec_10,170)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w11a,177),w11b,170), _mm256_shuffle_epi32(lhs_vec_10,255)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(w12a,_mm256_shuffle_epi32(w12b,177),170), _mm256_shuffle_epi32(lhs_vec_11,0)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w12a,177),w12b,170), _mm256_shuffle_epi32(lhs_vec_11,85)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(w13a,_mm256_shuffle_epi32(w13b,177),170), _mm256_shuffle_epi32(lhs_vec_11,170)));
+                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(w13a,177),w13b,170), _mm256_shuffle_epi32(lhs_vec_11,255)));
+                    iacc_1 = _mm256_madd_epi16(iacc_1, scales_1);
+
+                    const __m256i iacc_sb = _mm256_add_epi32(iacc_0, iacc_1);
+                    const __m256i q8s_sb = _mm256_shuffle_epi32(q8s[y], 0);
+                    const __m256i iacc_min_sb = _mm256_madd_epi16(q8s_sb, mins_01);
+                    q8s[y] = _mm256_bsrli_epi128(q8s[y], 4);
+                    iacc_b[y] = _mm256_add_epi32(iacc_b[y], iacc_sb);
+                    iacc_min_b[y] = _mm256_add_epi32(iacc_min_b[y], iacc_min_sb);
+                }
+            }
+
+            for (int y = 0; y < N; y++) {
+                acc_row[y]      = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b[y]),     _mm256_mul_ps(col_scale_f32, row_scale_f32[y]), acc_row[y]);
+                acc_min_rows[y] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b[y]), _mm256_mul_ps(col_dmin_f32,  row_scale_f32[y]), acc_min_rows[y]);
+            }
+        }
+
+        for (int y = 0; y < N; y++) {
+            acc_row[y] = _mm256_permutevar8x32_ps(acc_row[y], finalpermutemask);
+            float * dst_row = (float *)(dst_base + y * dst_row_stride) + dst_col_off;
+            _mm256_storeu_ps(dst_row + x*8, _mm256_sub_ps(acc_row[y], acc_min_rows[y]));
+        }
+    }
+}
+#endif // __AVX2__
+
+
 #if defined(__GNUC__)
 #pragma GCC diagnostic ignored "-Woverlength-strings"
 #endif
@@ -4634,6 +4775,21 @@ template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PAR
 
         GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= (const char *) params->wdata + params->wsize);
 
+#if defined(__AVX2__)
+        // ASTRA-3b: merged decode ubatch — all src1 rows are independent
+        // single-token rows; run the fused multi-row GEMV (stock-B1 arithmetic
+        // per row, weight tile unpacked once).
+        if (op->op_params[0] == 1 && nrows >= 2 && nrows <= 8 &&
+            std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 8 &&
+            PARAM_TYPE == GGML_TYPE_Q8_K) {
+            astra3b_gemv_q4Kx8_fused_rows((int) ne00, dst_ptr, nb1,
+                                          src0_ptr + src0_start * nb01,
+                                          src1_ptr, src1_col_stride,
+                                          src0_start, (int) nrows, (int) ncols);
+            return;
+        }
+#endif
+
         // If there are more than three rows in src1, use gemm; otherwise, use gemv.
         if (nrows > 3) {
             gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
@@ -4690,16 +4846,19 @@ template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PAR
         // INFO: Quantization is done in planes to avoid extra complexity in chunking.
         // Flattening dimensions not multiple of INTER_SIZE would require extra handling depending on how
         // the planes are broadcast.
+        const bool per_row_quant = (op->op_params[0] == 1);
         for (int64_t i12 = 0; i12 < ne12; i12++) {
             char * data_ptr  = (char *) src1->data + i12 * nb12;
             char * wdata_ptr = wdata + i12 * nbw2;
 
-            for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
-                ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
-                                                            (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
+            if (!per_row_quant) {
+                for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
+                    ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
+                                                                (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
+                }
             }
 
-            const int64_t i11_processed = ne11 - ne11 % 4;
+            const int64_t i11_processed = per_row_quant ? 0 : ne11 - ne11 % 4;
             for (int64_t i11 = i11_processed + ith; i11 < ne11; i11 += nth) {
                 from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
             }
diff --git a/src/llama-batch.cpp b/src/llama-batch.cpp
index 7fce6624f..328f008ad 100644
--- a/src/llama-batch.cpp
+++ b/src/llama-batch.cpp
@@ -261,6 +261,14 @@ bool llama_batch_allocr::init(
         }
     }
 
+    phase.assign(n_tok, 0);
+    for (int32_t i = 0; i < n_tok; ++i) {
+        phase[i] = batch_inp.tokens[i].phase;
+        if (phase[i] != 0) {
+            phase_known = true;
+        }
+    }
+
     //
     // set up the internal llama_batch to point to our owned arrays
     //
@@ -353,6 +361,7 @@ bool llama_batch_allocr::init(
             /*.output       =*/ batch.logits,
             /*.type         =*/ is_embd_vec.empty() ? nullptr : is_embd_vec.data(),
             /*.decision_order =*/ decision_order.empty() ? nullptr : decision_order.data(),
+            /*.phase          =*/ phase_known ? phase.data() : nullptr,
             /*.data         =*/ {},
         };
 
@@ -579,6 +588,7 @@ llama_ubatch llama_batch_allocr::ubatch_reserve(uint32_t n_seq_tokens, uint32_t
         /*.output       =*/ udata->output.data(),
         /*.type         =*/ nullptr,
         /*.decision_order =*/ nullptr,
+        /*.phase          =*/ nullptr,
         /*.data         =*/ std::move(udata),
     };
 
@@ -827,6 +837,30 @@ llama_ubatch llama_batch_allocr::split_equal(uint32_t n_ubatch, bool sequential,
     return ubatch_add(idxs, n_seqs, true);
 }
 
+bool llama_batch_allocr::has_nondecode() const {
+    if (!phase_known) {
+        return false;
+    }
+    for (size_t i = 0; i < used.size(); ++i) {
+        if (!used[i] && phase[i] != 1) {
+            return true;
+        }
+    }
+    return false;
+}
+
+bool llama_batch_allocr::has_multi_unused() const {
+    for (const auto & [set, idxs] : seq_set_map) {
+        uint32_t n_unused = 0;
+        for (const auto & idx : idxs) {
+            if (!used[idx] && ++n_unused > 1) {
+                return true;
+            }
+        }
+    }
+    return false;
+}
+
 llama_ubatch llama_batch_allocr::split_seq(uint32_t n_ubatch) {
     // find the first unused token
     uint32_t cur_idx = 0;
@@ -887,6 +921,8 @@ void llama_batch_allocr::clear() {
     seq_id_unq  .clear();
     output      .clear();
     decision_order.clear();
+    phase         .clear();
+    phase_known = false;
 
     for (auto & cur : seq_pos) {
         cur.clear();
@@ -943,6 +979,7 @@ llama_ubatch llama_batch_allocr::ubatch_add(const std::vector<int32_t> & idxs, u
     udata->output    .resize(n_tokens);
     udata->type      .resize(mixed ? n_tokens : 0);
     udata->decision_order.resize(decision_order.empty() ? 0 : n_tokens);
+    udata->phase         .resize(phase_known ? n_tokens : 0);
 
     udata->batch_idxs = idxs;
     udata->seq_id_data.reserve(n_tokens);
@@ -985,6 +1022,10 @@ llama_ubatch llama_batch_allocr::ubatch_add(const std::vector<int32_t> & idxs, u
             udata->decision_order[i] = decision_order[idxs[i]];
         }
 
+        if (phase_known) {
+            udata->phase[i] = phase[idxs[i]];
+        }
+
         for (int s = 0; s < udata->n_seq_id[i]; ++s) {
             const llama_seq_id seq_id = batch.seq_id[idxs[i]][s];
 
@@ -1030,6 +1071,7 @@ llama_ubatch llama_batch_allocr::ubatch_add(const std::vector<int32_t> & idxs, u
         /*.output       =*/ udata->output.data(),
         /*.type         =*/ mixed ? udata->type.data() : nullptr,
         /*.decision_order =*/ udata->decision_order.empty() ? nullptr : udata->decision_order.data(),
+        /*.phase          =*/ udata->phase         .empty() ? nullptr : udata->phase         .data(),
         /*.data         =*/ std::move(udata),
     };
 
@@ -1513,6 +1555,14 @@ bool llama_batch_ext_set_decision_order(llama_batch_ext * batch, int32_t idx, ll
     return batch->set_decision_order(idx, order);
 }
 
+bool llama_batch_ext_set_phase(llama_batch_ext * batch, int32_t idx, int8_t phase) {
+    if (idx < 0 || idx >= (int32_t) batch->tokens.size()) {
+        return false;
+    }
+    batch->tokens[idx].phase = phase;
+    return true;
+}
+
 // llama_batch_compat
 
 void llama_batch_compat::init(llama_batch_ext & dst, const llama_batch & batch_inp, size_t n_embd_row) {
diff --git a/src/llama-batch.h b/src/llama-batch.h
index d16662898..2d7cc5aff 100644
--- a/src/llama-batch.h
+++ b/src/llama-batch.h
@@ -61,6 +61,7 @@ struct llama_ubatch {
     int8_t       *  output;     // [n_tokens]         | i   | -
     int8_t       *  type;       // [n_tokens]         | i   | -     (mixed ubatch only, 0 - token, 1 - embd)
     int32_t      *  decision_order; // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_decision_order()
+    int8_t       *  phase;          // [n_tokens], NULL if unknown: 1 = sampled decode row, 2 = non-decode (prefill/embd)
 
     struct data_t {
         std::vector<llama_token>    token;
@@ -76,6 +77,7 @@ struct llama_ubatch {
         std::vector<int8_t>         output;
         std::vector<int8_t>         type;
         std::vector<int32_t>        batch_idxs;  // original batch index for each token
+        std::vector<int8_t>         phase;       // per-token row phase, empty if unknown
         std::vector<int32_t>        decision_order;
 
         std::vector<llama_seq_id> seq_id_data;
@@ -121,6 +123,7 @@ struct llama_batch_ext {
         int32_t      state_row = -1; // row of ctx_state_src's h_nextn device buffer used as state, -1 if none
         bool         output = false; // TODO: have dedicated output flags
         int32_t      decision_order = 0; // see llama_batch_ext_set_decision_order()
+        int8_t       phase = 0;         // row phase: 0 = unknown, 1 = sampled decode row, 2 = non-decode
         std::unordered_set<llama_seq_id> seq_ids;
         std::array<llama_pos, GGML_MROPE_SECTIONS> pos = {0, 0, 0, 0};
     };
@@ -192,6 +195,12 @@ public:
     // n_keep_tail = minimum trailing tokens of a seq that must land in the same ubatch
     llama_ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail);
 
+    // true if any sequence set still has more than one unused (unconsumed) token
+    bool has_multi_unused() const;
+
+    // true if the phase array is marked and any remaining unused token is not a decode row
+    bool has_nondecode() const;
+
     // sequence-set-wise split - each ubatch contains a single sequence-set
     // TODO: extend to support multiple _full_ sequences in the ubatch
     llama_ubatch split_seq(uint32_t n_ubatch);
@@ -241,6 +250,8 @@ private:
     std::vector<int32_t>        seq_idx;
     std::vector<int8_t>         output;
     std::vector<int32_t>        decision_order; // empty if no entry has one
+    std::vector<int8_t>         phase;          // per-token row phase; empty/0-filled if unknown
+    bool                        phase_known = false;
 
     using pos_set_t = std::set<llama_pos>;
     using seq_cpl_t = std::vector<bool>;
diff --git a/src/llama-context.cpp b/src/llama-context.cpp
index 670adcc02..1f43da1dc 100644
--- a/src/llama-context.cpp
+++ b/src/llama-context.cpp
@@ -1899,6 +1899,24 @@ llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, ll
         //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
     }
 
+    // ASTRA-3b: flag MUL_MAT nodes whose src1 rows are all independent
+    // single-token decode rows (merged decode ubatch) so the repack path can
+    // run the fused multi-row GEMV that preserves per-row stock-B1 arithmetic.
+    // Default-on; LLAMA_FUSED_DECODE=0 is the opt-out kill switch.
+    {
+        static const bool fused_decode =
+            getenv("LLAMA_FUSED_DECODE") == nullptr || getenv("LLAMA_FUSED_DECODE")[0] != '0';
+        bool all_decode = false;
+        if (fused_decode && ubatch.phase && ubatch.n_tokens >= 2 && ubatch.n_tokens <= 8 &&
+            ubatch.n_seqs_unq == ubatch.n_tokens) {
+            all_decode = true;
+            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
+                all_decode &= ubatch.phase[i] == 1;
+            }
+        }
+        llama_graph_flag_fused_decode_rows(res->get_gf(), all_decode);
+    }
+
     const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
     if (status != GGML_STATUS_SUCCESS) {
         LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
diff --git a/src/llama-ext.h b/src/llama-ext.h
index a9a08e97e..a9d7684be 100644
--- a/src/llama-ext.h
+++ b/src/llama-ext.h
@@ -147,6 +147,9 @@ enum llama_decision_order {
 // The embeddings output has one value per entry: row i is the score of option i
 LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);
 
+// mark row idx as a sampled decode row (1) or non-decode (2); 0 = unknown
+LLAMA_API bool llama_batch_ext_set_phase(struct llama_batch_ext * batch, int32_t idx, int8_t phase);
+
 // Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
 LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);
 
diff --git a/src/llama-graph.cpp b/src/llama-graph.cpp
index 847a3e1ec..d9a4b2839 100644
--- a/src/llama-graph.cpp
+++ b/src/llama-graph.cpp
@@ -4413,6 +4413,16 @@ void llm_graph_context::build_pooling(
     ggml_build_forward_expand(gf, cur);
 }
 
+void llama_graph_flag_fused_decode_rows(ggml_cgraph * gf, bool enabled) {
+    const int n_nodes = ggml_graph_n_nodes(gf);
+    for (int i = 0; i < n_nodes; i++) {
+        ggml_tensor * n = ggml_graph_node(gf, i);
+        if (n->op == GGML_OP_MUL_MAT) {
+            n->op_params[0] = enabled;
+        }
+    }
+}
+
 void llm_graph_context::build_logits() const {
     // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
     if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
diff --git a/src/llama-graph.h b/src/llama-graph.h
index 636a1c54b..6be366beb 100644
--- a/src/llama-graph.h
+++ b/src/llama-graph.h
@@ -46,6 +46,10 @@ enum llm_graph_type {
     LLM_GRAPH_TYPE_DECODER_MTP,
 };
 
+// ASTRA-3b: mark every MUL_MAT node in gf so the repack backend runs the
+// fused multi-row GEMV for independent single-token decode rows.
+void llama_graph_flag_fused_decode_rows(ggml_cgraph * gf, bool enabled);
+
 enum llm_fused_op {
     LLM_FUSED_OP_FLASH_ATTN,
     LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
diff --git a/src/llama-kv-cache-dsv4.cpp b/src/llama-kv-cache-dsv4.cpp
index ef1be94a2..01d2ec565 100644
--- a/src/llama-kv-cache-dsv4.cpp
+++ b/src/llama-kv-cache-dsv4.cpp
@@ -169,6 +169,7 @@ static llama_ubatch dsv4_build_raw_write_ubatch(const llama_ubatch & ubatch) {
         /*.output       =*/ data->output.data(),
         /*.type         =*/ nullptr,
         /*.decision_order =*/ nullptr,
+        /*.phase          =*/ nullptr,
         /*.data         =*/ data,
     };
 
diff --git a/src/llama-kv-cache.cpp b/src/llama-kv-cache.cpp
index 4ec7fb89c..bdce70046 100644
--- a/src/llama-kv-cache.cpp
+++ b/src/llama-kv-cache.cpp
@@ -757,14 +757,31 @@ llama_memory_context_ptr llama_kv_cache::init_batch(
     do {
         balloc.split_reset();
 
+        // batch-invariance: one ubatch per seq-set preserves every per-seq shape
+        static const bool seq_shard = getenv("LLAMA_SEQ_SHARD") != nullptr;
+
+        // serial-equivalence: shard any ubatch containing multi-token seqs
+        // (prefill) so each seq's prefill keeps its stock serial shape; pure
+        // decode ubatches stay merged for the fused repack GEMV path.
+        static const bool fused_dec = !getenv("LLAMA_FUSED_DECODE") || getenv("LLAMA_FUSED_DECODE")[0] != '0';
+
         std::vector<llama_ubatch> ubatches;
         while (true) {
-            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);
+            auto ubatch = seq_shard                              ? balloc.split_seq(n_ubatch)
+                        : embd_all                               ? balloc.split_seq(n_ubatch)
+                        : (fused_dec && (balloc.has_multi_unused() || balloc.has_nondecode())) ? balloc.split_seq(n_ubatch)
+                        : n_stream == 1                          ? balloc.split_simple(n_ubatch)
+                        :                                          balloc.split_equal(n_ubatch, true, 0);
 
             if (ubatch.n_tokens == 0) {
                 break;
             }
 
+            if (seq_shard || getenv("LLAMA_UBATCH_LOG")) {
+                fprintf(stderr, "[UBATCH] n_tokens=%u n_seqs=%u n_seq_tokens=%u n_seqs_unq=%u eq=%u\n",
+                        ubatch.n_tokens, ubatch.n_seqs, ubatch.n_seq_tokens, ubatch.n_seqs_unq, ubatch.b_equal_seqs);
+            }
+
             ubatches.push_back(std::move(ubatch)); // NOLINT
         }
 
diff --git a/tools/server/server-context.cpp b/tools/server/server-context.cpp
index 5d9726796..d9e7a7b5f 100644
--- a/tools/server/server-context.cpp
+++ b/tools/server/server-context.cpp
@@ -252,7 +252,39 @@ struct server_batch {
                 view.add(t.token, t.pos[0], t.id_slot, t.output);
             }
             view.tokens.back().decision_order = t.decision_order;
+            view.tokens.back().phase = t.is_prompt ? 2 : 1;
+        }
+    }
+
+    // ASTRA-3b: largest valid render end for fused decode. Each contiguous
+    // per-slot span is either included whole or - for prefill spans - cut
+    // only at a multiple of n_ubatch, the chunk boundaries serial (np1)
+    // processing would emit. Decode-only spans may end anywhere.
+    int32_t render_end(int32_t off, int32_t n_max, int32_t n_ubatch) const {
+        const int32_t lim = std::min<int32_t>(off + n_max, size());
+        int32_t end = off;
+        for (int32_t i = off; i < lim;) {
+            int32_t j = i + 1;
+            while (j < size() && tokens[j].id_slot == tokens[i].id_slot) j++;
+            bool prompt_span = false;
+            for (int32_t k = i; k < j; k++) {
+                prompt_span |= tokens[k].is_prompt;
+            }
+            if (j <= lim) {
+                end = j;
+            } else if (!prompt_span) {
+                end = lim;
+            } else {
+                const int32_t take = (lim - i) / n_ubatch * n_ubatch;
+                if (take > 0) {
+                    end = i + take;
+                } else {
+                    break; // cannot take an aligned piece - stop before the span
+                }
+            }
+            i = j;
         }
+        return end > off ? end : lim; // degenerate: fall back to stock shape
     }
 };
 
@@ -1582,9 +1614,17 @@ private:
         // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
         // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
         {
-            const int32_t n_batch = llama_n_batch(ctx_tgt);
-            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
-            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
+            const int32_t n_batch  = llama_n_batch(ctx_tgt);
+            const int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
+            const int32_t n_embd   = llama_model_n_embd_inp(model_tgt);
+            // ASTRA-3b: fused decode lets a prefill span overfill the batch by
+            // one n_ubatch chunk per slot so decode rows cannot truncate a
+            // seq's chunk at a non-serial boundary (see render_end()).
+            static const bool fused_dec = !getenv("LLAMA_FUSED_DECODE") || getenv("LLAMA_FUSED_DECODE")[0] != '0';
+            const int32_t n_alloc = fused_dec
+                ? std::max(n_batch + params_base.n_parallel * n_ubatch, params_base.n_parallel)
+                : std::max(n_batch, params_base.n_parallel);
+            batch.init(ctx_tgt, n_alloc, n_embd);
         }
 
         // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
@@ -3646,8 +3686,11 @@ private:
 
         int32_t off_next = 0;
         int32_t n_batch = llama_n_batch(ctx_tgt);
+        static const bool fused_dec = !getenv("LLAMA_FUSED_DECODE") || getenv("LLAMA_FUSED_DECODE")[0] != '0';
         for (int32_t off = 0; off < batch.size(); off = off_next) {
-            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
+            const int32_t n_tokens = fused_dec
+                ? batch.render_end(off, std::min(n_batch, batch.size() - off), llama_n_ubatch(ctx_tgt)) - off
+                : std::min(n_batch, batch.size() - off);
             try {
                 scoped_timer t(t_decode, n_decode);
                 // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()
@@ -3989,6 +4032,12 @@ private:
         int32_t n_batch  = llama_n_batch(ctx_tgt);
         int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
 
+        // ASTRA-3b: keep each seq's prefill contributions ending on the n_ubatch
+        // boundaries of its own stream - the chunk shapes serial (np1) processing
+        // emits. render_end() then emits those spans as serial-shape ubatches.
+        static const bool fused_align = !getenv("LLAMA_FUSED_DECODE") || getenv("LLAMA_FUSED_DECODE")[0] != '0';
+        const int32_t n_batch_max = fused_align ? batch.n_tokens_alloc : n_batch;
+
         auto & alora_scale       = batch.alora_scale;
         auto & alora_disabled_id = batch.alora_disabled_id;
 
@@ -3997,7 +4046,7 @@ private:
             bool add_ok = true; // false means the batch is full, skip remaining slots
 
             iterate(slots, [&](server_slot & slot) {
-                if (!add_ok || batch.size() >= n_batch) {
+                if (!add_ok || batch.size() >= n_batch_max) {
                     return; // batch is full, skip remaining slots
                 }
 
@@ -4483,8 +4532,29 @@ private:
 
                     const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
 
+                    // ASTRA-3b: this slot's prefill contribution must end on an
+                    // n_ubatch boundary of its own stream (or at prompt end) so
+                    // the emitted ubatches match serial shapes. When the shared
+                    // space cannot hold a full chunk, overfill by one chunk -
+                    // render_end() splits it into a separate serial-shape sub-batch.
+                    const int32_t n_consumed0 = slot.prompt.n_tokens();
+                    const int32_t n_left      = slot.task->n_tokens() - n_consumed0;
+                    const int32_t n_room      = n_batch - batch.size();
+                    int32_t n_quota = n_room;
+                    if (fused_align) {
+                        const int32_t n_aligned = n_room - (n_consumed0 + n_room) % n_ubatch;
+                        if (n_left <= n_room) {
+                            n_quota = n_left;
+                        } else if (n_aligned > 0) {
+                            n_quota = n_aligned;
+                        } else {
+                            n_quota = std::min(n_left, n_ubatch - n_consumed0 % n_ubatch);
+                        }
+                    }
+
                     // add prompt tokens for processing in the current batch
-                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
+                    while (slot.prompt.n_tokens() < slot.task->n_tokens() &&
+                           (int32_t)(batch.size() - n_tokens_prev) < n_quota) {
                         // get next token to process
                         llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                         if (cur_tok == LLAMA_TOKEN_NULL) {
@@ -4517,6 +4587,9 @@ private:
                             /* pos       = */ slot.prompt.tokens.pos_next(),
                             /* output    = */ slot.need_embd(),
                             /* is_prompt = */ true);
+                        if (!add_ok) {
+                            break; // batch alloc reached - leave count aligned below
+                        }
                         if (!slot.task->decision.order.empty()) {
                             batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                         }
@@ -4554,6 +4627,21 @@ private:
                         }
                     }
 
+                    // ASTRA-3b: roll back trailing rows past this seq's last
+                    // n_ubatch boundary when the prompt is not complete - an
+                    // early break (space, checkpoint, alora, decision) must not
+                    // leave a non-serial chunk boundary. Deferred rows retry
+                    // on the next round.
+                    if (fused_align && slot.prompt.n_tokens() < slot.task->n_tokens()) {
+                        const int32_t n_bad = std::min<int32_t>(
+                            (int32_t)(slot.prompt.n_tokens() % n_ubatch),
+                            (int32_t)(batch.size() - n_tokens_prev));
+                        if (n_bad > 0) {
+                            slot.prompt.tokens.keep_first(slot.prompt.tokens.size() - n_bad);
+                            batch.truncate(batch.size() - n_bad);
+                        }
+                    }
+
                     // the number of tokens added to the batch for the current slot
                     const auto n_tokens_cur = batch.size() - n_tokens_prev;
 

```
