# Patches

## seq-shard (llama-kv-cache.cpp::init_batch)

```diff
diff --git a/src/llama-kv-cache.cpp b/src/llama-kv-cache.cpp
index 4ec7fb89c..e26618a52 100644
--- a/src/llama-kv-cache.cpp
+++ b/src/llama-kv-cache.cpp
@@ -757,14 +757,24 @@ llama_memory_context_ptr llama_kv_cache::init_batch(
     do {
         balloc.split_reset();
 
+        // batch-invariance: one ubatch per seq-set preserves every per-seq shape
+        static const bool seq_shard = getenv("LLAMA_SEQ_SHARD") != nullptr;
+
         std::vector<llama_ubatch> ubatches;
         while (true) {
-            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);
+            auto ubatch = seq_shard     ? balloc.split_seq(n_ubatch)
+                        : n_stream == 1 ? balloc.split_simple(n_ubatch)
+                        : embd_all      ? balloc.split_seq(n_ubatch)
+                        :                 balloc.split_equal(n_ubatch, true, 0);
 
             if (ubatch.n_tokens == 0) {
                 break;
             }
 
+            if (seq_shard) {
+                fprintf(stderr, "[SEQ_SHARD] ubatch n_tokens=%u n_seqs=%u\n", ubatch.n_tokens, ubatch.n_seqs);
+            }
+
             ubatches.push_back(std::move(ubatch)); // NOLINT
         }
 
```

## use-ref env gate (negative control; ggml-cpu.cpp + ggml-cpu.c)

```diff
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
```
