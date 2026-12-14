#include <stdint.h>
#include <stdatomic.h>

_Static_assert(__atomic_always_lock_free(8, 0), "shared counters require lock-free 64-bit atomics");

uint64_t t2_write_begin(volatile _Atomic uint64_t *seq) {
    uint64_t odd = atomic_load_explicit(seq, memory_order_relaxed) | 1;
    if (odd == UINT64_MAX) odd = 1;  /* zero means unpublished */
    atomic_store_explicit(seq, odd, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);  /* odd before payload */
    return odd;
}

void t2_write_end(volatile _Atomic uint64_t *seq, uint64_t odd) {
    atomic_store_explicit(seq, odd + 1, memory_order_release);
}

uint64_t t2_read_begin(const volatile _Atomic uint64_t *seq) {
    return atomic_load_explicit(seq, memory_order_acquire);
}

uint64_t t2_read_end(const volatile _Atomic uint64_t *seq) {
    atomic_thread_fence(memory_order_acquire);  /* payload before recheck */
    return atomic_load_explicit(seq, memory_order_relaxed);
}
