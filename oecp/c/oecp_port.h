/* OECP C11 portability floor for oecp/c.
 *
 * Scaffold only. oecp_shm.c remains the POSIX.1-2008 implementation and keeps
 * its existing -std=c99 build. This header is the portable floor for a future
 * Win32 mapping: it compiles as ISO C11 on both branches and does not include
 * <windows.h> or <sys/mman.h>, so a Linux host can type-check the Win32 names
 * with -D_WIN32.
 *
 * Alignment and region bounds match validate_mapped_header in oecp_shm.c and
 * NeuralSplice.XkvAlign.regionBoundsOk. The bitmask align-up is valid only for
 * power-of-two alignments; the Lean claim uses the division form, and
 * test_oecp_port.c checks they agree on 4, 32, 64 and 4096.
 */
#ifndef OECP_PORT_H
#define OECP_PORT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__STDC_VERSION__) && __STDC_VERSION__ < 201112L
#error "oecp_port.h requires C11 (-std=c11) as the portable floor"
#endif

#if defined(_WIN32)
#define OECP_PORT_WIN32 1
#define OECP_PORT_POSIX 0
#else
#define OECP_PORT_WIN32 0
#define OECP_PORT_POSIX 1
#endif

/* Opaque mapping handle. POSIX will be a mapped address; Win32 will be the
 * view pointer from MapViewOfFile. Neither side is implemented here. */
typedef void *oecp_port_view_t;

#if OECP_PORT_WIN32
typedef intptr_t oecp_port_fd_t;
#define OECP_PORT_VIEW_FAILED ((oecp_port_view_t)0)
#else
typedef int oecp_port_fd_t;
#define OECP_PORT_VIEW_FAILED ((oecp_port_view_t)(intptr_t)-1)
#endif

static inline bool oecp_port_is_pow2(uint64_t align) {
    return align != 0u && (align & (align - 1u)) == 0u;
}

/* Bitmask form of oecp_shm.c align_up. Caller must pass a power of two. */
static inline uint64_t oecp_port_align_up(uint64_t value, uint64_t align) {
    return (value + (align - 1u)) & ~(align - 1u);
}

/* Division form used by NeuralSplice.XkvAlign.alignUp. */
static inline uint64_t oecp_port_align_up_div(uint64_t value, uint64_t align) {
    return ((value + (align - 1u)) / align) * align;
}

/* Pure bounds check shared by a future Win32 open and the POSIX validator.
 * CRC, magic and version stay in the implementation. */
static inline bool oecp_port_region_bounds_ok(uint64_t file_size,
                                              uint32_t max_slots,
                                              uint64_t region_size,
                                              uint64_t dir_offset,
                                              uint64_t data_offset,
                                              uint64_t data_cap,
                                              uint64_t page,
                                              uint64_t cache_line,
                                              uint64_t slot_bytes,
                                              uint64_t dir_min) {
    uint64_t dir_bytes;

    if (page == 0u || cache_line == 0u || slot_bytes == 0u) {
        return false;
    }
    if (file_size < page || region_size < page || region_size > file_size) {
        return false;
    }
    if (max_slots == 0u || !oecp_port_is_pow2(page) || !oecp_port_is_pow2(cache_line)) {
        return false;
    }
    if ((dir_offset % cache_line) != 0u || dir_offset < dir_min) {
        return false;
    }
    if ((data_offset % page) != 0u || data_offset < page) {
        return false;
    }
    if (data_offset > region_size || dir_offset > data_offset) {
        return false;
    }
    if (slot_bytes != 0u && (uint64_t)max_slots > UINT64_MAX / slot_bytes) {
        return false;
    }
    dir_bytes = (uint64_t)max_slots * slot_bytes;
    if (dir_bytes > data_offset - dir_offset) {
        return false;
    }
    if (data_cap != region_size - data_offset) {
        return false;
    }
    return true;
}

#endif /* OECP_PORT_H */
