/* Compile with -std=c11. Also built with -D_WIN32 to parse the other branch. */
#include "oecp_port.h"

#include <stdio.h>
#include <stdlib.h>

static int g_failed;

static void expect(int cond, const char *what) {
    if (!cond) {
        fprintf(stderr, "FAIL %s\n", what);
        g_failed = 1;
    }
}

static void check_align(uint64_t align) {
    uint64_t value;

    expect(oecp_port_is_pow2(align), "alignment is a power of two");
    for (value = 0u; value < align * 3u; value++) {
        uint64_t masked = oecp_port_align_up(value, align);
        uint64_t divided = oecp_port_align_up_div(value, align);
        if (masked != divided || (masked % align) != 0u || masked < value) {
            fprintf(stderr, "FAIL align %llu value %llu masked %llu div %llu\n",
                    (unsigned long long)align, (unsigned long long)value,
                    (unsigned long long)masked, (unsigned long long)divided);
            g_failed = 1;
            return;
        }
    }
    expect(oecp_port_align_up(0u, align) == 0u, "zero stays zero");
    expect(oecp_port_align_up(align, align) == align, "aligned value is fixed");
}

int main(void) {
    const uint64_t page = 4096u;
    const uint64_t line = 64u;
    const uint64_t slot = 64u;

    check_align(4u);
    check_align(32u);
    check_align(line);
    check_align(page);
    expect(!oecp_port_is_pow2(0u), "zero is not a power of two");
    expect(!oecp_port_is_pow2(24u), "24 is not a power of two");

    /* 2 slots, directory at 256, data at one page: 128 directory bytes fit. */
    expect(oecp_port_region_bounds_ok(page * 2u, 2u, page * 2u, 256u, page,
                                      page, page, line, slot, 256u),
           "fitting region is accepted");
    expect(!oecp_port_region_bounds_ok(page, 2u, page * 2u, 256u, page, page,
                                       page, line, slot, 256u),
           "region larger than the file is refused");
    expect(!oecp_port_region_bounds_ok(page * 2u, 2u, page * 2u, 250u, page, page,
                                       page, line, slot, 256u),
           "unaligned directory is refused");
    expect(!oecp_port_region_bounds_ok(page * 2u, 80u, page * 2u, 256u, page, page,
                                       page, line, slot, 256u),
           "directory that spills into data is refused");
    expect(!oecp_port_region_bounds_ok(page * 2u, 2u, page * 2u, 256u, page, page - 1u,
                                       page, line, slot, 256u),
           "data capacity must be region_size - data_offset");
    expect(!oecp_port_region_bounds_ok(page * 2u, 0u, page * 2u, 256u, page, page,
                                       page, line, slot, 256u),
           "zero slots are refused");

#if OECP_PORT_WIN32
    expect(OECP_PORT_VIEW_FAILED == (oecp_port_view_t)0, "Win32 null view is failure");
#else
    expect(OECP_PORT_VIEW_FAILED == (oecp_port_view_t)(intptr_t)-1, "POSIX map failure is -1");
#endif

    if (g_failed) {
        return EXIT_FAILURE;
    }
    printf("oecp_port: alignment and region bounds ok (%s)\n",
#if OECP_PORT_WIN32
           "win32-scaffold"
#else
           "posix-scaffold"
#endif
    );
    return EXIT_SUCCESS;
}
