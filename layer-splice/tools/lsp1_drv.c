/* lsp1_drv — test-side channel ops for the lsp1 mailbox harness.
 * Lets a script create channels and push/pull single records without
 * re-implementing the SPSC/futex protocol.
 *
 *   lsp1_drv create  <shm_path> <name> <cap> <dtype> <ndim>
 *   lsp1_drv produce <shm_path> <file> <s0> <s1> <s2> <flags>
 *   lsp1_drv consume <shm_path> <file>
 *
 * produce reads the whole file as the payload; consume writes the whole
 * record payload to file and prints "shape=<s0>,<s1>,<s2> flags=<f>".
 */
#include "../native/lsp1.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *slurp(const char *path, uint64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(sz ? sz : 1);
    if (fread(buf, 1, sz, f) != (size_t)sz) { perror("read"); exit(2); }
    fclose(f);
    *n = (uint64_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 2; }
    if (!strcmp(argv[1], "create")) {
        if (argc < 7) return 2;
        lsp1_channel *ch = lsp1_channel_create(argv[2], argv[3],
            strtoull(argv[4], 0, 0), (uint32_t)atoi(argv[5]),
            (uint32_t)atoi(argv[6]));
        if (!ch) { perror("create"); return 1; }
        lsp1_channel_close(ch);
        return 0;
    }
    if (!strcmp(argv[1], "produce")) {
        if (argc < 8) return 2;
        uint64_t n;
        void *pay = slurp(argv[3], &n);
        lsp1_channel *ch = lsp1_channel_open(argv[2], false, 30.0);
        if (!ch) { perror("open"); return 1; }
        uint32_t shape[3] = { (uint32_t)atoi(argv[4]),
                              (uint32_t)atoi(argv[5]),
                              (uint32_t)atoi(argv[6]) };
        uint32_t flags = (uint32_t)atoi(argv[7]);
        lsp1_produce(ch, pay, n, shape, flags,
                     !!(flags & LSP1_END_OF_SESSION));
        lsp1_channel_close(ch);
        free(pay);
        return 0;
    }
    if (!strcmp(argv[1], "consume")) {
        if (argc < 4) return 2;
        lsp1_channel *ch = lsp1_channel_open(argv[2], false, 30.0);
        if (!ch) { perror("open"); return 1; }
        if (lsp1_wait(ch, 60.0) != 1) {
            fprintf(stderr, "consume timeout\n"); return 1;
        }
        uint32_t shape[3], flags;
        uint64_t nb = 0;
        const void *rec = lsp1_peek(ch, shape, &flags, &nb);
        FILE *f = fopen(argv[3], "wb");
        if (fwrite(rec, 1, nb, f) != nb) { perror("write"); return 1; }
        fclose(f);
        printf("shape=%u,%u,%u flags=%u\n", shape[0], shape[1], shape[2],
               flags);
        lsp1_ack(ch);
        lsp1_channel_close(ch);
        return 0;
    }
    fprintf(stderr, "usage\n");
    return 2;
}
