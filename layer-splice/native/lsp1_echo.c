/* lsp1_echo - validation-ladder rung 1: C mailbox self-test.
 *
 * Forks a consumer child that echoes N records of a known pattern back over
 * a second channel; the parent produces, verifies bytes/shape/flags, and
 * reports round-trip latency. Exercises create/open, produce/consume,
 * backpressure, EOS, and the futex wake path across a real process boundary.
 *
 * Usage: lsp1_echo <session> [n_msgs] [payload_floats]
 */
#define _GNU_SOURCE
#include "lsp1.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *session = argc > 1 ? argv[1] : "echo0";
    int n_msgs = argc > 2 ? atoi(argv[2]) : 1000;
    int n_floats = argc > 3 ? atoi(argv[3]) : 2560; /* [1,1,2560] fp32-ish */
    uint64_t cap = (uint64_t) n_floats * 4;

    char p_ab[LSP1_PATH_MAX], p_ba[LSP1_PATH_MAX];
    lsp1_channel_path(p_ab, session, "a2b");
    lsp1_channel_path(p_ba, session, "b2a");
    /* A stale channel file from a dead run satisfies open_channel's
     * size/magic check instantly and serves seq/payload leftovers - the
     * session dir must be clean before producers/consumers attach. */
    unlink(p_ab);
    unlink(p_ba);

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }

    if (pid == 0) {
        /* child: consumer of a2b, producer of b2a (echo back +1.0f) */
        lsp1_channel *in = lsp1_channel_open(p_ab, false, 30.0);
        lsp1_channel *out = lsp1_channel_create(p_ba, "b2a", cap,
                                              LSP1_DTYPE_FP32, 3);
        if (!in || !out) {
            fprintf(stderr, "child: channel setup failed: %s\n",
                    strerror(errno));
            _exit(2);
        }
        float *buf = malloc(cap);
        for (int i = 0;; i++) {
            uint32_t shape[3], flags;
            int rc = lsp1_consume(in, buf, cap, shape, &flags, 30.0);
            if (rc <= 0) {
                fprintf(stderr, "child: consume rc=%d at i=%d\n", rc, i);
                _exit(3);
            }
            uint32_t n = shape[0] * shape[1] * shape[2];
            for (uint32_t j = 0; j < n; j++)
                buf[j] += 1.0f;
            bool end = !!(flags & LSP1_END_OF_SESSION);
            lsp1_produce(out, buf, n * 4, shape, 0, end);
            if (end)
                break;
        }
        _exit(0);
    }

    /* parent: producer of a2b, consumer of b2a */
    lsp1_channel *out = lsp1_channel_create(p_ab, "a2b", cap,
                                          LSP1_DTYPE_FP32, 3);
    lsp1_channel *in = lsp1_channel_open(p_ba, false, 30.0);
    if (!out || !in) {
        fprintf(stderr, "parent: channel setup failed: %s\n",
                strerror(errno));
        return 2;
    }

    float *send = malloc(cap), *recv = malloc(cap);
    uint32_t shape[3] = {1, 1, (uint32_t) n_floats};
    double best = 1e9, sum = 0;
    for (int i = 0; i < n_msgs; i++) {
        for (int j = 0; j < n_floats; j++)
            send[j] = (float) i + (float) j * 0.001f;
        bool end = (i == n_msgs - 1);
        double t0 = now_s();
        lsp1_produce(out, send, cap, shape, 0, end);
        uint32_t rshape[3], rflags;
        if (lsp1_consume(in, recv, cap, rshape, &rflags, 30.0) <= 0) {
            fprintf(stderr, "parent: consume timeout at i=%d\n", i);
            return 3;
        }
        double rtt = now_s() - t0;
        if (rtt < best)
            best = rtt;
        sum += rtt;
        if (rshape[0] != 1 || rshape[2] != (uint32_t) n_floats) {
            fprintf(stderr, "parent: bad shape at i=%d\n", i);
            return 4;
        }
        for (int j = 0; j < n_floats; j++) {
            float want = send[j] + 1.0f;
            if (fabsf(recv[j] - want) > 1e-6f) {
                fprintf(stderr, "parent: byte mismatch i=%d j=%d got %f "
                        "want %f\n", i, j, recv[j], want);
                return 5;
            }
        }
        if (end && !(rflags & LSP1_END_OF_SESSION)) {
            fprintf(stderr, "parent: EOS flag lost\n");
            return 6;
        }
    }
    int status;
    waitpid(pid, &status, 0);
    printf("lsp1_echo PASS: %d msgs x %lluB, best RTT %.2f us, "
           "avg RTT %.2f us (child exit %d)\n",
           n_msgs, (unsigned long long) cap, best * 1e6,
           sum / n_msgs * 1e6, WEXITSTATUS(status));
    return WEXITSTATUS(status);
}
