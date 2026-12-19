/* LSP1 - LayerSplice ABI v1 SPSC shared-memory mailbox. See lsp1.h.
 *
 * Ordering contract (matches layersplice/mailbox.py):
 * seq words are 32-bit acquire/release accesses (ldar/stlr on aarch64,
 * plain mov on x86_64 TSO). The producer releases write_seq AFTER the
 * payload is fully stored; the consumer acquire-loads write_seq before
 * touching the payload, then release-stores read_seq to ack. Futex sleeps
 * use the last OBSERVED stale seq as the expected value - never a fresh
 * re-read, or an interleaved wake is lost and both sides park.
 * FUTEX_PRIVATE is never set: the key must resolve to the shared page.
 */
#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#include "lsp1.h"

#include <errno.h>
#include <fcntl.h>
#ifdef __APPLE__
#include <sys/syslimits.h>
#else
#include <linux/futex.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
/* macOS futex equivalent: xnu __ulock_wait/__ulock_wake with the
 * UL_COMPARE_AND_WAIT_SHARED opcode keys on the SHARED page, so it works
 * across processes on MAP_SHARED memory. The private opcode
 * (UL_COMPARE_AND_WAIT, 1) keys on the calling task's address space and
 * cannot cross-process wake (probe on M1 Ultra/Darwin 25.6: wake returns
 * -2 with a live waiter on the shared page). Declared extern:
 * sys/ulock.h is not in the public SDK. Credit: lsp1-tensorfold
 * branch - the SHARED opcode was verified there at 2.00us RTT. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value,
                        uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr,
                        uint64_t wake_value);
#define LSP1_UL_WAIT_SHARED 3u           /* UL_COMPARE_AND_WAIT_SHARED  */
#define LSP1_UL_WAKE_ALL    0x00000100u  /* ULF_WAKE_ALL                */
#define FUTEX_WAIT 0 /* local op selector, translated in futex_op */
#define FUTEX_WAKE 1
#endif

/* Header field offsets */
#define OFF_MAGIC   0
#define OFF_ABI     4
#define OFF_DTYPE   8
#define OFF_NDIM    12
#define OFF_CAP     16
#define OFF_NAME    24
#define OFF_WSEQ    64
#define OFF_RSEQ    128
#define OFF_SHAPE   192
#define OFF_FLAGS  204

struct lsp1_channel {
    uint8_t *mm;
    size_t   size;
    uint64_t capacity;
    uint32_t seen; /* consumer's last-acked write_seq */
    char     name[25];
};

static uint32_t rd32(const lsp1_channel *ch, size_t off) {
    uint32_t v;
    memcpy(&v, ch->mm + off, sizeof v);
    return v;
}

static void wr32(lsp1_channel *ch, size_t off, uint32_t v) {
    memcpy(ch->mm + off, &v, sizeof v);
}

/* Acquire/release on the seq words. GCC/Clang builtins emit ldar/stlr on
 * aarch64, plain mov on x86_64 - the userspace spin path stays correctly
 * ordered without a syscall. */
static uint32_t load_acq(const lsp1_channel *ch, size_t off) {
    return __atomic_load_n((const uint32_t *)(ch->mm + off),
                           __ATOMIC_ACQUIRE);
}

static void store_rel(lsp1_channel *ch, size_t off, uint32_t v) {
    __atomic_store_n((volatile uint32_t *)(ch->mm + off), v,
                     __ATOMIC_RELEASE);
}

/* Wait/wake primitives. On macOS these map to shared-ulock; on Linux to
 * futex. Both take the STALE observed seq as the expected value. */
static int futex_op(volatile uint32_t *uaddr, int op, uint32_t val,
                    const struct timespec *timeout) {
#ifdef __APPLE__
    int rc;
    if (op == FUTEX_WAKE) {
        rc = __ulock_wake(LSP1_UL_WAIT_SHARED | LSP1_UL_WAKE_ALL,
                          (void *)uaddr, 0);
    } else {
        uint32_t us = 0; /* 0 = wait forever */
        if (timeout) {
            uint64_t u = (uint64_t) timeout->tv_sec * 1000000ull +
                         (uint64_t) timeout->tv_nsec / 1000ull;
            us = u > UINT32_MAX ? UINT32_MAX
                 : u == 0 ? 1u : (uint32_t) u; /* 0 = forever: clamp floor 1us */
        }
        rc = __ulock_wait(LSP1_UL_WAIT_SHARED, (void *)uaddr,
                          (uint64_t) val, us);
    }
    if (rc < 0)
        return -errno;
    return rc;
#else
    int rc = (int) syscall(SYS_futex, uaddr, op, val, timeout, NULL, 0);
    if (rc < 0) {
        if (errno == EAGAIN || errno == ETIMEDOUT)
            return -errno;
        return -errno;
    }
    return rc;
#endif
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

/* Spin up to LSP1_SPIN_NS for the seq word at `off` to differ from
 * `still_eq`; then futex-sleep on the STALE observed value until deadline
 * (deadline<0 = forever). Returns true if the word moved. */
static bool spin_or_park(lsp1_channel *ch, size_t off, uint32_t still_eq,
                         double deadline) {
    uint64_t t0 = now_ns();
    while (load_acq(ch, off) == still_eq) {
        if (now_ns() - t0 > LSP1_SPIN_NS)
            break;
    }
    if (load_acq(ch, off) != still_eq)
        return true;
    volatile uint32_t *addr = (volatile uint32_t *)(ch->mm + off);
    for (;;) {
        struct timespec ts, *tsp = NULL;
        if (deadline >= 0) {
            double left = deadline - now_s();
            if (left <= 0)
                return load_acq(ch, off) != still_eq;
            ts.tv_sec = (time_t) left;
            ts.tv_nsec = (long) ((left - (double) ts.tv_sec) * 1e9);
            tsp = &ts;
        }
        futex_op(addr, FUTEX_WAIT, still_eq, tsp);
        if (load_acq(ch, off) != still_eq)
            return true;
        if (deadline >= 0 && now_s() >= deadline)
            return false;
    }
}

static lsp1_channel *map_file(const char *path, const char *name,
                              uint64_t capacity, bool create) {
    lsp1_channel *ch = calloc(1, sizeof *ch);
    if (!ch)
        return NULL;
    int fd = -1;
    if (create) {
        if (capacity > INT64_MAX - LSP1_HEADER_SIZE) {
            errno = EOVERFLOW;
            goto fail;
        }
        size_t size = LSP1_HEADER_SIZE + (capacity ? capacity : 1);
        fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || ftruncate(fd, (off_t) size) < 0)
            goto fail;
        ch->size = size;
        ch->capacity = capacity;
    } else {
        fd = open(path, O_RDWR);
        if (fd < 0)
            goto fail;
        struct stat st;
        if (fstat(fd, &st) < 0)
            goto fail;
        if (st.st_size <= (off_t) LSP1_HEADER_SIZE) {
            errno = EAGAIN;
            goto fail;
        }
        ch->size = (size_t) st.st_size;
        ch->capacity = ch->size - LSP1_HEADER_SIZE;
    }
    ch->mm = mmap(NULL, ch->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ch->mm == MAP_FAILED)
        goto fail;
    close(fd);
    snprintf(ch->name, sizeof ch->name, "%s", name ? name : "");
    if (!create && load_acq(ch, OFF_MAGIC) != LSP1_MAGIC) {
        lsp1_channel_close(ch);
        errno = EAGAIN;
        return NULL;
    }
    return ch;
fail: {
    int saved = errno;
    if (fd >= 0)
        close(fd);
    free(ch);
    errno = saved;
    return NULL;
}
}

lsp1_channel *lsp1_channel_create(const char *path, const char *name,
                                  uint64_t capacity, uint32_t dtype,
                                  uint32_t ndim) {
    lsp1_channel *ch = map_file(path, name, capacity, true);
    if (!ch)
        return NULL;
    /* dtype/cap/name before MAGIC so a racing opener never sees a
     * half-initialised header. */
    wr32(ch, OFF_DTYPE, dtype);
    wr32(ch, OFF_NDIM, ndim);
    memset(ch->mm + OFF_NAME, 0, 24);
    if (name)
        memcpy(ch->mm + OFF_NAME, name, strlen(name) < 23 ? strlen(name) : 23);
    memcpy(ch->mm + OFF_CAP, &capacity, sizeof capacity);
    wr32(ch, OFF_ABI, LSP1_ABI_VERSION);
    store_rel(ch, OFF_MAGIC, LSP1_MAGIC); /* last: signals header complete */
    msync(ch->mm, LSP1_HEADER_SIZE, MS_SYNC);
    return ch;
}

lsp1_channel *lsp1_channel_open(const char *path, bool skip_existing,
                                double timeout_s) {
    double deadline = now_s() + timeout_s;
    lsp1_channel *ch;
    while (!(ch = map_file(path, NULL, 0, false))) {
        if (errno != ENOENT && errno != EAGAIN)
            return NULL;
        if (now_s() >= deadline) {
            errno = ETIMEDOUT;
            return NULL;
        }
        usleep(1000);
    }
    /* A replacement must resume at the last ack, not replay a full old slot. */
    ch->seen = load_acq(ch, skip_existing ? OFF_WSEQ : OFF_RSEQ);
    return ch;
}

void lsp1_channel_close(lsp1_channel *ch) {
    if (!ch)
        return;
    munmap(ch->mm, ch->size);
    free(ch);
}

uint64_t lsp1_channel_capacity(const lsp1_channel *ch) { return ch->capacity; }

uint32_t lsp1_channel_dtype(const lsp1_channel *ch) {
    return rd32(ch, OFF_DTYPE);
}

size_t lsp1_channel_dtype_size(const lsp1_channel *ch) {
    switch (rd32(ch, OFF_DTYPE)) {
    case LSP1_DTYPE_FP16:
    case LSP1_DTYPE_BF16: return 2;
    case LSP1_DTYPE_FP32:
    case LSP1_DTYPE_U32:  return 4;
    default:              return 0;
    }
}

static uint32_t produce_until(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                              const uint32_t shape[3], uint32_t flags, bool end,
                              double timeout_s) {
    if (nbytes > ch->capacity) {
        errno = E2BIG;
        return 0;
    }
    /* Wait for consumer ack of the previous slot. Sleep on the stale
     * observed read_seq, never a fresh re-read (lost wake). */
    double deadline = timeout_s < 0 ? -1.0 : now_s() + timeout_s;
    for (;;) {
        uint32_t w = load_acq(ch, OFF_WSEQ);
        uint32_t r = load_acq(ch, OFF_RSEQ);
        if (r == w)
            break;
        if (!spin_or_park(ch, OFF_RSEQ, r, deadline)) {
            errno = ETIMEDOUT;
            return 0;
        }
    }
    uint32_t seq = load_acq(ch, OFF_WSEQ) + 1;
    uint32_t s0 = shape ? shape[0] : 0, s1 = shape ? shape[1] : 0,
             s2 = shape ? shape[2] : 0;
    wr32(ch, OFF_SHAPE + 0, s0);
    wr32(ch, OFF_SHAPE + 4, s1);
    wr32(ch, OFF_SHAPE + 8, s2);
    /* per-record rank: index of last nonzero dim + 1 (rank <= 3) */
    wr32(ch, OFF_NDIM, s2 ? 3 : s1 ? 2 : s0 ? 1 : 0);
    wr32(ch, OFF_FLAGS, flags | (end ? LSP1_END_OF_SESSION : 0));
    memcpy(ch->mm + LSP1_HEADER_SIZE, payload, (size_t) nbytes);
    store_rel(ch, OFF_WSEQ, seq); /* release: payload visible before seq */
    futex_op((volatile uint32_t *)(ch->mm + OFF_WSEQ), FUTEX_WAKE, 1, NULL);
    return timeout_s < 0 ? seq : 1;
}

uint32_t lsp1_produce(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                      const uint32_t shape[3], uint32_t flags, bool end) {
    return produce_until(ch, payload, nbytes, shape, flags, end, -1.0);
}

uint32_t lsp1_produce_timeout(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                              const uint32_t shape[3], uint32_t flags, bool end,
                              double timeout_s) {
    return produce_until(ch, payload, nbytes, shape, flags, end, timeout_s);
}

int lsp1_wait(lsp1_channel *ch, double timeout_s) {
    double deadline = now_s() + timeout_s;
    if (!spin_or_park(ch, OFF_WSEQ, ch->seen, deadline))
        return 0;
    uint32_t seq = load_acq(ch, OFF_WSEQ);
    ch->seen = seq;
    return 1;
}

const void *lsp1_peek(lsp1_channel *ch, uint32_t shape[3], uint32_t *flags,
                      uint64_t *nbytes) {
    if (shape) {
        shape[0] = rd32(ch, OFF_SHAPE + 0);
        shape[1] = rd32(ch, OFF_SHAPE + 4);
        shape[2] = rd32(ch, OFF_SHAPE + 8);
    }
    if (flags)
        *flags = rd32(ch, OFF_FLAGS);
    if (nbytes) {
        uint64_t n = 1;
        for (int i = 0; i < 3; i++) {
            uint32_t d = rd32(ch, OFF_SHAPE + 4 * i);
            if (d) {
                /* Corrupt shape words can overflow u64; nbytes clamps to
                 * capacity anyway, so saturate instead of wrapping. */
                if (n > UINT64_MAX / d) { n = UINT64_MAX; break; }
                n *= d;
            }
        }
        uint64_t dsz = lsp1_channel_dtype_size(ch);
        uint64_t nb = (dsz && n > UINT64_MAX / dsz) ? UINT64_MAX : n * dsz;
        *nbytes = nb > ch->capacity ? ch->capacity : nb;
    }
    return ch->mm + LSP1_HEADER_SIZE;
}

int lsp1_consume(lsp1_channel *ch, void *dst, uint64_t dst_cap,
                 uint32_t shape[3], uint32_t *flags, double timeout_s) {
    int rc = lsp1_wait(ch, timeout_s);
    if (rc <= 0)
        return rc;
    uint64_t n;
    const void *src = lsp1_peek(ch, shape, flags, &n);
    if (n > dst_cap) {
        errno = E2BIG;
        return -1;
    }
    memcpy(dst, src, (size_t) n);
    lsp1_ack(ch);
    return 1;
}

void lsp1_ack(lsp1_channel *ch) {
    store_rel(ch, OFF_RSEQ, ch->seen); /* release: producer may reuse slot */
    futex_op((volatile uint32_t *)(ch->mm + OFF_RSEQ), FUTEX_WAKE, 1, NULL);
}

char *lsp1_session_dir(char *buf, const char *session_id) {
    /* LSP1_SHM_DIR overrides the platform default on every OS — same
     * mapping as mailbox.py / mailbox.zig. /tmp is the macOS default
     * (no /dev/shm; the mailbox is already a plain file, not shm_open). */
    const char *base = getenv("LSP1_SHM_DIR");
#ifdef __APPLE__
    const char *def = "/tmp";
#else
    const char *def = "/dev/shm";
#endif
    if (snprintf(buf, LSP1_PATH_MAX, "%s/layersplice-%s",
                 base ? base : def, session_id) >= LSP1_PATH_MAX)
        return NULL;
    mkdir(buf, 0700);
    return buf;
}

char *lsp1_channel_path(char *buf, const char *session_id, const char *name) {
    char d[LSP1_PATH_MAX];
    if (!lsp1_session_dir(d, session_id))
        return NULL;
    if (snprintf(buf, LSP1_PATH_MAX, "%s/%s.shm", d, name) >= LSP1_PATH_MAX)
        return NULL;
    return buf;
}
