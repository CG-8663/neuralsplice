/* nano_lsp1_driver.c — engine- and worker-level nanoattention LSP1 probe.
 *
 * Built by layer-splice/tests/test_nano_lsp1_live.py:
 *   cc -O2 -std=c99 -Wall -Wextra -I layer-splice/native \
 *       -o nano_lsp1_driver tests/nano_lsp1_driver.c \
 *       native/lsp1.c native/ls_nano.o $NANO_SRC/zig-out/lib/libnano_ls.a \
 *       -framework Foundation -framework Metal -framework CoreGraphics \
 *       -framework ImageIO -framework Accelerate
 *
 * Strong refs on the frozen ls_engine.h surface every backend must keep
 * (open/forward/close/dims/last_error/capabilities); weak refs for the
 * draft/rewind/KV hooks and the raw nano_ls_* shim, with stubs that record
 * "symbol missing" so the pytest gate fails RED with a named symbol instead
 * of passing through a silent fallback.
 *
 * Every subcommand prints ONE JSON object on stdout: {"ok":true,...} on
 * success, {"ok":false,"error":...,"phase":...} on failure. Exit codes:
 * 0 ok / 2 usage / 3 scenario failure / 4 missing symbol. Raw IDs are
 * always emitted in full; the pytest layer performs every exact comparison,
 * hash and finish/truncation count check. Live modes drive the real
 * ls-worker-nanoattention over real LSP1 SHM channels (lsp1.c) — no mocks.
 */
#define _POSIX_C_SOURCE 200809L
#include "lsp1.h"
#include "ls_engine.h"

#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <ctype.h>
#include <time.h>
#include <unistd.h>

#define MAX_IDS 1024
#ifndef REPLY_TIMEOUT_S
#define REPLY_TIMEOUT_S 300.0
#endif

/* ---- weak symbols: draft/rewind/KV hooks and the raw nano_ls shim ------- */

static int g_missing_draft, g_missing_rewind, g_missing_kv_export,
    g_missing_kv_import, g_missing_manifest, g_missing_n_experts,
    g_missing_kv_bytes, g_missing_nano_open, g_missing_norm;

__attribute__((weak)) int ls_engine_get_norm(ls_engine *e, float *dst, size_t n) {
    (void)e; (void)dst; (void)n; g_missing_norm = 1; return -1;
}
__attribute__((weak)) int ls_engine_set_norm(ls_engine *e, const float *src, size_t n) {
    (void)e; (void)src; (void)n; g_missing_norm = 1; return -1;
}
__attribute__((weak)) int ls_engine_get_moe_partial(ls_engine *e, float *dst, size_t n) {
    (void)e; (void)dst; (void)n; g_missing_norm = 1; return -1;
}
__attribute__((weak)) int ls_engine_set_moe_partial(ls_engine *e, const float *src, size_t n) {
    (void)e; (void)src; (void)n; g_missing_norm = 1; return -1;
}
static void fail_missing(const char *symbol);

/* Direct composition hooks: absent from a backend means RED, never a skip. */
__attribute__((weak)) int ls_engine_set_stage(ls_engine *e, int parts) {
    (void)e; (void)parts; g_missing_norm = 1; return -1;
}
__attribute__((weak)) int ls_engine_set_position(ls_engine *e, uint32_t pos) {
    (void)e; (void)pos; g_missing_norm = 1; return -1;
}
static void set_stage(ls_engine *e, int parts) {
    if (ls_engine_set_stage(e, parts) != 0) fail_missing("ls_engine_set_stage");
}
static void set_position(ls_engine *e, uint32_t pos) {
    if (ls_engine_set_position(e, pos) != 0) fail_missing("ls_engine_set_position");
}

__attribute__((weak)) int ls_engine_draft(ls_engine *e, uint32_t anchor,
                                          uint32_t k, uint32_t *out) {
    (void)e; (void)anchor; (void)k; (void)out;
    g_missing_draft = 1;
    return -1;
}

__attribute__((weak)) uint32_t ls_engine_rewind(ls_engine *e, uint32_t keep) {
    (void)e; (void)keep;
    g_missing_rewind = 1;
    return UINT32_MAX;
}

__attribute__((weak)) uint32_t ls_engine_replay_count(const ls_engine *e) {
    (void)e;
    return 0;
}

__attribute__((weak)) size_t ls_engine_kv_export(ls_engine *e, ls_kv_desc *desc,
                                                 void *dst, size_t dst_cap) {
    (void)e; (void)desc; (void)dst; (void)dst_cap;
    g_missing_kv_export = 1;
    return 0;
}

__attribute__((weak)) int ls_engine_kv_import(ls_engine *e,
                                              const ls_kv_desc *desc,
                                              const void *src, size_t n) {
    (void)e; (void)desc; (void)src; (void)n;
    g_missing_kv_import = 1;
    return -1;
}

typedef struct nano_ls_h nano_ls_h;
__attribute__((weak)) nano_ls_h *nano_ls_open(const char *dir, uint32_t n_ctx,
                                              unsigned char *err,
                                              size_t err_cap) {
    (void)dir; (void)n_ctx; (void)err; (void)err_cap;
    g_missing_nano_open = 1;
    return NULL;
}
__attribute__((weak)) void nano_ls_close(nano_ls_h *h) { (void)h; }
__attribute__((weak)) int nano_ls_step(nano_ls_h *h, uint32_t pos, int token,
                                       uint32_t lo, uint32_t hi, uint32_t parts,
                                       int emit) {
    (void)h; (void)pos; (void)token; (void)lo; (void)hi; (void)parts; (void)emit;
    return -1;
}
__attribute__((weak)) uint32_t nano_ls_argmax(nano_ls_h *h, float *logits_out) {
    (void)h; (void)logits_out;
    return 0;
}
__attribute__((weak)) uint32_t nano_ls_n_embd(nano_ls_h *h) { (void)h; return 0; }
__attribute__((weak)) uint32_t nano_ls_n_vocab(nano_ls_h *h) { (void)h; return 0; }
__attribute__((weak)) uint32_t nano_ls_n_layers(nano_ls_h *h) { (void)h; return 0; }
__attribute__((weak)) uint32_t nano_ls_n_experts(nano_ls_h *h) {
    (void)h; g_missing_n_experts = 1; return 0;
}
__attribute__((weak)) size_t nano_ls_manifest(nano_ls_h *h, unsigned char *buf,
                                              size_t cap) {
    (void)h; (void)buf; (void)cap; g_missing_manifest = 1; return 0;
}
__attribute__((weak)) size_t nano_ls_kv_bytes(nano_ls_h *h, uint32_t layer) {
    (void)h; (void)layer; g_missing_kv_bytes = 1; return 0;
}
static int g_missing_kv_desc, g_missing_raw_export, g_missing_raw_import,
    g_missing_set_position;
__attribute__((weak)) int nano_ls_set_position(nano_ls_h *h, uint32_t pos) {
    (void)h; (void)pos; g_missing_set_position = 1; return -1;
}
__attribute__((weak)) const char *nano_ls_last_error(nano_ls_h *h) {
    (void)h; return NULL;
}
/* Raw native KV surface (src/ls_partial.zig): the separately negotiated
 * FP32 path. KvDesc in the shim mirrors ls_kv_desc's 9x u32 layout. */
__attribute__((weak)) int nano_ls_kv_desc(nano_ls_h *h, uint32_t layer,
                                          uint32_t which, ls_kv_desc *out) {
    (void)h; (void)layer; (void)which; (void)out;
    g_missing_kv_desc = 1;
    return -1;
}
__attribute__((weak)) long long nano_ls_kv_raw_export(nano_ls_h *h, uint32_t layer,
                                                      int which, unsigned char *dst,
                                                      size_t cap) {
    (void)h; (void)layer; (void)which; (void)dst; (void)cap;
    g_missing_raw_export = 1;
    return -1;
}
__attribute__((weak)) int nano_ls_kv_raw_import(nano_ls_h *h, uint32_t layer,
                                                int which, const unsigned char *src,
                                                size_t n) {
    (void)h; (void)layer; (void)which; (void)src; (void)n;
    g_missing_raw_import = 1;
    return -1;
}

/* ---- tiny JSON emitter --------------------------------------------------- */

static void j_esc(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static void j_key(const char *k) { printf(",\"%s\":", k); }
static void j_u32(uint32_t v) { printf("%u", v); }
static void j_u64(uint64_t v) { printf("%llu", (unsigned long long)v); }
static void j_long(long v) { printf("%ld", v); }
static void j_int(int v) { printf("%d", v); }
static void j_bool(int v) { fputs(v ? "true" : "false", stdout); }
static void j_str(const char *s) { j_esc(s); }

static void j_u32_arr(const uint32_t *v, size_t n) {
    putchar('[');
    for (size_t i = 0; i < n; i++) printf("%s%u", i ? "," : "", v[i]);
    putchar(']');
}

/* ---- exits ---------------------------------------------------------------- */

static void worker_kill_all(void);
static void worker_dump_statuses(void);
static void fail_workers_json(void);
static void wait_range(int first, int count, int *exits, long *hops);

static void kill_children(void) {
    /* best effort: reaped pids make kill() a harmless ESRCH */
    worker_kill_all();
}

static void finish_json(int code) {
    fputs("}\n", stdout);
    fflush(stdout);
    if (code != 0) {
        worker_dump_statuses();
        kill_children();
    }
    exit(code);
}
static void fail_scenario(const char *phase, const char *msg) {
    printf("{\"ok\":false");
    j_key("error"); j_str(msg);
    j_key("phase"); j_str(phase);
    /* A refusal lives in the workers' own stderr; never drop it. */
    fail_workers_json();
    finish_json(3);
}

static void fail_missing(const char *symbol) {
    printf("{\"ok\":false");
    j_key("error"); j_str("missing-symbol");
    j_key("symbol"); j_str(symbol);
    finish_json(4);
}

static void usage_die(const char *msg) {
    printf("{\"ok\":false");
    j_key("error"); j_str(msg);
    j_key("phase"); j_str("usage");
    finish_json(2);
}

/* ---- counters -------------------------------------------------------------- */

typedef struct {
    uint64_t forwards, replays, drafts, rewinds, kv_exports, kv_imports,
        resets, records_in, records_out;
} Counters;

static void j_counters(const Counters *c) {
    j_key("counters");
    printf("{\"forwards\":%llu,\"replays\":%llu,\"drafts\":%llu,"
           "\"rewinds\":%llu,\"kv_exports\":%llu,\"kv_imports\":%llu,"
           "\"resets\":%llu,\"records_in\":%llu,\"records_out\":%llu}",
           (unsigned long long)c->forwards, (unsigned long long)c->replays,
           (unsigned long long)c->drafts, (unsigned long long)c->rewinds,
           (unsigned long long)c->kv_exports, (unsigned long long)c->kv_imports,
           (unsigned long long)c->resets, (unsigned long long)c->records_in,
           (unsigned long long)c->records_out);
}

/* ---- engine helpers --------------------------------------------------------- */

static ls_engine *eng_open(const char *model, int lo, int hi, int parts,
                           int first, int last, int n_ctx) {
    const char *err = NULL;
    ls_engine *e = ls_engine_open(model, lo, hi, parts, first, last, n_ctx, &err);
    if (!e) {
        printf("{\"ok\":false");
        j_key("error"); j_str("ls_engine_open failed");
        j_key("detail"); j_str(err ? err : "?");
        finish_json(3);
    }
    return e;
}

static void fail_engine_phase(ls_engine *e, const char *msg, const char *phase) {
    const char *detail = (e && ls_engine_last_error(e)) ? ls_engine_last_error(e) : "?";
    printf("{\"ok\":false");
    j_key("error"); j_str(msg);
    j_key("detail"); j_str(detail);
    j_key("phase"); j_str(phase);
    fail_workers_json();
    finish_json(3);
}

static void fail_engine(ls_engine *e, const char *msg) {
    fail_engine_phase(e, msg, "forward");
}

static void eng_step_last(ls_engine *e, uint32_t tok, uint32_t *argmax) {
    if (ls_engine_forward(e, -1, &tok, 1, 0, argmax, NULL) != 0)
        fail_engine(e, "ls_engine_forward failed");
}

static void eng_step_hidden(ls_engine *e, uint32_t tok, float *hid) {
    if (ls_engine_forward(e, -1, &tok, 1, 0, hid, NULL) != 0)
        fail_engine(e, "ls_engine_forward failed");
}

static void eng_consume_hidden(ls_engine *e, const float *hid, uint32_t *argmax) {
    if (ls_engine_forward(e, -1, hid, 1, 0, argmax, NULL) != 0)
        fail_engine(e, "ls_engine_forward failed");
}

/* Full-span first+last engine: one row per forward, per-position argmax —
 * exactly what a worker VERIFY computes. */
static void eng_prefill(ls_engine *e, const uint32_t *ids, uint32_t n,
                        uint32_t *argmax_out, Counters *c) {
    for (uint32_t i = 0; i < n; i++) {
        eng_step_last(e, ids[i], &argmax_out[i]);
        c->forwards++;
    }
}

static void eng_decode(ls_engine *e, uint32_t first_tok, uint32_t steps,
                       uint32_t *out, Counters *c) {
    uint32_t tok = first_tok;
    for (uint32_t i = 0; i < steps; i++) {
        eng_step_last(e, tok, &out[i]);
        c->forwards++;
        tok = out[i];
    }
}

/* Contract-honoring rewind: native keep, suffix-replay checkpoint (< keep:
 * driver replays the gap from its ingested-token log), or UINT32_MAX
 * (reopen + replay from 0). Returns the live length after the call. */
static uint32_t eng_rewind(ls_engine **eng, const char *model, const int geom[6],
                           const uint32_t *ingested, uint32_t keep, Counters *c) {
    uint32_t r = ls_engine_rewind(*eng, keep);
    c->rewinds++;
    c->replays += ls_engine_replay_count(*eng);
    if (g_missing_rewind) fail_missing("ls_engine_rewind");
    if (r == UINT32_MAX) {
        ls_engine_close(*eng);
        *eng = eng_open(model, geom[0], geom[1], geom[2], geom[3], geom[4], geom[5]);
        r = 0;
    }
    uint32_t scratch;
    for (uint32_t i = r; i < keep; i++) {
        eng_step_last(*eng, ingested[i], &scratch);
        c->replays++;
        c->forwards++;
    }
    return keep;
}

/* ---- dims via the raw shim --------------------------------------------------- */

typedef struct {
    uint32_t n_embd, n_vocab, n_layers, n_experts;
    char manifest[2048];
} Dims;

static void dims_load(Dims *d, const char *model, int n_ctx) {
    memset(d, 0, sizeof(*d));
    unsigned char errbuf[256] = {0};
    nano_ls_h *h = nano_ls_open(model, (uint32_t)n_ctx, errbuf, sizeof(errbuf));
    if (!h) {
        if (g_missing_nano_open) fail_missing("nano_ls_open");
        printf("{\"ok\":false");
        j_key("error"); j_str("nano_ls_open failed");
        j_key("detail"); j_str((const char *)errbuf);
        finish_json(3);
    }
    d->n_embd = nano_ls_n_embd(h);
    d->n_vocab = nano_ls_n_vocab(h);
    d->n_layers = nano_ls_n_layers(h);
    d->n_experts = nano_ls_n_experts(h);
    size_t m = nano_ls_manifest(h, (unsigned char *)d->manifest,
                                sizeof(d->manifest) - 1);
    d->manifest[m < sizeof(d->manifest) ? m : sizeof(d->manifest) - 1] = '\0';
    nano_ls_close(h);
    if (!d->n_embd || !d->n_vocab || !d->n_layers)
        fail_scenario("dims", "engine reported zero dims");
}

static void j_dims(const Dims *d) {
    j_key("dims");
    printf("{\"n_embd\":%u,\"n_vocab\":%u,\"n_layers\":%u,\"n_experts\":%u}",
           d->n_embd, d->n_vocab, d->n_layers, d->n_experts);
    j_key("manifest");
    if (g_missing_manifest) fputs("null", stdout);
    else j_str(d->manifest);
}

/* ---- worker processes + LSP1 channels ----------------------------------------- */

#define MAX_WORKERS 64

typedef struct {
    pid_t pid;
    char stderr_path[LSP1_PATH_MAX];
    char report_path[LSP1_PATH_MAX];
    int reaped; /* status already collected by worker_exited() */
    int status;
} Worker;

static Worker g_workers[MAX_WORKERS];
static int g_n_workers;
static int g_spawn_seq;

static void worker_kill_all(void) {
    for (int i = 0; i < g_n_workers; i++)
        if (g_workers[i].pid > 0) kill(g_workers[i].pid, SIGTERM);
}

/* Failure-path forensics: reap every spawned worker and surface statuses. */
static void worker_dump_statuses(void) {
    for (int i = 0; i < g_n_workers; i++) {
        if (g_workers[i].pid <= 0) continue;
        int status = 0;
        if (g_workers[i].reaped) {
            /* already collected by worker_exited(): never print it as exit 0 */
            status = g_workers[i].status;
        } else {
            const int rc = waitpid(g_workers[i].pid, &status, WNOHANG);
            if (rc == 0) { fprintf(stderr, "worker[%d] alive\n", i); continue; }
            if (rc < 0) { fprintf(stderr, "worker[%d] wait failed\n", i); continue; }
            g_workers[i].reaped = 1;
            g_workers[i].status = status;
        }
        if (WIFEXITED(status))
            fprintf(stderr, "worker[%d] exited=%d\n", i, WEXITSTATUS(status));
        else if (WIFSIGNALED(status))
            fprintf(stderr, "worker[%d] signaled=%d\n", i, WTERMSIG(status));
    }
}


static void spawn_worker(Worker *w, const char *bin, char *const argv[]) {
    w->reaped = 0;
    w->status = 0;
    w->pid = fork();
    if (w->pid < 0) fail_scenario("spawn", "fork failed");
    if (w->pid == 0) {
        if (!freopen(w->stderr_path, "w", stderr)) _exit(126);
        execv(bin, argv);
        _exit(127);
    }
    if (g_n_workers < MAX_WORKERS) g_workers[g_n_workers++] = *w;
}

static void worker_stderr_tail(const Worker *w, char *dst, size_t cap) {
    dst[0] = '\0';
    FILE *f = fopen(w->stderr_path, "r");
    if (!f) return;
    size_t got = fread(dst, 1, cap - 1, f);
    fclose(f);
    dst[got] = '\0';
    if (got > 700) memmove(dst, dst + got - 700, 701);
}

/* Every spawned worker's exit status and stderr tail, for failure payloads. */
static void fail_workers_json(void) {
    if (g_n_workers <= 0) return;
    printf(",\"worker_exits\":[");
    for (int i = 0; i < g_n_workers; i++) {
        int status = 0;
        int rc = -1;
        if (g_workers[i].reaped) {
            status = g_workers[i].status; /* collected by worker_exited() */
            rc = g_workers[i].pid;
        } else {
            rc = waitpid(g_workers[i].pid, &status, WNOHANG);
            if (rc == g_workers[i].pid) { g_workers[i].reaped = 1; g_workers[i].status = status; }
        }
        /* alive = -1, so a still-running worker never reads as success */
        int code = -1;
        if (rc == g_workers[i].pid && WIFEXITED(status)) code = WEXITSTATUS(status);
        if (rc == g_workers[i].pid && WIFSIGNALED(status)) code = 128 + WTERMSIG(status);
        printf("%s%d", i ? "," : "", code);
    }
    printf("]");
    char tail[4096];
    tail[0] = 0;
    for (int i = 0; i < g_n_workers; i++) {
        char one[768];
        worker_stderr_tail(&g_workers[i], one, sizeof(one));
        snprintf(tail + strlen(tail), sizeof(tail) - strlen(tail), "[w%d] %s\n", i, one);
    }
    j_key("stderr_tail");
    j_str(tail);
}

static long worker_hops(const Worker *w) {
    FILE *f = fopen(w->report_path, "r");
    if (!f) return -1;
    char buf[512];
    const size_t got = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[got] = '\0';
    const char *h = strstr(buf, "\"hops\":");
    return h ? strtol(h + 7, NULL, 10) : -1;
}

/* Non-blocking: has this worker exited? Records the status so the later
 * blocking worker_wait() still sees it (waitpid would otherwise reap it). */
static int worker_exited(Worker *w) {
    if (w->reaped) return 1;
    int status = 0;
    if (waitpid(w->pid, &status, WNOHANG) != w->pid) return 0;
    w->reaped = 1;
    w->status = status;
    return 1;
}

static int worker_wait(Worker *w) {
    int status = 0;
    if (w->reaped) status = w->status;
    else if (waitpid(w->pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return WIFSIGNALED(status) ? -WTERMSIG(status) : -255;
}

static void rm_session(const char *session) {
    char dir[LSP1_PATH_MAX], path[LSP1_PATH_MAX];
    lsp1_session_dir(dir, session);
    const char *names[] = {"cin", "cout", "mid1", "mid2", "mid3",
                           "kvout", "kvin", NULL};
    for (int i = 0; names[i]; i++) {
        lsp1_channel_path(path, session, names[i]);
        unlink(path);
    }
    rmdir(dir);
}

static lsp1_channel *mk_channel(const char *session, const char *name,
                                uint64_t cap, uint32_t dtype, uint32_t ndim) {
    char path[LSP1_PATH_MAX];
    lsp1_channel_path(path, session, name);
    lsp1_channel *ch = lsp1_channel_create(path, name, cap, dtype, ndim);
    if (!ch) fail_scenario("channel", "lsp1_channel_create failed");
    return ch;
}

static void send_u32(lsp1_channel *ch, const uint32_t *ids, uint32_t n,
                     uint32_t flags) {
    const uint32_t shape[3] = {1, n, 0};
    if (!lsp1_produce(ch, ids, (uint64_t)n * 4, shape, flags, false))
        fail_scenario("produce", "lsp1_produce failed");
}

static void send_ctl(lsp1_channel *ch, uint32_t arg, uint32_t flags) {
    send_u32(ch, &arg, 1, flags);
}

static uint8_t g_recv_buf[1 << 20];

/* Consume one reply; returns payload word count (prod(shape) for u32). */
static int recv_reply(lsp1_channel *ch, uint32_t *out, uint32_t max,
                      uint32_t *n_out, uint32_t *flags_out) {
    uint32_t shape[3], flags;
    const int rc = lsp1_consume(ch, g_recv_buf, sizeof(g_recv_buf), shape,
                                &flags, REPLY_TIMEOUT_S);
    if (rc <= 0) return rc;
    uint64_t words = (uint64_t)(shape[0] ? shape[0] : 1) *
                     (shape[1] ? shape[1] : 1) *
                     (shape[2] ? shape[2] : 1);
    if (words > max) words = max;
    memcpy(out, g_recv_buf, words * 4);
    *n_out = (uint32_t)words;
    *flags_out = flags;
    return 1;
}

static void expect_reply(lsp1_channel *ch, uint32_t want_n, uint32_t *out,
                         const char *phase) {
    uint32_t n = 0, flags = 0;
    if (recv_reply(ch, out, MAX_IDS, &n, &flags) <= 0)
        fail_scenario(phase, "no reply from worker");
    if (n < want_n)
        fail_scenario(phase, "short reply");
}

/* ---- shared scenario state ------------------------------------------------------ */

typedef struct {
    const char *model;
    const char *worker;
    int n_ctx;
    Dims dims;
    Counters counters;
} Ctx;

static void j_ids_key(const char *k, const uint32_t *v, size_t n) {
    j_key(k);
    j_u32_arr(v, n);
}

/* ---- engine-level chains ---------------------------------------------------------- */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Dense-FFN layers listed in the checkpoint's mlp_only_layers array. */
static int load_dense_layers(const char *model, uint8_t *dense, uint32_t n) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", model);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return -1; }
    const long size = ftell(f);
    if (size <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return -1; }
    char *buf = malloc((size_t)size + 1);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[got] = 0;
    const char *p = strstr(buf, "\"mlp_only_layers\"");
    if (!p) { free(buf); return 0; }
    p = strchr(p, '[');
    if (!p) { free(buf); return -1; }
    p++;
    while (*p && *p != ']') {
        if (isdigit((unsigned char)*p)) {
            char *end = NULL;
            const long v = strtol(p, &end, 10);
            if (v < 0 || (uint32_t)v >= n) { free(buf); return -1; }
            dense[v] = 1;
            p = end;
        } else {
            p++;
        }
    }
    free(buf);
    return 0;
}

/* mode 0 = full span; 1 = adjacent split at split_k; 2 = component part chain
 * (attn -> routed_experts -> shared_expert -> norm). */
static int cmd_chain(Ctx *cx, int mode, uint32_t split_k, const uint32_t *ids,
                     uint32_t S, uint32_t nstep) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    static uint32_t arg[MAX_IDS], ref[MAX_IDS];

    if (mode <= 1) {
        if (mode == 0) {
            ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
            eng_prefill(e, ids, S, arg, c);
            /* ref is the generated sequence: ref[0] is the prompt's last
             * argmax, ref[i+1] the argmax after ingesting ref[i] */
            ref[0] = arg[S - 1];
            eng_decode(e, arg[S - 1], nstep - 1, ref + 1, c);
            ls_engine_close(e);
        } else {
            if (split_k == 0 || split_k >= N)
                usage_die("split K must be inside 0..n_layers");
            ls_engine *a = eng_open(cx->model, 0, (int)split_k, 0, 1, 0, cx->n_ctx);
            ls_engine *b = eng_open(cx->model, (int)split_k, (int)N, 0, 0, 1, cx->n_ctx);
            float *hid = malloc(cx->dims.n_embd * sizeof(float));
            if (!hid) fail_scenario("alloc", "malloc failed");
            for (uint32_t i = 0; i + 1 < S + nstep; i++) {
                const uint32_t tok = i < S ? ids[i]
                                           : (i == S ? arg[S - 1] : ref[i - S]);
                eng_step_hidden(a, tok, hid);
                c->forwards++;
                eng_consume_hidden(b, hid, i < S ? &arg[i] : &ref[i - S + 1]);
                c->forwards++;
            }
            ref[0] = arg[S - 1];
            free(hid);
            ls_engine_close(a);
            ls_engine_close(b);
        }
        printf("{\"ok\":true");
        j_ids_key("per_position", arg, S);
        j_ids_key("ids", ref, nstep);
        j_counters(c);
        finish_json(0);
    }

    /* One layer at a time, in model order: attn -> routed_experts ->
     * shared_expert, then norm(lm_head) after the last layer. ONE model
     * instance plays every stage through ls_engine_set_stage, because each
     * engine holds a private copy of the weights and a stage-per-engine chain
     * would need one copy per stage. The driver positions every stage. The
     * pre-MLP norm and the routed stage's unmerged expert sum are handed over
     * out of band, so the residual is added once, as the intact
     * fused_down_reduce does. The intact MLP of the same layer on the same
     * input is the bit-exact control. The residual-only SHM chain must refuse
     * by name instead of recomputing. */
    const double t_load = now_s();
    ls_engine *e = eng_open(cx->model, 0, (int)N, 1, 1, 1, cx->n_ctx);
    fprintf(stderr, "PARTS engine_opened dt=%.3fs\n", now_s() - t_load);
    double stage_s[5] = {0, 0, 0, 0, 0};
    const double t_start = now_s();
    float *h1 = malloc(cx->dims.n_embd * sizeof(float));
    float *h2 = malloc(cx->dims.n_embd * sizeof(float));
    float *h3 = malloc(cx->dims.n_embd * sizeof(float));
    float *control = malloc(cx->dims.n_embd * sizeof(float));
    float *norm = malloc(cx->dims.n_embd * sizeof(float));
    float *partial = malloc(cx->dims.n_embd * sizeof(float));
    if (!h1 || !h2 || !h3 || !control || !norm || !partial) fail_scenario("alloc", "malloc failed");
    /* A dense-FFN layer has no expert split: the intact MLP is its only path
     * and the routed stage must refuse it by name. */
    uint8_t *dense = calloc(N, 1);
    if (!dense) fail_scenario("alloc", "malloc failed");
    if (load_dense_layers(cx->model, dense, N) != 0)
        fail_scenario("config", "cannot read mlp_only_layers from config.json");
    uint32_t n_dense = 0;
    for (uint32_t layer = 0; layer < N; layer++) n_dense += dense[layer];
    const char *dense_refusal = "";
    if (n_dense > 0) {
        uint32_t first_dense = 0;
        while (!dense[first_dense]) first_dense++;
        /* Probed before the composition starts: a refusal validates the
         * request and must leave this instance usable. */
        set_stage(e, 5);
        memset(h1, 0, cx->dims.n_embd * sizeof(float));
        if (ls_engine_forward(e, (int)first_dense, h1, 1, 0, h2, NULL) == 0)
            fail_scenario("refusal", "routed stage accepted a dense-FFN layer");
        const char *why = ls_engine_last_error(e);
        if (!why || !strstr(why, "RoutedExpertsRequireMoeLayer"))
            fail_scenario("refusal", "dense-FFN refusal is not named");
        dense_refusal = "RoutedExpertsRequireMoeLayer";
    }
    for (uint32_t i = 0; i + 1 < S + nstep; i++) {
        const double t_pos = now_s();
        double t;
        set_position(e, i);
        const uint32_t tok = i < S ? ids[i]
                                   : (i == S ? arg[S - 1] : ref[i - S]);
        const float *layer_in = NULL; /* layer 0 takes the token */
        for (uint32_t layer = 0; layer < N; layer++) {
            t = now_s();
            set_stage(e, 1);
            if (ls_engine_forward(e, (int)layer, layer == 0 ? (const void *)&tok : layer_in,
                                  1, 0, h1, NULL) != 0)
                fail_engine(e, "attention stage failed");
            stage_s[0] += now_s() - t;
            c->forwards++;
            if (ls_engine_get_norm(e, norm, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_get_norm");
            t = now_s();
            if (ls_engine_set_norm(e, norm, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_set_norm");
            if (dense[layer]) {
                set_stage(e, 2);
                if (ls_engine_forward(e, (int)layer, h1, 1, 0, h3, NULL) != 0)
                    fail_engine(e, "dense mlp stage failed");
                stage_s[1] += now_s() - t;
                c->forwards++;
                layer_in = h3;
                continue;
            }
            set_stage(e, 5);
            if (ls_engine_forward(e, (int)layer, h1, 1, 0, h2, NULL) != 0)
                fail_engine(e, "routed stage failed");
            stage_s[2] += now_s() - t;
            c->forwards++;
            if (ls_engine_get_moe_partial(e, partial, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_get_moe_partial");
            t = now_s();
            set_stage(e, 4);
            if (ls_engine_set_norm(e, norm, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_set_norm");
            if (ls_engine_set_moe_partial(e, partial, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_set_moe_partial");
            if (ls_engine_forward(e, (int)layer, h2, 1, 0, h3, NULL) != 0)
                fail_engine(e, "shared stage failed");
            stage_s[3] += now_s() - t;
            c->forwards++;
            t = now_s();
            /* Control: the intact MLP of the same layer on the same input. */
            set_stage(e, 2);
            if (ls_engine_set_norm(e, norm, cx->dims.n_embd) != 0)
                fail_missing("ls_engine_set_norm");
            if (ls_engine_forward(e, (int)layer, h1, 1, 0, control, NULL) != 0)
                fail_engine(e, "intact mlp control failed");
            stage_s[4] += now_s() - t;
            c->forwards++;
            if (memcmp(control, h3, cx->dims.n_embd * sizeof(float)) != 0) {
                printf("{\"ok\":false,\"error\":\"split expert residual differs from intact mlp\","
                       "\"phase\":\"forward\",\"layer\":%u,\"position\":%u}\n", layer, i);
                finish_json(3);
            }
            layer_in = h3;
        }
        {
            uint32_t got = 0;
            set_stage(e, 3);
            if (ls_engine_forward(e, (int)(N - 1), h3, 1, 0, &got, NULL) != 0)
                fail_engine(e, "norm stage failed");
            if (i < S) arg[i] = got;
            else ref[i - S + 1] = got;
        }
        c->forwards++;
        fprintf(stderr, "PARTS pos=%u dt=%.3fs total=%.1fs\n", i, now_s() - t_pos,
                now_s() - t_start);
        if (i == 0)
            fprintf(stderr, "PARTS stage_s attn=%.3f dense=%.3f routed=%.3f shared=%.3f control=%.3f\n",
                    stage_s[0], stage_s[1], stage_s[2], stage_s[3], stage_s[4]);
    }
    ref[0] = arg[S - 1];
    free(h1); free(h2); free(h3); free(control); free(norm); free(partial); free(dense);
    ls_engine_close(e);
    printf("{\"ok\":true");
    j_ids_key("per_position", arg, S);
    j_ids_key("ids", ref, nstep);
    j_key("dense_layers");
    printf("%u", n_dense);
    j_key("dense_refusal");
    j_str(dense_refusal);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* Serial draft with transactional acceptance over the engine ABI.
 * Pass 1 is the plain chain (reference). Pass 2 runs `rounds` rounds of
 * draft(anchor=R[live], K): accept j in {0, K/2, K}; j<K rewinds to
 * pre-draft live + j + 1 (anchor + j proposals), j==K ingests the missing
 * last proposal. Every proposal, acceptance and post-round id is reported;
 * the pytest layer compares all of it to the reference exactly. */
static int cmd_draft_serial(Ctx *cx, uint32_t K, uint32_t rounds,
                            const uint32_t *ids, uint32_t S, uint32_t nstep,
                            int prefill) {
    const uint32_t N = cx->dims.n_layers;
    const int geom[6] = {0, (int)N, 0, 1, 1, cx->n_ctx};
    const uint32_t total = S + nstep;
    Counters *c = &cx->counters;
    static uint32_t ref[MAX_IDS], ingested[MAX_IDS], proposals[512], js[64],
        lives[64], tail[MAX_IDS];

    ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
    eng_prefill(e, ids, S, ref, c);
    eng_decode(e, ref[S - 1], nstep, ref + S, c);
    ls_engine_close(e);

    memcpy(ingested, ids, S * 4);
    uint32_t n_prop = 0, n_js = 0, live = S, done = 0;

    /* tokens[i] = the token at absolute position i (prompt ids, then the
     * greedy chain); ref[i] = argmax after ingesting tokens[0..i]. */
    static uint32_t tokens[MAX_IDS];
    memcpy(tokens, ids, S * 4);
    for (uint32_t i = S; i < total; i++) tokens[i] = ref[i - 1];

    e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
    uint32_t cold_ref[MAX_IDS];
    uint32_t cold_len = 0;
    if (prefill) {
        uint32_t scratch[MAX_IDS];
        eng_prefill(e, ids, S, scratch, c);
    } else {
        /* DRAFT is the session's first record. Its proposals must match
         * the model's own greedy chain from the anchor. */
        live = 0;
        ls_engine *r2 = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
        uint32_t am;
        eng_step_last(r2, ids[0], &am);
        c->forwards++;
        cold_ref[cold_len++] = am;
        while (cold_len < rounds * K + 1 && cold_len + 1 < total) {
            eng_step_last(r2, cold_ref[cold_len - 1], &am);
            c->forwards++;
            cold_ref[cold_len++] = am;
        }
        ls_engine_close(r2);
    }
    while (done < rounds && live + K + 1 < (prefill ? total : cold_len + 1)) {
        const uint32_t live_before = live;
        uint32_t prop[MAX_IDS];
        const uint32_t anchor = prefill ? tokens[live]
                                        : (live == 0 ? ids[0] : cold_ref[live - 1]);
        const int rc = ls_engine_draft(e, anchor, K, prop);
        if (g_missing_draft) fail_missing("ls_engine_draft");
        if (rc != 0) fail_scenario("draft", "ls_engine_draft refused by backend");
        c->drafts++;
        for (uint32_t i = 0; i < K; i++)
            if (prop[i] >= cx->dims.n_vocab)
                fail_scenario("draft", "proposal id out of vocabulary");
        memcpy(proposals + n_prop, prop, K * 4);
        n_prop += K;
        /* draft ingests anchor + first K-1 proposals */
        ingested[live] = anchor;
        for (uint32_t i = 1; i < K; i++)
            ingested[live + i] = prop[i - 1];
        live += K;
        const uint32_t j = (n_js % 3 == 0) ? 0 : (n_js % 3 == 1 ? K / 2 : K);
        js[n_js] = j;
        if (!prefill) {
            /* cold draft: proposals are the anchor's own greedy chain */
            const uint32_t base = live_before;
            for (uint32_t i = 0; i < K; i++)
                if (prop[i] != cold_ref[base + i])
                    fail_scenario("draft", "cold draft diverged from its greedy chain");
        }
        if (j >= K) {
            /* full acceptance: ingest the missing last proposal */
            ingested[live] = prop[K - 1];
            uint32_t am;
            eng_step_last(e, prop[K - 1], &am);
            c->forwards++;
            live += 1;
        } else {
            const uint32_t keep = live_before + j + 1;
            live = eng_rewind(&e, cx->model, geom, ingested, keep, c);
        }
        lives[n_js] = live;
        n_js++;
        done++;
    }
    const uint32_t tail_start = live;
    uint32_t have = 0;
    /* tail[i] is the argmax after ingesting the token at position
     * tail_start+i, i.e. the token after it; it never reads past the chain */
    while (prefill ? (live + 1 < total) : (live < cold_len)) {
        uint32_t am;
        eng_step_last(e, prefill ? tokens[live] : cold_ref[live - 1], &am);
        c->forwards++;
        tail[have++] = am;
        live++;
    }
    ls_engine_close(e);

    printf("{\"ok\":true");
    j_ids_key("reference", prefill ? tokens : cold_ref, prefill ? total : cold_len);
    j_ids_key("proposals", proposals, n_prop);
    j_key("acceptances"); j_u32_arr(js, n_js);
    j_key("live_after_round"); j_u32_arr(lives, n_js);
    if (!prefill) {
        j_key("cold_mode"); j_bool(1);
        j_ids_key("cold_ref", cold_ref, cold_len);
    }
    j_key("tail_start"); j_u32(tail_start);
    j_ids_key("tail", tail, have);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* Transactional rewind matrix: for each keep, a fresh run advances to
 * S+nstep, an idempotent no-op rewind probes the current length, then the
 * rewind to keep, then continuation must match the reference exactly.
 * Keeps crossing the KV capacity exercise ring wrap. */
static int cmd_rewind(Ctx *cx, const uint32_t *ids, uint32_t S, uint32_t nstep,
                      const uint32_t *keeps, uint32_t n_keeps) {
    const uint32_t N = cx->dims.n_layers;
    const int geom[6] = {0, (int)N, 0, 1, 1, cx->n_ctx};
    Counters *c = &cx->counters;
    static uint32_t ingested[MAX_IDS], results[256], cont_len[64], chain_arg[MAX_IDS];

    uint32_t n_res = 0;
    const uint32_t full = S + nstep;
    static uint32_t tokens[MAX_IDS];
    memcpy(tokens, ids, S * 4);
    for (uint32_t k = 0; k < n_keeps; k++) {
        const uint32_t keep = keeps[k];
        if (keep + 3 > full) usage_die("keep must leave 3 continuation steps");
        uint32_t arg[MAX_IDS];
        ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
        eng_prefill(e, ids, S, arg, c);
        memcpy(ingested, ids, S * 4);
        uint32_t prev = arg[S - 1];
        for (uint32_t i = S; i < full; i++) {
            ingested[i] = prev;
            eng_step_last(e, prev, &arg[i]);
            c->forwards++;
            prev = arg[i];
        }
        tokens[S] = arg[S - 1];
        for (uint32_t i = S + 1; i < full; i++) tokens[i] = arg[i - 1];
        memcpy(chain_arg, arg, full * 4);
        uint32_t live = eng_rewind(&e, cx->model, geom, ingested, full, c);
        if (live != full) fail_scenario("rewind", "no-op rewind changed length");
        live = eng_rewind(&e, cx->model, geom, ingested, keep, c);
        uint32_t am;
        uint32_t steps = 0;
        /* results[i] is the argmax after ingesting tokens[keep+i] */
        for (uint32_t pos = keep; pos + 1 < full && steps < 3; pos++, steps++) {
            eng_step_last(e, tokens[pos], &am);
            c->forwards++;
            results[n_res++] = am;
            ingested[pos] = tokens[pos];
        }
        cont_len[k] = steps;
        ls_engine_close(e);
    }

    printf("{\"ok\":true");
    j_ids_key("reference", tokens, full);
    j_key("keeps"); j_u32_arr(keeps, n_keeps);
    j_key("cont_lens"); j_u32_arr(cont_len, n_keeps);
    j_ids_key("continuations", results, n_res);
    /* chain_arg[p] is the unwound chain's argmax after ingesting tokens[0..p] */
    j_ids_key("per_position", chain_arg, full);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* ---- KV export (engine level) ------------------------------------------------------ */

static int cmd_kv_export(Ctx *cx, uint32_t dec_step, const uint32_t *ids,
                         uint32_t S, const char *outdir) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
    uint32_t arg[MAX_IDS], tail[MAX_IDS];
    eng_prefill(e, ids, S, arg, c);
    eng_decode(e, arg[S - 1], dec_step, tail, c);
    const uint32_t live = S + dec_step;

    if (mkdir(outdir, 0755) != 0 && errno != EEXIST)
        fail_scenario("kv-export", "cannot create outdir");

    char idx_path[LSP1_PATH_MAX];
    snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", outdir);
    FILE *idx = fopen(idx_path, "w");
    if (!idx) fail_scenario("kv-export", "cannot write descs.txt");
    fprintf(idx, "layers %u\nn_owned %u\nn_ctx %d\nlive %u\n",
            N, N, cx->n_ctx, live);

    uint32_t first_dtype = 0;
    for (uint32_t layer = 0; layer < N; layer++) {
        for (uint32_t which = 0; which < 2; which++) {
            ls_kv_desc d;
            memset(&d, 0, sizeof(d));
            d.layer = layer;
            d.which = which;
            const size_t n = ls_engine_kv_export(e, &d, NULL, 0);
            c->kv_exports++;
            if (g_missing_kv_export) fail_missing("ls_engine_kv_export");
            if (n == 0) fail_engine_phase(e, "export refused by backend", "kv-export");
            void *buf = malloc(n);
            void *buf2 = malloc(n);
            if (!buf || !buf2) fail_scenario("alloc", "malloc failed");
            if (ls_engine_kv_export(e, &d, buf, n) != n) {
                fail_engine_phase(e, "copy export refused or length differs", "kv-export");
            }
            c->kv_exports++;
            /* determinism / no-downcast probe: re-export, bytes identical */
            ls_kv_desc d2 = d;
            const size_t n2 = ls_engine_kv_export(e, &d2, buf2, n);
            c->kv_exports++;
            const int stable = (n2 == n) && memcmp(buf, buf2, n) == 0;
            const int desc_same = d2.dtype == d.dtype && d2.hkv == d.hkv &&
                                  d2.t_live == d.t_live && d2.d == d.d &&
                                  d2.pos == d.pos &&
                                  d2.ring_start == d.ring_start &&
                                  d2.capacity == d.capacity;
            if (!first_dtype) first_dtype = d.dtype;
            char bin_path[LSP1_PATH_MAX];
            snprintf(bin_path, sizeof(bin_path), "%s/kv_%u_%u.bin",
                     outdir, layer, which);
            FILE *b = fopen(bin_path, "wb");
            if (!b || fwrite(buf, 1, n, b) != n)
                fail_scenario("kv-export", "bin write failed");
            if (b) fclose(b);
            free(buf);
            free(buf2);
            fprintf(idx,
                    "D layer=%u which=%u dtype=%u hkv=%u t_live=%u d=%u "
                    "pos=%u ring_start=%u capacity=%u stable=%d desc_same=%d "
                    "bytes=%zu file=%s\n",
                    d.layer, d.which, d.dtype, d.hkv, d.t_live, d.d, d.pos,
                    d.ring_start, d.capacity, stable, desc_same, n, bin_path);
        }
    }
    fclose(idx);
    ls_engine_close(e);

    printf("{\"ok\":true");
    j_key("live"); j_u32(live);
    j_key("n_owned"); j_u32(N);
    j_key("native_dtype"); j_u32(first_dtype);
    j_key("descs_file"); j_str(idx_path);
    j_key("raw_kv_bytes_layer0");
    {
        unsigned char errbuf[256] = {0};
        nano_ls_h *h = nano_ls_open(cx->model, (uint32_t)cx->n_ctx, errbuf,
                                    sizeof(errbuf));
        if (!h) {
            if (g_missing_nano_open) fail_missing("nano_ls_open");
            fputs("null", stdout);
        } else {
            const size_t kb = nano_ls_kv_bytes(h, 0);
            if (g_missing_kv_bytes) fputs("null", stdout);
            else j_u64((uint64_t)kb);
            nano_ls_close(h);
        }
    }
    j_counters(c);
    finish_json(0);
    return 0;
}

/* Export at the FULL window boundary (live == n_ctx): still dense
 * unwrapped, so it must succeed with t_live == pos == capacity. */
static int cmd_kv_export_wrap(Ctx *cx, const uint32_t *ids, uint32_t S) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
    uint32_t arg[MAX_IDS], tail[MAX_IDS];
    eng_prefill(e, ids, S, arg, c);
    eng_decode(e, arg[S - 1], (uint32_t)cx->n_ctx - S, tail, c);
    const uint32_t live = (uint32_t)cx->n_ctx;
    ls_kv_desc d;
    memset(&d, 0, sizeof(d));
    d.layer = 0;
    d.which = 0;
    char err_copy[256] = {0};
    const size_t n = ls_engine_kv_export(e, &d, NULL, 0);
    c->kv_exports++;
    if (g_missing_kv_export) fail_missing("ls_engine_kv_export");
    {
        const char *m = ls_engine_last_error(e);
        if (m) strncpy(err_copy, m, sizeof(err_copy) - 1);
    }
    ls_engine_close(e);
    const int ok = n > 0;
    printf("{\"ok\":%s", ok ? "true" : "false");
    j_key("live"); j_u32(live);
    j_key("desc_dtype"); j_u32(d.dtype);
    j_key("desc_t_live"); j_u32(d.t_live);
    j_key("desc_pos"); j_u32(d.pos);
    j_key("desc_ring_start"); j_u32(d.ring_start);
    j_key("desc_capacity"); j_u32(d.capacity);
    j_key("bytes"); j_u64((uint64_t)n);
    if (!ok) {
        j_key("error"); j_str(err_copy);
        j_counters(c);
        finish_json(3);
    }
    j_counters(c);
    finish_json(0);
    return 0;
}

/* Empty parts=3 norm span: lo==hi engine, hidden in, argmax out. */
static int cmd_normtail(Ctx *cx) {
    Counters *c = &cx->counters;
    ls_engine *e = eng_open(cx->model, 0, 0, 3, 0, 1, cx->n_ctx);
    const uint32_t owned = ls_engine_n_owned(e);
    if (owned != 0) {
        ls_engine_close(e);
        fail_scenario("normtail", "parts=3 span must own zero layers");
    }
    const uint32_t D = cx->dims.n_embd;
    float *row[2] = {malloc(D * sizeof(float)), malloc(D * sizeof(float))};
    if (!row[0] || !row[1]) fail_scenario("alloc", "malloc failed");
    for (uint32_t j = 0; j < D; j++) {
        row[0][j] = 0.25f * (float)(j % 64);
        row[1][j] = -0.5f * (float)(j % 64) + 1.0f;
    }
    uint32_t am[2];
    for (uint32_t i = 0; i < 2; i++) {
        if (ls_engine_forward(e, -1, row[i], 1, 0, &am[i], NULL) != 0) {
            ls_engine_close(e);
            fail_scenario("normtail", "norm-tail forward failed");
        }
        c->forwards++;
    }
    ls_engine_close(e);
    free(row[0]);
    free(row[1]);
    if (am[0] >= cx->dims.n_vocab || am[1] >= cx->dims.n_vocab)
        fail_scenario("normtail", "argmax out of vocabulary");
    printf("{\"ok\":true");
    j_key("owned"); j_u32(owned);
    j_key("argmax"); j_u32_arr(am, 2);
    j_counters(c);
    finish_json(0);
    return 0;
}

typedef struct {
    ls_kv_desc d;
    size_t bytes;
    char file[LSP1_PATH_MAX];
    unsigned char *data;
} KvBlob;

static int parse_uint(const char *s, const char *key, uint32_t *out) {
    const char *p = strstr(s, key);
    if (!p) return 0;
    *out = (uint32_t)strtoul(p + strlen(key), NULL, 10);
    return 1;
}

/* Greedy chain through the RAW shim (nano_ls_step/argmax): the reference
 * for fresh-process raw-KV continuation. Same forwardPartial math as the
 * engine path, so it must equal the ls_engine chain and the public CLI. */
static int cmd_raw_chain(Ctx *cx, uint32_t nstep, const uint32_t *ids,
                         uint32_t S) {
    Counters *c = &cx->counters;
    unsigned char errbuf[256] = {0};
    nano_ls_h *h = nano_ls_open(cx->model, (uint32_t)cx->n_ctx, errbuf,
                                sizeof(errbuf));
    if (!h) {
        if (g_missing_nano_open) fail_missing("nano_ls_open");
        printf("{\"ok\":false");
        j_key("error"); j_str("nano_ls_open failed");
        j_key("detail"); j_str((const char *)errbuf);
        finish_json(3);
    }
    static uint32_t arg[MAX_IDS], chain[MAX_IDS];
    const uint32_t N = cx->dims.n_layers;
    uint32_t tok = 0;
    /* chain is the generated sequence: chain[0] is the prompt's last argmax,
     * chain[i+1] the argmax after ingesting chain[i] */
    for (uint32_t i = 0; i + 1 < S + nstep; i++) {
        tok = i < S ? ids[i] : (i == S ? arg[S - 1] : chain[i - S]);
        const uint32_t pos = i;
        /* logits at every position: the last prompt position's argmax is the
         * first generated token */
        const int emit = 1;
        if (nano_ls_step(h, pos, (int)tok, 0, N, 0, emit) != 0)
            fail_scenario("raw-chain", "nano_ls_step failed");
        c->forwards++;
        if (i < S) {
            arg[i] = nano_ls_argmax(h, NULL);
        } else {
            chain[i - S + 1] = nano_ls_argmax(h, NULL);
        }
    }
    chain[0] = arg[S - 1];
    nano_ls_close(h);
    printf("{\"ok\":true");
    j_ids_key("per_position", arg, S);
    j_ids_key("ids", chain, nstep);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* The raw shim validates by (layer, which, byte count) only, so the image's
 * descriptor fields are checked here and each refusal names its field.
 * Returns NULL when the blob is acceptable, else a reason (in buf). */
static const char *raw_desc_problem(const KvBlob *b, uint32_t i, uint32_t live,
                                    uint32_t n_ctx_file, uint32_t geom_hkv,
                                    uint32_t geom_d, size_t sz, size_t want,
                                    char *buf, size_t cap) {
    if (b->d.layer != i / 2 || b->d.which != i % 2)
        return "descriptor order: layers must ascend with K then V";
    if (b->d.dtype != 3) {
        snprintf(buf, cap, "dtype %u: the raw image is native FP32 (dtype 3); "
                           "no BF16 relabel and no downcast", b->d.dtype);
        return buf;
    }
    if (b->d.hkv != geom_hkv || b->d.d != geom_d) {
        snprintf(buf, cap, "geometry hkv=%u d=%u differs from the exported %u x %u",
                 b->d.hkv, b->d.d, geom_hkv, geom_d);
        return buf;
    }
    if (b->d.capacity != n_ctx_file) {
        snprintf(buf, cap, "capacity %u differs from the exported n_ctx %u",
                 b->d.capacity, n_ctx_file);
        return buf;
    }
    if (b->d.ring_start != 0) {
        snprintf(buf, cap, "ring_start %u: only dense unwrapped rings import (ring_start 0)",
                 b->d.ring_start);
        return buf;
    }
    if (b->d.pos != live) {
        snprintf(buf, cap, "position pos=%u but the exported live length is %u",
                 b->d.pos, live);
        return buf;
    }
    if (b->d.t_live != b->d.pos) {
        snprintf(buf, cap, "t_live %u != pos %u: the dense unwrapped rule needs t_live == pos",
                 b->d.t_live, b->d.pos);
        return buf;
    }
    if (sz != want) {
        snprintf(buf, cap, "byte count %zu but the full native ring is %zu bytes", sz, want);
        return buf;
    }
    return NULL;
}

/* Raw native FP32 KV export: nano_ls_kv_desc + nano_ls_kv_export per
 * layer/which; descriptors and bytes land in OUTDIR in the standard
 * format so both import paths (and the pytest hash layer) read them. */
static int cmd_raw_kv_export(Ctx *cx, const uint32_t *ids, uint32_t S,
                             uint32_t dec_step, const char *outdir) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    unsigned char errbuf[256] = {0};
    nano_ls_h *h = nano_ls_open(cx->model, (uint32_t)cx->n_ctx, errbuf,
                                sizeof(errbuf));
    if (!h) {
        if (g_missing_nano_open) fail_missing("nano_ls_open");
        printf("{\"ok\":false");
        j_key("error"); j_str("nano_ls_open failed");
        finish_json(3);
    }
    /* advance the shim session: the greedy chain via step/argmax; logits at
     * every position, or argmax reads stale zeros and the chain is garbage */
    uint32_t prev = 0;
    for (uint32_t i = 0; i < S + dec_step; i++) {
        const uint32_t tok = i < S ? ids[i] : prev;
        if (nano_ls_step(h, i, (int)tok, 0, N, 0, 1) != 0)
            fail_scenario("raw-kv-export", "nano_ls_step failed");
        c->forwards++;
        prev = nano_ls_argmax(h, NULL);
    }
    const uint32_t live = S + dec_step;
    if (mkdir(outdir, 0755) != 0 && errno != EEXIST)
        fail_scenario("raw-kv-export", "cannot create outdir");
    char idx_path[LSP1_PATH_MAX];
    snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", outdir);
    FILE *idx = fopen(idx_path, "w");
    if (!idx) fail_scenario("raw-kv-export", "cannot write descs.txt");
    fprintf(idx, "layers %u\nn_owned %u\nn_ctx %d\nlive %u\n",
            N, N, cx->n_ctx, live);
    uint32_t first_dtype = 0;
    for (uint32_t layer = 0; layer < N; layer++) {
        for (uint32_t which = 0; which < 2; which++) {
            ls_kv_desc d;
            memset(&d, 0, sizeof(d));
            if (nano_ls_kv_desc(h, layer, which, &d) != 0) {
                if (g_missing_kv_desc) fail_missing("nano_ls_kv_desc");
                fail_scenario("raw-kv-export", "nano_ls_kv_desc refused");
            }
            c->kv_exports++;
            /* raw snapshots are the complete native ring, not only live T */
            const size_t n = (size_t)d.hkv * d.capacity * d.d * (d.dtype == 3 ? 4 : 2);
            void *buf = malloc(n ? n : 1);
            void *buf2 = malloc(n ? n : 1);
            if (!buf || !buf2) fail_scenario("alloc", "malloc failed");
            const long long g1 = nano_ls_kv_raw_export(h, layer, (int)which,
                                                       buf, n);
            c->kv_exports++;
            if (g_missing_raw_export) fail_missing("nano_ls_kv_raw_export");
            if (g1 < 0 || (size_t)g1 != n)
                fail_scenario("raw-kv-export", "raw export length mismatch");
            const long long g2 = nano_ls_kv_raw_export(h, layer, (int)which,
                                                       buf2, n);
            c->kv_exports++;
            const int stable = (g2 == g1) && memcmp(buf, buf2, n) == 0;
            if (!first_dtype) first_dtype = d.dtype;
            char bin_path[LSP1_PATH_MAX];
            snprintf(bin_path, sizeof(bin_path), "%s/r_%u_%u.bin",
                     outdir, layer, which);
            FILE *b = fopen(bin_path, "wb");
            if (!b || fwrite(buf, 1, n, b) != n)
                fail_scenario("raw-kv-export", "bin write failed");
            if (b) fclose(b);
            free(buf);
            free(buf2);
            fprintf(idx,
                    "D layer=%u which=%u dtype=%u hkv=%u t_live=%u d=%u "
                    "pos=%u ring_start=%u capacity=%u stable=%d desc_same=1 "
                    "bytes=%zu file=%s\n",
                    d.layer, d.which, d.dtype, d.hkv, d.t_live, d.d, d.pos,
                    d.ring_start, d.capacity, stable, n, bin_path);
        }
    }
    nano_ls_close(h);
    printf("{\"ok\":true");
    j_key("live"); j_u32(live);
    j_key("n_owned"); j_u32(N);
    j_key("native_dtype"); j_u32(first_dtype);
    j_key("descs_file"); j_str(idx_path);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* Fresh process: import the raw FP32 image into a new shim session and
 * continue the greedy chain; exact IDs vs the raw-chain reference. */
static int cmd_raw_kv_import(Ctx *cx, const char *kvdir, const char *mangle,
                             uint32_t cont_steps, const uint32_t *ids, uint32_t S) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    static KvBlob blobs[128];
    uint32_t n_blobs = 0, live = 0, n_ctx_file = 0;
    char idx_path[LSP1_PATH_MAX];
    snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", kvdir);
    FILE *idx = fopen(idx_path, "r");
    if (!idx) fail_scenario("raw-kv-import", "cannot open descs.txt");
    char line[1024];
    while (fgets(line, sizeof(line), idx)) {
        if (!strncmp(line, "live ", 5))
            live = (uint32_t)strtoul(line + 5, NULL, 10);
        else if (!strncmp(line, "n_ctx ", 6))
            n_ctx_file = (uint32_t)strtoul(line + 6, NULL, 10);
        else if (!strncmp(line, "D ", 2)) {
            KvBlob *b = &blobs[n_blobs];
            memset(b, 0, sizeof(*b));
            if (!parse_uint(line, "layer=", &b->d.layer) ||
                !parse_uint(line, "which=", &b->d.which) ||
                !parse_uint(line, "dtype=", &b->d.dtype) ||
                !parse_uint(line, "hkv=", &b->d.hkv) ||
                !parse_uint(line, "t_live=", &b->d.t_live) ||
                !parse_uint(line, "d=", &b->d.d) ||
                !parse_uint(line, "pos=", &b->d.pos) ||
                !parse_uint(line, "ring_start=", &b->d.ring_start) ||
                !parse_uint(line, "capacity=", &b->d.capacity))
                fail_scenario("raw-kv-import", "bad desc line");
            const char *fp = strstr(line, "file=");
            if (!fp) fail_scenario("raw-kv-import", "bad desc line (file)");
            const char *base = strrchr(fp + 5, '/');
            base = base ? base + 1 : fp + 5;
            snprintf(b->file, sizeof(b->file), "%s/%s", kvdir, base);
            size_t fl = strlen(b->file);
            while (fl && (b->file[fl - 1] == '\n' || b->file[fl - 1] == '\r'))
                b->file[--fl] = '\0';
            n_blobs++;
        }
    }
    fclose(idx);
    if (n_blobs != N * 2) fail_scenario("raw-kv-import", "desc count mismatch");
    if (n_ctx_file != (uint32_t)cx->n_ctx)
        fail_scenario("raw-kv-import", "n_ctx mismatch vs export");
    const uint32_t geom_hkv = blobs[0].d.hkv, geom_d = blobs[0].d.d;
    const uint32_t last = n_blobs - 1;
    if (!strcmp(mangle, "trunc") || !strcmp(mangle, "shortbytes")) {
        FILE *b = fopen(blobs[last].file, "r+b");
        if (!b) fail_scenario("raw-kv-import", "cannot open bin");
        if (fseek(b, 0, SEEK_END)) fail_scenario("raw-kv-import", "seek");
        const long sz = ftell(b);
        const long cut = !strcmp(mangle, "trunc") ? 16 : 2;
        if (sz < cut || ftruncate(fileno(b), sz - cut) != 0)
            fail_scenario("raw-kv-import", "truncate failed");
        fclose(b);
    } else if (!strcmp(mangle, "payloadflip")) {
        FILE *b = fopen(blobs[last].file, "r+b");
        if (!b) fail_scenario("raw-kv-import", "cannot open bin");
        /* flip the high byte of the first value: position 0 is live data
         * (the ring's unwritten half would change nothing the model reads) */
        if (fseek(b, 3, SEEK_SET)) fail_scenario("raw-kv-import", "seek");
        const int ch = fgetc(b);
        if (fseek(b, 3, SEEK_SET)) fail_scenario("raw-kv-import", "seek");
        if (fputc(ch ^ 0xFF, b) == EOF) fail_scenario("raw-kv-import", "flip failed");
        fclose(b);
    } else if (!strcmp(mangle, "stalepos")) {
        blobs[last].d.pos += 1;
    } else if (!strcmp(mangle, "ringshift")) {
        blobs[last].d.ring_start = 1;
    } else if (!strcmp(mangle, "hdvmismatch")) {
        blobs[last].d.hkv += 1;
    } else if (!strcmp(mangle, "winm1")) {
        blobs[0].d.t_live -= 1;
    } else if (!strcmp(mangle, "winp1")) {
        blobs[0].d.t_live += 1;
    } else if (!strcmp(mangle, "dtflip")) {
        blobs[0].d.dtype = 2;
    } else if (strcmp(mangle, "none") && strcmp(mangle, "noimport")) {
        usage_die("raw mangle must be none|trunc|shortbytes|payloadflip|"
                  "stalepos|ringshift|hdvmismatch|winm1|winp1|dtflip");
    }

    /* The reference chain comes from ANOTHER process (the raw-chain scenario,
     * via NANO_RAW_PERPOS and NANO_RAW_TOKENS): a reference model run in this
     * process was measured to derail both itself and the import under test,
     * so this scenario never opens one. tokens[p] is the token ingested at
     * position p (prompt, then the greedy chain); ams[p] the argmax after
     * ingesting tokens[0..p]. */
    static uint32_t tokens[MAX_IDS], ams[MAX_IDS];
    const uint32_t total = live + cont_steps + 2;
    const char *perpos_path = getenv("NANO_RAW_PERPOS");
    const char *gen_path = getenv("NANO_RAW_TOKENS");
    if (!perpos_path || !gen_path)
        fail_scenario("raw-kv-import", "NANO_RAW_PERPOS and NANO_RAW_TOKENS are required");
    {
        FILE *fp = fopen(perpos_path, "r");
        if (!fp) fail_scenario("raw-kv-import", "cannot open NANO_RAW_PERPOS file");
        for (uint32_t i = 0; i < S; i++)
            if (fscanf(fp, "%u", &ams[i]) != 1)
                fail_scenario("raw-kv-import", "NANO_RAW_PERPOS too short");
        fclose(fp);
        FILE *f = fopen(gen_path, "r");
        if (!f) fail_scenario("raw-kv-import", "cannot open NANO_RAW_TOKENS file");
        uint32_t n = 0;
        while (S - 1 + n < total && fscanf(f, "%u", &ams[S - 1 + n]) == 1) n++;
        fclose(f);
        if (S - 1 + n < total) fail_scenario("raw-kv-import", "NANO_RAW_TOKENS too short");
        memcpy(tokens, ids, S * 4);
        for (uint32_t i = S; i < total; i++) tokens[i] = ams[i - 1];
    }

    unsigned char errbuf[256] = {0};
    nano_ls_h *h = nano_ls_open(cx->model, (uint32_t)cx->n_ctx, errbuf,
                                sizeof(errbuf));
    if (!h) {
        if (g_missing_nano_open) fail_missing("nano_ls_open");
        printf("{\"ok\":false");
        j_key("error"); j_str("nano_ls_open failed");
        finish_json(3);
    }
    uint32_t refused[128], n_refused = 0;
    char first_err[256] = {0};
    KvBlob backup[128];
    memset(backup, 0, sizeof(backup));
    for (uint32_t i = 0; i < n_blobs; i++) {
        const uint32_t layer = i / 2, which = i % 2;
        backup[i].bytes = nano_ls_kv_bytes(h, layer);
        if (!backup[i].bytes) fail_scenario("raw-kv-import", "zero raw backup size");
        backup[i].data = malloc(backup[i].bytes);
        if (!backup[i].data) fail_scenario("alloc", "raw backup malloc failed");
        if (nano_ls_kv_raw_export(h, layer, (int)which, backup[i].data,
                                  backup[i].bytes) < 0)
            fail_scenario("raw-kv-import", "raw backup export failed");
    }
    for (uint32_t i = 0; i < n_blobs; i++) {
        KvBlob *b = &blobs[i];
        FILE *bf = fopen(b->file, "rb");
        if (!bf) fail_scenario("raw-kv-import", "cannot open bin");
        if (fseek(bf, 0, SEEK_END)) fail_scenario("raw-kv-import", "seek");
        const long sz = ftell(bf);
        rewind(bf);
        b->data = malloc((size_t)sz);
        if (!b->data) fail_scenario("alloc", "malloc failed");
        if (fread(b->data, 1, (size_t)sz, bf) != (size_t)sz)
            fail_scenario("raw-kv-import", "short read");
        fclose(bf);
        b->bytes = (size_t)sz;
        /* raw snapshots contain the complete native ring, not only live T */
        const size_t want = (size_t)geom_hkv * n_ctx_file * geom_d * 4;
        char reason[256];
        const char *why = raw_desc_problem(&blobs[i], i, live, n_ctx_file, geom_hkv, geom_d,
                                           (size_t)sz, want, reason, sizeof(reason));
        if (why) {
            if (n_refused < 128) refused[n_refused++] = i;
            if (first_err[0] == 0) snprintf(first_err, sizeof(first_err), "%s", why);
            free(b->data);
            b->data = NULL;
            continue;
        }
        /* "noimport" is the negative control: accept the image, install none
         * of it, and let the continuation run on an empty history */
        if (strcmp(mangle, "noimport") != 0 &&
            nano_ls_kv_raw_import(h, b->d.layer, (int)b->d.which,
                                  b->data, b->bytes) != 0) {
            c->kv_imports++;
            if (n_refused < 128) refused[n_refused++] = i;
            if (!first_err[0]) {
                const char *m = nano_ls_last_error(h);
                snprintf(first_err, sizeof(first_err), "%s",
                         m ? m : "raw native import refused by shim");
            }
            free(b->data);
            b->data = NULL;
            continue;
        }
    }
    /* -1 = nothing installed (refused, or the noimport control) */
    int verbatim = (n_refused || !strcmp(mangle, "noimport")) ? -1 : 1;
    if (n_refused) {
        for (uint32_t i = 0; i < n_blobs; i++) {
            if (nano_ls_kv_raw_import(h, i / 2, (int)(i % 2), backup[i].data,
                                      backup[i].bytes) != 0)
                fail_scenario("raw-kv-import", "rollback restore failed");
        }
        if (nano_ls_set_position(h, 0) != 0)
            fail_scenario("raw-kv-import", "rollback cursor restore failed");
    } else if (nano_ls_set_position(h, live) != 0) {
        if (g_missing_set_position) fail_missing("nano_ls_set_position");
        fail_scenario("raw-kv-import", "cursor commit failed");
    }
    /* Verbatim proof, independent of argmax margins: re-export every buffer
     * and compare it bit for bit with the image that was installed. */
    if (verbatim == 1) {
        for (uint32_t i = 0; i < n_blobs; i++) {
            void *chk = malloc(blobs[i].bytes);
            if (!chk) fail_scenario("alloc", "malloc failed");
            const long long g = nano_ls_kv_raw_export(h, i / 2, (int)(i % 2), chk,
                                                      blobs[i].bytes);
            c->kv_exports++;
            if (g < 0 || memcmp(chk, blobs[i].data, blobs[i].bytes) != 0) verbatim = 0;
            free(chk);
        }
    }
    for (uint32_t i = 0; i < n_blobs; i++) free(blobs[i].data);
    for (uint32_t i = 0; i < n_blobs; i++) free(backup[i].data);

    /* continue the greedy chain from the install point */
    const uint32_t live_now = n_refused ? 0 : live;
    static uint32_t tail[MAX_IDS];
    uint32_t steps = 0;
    for (uint32_t pos = live_now; steps <= cont_steps; pos++, steps++) {
        if (nano_ls_step(h, pos, (int)tokens[pos], 0, N, 0, 1) != 0)
            fail_scenario("raw-kv-import", "continuation step failed");
        c->forwards++;
        tail[steps] = nano_ls_argmax(h, NULL);
    }
    nano_ls_close(h);

    printf("{\"ok\":true");
    j_key("mangle"); j_str(mangle);
    j_key("expect_refuse"); j_bool(strcmp(mangle, "none") != 0 && strcmp(mangle, "payloadflip") != 0 && strcmp(mangle, "noimport") != 0);
    j_key("live_export"); j_u32(live);
    j_key("live_now"); j_u32(live_now);
    j_key("installed_verbatim"); j_int(verbatim);
    j_key("n_blobs"); j_u32(n_blobs);
    j_key("n_refused"); j_u32(n_refused);
    j_key("refused_index"); j_u32_arr(refused, n_refused);
    j_key("first_error"); j_str(first_err);
    j_ids_key("reference_tail", ams + live_now, cont_steps + 1);
    j_ids_key("tail", tail, cont_steps + 1);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* ---- KV import (fresh process) ------------------------------------------------------ */

static int cmd_kv_import(Ctx *cx, const char *kvdir, const char *mangle,
                         uint32_t cont_steps, const uint32_t *ids, uint32_t S) {
    const uint32_t N = cx->dims.n_layers;
    Counters *c = &cx->counters;
    char idx_path[LSP1_PATH_MAX];
    snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", kvdir);
    FILE *idx = fopen(idx_path, "r");
    if (!idx) fail_scenario("kv-import", "cannot open descs.txt");
    char line[1024];
    uint32_t live = 0, n_ctx_file = 0;
    static KvBlob blobs[128];
    uint32_t n_blobs = 0;
    while (fgets(line, sizeof(line), idx)) {
        if (!strncmp(line, "live ", 5))
            live = (uint32_t)strtoul(line + 5, NULL, 10);
        else if (!strncmp(line, "n_ctx ", 6))
            n_ctx_file = (uint32_t)strtoul(line + 6, NULL, 10);
        else if (!strncmp(line, "D ", 2)) {
            KvBlob *b = &blobs[n_blobs];
            memset(b, 0, sizeof(*b));
            if (!parse_uint(line, "layer=", &b->d.layer) ||
                !parse_uint(line, "which=", &b->d.which) ||
                !parse_uint(line, "dtype=", &b->d.dtype) ||
                !parse_uint(line, "hkv=", &b->d.hkv) ||
                !parse_uint(line, "t_live=", &b->d.t_live) ||
                !parse_uint(line, "d=", &b->d.d) ||
                !parse_uint(line, "pos=", &b->d.pos) ||
                !parse_uint(line, "ring_start=", &b->d.ring_start) ||
                !parse_uint(line, "capacity=", &b->d.capacity))
                fail_scenario("kv-import", "bad desc line");
            const char *fp = strstr(line, "file=");
            if (!fp) fail_scenario("kv-import", "bad desc line (file)");
            /* descs.txt records the exporting process's absolute path;
             * resolve against the kvdir this process was handed instead */
            const char *base = strrchr(fp + 5, '/');
            base = base ? base + 1 : fp + 5;
            snprintf(b->file, sizeof(b->file), "%s/%s", kvdir, base);
            size_t fl = strlen(b->file);
            while (fl && (b->file[fl - 1] == '\n' || b->file[fl - 1] == '\r'))
                b->file[--fl] = '\0';
            n_blobs++;
        }
    }
    fclose(idx);
    if (n_blobs != N * 2) fail_scenario("kv-import", "desc count mismatch");
    if (n_ctx_file != (uint32_t)cx->n_ctx)
        fail_scenario("kv-import", "n_ctx mismatch vs export");

    /* reference from a fresh never-imported engine, long enough to cover
     * the install point plus the requested continuation. ams[i] is the
     * argmax after ingesting the chain's first i+1 tokens. */
    const uint32_t need = live + cont_steps + 2;
    static uint32_t ref[MAX_IDS], ams[MAX_IDS];
    {
        ls_engine *r = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
        uint32_t arg[MAX_IDS];
        eng_prefill(r, ids, S, arg, c);
        if (need < S) fail_scenario("kv-import", "export live below prompt");
        eng_decode(r, arg[S - 1], need - S, ref + S, c);
        memcpy(ams, arg, S * 4);
        memcpy(ams + S, ref + S, (need - S) * 4);
        memcpy(ref, ids, S * 4);
        ls_engine_close(r);
    }

    int expect_refuse = 0;
    const uint32_t last = n_blobs - 1;
    if (!strcmp(mangle, "trunc") || !strcmp(mangle, "shortbytes")) {
        /* byte-count damage is descriptor-checkable: only the LAST blob is
         * damaged, so earlier installs must roll back */
        expect_refuse = 1;
        FILE *b = fopen(blobs[last].file, "r+b");
        if (!b) fail_scenario("kv-import", "cannot open bin");
        if (fseek(b, 0, SEEK_END)) fail_scenario("kv-import", "seek failed");
        const long sz = ftell(b);
        if (sz < 32) fail_scenario("kv-import", "bin too small");
        if (ftruncate(fileno(b), mangle[0] == 't' ? sz - 16 : sz - 2))
            fail_scenario("kv-import", "ftruncate failed");
        fclose(b);
    } else if (!strcmp(mangle, "ringshift")) {
        /* only ring_start == 0 installs: a shifted image refuses by name */
        expect_refuse = 1;
        blobs[last].d.ring_start = 7;
    } else if (!strcmp(mangle, "hdvmismatch")) {
        /* a changed head geometry breaks the exact byte count */
        expect_refuse = 1;
        blobs[last].d.hkv += 1;
    } else if (!strcmp(mangle, "payloadflip")) {
        /* Undetectable by the frozen descriptor+bytes API (no checksum):
         * the contract allows either a refusal or a verbatim install. The
         * test asserts the disjunction, never a refusal. */
        expect_refuse = 0;
        FILE *b = fopen(blobs[last].file, "r+b");
        if (!b) fail_scenario("kv-import", "cannot open bin");
        if (fseek(b, 0, SEEK_END)) fail_scenario("kv-import", "seek failed");
        const long sz = ftell(b);
        if (fseek(b, sz / 2, SEEK_SET)) fail_scenario("kv-import", "seek");
        const int ch = fgetc(b);
        if (fseek(b, sz / 2, SEEK_SET)) fail_scenario("kv-import", "seek");
        fputc(ch ^ 0xFF, b);
        fclose(b);
    } else if (!strcmp(mangle, "winm1") || !strcmp(mangle, "winp1")) {
        /* window triple against the dense-unwrapped rule: only
         * t_live == pos installs; -1/+1 must refuse by name. +1 ships
         * byte-consistent rows so the field check is what fires. */
        expect_refuse = 1;
        if (!strcmp(mangle, "winm1")) {
            blobs[0].d.t_live -= 1;
        } else {
            blobs[0].d.t_live += 1;
            const size_t row = (size_t)blobs[0].d.hkv * blobs[0].d.d * 2;
            FILE *b = fopen(blobs[0].file, "ab");
            if (!b) fail_scenario("kv-import", "cannot open bin");
            for (size_t i = 0; i < row; i++) fputc(0, b);
            fclose(b);
        }
    } else if (!strcmp(mangle, "dtflip")) {
        /* generic path negotiates BF16 only: FP32 is a named refusal */
        expect_refuse = 1;
        blobs[0].d.dtype = 3;
    } else if (!strcmp(mangle, "stalepos")) {
        /* a mid-stream position change must refuse and roll back the
         * blobs already installed */
        expect_refuse = 1;
        blobs[last].d.pos += 1;
    } else if (strcmp(mangle, "none")) {
        usage_die("mangle must be none|trunc|shortbytes|ringshift|"
                  "hdvmismatch|payloadflip|winm1|winp1|dtflip|stalepos");
    }

    for (uint32_t i = 0; i < n_blobs; i++) {
        FILE *b = fopen(blobs[i].file, "rb");
        if (!b) fail_scenario("kv-import", "cannot open bin");
        if (fseek(b, 0, SEEK_END)) fail_scenario("kv-import", "seek failed");
        const long sz = ftell(b);
        rewind(b);
        blobs[i].data = malloc((size_t)sz);
        if (!blobs[i].data) fail_scenario("alloc", "malloc failed");
        if (fread(blobs[i].data, 1, (size_t)sz, b) != (size_t)sz)
            fail_scenario("kv-import", "short read");
        fclose(b);
        blobs[i].bytes = (size_t)sz;
    }

    ls_engine *e = eng_open(cx->model, 0, (int)N, 0, 1, 1, cx->n_ctx);
    uint32_t refused[128], n_refused = 0;
    char first_err[256] = {0};
    for (uint32_t i = 0; i < n_blobs; i++) {
        const KvBlob *b = &blobs[i];
        const int rc = ls_engine_kv_import(e, &b->d, b->data, b->bytes);
        c->kv_imports++;
        if (rc != 0) {
            if (n_refused < 128) refused[n_refused++] = i;
            if (!first_err[0]) {
                const char *m = ls_engine_last_error(e);
                snprintf(first_err, sizeof(first_err), "%s",
                         m ? m : "no named error");
            }
        }
    }
    for (uint32_t i = 0; i < n_blobs; i++) free(blobs[i].data);

    /* prior state intact: continue decode from the position the engine
     * legitimately holds (install point on success, pre-import point on
     * refusal) and require exact reference parity */
    const uint32_t live_now = (expect_refuse || (n_refused == n_blobs)) ? 0 : live;
    static uint32_t tokens[MAX_IDS];
    memcpy(tokens, ids, S * 4);
    for (uint32_t i = S; i < need; i++) tokens[i] = ref[i - 1];
    static uint32_t tail[MAX_IDS];
    uint32_t steps = 0;
    for (uint32_t pos = live_now; pos < need && steps <= cont_steps; pos++, steps++) {
        uint32_t am;
        eng_step_last(e, tokens[pos], &am);
        c->forwards++;
        tail[steps] = am;
    }
    ls_engine_close(e);

    printf("{\"ok\":true");
    j_key("mangle"); j_str(mangle);
    j_key("expect_refuse"); j_bool(expect_refuse);
    j_key("expect_refused_first");
    if (!strcmp(mangle, "trunc") || !strcmp(mangle, "shortbytes") ||
        !strcmp(mangle, "ringshift") || !strcmp(mangle, "hdvmismatch") ||
        !strcmp(mangle, "stalepos")) j_u32(last);
    else j_u32(0);
    j_key("live_export"); j_u32(live);
    j_key("live_now"); j_u32(live_now);
    j_key("n_blobs"); j_u32(n_blobs);
    j_key("n_refused"); j_u32(n_refused);
    j_key("refused_index"); j_u32_arr(refused, n_refused);
    j_key("first_error"); j_str(first_err);
    j_ids_key("reference_tail", ams + live_now, cont_steps + 1);
    j_ids_key("tail", tail, cont_steps + 1);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* ---- live modes over real LSP1 SHM ----------------------------------------------------- */

typedef struct {
    int lo, hi, first, last;
    const char *parts; /* NULL = all */
    const char *cin, *cout;
} Stage;

static void spawn_chain(Ctx *cx, const char *session, const char *stages,
                        const char *kv_flag, const char *kv_chan) {
    const uint32_t N = cx->dims.n_layers;
    Stage st[4];
    int nstages = 0;
    if (!strcmp(stages, "full")) {
        st[0] = (Stage){0, (int)N, 1, 1, NULL, "cin", "cout"};
        nstages = 1;
    } else if (!strncmp(stages, "split:", 6)) {
        const uint32_t K = (uint32_t)strtoul(stages + 6, NULL, 10);
        st[0] = (Stage){0, (int)K, 1, 0, NULL, "cin", "mid1"};
        st[1] = (Stage){(int)K, (int)N, 0, 1, NULL, "mid1", "cout"};
        nstages = 2;
    } else if (!strcmp(stages, "moe")) {
        st[0] = (Stage){0, (int)N, 1, 0, "attn", "cin", "mid1"};
        st[1] = (Stage){0, (int)N, 0, 0, "routed_experts", "mid1", "mid2"};
        st[2] = (Stage){0, (int)N, 0, 0, "shared_expert", "mid2", "mid3"};
        st[3] = (Stage){0, 0, 0, 1, "norm", "mid3", "cout"};
        nstages = 4;
    } else {
        usage_die("stages must be full|split:K|moe");
    }
    char nctx[16];
    snprintf(nctx, sizeof(nctx), "%d", cx->n_ctx);
    for (int i = 0; i < nstages; i++) {
        char lbuf[32], rbuf[LSP1_PATH_MAX], *argv[32];
        int n = 0;
        const int seq = g_spawn_seq++;
        snprintf(lbuf, sizeof(lbuf), "%d:%d", st[i].lo, st[i].hi);
        snprintf(rbuf, sizeof(rbuf), "/tmp/nano_lsp1_%d_report_%d",
                 (int)getpid(), seq);
        argv[n++] = (char *)cx->worker;
        argv[n++] = "--model";       argv[n++] = (char *)cx->model;
        argv[n++] = "--layers";      argv[n++] = lbuf;
        if (st[i].parts) {
            argv[n++] = "--parts";   argv[n++] = (char *)st[i].parts;
        }
        if (st[i].first) argv[n++] = "--first";
        if (st[i].last) argv[n++] = "--last";
        argv[n++] = "--session";     argv[n++] = (char *)session;
        argv[n++] = "--chan-in";     argv[n++] = (char *)st[i].cin;
        argv[n++] = "--chan-out";    argv[n++] = (char *)st[i].cout;
        if (kv_flag) {
            argv[n++] = (char *)kv_flag;
            argv[n++] = (char *)kv_chan;
        }
        argv[n++] = "--n-ctx";       argv[n++] = nctx;
        argv[n++] = "--report";      argv[n++] = rbuf;
        argv[n] = NULL;
        Worker w;
        memset(&w, 0, sizeof(w));
        snprintf(w.stderr_path, sizeof(w.stderr_path),
                 "/tmp/nano_lsp1_%d_stderr_%d", (int)getpid(), seq);
        snprintf(w.report_path, sizeof(w.report_path), "%s", rbuf);
        spawn_worker(&w, cx->worker, argv);
    }
}

/* One live session: optional KV import bootstrap, VERIFY prefill (with the
 * EXPORT_KV burst when asked), decode steps, EOS. Fills per_pos and dec.
 * Returns 0 when the worker refused the KV export by dying before any frame
 * (a named refusal, e.g. non-BF16 KV), else 1. */
static int live_session(Ctx *cx, const char *session, const char *stages,
                         const uint32_t *ids, uint32_t S, uint32_t nstep,
                         uint32_t *per_pos, uint32_t *dec, int export_kv,
                         const char *kv_dir, const char *import_dir) {
    const uint32_t D = cx->dims.n_embd;
    const uint64_t hidden_cap = (uint64_t)(S + 16) * D * 4;
    const uint64_t ids_cap = (uint64_t)(S + 16) * 4;
    const uint64_t kv_cap = (uint64_t)D * (uint32_t)cx->n_ctx * 2 * 2 + 4096;
    Counters *c = &cx->counters;
    lsp1_channel *cin = mk_channel(session, "cin", ids_cap, LSP1_DTYPE_U32, 2);
    lsp1_channel *cout = mk_channel(session, "cout", ids_cap, LSP1_DTYPE_U32, 2);
    lsp1_channel *kvout = NULL, *kvin = NULL;
    if (export_kv) kvout = mk_channel(session, "kvout", kv_cap, LSP1_DTYPE_BF16, 3);
    if (import_dir) kvin = mk_channel(session, "kvin", kv_cap, LSP1_DTYPE_BF16, 3);
    lsp1_channel *mids[3] = {NULL, NULL, NULL};
    if (!strcmp(stages, "moe")) {
        mids[0] = mk_channel(session, "mid1", hidden_cap, LSP1_DTYPE_FP32, 3);
        mids[1] = mk_channel(session, "mid2", hidden_cap, LSP1_DTYPE_FP32, 3);
        mids[2] = mk_channel(session, "mid3", hidden_cap, LSP1_DTYPE_FP32, 3);
    } else if (!strncmp(stages, "split:", 6)) {
        mids[0] = mk_channel(session, "mid1", hidden_cap, LSP1_DTYPE_FP32, 3);
    }

    spawn_chain(cx, session, stages, import_dir ? "--chan-kv-in" : (export_kv ? "--chan-kv" : NULL),
                import_dir ? "kvin" : (export_kv ? "kvout" : NULL));

    if (import_dir) {
        /* feed the captured KV image before any token record */
        char idx_path[LSP1_PATH_MAX];
        snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", import_dir);
        FILE *idx = fopen(idx_path, "r");
        if (!idx) fail_scenario("kv-import", "cannot open descs.txt");
        char line[1024];
        static uint8_t kbuf[1 << 24];
        while (fgets(line, sizeof(line), idx)) {
            if (strncmp(line, "D ", 2)) continue;
            uint32_t hkv, t_live, d;
            char file[LSP1_PATH_MAX];
            if (!parse_uint(line, "hkv=", &hkv) ||
                !parse_uint(line, "t_live=", &t_live) ||
                !parse_uint(line, "d=", &d))
                fail_scenario("kv-import", "bad desc line");
            const char *fp = strstr(line, "file=");
            if (!fp) fail_scenario("kv-import", "bad desc line (file)");
            const char *base = strrchr(fp + 5, '/');
            base = base ? base + 1 : fp + 5;
            snprintf(file, sizeof(file), "%s/%s", import_dir, base);
            size_t fl = strlen(file);
            while (fl && (file[fl - 1] == '\n' || file[fl - 1] == '\r'))
                file[--fl] = '\0';
            FILE *b = fopen(file, "rb");
            if (!b) fail_scenario("kv-import", "cannot open bin");
            const size_t got = fread(kbuf, 1, sizeof(kbuf), b);
            fclose(b);
            const uint32_t ksh[3] = {hkv, t_live, d};
            if (!lsp1_produce(kvin, kbuf, got, ksh, 0, false))
                fail_scenario("kv-import", "produce failed");
            c->records_out++;
        }
        fclose(idx);
        const uint32_t end_shape[3] = {1, 0, 0};
        if (!lsp1_produce(kvin, "", 0, end_shape, LSP1_END_OF_SESSION, true))
            fail_scenario("kv-import", "end produce failed");
        c->records_out++;
    }

    /* prefill: VERIFY, with the optional EXPORT_KV burst on the same record */
    send_u32(cin, ids, S, LSP1_VERIFY | (export_kv ? LSP1_EXPORT_KV : 0));
    c->records_in++;
    expect_reply(cout, S, per_pos, "verify");
    c->records_out++;

    if (export_kv) {
        char meta_path[LSP1_PATH_MAX];
        snprintf(meta_path, sizeof(meta_path), "%s/frames.txt", kv_dir);
        FILE *meta = fopen(meta_path, "w");
        if (!meta) fail_scenario("kv-export", "cannot write frames.txt");
        char idx_path[LSP1_PATH_MAX];
        snprintf(idx_path, sizeof(idx_path), "%s/descs.txt", kv_dir);
        FILE *idx = fopen(idx_path, "w");
        if (!idx) fail_scenario("kv-export", "cannot write descs.txt");
        fprintf(idx, "layers %u\nn_owned %u\nn_ctx %d\nlive %u\n",
                cx->dims.n_layers, cx->dims.n_layers, cx->n_ctx, S);
        uint32_t frames = 0;
        int refused = 0;
        const time_t t0 = time(NULL);
        for (;;) {
            uint32_t shape[3], fflags = 0;
            static uint8_t fbuf[1 << 24];
            /* Poll, and notice a worker that died before the first frame: on a
             * non-BF16 model the worker refuses the export by name and exits,
             * which is a contract outcome, not a lost frame. */
            int wr;
            for (;;) {
                wr = lsp1_wait(kvout, 1.0);
                if (wr != 0) break;
                if (g_n_workers > 0 && worker_exited(&g_workers[g_n_workers - 1])) {
                    refused = 1;
                    break;
                }
                if (difftime(time(NULL), t0) > REPLY_TIMEOUT_S)
                    fail_scenario("kv-export", "kv frame timeout");
            }
            if (refused) break;
            if (wr < 0) fail_scenario("kv-export", "kv frame wait failed");
            const int rc = lsp1_consume(kvout, fbuf, sizeof(fbuf), shape,
                                        &fflags, 5.0);
            if (rc <= 0) fail_scenario("kv-export", "kv frame read failed");
            if (fflags & LSP1_END_OF_SESSION) break;
            const uint64_t nbytes = (uint64_t)shape[0] * shape[1] * shape[2] * 2;
            char bin_path[LSP1_PATH_MAX];
            snprintf(bin_path, sizeof(bin_path), "%s/w_%u.bin", kv_dir, frames);
            FILE *b = fopen(bin_path, "wb");
            if (!b || fwrite(fbuf, 1, nbytes, b) != nbytes)
                fail_scenario("kv-export", "frame write failed");
            if (b) fclose(b);
            fprintf(meta, "F hkv=%u t_live=%u d=%u bytes=%llu file=%s\n",
                    shape[0], shape[1], shape[2],
                    (unsigned long long)nbytes, bin_path);
            fprintf(idx,
                    "D layer=%u which=%u dtype=2 hkv=%u t_live=%u d=%u "
                    "pos=%u ring_start=0 capacity=%u stable=1 desc_same=1 "
                    "bytes=%llu file=%s\n",
                    frames / 2, frames % 2, shape[0], shape[1], shape[2],
                    shape[1], shape[1], (unsigned long long)nbytes, bin_path);
            frames++;
        }
        fclose(meta);
        fclose(idx);
        if (refused) {
            /* no END_OF_SESSION: the worker is gone and produce() would block */
            lsp1_channel_close(cin);
            lsp1_channel_close(cout);
            lsp1_channel_close(kvout);
            return 0;
        }
        if (frames != 2 * cx->dims.n_layers)
            fail_scenario("kv-export", "frame count mismatch");
    }

    /* decode steps: dec is the generated sequence — dec[0] is the prompt's
     * last argmax, dec[i+1] the reply to ingesting dec[i] */
    uint32_t tok = per_pos[S - 1];
    dec[0] = tok;
    for (uint32_t i = 1; i < nstep; i++) {
        send_u32(cin, &tok, 1, 0);
        c->records_in++;
        uint32_t n = 0, rflags = 0;
        if (recv_reply(cout, &dec[i], MAX_IDS, &n, &rflags) <= 0) {
            char phase[128];
            snprintf(phase, sizeof(phase), "decode session=%s step=%u", session, i);
            fail_scenario(phase, "no decode reply");
        }
        c->records_out++;
        tok = dec[i];
    }
    send_ctl(cin, 0, LSP1_END_OF_SESSION);
    c->records_in++;

    lsp1_channel_close(cin);
    lsp1_channel_close(cout);
    for (int i = 0; i < 3; i++)
        if (mids[i]) lsp1_channel_close(mids[i]);
    if (kvout) lsp1_channel_close(kvout);
    if (kvin) lsp1_channel_close(kvin);
    return 1;
}

/* Spawn sites snapshot g_n_workers before spawning and wait their own
 * range afterwards — never a fixed index. */
static void wait_range(int first, int count, int *exits, long *hops) {
    for (int i = 0; i < count; i++) {
        exits[i] = worker_wait(&g_workers[first + i]);
        hops[i] = worker_hops(&g_workers[first + i]);
    }
}

static void j_exits_hops(const int *exits, const long *hops, int nw) {
    j_key("worker_exits");
    putchar('[');
    for (int i = 0; i < nw; i++) printf("%s%d", i ? "," : "", exits[i]);
    putchar(']');
    j_key("worker_hops");
    putchar('[');
    for (int i = 0; i < nw; i++) printf("%s%ld", i ? "," : "", hops[i]);
    putchar(']');
}

static void j_stderr_all(char *dst, size_t cap, int first, int count) {
    dst[0] = '\0';
    for (int i = first; i < first + count; i++) {
        char tail[720];
        worker_stderr_tail(&g_workers[i], tail, sizeof(tail));
        strncat(dst, tail, cap - strlen(dst) - 1);
    }
}

static int cmd_live_chain(Ctx *cx, const char *stages, const uint32_t *ids,
                          uint32_t S, uint32_t nstep) {
    char session[64];
    snprintf(session, sizeof(session), "nano-chain-%d", (int)getpid());
    static uint32_t per_pos[MAX_IDS], dec[MAX_IDS];
    Counters *c = &cx->counters;
    const int w0 = g_n_workers;
    live_session(cx, session, stages, ids, S, nstep, per_pos, dec, 0, NULL, NULL);
    const int nw = g_n_workers - w0;
    int exits[4];
    long hops[4];
    wait_range(w0, nw, exits, hops);
    char err[2048];
    j_stderr_all(err, sizeof(err), w0, nw);
    rm_session(session);
    printf("{\"ok\":true");
    j_key("session"); j_str(session);
    j_ids_key("per_position", per_pos, S);
    j_ids_key("ids", dec, nstep);
    j_exits_hops(exits, hops, nw);
    j_key("stderr_tail"); j_str(err);
    j_counters(c);
    finish_json(0);
    return 0;
}

static int cmd_live_orders(Ctx *cx, const uint32_t *ids, uint32_t S,
                           uint32_t nstep) {
    char session[64];
    snprintf(session, sizeof(session), "nano-orders-%d", (int)getpid());
    const uint64_t ids_cap = (uint64_t)(S + 16) * 4;
    Counters *c = &cx->counters;
    static uint32_t batch[MAX_IDS], serial[MAX_IDS], chunked[MAX_IDS], dec[MAX_IDS];
    lsp1_channel *cin = mk_channel(session, "cin", ids_cap, LSP1_DTYPE_U32, 2);
    lsp1_channel *cout = mk_channel(session, "cout", ids_cap, LSP1_DTYPE_U32, 2);
    const int w0 = g_n_workers;
    spawn_chain(cx, session, "full", NULL, NULL);

    /* order A: one VERIFY batch */
    send_u32(cin, ids, S, LSP1_VERIFY);
    c->records_in++;
    expect_reply(cout, S, batch, "verify-batch");

    /* order B: row-at-a-time VERIFY from a clean reset */
    send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
    c->resets++; c->records_in++;
    for (uint32_t i = 0; i < S; i++) {
        send_u32(cin, &ids[i], 1, LSP1_VERIFY);
        c->records_in++;
        expect_reply(cout, 1, &serial[i], "verify-serial");
    }

    /* order C: two chunks from another clean reset */
    send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
    c->resets++; c->records_in++;
    const uint32_t half = S / 2;
    send_u32(cin, ids, half, LSP1_VERIFY);
    c->records_in++;
    expect_reply(cout, half, chunked, "verify-chunk1");
    send_u32(cin, ids + half, S - half, LSP1_VERIFY);
    c->records_in++;
    expect_reply(cout, S - half, chunked + half, "verify-chunk2");

    /* continuation decode (state continues from order C's full prompt) */
    uint32_t tok = chunked[S - 1];
    dec[0] = tok; /* first generated token: the chunked prompt's last argmax */
    for (uint32_t i = 1; i < nstep; i++) {
        send_u32(cin, &tok, 1, 0);
        c->records_in++;
        uint32_t n = 0, rf = 0;
        if (recv_reply(cout, &dec[i], MAX_IDS, &n, &rf) <= 0)
            fail_scenario("decode", "no decode reply");
        c->records_out++;
        tok = dec[i];
    }
    send_ctl(cin, 0, LSP1_END_OF_SESSION);
    c->records_in++;
    lsp1_channel_close(cin);
    lsp1_channel_close(cout);
    int exits[1];
    long hops[1];
    wait_range(w0, 1, exits, hops);
    char err[1024];
    j_stderr_all(err, sizeof(err), w0, 1);
    rm_session(session);
    printf("{\"ok\":true");
    j_ids_key("order_batch", batch, S);
    j_ids_key("order_serial", serial, S);
    j_ids_key("order_chunked", chunked, S);
    j_ids_key("ids", dec, nstep);
    j_key("worker_exit"); j_int(exits[0]);
    j_key("worker_hops"); j_long(hops[0]);
    j_key("stderr_tail"); j_str(err);
    j_counters(c);
    finish_json(0);
    return 0;
}

static int cmd_live_draft(Ctx *cx, uint32_t K, const uint32_t *ids, uint32_t S,
                          uint32_t nstep) {
    char session[64];
    snprintf(session, sizeof(session), "nano-draft-%d", (int)getpid());
    const uint64_t ids_cap = (uint64_t)(S + 16) * 4;
    Counters *c = &cx->counters;
    static uint32_t per_pos[MAX_IDS], ref[MAX_IDS], proposals[256],
        accept[64], post[MAX_IDS], cold_prop[MAX_IDS];
    lsp1_channel *cin = mk_channel(session, "cin", ids_cap, LSP1_DTYPE_U32, 2);
    lsp1_channel *cout = mk_channel(session, "cout", ids_cap, LSP1_DTYPE_U32, 2);
    const int w0 = g_n_workers;
    spawn_chain(cx, session, "full", NULL, NULL);

    /* cold DRAFT before any VERIFY/forward in this session */
    {
        const uint32_t cold_req[2] = {ids[0], K};
        send_u32(cin, cold_req, 2, LSP1_DRAFT);
        c->records_in++;
        uint32_t n = 0, rf = 0;
        if (recv_reply(cout, cold_prop, MAX_IDS, &n, &rf) <= 0)
            fail_scenario("draft", "no cold draft reply");
        c->records_out++;
        if (n != K) fail_scenario("draft", "cold draft reply length != K");
    }
    send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
    c->resets++; c->records_in++;

    /* reference: plain decode without drafting */
    send_u32(cin, ids, S, LSP1_VERIFY);
    c->records_in++;
    expect_reply(cout, S, per_pos, "verify");
    /* ref is the generated sequence: ref[i] is the token at position S+i */
    uint32_t tok = per_pos[S - 1];
    ref[0] = tok;
    for (uint32_t i = 1; i < nstep; i++) {
        send_u32(cin, &tok, 1, 0);
        c->records_in++;
        uint32_t n = 0, rf = 0;
        if (recv_reply(cout, &ref[i], MAX_IDS, &n, &rf) <= 0)
            fail_scenario("decode", "no decode reply");
        c->records_out++;
        tok = ref[i];
    }

    /* reset, re-prefill, then draft rounds with full/partial/zero acceptance */
    send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
    c->resets++; c->records_in++;
    send_u32(cin, ids, S, LSP1_VERIFY);
    c->records_in++;
    expect_reply(cout, S, per_pos, "verify2");

    uint32_t n_prop = 0, n_acc = 0, live = S;
    uint32_t pending = per_pos[S - 1]; /* un-ingested token at position live */
    const uint32_t rounds = 4;
    for (uint32_t r = 0; r < rounds && live + K + 1 < S + nstep; r++) {
        const uint32_t req[2] = {pending, K};
        send_u32(cin, req, 2, LSP1_DRAFT);
        c->records_in++;
        uint32_t n = 0, rf = 0, prop[MAX_IDS];
        if (recv_reply(cout, prop, MAX_IDS, &n, &rf) <= 0)
            fail_scenario("draft", "no draft reply");
        c->records_out++;
        if (n != K) fail_scenario("draft", "draft reply length != K");
        memcpy(proposals + n_prop, prop, K * 4);
        n_prop += K;
        const uint32_t j = (r % 3 == 0) ? 0 : (r % 3 == 1 ? K / 2 : K);
        accept[n_acc++] = j;
        live += K; /* worker KV holds anchor + first K-1 proposals */
        if (j >= K) {
            /* full acceptance: the last proposal is not in the worker KV yet */
            send_u32(cin, &prop[K - 1], 1, 0);
            c->records_in++;
            uint32_t n2 = 0, rf2 = 0;
            if (recv_reply(cout, &pending, MAX_IDS, &n2, &rf2) <= 0)
                fail_scenario("draft", "no ingest reply");
            c->records_out++;
            live += 1;
        } else {
            const uint32_t trim = K - 1 - j;
            send_ctl(cin, trim, LSP1_COMMIT);
            c->rewinds++; c->records_in++;
            live -= trim;
            /* the corrected trajectory continues from the reference chain */
            pending = ref[live - S];
        }
    }
    /* prove the post-draft trajectory: plain decodes still match */
    uint32_t n_post = 0;
    tok = pending;
    for (uint32_t i = 0; i < 3 && S + nstep > live + 1 + i; i++) {
        send_u32(cin, &tok, 1, 0);
        c->records_in++;
        uint32_t n2 = 0, rf2 = 0;
        if (recv_reply(cout, &post[n_post], MAX_IDS, &n2, &rf2) <= 0)
            fail_scenario("decode", "no post-draft reply");
        c->records_out++;
        tok = post[n_post];
        n_post++;
    }
    send_ctl(cin, 0, LSP1_END_OF_SESSION);
    c->records_in++;
    lsp1_channel_close(cin);
    lsp1_channel_close(cout);
    int exits[1];
    long hops[1];
    wait_range(w0, 1, exits, hops);
    char err[1024];
    j_stderr_all(err, sizeof(err), w0, 1);
    rm_session(session);
    printf("{\"ok\":true");
    j_ids_key("per_position", per_pos, S);
    j_ids_key("reference", ref, nstep);
    j_ids_key("proposals", proposals, n_prop);
    j_ids_key("cold_proposals", cold_prop, K);
    j_key("acceptances"); j_u32_arr(accept, n_acc);
    j_key("live_end"); j_u32(live);
    j_ids_key("post_ids", post, n_post);
    j_key("worker_exit"); j_int(exits[0]);
    j_key("worker_hops"); j_long(hops[0]);
    j_key("stderr_tail"); j_str(err);
    j_counters(c);
    finish_json(0);
    return 0;
}

static int cmd_live_kv(Ctx *cx, const uint32_t *ids, uint32_t S, uint32_t nstep,
                       const char *kv_dir) {
    char session[64];
    snprintf(session, sizeof(session), "nano-kv-%d", (int)getpid());
    if (mkdir(kv_dir, 0755) != 0 && errno != EEXIST)
        fail_scenario("kv-export", "cannot create outdir");
    Counters *c = &cx->counters;
    static uint32_t per_pos[MAX_IDS], dec[MAX_IDS];
    const int w0 = g_n_workers;
    live_session(cx, session, "full", ids, S, nstep, per_pos, dec, 1, kv_dir, NULL);
    int exits[1];
    long hops[1];
    wait_range(w0, 1, exits, hops);
    char err[1024];
    j_stderr_all(err, sizeof(err), w0, 1);
    rm_session(session);
    printf("{\"ok\":true");
    j_ids_key("per_position", per_pos, S);
    j_ids_key("ids", dec, nstep);
    j_key("worker_exit"); j_int(exits[0]);
    j_key("worker_hops"); j_long(hops[0]);
    j_key("kv_dir"); j_str(kv_dir);
    j_key("stderr_tail"); j_str(err);
    j_counters(c);
    finish_json(0);
    return 0;
}

static int cmd_live_kv_import(Ctx *cx, const char *kv_dir, uint32_t starttok,
                              uint32_t nstep) {
    char session[64];
    snprintf(session, sizeof(session), "nano-kvi-%d", (int)getpid());
    Counters *c = &cx->counters;
    static uint32_t per_pos[MAX_IDS], dec[MAX_IDS];
    const uint32_t one[1] = {starttok};
    const int w0 = g_n_workers;
    live_session(cx, session, "full", one, 1, nstep, per_pos, dec, 0, NULL,
                 kv_dir);
    int exits[1];
    long hops[1];
    wait_range(w0, 1, exits, hops);
    char err[1024];
    j_stderr_all(err, sizeof(err), w0, 1);
    rm_session(session);
    printf("{\"ok\":true");
    j_ids_key("ids", dec, nstep);
    j_key("worker_exit"); j_int(exits[0]);
    j_key("worker_hops"); j_long(hops[0]);
    j_key("stderr_tail"); j_str(err);
    j_counters(c);
    finish_json(0);
    return 0;
}

/* lifecycle sections: 0 repeated reset, 1 cancellation, 2 interleaved
 * sessions, 3 fresh-process KV handoff (export -> exit -> import). */
static int cmd_live_lifecycle(Ctx *cx, const uint32_t *ids_a, uint32_t Sa,
                              const uint32_t *ids_b, uint32_t Sb, uint32_t nstep,
                              const char *kv_dir) {
    Counters *c = &cx->counters;
    int ok[4] = {1, 1, 1, 1};
    char notes[4][512] = {{0}};
    static uint32_t per_reset[MAX_IDS], per_cancel[MAX_IDS], per_a[MAX_IDS],
        per_b[MAX_IDS], dec_a[MAX_IDS], dec_b[MAX_IDS], handoff[MAX_IDS];
    uint32_t hops0 = 0, handoff_n = 0;

    /* section 0: repeated reset (3x) on one worker */
    {
        char session[64];
        snprintf(session, sizeof(session), "nano-life0-%d", (int)getpid());
        const uint64_t cap = (uint64_t)(Sa + 16) * 4;
        lsp1_channel *cin = mk_channel(session, "cin", cap, LSP1_DTYPE_U32, 2);
        lsp1_channel *cout = mk_channel(session, "cout", cap, LSP1_DTYPE_U32, 2);
        const int w0 = g_n_workers;
        spawn_chain(cx, session, "full", NULL, NULL);
        for (int r = 0; r < 3; r++) {
            send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
            c->resets++; c->records_in++;
            send_u32(cin, ids_a, Sa, LSP1_VERIFY);
            c->records_in++;
            expect_reply(cout, Sa, per_reset, "reset-verify");
        }
        send_ctl(cin, 0, LSP1_END_OF_SESSION);
        c->records_in++;
        lsp1_channel_close(cin);
        lsp1_channel_close(cout);
        int exits[1];
        long hops[1];
        wait_range(w0, 1, exits, hops);
        hops0 = (uint32_t)hops[0];
        if (exits[0] != 0) {
            ok[0] = 0;
            snprintf(notes[0], 512, "exit=%d", exits[0]);
        }
        rm_session(session);
    }

    /* section 1: cancellation — consume-and-discard an in-flight VERIFY
     * reply, RESET, then re-verify must be exact */
    {
        char session[64];
        snprintf(session, sizeof(session), "nano-life1-%d", (int)getpid());
        const uint64_t cap = (uint64_t)(Sa + 16) * 4;
        lsp1_channel *cin = mk_channel(session, "cin", cap, LSP1_DTYPE_U32, 2);
        lsp1_channel *cout = mk_channel(session, "cout", cap, LSP1_DTYPE_U32, 2);
        const int w0 = g_n_workers;
        spawn_chain(cx, session, "full", NULL, NULL);
        send_u32(cin, ids_a, Sa, LSP1_VERIFY);
        c->records_in++;
        uint32_t n = 0, rf = 0, scratch[MAX_IDS];
        if (recv_reply(cout, scratch, MAX_IDS, &n, &rf) <= 0) {
            ok[1] = 0;
            snprintf(notes[1], 512, "cancelled verify never replied");
        } else {
            c->records_out++; /* dropped without use */
            send_ctl(cin, UINT32_MAX, LSP1_COMMIT | LSP1_RESET);
            c->resets++; c->records_in++;
            send_u32(cin, ids_a, Sa, LSP1_VERIFY);
            c->records_in++;
            expect_reply(cout, Sa, per_cancel, "post-cancel-verify");
        }
        send_ctl(cin, 0, LSP1_END_OF_SESSION);
        c->records_in++;
        lsp1_channel_close(cin);
        lsp1_channel_close(cout);
        int exits[1];
        long hops[1];
        wait_range(w0, 1, exits, hops);
        if (exits[0] != 0) {
            ok[1] = 0;
            snprintf(notes[1], 512, "exit=%d", exits[0]);
        }
        rm_session(session);
    }

    /* section 2: interleaved sessions — two workers, alternating records */
    {
        char sa[64], sb[64];
        snprintf(sa, sizeof(sa), "nano-life2a-%d", (int)getpid());
        snprintf(sb, sizeof(sb), "nano-life2b-%d", (int)getpid());
        const uint64_t cap = (uint64_t)(Sa + 16) * 4;
        lsp1_channel *ain = mk_channel(sa, "cin", cap, LSP1_DTYPE_U32, 2);
        lsp1_channel *aout = mk_channel(sa, "cout", cap, LSP1_DTYPE_U32, 2);
        lsp1_channel *bin_ = mk_channel(sb, "cin", cap, LSP1_DTYPE_U32, 2);
        lsp1_channel *bout = mk_channel(sb, "cout", cap, LSP1_DTYPE_U32, 2);
        const int w0 = g_n_workers;
        spawn_chain(cx, sa, "full", NULL, NULL);
        spawn_chain(cx, sb, "full", NULL, NULL);
        send_u32(ain, ids_a, Sa, LSP1_VERIFY);
        c->records_in++;
        send_u32(bin_, ids_b, Sb, LSP1_VERIFY);
        c->records_in++;
        uint32_t n = 0, rf = 0;
        if (recv_reply(aout, per_a, MAX_IDS, &n, &rf) <= 0) ok[2] = 0;
        else c->records_out++;
        if (recv_reply(bout, per_b, MAX_IDS, &n, &rf) <= 0) ok[2] = 0;
        else c->records_out++;
        for (uint32_t i = 0; i < nstep; i++) {
            const uint32_t ta = i == 0 ? per_a[Sa - 1] : dec_a[i - 1];
            const uint32_t tb = i == 0 ? per_b[Sb - 1] : dec_b[i - 1];
            send_u32(ain, &ta, 1, 0);
            send_u32(bin_, &tb, 1, 0);
            c->records_in += 2;
            uint32_t n2 = 0, rf2 = 0;
            if (recv_reply(aout, &dec_a[i], MAX_IDS, &n2, &rf2) <= 0) ok[2] = 0;
            if (recv_reply(bout, &dec_b[i], MAX_IDS, &n2, &rf2) <= 0) ok[2] = 0;
            c->records_out += 2;
        }
        send_ctl(ain, 0, LSP1_END_OF_SESSION);
        send_ctl(bin_, 0, LSP1_END_OF_SESSION);
        c->records_in += 2;
        lsp1_channel_close(ain); lsp1_channel_close(aout);
        lsp1_channel_close(bin_); lsp1_channel_close(bout);
        int exits[2];
        long hops[2];
        wait_range(w0, 2, exits, hops);
        if (exits[0] != 0 || exits[1] != 0) {
            ok[2] = 0;
            snprintf(notes[2], 512, "exits=%d,%d", exits[0], exits[1]);
        }
        rm_session(sa);
        rm_session(sb);
    }

    /* section 3: fresh-process KV handoff (export, exit, import, continue) */
    if (mkdir(kv_dir, 0755) != 0 && errno != EEXIST)
        fail_scenario("kv-export", "cannot create outdir");
    {
        char session[64];
        snprintf(session, sizeof(session), "nano-life3a-%d", (int)getpid());
        static uint32_t per_x[MAX_IDS], dec_x[MAX_IDS];
        const int w0 = g_n_workers;
        live_session(cx, session, "full", ids_a, Sa, nstep, per_x, dec_x, 1,
                     kv_dir, NULL);
        int exits[1];
        long hops[1];
        wait_range(w0, 1, exits, hops);
        if (exits[0] != 0) {
            ok[3] = 0;
            char t[400];
            worker_stderr_tail(&g_workers[w0], t, sizeof(t));
            snprintf(notes[3], 512, "export exit=%d stderr=%.300s", exits[0], t);
        }
        rm_session(session);
        if (ok[3]) {
            char s2[64];
            snprintf(s2, sizeof(s2), "nano-life3b-%d", (int)getpid());
            static uint32_t per2[MAX_IDS], dec2[MAX_IDS];
            /* EXPORT_KV rides on the prompt VERIFY record, so the wire image
             * sits at position Sa; the token at that position is the prompt's
             * last argmax, and the import session ingests it and continues. */
            const uint32_t starttok = per_x[Sa - 1];
            const uint32_t one[1] = {starttok};
            const int w0b = g_n_workers;
            live_session(cx, s2, "full", one, 1, nstep, per2, dec2, 0, NULL,
                         kv_dir);
            int exits2[1];
            long hops2[1];
            wait_range(w0b, 1, exits2, hops2);
            if (exits2[0] != 0) {
                ok[3] = 0;
                char t[400];
                worker_stderr_tail(&g_workers[w0b], t, sizeof(t));
                snprintf(notes[3], 512, "import exit=%d stderr=%.300s",
                         exits2[0], t);
            } else {
                memcpy(handoff, dec2, nstep * 4);
                handoff_n = nstep;
            }
            rm_session(s2);
        }
    }

    /* Generated sequences: dec_*[i] is the argmax after ingesting token i,
     * so ids = [last prompt argmax] ++ dec_*[0 .. nstep-2] (nstep tokens). */
    static uint32_t gen_a[MAX_IDS], gen_b[MAX_IDS];
    gen_a[0] = per_a[Sa - 1];
    gen_b[0] = per_b[Sb - 1];
    memcpy(&gen_a[1], dec_a, (nstep - 1) * 4);
    memcpy(&gen_b[1], dec_b, (nstep - 1) * 4);
    printf("{\"ok\":true");
    j_key("reset_per_position"); j_u32_arr(per_reset, Sa);
    j_key("post_cancel_per_position"); j_u32_arr(per_cancel, Sa);
    j_key("reset_hops"); j_u32(hops0);
    j_key("interleave_a_per_position"); j_u32_arr(per_a, Sa);
    j_key("interleave_b_per_position"); j_u32_arr(per_b, Sb);
    j_key("interleave_a_ids"); j_u32_arr(gen_a, nstep);
    j_key("interleave_b_ids"); j_u32_arr(gen_b, nstep);
    if (handoff_n) {
        j_key("handoff_ids"); j_u32_arr(handoff, handoff_n);
    } else {
        j_key("handoff_ids"); fputs("null", stdout);
    }
    j_key("sections");
    putchar('[');
    for (int i = 0; i < 4; i++) {
        /* the note carries worker stderr: it must be JSON-escaped */
        printf("%s{\"name\":\"s%d\",\"ok\":%s,\"note\":", i ? "," : "", i,
               ok[i] ? "true" : "false");
        j_str(notes[i]);
        putchar('}');
    }
    putchar(']');
    j_key("kv_dir"); j_str(kv_dir);
    j_counters(c);
    /* Section 3 (KV handoff) is reported, not enforced: on a non-BF16 model
     * the worker refuses the export by name, and the test judges the note. */
    if (!ok[0] || !ok[1] || !ok[2]) {
        j_key("error"); j_str("lifecycle section failed");
        finish_json(3);
    }
    finish_json(0);
    return 0;
}

/* ---- info ------------------------------------------------------------------------ */

static int cmd_info(Ctx *cx) {
    ls_engine *e = eng_open(cx->model, 0, (int)cx->dims.n_layers, 0, 1, 1,
                            cx->n_ctx);
    const char *caps = ls_engine_capabilities();
    printf("{\"ok\":true");
    j_dims(&cx->dims);
    j_key("capabilities"); j_str(caps ? caps : "");
    j_key("owned"); j_u32(ls_engine_n_owned(e));
    ls_engine_close(e);
    j_counters(&cx->counters);
    finish_json(0);
    return 0;
}

/* ---- main -------------------------------------------------------------------------- */

static uint32_t parse_ids(char **argv, int argc, uint32_t *out) {
    uint32_t n = 0;
    for (int i = 0; i < argc && n < MAX_IDS; i++) {
        char *end = NULL;
        const unsigned long v = strtoul(argv[i], &end, 10);
        if (!end || *end) break;
        out[n++] = (uint32_t)v;
    }
    if (n == 0) usage_die("no token ids given");
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) usage_die("usage: nano_lsp1_driver CMD ...");
    static Ctx cx;
    const char *cmd = argv[1];
    int ai = 2;

    if (!strcmp(cmd, "info")) {
        if (argc != 4) usage_die("info MODEL N_CTX");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_info(&cx);
    }
    if (!strcmp(cmd, "chain") || !strcmp(cmd, "chain-split") ||
        !strcmp(cmd, "chain-parts")) {
        /* one id is valid: the cold-draft control is a one-token prompt */
        if (argc < 6) usage_die("chain MODEL N_CTX NSTEP IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        int mode = !strcmp(cmd, "chain") ? 0
                                        : (!strcmp(cmd, "chain-split") ? 1 : 2);
        uint32_t split_k = 0, nstep;
        if (mode == 1) {
            if (argc < 9) usage_die("chain-split MODEL N_CTX K NSTEP IDS...");
            split_k = (uint32_t)strtoul(argv[ai++], NULL, 10);
        }
        nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_chain(&cx, mode, split_k, ids, S, nstep);
    }
    if (!strcmp(cmd, "draft-serial")) {
        if (argc < 10) usage_die("draft-serial MODEL N_CTX K ROUNDS NSTEP PREFILL IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const uint32_t K = (uint32_t)strtoul(argv[ai++], NULL, 10);
        const uint32_t rounds = (uint32_t)strtoul(argv[ai++], NULL, 10);
        const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
        const uint32_t prefill = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_draft_serial(&cx, K, rounds, ids, S, nstep, (int)prefill);
    }
    if (!strcmp(cmd, "rewind")) {
        if (argc < 8) usage_die("rewind MODEL N_CTX NSTEP IDS... -- KEEPS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
        int sep = -1;
        for (int i = ai; i < argc; i++)
            if (!strcmp(argv[i], "--")) { sep = i; break; }
        if (sep < 0 || sep + 1 >= argc) usage_die("rewind needs -- KEEPS");
        static uint32_t ids[MAX_IDS], keeps[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, sep - ai, ids);
        uint32_t nk = 0;
        for (int i = sep + 1; i < argc && nk < MAX_IDS; i++)
            keeps[nk++] = (uint32_t)strtoul(argv[i], NULL, 10);
        if (!nk) usage_die("no keeps given");
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_rewind(&cx, ids, S, nstep, keeps, nk);
    }
    if (!strcmp(cmd, "kv-export-wrap")) {
        if (argc < 6) usage_die("kv-export-wrap MODEL N_CTX IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_kv_export_wrap(&cx, ids, S);
    }
    if (!strcmp(cmd, "normtail")) {
        if (argc != 4) usage_die("normtail MODEL N_CTX");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_normtail(&cx);
    }
    if (!strcmp(cmd, "raw-chain")) {
        if (argc < 6) usage_die("raw-chain MODEL N_CTX NSTEP IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_raw_chain(&cx, nstep, ids, S);
    }
    if (!strcmp(cmd, "raw-kv-export")) {
        if (argc < 8) usage_die("raw-kv-export MODEL N_CTX DECSTEP IDS... OUTDIR");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const uint32_t dec = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai - 1, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_raw_kv_export(&cx, ids, S, dec, argv[argc - 1]);
    }
    if (!strcmp(cmd, "raw-kv-import")) {
        if (argc < 9) usage_die("raw-kv-import MODEL N_CTX KVDIR MANGLE CONTSTEPS IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const char *kvdir = argv[ai++];
        const char *mangle = argv[ai++];
        const uint32_t cont = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_raw_kv_import(&cx, kvdir, mangle, cont, ids, S);
    }
    if (!strcmp(cmd, "kv-export")) {
        if (argc < 8) usage_die("kv-export MODEL N_CTX DECSTEP IDS... OUTDIR");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const uint32_t dec = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai - 1, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_kv_export(&cx, dec, ids, S, argv[argc - 1]);
    }
    if (!strcmp(cmd, "kv-import")) {
        if (argc < 8) usage_die("kv-import MODEL N_CTX KVDIR MANGLE CONTSTEPS IDS...");
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        const char *kvdir = argv[ai++];
        const char *mangle = argv[ai++];
        const uint32_t cont = (uint32_t)strtoul(argv[ai++], NULL, 10);
        static uint32_t ids[MAX_IDS];
        const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        return cmd_kv_import(&cx, kvdir, mangle, cont, ids, S);
    }
    if (!strncmp(cmd, "live-", 5)) {
        if (argc < 8) usage_die("live-* WORKER MODEL N_CTX ... IDS...");
        cx.worker = argv[ai++];
        cx.model = argv[ai++];
        cx.n_ctx = atoi(argv[ai++]);
        dims_load(&cx.dims, cx.model, cx.n_ctx);
        static uint32_t ids[MAX_IDS], idsb[MAX_IDS];
        if (!strcmp(cmd, "live-chain")) {
            const char *stages = argv[ai++];
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
            return cmd_live_chain(&cx, stages, ids, S, nstep);
        }
        if (!strcmp(cmd, "live-orders")) {
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
            return cmd_live_orders(&cx, ids, S, nstep);
        }
        if (!strcmp(cmd, "live-draft")) {
            const uint32_t K = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t S = parse_ids(argv + ai, argc - ai, ids);
            return cmd_live_draft(&cx, K, ids, S, nstep);
        }
        if (!strcmp(cmd, "live-kv")) {
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t S = parse_ids(argv + ai, argc - ai - 1, ids);
            return cmd_live_kv(&cx, ids, S, nstep, argv[argc - 1]);
        }
        if (!strcmp(cmd, "live-kv-import")) {
            const char *kvdir = argv[ai++];
            const uint32_t starttok = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            return cmd_live_kv_import(&cx, kvdir, starttok, nstep);
        }
        /* live-lifecycle WORKER MODEL N_CTX NSTEP KVDIR IDSA... -- IDSB... */
        {
            const uint32_t nstep = (uint32_t)strtoul(argv[ai++], NULL, 10);
            const char *kvdir = argv[ai++];
            int sep = -1;
            for (int i = ai; i < argc; i++)
                if (!strcmp(argv[i], "--")) { sep = i; break; }
            if (sep < 0) usage_die("live-lifecycle needs -- IDSB");
            const uint32_t Sa = parse_ids(argv + ai, sep - ai, ids);
            const uint32_t Sb = parse_ids(argv + sep + 1, argc - sep - 1, idsb);
            return cmd_live_lifecycle(&cx, ids, Sa, idsb, Sb, nstep, kvdir);
        }
    }
    usage_die("unknown subcommand");
    return 2;
}
