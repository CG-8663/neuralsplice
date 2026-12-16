/* ls_engine_plasm.c — LSP1 backend that drives a ROCm/plasm engine over
 * its OpenAI-compatible HTTP endpoint (managed-decode adapter).
 *
 * Two attach modes:
 *   - model_path "http://host:port" (or https): attach to a running
 *     plasma server. /v1/completions is the only surface used.
 *   - LS_PLASM_SPAWN="cmd args...": fork+exec that command, then poll
 *     /health on the model_path URL until the server answers (startup
 *     budget LS_PLASM_SPAWN_WAIT_MS, default 120000). Adapter owns the
 *     child; ls_engine_close kills it. This is the managed-decode leg:
 *     the worker spawns, health-gates, and kills the engine process.
 *
 * What a plasm server can serve through OpenAI completions maps to:
 *   parts=7 (lm_head/--last): prompt token ids -> temperature-0 greedy
 *     next token = argmax. SEND_LOGITS is a named refusal: OpenAI
 *     logprobs are top-N, never full-V, and VERIFY's wire needs the
 *     whole vector (its absence is per-contract named, not a guess).
 *   parts=0..5 (hidden-state stages), embed, norm: named refusal -
 *     plasm exposes no residual-stream or tensor I/O over HTTP.
 *   draft hook: max_tokens=k completions, the server's own sampler.
 *   KV export/import: absent (no remote KV surface).
 *
 * Sockets are blocking with a connect/read deadline; timeouts and HTTP
 * errors surface through ls_engine_last_error with the status line.
 */

#define _POSIX_C_SOURCE 200809L

#include "ls_engine.h"
#include "lsp1.h"

#include <errno.h>
#include <netdb.h>
#include <stdarg.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

struct ls_engine {
  int last_err;          /* sticky: see ls_engine_last_error */
  char err[384];
  char host[256];
  int port;
  pid_t child;           /* >0 when LS_PLASM_SPAWN gave us a child */
  uint32_t n_embd;       /* from LS_PLASM_N_EMBD (0 = unknown) */
  uint32_t n_vocab;      /* from LS_PLASM_N_VOCAB (0 = unknown) */
  int parts;
  int first, last;
};

static void set_err(ls_engine *e, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(e->err, sizeof(e->err), fmt, ap);
  va_end(ap);
  e->last_err = -1;
}

/* ---------- tiny blocking HTTP client ---------- */

static int tcp_connect(ls_engine *e, int timeout_ms) {
  char port_s[16];
  snprintf(port_s, sizeof(port_s), "%d", e->port);
  struct addrinfo hints = {0}, *res = NULL;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  int rc = getaddrinfo(e->host, port_s, &hints, &res);
  if (rc != 0) {
    set_err(e, "plasm: getaddrinfo(%s): %s", e->host, gai_strerror(rc));
    return -1;
  }
  int fd = -1;
  for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
    fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0)
      continue;
    struct timeval tv = {
        .tv_sec = timeout_ms / 1000,
        .tv_usec = (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0)
      break;
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0)
    set_err(e, "plasm: connect %s:%d: %s", e->host, e->port,
            strerror(errno));
  return fd;
}

/* POST body to path; returns malloc'd body on HTTP 200 (NUL-terminated,
 * caller frees) or NULL with e->err set. Reads to EOF or Content-Length. */
static char *http_post(ls_engine *e, const char *path, const char *body,
                       size_t body_len, int timeout_ms) {
  int fd = tcp_connect(e, timeout_ms);
  if (fd < 0)
    return NULL;
  char head[1024];
  int hn = snprintf(head, sizeof(head),
      "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      path, e->host, e->port, body_len);
  if (hn < 0 || hn >= (int)sizeof(head)) {
    close(fd);
    set_err(e, "plasm: request head overflow");
    return NULL;
  }
  if (write(fd, head, hn) != hn || write(fd, body, body_len) != (ssize_t)body_len) {
    close(fd);
    set_err(e, "plasm: request write: %s", strerror(errno));
    return NULL;
  }
  size_t cap = 1u << 20, len = 0;
  char *buf = malloc(cap + 1);
  if (!buf) {
    close(fd);
    set_err(e, "plasm: oom");
    return NULL;
  }
  ssize_t n;
  while ((n = read(fd, buf + len, cap - len)) > 0) {
    len += (size_t)n;
    if (len == cap) {
      cap *= 2;
      char *nb = realloc(buf, cap + 1);
      if (!nb) {
        free(buf);
        close(fd);
        set_err(e, "plasm: response too large");
        return NULL;
      }
      buf = nb;
    }
  }
  close(fd);
  buf[len] = 0;
  int status = 0;
  if (sscanf(buf, "HTTP/%*d.%*d %d", &status) != 1) {
    free(buf);
    set_err(e, "plasm: bad HTTP status line");
    return NULL;
  }
  char *sep = strstr(buf, "\r\n\r\n");
  if (status != 200 || !sep) {
    char preview[160];
    snprintf(preview, sizeof(preview), "%s", sep ? sep + 4 : buf);
    free(buf);
    set_err(e, "plasm: HTTP %d: %.120s", status, preview);
    return NULL;
  }
  char *body_out = strdup(sep + 4);
  free(buf);
  return body_out;
}

static char *http_get(ls_engine *e, const char *path, int timeout_ms) {
  int fd = tcp_connect(e, timeout_ms);
  if (fd < 0)
    return NULL;
  char req[512];
  int n = snprintf(req, sizeof(req),
      "GET %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n\r\n",
      path, e->host, e->port);
  if (write(fd, req, n) != n) {
    close(fd);
    set_err(e, "plasm: request write: %s", strerror(errno));
    return NULL;
  }
  size_t cap = 64u << 10, len = 0;
  char *buf = malloc(cap + 1);
  if (!buf) {
    close(fd);
    set_err(e, "plasm: oom");
    return NULL;
  }
  ssize_t r;
  while ((r = read(fd, buf + len, cap - len)) > 0)
    len += (size_t)r;
  close(fd);
  buf[len] = 0;
  int status = 0;
  sscanf(buf, "HTTP/%*d.%*d %d", &status);
  char *sep = strstr(buf, "\r\n\r\n");
  if (status != 200 || !sep) {
    free(buf);
    set_err(e, "plasm: HTTP %d on GET %s", status, path);
    return NULL;
  }
  char *body_out = strdup(sep + 4);
  free(buf);
  return body_out;
}

/* ---------- minimal JSON field pickers (flat fields only) ---------- */

/* First "key": <num> in buf, or def. */
static long json_num(const char *buf, const char *key, long def) {
  char pat[64];
  snprintf(pat, sizeof(pat), "\"%s\"", key);
  const char *p = strstr(buf, pat);
  if (!p)
    return def;
  p = strchr(p + strlen(pat), ':');
  if (!p)
    return def;
  return strtol(p + 1, NULL, 10);
}

/* First element of "key":[n,...]. */
static long json_arr_first(const char *buf, const char *key, long def) {
  char pat[64];
  snprintf(pat, sizeof(pat), "\"%s\"", key);
  const char *p = strstr(buf, pat);
  if (!p)
    return def;
  p = strchr(p + strlen(pat), '[');
  if (!p)
    return def;
  return strtol(p + 1, NULL, 10);
}

/* ---------- engine contract ---------- */

static int env_i(const char *name, int def) {
  const char *v = getenv(name);
  return v && *v ? atoi(v) : def;
}

ls_engine *ls_engine_open(const char *model_path, int lo, int hi, int parts,
                          bool first, bool last, int n_ctx, const char **err) {
  (void)lo; (void)hi; (void)n_ctx;
  static const char *kErr;
  kErr = NULL;
  if (!model_path || strncmp(model_path, "http", 4) != 0) {
    kErr = "plasm: model_path must be the server base URL "
           "(http://host:port); LS_PLASM_SPAWN spawns the child";
    if (err) *err = kErr;
    return NULL;
  }
  if (!last || parts != 7) {
    kErr = "plasm: adapter serves only the lm_head stage (parts=7, "
           "--last); plasm exposes no residual-stream I/O over HTTP";
    if (err) *err = kErr;
    return NULL;
  }
  ls_engine *e = calloc(1, sizeof(*e));
  if (!e) {
    kErr = "plasm: oom";
    if (err) *err = kErr;
    return NULL;
  }
  e->parts = parts;
  e->first = first;
  e->last = last;
  /* Parse http://host[:port][/path] — path is ignored (endpoint fixed). */
  const char *h = model_path + (strncmp(model_path, "https", 5) == 0 ? 8 : 7);
  const char *slash = strchr(h, '/');
  const char *colon = slash ? memchr(h, ':', slash - h)
                            : strchr(h, ':');
  size_t hlen = colon ? (size_t)(colon - h)
                      : slash ? (size_t)(slash - h) : strlen(h);
  if (hlen == 0 || hlen >= sizeof(e->host)) {
    free(e);
    kErr = "plasm: bad host in model_path";
    if (err) *err = kErr;
    return NULL;
  }
  memcpy(e->host, h, hlen);
  e->host[hlen] = 0;
  e->port = colon ? atoi(colon + 1)
                  : (strncmp(model_path, "https", 5) == 0 ? 443 : 80);
  e->n_embd = (uint32_t)env_i("LS_PLASM_N_EMBD", 0);
  e->n_vocab = (uint32_t)env_i("LS_PLASM_N_VOCAB", 0);

  const char *spawn = getenv("LS_PLASM_SPAWN");
  if (spawn && *spawn) {
    pid_t pid = fork();
    if (pid == 0) {
      execl("/bin/sh", "sh", "-c", spawn, (char *)NULL);
      _exit(127);
    }
    if (pid < 0) {
      free(e);
      kErr = "plasm: fork failed";
      if (err) *err = kErr;
      return NULL;
    }
    e->child = pid;
    int wait_ms = env_i("LS_PLASM_SPAWN_WAIT_MS", 120000);
    struct timespec ts = {0, 20 * 1000 * 1000};
    int ready = 0;
    for (int t = 0; t < wait_ms / 20; ++t) {
      if (e->n_vocab == 0 || e->n_embd == 0) {
        /* /props or /config may carry dims; optional. */
      }
      char *b = http_get(e, "/health", 2000);
      if (b) {
        free(b);
        ready = 1;
        break;
      }
      e->last_err = 0; /* keep polling past early connect failures */
      nanosleep(&ts, NULL);
      int st;
      if (waitpid(pid, &st, WNOHANG) == pid) {
        set_err(e, "plasm: spawned server exited status=%d", st);
        if (err) *err = e->err;
        free(e);
        return NULL;
      }
    }
    if (!ready) {
      set_err(e, "plasm: spawn health wait timed out (%d ms)", wait_ms);
      if (err) *err = e->err;
      kill(pid, SIGTERM);
      free(e);
      return NULL;
    }
  }
  if (!e->n_vocab) {
    /* Best effort: /v1/models carries nothing; try /props dims fields. */
    char *b = http_get(e, "/props", 5000);
    if (b) {
      e->n_vocab = (uint32_t)json_num(b, "n_vocab", 0);
      e->n_embd = (uint32_t)json_num(b, "n_embd", e->n_embd);
      free(b);
    } else {
      e->last_err = 0; /* /props is optional; do not poison last_error */
    }
  }
  if (!e->n_vocab) {
    free(e);
    kErr = "plasm: vocab size unknown (set LS_PLASM_N_VOCAB or expose "
           "/props n_vocab) - channel caps need it";
    if (err) *err = kErr;
    return NULL;
  }
  if (err) *err = NULL;
  return e;
}

uint32_t ls_engine_n_embd(const ls_engine *e) { return e->n_embd; }
uint32_t ls_engine_n_vocab(const ls_engine *e) { return e->n_vocab; }
uint32_t ls_engine_n_owned(const ls_engine *e) { (void)e; return 1; }

int ls_engine_forward(ls_engine *e, int cursor, const void *in,
                      uint32_t n_rows, uint32_t flags, void *out,
                      float *logits_out) {
  (void)cursor;
  if (!e->last || e->parts != 7) {
    set_err(e, "plasm: only the lm_head stage is servable");
    return -1;
  }
  if (flags & LSP1_SEND_LOGITS) {
    set_err(e, "plasm: SEND_LOGITS refused - OpenAI logprobs are top-N, "
               "never the full-V vector VERIFY needs");
    return -1;
  }
  if (n_rows == 0) {
    set_err(e, "plasm: empty forward");
    return -1;
  }
  const uint32_t *ids = (const uint32_t *)in;
  /* Prompt array: token ids JSON. max_tokens=1, temperature=0 => the
   * server's own argmax, which is our argmax token contract. */
  size_t cap = 256 + (size_t)n_rows * 12;
  char *body = malloc(cap);
  if (!body) {
    set_err(e, "plasm: oom");
    return -1;
  }
  int n = snprintf(body, cap,
      "{\"prompt\":[");
  for (uint32_t i = 0; i < n_rows; ++i)
    n += snprintf(body + n, cap - n, "%s%u", i ? "," : "", ids[i]);
  n += snprintf(body + n, cap - n,
      "],\"max_tokens\":1,\"temperature\":0.0,\"stream\":false}");
  char *resp = http_post(e, "/v1/completions", body, (size_t)n, 30000);
  free(body);
  if (!resp)
    return -1;
  /* OpenAI completion: choices[0].text is detokenized text (not an id);
   * token ids ride in "logprobs.tokens" only on some servers. The id-
   * safe path is echo= false + logprobs=0 ... but plasm returns ids in
   * "token_ids" when asked. Read it defensively: prefer "token_ids",
   * then "tokens" last resort = text is unusable. */
  long tok = json_arr_first(resp, "token_ids", -1);
  free(resp);
  if (tok < 0) {
    set_err(e, "plasm: response carries no token_ids - cannot answer "
               "argmax without a token id (text round-trip would drift)");
    return -1;
  }
  ((uint32_t *)out)[0] = (uint32_t)tok;
  if (logits_out)
    logits_out[0] = 0.0f;
  return 0;
}

int ls_engine_draft(ls_engine *e, uint32_t anchor, uint32_t k, uint32_t *out) {
  /* Server-side sampler draft: feed anchor, take k sampled tokens. */
  char body[512];
  int n = snprintf(body, sizeof(body),
      "{\"prompt\":[%u],\"max_tokens\":%u,\"temperature\":0.0,"
      "\"stream\":false}", anchor, k);
  char *resp = http_post(e, "/v1/completions", body, (size_t)n, 30000);
  if (!resp)
    return -1;
  /* Accept either an id array or a single id; fill and pad with last. */
  long first = json_arr_first(resp, "token_ids", -1);
  if (first < 0) {
    free(resp);
    set_err(e, "plasm: draft response has no token_ids");
    return -1;
  }
  /* Walk the token_ids array for up to k entries. */
  const char *p = strstr(resp, "\"token_ids\"");
  const char *arr = p ? strchr(p + 11, '[') : NULL;
  uint32_t got = 0;
  int malformed = 0;
  if (arr) {
    char *q = (char *)(arr + 1);
    while (*q && *q != ']' && got < k) {
      char *end = q;
      long v = strtol(q, &end, 10);
      /* No digits consumed: a non-numeric element ("x", null, {...}).
       * strtol leaves end == q, so the walk would never advance and spin
       * forever. Stop and refuse the array instead of padding from it. */
      if (end == q) {
        malformed = 1;
        break;
      }
      q = end;
      if (v > 0 || *q == '0') {
        out[got++] = (uint32_t)v;
      }
      while (*q == ' ' || *q == ',')
        ++q;
    }
  }
  free(resp);
  if (malformed) {
    set_err(e, "plasm: draft token_ids is malformed (non-numeric element)");
    return -1;
  }
  if (got == 0) {
    set_err(e, "plasm: draft produced zero token ids");
    return -1;
  }
  for (uint32_t i = got; i < k; ++i)
    out[i] = out[got - 1];
  return 0;
}

const char *ls_engine_last_error(const ls_engine *e) {
  return e->last_err ? e->err : NULL;
}

void ls_engine_close(ls_engine *e) {
  if (!e)
    return;
  if (e->child > 0) {
    kill(e->child, SIGTERM);
    int st;
    for (int i = 0; i < 50; ++i) {
      if (waitpid(e->child, &st, WNOHANG) == e->child)
        break;
      struct timespec ts = {0, 20 * 1000 * 1000};
      nanosleep(&ts, NULL);
    }
    kill(e->child, SIGKILL);
    waitpid(e->child, &st, 0);
  }
  free(e);
}

const char *ls_engine_capabilities(void) {
  return "engine=plasm-http\n"
         "cap=lm_head supported\n"
         "cap=draft supported\n"
         "cap=embed absent\n"
         "cap=attn absent\n"
         "cap=mlp absent\n"
         "cap=norm_tail absent\n"
         "cap=kv_export absent\n"
         "cap=kv_import absent\n"
         "cap=verify absent\n"
         "cap=send_logits absent\n"
         "cap=hop absent\n"
         "note=managed-decode via OpenAI completions endpoint only";
}
