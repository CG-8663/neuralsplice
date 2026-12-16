/* plasm_driver.c — engine-level ls_engine_plasm probe (no mailbox).
 *
 *   cc -O2 -std=c99 -Wall -Wextra -I layer-splice/native \
 *       -o plasm_driver tests/plasm_driver.c backends/ls_plasm.c
 *
 * Subcommands (each prints ONE JSON line, exit 0 on success):
 *   open <url>                      open + dims + capabilities
 *   forward <url> <id,id,...>       argmax forward -> {"token":N}
 *   draft <url> <anchor> <k>        draft ids
 *   logits <url> <id,...>           must refuse SEND_LOGITS by name
 *   badparts <url>                  open with parts=0 must refuse
 *   spawn <url>                     LS_PLASM_SPAWN env drives child mgmt;
 *                                   close() must reap it (no zombie)
 */
#define _POSIX_C_SOURCE 200809L
#include "ls_engine.h"
#include "lsp1.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int parse_ids(const char *s, uint32_t *ids, int cap) {
  int n = 0;
  while (*s && n < cap) {
    ids[n++] = (uint32_t)strtoul(s, (char **)&s, 10);
    while (*s == ',' || *s == ' ')
      ++s;
  }
  return n;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: plasm_driver <cmd> <url> [args]\n");
    return 2;
  }
  const char *cmd = argv[1], *url = argv[2];
  int parts = strcmp(cmd, "badparts") == 0 ? 0 : 7;
  const char *err = NULL;
  ls_engine *e = ls_engine_open(url, 0, 0, parts, 1, parts == 7, 128, &err);
  if (!e) {
    printf("{\"ok\":false,\"error\":\"%s\"}\n", err ? err : "open");
    return 3;
  }
  if (strcmp(cmd, "open") == 0 || strcmp(cmd, "spawn") == 0) {
    printf("{\"ok\":true,\"n_embd\":%u,\"n_vocab\":%u,\"n_owned\":%u,"
           "\"capabilities\":\"%s\"}\n",
           ls_engine_n_embd(e), ls_engine_n_vocab(e), ls_engine_n_owned(e),
           "see-file");
    if (strcmp(cmd, "spawn") == 0) {
      /* Let the spawned child exec and publish its pidfile before close
       * reaps it - otherwise the test observes a kill-before-exec race. */
      struct timespec ts = {0, 400 * 1000 * 1000};
      nanosleep(&ts, NULL);
    }
    ls_engine_close(e);
    return 0;
  }
  if (strcmp(cmd, "badparts") == 0) {
    printf("{\"ok\":false,\"error\":\"open should have refused\"}\n");
    ls_engine_close(e);
    return 3;
  }
  uint32_t ids[64];
  int n = argc > 3 ? parse_ids(argv[3], ids, 64) : 1;
  if (strcmp(cmd, "draft") == 0) {
    uint32_t out[64];
    int rc = ls_engine_draft(e, ids[0], n > 1 ? ids[1] : 4, out);
    if (rc != 0) {
      printf("{\"ok\":false,\"error\":\"%s\"}\n", ls_engine_last_error(e));
      ls_engine_close(e);
      return 3;
    }
    uint32_t k = n > 1 ? ids[1] : 4;
    printf("{\"ok\":true,\"ids\":[%u", out[0]);
    for (uint32_t i = 1; i < k; ++i)
      printf(",%u", out[i]);
    printf("]}\n");
    ls_engine_close(e);
    return 0;
  }
  uint32_t flags = strcmp(cmd, "logits") == 0 ? LSP1_SEND_LOGITS : 0;
  uint32_t out = 0;
  float logits[16];
  int rc = ls_engine_forward(e, -1, ids, (uint32_t)n, flags, &out, logits);
  if (rc != 0) {
    printf("{\"ok\":false,\"error\":\"%s\"}\n", ls_engine_last_error(e));
    ls_engine_close(e);
    return 3;
  }
  printf("{\"ok\":true,\"token\":%u}\n", out);
  ls_engine_close(e);
  return 0;
}
