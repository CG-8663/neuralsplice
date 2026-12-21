/* oecp_shm_cli.c — C99 CLI sibling of splice-core's oecp-shm-tool.
 *
 * Same command surface and one-JSON-object-per-invocation contract so the
 * three-language parity test (oecp/c test_oecp + Zig + Python) can drive the
 * C99 transport directly:
 *   create  <path> <data_capacity> [max_slots]
 *   publish <path> <owner_id> <slot_id> <hex_payload> [prefix_hash_lo layer_index token_count]
 *   read    <path> <slot_id>
 *   header  <path>
 *   lease   <path> <acquire|release> <owner_id>
 *   reset   <path> <owner_id>
 * Errors print {"ok":false,"error":"<status>"} on stdout and exit 1.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "oecp_shm.h"

static const char *status_name(oecp_status_t st) {
    switch (st) {
    case OECP_OK:                   return "Ok";
    case OECP_ERR_UNSUPPORTED:      return "Unsupported";
    case OECP_ERR_INVALID_ARG:      return "InvalidArg";
    case OECP_ERR_VOCAB_MISMATCH:   return "VocabMismatch";
    case OECP_ERR_EXACTNESS_LIMIT:  return "ExactnessLimit";
    case OECP_ERR_ROLLBACK_RANGE:   return "RollbackRange";
    case OECP_ERR_STATE_FORMAT:     return "StateFormat";
    case OECP_ERR_INTEGRITY:        return "Integrity";
    case OECP_ERR_CARRIER_MISMATCH: return "CarrierMismatch";
    case OECP_ERR_CAPACITY:         return "Capacity";
    case OECP_ERR_BUSY:             return "Busy";
    case OECP_ERR_INTERNAL:         return "Internal";
    default:                        return "Unknown";
    }
}

static int fail_status(oecp_status_t st) {
    printf("{\"ok\":false,\"error\":\"%s\",\"status\":%d}\n", status_name(st), (int)st);
    return 1;
}

static int hex_decode(const char *text, uint8_t *out, size_t out_cap, size_t *out_len) {
    size_t n = strlen(text);
    size_t i;
    if (n % 2u != 0u || n / 2u > out_cap) {
        return -1;
    }
    for (i = 0u; i < n; i += 2u) {
        unsigned int byte;
        if (sscanf(text + i, "%2x", &byte) != 1) {
            return -1;
        }
        out[i / 2u] = (uint8_t)byte;
    }
    *out_len = n / 2u;
    return 0;
}

static void hex_encode(const uint8_t *data, size_t len, char *out) {
    static const char charset[] = "0123456789abcdef";
    size_t i;
    for (i = 0u; i < len; i++) {
        out[i * 2u]     = charset[data[i] >> 4];
        out[i * 2u + 1] = charset[data[i] & 15u];
    }
    out[len * 2u] = '\0';
}

static uint64_t arg_u64(const char *s) {
    return strtoull(s, NULL, 0);
}

int main(int argc, char **argv) {
    oecp_cxl_region_t *r = NULL;
    oecp_status_t st;

    if (argc < 3) {
        fprintf(stderr,
                "usage: oecp-shm-cli <create|publish|read|header|lease|reset> <shm_path> ...\n");
        return 2;
    }

    if (strcmp(argv[1], "create") == 0) {
        oecp_cxl_header_info_t h;
        uint64_t cap;
        uint32_t slots = OECP_CXL_DEFAULT_SLOTS;
        if (argc < 4) return 2;
        cap = arg_u64(argv[3]);
        if (argc >= 5) slots = (uint32_t)arg_u64(argv[4]);
        st = oecp_cxl_shm_create(argv[2], cap, slots, true, &r);
        if (st != OECP_OK) return fail_status(st);
        st = oecp_cxl_shm_header(r, &h);
        if (st == OECP_OK) {
            printf("{\"ok\":true,\"cmd\":\"create\",\"region_size\":%llu,\"data_offset\":%llu,"
                   "\"data_capacity\":%llu,\"max_slots\":%u}\n",
                   (unsigned long long)h.region_size,
                   (unsigned long long)h.data_offset,
                   (unsigned long long)h.data_capacity,
                   (unsigned)h.max_slots);
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    if (strcmp(argv[1], "publish") == 0) {
        static uint8_t payload[1 << 21];
        size_t plen = 0u;
        oecp_cxl_slot_info_t s;
        uint64_t owner, slot_id, ph = 0u;
        uint32_t layer = 0u, toks = 0u;
        if (argc < 6) return 2;
        owner   = arg_u64(argv[3]);
        slot_id = arg_u64(argv[4]);
        if (hex_decode(argv[5], payload, sizeof(payload), &plen) != 0) {
            fprintf(stderr, "oecp-shm-cli: bad hex payload\n");
            return 2;
        }
        if (argc >= 7) ph    = arg_u64(argv[6]);
        if (argc >= 8) layer = (uint32_t)arg_u64(argv[7]);
        if (argc >= 9) toks  = (uint32_t)arg_u64(argv[8]);
        st = oecp_cxl_shm_open(argv[2], true, &r);
        if (st != OECP_OK) return fail_status(st);
        st = oecp_cxl_shm_publish(r, owner, slot_id, ph, layer, toks, payload, plen, &s);
        if (st == OECP_OK) {
            printf("{\"ok\":true,\"cmd\":\"publish\",\"slot_id\":%llu,\"epoch\":%llu,"
                   "\"data_offset\":%llu,\"payload_len\":%llu,\"payload_crc32\":%u,"
                   "\"state_flags\":%u,\"prefix_hash_lo\":%llu,\"layer_index\":%u,"
                   "\"token_count\":%u}\n",
                   (unsigned long long)s.slot_id,
                   (unsigned long long)s.epoch,
                   (unsigned long long)s.data_offset,
                   (unsigned long long)s.payload_len,
                   (unsigned)s.payload_crc32,
                   (unsigned)s.state_flags,
                   (unsigned long long)s.prefix_hash_lo,
                   (unsigned)s.layer_index,
                   (unsigned)s.token_count);
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    if (strcmp(argv[1], "read") == 0) {
        oecp_cxl_slot_info_t s;
        const uint8_t *view = NULL;
        char *hex;
        if (argc < 4) return 2;
        st = oecp_cxl_shm_open(argv[2], true, &r);
        if (st != OECP_OK) return fail_status(st);
        st = oecp_cxl_shm_read_view(r, arg_u64(argv[3]), &s, &view);
        if (st == OECP_OK) {
            hex = (char *)malloc(s.payload_len * 2u + 1u);
            if (!hex) {
                oecp_cxl_shm_close(r);
                return fail_status(OECP_ERR_INTERNAL);
            }
            hex_encode(view, (size_t)s.payload_len, hex);
            printf("{\"ok\":true,\"cmd\":\"read\",\"slot_id\":%llu,\"prefix_hash_lo\":%llu,"
                   "\"epoch\":%llu,\"payload_len\":%llu,\"payload_crc32\":%u,"
                   "\"state_flags\":%u,\"layer_index\":%u,\"token_count\":%u,"
                   "\"payload_hex\":\"%s\"}\n",
                   (unsigned long long)s.slot_id,
                   (unsigned long long)s.prefix_hash_lo,
                   (unsigned long long)s.epoch,
                   (unsigned long long)s.payload_len,
                   (unsigned)s.payload_crc32,
                   (unsigned)s.state_flags,
                   (unsigned)s.layer_index,
                   (unsigned)s.token_count,
                   hex);
            free(hex);
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    if (strcmp(argv[1], "header") == 0) {
        oecp_cxl_header_info_t h;
        st = oecp_cxl_shm_open(argv[2], true, &r);
        if (st != OECP_OK) return fail_status(st);
        st = oecp_cxl_shm_header(r, &h);
        if (st == OECP_OK) {
            printf("{\"ok\":true,\"cmd\":\"header\",\"version\":%u,\"cache_line_bytes\":%u,"
                   "\"max_slots\":%u,\"region_size\":%llu,\"dir_offset\":%llu,"
                   "\"data_offset\":%llu,\"data_capacity\":%llu,\"publish_epoch\":%llu,"
                   "\"fabric_lease_owner\":%llu,\"write_cursor\":%llu,\"active_slots\":%llu}\n",
                   (unsigned)h.version,
                   (unsigned)h.cache_line_bytes,
                   (unsigned)h.max_slots,
                   (unsigned long long)h.region_size,
                   (unsigned long long)h.dir_offset,
                   (unsigned long long)h.data_offset,
                   (unsigned long long)h.data_capacity,
                   (unsigned long long)h.publish_epoch,
                   (unsigned long long)h.fabric_lease_owner,
                   (unsigned long long)h.write_cursor,
                   (unsigned long long)h.active_slots);
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    if (strcmp(argv[1], "lease") == 0) {
        const char *op;
        uint64_t owner;
        if (argc < 5) return 2;
        op = argv[3];
        owner = arg_u64(argv[4]);
        st = oecp_cxl_shm_open(argv[2], true, &r);
        if (st != OECP_OK) return fail_status(st);
        if (strcmp(op, "acquire") == 0) {
            st = oecp_cxl_shm_lease_acquire(r, owner);
        } else if (strcmp(op, "release") == 0) {
            st = oecp_cxl_shm_lease_release(r, owner);
        } else {
            oecp_cxl_shm_close(r);
            return 2;
        }
        if (st == OECP_OK) {
            printf("{\"ok\":true,\"cmd\":\"lease\",\"op\":\"%s\",\"owner\":%llu}\n",
                   op, (unsigned long long)owner);
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    if (strcmp(argv[1], "reset") == 0) {
        if (argc < 4) return 2;
        st = oecp_cxl_shm_open(argv[2], true, &r);
        if (st != OECP_OK) return fail_status(st);
        st = oecp_cxl_shm_reset(r, arg_u64(argv[3]));
        if (st == OECP_OK) {
            printf("{\"ok\":true,\"cmd\":\"reset\"}\n");
        }
        oecp_cxl_shm_close(r);
        return st == OECP_OK ? 0 : fail_status(st);
    }

    fprintf(stderr, "oecp-shm-cli: unknown command %s\n", argv[1]);
    return 2;
}
