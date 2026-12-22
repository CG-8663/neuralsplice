// KV cache precision and VRAM/snapshot budget accounting for ls-worker-strata-q4.
// Matches Strata Q4Lite AttnKvFormat (kKvFp16 = 0, kKvInt8 = 1) and attn_kv_pool_specs.
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>

enum LsQ4KvFormat : int {
    LS_Q4_KV_FP16 = 0,
    LS_Q4_KV_INT8 = 1,
};

inline bool ls_q4_parse_kv_format(const char * raw, int & fmt) {
    if (!raw || !raw[0]) return false;
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p)
        s.push_back(static_cast<char>(std::tolower(*p)));
    if (s == "fp16" || s == "f16") { fmt = LS_Q4_KV_FP16; return true; }
    if (s == "int8" || s == "q8_0" || s == "q8") { fmt = LS_Q4_KV_INT8; return true; }
    return false;
}

inline const char * ls_q4_kv_format_name(int fmt) {
    return fmt == LS_Q4_KV_INT8 ? "int8" : "fp16";
}

inline bool ls_q4_kv_supports_prefix_snapshot(int fmt) {
    return fmt == LS_Q4_KV_FP16 || fmt == LS_Q4_KV_INT8;
}

// Per-position K+V bytes for one attention layer, matching Strata attn_kv_pool_specs:
//   FP16: k_pool (nkv*hd*2) + v_pool (nkv*hd*2)
//   INT8: k_q (nkv*hd) + v_q (nkv*hd) + k_scale (nkv*(hd/64)*2) + v_scale (nkv*(hd/64)*2)
inline uint64_t ls_q4_kv_per_cell_bytes(int n_kv_heads, int head_dim, int fmt) {
    if (n_kv_heads <= 0 || head_dim <= 0) return 0;
    const uint64_t nkv = static_cast<uint64_t>(n_kv_heads);
    const uint64_t hd = static_cast<uint64_t>(head_dim);
    if (fmt == LS_Q4_KV_FP16) return 2 * nkv * hd * sizeof(uint16_t);
    if (fmt == LS_Q4_KV_INT8) {
        if (head_dim % 64 != 0) return 0;
        const uint64_t scale = nkv * (hd / 64) * sizeof(uint16_t);
        return 2 * nkv * hd * sizeof(int8_t) + 2 * scale;
    }
    return 0;
}

// Total KV pool bytes for n_tokens rounded up to Strata 4-token pages across attention layers.
inline uint64_t ls_q4_kv_pool_bytes(int n_attn_layers, int n_kv_heads, int head_dim,
                                    int n_tokens, int fmt) {
    if (n_attn_layers <= 0 || n_tokens <= 0) return 0;
    const uint64_t per_cell = ls_q4_kv_per_cell_bytes(n_kv_heads, head_dim, fmt);
    if (per_cell == 0) return 0;
    const uint64_t pages = (static_cast<uint64_t>(n_tokens) + 3) / 4;
    return static_cast<uint64_t>(n_attn_layers) * (pages * 4) * per_cell;
}

inline uint64_t ls_q4_kv_vram_savings_bytes(int n_attn_layers, int n_kv_heads, int head_dim,
                                            int n_ctx) {
    const uint64_t fp16 = ls_q4_kv_pool_bytes(n_attn_layers, n_kv_heads, head_dim, n_ctx, LS_Q4_KV_FP16);
    const uint64_t int8 = ls_q4_kv_pool_bytes(n_attn_layers, n_kv_heads, head_dim, n_ctx, LS_Q4_KV_INT8);
    return fp16 > int8 ? fp16 - int8 : 0;
}

inline uint64_t ls_q4_kv_elastic_reserve_bytes(uint64_t full_bytes, uint64_t mapped_bytes) {
    return full_bytes > mapped_bytes ? full_bytes - mapped_bytes : 0;
}
