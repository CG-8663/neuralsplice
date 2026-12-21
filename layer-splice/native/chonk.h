// One Chonk worker owns one GPU. The cache budget excludes the trunk, draft, KV and scratch space.
#pragma once
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <string_view>

static constexpr int CHONK_K = 2;
static constexpr size_t CHONK_MIB = 1u << 20;

static inline size_t chonk_cache_bytes(std::string_view value) {
    size_t mib = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mib > PTRDIFF_MAX / CHONK_MIB) return 0;
    return mib * CHONK_MIB;
}

static inline bool chonk_setenv(const char * key, const char * val) {
#ifdef _WIN32
    return _putenv_s(key, val) == 0;
#else
    return setenv(key, val, 1) == 0;
#endif
}

// The engine reads these once, some before it creates a context. The serial control keeps
// the same cache but has neither router-ahead fills nor a recurrent rollback ring.
static inline bool chonk_configure(bool mtp) {
    const char * trace = getenv("LLAMA_MOE_CACHE_TRACE");
    if (trace && *trace) return false;  // a trace forces host lookups
    const char * early = mtp ? "1" : "0";
    return chonk_setenv("LLAMA_NEMOCHONK_GDP3", "compact") &&
           chonk_setenv("LLAMA_NEMOCHONK_MOE_PREFETCH", early) &&
           chonk_setenv("LLAMA_CHONK_MOE_PREFETCH", early) &&
           chonk_setenv("LLAMA_MOE_CACHE_IN_GRAPH", "1") &&
           chonk_setenv("LLAMA_MOE_CACHE_BORROW", "0") &&
           chonk_setenv("LLAMA_MOE_CACHE_STATS", "1") &&
           chonk_setenv("LLAMA_MMVQ_MXFP4_REUSE", "0") &&
           chonk_setenv("GGML_VK_ASYNC_USE_TRANSFER_QUEUE", "1");
}
