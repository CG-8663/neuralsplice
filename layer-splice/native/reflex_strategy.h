// Included by the optional llama.cpp common/speculative.cpp hook.
#pragma once
#include <charconv>
#include "reflex_price.h"

extern "C" void * neural_reflex_load(const char * path);
extern "C" void neural_reflex_free(void * policy);
extern "C" int neural_reflex_pick(const void * policy, const int32_t * ids, size_t count);

struct neural_reflex {
    std::unique_ptr<void, decltype(&neural_reflex_free)> policy{nullptr, neural_reflex_free};
    common_speculative_type selected = COMMON_SPECULATIVE_TYPE_NONE;
    reflex_price price;
    int64_t started = 0;
    int plain_us = 0;

    bool needs_kv() const {
        return !policy || (!price.retired && (selected == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                                              selected == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2));
    }

    bool allow(common_speculative_type type) {
        if (!policy) return true;
        if (selected != type || !price.draft()) return false;
        if (plain_us && needs_kv()) started = ggml_time_us();
        return true;
    }

    void accepted(uint16_t matched) {
        if (!started) return;
        price.observe(matched, ggml_time_us() - started, plain_us);
        started = 0;
        if (price.cooldown || price.retired)
            LOG_INF("Neural Reflex: %s\n", price.retired ? "retire draft" : "cooldown");
    }

    void init(const common_params_speculative & params, uint32_t slots) {
        const char * path = std::getenv("LS_REFLEX_POLICY");
        if (!path) return;
        if (const char * cost = std::getenv("LS_REFLEX_PLAIN_US")) {
            const char * end = cost + std::strlen(cost);
            const auto parsed = std::from_chars(cost, end, plain_us);
            if (parsed.ec != std::errc{} || parsed.ptr != end || plain_us <= 0)
                throw std::runtime_error("LS_REFLEX_PLAIN_US requires a positive measured cost");
        }
        const auto & ng = params.ngram_simple;
        if (slots != 1 || ng.size_n != 8 || ng.size_m != 8 || ng.min_hits != 1) {
            throw std::runtime_error("Neural Reflex requires one slot and ngram-simple 8/8/1");
        }
        policy.reset(neural_reflex_load(path));
        if (!policy) throw std::runtime_error("invalid Neural Reflex strategy policy");
    }

    void begin(const llama_tokens & prompt, const std::vector<std::unique_ptr<common_speculative_impl>> & impls) {
        if (!policy) return;
        price = {};
        started = 0;
        const int arm = neural_reflex_pick(policy.get(), prompt.data(), prompt.size());
        selected = arm == 2 || (plain_us && arm == 0) ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH :
                   arm == 1 ? COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE : COMMON_SPECULATIVE_TYPE_NONE;
        if (selected == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH &&
            std::none_of(impls.begin(), impls.end(), [&](const auto & impl) { return impl->type == selected; })) {
            selected = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        }
        if (selected != COMMON_SPECULATIVE_TYPE_NONE &&
            std::none_of(impls.begin(), impls.end(), [&](const auto & impl) { return impl->type == selected; })) {
            LOG_WRN("Neural Reflex: arm %d unavailable, using plain decode\n", arm);
            selected = COMMON_SPECULATIVE_TYPE_NONE;
        }
        LOG_INF("Neural Reflex: requested=%d selected=%s\n", arm, common_speculative_type_to_str(selected).c_str());
    }
};
