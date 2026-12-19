// Compile the pinned engine's private ClassLRU and split planner directly. Section GC
// discards the model loader and GPU code. Failed GGML assertions still abort the test.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include "ggml.h"
#undef GGML_ABORT
#define GGML_ABORT(...) std::abort()
#include "llama-moe-cache.cpp"

static void test_residency() {
    moe_cache_lru cache;
    cache.init(2, 8, 3);
    int32_t slots[2][8];
    for (int layer = 0; layer < 2; ++layer) {
        std::fill_n(slots[layer], 8, cache.empty);
        cache.slot_map[layer] = slots[layer];
    }
    std::vector<moe_cache_lru::fill> fills, cpu;
    size_t hits;
    auto route = [&](int layer, std::initializer_list<int32_t> ids) {
        return cache.plan(layer, ids.begin(), ids.size(), ids.size() / 2, 2, 0,
                          [](size_t) { return size_t(0); }, fills, cpu, hits);
    };
    // The anchor and both proposals share experts. Upload each missing expert only once.
    assert(route(0, {1, 2, 2, 3, 1, 3}));
    assert(fills.size() == 3 && !hits && cpu.empty());
    const int hot = slots[0][1];
    for (int i = 0; i < 8; ++i) {
        assert(route(0, {2, 1}) && hits == 2 && fills.empty());
    }
    // The same expert ID in another layer cannot alias a resident slot.
    assert(route(1, {1, 4}) && hits == 0 && fills.size() == 2);
    assert(slots[0][1] == hot && slots[1][1] != hot && slots[0][3] == cache.empty);
    assert(route(0, {1, 5}) && hits == 1 && fills.size() == 1 && slots[0][1] == hot);
    const auto keys = cache.key_of;
    assert(!route(0, {1, 2, 3, 4}) && cache.key_of == keys);
    assert(route(0, {5, 1}) && hits == 2 && fills.empty());
}

static void test_prefetch() {
    ggml_tensor lookup{}, mixer{}, bank{}, view{}, read{}, routed{};
    lookup.op = GGML_OP_GET_ROWS;
    mixer.op = GGML_OP_MUL_MAT;
    bank.buffer = reinterpret_cast<ggml_backend_buffer_t>(&bank); // identity only, never dereferenced
    view.op = GGML_OP_VIEW;
    view.view_src = &bank;
    read.op = GGML_OP_SCALE;
    read.src[0] = &view;
    routed.op = GGML_OP_MUL_MAT_ID;
    ggml_tensor * nodes[] = { &lookup, &view, &mixer, &read, &routed };
    assert(moe_prefetch_prefix(nodes, 2, bank.buffer) == 0);
    assert(moe_prefetch_prefix(nodes, 3, bank.buffer) == 3);
    assert(moe_prefetch_prefix(nodes, 5, bank.buffer) == 3);
    read.src[0] = &mixer;
    assert(moe_prefetch_prefix(nodes, 5, bank.buffer) == 4);
    mixer.src[0] = &bank;
    assert(moe_prefetch_prefix(nodes, 5, bank.buffer) == 0);
}

int main() {
    test_residency();
    test_prefetch();
    std::puts("PASS Chonk ClassLRU residency, eviction, capacity and Vulkan prefix hazards");
}
