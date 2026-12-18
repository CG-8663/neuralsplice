#!/usr/bin/env python3
"""Counting-only route logger v2 for a PRIVATE COPY of Strata's q4_engine.cu: a tiny kernel launched next to the routed-expert pass, so it is recorded inside CUDA graphs and
runs on every replay (the host-side v1 only saw the first eager window). Per verify/decode call it adds to device counters, bucketed by N: calls, (token, expert) pairs,
pairs that hit host-resident experts, distinct experts, distinct host experts. Printed to stderr at exit. Unset env ROUTE_COUNT_LOG = no change in behaviour."""
import sys

p = sys.argv[1]
s = open(p).read()

fn = r'''
// ---- route-count instrumentation v2 (private copy, counting only) ---------------------------------------------------------------------------------------------------
static __device__ unsigned long long g_rcc[17][5];   // [N][calls, pairs, host pairs, distinct experts, distinct host experts]
__global__ void rc_count_k(const int* __restrict__ idx, int P, int n_exp, int il, const char* __restrict__ host, int N) {
    __shared__ int seen[256];
    __shared__ int hp, dist, dh;
    const int t = threadIdx.x;
    for (int i = t; i < 256; i += blockDim.x) seen[i] = 0;
    if (t == 0) { hp = 0; dist = 0; dh = 0; }
    __syncthreads();
    for (int q = t; q < P; q += blockDim.x) {
        const int e = idx[q];
        if (e < 0 || e >= n_exp) continue;
        atomicOr(&seen[e], 1);
        if (host[static_cast<size_t>(il) * n_exp + e]) atomicAdd(&hp, 1);
    }
    __syncthreads();
    for (int e = t; e < n_exp && e < 256; e += blockDim.x) {
        if (seen[e]) { atomicAdd(&dist, 1); if (host[static_cast<size_t>(il) * n_exp + e]) atomicAdd(&dh, 1); }
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_rcc[N][0], 1ULL); atomicAdd(&g_rcc[N][1], static_cast<unsigned long long>(P));
        atomicAdd(&g_rcc[N][2], static_cast<unsigned long long>(hp)); atomicAdd(&g_rcc[N][3], static_cast<unsigned long long>(dist));
        atomicAdd(&g_rcc[N][4], static_cast<unsigned long long>(dh));
    }
}
static char* g_rc_host = nullptr;
static void rc_report() {
    unsigned long long h[17][5];
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpyFromSymbol(h, g_rcc, sizeof(h)) != cudaSuccess) { std::fprintf(stderr, "route-count: could not read counters\n"); return; }
    unsigned long long tc = 0, tp = 0, th = 0, td = 0, tdh = 0;
    for (int n = 1; n <= 16; ++n) {
        if (!h[n][0]) continue;
        std::fprintf(stderr, "route-count: N=%2d calls=%llu pairs/call=%.1f host_pairs/call=%.2f (%.1f%%) distinct_experts/call=%.2f distinct_host/call=%.2f dedup(host pairs/distinct host)=%.2f\n", n,
                     h[n][0], double(h[n][1]) / h[n][0], double(h[n][2]) / h[n][0], h[n][1] ? 100.0 * h[n][2] / h[n][1] : 0.0, double(h[n][3]) / h[n][0],
                     double(h[n][4]) / h[n][0], h[n][4] ? double(h[n][2]) / h[n][4] : 0.0);
        if (n >= 2) { tc += h[n][0]; tp += h[n][1]; th += h[n][2]; td += h[n][3]; tdh += h[n][4]; }
    }
    std::fprintf(stderr, "route-count: N>=2 calls=%llu pairs=%llu host_pairs=%llu distinct=%llu distinct_host=%llu dedup=%.3f\n", tc, tp, th, td, tdh, tdh ? double(th) / tdh : 0.0);
}
static void rc_route_log(const GpuModel& m, int il, int N, const int* d_idx, cudaStream_t st) {
    const Q4Cfg& c = m.cfg;
    if (N < 1 || N > 16 || c.n_exp > 256) return;
    if (!g_rc_host) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;   // the table must be built eagerly first
        const size_t n = static_cast<size_t>(c.n_layers) * c.n_exp;
        std::vector<const uint8_t*> tab(n);
        cudaMemcpy(tab.data(), m.d_slab_ptrs, n * sizeof(void*), cudaMemcpyDeviceToHost);
        std::vector<char> host(n, 0);
        size_t nh = 0;
        for (size_t i = 0; i < n; ++i) {
            cudaPointerAttributes a{};
            if (!tab[i] || cudaPointerGetAttributes(&a, tab[i]) != cudaSuccess || a.type != cudaMemoryTypeDevice) { cudaGetLastError(); host[i] = 1; ++nh; }
        }
        char* d = nullptr;
        cudaMalloc(&d, n);
        cudaMemcpy(d, host.data(), n, cudaMemcpyHostToDevice);
        g_rc_host = d;
        std::fprintf(stderr, "route-count: host table entries %zu of %zu\n", nh, n);
        std::atexit(rc_report);
    }
    rc_count_k<<<1, 128, 0, st>>>(d_idx, N * c.top_k, c.n_exp, il, g_rc_host, N);
}
// ----------------------------------------------------------------------------------------------------------------------------------------------------------------
'''
anchor = 'void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n,'
assert s.count(anchor) == 1
s = s.replace(anchor, fn + anchor)

call_anchor = '            bool moe_win_tc_done = false;\n'
assert s.count(call_anchor) == 1
s = s.replace(call_anchor, '            if (std::getenv("ROUTE_COUNT_LOG") && !opt.capture) rc_route_log(*m_, il, N, I.ridx, st);\n' + call_anchor)
if '#include <vector>' not in s:
    s = s.replace('#include "q4_lru_bw.hpp"', '#include "q4_lru_bw.hpp"\n#include <vector>\n#include <cstdlib>\n#include <cstdio>', 1)
open(p, 'w').write(s)
print("patched", p)
