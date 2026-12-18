// LD_PRELOAD CUPTI activity tracer: per-kernel GPU time, aggregated by kernel name.
// Env: KPROF_OUT=<json path>  KPROF_GATE=<file>  (only kernels starting after the gate file appears count)
// Build: g++ -O2 -shared -fPIC -I/opt/cuda/targets/sbsa-linux/include cupti_kprof.cpp -o libkprof.so \
//        -L/opt/cuda/targets/sbsa-linux/lib -lcupti -Wl,-rpath,/opt/cuda/targets/sbsa-linux/lib -lpthread
#include <cupti.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>
#include <csignal>

struct Agg {
    unsigned long long n = 0, ns = 0, maxns = 0;
    unsigned reg = 0, gx = 0, gy = 0, gz = 0, bx = 0, by = 0, bz = 0, smem = 0;
};
static std::map<std::string, Agg> g_agg;
static std::mutex g_mu;
static unsigned long long g_gate_ts = 0;   // CUPTI timestamp when the gate file appeared
static unsigned long long g_total_ns = 0, g_total_n = 0;
static unsigned long long g_first = ~0ull, g_last = 0;
static std::atomic<bool> g_stop{false};
static const char * g_out;
static const char * g_gate;
// KPROF_TRACE=<tsv>: also keep every event after the gate (kind K kernel, R runtime API, C memcpy, S synchronization).
static const char * g_trace;
struct Ev { char kind; unsigned long long s, e; std::string name; };
static std::vector<Ev> g_ev;

static void CUPTIAPI bufReq(uint8_t ** b, size_t * sz, size_t * max) {
    *sz = 8 << 20; *b = (uint8_t *) aligned_alloc(8, *sz); *max = 0;
}

static void CUPTIAPI bufDone(CUcontext, uint32_t, uint8_t * b, size_t, size_t valid) {
    CUpti_Activity * rec = nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    while (cuptiActivityGetNextRecord(b, valid, &rec) == CUPTI_SUCCESS) {
        if (g_trace && g_gate_ts) {
            if (rec->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
                auto * r = (CUpti_ActivityAPI *) rec;
                const char * nm = nullptr;
                cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, r->cbid, &nm);
                if (r->start >= g_gate_ts) g_ev.push_back({'R', r->start, r->end, nm ? nm : "?"});
            } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                auto * m = (CUpti_ActivityMemcpy5 *) rec;
                if (m->start >= g_gate_ts) g_ev.push_back({'C', m->start, m->end, "memcpy kind=" + std::to_string(m->copyKind) + " bytes=" + std::to_string(m->bytes)});
            } else if (rec->kind == CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
                auto * y = (CUpti_ActivitySynchronization *) rec;
                if (y->start >= g_gate_ts) g_ev.push_back({'S', y->start, y->end, "sync type=" + std::to_string((int) y->type)});
            }
        }
        if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && rec->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        auto * k = (CUpti_ActivityKernel9 *) rec;
        if (g_gate_ts == 0 || k->start < g_gate_ts) continue;
        if (g_trace) g_ev.push_back({'K', k->start, k->end, k->name ? k->name : "?"});
        Agg & a = g_agg[k->name ? k->name : "?"];
        unsigned long long d = k->end - k->start;
        a.n++; a.ns += d; if (d > a.maxns) a.maxns = d;
        a.reg = k->registersPerThread; a.gx = k->gridX; a.gy = k->gridY; a.gz = k->gridZ;
        a.bx = k->blockX; a.by = k->blockY; a.bz = k->blockZ;
        a.smem = k->staticSharedMemory + k->dynamicSharedMemory;
        g_total_ns += d; g_total_n++;
        if (k->start < g_first) g_first = k->start;
        if (k->end > g_last) g_last = k->end;
    }
    free(b);
}

static size_t g_written = 0;
static void appendTrace() {  // g_mu held. Events are appended as they arrive, so a process that is killed loses at most one poll.
    if (!g_trace || g_written >= g_ev.size()) return;
    if (FILE * tf = fopen(g_trace, g_written ? "a" : "w")) {
        for (; g_written < g_ev.size(); ++g_written) {
            const Ev & v = g_ev[g_written];
            fprintf(tf, "%c\t%llu\t%llu\t%.90s\n", v.kind, v.s, v.e, v.name.c_str());
        }
        fclose(tf);
    }
}

static void dump(bool = false) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string tmp = std::string(g_out) + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (!f) return;
    fprintf(f, "{\"total_kernel_ns\":%llu,\"total_kernels\":%llu,\"window_ns\":%llu,\"kernels\":[\n",
            g_total_ns, g_total_n, g_last > g_first ? g_last - g_first : 0);
    bool first = true;
    for (auto & kv : g_agg) {
        const Agg & a = kv.second;
        std::string nm = kv.first;
        for (auto & c : nm) if (c == '"' || c == '\\') c = ' ';
        fprintf(f, "%s{\"name\":\"%s\",\"n\":%llu,\"ns\":%llu,\"max_ns\":%llu,\"reg\":%u,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"smem\":%u}",
                first ? "" : ",\n", nm.c_str(), a.n, a.ns, a.maxns, a.reg, a.gx, a.gy, a.gz, a.bx, a.by, a.bz, a.smem);
        first = false;
    }
    fprintf(f, "\n]}\n");
    fclose(f);
    rename(tmp.c_str(), g_out);
    appendTrace();
}

static void poller() {
    struct stat st;
    while (!g_stop) {
        if (g_gate_ts == 0 && stat(g_gate, &st) == 0) {
            cuptiActivityFlushAll(0);          // drain pre-gate records so they cannot count
            { std::lock_guard<std::mutex> lk(g_mu); g_agg.clear(); g_total_ns = g_total_n = 0; g_first = ~0ull; g_last = 0; }
            uint64_t ts = 0; cuptiGetTimestamp(&ts);
            g_gate_ts = ts ? ts : 1;
        }
        usleep(500 * 1000);
        if (g_gate_ts) { cuptiActivityFlushAll(0); dump(); }
    }
}

// With KPROF_TRACE the harness's SIGTERM would skip the destructor, so write the trace from the handler.
static void onTerm(int) {  // runs on the sigwait thread
    g_stop = true;
    cuptiActivityFlushAll(1);
    dump(true);
    _exit(0);
}

__attribute__((constructor)) static void init() {
    g_out = getenv("KPROF_OUT"); g_gate = getenv("KPROF_GATE");
    if (!g_out || !g_gate) return;
    // KPROF_COMM=<prefix>: attach only to a process whose name starts with it. A harness that gives the worker and its
    // driver one environment would otherwise let the GPU-less driver overwrite the worker's output with an empty one.
    if (const char * only = getenv("KPROF_COMM")) {
        char comm[64] = {0};
        if (FILE * f = fopen("/proc/self/comm", "r")) { if (!fgets(comm, sizeof comm, f)) comm[0] = 0; fclose(f); }
        if (strncmp(comm, only, strlen(only)) != 0) { g_out = nullptr; return; }
    }
    cuptiActivityRegisterCallbacks(bufReq, bufDone);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if ((g_trace = getenv("KPROF_TRACE"))) {
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION);
        // A dedicated thread takes SIGTERM (blocked everywhere else) so the dump never runs inside a handler that
        // interrupted a thread holding g_mu.
        sigset_t set; sigemptyset(&set); sigaddset(&set, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
        std::thread([set] { int sig; sigwait(&set, &sig); onTerm(sig); }).detach();
    }
    std::thread(poller).detach();
}

__attribute__((destructor)) static void fini() {
    if (!g_out) return;
    g_stop = true;
    cuptiActivityFlushAll(1);
    dump(true);
}
