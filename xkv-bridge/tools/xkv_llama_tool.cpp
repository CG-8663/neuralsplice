// xkv_llama_tool: export / import one sequence's KV state through the public
// libllama API, for XKV cross-engine tests and the disaggregated-serving run.
//
//   export MODEL TOKENS OUT_STATE N_GEN [ctk ctv fa]
//     prefill TOKENS (uint32 LE ids), greedy-sample the next token, write the
//     sequence state (llama_state_seq_get_data) to OUT_STATE, then keep
//     decoding greedily; prints {"next": id, "tokens": [...N_GEN ids]}.
//   import MODEL STATE FIRST N_GEN [ctk ctv fa]
//     load STATE into sequence 0 (llama_state_seq_set_data), decode FIRST at
//     the next position, greedy for N_GEN tokens in total (FIRST included);
//     prints {"tokens": [...]}.
//   serve MODEL [ctk ctv fa]
//     keep the model and context loaded and answer requests on stdin, one
//     JSON line each on stdout. A request is five uint32 LE (op, first,
//     n_gen, n_tokens, path_len), then n_tokens uint32 ids, then the path:
//       op 1 PREFILL: prefill the ids, sample the next token, write the state
//         to the path; prints next, prefill_ms, export_ms, state_bytes.
//       op 2 DECODE: load the state from the path, then as import; prints
//         import_ms and the import fields.
//       op 3 LOCAL: prefill the ids, then decode N_GEN tokens in total;
//         prints prefill_ms and the export fields except the state.
//     Every request starts from an empty cache.
//   All modes print "margins" (top-1 minus top-2 logit behind each sampled
//   token) and "step_ms" (wall time of each single-token decode and sample).
//   ctk/ctv: f32 | f16 | bf16 | q8_0 (default f32); fa: on | off (default on).
//   Environment: XKV_NGL GPU layers (default 0), XKV_NCTX context (default
//   4096), XKV_NUBATCH micro-batch (default the context), XKV_THREADS (8).
#include "llama.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static long env_long(const char * name, long fallback) {
    const char * v = getenv(name);
    return v ? atol(v) : fallback;
}

static ggml_type parse_type(const char * s) {
    if (!strcmp(s, "f32")) return GGML_TYPE_F32;
    if (!strcmp(s, "f16")) return GGML_TYPE_F16;
    if (!strcmp(s, "bf16")) return GGML_TYPE_BF16;
    if (!strcmp(s, "q8_0")) return GGML_TYPE_Q8_0;
    fprintf(stderr, "unknown cache type %s\n", s);
    exit(2);
}

template <typename T>
static std::vector<T> read_file(const char * path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || bytes % sizeof(T)) { fprintf(stderr, "invalid size: %s\n", path); exit(2); }
    // KV states can span gigabytes. Read directly into the final contiguous allocation.
    std::vector<T> data(bytes / sizeof(T));
    if (!f.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes)) {
        fprintf(stderr, "short read: %s\n", path);
        exit(2);
    }
    return data;
}

static void read_exact(void * dst, size_t n) {
    if (n && fread(dst, 1, n, stdin) != n) { fprintf(stderr, "short request\n"); exit(2); }
}

struct Greedy {
    llama_context * ctx;
    int n_vocab;
    std::vector<llama_token> tokens;
    std::vector<float> margins;
    std::vector<double> step_ms;

    void reset() {
        tokens.clear();
        margins.clear();
        step_ms.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    llama_token sample() {
        const float * logits = llama_get_logits_ith(ctx, -1);
        int best = 0, second = 1;
        if (logits[second] > logits[best]) std::swap(best, second);
        for (int i = 2; i < n_vocab; ++i) {
            if (logits[i] > logits[best]) {
                second = best;
                best = i;
            } else if (logits[i] > logits[second]) {
                second = i;
            }
        }
        margins.push_back(logits[best] - logits[second]);
        return best;
    }

    void decode(llama_token * toks, int n) {
        if (llama_decode(ctx, llama_batch_get_one(toks, n)) != 0) {
            fprintf(stderr, "llama_decode failed\n");
            exit(1);
        }
    }

    // Prefill the prompt and sample the next token; returns that token.
    llama_token prefill(std::vector<llama_token> & prompt, double & ms) {
        const auto t0 = Clock::now();
        decode(prompt.data(), (int) prompt.size());
        const llama_token next = sample();
        ms = ms_since(t0);
        return next;
    }

    void run(llama_token t, int n_gen) {
        for (int i = 0; i < n_gen; ++i) {
            tokens.push_back(t);
            if (i + 1 == n_gen) break;
            const auto t0 = Clock::now();
            decode(&t, 1);
            t = sample();
            step_ms.push_back(ms_since(t0));
        }
    }

    size_t save(const char * path) {
        const size_t capacity = llama_state_seq_get_size(ctx, 0);
        const int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || !capacity || ftruncate(fd, capacity)) { perror("size state"); exit(2); }
        void * data = mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (data == MAP_FAILED) { perror("map export"); exit(2); }
        const size_t n = llama_state_seq_get_data(ctx, static_cast<uint8_t *>(data), capacity, 0);
        if (!n || n > capacity || munmap(data, capacity) || ftruncate(fd, n) || close(fd)) {
            fprintf(stderr, "failed to export sequence state\n"); exit(2);
        }
        return n;
    }

    void load(const char * path) {
        struct stat st;
        const int fd = open(path, O_RDONLY);
        if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) { perror("open state"); exit(2); }
        void * data = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data == MAP_FAILED) { perror("map import"); exit(2); }
        close(fd);
        const auto used = llama_state_seq_set_data(ctx, static_cast<const uint8_t *>(data), st.st_size, 0);
        munmap(data, st.st_size);
        if (used != static_cast<size_t>(st.st_size)) {
            fprintf(stderr, "incomplete llama_state_seq_set_data\n"); exit(1);
        }
    }

    void print_run() const {
        printf("\"tokens\": [");
        for (size_t i = 0; i < tokens.size(); ++i) printf(i ? ", %d" : "%d", tokens[i]);
        printf("], \"margins\": [");
        for (size_t i = 0; i < margins.size(); ++i) printf(i ? ", %.6g" : "%.6g", margins[i]);
        printf("], \"step_ms\": [");
        for (size_t i = 0; i < step_ms.size(); ++i) printf(i ? ", %.4f" : "%.4f", step_ms[i]);
        printf("]");
    }
};

static void serve(Greedy & g) {
    uint32_t req[5];
    while (fread(req, sizeof req, 1, stdin) == 1) {
        const uint32_t op = req[0], first = req[1], n_gen = req[2];
        std::vector<llama_token> prompt(req[3]);
        read_exact(prompt.data(), prompt.size() * 4);
        std::string path(req[4], '\0');
        read_exact(path.data(), path.size());
        g.reset();
        double ms = 0;
        printf("{");
        if (op == 1) {
            const llama_token next = g.prefill(prompt, ms);
            const auto t0 = Clock::now();
            const size_t n = g.save(path.c_str());
            printf("\"next\": %d, \"prefill_ms\": %.4f, \"export_ms\": %.4f, \"state_bytes\": %zu, ", next, ms,
                   ms_since(t0), n);
        } else if (op == 2) {
            const auto t0 = Clock::now();
            g.load(path.c_str());
            printf("\"import_ms\": %.4f, ", ms_since(t0));
            g.run((llama_token) first, (int) n_gen);
        } else if (op == 3) {
            const llama_token next = g.prefill(prompt, ms);
            printf("\"prefill_ms\": %.4f, ", ms);
            g.run(next, (int) n_gen);
        } else {
            fprintf(stderr, "unknown op %u\n", op);
            exit(2);
        }
        g.print_run();
        printf("}\n");
        fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const int types_at = mode == "serve" ? 3 : 6;
    if (argc < types_at) {
        fprintf(stderr, "usage: %s export|import MODEL A B N_GEN [ctk ctv fa] | serve MODEL [ctk ctv fa]\n", argv[0]);
        return 2;
    }
    const ggml_type ctk = parse_type(argc > types_at ? argv[types_at] : "f32");
    const ggml_type ctv = parse_type(argc > types_at + 1 ? argv[types_at + 1] : "f32");
    const bool fa = argc > types_at + 2 ? strcmp(argv[types_at + 2], "off") != 0 : true;
    const uint32_t n_ctx = (uint32_t) env_long("XKV_NCTX", 4096);
    const int n_threads = (int) env_long("XKV_THREADS", 8);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = (int) env_long("XKV_NGL", 0);
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = (uint32_t) env_long("XKV_NUBATCH", n_ctx);
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.type_k = ctk;
    cp.type_v = ctv;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }
    Greedy g{ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), {}, {}, {}};

    if (mode == "serve") {
        serve(g);
    } else if (mode == "export" || mode == "import") {
        const int n_gen = atoi(argv[5]);
        printf("{");
        if (mode == "export") {
            auto prompt = read_file<llama_token>(argv[3]);
            double ms = 0;
            const llama_token next = g.prefill(prompt, ms);
            const size_t n = g.save(argv[4]);
            g.run(next, n_gen);
            printf("\"next\": %d, \"state_bytes\": %zu, ", next, n);
        } else {
            g.load(argv[3]);
            g.run(atoi(argv[4]), n_gen);
        }
        g.print_run();
        printf("}\n");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
