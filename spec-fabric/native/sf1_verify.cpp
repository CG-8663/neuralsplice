// sf1_verify: native SF1 verify server over llama.cpp batch eval.
//
// Speaks the SF1 wire directly on TCP: one prompt frame, then draft
// steps. Each step is verified in ONE llama_process call over
// [last committed token] + drafted tokens, with logits requested on
// every entry; entry i's logits predict the target token after that
// entry, so the k+1 rows yield every drafted position's argmax plus
// the bonus in a single forward. KV keeps committed[0..m-2] (never the
// last committed token, so its logits stay computable next step) —
// the TLA model's CatchUp/rollback expressed through seq_rm.
//
// Greedy mode. The dedup/watermark/verdict-cache discipline lives in
// the Python session layer; this server is the scoring engine behind
// one VerifyServer-equivalent session and trusts the framing.

#include "llama.h"

#include <arpa/inet.h>
#include <array>
#include <limits>
#include <unistd.h>
#include <netinet/in.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

// ---------- minimal SHA-256 (FIPS 180-4, compact reference form) ----------

namespace sha256 {

struct Ctx {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    size_t buf_len;
};

static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void compress(Ctx &c, const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16)
             | (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3];
    uint32_t e = c.h[4], f = c.h[5], g = c.h[6], h = c.h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d;
    c.h[4] += e; c.h[5] += f; c.h[6] += g; c.h[7] += h;
}

void init(Ctx &c) {
    static const uint32_t H0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::memcpy(c.h, H0, sizeof(H0));
    c.len = 0;
    c.buf_len = 0;
}

void update(Ctx &c, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    c.len += n;
    while (n) {
        size_t take = std::min(n, size_t(64) - c.buf_len);
        std::memcpy(c.buf + c.buf_len, p, take);
        c.buf_len += take;
        p += take;
        n -= take;
        if (c.buf_len == 64) {
            compress(c, c.buf);
            c.buf_len = 0;
        }
    }
}

std::array<uint8_t, 32> final(Ctx &c) {
    uint64_t bits = c.len * 8;  // captured before padding touches the state
    uint8_t tail[128];
    size_t pad_len = 0;
    tail[pad_len++] = 0x80;
    while ((c.buf_len + pad_len) % 64 != 56) tail[pad_len++] = 0;
    for (int i = 7; i >= 0; i--) tail[pad_len++] = uint8_t(bits >> (8 * i));
    std::vector<uint8_t> stream(c.buf, c.buf + c.buf_len);
    stream.insert(stream.end(), tail, tail + pad_len);
    for (size_t i = 0; i < stream.size(); i += 64) compress(c, stream.data() + i);
    std::array<uint8_t, 32> out;
    for (int i = 0; i < 8; i++) {
        out[i * 4] = uint8_t(c.h[i] >> 24);
        out[i * 4 + 1] = uint8_t(c.h[i] >> 16);
        out[i * 4 + 2] = uint8_t(c.h[i] >> 8);
        out[i * 4 + 3] = uint8_t(c.h[i]);
    }
    return out;
}

}  // namespace sha256

// ---------- SF1 framing (mirror of specfabric/protocol.py) ----------

static constexpr uint32_t MAGIC = 0x53504643;  // "SPFC"
static constexpr uint16_t VERSION = 1;
static constexpr uint32_t MAX_PAYLOAD = 64 * 1024;
static constexpr uint32_t NO_TOKEN = 0xFFFFFFFF;

struct Header {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint64_t step_id;
    uint32_t seq;
    uint32_t payload_len;
    uint64_t tag;
};

static uint64_t payload_tag(const std::vector<uint8_t> &payload) {
    sha256::Ctx c;
    sha256::init(c);
    sha256::update(c, payload.data(), payload.size());
    auto d = sha256::final(c);
    uint64_t v = 0;
    std::memcpy(&v, d.data(), 8);  // little-endian host
    return v;
}

static void put_u32(std::vector<uint8_t> &v, uint32_t x) {
    for (int i = 0; i < 4; i++) v.push_back(uint8_t(x >> (8 * i)));
}

static void put_u64(std::vector<uint8_t> &v, uint64_t x) {
    for (int i = 0; i < 8; i++) v.push_back(uint8_t(x >> (8 * i)));
}

static uint32_t get_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// reads exactly n bytes; returns false on EOF/error
static bool read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += size_t(r);
    }
    return true;
}

static bool write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::write(fd, p + sent, n - sent);
        if (r <= 0) return false;
        sent += size_t(r);
    }
    return true;
}

static bool send_frame(int fd, uint64_t step_id, const std::vector<uint8_t> &payload) {
    if (payload.size() > MAX_PAYLOAD) return false;
    std::vector<uint8_t> frame;
    frame.reserve(32 + payload.size());
    put_u32(frame, MAGIC);
    put_u32(frame, uint32_t(VERSION));  // version u16 LE | flags u16 LE (flags = 0)
    put_u64(frame, step_id);
    put_u32(frame, 0);  // seq
    put_u32(frame, uint32_t(payload.size()));
    put_u64(frame, payload_tag(payload));
    frame.insert(frame.end(), payload.begin(), payload.end());
    std::vector<uint8_t> wire;
    put_u32(wire, uint32_t(frame.size()));
    wire.insert(wire.end(), frame.begin(), frame.end());
    return write_all(fd, wire.data(), wire.size());
}

// block types
static constexpr uint8_t B_DRAFT_TOKENS = 1;
static constexpr uint8_t B_VOCAB_FP = 4;
static constexpr uint8_t B_VERDICT = 5;
static constexpr uint8_t B_PROMPT = 8;
static constexpr uint8_t B_GENERATE = 9;
static constexpr uint8_t B_GENERATED = 10;

static void put_block_head(std::vector<uint8_t> &v, uint8_t type, uint32_t len) {
    v.push_back(type);
    put_u32(v, len);
}

// ---------- batched greedy verify ----------

struct Config {
    std::string model;
    std::string peer;   // only this peer may drive the experimental verifier
    std::string bind = "127.0.0.1";   // loopback default; non-loopback needs --peer
    int port = 0;
    int threads = 8;
    int ctx = 4096;
    long long vocab_override = -1;   // asymmetric pairs: fingerprint is an
    std::string fp_override;         // agreed session constant, not derived
};

static int argmax(const float *logits, int32_t n_vocab) {
    int best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

int main(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") cfg.model = next();
        else if (a == "--port") cfg.port = std::atoi(next().c_str());
        else if (a == "--threads") cfg.threads = std::atoi(next().c_str());
        else if (a == "--ctx") cfg.ctx = std::atoi(next().c_str());
        else if (a == "--vocab-size") cfg.vocab_override = std::atoll(next().c_str());
        else if (a == "--fp") cfg.fp_override = next();
        else if (a == "--peer") cfg.peer = next();
        else if (a == "--bind") cfg.bind = next();
    }
    if (argc >= 2 && std::string(argv[1]) == "--sha256-selftest") {
        sha256::Ctx c;
        sha256::init(c);
        const char *msg = "abc";
        sha256::update(c, msg, 3);
        auto d = sha256::final(c);
        char hex[65];
        for (int i = 0; i < 32; i++) std::snprintf(hex + i * 2, 3, "%02x", d[i]);
        std::printf("sha256(abc) = %s\n", hex);
        return 0;
    }
    if (cfg.model.empty() || cfg.port == 0) {
        std::fprintf(stderr, "usage: sf1_verify --model M.gguf --port N [--threads T] [--ctx C] [--depth D]\n");
        return 64;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;  // CPU: no GPU queue, no guard contention
    llama_model *model = llama_model_load_from_file(cfg.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "sf1_verify: model load failed\n");
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = uint32_t(cfg.ctx);
    cp.n_batch = uint32_t(cfg.ctx);
    cp.n_threads = cfg.threads;
    cp.n_threads_batch = cfg.threads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "sf1_verify: context init failed\n");
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    // vocab fingerprint, identical convention to the Python adapters
    std::string fp_seed = cfg.model + ":" + std::to_string(n_vocab);
    sha256::Ctx fc;
    sha256::init(fc);
    sha256::update(fc, fp_seed.data(), fp_seed.size());
    auto fp_digest = sha256::final(fc);
    uint64_t fingerprint = 0;
    std::memcpy(&fingerprint, fp_digest.data(), 8);
    if (!cfg.fp_override.empty()) {
        fingerprint = std::stoull(cfg.fp_override, nullptr, 16);
    }
    uint64_t fp_echo = fingerprint;            // identity echoed on the wire
    int32_t vocab_echo = n_vocab;              // vocab size echoed on the wire
    if (cfg.vocab_override >= 0) {
        vocab_echo = int32_t(cfg.vocab_override);  // asymmetric pairs agree on an
    }                                              // identity; compute uses real vocab
    if (!cfg.fp_override.empty()) {
        fp_echo = std::stoull(cfg.fp_override, nullptr, 16);
    }

    // listen
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (::inet_pton(AF_INET, cfg.bind.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "sf1_verify: --bind '%s' is not an IPv4 address\n", cfg.bind.c_str());
        return 1;
    }
    addr.sin_port = htons(uint16_t(cfg.port));
    if ((ntohl(addr.sin_addr.s_addr) >> 24) != 127 && cfg.peer.empty()) {
        std::fprintf(stderr, "sf1_verify: refusing non-loopback bind %s without a trusted --peer\n",
                     cfg.bind.c_str());
        return 1;
    }
    if (::bind(srv, (sockaddr *)&addr, sizeof(addr)) != 0 || ::listen(srv, 1) != 0) {
        std::fprintf(stderr, "sf1_verify: bind/listen failed\n");
        return 1;
    }
    std::fprintf(stderr, "sf1_verify: listening on %s:%d, n_vocab %d, fp %016llx\n",
                 cfg.bind.c_str(), cfg.port, n_vocab, (unsigned long long)fp_echo);

    for (;;) {
        int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        if (!cfg.peer.empty()) {
            sockaddr_in pa{};
            socklen_t pl = sizeof(pa);
            const char *who = ::getpeername(fd, (sockaddr *)&pa, &pl) == 0 ? ::inet_ntoa(pa.sin_addr) : "";
            if (cfg.peer != who) {
                std::fprintf(stderr, "sf1_verify: refused peer %s (trusted peer is %s)\n",
                             who[0] ? who : "?", cfg.peer.c_str());
                ::close(fd);
                continue;
            }
        }

        // session: prompt frame, then draft steps
        std::vector<llama_token> committed;
        size_t kv_end = 0;  // KV holds committed[0, kv_end)
        bool session_ok = true;
        while (session_ok) {
            uint8_t lenb[4];
            if (!read_exact(fd, lenb, 4)) break;
            uint32_t flen = get_u32(lenb);
            if (flen < 32 || flen > 32 + MAX_PAYLOAD) { std::fprintf(stderr, "sf1_verify: bad frame length %u\n", flen); break; }
            std::vector<uint8_t> frame(flen);
            if (!read_exact(fd, frame.data(), flen)) break;

            Header h;
            std::memcpy(&h.magic, frame.data(), 4);
            std::memcpy(&h.version, frame.data() + 4, 2);
            std::memcpy(&h.flags, frame.data() + 6, 2);
            std::memcpy(&h.step_id, frame.data() + 8, 8);
            std::memcpy(&h.seq, frame.data() + 16, 4);
            std::memcpy(&h.payload_len, frame.data() + 20, 4);
            std::memcpy(&h.tag, frame.data() + 24, 8);
            if (h.magic != MAGIC || h.version != VERSION) { std::fprintf(stderr, "sf1_verify: bad magic/version\n"); break; }
            if (h.payload_len != flen - 32) { std::fprintf(stderr, "sf1_verify: payload length %u outside frame %u\n", h.payload_len, flen); break; }
            std::vector<uint8_t> payload(frame.begin() + 32, frame.end());
            if (payload_tag(payload) != h.tag) { std::fprintf(stderr, "sf1_verify: payload tag mismatch\n"); break; }

            // parse blocks
            std::vector<uint8_t> prompt_block, tokens_block, vocab_block;
            uint32_t generate_req = 0;
            size_t off = 0;
            bool parse_ok = true;
            std::fprintf(stderr, "sf1_verify: frame step_id %llu flen %u parse:\n", (unsigned long long)h.step_id, flen);
            while (off < payload.size()) {
                if (off + 5 > payload.size()) { parse_ok = false; break; }
                uint8_t btype = payload[off];
                uint32_t blen = get_u32(payload.data() + off + 1);
                std::fprintf(stderr, "  block type %u len %u at off %zu\n", btype, blen, off);
                off += 5;
                if (off + blen > payload.size()) { parse_ok = false; break; }
                if (btype == B_PROMPT) prompt_block.assign(payload.begin() + off, payload.begin() + off + blen);
                else if (btype == B_DRAFT_TOKENS) tokens_block.assign(payload.begin() + off, payload.begin() + off + blen);
                else if (btype == B_VOCAB_FP) {
                    if (blen != 12) { parse_ok = false; break; }
                    vocab_block.assign(payload.begin() + off, payload.begin() + off + blen);
                    std::fprintf(stderr, "  vocab block bytes: %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x\n",
                                 vocab_block[0], vocab_block[1], vocab_block[2], vocab_block[3],
                                 vocab_block[4], vocab_block[5], vocab_block[6], vocab_block[7],
                                 vocab_block[8], vocab_block[9], vocab_block[10], vocab_block[11]);
                }
                else if (btype == B_GENERATE) {
                    if (blen != 4) { parse_ok = false; break; }
                    generate_req = get_u32(payload.data() + off);
                }
                else if (btype == 2 || btype == 3 || btype == 7) {
                    // committed top-k / selected logprobs / engine name:
                    // informational for the native scorer (greedy verify
                    // consumes token ids + the vocabulary identity only)
                }
                else { parse_ok = false; break; }
                off += blen;
            }
            if (!parse_ok) { std::fprintf(stderr, "sf1_verify: block parse failed\n"); break; }

            if (!prompt_block.empty()) {
                if (prompt_block.size() < 4) { std::fprintf(stderr, "sf1_verify: prompt block truncated\n"); break; }
                uint32_t n = get_u32(prompt_block.data());
                if (prompt_block.size() != size_t(4) + size_t(4) * n) { std::fprintf(stderr, "sf1_verify: prompt block count mismatch\n"); break; }
                committed.clear();
                for (uint32_t i = 0; i < n; i++) committed.push_back(get_u32(prompt_block.data() + 4 + 4 * i));
                // a fresh prompt frame is a fresh session: drop KV so the
                // catch-up re-feeds the whole committed prefix next step
                llama_memory_seq_rm(mem, 0, -1, -1);
                kv_end = 0;
                continue;  // prompt frame carries no verdict
            }

            // benchmark baseline: greedy-generate generate_req tokens from
            // the session context — the SAME engine the composed arm
            // verifies against, so parity is same-build
            if (generate_req > 0) {
                if (committed.empty()) {
                    // no B_PROMPT: the uncached-feed loop runs zero times,
                    // last_idx stays -1 and llama_get_logits_ith(ctx, -1) is UB
                    std::fprintf(stderr, "sf1_verify: B_GENERATE before B_PROMPT\n");
                    session_ok = false;
                    break;
                }
                std::vector<int> generated;
                int next_tok = -1;
                while ((int)generated.size() < (int)generate_req) {
                    // feed uncached committed tokens (logits on the last
                    // entry only — it predicts the next token)
                    llama_batch_ext *batch = llama_batch_ext_init(ctx);
                    std::vector<llama_pos> gpos;
                    gpos.reserve(committed.size() - kv_end);
                    int32_t last_idx = -1;
                    for (size_t i = kv_end; i < committed.size(); i++) {
                        int32_t bidx = llama_batch_ext_add_token(batch, 0, committed[i]);
                        gpos.push_back(llama_pos(i));
                        llama_batch_ext_set_pos(batch, bidx, gpos.data() + gpos.size() - 1);
                        last_idx = bidx;
                    }
                    if (last_idx < 0) {
                        // nothing to feed (e.g. a 0-token prompt block): an
                        // empty decode would make get_logits_ith(-1) UB
                        llama_batch_ext_free(batch);
                        std::fprintf(stderr, "sf1_verify: no uncached token to decode\n");
                        session_ok = false;
                        break;
                    }
                    if (next_tok >= 0) {
                        // the previously generated token is already part of
                        // committed; nothing extra to add
                    }
                    llama_batch_ext_set_output_logits(batch, last_idx, true);
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                        llama_batch_ext_free(batch);
                        std::fprintf(stderr, "sf1_verify: generate decode failed\n");
                        session_ok = false;
                        break;
                    }
                    llama_batch_ext_free(batch);
                    float *row = llama_get_logits_ith(ctx, last_idx);
                    next_tok = argmax(row, n_vocab);
                    generated.push_back(next_tok);
                    committed.push_back(next_tok);
                    kv_end = committed.size() - 1;  // keep last committed uncached
                    if (llama_memory_seq_rm(mem, 0, llama_pos(kv_end), -1)) {
                        // kept [0, kv_end)
                    } else {
                        llama_memory_seq_rm(mem, 0, -1, -1);
                        kv_end = 0;
                    }
                }
                std::vector<uint8_t> gen;  // value only: the head goes on gpayload
                put_u32(gen, uint32_t(generated.size()));
                for (int t : generated) put_u32(gen, uint32_t(t));
                std::vector<uint8_t> gpayload;
                put_block_head(gpayload, B_VOCAB_FP, 12);
                put_u32(gpayload, uint32_t(vocab_echo));
                put_u64(gpayload, fp_echo);
                put_block_head(gpayload, B_GENERATED, uint32_t(gen.size()));
                gpayload.insert(gpayload.end(), gen.begin(), gen.end());
                if (!send_frame(fd, h.step_id, gpayload)) { session_ok = false; break; }
                continue;
            }

            if (tokens_block.size() < 4 || vocab_block.empty() || vocab_block.size() != 12) { std::fprintf(stderr, "sf1_verify: step missing tokens or vocab block\n"); break; }
            uint32_t n_tok = get_u32(tokens_block.data());
            if (n_tok == 0 || tokens_block.size() != size_t(4) + size_t(4) * n_tok) { std::fprintf(stderr, "sf1_verify: token block malformed\n"); break; }
            std::vector<llama_token> drafted(n_tok);
            for (uint32_t i = 0; i < n_tok; i++) drafted[i] = llama_token(get_u32(tokens_block.data() + 4 + 4 * i));
            uint64_t their_fp = 0;
            std::memcpy(&their_fp, vocab_block.data() + 4, 8);
            if (their_fp != fp_echo) {
                std::fprintf(stderr, "sf1_verify: vocab fingerprint mismatch: their %016llx vs echo %016llx\n",
                             (unsigned long long)their_fp, (unsigned long long)fp_echo);
                session_ok = false;
                break;
            }

            // batched verify: one llama_process call per step.
            // KV invariant: it holds committed[0 .. kv_end) with
            // kv_end == committed.size() - 1 (the last committed token
            // is never cached, so its logits stay computable — it
            // predicts the target for drafted slot 0).
            const size_t k = drafted.size();
            const size_t n = committed.size();
            if (n == 0 || kv_end > n - 1) {
                std::fprintf(stderr, "sf1_verify: session state invariant broken\n");
                session_ok = false;
                break;
            }
            // ext batch API (the modern path): set_pos stores a
            // pointer, so positions is reserved up front and never
            // reallocated after the first add_token
            llama_batch_ext *batch = llama_batch_ext_init(ctx);
            std::vector<llama_pos> positions;
            positions.reserve(n - kv_end + k);
            std::vector<int32_t> logit_idx;
            for (size_t i = kv_end; i < n; i++) {  // CatchUp + working token
                int32_t idx = llama_batch_ext_add_token(batch, 0, committed[i]);
                positions.push_back(llama_pos(i));
                llama_batch_ext_set_pos(batch, idx, positions.data() + positions.size() - 1);
                if (i == n - 1) {  // predicts the target for drafted slot 0
                    llama_batch_ext_set_output_logits(batch, idx, true);
                    logit_idx.push_back(idx);
                }
            }
            for (size_t i = 0; i < k; i++) {  // drafted[i] predicts slot i+1; last predicts the bonus
                int32_t idx = llama_batch_ext_add_token(batch, 0, drafted[i]);
                positions.push_back(llama_pos(int(n) + int(i)));
                llama_batch_ext_set_pos(batch, idx, positions.data() + positions.size() - 1);
                llama_batch_ext_set_output_logits(batch, idx, true);
                logit_idx.push_back(idx);
            }
            int32_t prc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            llama_batch_ext_free(batch);
            if (prc != 0) {
                std::fprintf(stderr,
                    "sf1_verify: llama_process rc=%d kv_end=%zu n=%zu k=%zu\n",
                    prc, kv_end, n, k);
                session_ok = false;
                break;
            }

            // one argmax per logits row: logit_idx[j] predicts the
            // target token for drafted slot j (slots 0..k-1) and
            // logit_idx[k] predicts the bonus
            std::vector<int> target(k + 1);
            for (size_t j = 0; j <= k; j++) {
                float *row = llama_get_logits_ith(ctx, logit_idx[j]);
                target[j] = argmax(row, n_vocab);
            }

            uint32_t n_accept = 0;
            while (n_accept < k && drafted[n_accept] == uint32_t(target[n_accept])) n_accept++;
            uint32_t bonus = uint32_t(target[n_accept]);
            {
                std::fprintf(stderr, "sf1_verify: step %llu n=%zu n_accept=%u drafted=[",
                             (unsigned long long)h.step_id, n, n_accept);
                for (size_t i = 0; i < k; i++) std::fprintf(stderr, "%s%d", i ? "," : "", (int)drafted[i]);
                std::fprintf(stderr, "] target=[");
                for (size_t i = 0; i <= k; i++) std::fprintf(stderr, "%s%d", i ? "," : "", target[i]);
                std::fprintf(stderr, "] bonus=%u kv_end=%zu\n", bonus, kv_end);
            }

            // committed grows by n_accept + bonus; KV then holds
            // [0, new_size - 1) — drop everything from the new last
            // committed position onward. If the memory refuses the
            // partial removal, clear the whole sequence instead: the
            // next step re-feeds every committed token inside its
            // single forward, so correctness never depends on KV reuse.
            size_t new_size = n + n_accept + 1;
            if (llama_memory_seq_rm(mem, 0, llama_pos(new_size - 1), -1)) {
                kv_end = new_size - 1;
            } else {
                std::fprintf(stderr, "sf1_verify: partial seq_rm refused, clearing sequence\n");
                llama_memory_seq_rm(mem, 0, -1, -1);
                kv_end = 0;
            }
            committed.resize(new_size);
            for (uint32_t i = 0; i < n_accept; i++) committed[n + i] = drafted[i];
            committed[new_size - 1] = llama_token(bonus);

            // verdict frame: vocab block + verdict block
            std::vector<uint8_t> verdict;
            verdict.push_back(uint8_t(n_accept));
            put_u32(verdict, bonus);
            put_u32(verdict, NO_TOKEN);
            double nan = std::numeric_limits<double>::quiet_NaN();
            for (int i = 0; i < 8; i++) verdict.push_back(uint8_t(((const uint8_t *)&nan)[i]));
            std::vector<uint8_t> vpayload;
            put_block_head(vpayload, B_VOCAB_FP, 12);
            put_u32(vpayload, uint32_t(vocab_echo));
            put_u64(vpayload, fp_echo);
            put_block_head(vpayload, B_VERDICT, uint32_t(verdict.size()));
            vpayload.insert(vpayload.end(), verdict.begin(), verdict.end());
            if (!send_frame(fd, h.step_id, vpayload)) {
                session_ok = false;
                break;
            }
        }
        ::close(fd);
    }
}
