// ls-worker-strata-q4: LayerSplice LSP1 managed-decode worker for Strata Q4Lite
// (.strata packs + PLE-Q8/Q4 engrams + in-worker DFlash2 Tree8 single-graph CUDA
// Graph speculation).
//
// Wire contract (frozen LSP1 ABI v1, layer-splice/ABI.md):
//   * Accepts token records [1,S] u32 (prefill / plain decode) -> argmax [1,1] u32.
//   * Accepts LSP1_MANAGED {anchor, K} -> emits [1,emit,1] u32 (LSP1_MANAGED_DONE,
//     optional inline UTF-8 pieces via LSP1_HAS_PIECES, EOG packed at LSP1_EOG_SHIFT)
//     followed by [1,LSP1_MANAGED_STATS,1] u32 {offered, accepted, rows, draft_us,
//     verify_us, commit_us}.
//   * Accepts LSP1_COMMIT (LSP1_RESET or UINT32_MAX resets KV/GDN/PLE/DFlash2 state
//     at request boundaries).
//   * Answers LSP1_ROOT_{SNAP,RESTORE,DROP} with status 9 (unsupported).
//   * Warms CUDA graphs and locks/pre-faults the PLE table in RAM before writing
//     --ready-file so the first served request runs warm with zero cold-paging.
//   * --capabilities prints the composable capability manifest and exits.
//
// Builds cleanly without the Strata Q4Lite SDK (protocol-only stub answering
// --capabilities); linking against libq4lite_gpu.a + libq4lite_core.a enables
// LS_STRATA_Q4_ENGINE=1.

#include "lsp1.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(__has_include)
#  if __has_include("q4_engine.hpp") && __has_include("q4_dflash2_bw.hpp") && __has_include(<cuda_runtime.h>)
#    define LS_STRATA_Q4_ENGINE 1
#    include <cuda_runtime.h>
#    include "strata/core/q4_arch_switch.hpp"
#    include "strata/core/vmm.hpp"
#    include "strata/kernels/ngram.hpp"
#    include "strata/platform/memory.hpp"
#    include "strata/q4lite/q4_file.hpp"
#    include "strata/spec/suffix_drafter.hpp"
#    include "q4_bw.hpp"
#    include "q4_dflash2_bw.hpp"
#    include "q4_elastic.hpp"
#    include "q4_engine.hpp"
#    include "q4_kv_elastic.hpp"
#    include "q4_model.hpp"
#    include "q4_mtp_reserve.hpp"
#    include "q4_tier.hpp"
#  endif
#endif
#ifndef LS_STRATA_Q4_ENGINE
#  define LS_STRATA_Q4_ENGINE 0
#endif

static void die(const char * msg) {
    fprintf(stderr, "ls-worker-strata-q4: %s\n", msg);
    exit(1);
}

static void print_capabilities() {
#if LS_STRATA_Q4_ENGINE
    const bool eng = true;
#else
    const bool eng = false;
#endif
    printf("engine=strata\n");
    printf("abi=lsp1.1\n");
    printf("family=qwen4exp\n");
    printf("engine_bind=%s\n", eng ? "linked (q4lite)" : "none (protocol-only build)");
    printf("cap=layer_range %s\n",        eng ? "supported (monolith 0:40)" : "stub");
    printf("cap=embed %s\n",              eng ? "supported (--first)" : "stub");
    printf("cap=lm_head %s\n",            eng ? "supported (--last)" : "stub");
    printf("cap=sample %s\n",             "argmax (strictly-greater, ties keep lowest index)");
    printf("cap=routed_experts %s\n",     eng ? "supported (VRAM-resident Compact tier)" : "stub");
    printf("cap=draft %s\n",              eng ? "supported (in-worker DFlash2 Tree8 CUDA Graph; receipt receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json)" : "stub");
    printf("cap=verify %s\n",             eng ? "supported (exact NS=3 m16n8k32 verify widths 2..8)" : "stub");
    printf("cap=commit_trim %s\n",        eng ? "supported (on-GPU atomic tree commit + RESET)" : "stub");
    printf("cap=pieces %s\n",             "supported (inline LSP1_HAS_PIECES with --tokenizer)");
    printf("wire=tokens [1,S] u32; argmax [1,1] u32; managed [1,emit,1] u32 + stats [1,6,1] u32\n");
}

// ------------------------------------------------------------------ PieceTable
// Minimal, dependency-free HuggingFace ByteLevel-BPE tokenizer.json decoder
// for inline LSP1_HAS_PIECES streaming (zero HTTP detokenize round-trips during
// SSE decode).
struct PieceTable {
    std::vector<std::string> pieces;
    bool loaded = false;

    static void build_byte_decoder(int rev[512]) {
        for (int i = 0; i < 512; ++i) rev[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) rev[b] = b;
            else rev[256 + n++] = b;
        }
    }

    static std::string decode_byte_level(const std::string & s, const int rev[512]) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp = 0;
            unsigned char c0 = static_cast<unsigned char>(s[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
                cp = ((c0 & 0x07u) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                out.push_back(s[i++]);
                continue;
            }
            if (cp < 512 && rev[cp] >= 0) {
                out.push_back(static_cast<char>(rev[cp]));
            } else {
                // Keep non-table codepoint as UTF-8
                if (cp < 0x80) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else if (cp < 0x10000) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
            }
        }
        return out;
    }

    static bool parse_json_string(const std::string & src, size_t & p, std::string & out) {
        if (p >= src.size() || src[p] != '"') return false;
        ++p;
        out.clear();
        auto hex4 = [&](uint32_t & val) -> bool {
            if (p + 4 > src.size()) return false;
            val = 0;
            for (int k = 0; k < 4; ++k) {
                char ch = src[p++];
                val <<= 4;
                if (ch >= '0' && ch <= '9') val |= static_cast<uint32_t>(ch - '0');
                else if (ch >= 'a' && ch <= 'f') val |= static_cast<uint32_t>(ch - 'a' + 10);
                else if (ch >= 'A' && ch <= 'F') val |= static_cast<uint32_t>(ch - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto append_utf8 = [&](uint32_t cp) {
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        };
        while (p < src.size()) {
            char c = src[p++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= src.size()) return false;
            char esc = src[p++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 2 <= src.size() && src[p] == '\\' && src[p + 1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                    append_utf8(cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    static void skip_ws(const std::string & s, size_t & p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }

    bool load_tokenizer_json(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (src.empty()) return false;

        int rev[512];
        build_byte_decoder(rev);

        // Locate "vocab": { ... }
        const size_t vpos = src.find("\"vocab\"");
        if (vpos == std::string::npos) return false;
        size_t p = src.find('{', vpos + 7);
        if (p == std::string::npos) return false;
        ++p;
        pieces.clear();
        pieces.reserve(262144);
        std::string key;
        while (p < src.size()) {
            skip_ws(src, p);
            if (p >= src.size() || src[p] == '}') { ++p; break; }
            if (src[p] == ',') { ++p; continue; }
            if (!parse_json_string(src, p, key)) return false;
            skip_ws(src, p);
            if (p >= src.size() || src[p] != ':') return false;
            ++p;
            skip_ws(src, p);
            char * endp = nullptr;
            long id = std::strtol(src.c_str() + p, &endp, 10);
            if (endp == src.c_str() + p || id < 0) return false;
            p = static_cast<size_t>(endp - src.c_str());
            if (static_cast<size_t>(id) >= pieces.size()) pieces.resize(static_cast<size_t>(id) + 1);
            pieces[static_cast<size_t>(id)] = decode_byte_level(key, rev);
        }

        // Also parse "added_tokens": [ { "id": ..., "content": ... }, ... ]
        const size_t apos = src.find("\"added_tokens\"");
        if (apos != std::string::npos) {
            size_t q = src.find('[', apos + 14);
            if (q != std::string::npos) {
                ++q;
                while (q < src.size()) {
                    skip_ws(src, q);
                    if (q >= src.size() || src[q] == ']') break;
                    if (src[q] == ',') { ++q; continue; }
                    if (src[q] != '{') break;
                    ++q;
                    long aid = -1;
                    std::string content;
                    int depth = 1;
                    while (q < src.size() && depth > 0) {
                        skip_ws(src, q);
                        if (q >= src.size()) break;
                        if (src[q] == '}') { --depth; ++q; break; }
                        if (src[q] == ',') { ++q; continue; }
                        std::string fk;
                        if (!parse_json_string(src, q, fk)) break;
                        skip_ws(src, q);
                        if (q >= src.size() || src[q] != ':') break;
                        ++q;
                        skip_ws(src, q);
                        if (fk == "id") {
                            char * ep = nullptr;
                            aid = std::strtol(src.c_str() + q, &ep, 10);
                            q = static_cast<size_t>(ep - src.c_str());
                        } else if (fk == "content") {
                            parse_json_string(src, q, content);
                        } else if (src[q] == '"') {
                            std::string dummy;
                            parse_json_string(src, q, dummy);
                        } else {
                            while (q < src.size() && src[q] != ',' && src[q] != '}') ++q;
                        }
                    }
                    if (aid >= 0) {
                        if (static_cast<size_t>(aid) >= pieces.size()) pieces.resize(static_cast<size_t>(aid) + 1);
                        pieces[static_cast<size_t>(aid)] = content;
                    }
                }
            }
        }
        loaded = !pieces.empty();
        return loaded;
    }

    const std::string * get(uint32_t id) const {
        if (!loaded || id >= pieces.size()) return nullptr;
        return &pieces[id];
    }
};

[[maybe_unused]] static void produce_tokens(lsp1_channel * out, const uint32_t * ids, uint32_t n,
                           uint32_t flags, bool end, const PieceTable & pt) {
    constexpr uint32_t stride = 1 + LSP1_PIECE_BYTES / 4;
    constexpr uint32_t width = 1 + stride;
    uint32_t shape[3] = { 1, n, 1 };
    flags &= ~LSP1_END_OF_SESSION;
    if ((flags & LSP1_WANT_PIECES) && pt.loaded && n <= 16 &&
        static_cast<uint64_t>(n) * width * 4 <= lsp1_channel_capacity(out)) {
        uint32_t packet[16 * width];
        std::memcpy(packet, ids, n * 4);
        bool ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            const std::string * pc = pt.get(ids[i]);
            if (!pc || pc->size() > LSP1_PIECE_BYTES) { ok = false; break; }
            uint32_t * slot = packet + n + i * stride;
            char * data = reinterpret_cast<char *>(slot + 1);
            slot[0] = static_cast<uint32_t>(pc->size());
            std::memcpy(data, pc->data(), pc->size());
            if (pc->size() < LSP1_PIECE_BYTES)
                std::memset(data + pc->size(), 0, LSP1_PIECE_BYTES - pc->size());
        }
        if (ok) {
            shape[2] = width;
            lsp1_produce(out, packet, static_cast<uint64_t>(n) * width * 4, shape, flags | LSP1_HAS_PIECES, end);
            return;
        }
    }
    lsp1_produce(out, ids, static_cast<uint64_t>(n) * 4, shape, flags, end);
}

[[maybe_unused]] static std::vector<int32_t> parse_csv_ids(const char * s) {
    std::vector<int32_t> out;
    if (!s || !s[0]) return out;
    const char * p = s;
    while (*p) {
        char * e = nullptr;
        long v = std::strtol(p, &e, 10);
        if (e == p) break;
        out.push_back(static_cast<int32_t>(v));
        p = e;
        if (*p == ',') ++p;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

[[maybe_unused]] static std::string auto_find_sibling(const std::string & model_path,
                                     const std::vector<std::string> & patterns) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<fs::path> entries;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec)) entries.push_back(e.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const auto & pat : patterns) {
        for (const auto & p : entries) {
            std::string name = p.filename().string();
            std::string lower = name;
            for (char & c : lower) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (lower.find(pat) != std::string::npos) return p.string();
        }
    }
    return "";
}

[[maybe_unused]] static void write_ready_atomic(const std::string & path) {
    if (path.empty()) return;
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (!f) die("cannot write ready file");
    fputc('1', f);
    fclose(f);
    if (rename(tmp.c_str(), path.c_str()) != 0) die("cannot rename ready file");
}

#if LS_STRATA_Q4_ENGINE
static bool parse_opts_and_run(int argc, char ** argv) {
    using namespace strata::q4lite;

    std::string model_path, ple_path, draft_path, tok_path;
    std::string session, chan_in, chan_out, ready_file, report_path;
    std::string ple_io = "ram";
    std::string eog_csv = "248044,248046";
    int device = 0;
    int max_ctx = 262144;
    int max_tokens = 1024;
    int tree_n = 8;
    float draft_conf = -1.0f;
    uint64_t vram_reserve_mb = 4000;
    bool vram_reserve_set = false;
    bool no_draft = false;
    bool no_warmup = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) die(k);
            return argv[++i];
        };
        if      (a == "--capabilities") { print_capabilities(); return true; }
        else if (a == "--model") model_path = need("--model");
        else if (a == "--ple-gguf") ple_path = need("--ple-gguf");
        else if (a == "--draft-model" || a == "--dflash2") draft_path = need("--draft-model");
        else if (a == "--no-draft") no_draft = true;
        else if (a == "--no-warmup") no_warmup = true;
        else if (a == "--tokenizer") tok_path = need("--tokenizer");
        else if (a == "--session") session = need("--session");
        else if (a == "--chan-in") chan_in = need("--chan-in");
        else if (a == "--chan-out") chan_out = need("--chan-out");
        else if (a == "--ready-file") ready_file = need("--ready-file");
        else if (a == "--report") report_path = need("--report");
        else if (a == "--layers" || a == "--parts") { (void)need(a.c_str()); }
        else if (a == "--first" || a == "--last") { /* monolith whole-model */ }
        else if (a == "--gpu" || a == "--device") device = std::atoi(need(a.c_str()));
        else if (a == "--max-ctx" || a == "--max-context" || a == "--n-ctx") max_ctx = std::atoi(need(a.c_str()));
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--tree") tree_n = std::max(2, std::min(16, std::atoi(need("--tree"))));
        else if (a == "--draft-conf") draft_conf = static_cast<float>(std::atof(need("--draft-conf")));
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") {
            vram_reserve_mb = static_cast<uint64_t>(std::atoll(need(a.c_str())));
            vram_reserve_set = true;
        }
        else if (a == "--ple-io") ple_io = need("--ple-io");
        else if (a == "--eog") eog_csv = need("--eog");
        else if (a == "--draft-spec") {
            std::string ds = need("--draft-spec");
            if (ds == "off" || ds == "none") no_draft = true;
        }
        else {
            fprintf(stderr, "ls-worker-strata-q4: ignoring unknown arg %s\n", a.c_str());
        }
    }

    if (model_path.empty() || session.empty() || chan_in.empty() || chan_out.empty())
        die("usage: ls-worker-strata-q4 --model PACK.strata --session S --chan-in IN --chan-out OUT [--ple-gguf PLE] [--draft-model DF2] [--tokenizer TOK.json] [--no-draft] [--ready-file F]");

    // Auto-discover sibling PLE and DFlash2 assets when not explicitly supplied.
    if (ple_path.empty()) {
        if (const char * ep = std::getenv("LS_STRATA_PLE_GGUF"); ep && ep[0]) ple_path = ep;
        else ple_path = auto_find_sibling(model_path, {"ple-q8_0.gguf", "ple-q8.gguf", "ple-q4.gguf", "ple"});
    }
    if (!no_draft && draft_path.empty()) {
        if (const char * ed = std::getenv("LS_STRATA_Q4_DRAFT"); ed && ed[0]) draft_path = ed;
        else draft_path = auto_find_sibling(model_path, {"dflash2-q8", "dflash2_q8", "dflash2"});
    }
    if (tok_path.empty()) {
        if (const char * et = std::getenv("LS_STRATA_TOKENIZER"); et && et[0]) tok_path = et;
        else tok_path = auto_find_sibling(model_path, {"tokenizer.json"});
    }

    PieceTable pt;
    if (!tok_path.empty()) {
        if (pt.load_tokenizer_json(tok_path)) {
            fprintf(stderr, "ls-worker-strata-q4: loaded %zu inline pieces from %s\n",
                    pt.pieces.size(), tok_path.c_str());
        } else {
            fprintf(stderr, "ls-worker-strata-q4: warning: failed to load tokenizer %s\n", tok_path.c_str());
        }
    }

    const std::vector<int32_t> eog_ids = parse_csv_ids(eog_csv.c_str());
    auto is_eog = [&](int32_t tok) -> bool {
        return std::binary_search(eog_ids.begin(), eog_ids.end(), tok);
    };
    auto eog_at = [&](const uint32_t * toks, uint32_t n) -> uint32_t {
        for (uint32_t i = 0; i < n; ++i)
            if (is_eog(static_cast<int32_t>(toks[i])))
                return static_cast<uint32_t>(i + 1) << LSP1_EOG_SHIFT;
        return 0u;
    };

    // Query device profile early (activates sm_86 RTX 3090 default-ON + EXACT NS=3 automatically!)
    if (cudaSetDevice(device) != cudaSuccess) die("cudaSetDevice failed");
    const auto & bwp = bw::device_profile(device);
    strata::spec::SuffixDrafter::set_v2_default(bwp.enabled);

    std::string err;
    Q4File f;
    if (!f.open(model_path, err)) die(("open model: " + err).c_str());

    const bool want_df2 = !no_draft && !draft_path.empty();
    if (!vram_reserve_set) {
        vram_reserve_mb = want_df2 ? 4000 : 2048;
    }

    uint64_t total0 = 0;
    bool integrated = false;
    (void)q4_free_device_bytes(device, &total0, &integrated);
    const int el_mode = (!integrated && strata::core::vmm_available()) ? 1 : 0;

    GpuModel model;
    LoadOptions lo;
    lo.device = device;
    lo.load_experts = false;
    lo.embed_on_host = false;
    if (!model.load(f, lo, err)) die(("model load: " + err).c_str());

    // Open PLE table initially (will upgrade to locked/faulted RAM after experts load)
    strata::kernels::PleTable ple;
    bool has_ple = !ple_path.empty();
    if (has_ple) {
        strata::kernels::PleIoOptions pio;
        if (!ple.open(ple_path, err, pio)) die(("ple open: " + err).c_str());
    }

    EngineOptions eo;
    eo.max_tokens = max_tokens;
    eo.max_ctx = max_ctx;
    eo.kv_format = 0;
    eo.device = device;
    eo.warm_df2_windows = want_df2;
    eo.logits_rows = 16;
    eo.slots = 1;
    KvElastic kv_el;
    if (el_mode) eo.kv_elastic = &kv_el;

    Q4Engine eng;
    if (!eng.init(model, eo, has_ple ? &ple : nullptr, err)) die(("engine init: " + err).c_str());

    ElasticExperts el_experts;
    if (el_mode == 1) {
        ElasticOptions eopt;
        eopt.floor_bytes = vram_reserve_mb * (1ull << 20);
        eopt.path = model_path;
        eopt.swaps_per_round = 0;
        eopt.kv_reserve_bytes = kv_el.full_bytes_total() > kv_el.mapped_bytes()
                                    ? kv_el.full_bytes_total() - kv_el.mapped_bytes() : 0;
        const uint64_t phys = strata::platform::total_physical_memory();
        eopt.ram_budget_bytes = phys > (10ull << 30) ? phys - (10ull << 30) : 0;
        if (!el_experts.init(f, model, eopt, err)) die(("elastic experts: " + err).c_str());
        kv_el.set_source(&el_experts);
        if (!model.build_packed_s8(eopt.floor_bytes, err)) die(("pack s8: " + err).c_str());
        if (!model.build_bw_vhead(eopt.floor_bytes, err)) die(("bw vhead: " + err).c_str());
    } else {
        const uint64_t freeb = q4_free_device_bytes(device);
        const uint64_t reserve = vram_reserve_mb * (1ull << 20);
        ExpertPlan plan;
        plan.vram_budget = freeb > reserve ? freeb - reserve : 0;
        if (!model.load_experts(f, plan, err)) die(("load experts: " + err).c_str());
        if (!model.build_packed_s8(reserve, err)) die(("pack s8: " + err).c_str());
        if (!model.build_bw_vhead(reserve, err)) die(("bw vhead: " + err).c_str());
    }

    fprintf(stderr, "ls-worker-strata-q4: experts %d VRAM (%.2f GiB), %d host (%.2f GiB), bw=%d exact=%d\n",
            model.experts_vram, model.expert_vram_bytes / 1073741824.0,
            model.experts_host, model.expert_host_bytes / 1073741824.0,
            bwp.enabled ? 1 : 0, bwp.exact ? 1 : 0);

    // Upgrade PLE table to pre-faulted, RAM-locked mapping (zero cold-paging illusion!)
    if (has_ple && ple_io != "direct") {
        const uint64_t need = ple.table_bytes();
        strata::kernels::PleIoOptions rio;
        rio.mode = strata::kernels::PleIo::Mmap;
        rio.lock = (ple_io != "mmap");
        ple.close();
        std::string perr;
        if (ple.open(ple_path, perr, rio)) {
            fprintf(stderr, "ls-worker-strata-q4: PLE table %s in RAM (%.2f GiB)\n",
                    ple.locked() ? "locked+faulted" : "mapped+faulted", need / 1073741824.0);
        } else {
            fprintf(stderr, "ls-worker-strata-q4: PLE RAM lock fallback (%s), trying mmap\n", perr.c_str());
            ple.close();
            rio.lock = false;
            if (!ple.open(ple_path, perr, rio)) {
                strata::kernels::PleIoOptions dio;
                if (!ple.open(ple_path, err, dio)) die(("ple reopen: " + err).c_str());
            }
        }
    }

    Q4Dflash2 df2;
    Q4Dflash2Runner df2_runner;
    bool use_df2 = want_df2;
    const float dflt_conf = (bwp.sku == bw::BwSku::Rtx3090Class && tree_n <= 8) ? 0.95f : 0.35f;
    const float eff_draft_conf = (draft_conf >= 0.0f) ? draft_conf : dflt_conf;
    if (use_df2) {
        if (!df2.load(draft_path, device, err)) die(("dflash2 load: " + err).c_str());
        if (!df2.init(model, eng.stream(), err)) die(("dflash2 init: " + err).c_str());
        if (!df2_runner.init(eng, df2, err)) die(("dflash2 runner init: " + err).c_str());
        fprintf(stderr, "ls-worker-strata-q4: %s (tree_n=%d, draft_conf=%.2f, win7=%d, win8=%d)\n",
                df2.report().c_str(), tree_n, eff_draft_conf,
                eng.window_ok(7) ? 1 : 0, eng.window_ok(8) ? 1 : 0);
    } else {
        fprintf(stderr, "ls-worker-strata-q4: plain decode mode (no drafter)\n");
    }

    // Warm CUDA Graphs (N=1 plain and N=tree_n DFlash2) BEFORE signalling ready!
    if (!no_warmup) {
        const int warm_prompt[8] = {248045, 8678, 198, 24342, 286, 4879, 369, 716};
        if (use_df2) {
            int first_tok = 0;
            double pf_ms = 0.0;
            if (!df2_runner.prefill(eng, df2, warm_prompt, 8, first_tok, pf_ms, err))
                die(("warmup prefill: " + err).c_str());
            df2_runner.begin_greedy(eng, first_tok, tree_n, eff_draft_conf);
            int cur = first_tok;
            for (int r = 0; r < 3; ++r) {
                int out_t[16] = {};
                int out_n = 0, out_off = 0, out_rows = 0;
                uint32_t du = 0, vu = 0;
                if (!df2_runner.step_greedy(eng, df2, cur, tree_n - 1, out_t, out_n, out_off, out_rows, du, vu, err))
                    die(("warmup df2 step: " + err).c_str());
                cur = out_t[out_n - 1];
            }
            // Also warm N=1 plain decode graph inside the DFlash2 session (for k=0 steps).
            for (int r = 0; r < 3; ++r) {
                int out_t[16] = {};
                int out_n = 0, out_off = 0, out_rows = 0;
                uint32_t du = 0, vu = 0;
                if (!df2_runner.step_greedy(eng, df2, cur, 0, out_t, out_n, out_off, out_rows, du, vu, err))
                    die(("warmup plain step: " + err).c_str());
                cur = out_t[0];
            }
            eng.reset();
            df2.reset(eng.stream());
            df2_runner.reset_suffix(eng.stream());
            df2_runner.reset_greedy();
            cudaStreamSynchronize(eng.stream());
        } else {
            eng.reset();
            int tok = 0;
            if (!eng.forward(warm_prompt, 8, 1, nullptr, err, &tok))
                die(("warmup plain prefill: " + err).c_str());
            for (int r = 0; r < 3; ++r) {
                if (!eng.forward(&tok, 1, 1, nullptr, err, &tok))
                    die(("warmup plain decode: " + err).c_str());
            }
            eng.reset();
            cudaStreamSynchronize(eng.stream());
        }
        fprintf(stderr, "ls-worker-strata-q4: CUDA graphs + warm PLE ready\n");
    }

    // Attach LSP1 channels created by splice-core
    char in_path[LSP1_PATH_MAX], out_path[LSP1_PATH_MAX];
    lsp1_channel_path(in_path, session.c_str(), chan_in.c_str());
    lsp1_channel_path(out_path, session.c_str(), chan_out.c_str());
    lsp1_channel * in = lsp1_channel_open(in_path, false, 60.0);
    if (!in) die("cannot open chan-in");
    lsp1_channel * out = lsp1_channel_open(out_path, false, 60.0);
    if (!out) die("cannot open chan-out");

    write_ready_atomic(ready_file);
    fprintf(stderr, "ls-worker-strata-q4: serving session=%s in=%s out=%s\n",
            session.c_str(), chan_in.c_str(), chan_out.c_str());

    std::vector<uint8_t> buf(lsp1_channel_capacity(in));
    bool in_request = false;
    uint64_t total_reqs = 0, total_rounds = 0, total_offered = 0, total_accepted = 0;

    for (;;) {
        uint32_t shape[3] = {}, flags = 0;
        if (buf.size() < lsp1_channel_capacity(in)) buf.resize(lsp1_channel_capacity(in));
        int rc = lsp1_consume(in, buf.data(), buf.size(), shape, &flags, 3600.0);
        if (rc <= 0) die("consume timeout/error");
        const bool pending_end = (flags & LSP1_END_OF_SESSION) != 0;

        if (flags & LSP1_COMMIT) {
            const uint32_t n_trim = *reinterpret_cast<const uint32_t *>(buf.data());
            if ((flags & LSP1_RESET) || n_trim == UINT32_MAX) {
                eng.reset();
                if (use_df2) {
                    df2.reset(eng.stream());
                    df2_runner.reset_suffix(eng.stream());
                    df2_runner.reset_greedy();
                }
                in_request = false;
            }
            if (pending_end) break;
            continue;
        }

        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
            const uint32_t reply[2] = { 9u, static_cast<uint32_t>(eng.pos()) };
            const uint32_t rshape[3] = { 1, 2, 1 };
            lsp1_produce(out, reply, sizeof(reply), rshape, 0, pending_end);
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_MANAGED) {
            const int32_t anchor = reinterpret_cast<const int32_t *>(buf.data())[0];
            const uint32_t K = reinterpret_cast<const uint32_t *>(buf.data())[1];
            uint32_t out_u32[16] = {};
            uint32_t emit = 1;
            uint32_t offered = 0, accepted = 0, rows = 1, draft_us = 0, verify_us = 0;
            if (use_df2) {
                int out_i32[16] = {};
                int n_out = 0, n_off = 0, n_rows = 1;
                if (!df2_runner.step_greedy(eng, df2, anchor, static_cast<int>(K),
                                            out_i32, n_out, n_off, n_rows, draft_us, verify_us, err))
                    die(("managed step failed: " + err).c_str());
                emit = static_cast<uint32_t>(n_out);
                for (uint32_t i = 0; i < emit; ++i) out_u32[i] = static_cast<uint32_t>(out_i32[i]);
                offered = static_cast<uint32_t>(n_off);
                accepted = emit > 0 ? emit - 1 : 0;
                rows = static_cast<uint32_t>(n_rows);
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                int next_tok = 0;
                if (!eng.forward(&anchor, 1, 1, nullptr, err, &next_tok))
                    die(("plain managed step failed: " + err).c_str());
                const auto t1 = std::chrono::steady_clock::now();
                out_u32[0] = static_cast<uint32_t>(next_tok);
                emit = 1;
                offered = 0;
                accepted = 0;
                rows = 1;
                verify_us = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            }
            total_rounds += 1;
            total_offered += offered;
            total_accepted += accepted;
            const uint32_t reply_flags = (flags & LSP1_WANT_PIECES) | LSP1_MANAGED_DONE | eog_at(out_u32, emit);
            produce_tokens(out, out_u32, emit, reply_flags, false, pt);
            const uint32_t stats[LSP1_MANAGED_STATS] = { offered, accepted, rows, draft_us, verify_us, 0u };
            const uint32_t sshape[3] = { 1, LSP1_MANAGED_STATS, 1 };
            lsp1_produce(out, stats, sizeof(stats), sshape, 0, pending_end);
            if (pending_end) break;
            continue;
        }

        // Plain token record: prefill (start of request) or single-token plain decode step.
        const int S = static_cast<int>(shape[1] ? shape[1] : shape[0]);
        if (S <= 0) die("empty token record");
        const int32_t * ids = reinterpret_cast<const int32_t *>(buf.data());
        int next_tok = 0;
        if (!in_request) {
            total_reqs += 1;
            if (use_df2) {
                double pf_ms = 0.0;
                if (!df2_runner.prefill(eng, df2, ids, S, next_tok, pf_ms, err))
                    die(("prefill failed: " + err).c_str());
                df2_runner.begin_greedy(eng, next_tok, tree_n, eff_draft_conf);
            } else {
                eng.reset();
                const int chunk = std::max(1, eng.opt.max_tokens);
                for (int off = 0; off < S; off += chunk) {
                    const int nb = std::min(chunk, S - off);
                    const bool last = (off + nb == S);
                    if (!last) eng.hint_next(ids + off + nb, std::min(chunk, S - (off + nb)));
                    if (!eng.forward(ids + off, nb, last ? 1 : 0, nullptr, err, last ? &next_tok : nullptr))
                        die(("plain prefill failed: " + err).c_str());
                }
            }
            in_request = true;
        } else {
            if (!eng.forward(ids, S, 1, nullptr, err, &next_tok))
                die(("plain decode failed: " + err).c_str());
        }
        const uint32_t tok_u32 = static_cast<uint32_t>(next_tok);
        const uint32_t reply_flags = (flags & ~(LSP1_END_OF_SESSION)) | eog_at(&tok_u32, 1);
        produce_tokens(out, &tok_u32, 1, reply_flags, pending_end, pt);
        if (pending_end) break;
    }

    if (!report_path.empty()) {
        FILE * rf = fopen(report_path.c_str(), "w");
        if (rf) {
            fprintf(rf, "{\"engine\":\"strata-q4\",\"requests\":%llu,\"rounds\":%llu,\"offered\":%llu,\"accepted\":%llu}\n",
                    (unsigned long long) total_reqs, (unsigned long long) total_rounds,
                    (unsigned long long) total_offered, (unsigned long long) total_accepted);
            fclose(rf);
        }
    }
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    return true;
}
#endif

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--capabilities") == 0) {
            print_capabilities();
            return 0;
        }
    }
#if LS_STRATA_Q4_ENGINE
    return parse_opts_and_run(argc, argv) ? 0 : 1;
#else
    die("built without Strata Q4Lite SDK (set STRATA_SRC and STRATA_Q4_BUILD)");
    return 1;
#endif
}
