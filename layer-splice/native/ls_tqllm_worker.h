// ls_tqllm_worker.h: the LSP1 record loop of ls-worker-tqllm over any FrameSource.
// No tqLLM or CUDA here, so test_tqllm_worker.cpp drives it with a fake source.
#pragma once

#include "lsp1.h"
#include "ls_tqllm_session.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace lstq {

[[noreturn]] inline void die(const char * what) {
    fprintf(stderr, "ls-worker-tqllm: %s\n", what);
    exit(70);
}

class FrameSource {
public:
    virtual ~FrameSource() = default;
    // The greedy id after each row of ids[0, n).
    virtual std::vector<uint32_t> ingest(const uint32_t * ids, int n) = 0;
    // COMMIT: drop the last n_trim rows. 0xFFFFFFFF starts the session over.
    virtual void trim(uint32_t n_trim) = 0;
    // The id that ends a generation.
    virtual uint32_t eos() const = 0;
    // The session state at the cursor as opaque bytes, and such bytes back into
    // a session that continues from them. A source that cannot do one of these
    // stops the worker.
    virtual std::vector<uint8_t> export_state() { die("this worker cannot export its state"); }
    virtual void import_state(const uint8_t *, size_t) { die("this worker cannot import a state"); }
};

struct Loop {
    lsp1_channel * in = nullptr;
    lsp1_channel * out = nullptr;
    FrameSource * source = nullptr;
    std::atomic<bool> resident{false};   // stay up across END_OF_SESSION
    bool pending_end = false;   // END_OF_SESSION seen, not answered yet
    double timeout_s = 600.0;
    std::vector<uint32_t> buf;
    lsp1_channel * kv_out = nullptr;    // EXPORT_KV: the session state goes here, then the worker exits
    lsp1_channel * kv_in = nullptr;     // the session state is read from here before the first record
};

struct Options {
    std::string model, session, chan_in, chan_out, chan_kv, chan_kv_in;
    uint32_t context = 4096;
};

constexpr const char * kUsage =
    "usage: ls-worker-tqllm --model NAME.tqfn --session ID --chan-in NAME --chan-out NAME"
    " [--context N] [--chan-kv NAME] [--chan-kv-in NAME]";

inline Options parse_options(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--model" && has) o.model = argv[++i];
        else if (a == "--session" && has) o.session = argv[++i];
        else if (a == "--chan-in" && has) o.chan_in = argv[++i];
        else if (a == "--chan-out" && has) o.chan_out = argv[++i];
        else if (a == "--chan-kv" && has) o.chan_kv = argv[++i];
        else if (a == "--chan-kv-in" && has) o.chan_kv_in = argv[++i];
        else if (a == "--context" && has) o.context = uint32_t(std::stoul(argv[++i]));
        else die(kUsage);
    }
    if (o.model.empty() || o.session.empty() || o.chan_in.empty() || o.chan_out.empty())
        die("--model, --session, --chan-in and --chan-out are required");
    return o;
}

// The other side creates every channel; the worker only opens them and waits for each.
inline void open_channels(Loop & loop, const Options & o) {
    char path[LSP1_PATH_MAX];
    const auto open = [&path, &o](const std::string & name) -> lsp1_channel * {
        if (!lsp1_channel_path(path, o.session.c_str(), name.c_str())) die("session channel path is too long");
        return lsp1_channel_open(path, false, 300.0);
    };
    loop.in = open(o.chan_in);
    loop.out = open(o.chan_out);
    if (!o.chan_kv.empty()) loop.kv_out = open(o.chan_kv);
    if (!o.chan_kv_in.empty()) loop.kv_in = open(o.chan_kv_in);
    if (!loop.in || !loop.out || (!o.chan_kv.empty() && !loop.kv_out) || (!o.chan_kv_in.empty() && !loop.kv_in))
        die("a session channel did not appear");
}

inline void close_channels(Loop & loop) {
    for (lsp1_channel * ch : {loop.in, loop.out, loop.kv_out, loop.kv_in})
        if (ch) lsp1_channel_close(ch);
}

// Words in a record. A payload-less sentinel has no shape, so all-zero means none.
inline uint64_t record_words(const uint32_t shape[3]) {
    if (!(shape[0] | shape[1] | shape[2])) return 0;
    uint64_t n = 1;
    for (int i = 0; i < 3; i++)
        if (shape[i]) n *= shape[i];
    return n;
}

// Answers one control record, then applies the end-of-session rule: the worker
// leaves once the session's last record is answered, unless it is resident.
// `resident` is the flag as read when this record arrived. It is not read again
// after a reply goes out: whoever reads the reply may already have changed it.
inline bool control_done(Loop & loop, bool resident) {
    if (loop.pending_end && !resident) return true;
    loop.pending_end = false;
    return false;
}

// The request's low flag bits go back unchanged, as every worker does. The
// upper half carries the first id that ends a generation, one-based.
inline uint32_t reply_flags(uint32_t request, const uint32_t * ids, size_t n, uint32_t eos) {
    uint32_t eog = 0;
    for (size_t i = 0; i < n && !eog; i++)
        if (ids[i] == eos) eog = uint32_t(i + 1) << LSP1_EOG_SHIFT;
    return (request & 0xffffu & ~LSP1_END_OF_SESSION) | eog;
}

// State bytes go over a u32 channel as whole words, in records no larger than
// the channel, with the end flag on the last one. The last record is zero-padded.
inline void send_bytes(lsp1_channel * ch, const uint8_t * data, size_t n) {
    const size_t cap = size_t(lsp1_channel_capacity(ch)) & ~size_t(3);
    if (!cap) die("the state channel holds no whole word");
    for (size_t off = 0;;) {
        const size_t take = off < n ? std::min(cap, n - off) : 0;
        std::vector<uint8_t> rec((take + 3) & ~size_t(3), 0);
        if (take) memcpy(rec.data(), data + off, take);
        off += take;
        const uint32_t shape[3] = {uint32_t(rec.size() / 4), 0, 0};
        const bool last = off >= n;
        if (!lsp1_produce(ch, rec.data(), rec.size(), shape, last ? LSP1_EXPORT_KV : 0, last)) die("state export failed");
        if (last) return;
    }
}

inline std::vector<uint8_t> recv_bytes(lsp1_channel * ch, double timeout_s) {
    std::vector<uint8_t> out;
    for (;;) {
        uint32_t shape[3] = {0, 0, 0}, flags = 0;
        uint64_t nbytes = 0;
        if (lsp1_wait(ch, timeout_s) != 1) die("state import timeout");
        const uint8_t * view = static_cast<const uint8_t *>(lsp1_peek(ch, shape, &flags, &nbytes));
        out.insert(out.end(), view, view + record_words(shape) * 4);
        const bool end = !!(flags & LSP1_END_OF_SESSION);
        lsp1_ack(ch);
        if (end) return out;
    }
}

// Runs until the session ends. A refusal from the engine and every protocol
// violation end the process: a worker that answers wrongly is worse than one
// that stops.
inline void run(Loop & loop) {
    if (lsp1_channel_dtype(loop.in) != LSP1_DTYPE_U32 || lsp1_channel_dtype(loop.out) != LSP1_DTYPE_U32)
        die("token channels must carry dtype u32");
    if (loop.kv_in) {
        if (lsp1_channel_dtype(loop.kv_in) != LSP1_DTYPE_U32) die("the state channel must carry dtype u32");
        const auto bytes = recv_bytes(loop.kv_in, loop.timeout_s);
        loop.source->import_state(bytes.data(), bytes.size());
    }
    loop.buf.resize(size_t(lsp1_channel_capacity(loop.in) / 4));
    for (;;) {
        uint32_t shape[3] = {0, 0, 0}, flags = 0;
        if (lsp1_consume(loop.in, loop.buf.data(), loop.buf.size() * 4, shape, &flags, loop.timeout_s) <= 0)
            die("consume timeout");
        loop.pending_end |= !!(flags & LSP1_END_OF_SESSION);
        const bool resident = loop.resident.load();

        if (flags & LSP1_DRAFT) die("DRAFT is not implemented by this worker");
        if (flags & LSP1_EXPERT_PLAN) die("EXPERT_PLAN is not implemented by this worker");
        if (flags & (LSP1_WANT_PIECES | LSP1_SEND_LOGITS))
            die("this worker answers token ids only: no pieces or logits");
        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
            // The refusal the llama.cpp worker sends without sequence-state support.
            const uint32_t reply[2] = {9, 0};
            const uint32_t rshape[3] = {1, 2, 1};
            if (!lsp1_produce(loop.out, reply, sizeof(reply), rshape, 0, loop.pending_end))
                die("control reply failed");
            if (control_done(loop, resident)) return;
            continue;
        }
        if (flags & (LSP1_RESET | LSP1_COMMIT)) {
            if (record_words(shape) < 1 || loop.buf.empty()) die("COMMIT record carries no trim count");
            const uint32_t n_trim = loop.buf[0];
            loop.source->trim((flags & LSP1_RESET) || n_trim == UINT32_MAX ? UINT32_MAX : n_trim);
            if (control_done(loop, resident)) return;   // COMMIT emits nothing
            continue;
        }
        const uint64_t n = record_words(shape);
        if (n == 0) {
            // A payload-less end-of-session sentinel: answer it with the same end flag.
            if (!loop.pending_end) die("empty token record");
            const uint32_t none[3] = {0, 0, 0};
            if (!lsp1_produce(loop.out, "", 0, none, 0, true)) die("end reply failed");
            if (control_done(loop, resident)) return;
            continue;
        }
        if (n > loop.buf.size()) die("token record passes the channel capacity");
        const auto next = loop.source->ingest(loop.buf.data(), int(n));
        if (next.size() != n) die("the engine returned the wrong row count");
        const uint32_t rshape[3] = {1, uint32_t(n), 1};
        const bool end = loop.pending_end;
        const uint32_t rflags = reply_flags(flags, next.data(), next.size(), loop.source->eos());
        if (!lsp1_produce(loop.out, next.data(), next.size() * 4, rshape, rflags, end))
            die("reply failed");
        if (flags & LSP1_EXPORT_KV) {
            // The session state leaves after the token record, then this worker
            // exits: another process continues from the exported state.
            if (!loop.kv_out) die("EXPORT_KV was asked for and no state channel is open");
            const auto bytes = loop.source->export_state();
            send_bytes(loop.kv_out, bytes.data(), bytes.size());
            return;
        }
        if (control_done(loop, resident)) return;
    }
}

}  // namespace lstq
