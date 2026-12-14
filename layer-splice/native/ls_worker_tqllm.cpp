// ls-worker-tqllm: the tqLLM Flash-Next engine behind LSP1. One slot, greedy, exact.
//
// tqLLM is pinned (TQLLM_COMMIT in the Makefile) and built from a private copy of its tree
// with tqllm-ls-overlay.patch applied: a forward declaration and one friend line,
// because the engine keeps its checkpoint functions private. Nothing here changes what
// the engine computes. A row goes in through FlashNextEngine::verify, the path
// upstream's own scorer uses, one row a pass.
//
//   ls-worker-tqllm --model NAME.tqfn --session ID --chan-in NAME --chan-out NAME
//                   [--context N] [--chan-kv NAME] [--chan-kv-in NAME]
//
// COMMIT drops the rejected rows of a speculative block. At the start of every record
// the worker takes the engine's snapshot where it stands, upstream's own mechanism for
// a kept position: a trim copies that snapshot back and cuts the rows after it, so the
// engine ends where it would have ended with only the kept rows. A trim that reaches
// before that snapshot starts the sequence over and feeds the session again from its
// first row. A state that leaves for another process, or arrives from one, goes through
// the engine's state file (fn_state_io.cpp).
#include "ls_tqllm_worker.h"

#include "engine.hpp"
#include "fn_engine.hpp"
#include "registry.hpp"
#include "tqllm/options.hpp"

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

struct LsFlashNext;   // tqllm-ls-overlay.patch names this as a friend of FlashNextEngine

namespace lstq {

// Flash-Next's face for this worker. Every call checks the engine's cursor first: a
// checkpoint or a restore at another position is refused, never guessed.
struct LsFlashNext final : Engine, FrameSource {
    tqllm::flashnext::FlashNextEngine & e;
    const uint32_t context;
    std::vector<uint32_t> seq;                  // the rows [0, cursor), then the id at the cursor
    std::unique_ptr<Session> session;

    LsFlashNext(tqllm::flashnext::FlashNextEngine & engine, uint32_t slot_context)
        : e(engine), context(slot_context) {
        session = std::make_unique<Session>(*this, context);
    }

    [[noreturn]] static void refuse(const std::string & why) { throw std::runtime_error("Flash-Next: " + why); }
    static void need(bool ok, const std::string & why) { if (!ok) refuse(why); }

    uint32_t cursor() const {
        const auto & s = e.S();
        return s.model_ ? uint32_t(s.model_->position) : 0;
    }

    // The engine's own record of the sequence: the rows it holds and the id at its cursor.
    // The exporter reads the row at the kept position too, so the record holds one more id.
    void sync() {
        auto & s = e.S();
        s.seq_.assign(seq.begin(), seq.end());
    }

    std::vector<uint32_t> feed(const uint32_t * ids, int n, uint32_t pos) override {
        need(cursor() == pos && seq.size() == size_t(pos) + (pos ? 1u : 0u), "a block must follow the cursor");
        const size_t count = size_t(n);
        std::vector<uint32_t> next(count);
        e.verify(ids, n, pos, next.data());
        seq.resize(pos);
        seq.insert(seq.end(), ids, ids + n);
        seq.push_back(next.back());
        return next;
    }

    // The engine's state at the cursor becomes its one checkpoint: the recurrent state
    // is copied aside and the position stamped. A trim restores it, the exporter reads it.
    void checkpoint(uint32_t pos) override {
        const auto lk = e.ep_lock();   // as the engine's own entry points do
        need(pos > 0 && cursor() == pos && seq.size() == size_t(pos) + 1, "the checkpoint is not at the cursor");
        auto & s = e.S();
        sync();
        e.take_snapshot(s);
        s.snap_ = int(pos);
        s.snap_rows_ = 0;
    }

    // Back to the checkpoint: the recurrent state is copied back and the rows after
    // it are cut. The next rows overwrite them.
    void rewind(uint32_t pos) override {
        const auto lk = e.ep_lock();
        auto & s = e.S();
        need(s.snap_ == int(pos) && cursor() >= pos, "no kept checkpoint at this position");
        e.restore_snapshot(s, int(pos));
        e.bind();
        need(cursor() == pos, "the restore did not land on the checkpoint");
        seq.resize(size_t(pos) + 1);
    }

    void reset() override {
        e.spec_abort(0);   // the slot drops its sequence; a feed at position 0 builds a fresh one
        const auto lk = e.ep_lock();
        auto & s = e.S();
        s.snap_state_.clear();
        s.snap_conv_.clear();
        s.snap_ple_.clear();
        seq.clear();
    }

    // ---- FrameSource ----
    std::vector<uint32_t> ingest(const uint32_t * ids, int n) override { return session->ingest(ids, n); }
    void trim(uint32_t n_trim) override {
        if (n_trim == UINT32_MAX) reset();
        else session->trim(n_trim);
    }
    uint32_t eos() const override { return e.eos(); }

    std::vector<uint8_t> export_state() override {
        const auto lk = e.ep_lock();
        const uint32_t pos = cursor();
        need(pos > 0 && seq.size() == size_t(pos) + 1, "no sequence to export");
        auto & s = e.S();
        sync();
        e.take_snapshot(s);
        s.snap_ = int(pos);
        s.snap_rows_ = 0;
        auto blob = e.export_from(s);
        need(blob && blob->meta.positions == pos && blob->meta.tokens.size() == size_t(pos) + 1, "the engine exported no state");
        std::vector<uint8_t> bytes(tqllm::encoded_size(*blob));
        size_t off = 0;
        const bool ok = tqllm::encode_state_blob(*blob, [&](const void * p, size_t n) {
            if (n > bytes.size() - off) return false;
            std::memcpy(bytes.data() + off, p, n);
            off += n;
            return true;
        });
        need(ok && off == bytes.size(), "encoding the state failed");
        return bytes;
    }

    // The bytes of one exported state. The channel pads its last record to a word.
    void import_state(const uint8_t * data, size_t size) override {
        const auto lk = e.ep_lock();
        size_t off = 0;
        auto blob = tqllm::decode_state_blob(
            [&](void * p, size_t n) {
                if (n > size - off) return false;
                std::memcpy(p, data + off, n);
                off += n;
                return true;
            },
            size, "the imported state");
        need(size - off < 4, "trailing bytes after the imported state");
        // A saved state back into the slot: a fresh sequence with room for the whole
        // slot context, as a fresh sequence has, holding the saved rows.
        const uint32_t p = blob.meta.positions;
        need(p > 0 && p + 1 <= context, "a saved state past the slot context");
        const auto why = e.import_into(e.S(), blob, size_t(context));
        need(why.empty(), why);
        e.restore_snapshot(e.S(), int(p));
        e.bind();
        need(cursor() == p, "the restore did not land on its position");
        seq.assign(blob.meta.tokens.begin(), blob.meta.tokens.end());
        session->load(seq);   // the next record starts with the id at the cursor
    }
};

}  // namespace lstq

int main(int argc, char ** argv) {
    lstq::Loop loop;
    try {
        const lstq::Options o = lstq::parse_options(argc, argv);
        tqllm::check_env_flags("ls-worker-tqllm");
        const tqllm::EngineEntry * entry = tqllm::find_engine(o.model);
        lstq::LsFlashNext::need(entry && entry->name == "flashnext", "this build has no Flash-Next engine for that model");
        tqllm::EngineOptions options;   // exact on, no drafter, no prompt cache: the defaults
        auto engine = entry->make(o.model, "", o.context, 1, options);
        lstq::LsFlashNext::need(engine != nullptr, "the engine did not load");
        lstq::LsFlashNext bridge(static_cast<tqllm::flashnext::FlashNextEngine &>(*engine), engine->context());
        lstq::open_channels(loop, o);
        loop.source = &bridge;
        loop.resident = std::getenv("LS_WORKER_RESIDENT") != nullptr;
        lstq::run(loop);
    } catch (const std::exception & e) {
        lstq::close_channels(loop);
        fprintf(stderr, "ls-worker-tqllm: %s\n", e.what());
        return 70;
    }
    lstq::close_channels(loop);
    return 0;
}
