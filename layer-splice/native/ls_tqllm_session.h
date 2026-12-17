// ls_tqllm_session.h: cursor, history and trim planning for ls-worker-tqllm.
// No tqLLM, CUDA or LSP1 here, so test_tqllm_worker.cpp runs it on any host.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace lstq {

// Rows per engine pass. Engine::verify takes up to 8, but one row a pass is the
// engine's serial math: a row that a COMMIT replays is computed exactly as it was
// the first time, whatever the record boundaries. Wider blocks would re-run the rows
// of a cut block at another width, which is exact only if verify is width-invariant.
// shortcut: a prompt costs one engine pass a row; widen, to 8 at most, only after a
// live run shows a trimmed continuation identical to an untrimmed one with wide blocks.
constexpr int kBlock = 1;

[[noreturn]] inline void refuse(const char * what) { throw std::runtime_error(what); }
inline void require(bool ok, const char * what) {
    if (!ok) refuse(what);
}

class Engine {
public:
    virtual ~Engine() = default;
    // The greedy id after each row of ids[0, n), n <= kBlock, at positions pos, pos + 1, ...
    // pos 0 starts a fresh sequence. Throws when the engine refuses the block.
    virtual std::vector<uint32_t> feed(const uint32_t * ids, int n, uint32_t pos) = 0;
    // Keep the state at pos. The engine keeps one checkpoint.
    virtual void checkpoint(uint32_t pos) = 0;
    // Back to the kept checkpoint, which is at pos.
    virtual void rewind(uint32_t pos) = 0;
    // Forget everything: the next feed is a fresh sequence at position 0.
    virtual void reset() = 0;
};

// One slot of one session. The cursor counts consumed input rows only: a proposed
// row that a COMMIT drops was never consumed.
class Session {
public:
    Session(Engine & engine, uint32_t context) : engine_(engine), context_(context) {}

    uint32_t pos() const { return pos_; }

    // The greedy id after each row of one input record at the cursor.
    // A record that starts past position 0 takes a checkpoint first when none is live.
    std::vector<uint32_t> ingest(const uint32_t * ids, int n) {
        require(n > 0, "empty token record");
        require(uint32_t(n) <= context_ - pos_, "token record passes the slot context");
        if (awaiting_) {
            require(ids[0] == token_, "the record after an imported state does not start with its token");
            awaiting_ = false;
        }
        const bool first = history_.empty();
        if (first) {
            require(pos_ == 0, "a first token record must start at position 0");
            prompt_ = uint32_t(n);
        }
        if (pos_ > 0) {
            // One checkpoint, kept at the start of the newest record: a COMMIT
            // that cuts inside that record feeds its kept rows again, nothing older.
            engine_.checkpoint(pos_);
            span_ = int(cuts_.size());
        }
        cuts_.push_back(pos_);
        cut_token_.push_back(token_);
        auto next = run(ids, n, pos_);
        history_.insert(history_.end(), ids, ids + n);
        pos_ += uint32_t(n);
        token_ = next.back();
        return next;
    }

    // COMMIT: drop the last n_trim positions, or RESET the whole session when
    // the bridge signals it with UINT32_MAX. The engine ends where it would
    // have ended with only the kept rows, fed one row a pass as before: from
    // the checkpoint when it covers the goal, else from the first row of the
    // session. One shared entry so the worker and its fakes run the same glue.
    void commit_trim(uint32_t n_trim) {
        if (n_trim == UINT32_MAX) { reset(); return; }
        trim(n_trim);
    }

    void trim(uint32_t n_trim) {
        require(n_trim <= pos_, "commit trim underflow");
        const uint32_t goal = pos_ - n_trim;
        require(goal >= prompt_, "commit trim reaches into the prompt");
        if (goal == pos_) return;
        size_t i;
        if (span_ >= 0 && goal >= cuts_[size_t(span_)]) {
            i = size_t(span_);
            engine_.rewind(cuts_[i]);
        } else {
            // No checkpoint covers the goal: feed the whole history again. An imported
            // state has nothing to feed before its own position.
            require(!cuts_.empty() && cuts_.front() == 0,
                    "commit trim has no replayable history before the imported state");
            engine_.reset();   // a fresh sequence: stale state must not leak into the replay
            i = 0;
        }
        // The id at the goal is the last replayed row's greedy id. When no row is
        // replayed, the goal is the start of record i, whose id the record kept.
        // Never seed it from token_ (the live cursor): a boundary trim must pin
        // the id at the cursor to the record it lands on (agent #23).
        uint32_t at_goal = cut_token_[i];
        for (uint32_t p = cuts_[i]; p < goal; ++i) {
            const uint32_t a = cuts_[i];
            const uint32_t b = i + 1 < cuts_.size() ? cuts_[i + 1] : pos_;
            const uint32_t e = b < goal ? b : goal;
            at_goal = run(history_.data() + a, int(e - a), a).back();
            p = e;
        }
        history_.resize(goal);
        pos_ = goal;
        token_ = at_goal;
        const auto kept = size_t(std::count_if(cuts_.begin(), cuts_.end(), [goal](uint32_t c) { return c < goal; }));
        cuts_.resize(kept);
        cut_token_.resize(kept);
        span_ = -1;
    }

    // RESET: the session and the engine start over at position 0.
    void reset() {
        engine_.reset();
        history_.clear();
        cuts_.clear();
        cut_token_.clear();
        pos_ = prompt_ = 0;
        token_ = 0;
        span_ = -1;
        awaiting_ = false;
    }

    // Continue from an imported state. tokens holds its positions plus one id: the
    // last is the id at the cursor, which the next record must start with.
    void load(const std::vector<uint32_t> & tokens) {
        require(tokens.size() > 1 && tokens.size() - 1 <= context_, "imported state has no position");
        history_.assign(tokens.begin(), tokens.end() - 1);
        pos_ = prompt_ = uint32_t(tokens.size() - 1);
        token_ = tokens.back();
        cuts_.clear();
        cut_token_.clear();
        span_ = -1;
        awaiting_ = true;
    }

    // The ids of positions [0, pos] for a state export: the history and the id at the cursor.
    std::vector<uint32_t> state_tokens() const {
        std::vector<uint32_t> tokens(history_);
        tokens.push_back(token_);
        return tokens;
    }

private:
    // Rows go to the engine kBlock at a time, from the start of each record. A replay
    // runs the same rows in the same blocks.
    std::vector<uint32_t> run(const uint32_t * ids, int n, uint32_t pos) {
        std::vector<uint32_t> next;
        next.reserve(size_t(n));
        for (int base = 0; base < n; base += kBlock) {
            const int rows = std::min(kBlock, n - base);
            const auto part = engine_.feed(ids + base, rows, pos + uint32_t(base));
            require(int(part.size()) == rows, "the engine returned the wrong row count");
            next.insert(next.end(), part.begin(), part.end());
        }
        return next;
    }

    Engine & engine_;
    uint32_t context_;
    std::vector<uint32_t> history_;      // consumed ids, positions [0, pos_)
    uint32_t pos_ = 0;                   // consumed rows, the engine's cursor
    uint32_t prompt_ = 0;                // rows of the first record: a trim stops here
    uint32_t token_ = 0;                 // the greedy id at the cursor
    std::vector<uint32_t> cuts_;         // start position of each record still in the history
    std::vector<uint32_t> cut_token_;    // the id at each record's start position
    int span_ = -1;                      // index of the record the live checkpoint starts; -1: none
    bool awaiting_ = false;              // the next record must start with the imported id
};

}  // namespace lstq
