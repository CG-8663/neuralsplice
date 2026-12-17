// ls-worker-tqllm without tqLLM: a fake engine and the real LSP1 channels.
#include "ls_tqllm_session.h"
#include "ls_tqllm_worker.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using lstq::Session;

// The greedy id after row i depends on rows [0, i] only. So every correct
// rollback answers what a run that never trimmed answers.
static uint32_t greedy(const std::vector<uint32_t> & rows, size_t i) {
    uint32_t h = 2166136261u;
    for (size_t j = 0; j <= i; j++) {
        h ^= rows[j] + uint32_t(j) * 31u;
        h *= 16777619u;
    }
    return 1000u + h % 900000u;
}

class FakeEngine : public lstq::Engine {
public:
    uint32_t cursor = 0;
    std::vector<uint32_t> rows;   // every row fed since position 0 or the last rewind
    std::vector<int> blocks;      // the size of every feed call, in order
    uint32_t saved_cursor = 0;
    size_t saved_rows = 0;
    bool has_checkpoint = false;
    int resets = 0;

    std::vector<uint32_t> feed(const uint32_t * ids, int n, uint32_t pos) override {
        assert(pos == cursor);                         // blocks stay contiguous
        assert(n == lstq::kBlock);
        std::vector<uint32_t> next;
        for (int i = 0; i < n; i++) {
            assert(pos + uint32_t(i) == rows.size());
            rows.push_back(ids[i]);
            next.push_back(greedy(rows, rows.size() - 1));
        }
        cursor = uint32_t(rows.size());
        blocks.push_back(n);
        return next;
    }
    void checkpoint(uint32_t pos) override {
        assert(pos == cursor);
        saved_cursor = cursor;
        saved_rows = rows.size();
        has_checkpoint = true;
    }
    void rewind(uint32_t pos) override {
        assert(has_checkpoint && pos == saved_cursor);
        cursor = saved_cursor;
        rows.resize(saved_rows);
    }
    void reset() override {
        cursor = 0;
        rows.clear();
        has_checkpoint = false;
        resets++;
    }
};

// The state is the session's rows as little-endian words, so a fresh worker
// that imports it holds the same prompt as the worker that exported it.
struct Source final : lstq::FrameSource {
    FakeEngine & engine;
    Session session;
    uint32_t eos_id = 0xFFFFFFFFu;
    bool can_export = true;
    size_t imported_bytes = 0;
    explicit Source(FakeEngine & e) : engine(e), session(e, 4096) {}
    std::vector<uint32_t> ingest(const uint32_t * ids, int n) override { return session.ingest(ids, n); }
    void trim(uint32_t n_trim) override { session.commit_trim(n_trim); }
    uint32_t eos() const override { return eos_id; }
    std::vector<uint8_t> export_state() override {
        if (!can_export) return lstq::FrameSource::export_state();
        std::vector<uint8_t> bytes;
        for (uint32_t id : engine.rows) {
            for (int b = 0; b < 4; b++) bytes.push_back(uint8_t(id >> (8 * b)));
        }
        return bytes;
    }
    void import_state(const uint8_t * data, size_t n) override {
        imported_bytes = n;
        std::vector<uint32_t> ids;
        for (size_t off = 0; off + 4 <= n; off += 4)
            ids.push_back(uint32_t(data[off]) | uint32_t(data[off + 1]) << 8 | uint32_t(data[off + 2]) << 16 | uint32_t(data[off + 3]) << 24);
        assert(!ids.empty());
        session.ingest(ids.data(), int(ids.size()));
    }
};

static std::vector<uint32_t> prompt20() {
    std::vector<uint32_t> h;
    for (uint32_t i = 0; i < 20; i++) h.push_back(100u + i * 7u);
    return h;
}

// What a session that only ever saw rows, then probe, answers for probe.
static std::vector<uint32_t> fresh_answer(const std::vector<uint32_t> & rows, const std::vector<uint32_t> & probe) {
    FakeEngine engine;
    Session session(engine, 4096);
    session.ingest(rows.data(), int(rows.size()));
    return session.ingest(probe.data(), int(probe.size()));
}

static void test_fresh_prompt_and_records() {
    FakeEngine engine;
    Session session(engine, 4096);
    const auto h0 = prompt20();
    const auto r0 = session.ingest(h0.data(), int(h0.size()));
    assert(engine.blocks == std::vector<int>(20, lstq::kBlock));   // one pass a row
    for (size_t i = 0; i < h0.size(); i++) assert(r0[i] == greedy(h0, i));
    assert(session.pos() == 20);
    std::vector<uint32_t> h = h0;
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t rec[3] = {500u + k, 501u, 502u};
        const auto r = session.ingest(rec, 3);
        h.insert(h.end(), rec, rec + 3);
        for (size_t i = 0; i < 3; i++) assert(r[i] == greedy(h, h.size() - 3 + i));
    }
    assert(session.pos() == 32 && engine.cursor == 32 && engine.rows == h);
}

// Prompt of 20 rows, then four records of three rows: positions 20..32. The
// checkpoint sits at the last record (29). `n_trim` is applied, then one probe.
static FakeEngine trimmed(uint32_t n_trim, const std::vector<uint32_t> & probe,
                          std::vector<uint32_t> * kept = nullptr) {
    static FakeEngine engine;      // outlives the session below
    engine = FakeEngine();
    Session session(engine, 4096);
    std::vector<uint32_t> h = prompt20();
    session.ingest(h.data(), int(h.size()));
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t rec[3] = {500u + k, 501u, 502u};
        session.ingest(rec, 3);
        h.insert(h.end(), rec, rec + 3);
    }
    session.trim(n_trim);
    h.resize(32 - n_trim);
    assert(session.pos() == 32 - n_trim);
    assert(engine.cursor == 32 - n_trim && engine.rows == h);   // the engine holds the kept rows
    const auto got = session.ingest(probe.data(), int(probe.size()));
    const auto want = fresh_answer(h, probe);
    assert(got == want);
    if (kept) *kept = h;
    return engine;
}

static void test_trim_paths() {
    const std::vector<uint32_t> probe = {9001u, 9002u};
    // One pass a row: 32 before the trim, then the rows a trim feeds again, then the 2-row probe.
    const auto fed_again = [](const FakeEngine & e) { return e.blocks.size() - 32 - 2; };
    assert(fed_again(trimmed(3, probe)) == 0);    // the whole last record (29..32): rewind only
    assert(fed_again(trimmed(1, probe)) == 2);    // inside it: rows 29 and 30 are fed again, up to the goal
    assert(fed_again(trimmed(2, probe)) == 1);
    // Before the checkpoint (25 < 29): the engine starts over and the first 25 rows are fed again.
    assert(fed_again(trimmed(7, probe)) == 25);
    // A full accept feeds nothing.
    {
        static FakeEngine engine;
        engine = FakeEngine();
        Session session(engine, 4096);
        const auto h0 = prompt20();
        session.ingest(h0.data(), 20);
        const size_t calls = engine.blocks.size();
        session.trim(0);
        assert(engine.blocks.size() == calls && session.pos() == 20);
    }
}

// A trim that lands exactly on a record boundary replays nothing, so the id at
// the new cursor must come from the record it lands on — not the live token_.
// Kills the at_goal = token_ mutant (agent #23: boundary seed gives 2 vs 412).
static void test_trim_to_a_record_boundary_pins_its_token() {
    static FakeEngine engine;
    engine = FakeEngine();
    Session session(engine, 4096);
    std::vector<uint32_t> h = prompt20();
    session.ingest(h.data(), int(h.size()));
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t rec[3] = {500u + k, 501u, 502u};
        session.ingest(rec, 3);
        h.insert(h.end(), rec, rec + 3);
    }
    // pos is 32; trimming 3 rows lands exactly on the last record's start (29),
    // replaying nothing. The boundary id is the kept id at the end of h[..29).
    session.trim(3);
    assert(session.pos() == 29);
    h.resize(29);
    const auto tokens = session.state_tokens();   // history + id at the cursor
    assert(tokens.size() == 30);                  // 29 rows + the boundary id
    assert(tokens.back() == greedy(h, h.size() - 1));
}

static void test_refusals() {
    FakeEngine engine;
    Session session(engine, 30);
    const auto refused = [](auto && fn) {
        try { fn(); } catch (const std::runtime_error &) { return true; }
        return false;
    };
    const uint32_t rec[3] = {7u, 8u, 9u};
    assert(refused([&] { session.ingest(rec, 0); }));                 // empty record
    assert(refused([&] { session.ingest(rec, 31); }));                // past the slot context
    session.ingest(rec, 3);                                           // the prompt: positions 0..3
    assert(refused([&] { session.trim(4); }));                        // underflow
    session.ingest(rec, 3);                                           // positions 3..6
    assert(refused([&] { session.trim(4); }));                        // leaves 2: inside the prompt
    session.trim(3);                                                  // exactly the end of the prompt is allowed
    assert(session.pos() == 3);
    session.ingest(rec, 3);                                           // positions 3..6
    assert(refused([&] { session.ingest(rec, 25); }));                // 31 rows: past the 30-row slot
    session.ingest(rec, 24);                                          // exactly the slot is allowed
    assert(session.pos() == 30);
    assert(refused([&] { session.ingest(rec, 1); }));                 // the slot is full
    session.trim(2);
    assert(session.pos() == 28);
}

static void test_reset_starts_a_fresh_sequence() {
    FakeEngine engine;
    Session session(engine, 4096);
    const auto h0 = prompt20();
    const auto r0 = session.ingest(h0.data(), 20);
    session.ingest(h0.data(), 5);
    session.reset();
    assert(session.pos() == 0 && engine.cursor == 0 && engine.rows.empty() && engine.resets == 1);
    assert(!engine.has_checkpoint);
    assert(session.ingest(h0.data(), 20) == r0);
    session.reset();
    assert(engine.resets == 2 && session.pos() == 0);
    try {
        session.trim(1);                      // nothing is left to drop
        assert(false);
    } catch (const std::runtime_error &) {
    }
}

// ---- The LSP1 loop over real channels ----

struct Channels {
    lsp1_channel * in;
    lsp1_channel * out;
    std::string pin, pout;
    explicit Channels(const char * id) {
        char a[LSP1_PATH_MAX], b[LSP1_PATH_MAX];
        pin = lsp1_channel_path(a, id, "tq-in");
        pout = lsp1_channel_path(b, id, "tq-out");
        in = lsp1_channel_create(pin.c_str(), "tq-in", 1u << 16, LSP1_DTYPE_U32, 1);
        out = lsp1_channel_create(pout.c_str(), "tq-out", 1u << 16, LSP1_DTYPE_U32, 1);
        assert(in && out);
    }
    ~Channels() {
        lsp1_channel_close(in);
        lsp1_channel_close(out);
        unlink(pin.c_str());
        unlink(pout.c_str());
    }
};

static void send(lsp1_channel * ch, const uint32_t * ids, uint32_t n, uint32_t flags) {
    const uint32_t shape[3] = {1, n, 1};
    assert(lsp1_produce(ch, ids, n * 4, shape, flags, false) != 0);
}

// The payload-less end-of-session sentinel: no shape.
static void send_end(lsp1_channel * ch) {
    const uint32_t shape[3] = {0, 0, 0};
    assert(lsp1_produce(ch, "", 0, shape, LSP1_END_OF_SESSION, true) != 0);
}

// Words of the next reply, or UINT64_MAX when none arrives in time.
static uint64_t recv(lsp1_channel * ch, std::vector<uint32_t> & ids, uint32_t * flags, double timeout_s) {
    uint32_t shape[3] = {0, 0, 0}, f = 0;
    uint64_t nbytes = 0;
    if (lsp1_wait(ch, timeout_s) != 1) return UINT64_MAX;
    const void * view = lsp1_peek(ch, shape, &f, &nbytes);
    assert(view);
    const uint64_t n = (shape[0] | shape[1] | shape[2]) ? nbytes / 4 : 0;
    ids.assign(static_cast<const uint32_t *>(view), static_cast<const uint32_t *>(view) + n);
    lsp1_ack(ch);
    if (flags) *flags = f;
    return n;
}

static void test_loop_commits_reset_and_ends() {
    Channels ch("tq-worker-a");
    FakeEngine engine;
    Source source(engine);
    lstq::Loop loop;
    loop.in = ch.in;
    loop.out = ch.out;
    loop.source = &source;
    loop.timeout_s = 20.0;
    std::thread worker([&] { lstq::run(loop); });

    const auto h0 = prompt20();
    std::vector<uint32_t> r0(h0.size());
    for (size_t i = 0; i < h0.size(); i++) r0[i] = greedy(h0, i);
    source.eos_id = r0[6];                       // the seventh answer ends a generation
    std::vector<uint32_t> ids;
    uint32_t flags = 0;
    send(ch.in, h0.data(), uint32_t(h0.size()), LSP1_VERIFY);
    assert(recv(ch.out, ids, &flags, 5.0) == h0.size());
    assert(ids == r0);
    assert(flags == (LSP1_VERIFY | (7u << LSP1_EOG_SHIFT)));   // low bits echoed, first end id in the upper half
    assert(!(flags & LSP1_END_OF_SESSION));

    const uint32_t rec[5] = {6001u, 6002u, 6003u, 6004u, 6005u};
    send(ch.in, rec, 5, LSP1_VERIFY);
    assert(recv(ch.out, ids, &flags, 5.0) == 5);

    const uint32_t two = 2;
    send(ch.in, &two, 1, LSP1_COMMIT);
    assert(recv(ch.out, ids, &flags, 0.3) == UINT64_MAX);      // COMMIT emits nothing

    const uint32_t more[2] = {7001u, 7002u};
    send(ch.in, more, 2, LSP1_VERIFY);
    assert(recv(ch.out, ids, &flags, 5.0) == 2);
    {
        auto kept = h0;
        kept.insert(kept.end(), rec, rec + 3);
        assert(ids == fresh_answer(kept, {7001u, 7002u}));
    }
    // The 5-row record, then its first 3 rows fed again after the COMMIT, then the 2-row record:
    // ten passes, one row each.
    assert(engine.cursor == 25 && engine.blocks.size() == h0.size() + 10);
    assert(std::vector<int>(engine.blocks.end() - 10, engine.blocks.end()) == std::vector<int>(10, 1));

    const uint32_t all = UINT32_MAX;
    send(ch.in, &all, 1, LSP1_COMMIT | LSP1_RESET);
    assert(recv(ch.out, ids, &flags, 0.3) == UINT64_MAX);      // RESET emits nothing
    send(ch.in, h0.data(), uint32_t(h0.size()), LSP1_VERIFY);
    assert(recv(ch.out, ids, &flags, 5.0) == h0.size());
    assert(ids == r0 && engine.resets == 1);                   // the engine started over

    send(ch.in, &two, 1, LSP1_ROOT_SNAP);
    assert(recv(ch.out, ids, &flags, 5.0) == 2);
    assert((ids == std::vector<uint32_t>{9u, 0u}) && flags == 0);   // refused, not ignored

    const uint32_t last[3] = {8001u, 8002u, 8003u};
    send(ch.in, last, 3, LSP1_VERIFY | LSP1_END_OF_SESSION);   // end carried on a real record
    assert(recv(ch.out, ids, &flags, 5.0) == 3);
    uint32_t want_eog = 0;                                     // the first answer that ends a generation, if any
    for (size_t i = 0; i < ids.size(); i++)
        if (ids[i] == r0[6]) { want_eog = uint32_t(i + 1) << LSP1_EOG_SHIFT; break; }
    assert(flags == (LSP1_VERIFY | LSP1_END_OF_SESSION | want_eog));
    worker.join();
}

static void test_loop_sentinel_and_resident() {
    Channels ch("tq-worker-b");
    FakeEngine engine;
    Source source(engine);
    lstq::Loop loop;
    loop.in = ch.in;
    loop.out = ch.out;
    loop.source = &source;
    loop.resident = true;
    loop.timeout_s = 20.0;
    std::thread worker([&] { lstq::run(loop); });
    const auto h0 = prompt20();
    std::vector<uint32_t> r0(h0.size());
    for (size_t i = 0; i < h0.size(); i++) r0[i] = greedy(h0, i);
    std::vector<uint32_t> ids;
    uint32_t flags = 0;
    source.eos_id = r0[6];

    send_end(ch.in);                                             // a lone sentinel: nothing to ingest
    assert(recv(ch.out, ids, &flags, 5.0) == 0);
    assert(flags == LSP1_END_OF_SESSION && engine.blocks.empty());
    send(ch.in, h0.data(), uint32_t(h0.size()), LSP1_VERIFY);
    send_end(ch.in);
    assert(recv(ch.out, ids, &flags, 5.0) == h0.size());
    assert(ids == r0 && !(flags & LSP1_END_OF_SESSION));
    assert(recv(ch.out, ids, &flags, 5.0) == 0);
    assert(flags == LSP1_END_OF_SESSION);                        // a resident worker stays up

    const uint32_t all = UINT32_MAX;
    send(ch.in, &all, 1, LSP1_COMMIT | LSP1_RESET);
    send(ch.in, h0.data(), uint32_t(h0.size()), LSP1_VERIFY | LSP1_END_OF_SESSION);
    assert(recv(ch.out, ids, &flags, 5.0) == h0.size());
    assert(ids == r0 && flags == (LSP1_VERIFY | LSP1_END_OF_SESSION | (7u << LSP1_EOG_SHIFT)));
    loop.resident.store(false);                                  // the test ends the loop; the door never does this
    send_end(ch.in);
    assert(recv(ch.out, ids, &flags, 5.0) == 0);
    assert(flags == LSP1_END_OF_SESSION);
    worker.join();
}

struct Chan {
    lsp1_channel * ch;
    std::string path;
    Chan(const char * id, const char * name, uint64_t capacity) {
        char a[LSP1_PATH_MAX];
        path = lsp1_channel_path(a, id, name);
        ch = lsp1_channel_create(path.c_str(), name, capacity, LSP1_DTYPE_U32, 1);
        assert(ch);
    }
    ~Chan() {
        lsp1_channel_close(ch);
        unlink(path.c_str());
    }
};

static void test_state_export_then_fresh_import() {
    const auto h0 = prompt20();
    std::vector<uint8_t> state;
    {
        Channels ch("tq-worker-d");
        Chan kv("tq-worker-d", "tq-kv", 24);              // three words a record: the export has to split
        FakeEngine engine;
        Source source(engine);
        lstq::Loop loop;
        loop.in = ch.in;
        loop.out = ch.out;
        loop.kv_out = kv.ch;
        loop.source = &source;
        loop.timeout_s = 20.0;
        std::thread worker([&] { lstq::run(loop); });
        std::vector<uint32_t> ids;
        uint32_t flags = 0;
        send(ch.in, h0.data(), uint32_t(h0.size()), LSP1_VERIFY);
        assert(recv(ch.out, ids, &flags, 5.0) == h0.size());
        const uint32_t rec[5] = {6001u, 6002u, 6003u, 6004u, 6005u};
        send(ch.in, rec, 5, LSP1_VERIFY);
        assert(recv(ch.out, ids, &flags, 5.0) == 5);
        const uint32_t two = 2;
        send(ch.in, &two, 1, LSP1_COMMIT);
        const uint32_t last[3] = {7001u, 7002u, 7003u};
        send(ch.in, last, 3, LSP1_VERIFY | LSP1_EXPORT_KV);   // the last record: its reply, then the state
        assert(recv(ch.out, ids, &flags, 5.0) == 3);
        // Records until the end flag: 26 rows are 104 bytes, so 24 + 24 + 24 + 24 + 8.
        state = lstq::recv_bytes(kv.ch, 5.0);
        assert(state.size() == 26 * 4 && engine.cursor == 26);
        worker.join();                                       // the worker exits after the export
    }
    {
        Channels ch("tq-worker-e");
        Chan kv("tq-worker-e", "tq-kvin", 1u << 16);
        FakeEngine engine;
        Source source(engine);
        lstq::Loop loop;
        loop.in = ch.in;
        loop.out = ch.out;
        loop.kv_in = kv.ch;
        loop.source = &source;
        loop.timeout_s = 20.0;
        std::thread worker([&] { lstq::run(loop); });
        lstq::send_bytes(kv.ch, state.data(), state.size());
        const uint32_t more[2] = {9001u, 9002u};
        send(ch.in, more, 2, LSP1_VERIFY | LSP1_END_OF_SESSION);
        std::vector<uint32_t> ids;
        uint32_t flags = 0;
        assert(recv(ch.out, ids, &flags, 5.0) == 2);
        std::vector<uint32_t> rows;
        for (size_t off = 0; off < state.size(); off += 4)
            rows.push_back(uint32_t(state[off]) | uint32_t(state[off + 1]) << 8 | uint32_t(state[off + 2]) << 16 | uint32_t(state[off + 3]) << 24);
        assert(rows.size() == 26 && rows[20] == 6001u && rows[22] == 6003u && rows[23] == 7001u);   // prompt, 3 kept, 3 new
        assert(ids == fresh_answer(rows, {9001u, 9002u}));                     // the fresh worker continues from it
        worker.join();
    }
    {   // EXPORT_KV with no state channel open is a refusal, never a silent skip.
        Channels ch("tq-worker-f");
        FakeEngine engine;
        Source source(engine);
        lstq::Loop loop;
        loop.in = ch.in;
        loop.out = ch.out;
        loop.source = &source;
        loop.timeout_s = 20.0;
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            if (!freopen("/dev/null", "w", stderr)) _exit(71);
            lstq::run(loop);
            _exit(0);
        }
        const uint32_t one = 1;
        send(ch.in, &one, 1, LSP1_VERIFY | LSP1_EXPORT_KV);
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 70);
    }
}

// A request this worker cannot answer ends the process with 70, never a wrong reply.
static void expect_exit_70(uint32_t flags) {
    Channels ch("tq-worker-c");
    FakeEngine engine;
    Source source(engine);
    lstq::Loop loop;
    loop.in = ch.in;
    loop.out = ch.out;
    loop.source = &source;
    loop.timeout_s = 20.0;
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(71);
        lstq::run(loop);
        _exit(0);
    }
    const uint32_t one = 1;
    send(ch.in, &one, 1, flags);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 70);
}

static void test_unanswerable_requests_stop_the_worker() {
    expect_exit_70(LSP1_DRAFT);
    expect_exit_70(LSP1_EXPERT_PLAN);
    expect_exit_70(LSP1_VERIFY | LSP1_SEND_LOGITS);
    expect_exit_70(LSP1_VERIFY | LSP1_EXPORT_KV);
    expect_exit_70(LSP1_VERIFY | LSP1_WANT_PIECES);
}

int main() {
    test_fresh_prompt_and_records();
    test_trim_paths();
    test_trim_to_a_record_boundary_pins_its_token();
    test_refusals();
    test_reset_starts_a_fresh_sequence();
    test_loop_commits_reset_and_ends();
    test_loop_sentinel_and_resident();
    test_state_export_then_fresh_import();
    test_unanswerable_requests_stop_the_worker();
    puts("test_tqllm_worker: ok");
    return 0;
}
