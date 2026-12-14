// test_tqllm_fake_worker: ls-worker-tqllm's command line, channels and record loop
// over a stand-in engine, so test_tqllm_driver.py can run the live gate's arms on
// any host. The stand-in's id after a prefix depends on that prefix alone
// (fake_greedy, mirrored in test_tqllm_driver.py). Its state is the rows it holds
// plus the id at the cursor, bound to the model name, with the length checked.
#include "ls_tqllm_worker.h"

#include <string>
#include <vector>

namespace {

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

uint32_t fake_greedy(const std::vector<uint32_t> & rows) {
    uint64_t h = 12345;
    for (size_t i = 0; i < rows.size(); i++) h = (h + (i + 1) * rows[i]) * 2654435761ull;
    return uint32_t(h % 150000u + 1000u);
}

class FakeEngine final : public lstq::Engine {
public:
    std::vector<uint32_t> rows;     // the rows the engine holds: positions [0, cursor)
    uint32_t saved = 0;             // the checkpoint's position

    std::vector<uint32_t> feed(const uint32_t * ids, int n, uint32_t pos) override {
        if (pos != rows.size()) throw std::runtime_error("stand-in: a block must follow the cursor");
        std::vector<uint32_t> next;
        for (int i = 0; i < n; i++) {
            rows.push_back(ids[i]);
            next.push_back(fake_greedy(rows));
        }
        return next;
    }
    void checkpoint(uint32_t pos) override {
        if (pos != rows.size()) throw std::runtime_error("stand-in: the checkpoint is not at the cursor");
        saved = pos;
    }
    void rewind(uint32_t pos) override {
        if (!saved || saved != pos) throw std::runtime_error("stand-in: no kept state at this position");
        rows.resize(pos);
    }
    void reset() override { rows.clear(); }
};

class FakeSource final : public lstq::FrameSource {
public:
    FakeEngine engine;
    lstq::Session session{engine, 4096};
    uint64_t model = 0;
    constexpr static uint32_t kMagic = 0x4C534647u;   // "LSFG"

    std::vector<uint32_t> ingest(const uint32_t * ids, int n) override { return session.ingest(ids, n); }
    void trim(uint32_t n_trim) override {
        if (n_trim == UINT32_MAX) session.reset();
        else session.trim(n_trim);
    }
    uint32_t eos() const override { return 777u; }

    std::vector<uint8_t> export_state() override {
        const auto tokens = session.state_tokens();
        std::vector<uint8_t> out;
        const auto put32 = [&out](uint32_t v) { for (int k = 0; k < 4; k++) out.push_back(uint8_t(v >> (8 * k))); };
        put32(kMagic);
        for (int k = 0; k < 8; k++) out.push_back(uint8_t(model >> (8 * k)));
        put32(uint32_t(tokens.size()));
        for (uint32_t t : tokens) put32(t);
        return out;
    }

    void import_state(const uint8_t * data, size_t size) override {
        const auto get32 = [data](size_t off) { return uint32_t(data[off]) | uint32_t(data[off + 1]) << 8 | uint32_t(data[off + 2]) << 16 | uint32_t(data[off + 3]) << 24; };
        uint64_t got_model = 0;
        if (size >= 16)
            for (int k = 0; k < 8; k++) got_model |= uint64_t(data[4 + k]) << (8 * k);
        if (size < 16 || get32(0) != kMagic || got_model != model)
            throw std::runtime_error("stand-in: state import: another model or an unknown format");
        const size_t count = get32(12);
        if (size != 16 + 4 * count) throw std::runtime_error("stand-in: state import: truncated or trailing bytes");
        std::vector<uint32_t> tokens;
        for (size_t i = 0; i < count; i++) tokens.push_back(get32(16 + 4 * i));
        engine.rows.assign(tokens.begin(), tokens.end() - 1);   // the engine holds the imported positions
        engine.saved = 0;
        session.load(tokens);
    }
};

}  // namespace

int main(int argc, char ** argv) {
    lstq::Loop loop;
    try {
        const lstq::Options o = lstq::parse_options(argc, argv);
        FakeSource source;
        source.model = fnv1a(o.model);
        lstq::open_channels(loop, o);
        loop.source = &source;
        loop.resident = std::getenv("LS_WORKER_RESIDENT") != nullptr;
        lstq::run(loop);
    } catch (const std::exception & e) {
        lstq::close_channels(loop);
        fprintf(stderr, "stand-in worker: %s\n", e.what());
        return 70;
    }
    lstq::close_channels(loop);
    return 0;
}
