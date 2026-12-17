#pragma once
// spec_tree.h - tree-draft proposal machinery for the W=16..24 tree verifier
// (3090 breakthrough plan, phase 2B/2C).
//
// What this header owns:
//   * SpecTreeProposal: the wire contract a W-row tree verifier consumes.
//     `n` nodes, topologically sorted so every parent index precedes its
//     children; parent == -1 anchors a node on the committed stream. The
//     verifier evaluates each node exactly once, keeps the longest fully
//     accepted path, and emits that path plus the rejection token — output
//     stays lossless for ANY tree this header produces.
//   * TreeProposer: per-node candidate source. Two implementations ship:
//     - MtpView: adapts an MTP/EAGLE-style "top-k tokens + priors at this
//       position" callback (the native NextN head, 0.766 top-1 accept on
//       Qwen4-35B-A3B, or an EAGLE-3 head when it lands).
//     - SuffixDraft: a bounded-order (<= 8) prompt-cache suffix table that
//       replays observed continuations at zero model cost. It only observes
//       committed/emitted tokens, never speculative ones.
//   * HybridProposer: merges MTP top-k with suffix candidates, deduped,
//     capped at B children per node.
//   * SpecTreeBuilder: Sequoia-style greedy tree grower — repeatedly attaches
//     the candidate with the highest cumulative path prior under a node
//     budget W and a depth cap.
//   * AcceptMoePruner: lossless tree-branch pruner. Drops low-survival leaves
//     whose removal frees the most unique routed experts until the tree's
//     unique-expert count stays under `ratio` (default 2.0x) of its pinned
//     best chain. Pruning only chooses WHICH branches get verified — every
//     emitted token still passes the exact verifier, so output losslessness
//     is structural, not approximate.
//   * expected_accepted(): the regime model E[tok] for a tree given
//     per-candidate-rank accept probabilities (matches the plan's DP table
//     conventions: p1/p2/p3 conditional per rank, no depth decay by default).
//
// Wire record (for a shared-memory or socket payload): 3 x u32 per node —
//   { token, parent (0xFFFFFFFF = anchor), prior as f32 bits }.
//
// This is a proposal-side artifact only: it never runs a model forward, so
// its own cost must stay well under the 0.5 ms per-round draft budget —
// spec_tree_sim measures it on every run.

#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------- proposal
struct SpecTreeNode {
    int32_t  parent; // index into nodes[]; -1 = anchored on committed stream
    uint32_t token;
    float    prior;  // proposer's conditional accept estimate, (0,1]
};

struct SpecTreeProposal {
    static constexpr uint32_t MAX_W = 64;
    SpecTreeNode nodes[MAX_W];
    uint32_t     n = 0;
};

// 3 x u32 per node, for a shared-memory record or socket payload.
inline uint32_t spec_tree_pack(const SpecTreeProposal & t, uint32_t * out,
                               uint32_t cap) {
    if (cap < t.n * 3u) return 0;
    for (uint32_t i = 0; i < t.n; ++i) {
        out[i * 3 + 0] = t.nodes[i].token;
        out[i * 3 + 1] = t.nodes[i].parent < 0 ? 0xFFFFFFFFu
                                               : (uint32_t) t.nodes[i].parent;
        uint32_t bits;
        const float p = t.nodes[i].prior;
        __builtin_memcpy(&bits, &p, 4);
        out[i * 3 + 2] = bits;
    }
    return t.n;
}

inline uint32_t spec_tree_unpack(const uint32_t * rec, uint32_t n,
                                 SpecTreeProposal & t) {
    if (n > SpecTreeProposal::MAX_W) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t par = rec[i * 3 + 1];
        // parent is the anchor sentinel or a node index strictly below i
        // (topo-sorted). The u32 compare also rejects values >= 2^31 that a
        // signed cast would wrap into a negative, out-of-range index.
        if (par != 0xFFFFFFFFu && par >= i) return 0;
        t.nodes[i].parent = par == 0xFFFFFFFFu ? -1 : (int32_t) par;
        t.nodes[i].token = rec[i * 3 + 0];
        __builtin_memcpy(&t.nodes[i].prior, &rec[i * 3 + 2], 4);
    }
    t.n = n;
    return n;
}

// -------------------------------------------------------------- proposers
struct SpecCand {
    uint32_t token;
    float    prior; // conditional P(this candidate is the target's next token)
};

// A per-node candidate source. `path` holds the speculative token ids from
// the anchor down to and including the node being expanded; path_len >= 1.
struct TreeProposer {
    virtual ~TreeProposer() = default;
    virtual int propose(const uint32_t * path, int path_len,
                        SpecCand * out, int k) = 0;
};

// Adapts an MTP/EAGLE-style source that already knows top-k at a position:
// the caller supplies a callback that fills (token, prior) pairs. The same
// shape covers Strata's NextN head, an EAGLE-3 head, or a test oracle.
struct MtpView : TreeProposer {
    // fill(path, path_len, out, k) -> n candidates, priors as accept probs
    int (*fill)(const uint32_t * path, int path_len, SpecCand * out, int k,
                void * ctx) = nullptr;
    void * ctx = nullptr;

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        return fill ? fill(path, path_len, out, k, ctx) : 0;
    }
};

// Bounded-order prompt-cache suffix table ("zero-cost" overlay). For every
// order k = 1..ORDER it maps a rolling hash of the last k tokens to the
// most frequent continuations seen after that suffix. propose() walks the
// orders longest-first and returns the deepest hit with enough evidence.
//
// Cost: observe() is ORDER inserts of tiny records; propose() is ORDER hash
// probes. No allocation past build time; microsecond-range on a few
// thousand observed tokens.
class SuffixDraft : public TreeProposer {
public:
    static constexpr int ORDER = 8;   // max suffix length (DFlash2's ngram-8)
    static constexpr int TOP_M = 4;   // continuations kept per suffix

    struct Cont { uint32_t token = 0, count = 0; };
    struct Cell {
        uint64_t key = 0;         // hash of the k-suffix + order tag
        Cont     cont[TOP_M];
        uint32_t total = 0;       // total observations at this suffix
        bool     used = false;
    };

    explicit SuffixDraft(uint32_t n_cells = 1 << 16) : cells(n_cells) {}

    // Feed the next committed/emitted token. Cheap enough to run inline.
    void observe(uint32_t tok) {
        for (int k = 1; k <= ORDER && (int) hist.size() >= k; ++k) {
            const uint64_t key =
                mix(hash_span(hist.data() + hist.size() - k, k), (uint64_t) k);
            Cell & c = slot(key);
            if (!c.used) { c.used = true; c.key = key; }
            if (c.key != key) continue; // lost the hash race; table is lossy
            c.total++;
            bump(c, tok);
        }
        hist.push_back(tok);
        if ((int) hist.size() > keep) hist.erase(hist.begin(),
                                                 hist.begin() + keep / 2);
    }

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        for (int order = std::min(ORDER, path_len); order >= 1; --order) {
            const uint64_t h = mix(hash_span(path + path_len - order, order),
                                   (uint64_t) order);
            const Cell * c = find(h);
            if (!c || c->total < min_evidence) continue;
            int m = 0;
            for (const Cont & x : c->cont) {
                if (x.token == 0 || x.count == 0 || m >= k) continue;
                out[m].token = x.token;
                // relative frequency at this suffix — the empirical accept
                // estimate for a replay candidate.
                out[m].prior = (float) x.count / (float) c->total;
                ++m;
            }
            if (m) return m;
        }
        return 0;
    }

    // Minimum observations before a suffix may propose (spurious one-shot
    // matches are noise at tree width).
    uint32_t min_evidence = 2;
    int      keep = 1 << 16;        // observation window

    uint32_t cells_used() const {
        uint32_t n = 0;
        for (const Cell & c : cells) n += c.used ? 1 : 0;
        return n;
    }

private:
    std::vector<Cell> cells;
    std::vector<uint32_t> hist;

    static uint64_t mix(uint64_t a, uint64_t b) {
        a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
        return a;
    }
    static uint64_t hash_span(const uint32_t * p, int n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
        return h;
    }
    uint64_t hash_tail(int k) const {
        return hash_span(hist.data() + hist.size() - k, k);
    }
    Cell & slot(uint64_t key) { return cells[(size_t)(key % cells.size())]; }
    const Cell * find(uint64_t key) const {
        const Cell & c = cells[(size_t)(key % cells.size())];
        return (c.used && c.key == key) ? &c : nullptr;
    }
    static void bump(Cell & c, uint32_t tok) {
        for (int i = 0; i < TOP_M; ++i)
            if (c.cont[i].token == tok) { c.cont[i].count++; return; }
        int j = 0;
        for (int i = 1; i < TOP_M; ++i)
            if (c.cont[i].count < c.cont[j].count) j = i;
        c.cont[j] = {tok, 1}; // lossy top-M: evict the rarest continuation
    }
};

// MTP top-k + suffix candidates merged into up to `k` ranked children.
// Equal tokens take the max prior; suffix priors get the `trust` haircut
// since empirical replay rates overestimate on unseen contexts.
struct HybridProposer : TreeProposer {
    TreeProposer * mtp = nullptr;
    TreeProposer * suffix = nullptr;
    float   trust = 0.85f;
    int     k_per_node = 2; // plan: top-2 branching at W=16, depth <= 5
    float   floor = 0.02f;  // candidates below this prior are dead weight

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        SpecCand a[8], b[8];
        const int want = std::min<int>(k, 8);
        const int na = mtp ? mtp->propose(path, path_len, a, want) : 0;
        const int nb = suffix ? suffix->propose(path, path_len, b, want) : 0;
        for (int i = 0; i < nb; ++i) b[i].prior *= trust;
        int m = 0;
        for (int i = 0; i < na && m < k; ++i)
            if (a[i].prior >= floor) out[m++] = a[i];
        for (int j = 0; j < nb && m < k; ++j) {
            if (b[j].prior < floor) continue;
            bool dup = false;
            for (int i = 0; i < m; ++i)
                if (out[i].token == b[j].token) {
                    out[i].prior = std::max(out[i].prior, b[j].prior);
                    dup = true;
                }
            if (!dup) out[m++] = b[j];
        }
        std::sort(out, out + m,
                  [](const SpecCand & x, const SpecCand & y) {
                      return x.prior > y.prior;
                  });
        return m;
    }
};

// ------------------------------------------------------------- tree builder
// Grows the proposal by repeatedly attaching the frontier candidate with the
// highest cumulative path prior — the greedy Sequoia schedule. The root's
// children anchor on the committed stream.
struct SpecTreeParams {
    uint32_t budget = 16;   // max nodes (the verifier's W)
    int      depth = 5;     // longest path below the anchor
    int      branch = 2;    // children offered per node
    float    floor = 0.02f; // path-score cutoff
};

inline void spec_tree_build(TreeProposer & prop, const uint32_t * ctx,
                            int ctx_len, const SpecTreeParams & p,
                            SpecTreeProposal & t) {
    struct Front {
        int32_t  parent;
        uint32_t token;
        float    prior;      // conditional
        float    path_score; // product of conditionals to the anchor
        int      depth;
        // heap is a max-heap on path_score * prior
        bool operator<(const Front & o) const {
            return path_score * prior < o.path_score * o.prior;
        }
    };
    std::priority_queue<Front> q;
    std::vector<uint32_t> path(ctx, ctx + ctx_len);
    SpecCand cands[8];

    // p.budget is caller input; nodes[] is fixed at MAX_W. Clamp so an
    // over-large budget cannot write past the array (and so remap[] in
    // AcceptMoePruner keeps its size assumption).
    const uint32_t budget =
        std::min<uint32_t>(p.budget, SpecTreeProposal::MAX_W);

    t.n = 0;
    // Root expansion conditions on the committed tail; child expansions on
    // tail + speculative chain (proposers only read the tail they need).
    const int nc0 = prop.propose(path.data(), ctx_len, cands, p.branch);
    for (int i = 0; i < nc0; ++i) {
        if (cands[i].prior < p.floor) continue;
        q.push({-1, cands[i].token, cands[i].prior, 1.0f, 0});
    }

    while (!q.empty() && t.n < budget) {
        const Front f = q.top();
        q.pop();
        const uint32_t idx = t.n;
        t.nodes[idx] = {f.parent, f.token, f.prior};
        t.n++;
        const float score = f.path_score * f.prior;
        if (f.depth + 1 > p.depth || score < p.floor) continue;

        // Rebuild the conditioning path ctx-tail + anchor..idx.
        std::vector<uint32_t> sub;
        sub.reserve((size_t) ctx_len + (size_t) f.depth + 2);
        sub.insert(sub.end(), ctx, ctx + ctx_len);
        sub.push_back(f.token);
        for (int32_t up = f.parent; up >= 0; up = t.nodes[up].parent)
            sub.push_back(t.nodes[up].token);
        std::reverse(sub.begin() + ctx_len, sub.end());
        const int nc = prop.propose(sub.data(), (int) sub.size(), cands,
                                    p.branch);
        for (int i = 0; i < nc; ++i) {
            if (cands[i].prior < p.floor) continue;
            q.push({(int32_t) idx, cands[i].token, cands[i].prior, score,
                    f.depth + 1});
        }
    }
}

// ------------------------------------------------------------- AcceptMoE
// Lossless branch pruning for expert-shared verify. Each node predicts the
// routed experts it will pull (key = layer * n_experts + expert); the pruner
// drops the leaves whose survival-per-unique-expert is worst until the
// tree's unique key count is under `ratio` times the pinned chain's. The
// pinned chain = the highest path-score leaf's ancestry — the chain a
// linear drafter would have offered anyway.
struct ExpertPredictor {
    virtual ~ExpertPredictor() = default;
    // Fill up to `k` predicted expert keys for `token` at `layer`.
    virtual int predict(uint32_t token, uint32_t layer, uint32_t * out,
                        int k) = 0;
};

struct AcceptMoeResult {
    uint32_t nodes_before = 0, nodes_after = 0;
    uint32_t unique_before = 0, unique_after = 0;
    uint32_t chain_unique = 0;
};

class AcceptMoePruner {
public:
    ExpertPredictor * src = nullptr;
    uint32_t n_layers = 40, n_experts = 256;
    int      k_per_layer = 8;   // predicted routed experts per layer
    float    ratio = 2.0f;      // unique-expert cap vs pinned chain

    // Prune `t` in place. Returns stats; `keys` (optional) receives each
    // kept node's predicted expert keys if non-null (sized W * L * k).
    AcceptMoeResult prune(SpecTreeProposal & t,
                          uint32_t * keys_out = nullptr) const {
        AcceptMoeResult r;
        r.nodes_before = t.n;
        r.nodes_after = t.n;
        if (t.n > SpecTreeProposal::MAX_W) return r; // cannot represent it
        const uint32_t per_node = n_layers * (uint32_t) k_per_layer;
        std::vector<std::vector<uint32_t>> keys(t.n);
        for (uint32_t i = 0; i < t.n; ++i) {
            keys[i].reserve(per_node);
            for (uint32_t l = 0; l < n_layers; ++l) {
                uint32_t tmp[16];
                const int nk = src->predict(t.nodes[i].token, l, tmp,
                                            std::min<int>(k_per_layer, 16));
                for (int j = 0; j < nk; ++j)
                    keys[i].push_back(l * n_experts + tmp[j]);
            }
            std::sort(keys[i].begin(), keys[i].end());
            keys[i].erase(std::unique(keys[i].begin(), keys[i].end()),
                          keys[i].end());
        }
        std::vector<bool> keep(t.n, true);
        std::vector<int> kids(t.n, 0);
        for (uint32_t i = 0; i < t.n; ++i)
            if (t.nodes[i].parent >= 0) kids[t.nodes[i].parent]++;

        // Pinned chain: ancestry of the highest path-score leaf.
        std::vector<float> pscore(t.n);
        for (uint32_t i = 0; i < t.n; ++i)
            pscore[i] = t.nodes[i].prior *
                        (t.nodes[i].parent >= 0 ? pscore[t.nodes[i].parent]
                                                : 1.0f);
        uint32_t best = 0;
        for (uint32_t i = 0; i < t.n; ++i)
            if (kids[i] == 0 && pscore[i] > pscore[best]) best = i;
        std::vector<bool> pinned(t.n, false);
        for (int32_t u = (int32_t) best; u >= 0; u = t.nodes[u].parent)
            pinned[u] = true;

        auto count_unique = [&](const std::vector<bool> & mask) {
            std::vector<char> seen(n_layers * n_experts, 0);
            uint32_t n = 0;
            for (uint32_t i = 0; i < t.n; ++i)
                if (mask[i])
                    for (uint32_t k : keys[i])
                        if (!seen[k]) { seen[k] = 1; ++n; }
            return n;
        };
        r.chain_unique = count_unique(pinned);
        r.unique_before = count_unique(keep);
        const uint32_t allowed =
            (uint32_t) std::ceil((double) r.chain_unique * (double) ratio);

        std::vector<uint32_t> refcount(n_layers * n_experts, 0);
        for (uint32_t i = 0; i < t.n; ++i)
            for (uint32_t k : keys[i]) refcount[k]++;
        uint32_t unique = r.unique_before;

        // Greedy leaf deletion: drop the unpinned leaf minimizing
        // survival-per-unique-freed until under the cap.
        while (unique > allowed) {
            int pick = -1;
            float pick_cost = INFINITY;
            for (uint32_t i = 0; i < t.n; ++i) {
                if (!keep[i] || pinned[i] || kids[i] > 0) continue;
                uint32_t excl = 0;
                for (uint32_t k : keys[i]) excl += refcount[k] == 1 ? 1 : 0;
                const float cost = pscore[i] / (float) (excl + 1);
                if (cost < pick_cost) { pick_cost = cost; pick = (int) i; }
            }
            if (pick < 0) break; // nothing left but the pinned chain
            keep[pick] = false;
            if (t.nodes[pick].parent >= 0) kids[t.nodes[pick].parent]--;
            for (uint32_t k : keys[pick])
                if (--refcount[k] == 0) --unique;
        }
        r.unique_after = unique;

        // Compact kept nodes, remapping parents.
        SpecTreeProposal out;
        int32_t remap[SpecTreeProposal::MAX_W];
        uint32_t ko = 0;
        for (uint32_t i = 0; i < t.n; ++i) {
            if (!keep[i]) { remap[i] = -2; continue; }
            remap[i] = (int32_t) out.n;
            SpecTreeNode nd = t.nodes[i];
            out.nodes[out.n++] = nd;
            if (keys_out)
                for (uint32_t k : keys[i]) keys_out[ko++] = k;
        }
        for (uint32_t i = 0; i < out.n; ++i)
            if (out.nodes[i].parent >= 0)
                out.nodes[i].parent = remap[out.nodes[i].parent];
        t = out;
        r.nodes_after = out.n;
        return r;
    }
};

// ------------------------------------------------------- one-call pipeline
// The hand the worker lanes hold: observe() feeds committed/emitted tokens
// into the suffix table; propose() builds + prunes one SpecTreeProposal per
// managed round. `mtp` plugs in via MtpView (or any TreeProposer); leave it
// null for a suffix-only draft. `experts` plugs in via ExpertPredictor;
// leave it null to skip pruning (unique-expert accounting unbounded).
struct SpecTreeEngine {
    SuffixDraft    suffix;
    HybridProposer hybrid;
    AcceptMoePruner pruner;
    SpecTreeParams params;

    SpecTreeEngine() {
        hybrid.suffix = &suffix;
        hybrid.k_per_node = params.branch;
    }

    void observe(uint32_t tok) { suffix.observe(tok); }

    uint32_t propose(const uint32_t * ctx, int ctx_len,
                     SpecTreeProposal & out) {
        spec_tree_build(hybrid, ctx, ctx_len, params, out);
        if (pruner.src) pruner.prune(out);
        return out.n;
    }
};

// ------------------------------------------------------------ yield model
// Expected accepted tokens for a tree under per-rank accept probabilities:
// at each node the target's next token matches candidate rank j with
// probability acc[j], independent of depth (the plan's DP convention).
// E = sum over nodes of P(path to node fully accepted); the anchor row is
// not part of the tree, so this is the tree's own expected yield and the
// round emits E + 1 (bonus/rejection token) at most.
inline float spec_tree_expected(const SpecTreeProposal & t,
                                const float * acc, int n_acc) {
    if (t.n == 0) return 0.0f;
    std::vector<std::vector<uint32_t>> kids(t.n);
    std::vector<uint32_t> roots;
    for (uint32_t i = 0; i < t.n; ++i) {
        if (t.nodes[i].parent >= 0) kids[t.nodes[i].parent].push_back(i);
        else roots.push_back(i);
    }
    // Candidate rank = position by descending prior under its parent (and
    // among the anchor's children); acc[rank] is its conditional hit prob.
    auto by_prior = [&](uint32_t a, uint32_t b) {
        return t.nodes[a].prior > t.nodes[b].prior;
    };
    std::vector<float> e(t.n, 0.0f); // E[subtree rooted at i] incl. node i
    for (int32_t i = (int32_t) t.n - 1; i >= 0; --i) {
        std::vector<uint32_t> & ch = kids[i];
        std::sort(ch.begin(), ch.end(), by_prior);
        float sum = 0.0f;
        for (size_t j = 0; j < ch.size() && (int) j < n_acc; ++j)
            sum += acc[j] * e[ch[j]];
        e[i] = 1.0f + sum;
    }
    std::sort(roots.begin(), roots.end(), by_prior);
    float total = 0.0f;
    for (size_t j = 0; j < roots.size() && (int) j < n_acc; ++j)
        total += acc[j] * e[roots[j]];
    return total;
}
