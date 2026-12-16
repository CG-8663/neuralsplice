#include "ls_managed.h"
#include <cassert>
#include <cstdio>

int main() {
    const uint32_t draft[] = { 5, 6, 7 };
    {   // Full accept: all three proposals plus the target's next token, nothing to trim.
        const uint32_t argmax[] = { 5, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 4);
        assert(r.ok && r.accepted == 3 && r.emit == 4 && r.trim == 0);
    }
    {   // Reject at the second proposal: the correction replaces it, two rows roll back.
        const uint32_t argmax[] = { 5, 9, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 4);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 2);
        assert(managed_resolve(draft, 3, argmax, 4, 0).trim == 2);   // one submit of any width
    }
    {   // A later match never rescues a proposal behind a rejection.
        const uint32_t argmax[] = { 4, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 4);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 3);
    }
    {   // Scalar prefix verify stopped on the mismatch: its rows are all kept.
        const uint32_t argmax[] = { 5, 9 };
        const auto r = managed_resolve(draft, 3, argmax, 2, 1);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 0);
    }
    {   // No proposal is a plain decode step.
        const uint32_t argmax[] = { 8 };
        const auto r = managed_resolve(draft, 0, argmax, 1, 4);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 0);
    }
    {   // A short verify that did not end on a mismatch has no correction token to emit.
        const uint32_t argmax[] = { 5, 6 };
        assert(!managed_resolve(draft, 3, argmax, 2, 1).ok);
        assert(!managed_resolve(draft, 3, argmax, 0, 1).ok);
        const uint32_t early[] = { 4, 6 };   // stopped one row after the mismatch
        assert(!managed_resolve(draft, 3, early, 2, 1).ok);
        const uint32_t wide[] = { 5, 6, 7, 8, 9 };
        assert(!managed_resolve(draft, 3, wide, 5, 4).ok);
    }
    {   // A draft wider than one submit is verified in width-row blocks, and the chain stops after
        // the block that holds the first rejection: the rows to trim stay inside the last submit.
        const uint32_t d7[] = { 1, 2, 3, 4, 5, 6, 7 };
        const uint32_t all[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        auto r = managed_resolve(d7, 7, all, 8, 4);
        assert(r.ok && r.accepted == 7 && r.emit == 8 && r.trim == 0);
        const uint32_t first[] = { 1, 9, 3, 4 };          // rejected in the first block: one submit
        r = managed_resolve(d7, 7, first, 4, 4);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 2);
        const uint32_t edge[] = { 1, 2, 3, 9 };           // the first block rejects the next block's first row
        r = managed_resolve(d7, 7, edge, 4, 4);
        assert(r.ok && r.accepted == 3 && r.emit == 4 && r.trim == 0);
        const uint32_t second[] = { 1, 2, 3, 4, 5, 9, 7, 8 };
        r = managed_resolve(d7, 7, second, 8, 4);
        assert(r.ok && r.accepted == 5 && r.emit == 6 && r.trim == 2);
        const uint32_t ran_on[] = { 1, 9, 3, 4, 5, 6, 7, 8 };   // kept submitting past the rejection
        assert(!managed_resolve(d7, 7, ran_on, 8, 4).ok);
        assert(!managed_resolve(d7, 7, first, 2, 4).ok);        // stopped inside a block
        const uint32_t d4[] = { 1, 2, 3, 4 };                   // 4 + 1 rows
        const uint32_t five[] = { 1, 2, 3, 4, 5 };
        r = managed_resolve(d4, 4, five, 5, 4);
        assert(r.ok && r.accepted == 4 && r.emit == 5 && r.trim == 0);
    }
    {   // Split VERIFY: on by default exactly when a drafter is attached; the flag overrides both ways.
        assert(q4_split_wanted(nullptr, true) && !q4_split_wanted(nullptr, false));
        assert(q4_split_wanted("1", false) && q4_split_wanted("1", true));
        assert(!q4_split_wanted("0", true) && !q4_split_wanted("0", false) && !q4_split_wanted("", true));
    }
    std::puts("PASS managed round resolution");
}
