#include "ls_managed.h"
#include <cassert>
#include <cstdio>

int main() {
    const uint32_t draft[] = { 5, 6, 7 };
    {   // Full accept: all three proposals plus the target's next token, nothing to trim.
        const uint32_t argmax[] = { 5, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4);
        assert(r.ok && r.accepted == 3 && r.emit == 4 && r.trim == 0);
    }
    {   // Reject at the second proposal: the correction replaces it, two rows roll back.
        const uint32_t argmax[] = { 5, 9, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 2);
    }
    {   // A later match never rescues a proposal behind a rejection.
        const uint32_t argmax[] = { 4, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 3);
    }
    {   // Scalar prefix verify stopped on the mismatch: its rows are all kept.
        const uint32_t argmax[] = { 5, 9 };
        const auto r = managed_resolve(draft, 3, argmax, 2);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 0);
    }
    {   // No proposal is a plain decode step.
        const uint32_t argmax[] = { 8 };
        const auto r = managed_resolve(draft, 0, argmax, 1);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 0);
    }
    {   // A short verify that did not end on a mismatch has no correction token to emit.
        const uint32_t argmax[] = { 5, 6 };
        assert(!managed_resolve(draft, 3, argmax, 2).ok);
        assert(!managed_resolve(draft, 3, argmax, 0).ok);
        const uint32_t early[] = { 4, 6 };   // stopped one row after the mismatch
        assert(!managed_resolve(draft, 3, early, 2).ok);
        const uint32_t wide[] = { 5, 6, 7, 8, 9 };
        assert(!managed_resolve(draft, 3, wide, 5).ok);
    }
    {   // Split VERIFY: on by default exactly when a drafter is attached; the flag overrides both ways.
        assert(q4_split_wanted(nullptr, true) && !q4_split_wanted(nullptr, false));
        assert(q4_split_wanted("1", false) && q4_split_wanted("1", true));
        assert(!q4_split_wanted("0", true) && !q4_split_wanted("0", false) && !q4_split_wanted("", true));
    }
    std::puts("PASS managed round resolution");
}
