#pragma once
// Managed-decode economics gate - pure decision state, no hardware dependencies.
//
// A managed round costs draft + one W-row verify submit + commit and emits
// 1 + accepted tokens, so drafting only pays when offers land. The plain decode
// pace is the W=1 submit cost, recovered two ways from the (rows -> verify_us)
// stream: a least-squares fit when row counts vary, or the plain mean when every
// round already submits one row. The first managed round submits the anchor row
// alone whenever the pace is still unknown, which calibrates W=1 even when a
// drafter offers on every round.
//
// Only rounds that offered drafts count toward the managed pace, and the pace
// is a sliding window over the last WINDOW offered rounds so a drafter that
// turns good is not condemned by early misses. The comparison is symmetric:
// the plain side carries the same per-token commit overhead the managed side
// pays. A losing session goes off, then probes for PROBE_LEN rounds every
// PROBE_EVERY off rounds and re-enables when the probe wins.

#include <stdint.h>

struct EconGate {
    static constexpr uint32_t MIN_ROUNDS = 32;   // offered rounds before a trip is allowed
    static constexpr uint32_t WINDOW = 64;       // sliding window over offered rounds
    static constexpr uint64_t PROBE_EVERY = 64;  // off rounds between probe bursts
    static constexpr uint32_t PROBE_LEN = 8;     // rounds per probe burst
    static constexpr double MARGIN = 1.05;       // a trip needs a 5% loss, not noise

    // W=1 pace fit over every managed round: (verify rows, verify us).
    uint64_t rounds = 0;
    uint64_t sw = 0, sw2 = 0, sy = 0, swy = 0;

    // Sliding window over the last WINDOW offered rounds.
    static constexpr uint32_t WCAP = WINDOW;
    uint32_t w_head = 0, w_len = 0;
    uint64_t w_us[WCAP] = {}, w_toks[WCAP] = {}, w_commit[WCAP] = {};
    uint64_t win_us = 0, win_toks = 0, win_commit = 0;

    bool off = false;
    uint64_t off_rounds = 0;
    uint32_t probe_left = 0;

    // A round whose W=1 pace is unmeasured submits the anchor row alone.
    bool sampling_anchor() const { return !off && w1_us() < 0 && rounds % 16 == 0; }
    bool drafting() const { return !sampling_anchor() && (!off || probe_left > 0); }

    // The W=1 submit cost in microseconds, or <0 when not estimable yet.
    double w1_us() const {
        if (rounds == 0) return -1;
        const double n = (double) rounds;
        const double s = (double) sw;
        const double var = n * (double) sw2 - s * s;
        if (var > 0.5) {
            const double m = (n * (double) swy - s * (double) sy) / var;
            const double f = ((double) sy - m * s) / n;
            if (f >= 0 && m >= 0) return f + m;
            return -1;
        }
        return sw == rounds ? (double) sy / n : -1;
    }

    // Per-token cost of the offered-round window, or <0 while empty.
    double win_managed_us() const { return win_toks ? (double) win_us / win_toks : -1; }

    void clear_window() {
        w_head = w_len = 0;
        win_us = win_toks = win_commit = 0;
    }

    // One managed round. `offered` is the draft count the drafter produced;
    // when drafting() was false the caller passes the anchor-only numbers.
    void observe(uint32_t rows, uint32_t verify_us, uint32_t draft_us,
                 uint32_t commit_us, uint32_t emit, uint32_t offered) {
        rounds += 1;
        sw += rows;
        sw2 += (uint64_t) rows * rows;
        sy += verify_us;
        swy += (uint64_t) rows * verify_us;

        if (off) {
            off_rounds += 1;
            if (probe_left == 0 && off_rounds % PROBE_EVERY == 0) probe_left = PROBE_LEN;
        }
        if (drafting() && offered > 0) {
            const uint64_t us = (uint64_t) draft_us + verify_us + commit_us;
            if (w_len == WCAP) {
                win_us -= w_us[w_head];
                win_toks -= w_toks[w_head];
                win_commit -= w_commit[w_head];
            } else {
                w_len += 1;
            }
            w_us[w_head] = us;
            w_toks[w_head] = emit;
            w_commit[w_head] = commit_us;
            w_head = (w_head + 1) % WCAP;
            win_us += us;
            win_toks += emit;
            win_commit += commit_us;
        }
        if (probe_left > 0) {
            if (--probe_left == 0) {
                const double w1 = w1_us();
                const double probe = win_managed_us();
                if (w1 > 0 && probe > 0 &&
                    probe <= w1 + (double) win_commit / win_toks) {
                    off = false;
                    off_rounds = 0;
                }
                clear_window();
            }
        } else if (!off && w_len >= MIN_ROUNDS && win_toks > 0) {
            const double w1 = w1_us();
            const double plain = w1 + (double) win_commit / win_toks;
            if (w1 > 0 && (double) win_us / win_toks > plain * MARGIN) {
                off = true;
                off_rounds = 0;
                clear_window();
            }
        }
    }
};
