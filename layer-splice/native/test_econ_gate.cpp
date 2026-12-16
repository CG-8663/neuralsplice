// Unit test for the managed-decode economics gate (econ_gate.h).
// Pins the three reviewed cases: an offered-0 session must never trip, a drafter
// that offers every round still gets judged (the W=1 pace comes from the forced
// anchor rounds), and a losing session recovers through probe bursts.

#include "econ_gate.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; } } while (0)

// Modelled M1 Max submit costs (us): a W-row verify submit is ~24ms + ~13ms/row.
static uint32_t verify_of(uint32_t rows) { return 24000 + 13000 * rows; }

// Feed one round the way the worker does: when the gate is not drafting, the
// caller submits the anchor row alone (rows 1, plain cost, one token).
static void step(EconGate &g, uint32_t offered, uint32_t rows, uint32_t verify,
                 uint32_t draft, uint32_t emit) {
    if (g.drafting()) {
        g.observe(rows, verify, draft, 300, emit, offered);
    } else {
        g.observe(1, verify_of(1), 0, 300, 1, 0);
    }
}

int main() {
    // Offered-0 sessions must never trip: the draft+commit overhead the managed
    // side carries is not a loss (this is the #125 597.30 vs 597.26 false trip).
    {
        EconGate g;
        for (int i = 0; i < 200; ++i) step(g, 0, 1, verify_of(1), 400, 1);
        CHECK(!g.off);
        CHECK(g.w1_us() > 0);
    }
    // A drafter offering every round never yields an anchor round, yet the gate
    // still fires: the forced early anchor calibrates W=1 and row variance fits
    // the rest. Clearly losing (verify 76ms + 55ms waste, 1 tok/round vs ~37ms).
    {
        EconGate g;
        int anchors = 0, rounds = 0;
        for (int i = 0; i < 200 && !g.off; ++i, ++rounds) {
            if (!g.drafting()) anchors++;
            step(g, 3, 3 + (i % 3), verify_of(3 + (i % 3)) + 50000, 5000, 1);
        }
        CHECK(anchors >= 1);
        CHECK(g.off);
        CHECK(rounds < 120);   // fired promptly, not after the session ends
    }
    // A winning drafter stays on: cheap verify, 4 tokens a round.
    {
        EconGate g;
        for (int i = 0; i < 150; ++i) step(g, 3, 4, verify_of(4), 2000, 4);
        CHECK(!g.off);
    }
    // Late-onset winner: silent early (offered 0), then sustained wins - the
    // sliding window holds only offered rounds, so it never trips.
    {
        EconGate g;
        for (int i = 0; i < 20; ++i) step(g, 0, 1, verify_of(1), 400, 1);
        for (int i = 0; i < 80; ++i) step(g, 5, 6, verify_of(6), 2000, 6);
        CHECK(!g.off);
    }
    // Marginal loss within the 5% margin does not trip.
    {
        EconGate g;
        for (int i = 0; i < 80; ++i)
            step(g, 3, 4, verify_of(4), 1000, 2);  // ~39.2ms/tok vs ~37.0 plain
        CHECK(!g.off);
    }
    // Recovery: a losing session trips, probes after PROBE_EVERY off rounds,
    // and re-enables when the probe wins.
    {
        EconGate g;
        for (int i = 0; i < 200 && !g.off; ++i)
            step(g, 3, 4, verify_of(4) + 60000, 5000, 1);
        CHECK(g.off);
        for (int i = 0; i < (int) EconGate::PROBE_EVERY; ++i)
            step(g, 0, 1, verify_of(1), 0, 1);
        CHECK(g.drafting());   // probe armed
        for (int i = 0; i < (int) EconGate::PROBE_LEN; ++i)
            step(g, 5, 6, verify_of(6), 1000, 6);   // winning probe
        CHECK(!g.off);
    }
    // A losing probe keeps the gate off and a later probe still gets its shot.
    {
        EconGate g;
        for (int i = 0; i < 200 && !g.off; ++i)
            step(g, 3, 4, verify_of(4) + 60000, 5000, 1);
        CHECK(g.off);
        for (int i = 0; i < (int) EconGate::PROBE_EVERY; ++i)
            step(g, 0, 1, verify_of(1), 0, 1);
        CHECK(g.drafting());
        for (int i = 0; i < (int) EconGate::PROBE_LEN; ++i)
            step(g, 3, 4, verify_of(4) + 60000, 5000, 1);
        CHECK(g.off);
        CHECK(!g.drafting());
    }
    if (fails == 0) printf("test_econ_gate: ok\n");
    return fails ? 1 : 0;
}
