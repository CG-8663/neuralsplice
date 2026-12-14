#pragma once
#include <cstdint>

struct reflex_price {
    int rounds = 0, losses = 0, cooldown = 0;
    int64_t debt_us = 0;
    bool probed = false, retired = false;

    bool draft() {
        if (!cooldown) return !retired;
        --cooldown;
        return false;
    }

    void observe(uint16_t matched, int64_t elapsed_us, int64_t plain_us) {
        if (!plain_us || elapsed_us <= 0) return;
        debt_us += elapsed_us - (matched + 1) * plain_us;
        if (++rounds < 3) return;
        losses = debt_us > 0 ? losses + 1 : 0;
        rounds = 0;
        debt_us = 0;
        if (losses < 2) return;
        losses = 0;
        // Keep draft KV warm for one bounded re-probe. Never resume once KV updates stop.
        if (probed) retired = true;
        else {
            probed = true;
            cooldown = 6;
        }
    }
};
