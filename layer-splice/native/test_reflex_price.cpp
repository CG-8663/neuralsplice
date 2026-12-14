#include "reflex_price.h"
#include <cassert>

int main() {
    reflex_price p;
    auto window = [&](int matches, int us) {
        for (int i = 0; i < 3; ++i) {
            assert(p.draft());
            p.observe(matches, us, 100);
        }
    };
    window(0, 150);
    window(1, 199); // matched token and target bonus: still profitable
    window(0, 150);
    window(0, 150);
    for (int i = 0; i < 6; ++i) assert(!p.draft() && !p.retired);
    window(2, 170); // the re-probe recovered
    window(0, 101);
    window(0, 101);
    assert(p.retired && !p.draft());
    p = {};
    for (int i = 0; i < 100; ++i) {
        assert(p.draft());
        p.observe(0, 9999, 0); // static controls
    }
}
