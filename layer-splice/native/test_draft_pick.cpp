#include "draft_pick.h"
#include <algorithm>
#include <cassert>
#include <vector>

int main() {
    std::vector<float> row;
    for (int n = 1; n <= 257; ++n) {
        row.push_back(float((n * 37) % 61 - 30));
        auto sorted = row;
        std::sort(sorted.begin(), sorted.end());
        const auto pick = draft_pick(row.data(), n);
        assert(pick.id == std::find(row.begin(), row.end(), sorted.back()) - row.begin());
        assert(pick.gap == (n == 1 ? INFINITY : sorted.back() - sorted[n - 2]));
    }
    // Streaming-size rows, ties spanning SIMD groups and an incomplete tail.
    row.resize(151936, -100);
    for (int i : {1, 15, 16, 17, 1023, 151935}) {
        row[i] = 100;
        assert(draft_pick(row.data(), row.size()).id == i);
        row[i] = -100;
    }
    const float tied[] = { -5, 3, 1, 0, NAN, -1, 3, 1, 0 };
    const auto pick = draft_pick(tied, 9);
    assert(pick.id == 1 && pick.gap == 0);
}
