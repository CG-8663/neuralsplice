#pragma once
#include <cmath>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

struct DraftPick { int id; float gap; };

// Walk contenders in token order: equal winners keep the first ID and give zero margin.
static inline DraftPick draft_pick(const float * x, int n) {
    int best = 0;
    float top = x[0], second = -INFINITY;
    for (int i = 1; i < n; ++i) {
#ifdef __SSE2__
        if (n - i >= 16) {
            const __m128 limit = _mm_set1_ps(second);
            const __m128 a = _mm_or_ps(_mm_cmpgt_ps(_mm_loadu_ps(x + i), limit),
                                       _mm_cmpgt_ps(_mm_loadu_ps(x + i + 4), limit));
            const __m128 b = _mm_or_ps(_mm_cmpgt_ps(_mm_loadu_ps(x + i + 8), limit),
                                       _mm_cmpgt_ps(_mm_loadu_ps(x + i + 12), limit));
            if (!_mm_movemask_ps(_mm_or_ps(a, b))) {
                i += 15;
                continue;
            }
        }
        if (n - i >= 4 && !_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(x + i), _mm_set1_ps(second)))) {
            i += 3;
            continue;
        }
#endif
        if (x[i] > second) {
            if (x[i] > top) {
                second = top;
                top = x[i];
                best = i;
            } else second = x[i];
        }
    }
    return {best, top - second};
}
