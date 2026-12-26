#pragma once
#include <cmath>
#include <cstdint>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define LS_DRAFT_PICK_SSE2 1
#include <emmintrin.h>
#endif

struct DraftPick { int id; float gap; };

#ifdef LS_DRAFT_PICK_SSE2
static inline __m128 draft_max16(const float *x, __m128 acc) {
    // MAXPS returns its second operand on NaN: ignore NaN logits by
    // keeping the non-NaN accumulator on the right.
    acc = _mm_max_ps(_mm_load_ps(x), acc);
    acc = _mm_max_ps(_mm_load_ps(x + 4), acc);
    acc = _mm_max_ps(_mm_load_ps(x + 8), acc);
    return _mm_max_ps(_mm_load_ps(x + 12), acc);
}
#endif

// Walk contenders in token order: equal winners keep the first ID and give zero margin.
static inline DraftPick draft_pick(const float * x, int n) {
    int best = 0;
    float top = x[0], second = -INFINITY;
    auto consider = [&](int i) {
        if (x[i] > second) {
            if (x[i] > top) {
                second = top;
                top = x[i];
                best = i;
            } else second = x[i];
        }
    };
    int i = 1;
#ifdef LS_DRAFT_PICK_SSE2
    for (; i < n && (reinterpret_cast<std::uintptr_t>(x + i) & 15); ++i) consider(i);
    for (; n - i >= 64; i += 64) {
        // A window cannot change the result unless some score beats the
        // runner-up. Only order contenders, and visit them in token order.
        const __m128 limit = _mm_set1_ps(second);
        const __m128 a = _mm_max_ps(draft_max16(x + i, limit), draft_max16(x + i + 16, limit));
        const __m128 b = _mm_max_ps(draft_max16(x + i + 32, limit), draft_max16(x + i + 48, limit));
        if (_mm_movemask_ps(_mm_cmpgt_ps(_mm_max_ps(a, b), limit))) {
            for (int j = i; j < i + 64; ++j) consider(j);
        }
    }
#endif
    for (; i < n; ++i) consider(i);
    return {best, top - second};
}
