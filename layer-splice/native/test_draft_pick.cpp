#include "draft_pick.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <random>
#include <vector>

static void exact_pick(const float *row, int n) {
    int id = 0;
    float top = row[0], second = -INFINITY;
    for (int i = 1; i < n; ++i) {
        if (row[i] > top) {
            id = i;
            second = top;
            top = row[i];
        } else if (row[i] > second) {
            second = row[i];
        }
    }
    const float gap = top - second;
    const auto pick = draft_pick(row, n);
    assert(pick.id == id);
    assert(std::memcmp(&pick.gap, &gap, sizeof gap) == 0);
}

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

    // A winner or runner-up at either side of a window, including vector tails.
    std::mt19937 rng(42);
    for (int offset : {0, 1, 3, 7}) {
        for (int n : {1, 16, 63, 64, 65, 66, 128, 129, 130, 255, 256, 257, 258, 151936, 248320}) {
            row.resize(n + offset);
            float *x = row.data() + offset;
            for (int i = 0; i < n; ++i) x[i] = float(i);
            exact_pick(x, n);
            for (int i = 0; i < n; ++i) x[i] = float(int(rng() % 257) - 128);
            exact_pick(x, n);
            std::fill_n(x, n, -INFINITY);
            exact_pick(x, n);
            for (int i : {0, 1, 16, 32, 64, 65, 128, 129, n - 1}) {
                if (i >= n) continue;
                x[i] = INFINITY;
                exact_pick(x, n);
                x[i] = NAN;
                exact_pick(x, n);
                x[i] = i % 2 ? -0.0f : 0.0f;
                exact_pick(x, n);
            }
        }
    }
}
