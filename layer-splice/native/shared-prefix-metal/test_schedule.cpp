#include "schedule.hpp"

#include <cassert>

using namespace ls::shared_prefix;

int main() {
    assert(schedule({}).empty());
    for (unsigned n = 1; n <= max_agents; ++n) {
        const std::vector<PrefixId> ready(n, 42);
        const auto batches = schedule(ready);
        assert(batches.size() == 1 && batches[0].size == n && batches[0].prefix == 42);
        for (unsigned i = 0; i < n; ++i) assert(batches[0].input_rows[i] == i);
        const auto plan = dispatch(n);
        assert(plan.tiled_groups == n / 8 && plan.scalar_groups == n % 8);
        assert(plan.scalar_base == n - n % 8);
        const auto baseline = dispatch(n, false);
        assert(baseline.tiled_groups == 0 && baseline.scalar_groups == n && baseline.scalar_base == 0);
    }

    // A hot prefix spans three waves. Interleaved, numerically adjacent
    // snapshot IDs must neither alias nor starve behind that hot prefix.
    std::vector<PrefixId> ready(37, 41);
    ready[1] = ready[24] = 42;
    ready[3] = 43;
    const auto batches = schedule(ready);
    assert(batches.size() == 5);
    assert(batches[0].prefix == 41 && batches[0].size == 16);
    assert(batches[1].prefix == 42 && batches[1].size == 2);
    assert(batches[2].prefix == 43 && batches[2].size == 1);
    assert(batches[3].prefix == 41 && batches[3].size == 16);
    assert(batches[4].prefix == 41 && batches[4].size == 2);
    std::unordered_map<PrefixId, std::size_t> previous;
    std::vector<unsigned> seen(ready.size());
    for (const auto &batch : batches) {
        for (unsigned i = 0; i < batch.size; ++i) {
            const auto row = batch.input_rows[i];
            assert(row < ready.size() && ready[row] == batch.prefix);
            assert(previous[batch.prefix] <= row);
            previous[batch.prefix] = row + 1;
            ++seen[row];
        }
    }
    assert(std::all_of(seen.begin(), seen.end(), [](auto n) { return n == 1; }));
    for (unsigned n = 1; n <= 1025; ++n) {
        assert(prefix_stride(n) >= n && prefix_stride(n) < n + 8 && prefix_stride(n) % 8 == 0);
        assert(prefix_parts(n) * chunk_tokens >= n && (prefix_parts(n) - 1) * chunk_tokens < n);
    }
    assert(prefix_stride(0) == 0 && prefix_parts(0) == 0);
}
