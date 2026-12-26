// One decode step: compact ready rows for each immutable prefix, in arrival
// order within that prefix. The caller owns prefill, tail growth and completion.
// Nothing here waits for a cohort to fill.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace ls::shared_prefix {

inline constexpr unsigned cohort = 8;
inline constexpr unsigned max_agents = 2 * cohort;
inline constexpr unsigned chunk_tokens = 512;

// A key identifies one exact immutable KV snapshot (including generation and
// layout), not a token count, approximate match, or recycled cache slot.
using PrefixId = std::uint64_t;
struct Batch {
    PrefixId prefix;
    std::array<std::size_t, max_agents> input_rows{};  // packed row -> original ready row
    unsigned size = 0;
};

inline std::vector<Batch> schedule(std::span<const PrefixId> ready) {
    // Collect by first-seen key, then emit one wave of up to 16 per prefix
    // before taking another wave from any hot prefix.
    struct Group { PrefixId prefix; std::vector<std::size_t> rows; };
    std::vector<Group> groups;
    std::unordered_map<PrefixId, std::size_t> index;
    for (std::size_t row = 0; row < ready.size(); ++row) {
        const auto [it, inserted] = index.try_emplace(ready[row], groups.size());
        if (inserted) groups.push_back({ready[row], {}});
        groups[it->second].rows.push_back(row);
    }
    // Drop exhausted groups in-place so a hot prefix does not force repeated
    // scans over unrelated singleton prefixes.
    std::vector<std::size_t> active(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) active[i] = i;
    std::vector<Batch> result;
    for (std::size_t base = 0; !active.empty(); base += max_agents) {
        std::size_t next = 0;
        for (auto i : active) {
            const auto &group = groups[i];
            auto &batch = result.emplace_back(Batch{group.prefix});
            batch.size = static_cast<unsigned>(std::min<std::size_t>(max_agents, group.rows.size() - base));
            std::copy_n(group.rows.begin() + base, batch.size, batch.input_rows.begin());
            if (base + batch.size < group.rows.size()) active[next++] = i;
        }
        active.resize(next);
    }
    return result;
}

struct Dispatch {
    unsigned tiled_groups;  // x = 2 for 16 rows; each group reuses K/V across eight
    unsigned scalar_groups; // independent B=1 groups, launched together
    unsigned scalar_base;
};

constexpr Dispatch dispatch(unsigned agents, bool shared = true) {
    const unsigned tiles = shared ? agents / cohort : 0;
    return {tiles, agents - tiles * cohort, tiles * cohort};
}

constexpr unsigned prefix_stride(unsigned tokens) { return (tokens + 7) / 8 * 8; }
constexpr unsigned prefix_parts(unsigned tokens) { return (tokens + chunk_tokens - 1) / chunk_tokens; }

}  // namespace ls::shared_prefix
