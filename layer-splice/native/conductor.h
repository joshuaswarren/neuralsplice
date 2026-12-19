#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace conductor {
using Word = std::atomic<uint64_t>;
static_assert(Word::is_always_lock_free);

struct Sample {
    uint32_t token, offered, accepted, us;
    bool copied, filtered = false;
};

// Single producer. Atomic payloads keep even an overrun during a read data-race free.
struct alignas(64) Slot {
    Word stamp{0}, result{0}, timing{0};

    void put(uint64_t seq, Sample s) {
        stamp.store(seq * 2 - 1);
        result.store(s.token | (uint64_t(s.offered) << 32) | (uint64_t(s.accepted) << 48));
        timing.store(s.us | (uint64_t(s.copied) << 32) | (uint64_t(s.filtered) << 33));
        stamp.store(seq * 2);
    }
    bool get(uint64_t seq, Sample & s) const {
        if (stamp.load() != seq * 2) return false;
        const auto a = result.load(), b = timing.load();
        s = {uint32_t(a), uint16_t(a >> 32), uint32_t(a >> 48), uint32_t(b), bool((b >> 32) & 1), bool(b >> 33)};
        return stamp.load() == seq * 2;
    }
};

struct Plan {
    unsigned k = 1, width = 2;
    bool fresh = false;
};

struct Policy {
    std::array<uint32_t, 16> recent{};
    unsigned cursor = 0, count = 0, pause = 0, models = 0;
    double hit = 0.65, plain = 0, cost = 0, emitted = 0;

    Plan update(Sample s) {
        recent[cursor++ % recent.size()] = s.token;
        count = std::min(count + 1, unsigned(recent.size()));
        double entropy = 0;
        unsigned repeats = 0;
        for (unsigned i = 0; i < count; ++i) {
            auto first = recent.begin(), end = first + count;
            auto n = std::count(first, end, recent[i]);
            entropy += std::log2(double(count) / n) / count;
            repeats += n > 1;
        }
        if (!s.offered && !s.filtered) {
            if (s.us) plain = plain ? 0.75 * plain + 0.25 * s.us : s.us;
            if (pause) --pause;
        } else if (!s.copied) {
            ++models;
            hit = 0.82 * hit + 0.18 * s.accepted / std::max(1u, s.offered);
            cost = 0.82 * cost + s.us;
            emitted = 0.82 * emitted + 1 + s.accepted;
            const bool diverse = count >= 8 && entropy >= std::log2(count) - 0.5;
            // Only a new failed model probe can start a pause. Plain rounds cannot renew it.
            const bool losing = hit < 0.38 && (!plain || cost > emitted * plain);
            pause = models >= 4 && diverse && !s.accepted && losing ? 4 : 0;
        }
        return {pause ? 0u : hit > 0.76 ? 2u : 1u, repeats * 3 >= count ? 4u : 2u, true};
    }
};

class Sidecar {
    std::array<Slot, 64> ring;
    alignas(64) Word newest{0}, boundary{0};
    uint64_t seq = 0, start = 0;
    alignas(64) Word advisory{0};
    std::atomic<bool> stop{false};
    std::thread thread;

    void run() {
        Policy policy;
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const auto end = newest.load();
            if (seen == end) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            auto floor = std::max(boundary.load(), end > ring.size() ? end - ring.size() : 0);
            if (seen < floor) {
                seen = floor;
                policy = {};
            }
            while (seen < end) {
                Sample s{};
                ++seen;
                if (!ring[seen % ring.size()].get(seen, s)) {
                    policy = {};
                    continue;
                }
                const auto p = policy.update(s);
                advisory.store((seen << 8) | (p.width << 4) | p.k, std::memory_order_release);
            }
        }
    }

public:
    Sidecar() : thread(&Sidecar::run, this) {}
    ~Sidecar() { stop.store(true); thread.join(); }
    void reset() {
        start = ++seq;
        boundary.store(start);
        newest.store(start);
    }
    void push(Sample s) {
        ++seq;
        ring[seq % ring.size()].put(seq, s);
        newest.store(seq);
    }
    Plan read() const {
        const auto word = advisory.load(std::memory_order_acquire);
        const auto stamp = word >> 8;
        if (stamp <= start || seq - stamp > 2) return {};
        return {unsigned(word & 15), unsigned((word >> 4) & 15), true};
    }
};

// A bounded suffix tree frontier. Expand up to four continuations but verify only the best path.
struct Index {
    struct Path { size_t start = 0; int n = 0; };
    using Bucket = std::array<uint32_t, 4>;
    std::array<Bucket, 4096> ends{};
    size_t prompt = 0;

    static size_t key(uint32_t a, uint32_t b, uint32_t c) {
        return ((a * 1000003u + b) * 1000003u + c) % 4096;
    }
    void append(const std::vector<uint32_t> & h, size_t from) {
        for (size_t i = std::max(from, size_t(2)); i < h.size(); ++i) {
            auto & b = ends[key(h[i - 2], h[i - 1], h[i])];
            b = {uint32_t(i + 1), b[0], b[1], b[2]};
        }
    }
    void prefill(const std::vector<uint32_t> & h) {
        ends = {};
        prompt = h.size();
        append(h, 0);
    }
    Path find(const std::vector<uint32_t> & h, uint32_t anchor, unsigned width, int cap) const {
        const size_t len = h.size();
        if (len < 4 || !cap) return {};
        const auto & b = ends[key(h[len - 2], h.back(), anchor)];
        Path best;
        size_t longest = 5;
        for (unsigned j = 0; j < std::min(width, 4u); ++j) {
            const size_t at = b[j];
            if (!at || at >= len || h[at - 1] != anchor) continue;
            size_t matched = 1;
            while (matched < at && matched < 24 && h[at - matched - 1] == h[len - matched]) ++matched;
            const int n = std::min({cap, int(len - at), 3});
            if (matched < longest || (matched == longest && n <= best.n)) continue;
            longest = matched;
            best = {at, n};
        }
        return best;
    }
};

// Only optional host prefix checkpoints compete with decode memory. Never shrink live target KV.
inline size_t snapshot_budget(size_t limit, size_t depth) {
    return depth < 256 ? 0 : depth < 2048 ? limit / 2 : limit;
}
} // namespace conductor
