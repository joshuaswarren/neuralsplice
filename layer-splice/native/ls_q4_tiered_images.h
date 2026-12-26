// Exact prefix images, not an attention index: never select a subset of KV bytes.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

enum class LsQ4Tier : size_t { hot, ram, disk, miss };

// One bounded directory across tiers. Each image is the eviction unit for its
// (owner, epoch, token boundary); the bytes of all its blocks move together.
// Frequency=false is the matched pure-LRU control, with the same storage path.
template<class Image, bool Frequency = true>
class LsQ4TieredImages {
    using Tier = LsQ4Tier;
    using Owner = std::array<uint8_t, 32>;
    static constexpr size_t slots_per_tier = 16;
    static constexpr unsigned max_heat = 15;
    static constexpr uint64_t aging_interval = 64;

    struct Usage { size_t cap = 0, bytes = 0, slots = 0; };
    struct Entry {
        Image image;
        std::vector<int32_t> ids;
        Owner owner{};
        uint64_t epoch = 0, used = 0;
        size_t bytes = 0;
        unsigned heat = 0;
        int first = 0;
        Tier tier = Tier::miss;
        bool tagged = false, boundary = false;
    };
    std::array<Usage, 3> usage_{};
    std::array<Entry, 3 * slots_per_tier> entries_{};
    // Stable slots let promotion and demotion leave the prefix order alone.
    std::array<uint8_t, 3 * slots_per_tier> by_length_{};
    size_t live_ = 0;
    Owner owner_{};
    uint64_t epoch_ = 0, tick_ = 0;
    bool tagged_ = false;

    Usage& usage(Tier t) { return usage_[size_t(t)]; }
    const Usage& usage(Tier t) const { return usage_[size_t(t)]; }
    static Tier next(Tier t) { return Tier(size_t(t) + 1); }
    bool same_owner(const Entry& e) const {
        return e.tagged == tagged_ && (!tagged_ || (e.owner == owner_ && e.epoch == epoch_));
    }
    unsigned heat(const Entry& e) const {
        if constexpr (!Frequency) return 0;
        return e.heat >> std::min<uint64_t>(4, tick_ / aging_interval - e.used / aging_interval);
    }
    void touch(Entry& e) {
        e.heat = std::min(max_heat, heat(e) + 1);
        e.used = tick_;
    }
    Entry* find(const int32_t* ids, int n, int chunk) {
        return const_cast<Entry*>(std::as_const(*this).find(ids, n, chunk));
    }
    const Entry* find(const int32_t* ids, int n, int chunk) const {
        for (size_t i = 0; i < live_; ++i) {
            const Entry& e = entries_[by_length_[i]];
            const int len = static_cast<int>(e.ids.size());
            if (len > n) continue;
            if (len < n && chunk == 0) break;
            if (!same_owner(e)) continue;
            if (len != n && (!e.boundary || len % chunk != 0)) continue;
            if (std::equal(e.ids.begin(), e.ids.end(), ids)) return &e;
        }
        return nullptr;
    }
    void index(const Entry& e) {
        auto end = by_length_.begin() + live_;
        auto at = std::upper_bound(by_length_.begin(), end, e.ids.size(),
                                  [&](size_t len, uint8_t slot) { return len > entries_[slot].ids.size(); });
        std::move_backward(at, end, end + 1);
        *at = static_cast<uint8_t>(&e - entries_.data());
        ++live_;
    }
    Entry* victim(Tier tier, unsigned max_priority, const Entry* pinned = nullptr) {
        Entry* best = nullptr;
        unsigned priority = max_priority;
        for (Entry& e : entries_) {
            if (e.tier != tier || &e == pinned) continue;
            const unsigned h = heat(e);
            if (h <= priority && (!best || h < priority || e.used < best->used)) {
                best = &e;
                priority = h;
            }
        }
        return best;
    }
    void unaccount(const Entry& e) {
        Usage& u = usage(e.tier);
        --u.slots;
        u.bytes -= e.bytes;
    }
    void install(Entry& e, Tier tier, Image&& image) {
        e.image = std::move(image);
        e.tier = tier;
        Usage& u = usage(tier);
        ++u.slots;
        u.bytes += e.bytes;
    }
    void erase(Entry& e) {
        const auto end = by_length_.begin() + live_;
        const auto at = std::find(by_length_.begin(), end, &e - entries_.data());
        std::move(at + 1, end, at);
        --live_;
        unaccount(e);
        e = Entry{};
    }
    template<class Transfer>
    bool move_down(Entry& e, Transfer& transfer, const Entry* pinned = nullptr) {
        for (Tier dst = next(e.tier); dst != Tier::miss; dst = next(dst)) {
            if (!make_room(dst, e.bytes, heat(e), transfer, pinned)) continue;
            Image copy;
            if (!transfer(copy, dst, e.image, e.tier, e.bytes)) continue;
            unaccount(e);
            install(e, dst, std::move(copy));
            return true;
        }
        return false;
    }
    template<class Transfer>
    bool make_room(Tier tier, size_t bytes, unsigned priority, Transfer& transfer,
                   const Entry* pinned = nullptr) {
        const Usage& u = usage(tier);
        if (bytes > u.cap) return false;
        const size_t target = u.cap - bytes;
        if (u.slots < slots_per_tier && u.bytes <= target) return true;
        // Don't displace any images if the more valuable occupants alone
        // rule out admission. When there's room, victims are LFU then LRU.
        size_t protected_bytes = 0, protected_slots = 0;
        for (const Entry& e : entries_) {
            if (e.tier == tier && (&e == pinned || heat(e) > priority)) {
                protected_bytes += e.bytes;
                ++protected_slots;
            }
        }
        if (protected_slots == slots_per_tier || protected_bytes > target) return false;
        while (u.slots == slots_per_tier || u.bytes > target) {
            Entry& e = *victim(tier, priority, pinned);
            if (!move_down(e, transfer, pinned)) erase(e);
        }
        return true;
    }

public:
    size_t bytes(Tier tier) const { return usage(tier).bytes; }
    size_t limit(Tier tier) const { return usage(tier).cap; }
    size_t size(Tier tier) const { return usage(tier).slots; }
    Tier exact_tier(const int32_t* ids, int n) const {
        const Entry* e = find(ids, n, 0);
        return e ? e->tier : Tier::miss;
    }
    bool has_exact(const int32_t* ids, int n) const { return exact_tier(ids, n) != Tier::miss; }

    template<class Transfer>
    void pause(Transfer&& transfer) {
        if (!tagged_) return;
        for (Entry& e : entries_) {
            if (e.tier != Tier::hot || !same_owner(e)) continue;
            // Owner switches are also used for interleaved active turns. Keep
            // repeatedly used images until they age out or lose admission.
            if constexpr (Frequency) {
                if (heat(e) <= 1) move_down(e, transfer);
            }
        }
        tagged_ = false;
    }
    template<class Transfer>
    void select(const Owner& owner, uint64_t epoch, Transfer&& transfer) {
        if (tagged_ && owner_ == owner && epoch_ == epoch) return;
        pause(transfer);
        owner_ = owner;
        epoch_ = epoch;
        tagged_ = true;
    }
    template<class Transfer>
    void set_limit(Tier tier, size_t limit, Transfer&& transfer) {
        Usage& u = usage(tier);
        u.cap = limit;
        while (u.bytes > limit) {
            Entry& e = *victim(tier, max_heat);
            if (!move_down(e, transfer)) erase(e);
        }
    }
    template<class Capture, class Transfer>
    Tier save(const int32_t* ids, int n, int first, bool boundary, size_t bytes,
              Capture&& capture, Transfer&& transfer) {
        ++tick_;
        if (Entry* existing = find(ids, n, 0)) return existing->tier;
        for (Tier tier = Tier::hot; tier != Tier::miss; tier = next(tier)) {
            if (!make_room(tier, bytes, Frequency ? 1 : 0, transfer)) continue;
            Image image;
            if (!capture(image, tier, bytes)) continue;
            Entry& e = *std::find_if(entries_.begin(), entries_.end(),
                                     [](const Entry& x) { return x.tier == Tier::miss; });
            e.ids.assign(ids, ids + n);
            e.first = first;
            e.boundary = boundary;
            e.tagged = tagged_;
            e.owner = owner_;
            e.epoch = epoch_;
            e.bytes = bytes;
            touch(e);
            install(e, tier, std::move(image));
            index(e);
            return tier;
        }
        return Tier::miss;
    }
    // Returns the source tier (before promotion). A failed read invalidates
    // the whole image; retry the next longest exact boundary, or recompute.
    template<class Apply, class Transfer>
    Tier restore(const int32_t* ids, int n, int chunk, int& reused, int& first,
                 Apply&& apply, Transfer&& transfer, bool* attempted = nullptr) {
        ++tick_;
        if (attempted) *attempted = false;
        while (Entry* e = find(ids, n, chunk)) {
            if (attempted) *attempted = true;
            const int len = static_cast<int>(e->ids.size());
            const Tier source = e->tier;
            if (!apply(e->image, source, len, e->bytes)) {
                erase(*e);
                continue;
            }
            reused = len;
            first = e->first;
            touch(*e);
            if (source != Tier::hot && (!Frequency || heat(*e) > 1) &&
                make_room(Tier::hot, e->bytes, heat(*e), transfer, e)) {
                Image promoted;
                if (transfer(promoted, Tier::hot, e->image, source, e->bytes)) {
                    unaccount(*e);
                    install(*e, Tier::hot, std::move(promoted));
                }
            }
            return source;
        }
        return Tier::miss;
    }
};
