#include "ls_q4_kv.h"
#include "ls_q4_prefix.h"
#include "ls_q4_tiered_images.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using Tier = LsQ4Tier;
struct HostImage { std::vector<uint8_t> bytes; };
static bool transfer(HostImage& dst, Tier, const HostImage& src, Tier, size_t) {
    dst = src;
    return true;
}

struct CpuQ4Engine {
    LsQ4TieredImages<HostImage> images;
    std::vector<int32_t> state;
    int calls = 0;
    int restored = 0;
    int fail_restores = 0;
    bool reject_saves = false;
    int chunk = 4;

    CpuQ4Engine() {
        set_limit(Tier::hot, 256u << 20);
        set_limit(Tier::ram, 256u << 20);
    }
    void set_limit(Tier tier, size_t cap) { images.set_limit(tier, cap, transfer); }
    int pos() const { return static_cast<int>(state.size()); }
    int chunk_size() const { return chunk; }
    void reset() { state.clear(); }
    void reset_suffix(const int32_t*, int) {}
    void snapshots_set_owner(const std::array<uint8_t, 32>& id, uint64_t e) {
        images.select(id, e, transfer);
    }
    void snapshots_clear_owner() { images.pause(transfer); }
    bool snapshot_has_exact(const int32_t* ids, int n) const { return images.has_exact(ids, n); }
    template<class Apply>
    bool snapshot_restore(const int32_t* ids, int n, int ch, int& reused, int& next,
                          Apply&& apply, bool* attempted) {
        return images.restore(ids, n, ch, reused, next, [&](const HostImage& image, Tier, int count, size_t) {
            return apply(image, count);
        }, transfer, attempted) != Tier::miss;
    }
    bool prefill(const int32_t* ids, int n, std::vector<float>*, int& next, std::string&) {
        ++calls;
        state.insert(state.end(), ids, ids + n);
        next = state.back() * 17 + 3;
        return true;
    }
    size_t save_peak = 0;
    bool save_prefix(const int32_t* ids, int n, int first, bool boundary) {
        if (reject_saves) return false;
        const size_t bytes = state.size() * sizeof(int32_t);
        return images.save(ids, n, first, boundary, bytes, [&](HostImage& image, Tier tier, size_t cap) {
            assert(bytes == cap && images.bytes(tier) + bytes <= images.limit(tier));
            save_peak = std::max(save_peak, images.bytes(tier) + bytes);
            if (state.size() != static_cast<size_t>(n) || !std::equal(state.begin(), state.end(), ids)) return false;
            image.bytes.resize(bytes);
            std::memcpy(image.bytes.data(), state.data(), bytes);
            return true;
        }, transfer) != Tier::miss;
    }
    bool restore_prefix(const int32_t* ids, int n, const HostImage& image) {
        if (fail_restores > 0) { --fail_restores; return false; }
        if (image.bytes.size() != static_cast<size_t>(n) * sizeof(int32_t)) return false;
        state.resize(static_cast<size_t>(n));
        std::memcpy(state.data(), image.bytes.data(), image.bytes.size());
        if (!std::equal(state.begin(), state.end(), ids)) return false;
        ++restored;
        return true;
    }
    bool restore_prefix_exact(const int32_t* ids, int n, int& first) {
        int reused = 0;
        return snapshot_restore(ids, n, 0, reused, first, [&](const HostImage& image, int count) {
            return restore_prefix(ids, count, image);
        }, nullptr);
    }
};

static void run_prefix(LsQ4Prefix& prefix, CpuQ4Engine& engine,
                       const std::vector<int32_t>& ids, int& next, int& reused) {
    std::string err;
    assert(prefix.prefill(engine, ids.data(), static_cast<int>(ids.size()), nullptr,
                          next, reused, err));
    assert(err.empty());
    assert(engine.state == ids);
    assert(engine.pos() == static_cast<int>(ids.size()));
}

static void test_short_and_chunk_replay() {
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    const std::vector<int32_t> short_ids{2, 3};
    run_prefix(p, e, short_ids, next, reused);
    assert(reused == 0 && e.calls == 1);
    const int short_first = next;
    e.reset();
    run_prefix(p, e, short_ids, next, reused);
    assert(reused == 2 && next == short_first && e.calls == 1); // short prompts cache at n

    e.reset();
    const std::vector<int32_t> seed{1, 2, 3, 4};
    run_prefix(p, e, seed, next, reused);
    e.reset();
    const std::vector<int32_t> long_ids{1, 2, 3, 4, 5, 6, 7, 8, 9};
    run_prefix(p, e, long_ids, next, reused);
    assert(reused == 4);
    e.reset();
    const std::vector<int32_t> branch{1, 2, 3, 4, 5, 6, 70, 71, 72};
    run_prefix(p, e, branch, next, reused);
    assert(reused == 4 && e.calls == 6); // only a proven chunk boundary is replayed
}

static void test_owner_epoch_and_root_aba() {
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    std::array<uint8_t, 32> a{}, b{};
    a[0] = 0xA1; b[0] = 0xB2;
    const std::vector<int32_t> root{4, 5, 6, 7, 8}; // unaligned, longer than one chunk
    p.set_owner(a, 7);
    run_prefix(p, e, root, next, reused);
    const int root_first = next;
    assert(p.root(e, LSP1_ROOT_SNAP) == 0);
    const int calls_after_a = e.calls;
    const int32_t suffix_a[] = {90};
    std::string err;
    assert(p.prefill(e, suffix_a, 1, nullptr, next, reused, err));
    assert(e.state == std::vector<int32_t>({4,5,6,7,8,90}));
    assert(p.root(e, LSP1_ROOT_RESTORE) == 0);
    assert(e.pos() == 5 && e.state == root && p.first == root_first);

    p.set_owner(b, 3);
    e.reset();
    run_prefix(p, e, root, next, reused);
    assert(e.calls == calls_after_a + 3); // suffix append plus B cold prefill
    p.set_owner(a, 7);
    e.reset();
    const int before_aba = e.calls;
    run_prefix(p, e, root, next, reused);
    assert(reused == 5 && next == root_first && e.pos() == 5 && e.calls == before_aba);

    p.set_owner(a, 8); // same owner bytes, different epoch is a different namespace
    e.reset();
    const int before_epoch = e.calls;
    run_prefix(p, e, root, next, reused);
    assert(e.calls == before_epoch + 2);
    p.set_owner(a, 7);
    e.reset();
    const int before_old_epoch = e.calls;
    run_prefix(p, e, root, next, reused);
    assert(reused == 5 && next == root_first && e.calls == before_old_epoch);

    p.clear_owner();
    e.reset();
    const int before_anonymous = e.calls;
    run_prefix(p, e, root, next, reused);
    assert(e.calls == before_anonymous + 2); // anonymous cannot reuse tagged A
    assert(p.root(e, LSP1_ROOT_DROP | LSP1_ROOT_RESTORE) == 2);
    assert(p.root(e, LSP1_ROOT_DROP) == 0);
    assert(p.root(e, LSP1_ROOT_RESTORE) == 1); // DROP releases lease, preserves images
}

static void test_restore_failure_and_budget() {
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    const std::vector<int32_t> seed{10, 11, 12, 13};
    run_prefix(p, e, seed, next, reused);
    e.reset();
    const std::vector<int32_t> ids{10, 11, 12, 13, 14, 15, 16, 17};
    run_prefix(p, e, ids, next, reused);
    e.reject_saves = true; // observe invalidation without caching the recompute
    e.reset();
    e.fail_restores = 2; // reject exact and shorter aligned candidates
    const int calls_before = e.calls;
    run_prefix(p, e, ids, next, reused);
    assert(e.calls == calls_before + 1 && e.state == ids && e.images.size(Tier::hot) == 0);

    e.reject_saves = false;
    e.set_limit(Tier::hot, 4 * sizeof(int32_t));
    e.set_limit(Tier::ram, 4 * sizeof(int32_t));
    const std::vector<int32_t> tiny{1};
    e.reset();
    run_prefix(p, e, tiny, next, reused);
    const size_t retained = e.images.bytes(Tier::hot);
    const std::vector<int32_t> too_big{20,21,22,23,24};
    e.state = too_big; // a live, exact-size engine state; only the cache budget rejects it
    assert(!e.save_prefix(too_big.data(), static_cast<int>(too_big.size()), 1, false));
    assert(e.images.bytes(Tier::hot) == retained && e.images.has_exact(tiny.data(), 1));
}

static void test_lru_slots_and_byte_budget() {
    LsQ4TieredImages<HostImage, false> cache;
    auto save = [&](int32_t id, size_t bytes) {
        return cache.save(&id, 1, id + 100, true, bytes,
            [id](HostImage& image, Tier, size_t size) {
                image.bytes.assign(size, static_cast<uint8_t>(id));
                return true;
            }, transfer) == Tier::hot;
    };
    auto hit = [&](int32_t id) {
        int reused = 0, first = 0;
        return cache.restore(&id, 1, 0, reused, first,
            [](const HostImage& image, Tier, int, size_t) { return image.bytes.size() == 4; },
            transfer) == Tier::hot;
    };
    cache.set_limit(Tier::hot, 1024, transfer);
    for (int32_t i = 0; i < 16; ++i) assert(save(i, 4));
    assert(hit(0));
    assert(save(16, 4));
    const int32_t oldest = 0, second = 1, third = 2;
    assert(cache.size(Tier::hot) == 16 && cache.has_exact(&oldest, 1));
    assert(!cache.has_exact(&second, 1) && cache.has_exact(&third, 1));

    cache.set_limit(Tier::hot, 0, transfer);
    cache.set_limit(Tier::hot, 8, transfer);
    const int32_t id1 = 1, id2 = 2, id3 = 3;
    assert(save(id1, 4) && save(id2, 4));
    assert(hit(id1));
    assert(save(id3, 4));
    assert(cache.bytes(Tier::hot) == 8 && cache.has_exact(&id1, 1) && !cache.has_exact(&id2, 1) && cache.has_exact(&id3, 1));
    assert(!save(4, 12));
    assert(cache.bytes(Tier::hot) == 8 && cache.has_exact(&id1, 1) && cache.has_exact(&id3, 1));
}

static void test_snapshot_spills_to_host_tier() {
    // A snapshot over the device budget must park on the host tier and
    // still restore — the multi-turn 240K reuse case the VRAM cap ate.
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    e.set_limit(Tier::hot, 4 * sizeof(int32_t)); // device tier: 16 B
    std::vector<int32_t> big;
    for (int i = 0; i < 24; ++i) big.push_back(i + 1); // snapshot = 96 B
    run_prefix(p, e, big, next, reused);
    assert(reused == 0 && e.images.size(Tier::hot) == 0 && e.images.size(Tier::ram) == 1);

    e.reset();
    const int calls_before = e.calls;
    run_prefix(p, e, big, next, reused);
    assert(reused == 24 && e.calls == calls_before); // replayed from host, no recompute

    e.reset();
    std::vector<int32_t> longer = big;
    longer.push_back(40);
    longer.push_back(41);
    run_prefix(p, e, longer, next, reused);
    assert(reused == 24); // host image reused at its boundary, suffix fed

    // Host images restore exactly through the leased-root path too.
    std::array<uint8_t, 32> a{};
    a[0] = 0xA1;
    p.set_owner(a, 9);
    e.reset();
    run_prefix(p, e, big, next, reused);
    assert(p.root(e, LSP1_ROOT_SNAP) == 0);
    e.reset();
    assert(p.root(e, LSP1_ROOT_RESTORE) == 0);
    assert(e.pos() == 24 && e.state == big);
    p.clear_owner();
}

static void test_longest_match_across_tiers() {
    // A short device-resident ancestor must not shadow a longer host
    // snapshot — the restore picks the longest eligible candidate
    // across both tiers.
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    e.set_limit(Tier::hot, 4 * sizeof(int32_t)); // device tier: 16 B
    std::vector<int32_t> big;
    for (int i = 0; i < 24; ++i) big.push_back(i + 1);
    run_prefix(p, e, big, next, reused);            // 96 B -> host tier
    const std::vector<int32_t> short_ids{1, 2, 3, 4};
    e.reset();
    run_prefix(p, e, short_ids, next, reused);      // 16 B -> device tier
    assert(e.images.size(Tier::hot) == 1 && e.images.size(Tier::ram) == 1);

    e.reset();
    const int calls_before = e.calls;
    run_prefix(p, e, big, next, reused);
    assert(reused == 24 && e.calls == calls_before); // exact host entry, no recompute

    // A longer host boundary also beats a short device ancestor.
    CpuQ4Engine e2;
    LsQ4Prefix p2;
    e2.set_limit(Tier::hot, 4 * sizeof(int32_t));
    std::vector<int32_t> mid(big.begin(), big.begin() + 20); // 80 B -> host
    run_prefix(p2, e2, mid, next, reused);
    e2.reset();
    run_prefix(p2, e2, short_ids, next, reused);             // 16 B -> device
    e2.reset();
    const int calls2 = e2.calls;
    run_prefix(p2, e2, big, next, reused);
    assert(reused == 20 && e2.calls == calls2 + 1); // host boundary + 4-token suffix
}

static void test_save_peak_stays_in_budget() {
    // save() admits the fresh image inside its capture callback, before
    // evicting — reserve() must evict first so the transient pinned
    // peak never exceeds the tier budget on replacement saves.
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    e.set_limit(Tier::hot, 4 * sizeof(int32_t));      // device: 16 B
    e.set_limit(Tier::ram, 40 * sizeof(int32_t)); // host: 160 B
    std::vector<int32_t> a, b;
    for (int i = 0; i < 24; ++i) { a.push_back(i + 1); b.push_back(i + 100); }
    run_prefix(p, e, a, next, reused);  // 96 B -> host
    run_prefix(p, e, b, next, reused);  // 96 B -> host, evicts a first
    assert(e.save_peak <= e.images.limit(Tier::ram));
    assert(e.images.size(Tier::ram) == 1 && !e.images.has_exact(a.data(), 24)
           && e.images.has_exact(b.data(), 24));
}

static void test_host_snapshot_budget() {
    const size_t free_bytes = 2470000000ULL;
    std::istringstream vm("MemTotal: 32000000 kB\nMemFree: 2412109 kB\nMemAvailable: 19472656 kB\n");
    assert(ls_q4_host_snap_limit(vm, free_bytes / 2) == 19472656ULL * 512);

    std::istringstream empty("MemAvailable: 0 kB\n");
    assert(ls_q4_host_snap_limit(empty, free_bytes / 2) == 0);
    for (const auto* text : {"", "MemFree: 99 kB\n", "MemAvailable: -1 kB\n",
                             "MemAvailable: 123 MB\n", "MemAvailable: 18446744073709551615 kB\n"}) {
        std::istringstream bad(text);
        assert(ls_q4_host_snap_limit(bad, free_bytes / 2) == free_bytes / 2);
    }
}

static void test_device_kv_headroom_and_mixed_context_eviction() {
    constexpr size_t GiB = size_t{1} << 30;
    // RTX 3090 24 GiB profile: ~6.5 GiB free VRAM with ~5.5 GiB unmapped
    // 262K elastic KV + 1 GiB driver keep leaves 0 GiB for device snapshots,
    // keeping 100% of VRAM headroom for elastic KV instead of displacing experts.
    assert(ls_q4_device_snap_limit(6 * GiB + 512 * (size_t{1} << 20),
                                   5 * GiB + 512 * (size_t{1} << 20)) == 0);
    // Larger card (e.g. 32 GiB / 48 GiB): half of true surplus above KV + driver keep.
    assert(ls_q4_device_snap_limit(14 * GiB, 5 * GiB) == 4 * GiB);
    // Overflow safety when kv_unmapped is near SIZE_MAX.
    assert(ls_q4_device_snap_limit(14 * GiB, SIZE_MAX - 16) == 0);

    // Mixed-context progression 8K -> 64K -> 128K -> 240K (scaled 1:1024):
    // when device budget shrinks ahead of elastic KV growth, trim_to_limit()
    // proactively demotes device snapshots while host snapshots stay bounded.
    CpuQ4Engine e;
    LsQ4Prefix p;
    int next = 0, reused = 0;
    e.set_limit(Tier::hot, 24 * sizeof(int32_t));      // fits 8 + 16 initially
    e.set_limit(Tier::ram, 80 * sizeof(int32_t)); // fits one 64-token snap, not two

    std::vector<int32_t> s8(8), s16(16), s32(32), s64a(64), s64b(64);
    for (int i = 0; i < 8; ++i) s8[i] = 100 + i;
    for (int i = 0; i < 16; ++i) s16[i] = 200 + i;
    for (int i = 0; i < 32; ++i) s32[i] = 300 + i;
    for (int i = 0; i < 64; ++i) { s64a[i] = 400 + i; s64b[i] = 500 + i; }

    run_prefix(p, e, s8, next, reused);
    e.reset();
    run_prefix(p, e, s16, next, reused);
    assert(e.images.bytes(Tier::hot) == 24 * sizeof(int32_t));

    // Elastic KV needs headroom for larger context: shrink device cap to 0 and trim.
    e.set_limit(Tier::hot, 0);
    assert(e.images.bytes(Tier::hot) == 0 && e.images.size(Tier::hot) == 0);
    assert(e.images.bytes(Tier::ram) == 24 * sizeof(int32_t));

    // Larger contexts spill cleanly to bounded host tier without leaking RAM.
    e.reset();
    run_prefix(p, e, s32, next, reused);
    e.reset();
    run_prefix(p, e, s64a, next, reused);
    assert(e.images.bytes(Tier::hot) == 0);
    assert(e.images.bytes(Tier::ram) == 64 * sizeof(int32_t));
    e.reset();
    run_prefix(p, e, s64b, next, reused);
    assert(e.images.bytes(Tier::ram) == 64 * sizeof(int32_t));
    assert(e.save_peak <= e.images.limit(Tier::ram));

    // Live host RAM pressure on a 48 GiB LXC (MemTotal = 48 GiB):
    // effective available 17.69 GiB (= 7.65 GiB MemAvailable + 10.04 GiB held)
    // enforces the 10 GiB floor -> 7.69 GiB cap, fitting one 5.35 GiB 240K snap
    // while rejecting two (10.70 GiB) so MemAvailable stays >= 10 GiB.
    std::istringstream lxc48(
        "MemTotal: 50331648 kB\n"
        "MemAvailable: 8019600 kB\n");
    const size_t held = 10781008216ULL;
    const size_t lxc_cap = ls_q4_host_snap_limit(lxc48, 0, held);
    assert(lxc_cap >= 5345939628ULL);
    assert(lxc_cap < 2 * 5345939628ULL);

    // Below the 10 GiB floor, host snapshot cap drops to 0.
    std::istringstream low_ram(
        "MemTotal: 50331648 kB\n"
        "MemAvailable: 8000000 kB\n");
    assert(ls_q4_host_snap_limit(low_ram, 12345, 0) == 0);
}

int main() {
    test_short_and_chunk_replay();
    test_owner_epoch_and_root_aba();
    test_restore_failure_and_budget();
    test_lru_slots_and_byte_budget();
    test_snapshot_spills_to_host_tier();
    test_longest_match_across_tiers();
    test_save_peak_stays_in_budget();
    test_host_snapshot_budget();
    test_device_kv_headroom_and_mixed_context_eviction();
    {
        // INT8 KV precision parsing and ~1.94x VRAM/snapshot reduction at 240K/256K.
        int fmt = LS_Q4_KV_FP16;
        assert(ls_q4_parse_kv_format("fp16", fmt) && fmt == LS_Q4_KV_FP16);
        assert(ls_q4_parse_kv_format("int8", fmt) && fmt == LS_Q4_KV_INT8);
        assert(ls_q4_parse_kv_format("q8_0", fmt) && fmt == LS_Q4_KV_INT8);
        assert(!ls_q4_parse_kv_format("seal4", fmt));
        assert(ls_q4_kv_supports_prefix_snapshot(LS_Q4_KV_FP16));
        assert(ls_q4_kv_supports_prefix_snapshot(LS_Q4_KV_INT8));
        assert(!ls_q4_kv_supports_prefix_snapshot(5));
        // 10 QSA layers, 2 KV heads, head_dim 256 at 262144 (256K): 5.00 GiB FP16 -> 2.58 GiB INT8.
        const uint64_t fp16_256k = ls_q4_kv_pool_bytes(10, 2, 256, 262144, LS_Q4_KV_FP16);
        const uint64_t int8_256k = ls_q4_kv_pool_bytes(10, 2, 256, 262144, LS_Q4_KV_INT8);
        assert(fp16_256k == 5368709120ull);
        assert(int8_256k == 2768240640ull);
        assert(ls_q4_kv_vram_savings_bytes(10, 2, 256, 262144) == fp16_256k - int8_256k);
        // 16 attention layers at 240K (245760): ~8.0 GiB FP16 -> ~4.12 GiB INT8 (~1.94x reduction).
        const uint64_t fp16_240k = ls_q4_kv_pool_bytes(16, 2, 256, 245760, LS_Q4_KV_FP16);
        const uint64_t int8_240k = ls_q4_kv_pool_bytes(16, 2, 256, 245760, LS_Q4_KV_INT8);
        assert(int8_240k * 64 == fp16_240k * 33);
        // Elastic KV reserve shrinks directly with INT8 pool size.
        const uint64_t init_fp16 = ls_q4_kv_pool_bytes(10, 2, 256, 8192, LS_Q4_KV_FP16);
        const uint64_t init_int8 = ls_q4_kv_pool_bytes(10, 2, 256, 8192, LS_Q4_KV_INT8);
        assert(ls_q4_kv_elastic_reserve_bytes(int8_256k, init_int8) <
               ls_q4_kv_elastic_reserve_bytes(fp16_256k, init_fp16));
    }
    std::cout << "Q4 prefix cache behavior: ok\n";
}
