// Native tests for LsQ4TieredImages, the generic tiered prefix-snapshot
// policy behind ls-worker-strata-q4 (hot device -> pinned ram -> unlinked
// disk snapshots). Focused coverage: randomized multi-span byte parity
// (FP16 bits, INT8 bytes + scales, recurrent opaque bytes) through ram and
// real LsQ4SnapshotDisk demote/promote, admission and budget refusal,
// owner/epoch isolation, longest-eligible-prefix restore with failure
// fallback, failed transfers preserving the restored source, heat phase
// aging, and a deterministic bursty multi-agent trace where the frequency
// policy beats the pure-LRU control. Builds standalone; asserts like the
// sibling test_q4_* targets.
#include "ls_q4_snapshot_disk.h"
#include "ls_q4_tiered_images.h"

#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Tier = LsQ4Tier;
using Owner = std::array<uint8_t, 32>;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t x) : s(x) {}
    uint64_t u() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};

Owner mkowner(char tag) {
    Owner o{};
    o[0] = static_cast<uint8_t>(tag);
    o[1] = 0x5a;
    return o;
}

std::vector<int32_t> mkids(int32_t base, int n) {
    std::vector<int32_t> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = base + 3 * i + 1;
    return ids;
}

std::string tmpdir() {
    const char* env = std::getenv("TMPDIR");
    std::string base = (env && *env) ? env : "/tmp";
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string path = base + "/lsq4-tiered-images-test-XXXXXX";
    std::vector<char> buf(path.begin(), path.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    assert(made != nullptr);
    return std::string(made);
}

bool dir_empty(const std::string& d) {
    DIR* dp = ::opendir(d.c_str());
    assert(dp != nullptr);
    bool empty = true;
    while (const dirent* e = ::readdir(dp))
        if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0)
            empty = false;
    ::closedir(dp);
    return empty;
}

// One image = three contiguous spans in visitor order: FP16 KV bits, INT8 KV
// bytes with per-block FP16 scales, then recurrent-state opaque bytes.
struct Spans { size_t fp16, int8, rec; size_t total() const { return fp16 + int8 + rec; } };

Spans spans(int kv_cells, size_t rec_cells) {
    const size_t scales = (static_cast<size_t>(kv_cells) * 2 + 63) / 64 * 2;
    return {static_cast<size_t>(kv_cells) * 4, static_cast<size_t>(kv_cells) * 2 + scales,
            rec_cells};
}

uint64_t hash_ids(const std::vector<int32_t>& ids, uint64_t salt) {
    uint64_t h = salt ^ 0x243f6a8885a308d3ull;
    for (const int32_t id : ids) h = h * 0x100000001b3ull ^ static_cast<uint32_t>(id);
    return h;
}

// Deterministic bytes for one (prompt, salt) so the tests can prove the
// policy never serves another namespace's payload.
std::vector<uint8_t> payload(const std::vector<int32_t>& ids, uint64_t salt, Spans sp) {
    Rng r(hash_ids(ids, salt));
    std::vector<uint8_t> out(sp.total());
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<uint8_t>(r.u() >> ((i % 8) * 8));
    return out;
}

void expect_exact(const std::vector<uint8_t>& e, const std::vector<uint8_t>& g, Spans sp) {
    assert(g == e);
    size_t at = 0;
    for (const size_t n : {sp.fp16, sp.int8, sp.rec}) { // span order pinned
        assert(std::memcmp(g.data() + at, e.data() + at, n) == 0);
        at += n;
    }
    assert(at == e.size());
}

// Production-like image: ram buffer for hot/ram, LsQ4SnapshotDisk for disk.
struct DiskImage {
    std::vector<uint8_t> ram;
    LsQ4SnapshotDisk disk;
    size_t size = 0;
    bool on_disk() const { return static_cast<bool>(disk); }
    bool open(Tier t, size_t b, const char* d) {
        size = b;
        ram.clear();
        if (t == Tier::disk) return disk.open(d);
        ram.resize(b);
        return true;
    }
    bool write(size_t o, const uint8_t* p, size_t n) {
        if (disk) return disk.write(o, p, n);
        if (o > ram.size() || n > ram.size() - o) return false;
        std::memcpy(ram.data() + o, p, n);
        return true;
    }
    bool read(size_t o, uint8_t* p, size_t n) const {
        if (disk) return disk.read(o, p, n);
        if (o > ram.size() || n > ram.size() - o) return false;
        std::memcpy(p, ram.data() + o, n);
        return true;
    }
};

bool load_image(const DiskImage& im, std::vector<uint8_t>& out) {
    out.assign(im.size, 0);
    return im.read(0, out.data(), out.size());
}

bool fill_image(DiskImage& im, Tier t, size_t n, const std::vector<uint8_t>& pay,
                const char* d) {
    if (!im.open(t, n, d) || n != pay.size() || !im.write(0, pay.data(), n)) return false;
    return !im.on_disk() || im.disk.finish();
}

bool move_image(DiskImage& dst, Tier dt, const DiskImage& src, Tier, size_t n, const char* d) {
    if (!dst.open(dt, n, d)) return false;
    std::vector<uint8_t> buf(n);
    if (!src.read(0, buf.data(), n) || !dst.write(0, buf.data(), n)) return false;
    return !dst.on_disk() || dst.disk.finish();
}

void test_admission_and_budget_refusal() {
    using Store = LsQ4TieredImages<DiskImage>;
    const std::string dir = tmpdir();
    const auto a = mkids(400, 8), b = mkids(900, 8), big = mkids(1700, 8);
    const size_t B = 256;
    int captures = 0, transfers = 0;
    auto x = [&](DiskImage& d, Tier dt, const DiskImage& s, Tier st, size_t n) {
        ++transfers;
        return move_image(d, dt, s, st, n, dir.c_str());
    };
    auto cap = [&](DiskImage& im, Tier t, size_t n) {
        ++captures;
        const std::vector<uint8_t> pay(n, 0x5a);
        return fill_image(im, t, n, pay, dir.c_str());
    };
    {
        Store s; // every cap defaults to 0
        assert(s.save(a.data(), 8, 1, true, B, cap, x) == Tier::miss);
        assert(captures == 0 && transfers == 0); // refusal precedes any I/O
        const auto tiny = mkids(1, 1);
        assert(s.save(tiny.data(), 1, 0, true, 0, cap, x) == Tier::hot); // 0B fits 0 cap
    }
    {
        Store s;
        s.set_limit(Tier::hot, B, x);
        s.set_limit(Tier::ram, B, x);
        s.set_limit(Tier::disk, 2 * B, x);
        assert(s.save(a.data(), 8, 1, true, B, cap, x) == Tier::hot);
        assert(s.save(b.data(), 8, 2, true, B, cap, x) == Tier::hot); // a demotes to ram
        assert(s.bytes(Tier::hot) == B && s.bytes(Tier::ram) == B && s.bytes(Tier::disk) == 0);
        assert(s.save(big.data(), 8, 3, true, 4 * B, cap, x) == Tier::miss); // over every cap
        assert(s.bytes(Tier::hot) == B && s.bytes(Tier::ram) == B);
        assert(s.has_exact(a.data(), 8) && s.has_exact(b.data(), 8));
        const int c0 = captures, t0 = transfers;
        assert(s.save(a.data(), 8, 1, true, B, cap, x) == Tier::ram); // duplicate: no I/O
        assert(captures == c0 && transfers == t0);
    }
    assert(dir_empty(dir));
    assert(::rmdir(dir.c_str()) == 0);
}

void test_multispan_disk_parity_and_failed_promotion() {
    using Store = LsQ4TieredImages<DiskImage>;
    const std::string dir = tmpdir();
    const Spans sp = spans(40, 96);
    const size_t B = sp.total();
    struct Case { std::vector<int32_t> ids; std::vector<uint8_t> pay; };
    std::vector<Case> cs;
    for (int c = 0; c < 3; ++c) {
        Case k;
        k.ids = mkids(500 + 100 * c, 8 + 2 * c);
        k.pay = payload(k.ids, 40 + static_cast<uint64_t>(c), sp);
        cs.push_back(std::move(k));
    }
    Store s;
    const std::vector<uint8_t>* cur = nullptr;
    auto x = [&](DiskImage& d, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        return move_image(d, dt, sr, st, n, dir.c_str());
    };
    auto cap = [&](DiskImage& im, Tier t, size_t n) {
        return fill_image(im, t, n, *cur, dir.c_str());
    };
    int applied = 0, reused = 0, first = 0;
    auto apply = [&](const DiskImage& im, Tier, int len, size_t) {
        for (const Case& k : cs)
            if (static_cast<int>(k.ids.size()) == len) {
                std::vector<uint8_t> got;
                ++applied;
                if (!load_image(im, got)) return false;
                expect_exact(k.pay, got, sp);
                return true;
            }
        return false;
    };
    s.set_limit(Tier::ram, 2 * B, x);
    s.set_limit(Tier::disk, 3 * B, x);
    s.set_limit(Tier::hot, B, x);
    for (const Case& k : cs) {
        cur = &k.pay;
        assert(s.save(k.ids.data(), static_cast<int>(k.ids.size()), 900, true, B, cap, x) ==
               Tier::hot);
    }
    assert(s.bytes(Tier::hot) == B && s.bytes(Tier::ram) == 2 * B); // two demoted
    s.set_limit(Tier::hot, 0, x);
    s.set_limit(Tier::ram, 0, x);
    assert(s.bytes(Tier::disk) == 3 * B); // everything now on unlinked POSIX files
    s.set_limit(Tier::ram, 2 * B, x);
    s.set_limit(Tier::hot, B, x);
    for (const Case& k : cs) {
        cur = &k.pay;
        const Tier src = s.restore(k.ids.data(), static_cast<int>(k.ids.size()), 0, reused,
                                   first, apply, x);
        assert(src == Tier::disk); // source tier is reported, promotion is separate
        assert(reused == static_cast<int>(k.ids.size()));
    }
    assert(applied == 3);
    assert(s.bytes(Tier::disk) == 0); // promotions carried every image out of disk
    assert(s.bytes(Tier::hot) == B && s.bytes(Tier::ram) == 2 * B);
    for (const Case& k : cs) { // repeat hits stay byte-exact wherever they churn
        cur = &k.pay;
        assert(s.restore(k.ids.data(), static_cast<int>(k.ids.size()), 0, reused, first,
                         apply, x) != Tier::miss);
    }
    assert(applied == 6);

    // Promotion transfer failure must preserve the successfully-restored
    // source: live state keeps its bytes and the image stays accounted.
    Store s2;
    const std::vector<uint8_t> pay = payload(mkids(400, 8), 7, sp);
    const auto p400 = mkids(400, 8);
    cur = &pay;
    bool fail_next = false;
    int transfers2 = 0;
    auto x2 = [&](DiskImage& d, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        ++transfers2;
        if (fail_next) {
            fail_next = false;
            return false;
        }
        return move_image(d, dt, sr, st, n, dir.c_str());
    };
    auto apply2 = [&](const DiskImage& im, Tier, int, size_t) {
        std::vector<uint8_t> got;
        ++applied;
        if (!load_image(im, got)) return false;
        expect_exact(pay, got, sp);
        return true;
    };
    s2.set_limit(Tier::ram, B, x2);
    s2.set_limit(Tier::disk, B, x2);
    s2.set_limit(Tier::hot, B, x2);
    assert(s2.save(p400.data(), 8, 5, true, B, cap, x2) == Tier::hot);
    s2.set_limit(Tier::hot, 0, x2); // demote to ram (one demotion transfer)
    const int demoted = transfers2;
    assert(s2.restore(p400.data(), 8, 0, reused, first, apply2, x2) == Tier::ram);
    assert(transfers2 == demoted); // hot cap 0 refuses promotion: no transfer at all
    s2.set_limit(Tier::hot, B, x2);
    fail_next = true;
    assert(s2.restore(p400.data(), 8, 0, reused, first, apply2, x2) == Tier::ram);
    assert(transfers2 == demoted + 1); // promotion attempted once and failed
    assert(s2.bytes(Tier::ram) == B && s2.has_exact(p400.data(), 8));
    assert(s2.restore(p400.data(), 8, 0, reused, first, apply2, x2) == Tier::ram);
    assert(transfers2 == demoted + 2 && s2.bytes(Tier::hot) == B && s2.bytes(Tier::ram) == 0);
    assert(applied == 9);
    assert(dir_empty(dir));
    assert(::rmdir(dir.c_str()) == 0);
}

void test_owner_epoch_isolation() {
    using Store = LsQ4TieredImages<DiskImage>;
    const std::string dir = tmpdir();
    const Spans sp = spans(8, 16);
    const size_t B = sp.total();
    const auto p = mkids(400, 8);
    const std::vector<uint8_t> pay_a1 = payload(p, 1, sp), pay_a2 = payload(p, 2, sp),
                                pay_b = payload(p, 3, sp), pay_u = payload(p, 4, sp);
    Store s;
    const std::vector<uint8_t>* cur = nullptr;
    auto x = [&](DiskImage& d, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        return move_image(d, dt, sr, st, n, dir.c_str());
    };
    auto cap = [&](DiskImage& im, Tier t, size_t n) {
        return fill_image(im, t, n, *cur, dir.c_str());
    };
    auto apply = [&](const DiskImage& im, Tier, int, size_t) {
        std::vector<uint8_t> got;
        if (!load_image(im, got)) return false;
        expect_exact(*cur, got, sp);
        return true;
    };
    s.set_limit(Tier::ram, 2 * B, x);
    s.set_limit(Tier::disk, 3 * B, x);
    s.set_limit(Tier::hot, B, x);
    const Owner a = mkowner('A'), b = mkowner('B');
    int reused = 0, first = 0, applied = 0;
    auto count = [&](const DiskImage& im, Tier sr, int len, size_t n) {
        const bool ok = apply(im, sr, len, n);
        if (ok) ++applied;
        return ok;
    };

    s.select(a, 1, x);
    cur = &pay_a1;
    assert(s.save(p.data(), 8, 11, true, B, cap, x) == Tier::hot);
    s.select(b, 9, x);
    assert(!s.has_exact(p.data(), 8)); // A's entry is invisible to B
    cur = &pay_b;
    assert(s.save(p.data(), 8, 12, true, B, cap, x) == Tier::hot);
    s.select(a, 2, x); // same owner bytes, different epoch: another namespace
    assert(!s.has_exact(p.data(), 8));
    cur = &pay_a2;
    assert(s.save(p.data(), 8, 13, true, B, cap, x) == Tier::hot);
    s.select(a, 1, x); // returning to the old epoch revives its image exactly
    cur = &pay_a1;
    assert(s.has_exact(p.data(), 8));
    assert(s.restore(p.data(), 8, 0, reused, first, count, x) != Tier::miss);
    assert(reused == 8 && first == 11 && applied == 1);
    s.pause(x); // lease released: tagged entries vanish while the lease is out
    assert(!s.has_exact(p.data(), 8));
    cur = &pay_u;
    assert(s.save(p.data(), 8, 14, true, B, cap, x) != Tier::miss); // anonymous save
    s.select(a, 1, x);
    cur = &pay_a1;
    assert(s.restore(p.data(), 8, 0, reused, first, count, x) != Tier::miss);
    assert(applied == 2); // A's own image, never the anonymous one
    assert(dir_empty(dir));
    assert(::rmdir(dir.c_str()) == 0);
}

void test_longest_eligible_prefix_and_fallback() {
    using Store = LsQ4TieredImages<DiskImage>;
    const std::string dir = tmpdir();
    const size_t B = 64;
    const std::vector<uint8_t> junk(B, 0xa7);
    const auto e12 = mkids(100, 12), e8 = mkids(100, 8), e4 = mkids(100, 4);
    Store s;
    auto x = [&](DiskImage& d, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        return move_image(d, dt, sr, st, n, dir.c_str());
    };
    auto cap = [&](DiskImage& im, Tier t, size_t n) {
        return fill_image(im, t, n, junk, dir.c_str());
    };
    s.set_limit(Tier::ram, 3 * B, x);
    s.set_limit(Tier::disk, 3 * B, x);
    s.set_limit(Tier::hot, 3 * B, x);
    s.save(e4.data(), 4, 3, true, B, cap, x);
    s.save(e12.data(), 12, 1, false, B, cap, x); // exact, not a chunk boundary
    s.save(e8.data(), 8, 2, true, B, cap, x);
    int applies = 0, reused = 0, first = 0;
    bool attempted = false;
    auto ok = [&](const DiskImage&, Tier, int, size_t) { ++applies; return true; };
    assert(s.restore(e12.data(), 12, 4, reused, first, ok, x, &attempted) != Tier::miss);
    assert(reused == 12 && first == 1 && attempted && applies == 1); // exact beats boundary
    assert(s.restore(mkids(100, 10).data(), 10, 4, reused, first, ok, x) != Tier::miss);
    assert(reused == 8 && first == 2); // longest eligible boundary, not the shorter one
    assert(s.restore(mkids(100, 6).data(), 6, 4, reused, first, ok, x) != Tier::miss);
    assert(reused == 4 && first == 3); // len > n is ineligible
    const int marks = applies;
    auto fail_one = [&](const DiskImage&, Tier, int len, size_t) {
        ++applies;
        return len != 12; // the longest candidate fails to apply
    };
    assert(s.restore(e12.data(), 12, 4, reused, first, fail_one, x, &attempted) != Tier::miss);
    assert(reused == 8 && attempted && applies == marks + 2);
    assert(!s.has_exact(e12.data(), 12)); // failed apply invalidates that image only
    assert(s.has_exact(e8.data(), 8) && s.has_exact(e4.data(), 4));
    auto fail_all = [&](const DiskImage&, Tier, int, size_t) { ++applies; return false; };
    assert(s.restore(e12.data(), 12, 4, reused, first, fail_all, x, &attempted) == Tier::miss);
    assert(attempted && applies == marks + 4);
    assert(!s.has_exact(e8.data(), 8) && !s.has_exact(e4.data(), 4)); // all consumed
    assert(s.restore(mkids(100, 8).data(), 8, 0, reused, first, ok, x, &attempted) ==
           Tier::miss);
    assert(!attempted && reused == 8); // no candidate: stale out-params untouched
    s.save(e8.data(), 8, 2, true, B, cap, x);
    assert(s.restore(mkids(100, 6).data(), 6, 0, reused, first, ok, x) == Tier::miss);
    assert(reused == 8); // chunk 0: exact matches only, boundary never serves
    auto sibling = e8;
    ++sibling.back();
    s.save(sibling.data(), 8, 4, true, B, cap, x);
    assert(s.restore(sibling.data(), 8, 4, reused, first, ok, x) == Tier::hot);
    assert(reused == 8 && first == 4);
    assert(s.restore(e8.data(), 8, 4, reused, first, fail_all, x, &attempted) == Tier::miss);
    assert(attempted && !s.has_exact(e8.data(), 8) && s.has_exact(sibling.data(), 8));
    s.save(e8.data(), 8, 5, true, B, cap, x);
    assert(s.restore(e8.data(), 8, 4, reused, first, ok, x) == Tier::hot);
    assert(reused == 8 && first == 5);
    assert(dir_empty(dir));
    assert(::rmdir(dir.c_str()) == 0);
}

template<class Store>
void seed_hot_pair(Store& s, const char* d, const std::vector<uint8_t>& junk) {
    auto x = [d](DiskImage& dd, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        return move_image(dd, dt, sr, st, n, d);
    };
    auto cap = [d, &junk](DiskImage& im, Tier t, size_t n) {
        return fill_image(im, t, n, junk, d);
    };
    s.set_limit(Tier::ram, 3 * size_t(junk.size()), x);
    s.set_limit(Tier::disk, 4 * size_t(junk.size()), x);
    s.set_limit(Tier::hot, 2 * size_t(junk.size()), x);
    int reused = 0, first = 0;
    auto ok = [](const DiskImage&, Tier, int, size_t) { return true; };
    const auto x_id = mkids(10, 8), y_id = mkids(50, 8);
    s.save(x_id.data(), 8, 1, true, junk.size(), cap, x);
    s.restore(x_id.data(), 8, 0, reused, first, ok, x);
    s.restore(x_id.data(), 8, 0, reused, first, ok, x); // X stored heat 3
    s.save(y_id.data(), 8, 2, true, junk.size(), cap, x);
    s.restore(y_id.data(), 8, 0, reused, first, ok, x); // Y stored heat 2
}

void test_phase_aging() {
    using Store = LsQ4TieredImages<DiskImage>;
    const size_t B = 64;
    const std::vector<uint8_t> junk(B, 0x3c);
    const auto x_id = mkids(10, 8), y_id = mkids(50, 8), z_id = mkids(90, 8);
    const auto ghost = mkids(7000, 8); // never cached: pure tick advance
    int reused = 0, first = 0;
    auto ok = [](const DiskImage&, Tier, int, size_t) { return true; };
    {
        // Fresh: X (heat 3) and Y (heat 2) both sit above the admission bar,
        // so the new save is refused from hot and parks in ram instead.
        const std::string d = tmpdir();
        Store s;
        auto x = [&](DiskImage& dd, Tier dt, const DiskImage& sr, Tier st, size_t n) {
            return move_image(dd, dt, sr, st, n, d.c_str());
        };
        auto cap = [&](DiskImage& im, Tier t, size_t n) {
            return fill_image(im, t, n, junk, d.c_str());
        };
        s.select(mkowner('T'), 1, x); // lease the store: pause() only acts when tagged
        seed_hot_pair(s, d.c_str(), junk);
        assert(s.save(z_id.data(), 8, 3, true, B, cap, x) == Tier::ram);
        assert(s.restore(y_id.data(), 8, 0, reused, first, ok, x) == Tier::hot);
        assert(s.restore(x_id.data(), 8, 0, reused, first, ok, x) == Tier::hot);
        assert(dir_empty(d));
        assert(::rmdir(d.c_str()) == 0);
    }
    {
        // Aged one interval: X and Y decay into a heat tie and LRU decides —
        // the older X is demoted instead. Phase, not recency alone, adapts.
        const std::string d = tmpdir();
        Store s;
        auto x = [&](DiskImage& dd, Tier dt, const DiskImage& sr, Tier st, size_t n) {
            return move_image(dd, dt, sr, st, n, d.c_str());
        };
        auto cap = [&](DiskImage& im, Tier t, size_t n) {
            return fill_image(im, t, n, junk, d.c_str());
        };
        s.select(mkowner('T'), 1, x);
        seed_hot_pair(s, d.c_str(), junk);
        for (int i = 0; i < 64; ++i)
            assert(s.restore(ghost.data(), 8, 0, reused, first, ok, x) == Tier::miss);
        // Decayed into a tie, hot admits the newcomer and LRU demotes X.
        s.save(z_id.data(), 8, 3, true, B, cap, x);
        assert(s.restore(z_id.data(), 8, 0, reused, first, ok, x) == Tier::hot);
        assert(s.restore(x_id.data(), 8, 0, reused, first, ok, x) == Tier::ram);
        // Shift cap: after four full intervals every heat reads 0, so pause
        // demotes the whole hot tier; entries stay restorable below it.
        for (int i = 0; i < 256; ++i)
            assert(s.restore(ghost.data(), 8, 0, reused, first, ok, x) == Tier::miss);
        s.pause(x);
        assert(s.bytes(Tier::hot) == 0);
        s.select(mkowner('T'), 1, x); // re-acquire the lease; the demoted images stay
        assert(s.restore(x_id.data(), 8, 0, reused, first, ok, x) != Tier::miss);
        assert(s.restore(y_id.data(), 8, 0, reused, first, ok, x) != Tier::miss);
        // Paced adaptation: value rebuilds with use, then decays away again.
        for (int i = 0; i < 5; ++i)
            assert(s.restore(x_id.data(), 8, 0, reused, first, ok, x) != Tier::miss);
        s.pause(x);
        assert(s.bytes(Tier::hot) == B); // hot again: heat rebuilt above the bar
        s.select(mkowner('T'), 1, x); // re-lease: pause only acts while tagged
        for (int i = 0; i < 128; ++i)
            assert(s.restore(ghost.data(), 8, 0, reused, first, ok, x) == Tier::miss);
        s.pause(x);
        assert(s.bytes(Tier::hot) == 0); // decayed back under the pause bar
        assert(dir_empty(d));
        assert(::rmdir(d.c_str()) == 0);
    }
}

struct TraceStats { int hot = 0, ram = 0, disk = 0, miss = 0; long reuse = 0; };

template<bool Freq>
TraceStats run_bursty_trace(const char* dir) {
    using Store = LsQ4TieredImages<DiskImage, Freq>;
    const Spans sp = spans(12, 24);
    const size_t B = sp.total();
    Store s;
    auto x = [dir](DiskImage& d, Tier dt, const DiskImage& sr, Tier st, size_t n) {
        return move_image(d, dt, sr, st, n, dir);
    };
    s.set_limit(Tier::hot, B, x);
    s.set_limit(Tier::ram, 3 * B, x);
    s.set_limit(Tier::disk, 2 * B, x);
    Owner ag[3];
    std::vector<int32_t> stable[3];
    std::vector<uint8_t> pay[3];
    for (int a = 0; a < 3; ++a) {
        ag[a] = mkowner(static_cast<char>('A' + a));
        stable[a] = mkids(1000 + 70 * a, 8);
        pay[a] = payload(stable[a], 7 + static_cast<uint64_t>(a), sp);
    }
    const Owner noise_owner = mkowner('N');
    const std::vector<uint8_t>* cur = nullptr;
    auto cap = [&](DiskImage& im, Tier t, size_t n) {
        return fill_image(im, t, n, *cur, dir);
    };
    int verified = 0, reused = 0, first = 0, noise_k = 0;
    // cur points at the requesting agent's payload: a hit must serve exactly
    // those bytes, never another namespace's image of the same shape.
    auto apply = [&](const DiskImage& im, Tier, int, size_t) {
        std::vector<uint8_t> got;
        if (!load_image(im, got) || got != *cur) return false;
        ++verified;
        return true;
    };
    TraceStats st;
    auto turn = [&](int a, bool noise) {
        s.select(noise ? noise_owner : ag[a], 100 + static_cast<uint64_t>(a), x);
        std::vector<int32_t> full = noise ? mkids(5000 + 40 * noise_k, 8) : stable[a];
        if (!noise) full.push_back(9000 + 100 * a + noise_k);
        ++noise_k;
        const std::vector<uint8_t> noise_pay = payload(full, 31, sp);
        cur = noise ? &noise_pay : &pay[a];
        const Tier src = s.restore(full.data(), static_cast<int>(full.size()), 4, reused,
                                   first, apply, x);
        if (src == Tier::miss) {
            ++st.miss;
            const auto& sv = noise ? full : stable[a];
            s.save(sv.data(), static_cast<int>(sv.size()), 1, true, B, cap, x);
        } else {
            ++(&st.hot)[static_cast<size_t>(src)]; // hot, ram, disk are ordered
            st.reuse += reused;
        }
    };
    for (int cycle = 0; cycle < 9; ++cycle) {
        const int burst = cycle % 3;
        for (int t = 0; t < 6; ++t) turn(burst, false);
        for (int a = 0; a < 3; ++a)
            if (a != burst) turn(a, false);
        for (int t = 0; t < 5; ++t) turn(0, true);
    }
    assert(verified == st.hot + st.ram + st.disk); // every hit byte-exact
    return st;
}

void test_frequency_beats_lru_bursty_trace() {
    const std::string dir = tmpdir();
    const TraceStats f = run_bursty_trace<true>(dir.c_str());
    const TraceStats l = run_bursty_trace<false>(dir.c_str());
    std::cout << "bursty trace (117 requests): freq hot=" << f.hot << " ram=" << f.ram
              << " disk=" << f.disk << " miss=" << f.miss << " reuse=" << f.reuse
              << " | lru hot=" << l.hot << " ram=" << l.ram << " disk=" << l.disk
              << " miss=" << l.miss << " reuse=" << l.reuse << "\n";
    assert(f.hot + f.ram > l.hot + l.ram); // real eviction gain on fast tiers
    assert(f.miss < l.miss);               // frequency keeps live prefixes cached
    assert(4 * f.hot + 2 * f.ram + f.disk > 4 * l.hot + 2 * l.ram + l.disk);
    assert(dir_empty(dir)); // every disk snapshot was unlinked with its image
    assert(::rmdir(dir.c_str()) == 0);
}

} // namespace

int main() {
    test_admission_and_budget_refusal();
    test_multispan_disk_parity_and_failed_promotion();
    test_owner_epoch_isolation();
    test_longest_eligible_prefix_and_fallback();
    test_phase_aging();
    test_frequency_beats_lru_bursty_trace();
    std::cout << "Q4 tiered image policy: ok\n";
}
