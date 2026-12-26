// Matched ABBA benchmark for the two-tier policy in ls_q4_tiered_images.h.
// Policy CPU only: the image is a 64-byte stub handle and capture/transfer/apply do no
// KV allocation or copying, so this measures tier decisions and directory bookkeeping,
// not payload bandwidth. Arms: A = Frequency=false (pure-LRU control), B = Frequency=true
// (heat-aware admission/promotion). Two deterministic traces, identical for both arms,
// same trial structure per trace (fresh policy per block, balanced warm-up, repeated
// ABBA A1 B1 B2 A2): "rotating" = bursty multi-agent trace with active-agent phases and
// turn-epoch rollover churn; "fanout" = warm recurring working set (8 x 1 KiB, fits hot)
// interleaved with strictly one-touch prefixes (fanout beyond any cache). Checks both
// arms ran the same operations per trace, never asserts that B won, and emits measured
// numbers only as JSON on stdout or to argv[1]. Host/toolchain metadata lives outside.
#include "ls_q4_tiered_images.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <time.h>

namespace {
using Tier = LsQ4Tier;
using Owner = std::array<uint8_t, 32>;
constexpr int kAgents = 8, kHotPerAgent = 6, kTailPerAgent = 18, kImagesPerAgent = 24;
constexpr int kImages = kAgents * kImagesPerAgent, kPhases = 4, kRecurring = 8;
constexpr int kPhaseAgents[kPhases][3] = {{0, 1, 2}, {2, 3, 4}, {4, 5, 6}, {0, 6, 7}};
constexpr int kFanoutPool = 20000;  // one-touch prefixes: pool >> any cache tier
constexpr uint64_t kEpochEvents = 384;  // turn-epoch rollover -> select()/pause() churn
constexpr size_t kHotBytes = 24 << 10, kRamBytes = 64 << 10;  // same two-tier budgets; disk 0
constexpr size_t kEvents = 32768, kWarmup = 1024;
constexpr int kReps = 9;
constexpr uint64_t kSeed = 20261226, kDigestInit = 0xcbf29ce484222325ull;
static inline uint64_t now_ns() {  // wall clock; payload-copy time is excluded by stubbing
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}
static void stats(std::vector<uint64_t> v, double* mean, uint64_t* p95) {  // nearest-rank p95
    std::sort(v.begin(), v.end());
    uint64_t sum = 0;
    for (uint64_t x : v) sum += x;
    if (mean) *mean = v.empty() ? 0.0 : double(sum) / double(v.size());
    if (p95) *p95 = v.empty() ? 0 : v[(95 * v.size() + 99) / 100 - 1];
}
struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};
struct ImageDef { std::vector<int32_t> ids; };  // image bytes = ids.size() * 128
struct Event { uint8_t agent; uint16_t image; uint32_t epoch; };
struct TraceSpec {
    const char* name;
    uint64_t seed = 0;
    std::vector<Event> events;
    uint64_t digest = kDigestInit;
    size_t changes = 0;
    const char* description = "";
};
static uint64_t fold(uint64_t h, const Event& e) {
    return (h ^ (uint64_t(e.agent) | (uint64_t(e.epoch) << 8) | (uint64_t(e.image) << 40))) * 1099511628211ull;
}
static Owner owner_of(int a) {
    Owner o{}; o[0] = uint8_t(a);
    for (size_t k = 1; k < o.size(); ++k) o[k] = uint8_t(o[k - 1] * 31u + 7u);
    return o;
}
static std::vector<ImageDef> make_images() {  // distinct exact-length prefixes, 1..6 KiB
    std::vector<ImageDef> tab; tab.resize(size_t(kImages + kFanoutPool));
    for (size_t i = 0; i < tab.size(); ++i) {
        static constexpr int kLen[4] = {8, 16, 32, 48};
        tab[i].ids.resize(size_t(kLen[i % 4]));
        for (size_t k = 0; k < tab[i].ids.size(); ++k) tab[i].ids[k] = int32_t(1 + i * 64 + int(k));
    }
    return tab;
}
// Bursty multi-agent trace: one active agent per burst (6..45 events; 72% from
// its 6 hot prefixes, 28% from its 18 tail prefixes), active set rotates per
// phase, epoch rolls over every kEpochEvents events so select()/pause() churns.
static TraceSpec make_rotating(size_t n, uint64_t seed) {
    TraceSpec t{"rotating", seed, {}, kDigestInit, 0,
                "8 agents; bursts 6..45 events; 72% picks from the agent's 6 hot prefixes, "
                "28% from its 18 tail prefixes; active sets (0,1,2)(2,3,4)(4,5,6)(0,6,7) per "
                "phase; epoch rollover every 384 events"};
    SplitMix64 rng{seed};
    t.events.resize(n);
    uint64_t h = kDigestInit, burst = 0;
    size_t ch = 0;
    int agent = 0, prev_agent = -1;
    uint32_t prev_epoch = 0;
    for (size_t i = 0; i < n; ++i) {
        const int ph = std::min(kPhases - 1, int(i * size_t(kPhases) / n));
        const uint32_t epoch = uint32_t(1 + i / kEpochEvents);
        if (!burst) { agent = kPhaseAgents[ph][int(rng.next() % 3)]; burst = 6 + rng.next() % 40; }
        --burst;
        const uint64_t r = rng.next();
        t.events[i] = Event{uint8_t(agent),
                            uint16_t(r % 100 < 72
                                         ? agent * kImagesPerAgent + int((r >> 8) % kHotPerAgent)
                                         : agent * kImagesPerAgent + kHotPerAgent + int((r >> 8) % kTailPerAgent)),
                            epoch};
        h = fold(h, t.events[i]);
        if (prev_agent != agent || prev_epoch != epoch) { ++ch; prev_agent = agent; prev_epoch = epoch; }
    }
    t.digest = h; t.changes = ch;
    return t;
}
// Fanout trace: one session owner; 50% of events use one of 8 recurring 1 KiB
// prefixes (8 KiB total, fits hot), 50% touch a strictly unique prefix from a
// large pool (agent/tool fanout beyond any cache tier). Same epoch rollover.
static TraceSpec make_fanout(size_t n, uint64_t seed) {
    TraceSpec t{"fanout", seed, {}, kDigestInit, 0,
                "single session owner; 50% picks from 8 recurring 1 KiB prefixes (8 KiB, fits "
                "hot); 50% strictly one-touch prefixes from a 20000-image pool (fanout beyond "
                "cache); epoch rollover every 384 events"};
    SplitMix64 rng{seed};
    t.events.resize(n);
    static constexpr int kRec[kRecurring] = {0, 4, 8, 12, 16, 20, 24, 28};  // len 8 => 1 KiB
    uint64_t h = kDigestInit, fan = 0;
    size_t ch = 0;
    uint32_t prev_epoch = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t epoch = uint32_t(1 + i / kEpochEvents);
        const uint64_t r = rng.next();
        const int image = r % 100 < 50 ? kRec[int((r >> 8) % kRecurring)]
                                       : int(kImages + (fan++ % uint64_t(kFanoutPool)));
        t.events[i] = Event{0, uint16_t(image), epoch};
        h = fold(h, t.events[i]);
        if (prev_epoch != epoch) { ++ch; prev_epoch = epoch; }
    }
    t.digest = h; t.changes = ch;
    return t;
}
struct Counters {
    uint64_t events = 0, selects = 0, changes = 0, restores = 0, saves = 0, captures = 0;
    uint64_t transfers = 0, applies = 0, attempted = 0, hot = 0, ram = 0, disk_hits = 0, miss = 0;
    uint64_t digest = kDigestInit;
};
static void add(Counters& d, const Counters& s) {
    d.events += s.events; d.selects += s.selects; d.changes += s.changes; d.restores += s.restores;
    d.saves += s.saves; d.captures += s.captures; d.transfers += s.transfers; d.applies += s.applies;
    d.attempted += s.attempted; d.hot += s.hot; d.ram += s.ram; d.disk_hits += s.disk_hits; d.miss += s.miss;
}
struct Block {
    const char* label = "";
    int arm = 0, trc = 0, rep = 0;
    Counters c;
    std::vector<uint64_t> lat;
    double mean_ns = 0;
    uint64_t p95_ns = 0, hot_end = 0, ram_end = 0;
};
// Timing wraps only the policy calls per event (select every event, as the
// worker's sync_owner path does; restore; save after a miss). Trace lookup and
// counters stay outside. Fresh policy state per block. Payload stubs copy or
// stamp a 64-byte handle only, never KV bytes.
template<bool Freq>
static Block run_block(const TraceSpec& tr, const std::vector<ImageDef>& images,
                       const char* label, int arm, int trc, int rep) {
    using Image = std::array<uint32_t, 16>;  // stub payload: 64-byte handle
    using Policy = LsQ4TieredImages<Image, Freq>;
    Block b;
    b.label = label; b.arm = arm; b.trc = trc; b.rep = rep;
    b.lat.reserve(tr.events.size());
    Policy pol;
    Counters& c = b.c;
    auto tx = [&](Image& d, Tier, const Image& s, Tier, size_t) { d = s; ++c.transfers; return true; };
    auto cap = [&](Image& im, Tier t, size_t) { im[0] = uint32_t(t) + 1u; ++c.captures; return true; };
    auto ap = [&](const Image&, Tier, int, size_t) { ++c.applies; return true; };
    for (std::pair<Tier, size_t> lim : {std::pair<Tier, size_t>{Tier::hot, kHotBytes},
                                        std::pair<Tier, size_t>{Tier::ram, kRamBytes},
                                        std::pair<Tier, size_t>{Tier::disk, 0}})
        pol.set_limit(lim.first, lim.second, tx);
    Owner owner{};
    uint64_t epoch = 0;
    for (const Event& ev : tr.events) {
        const ImageDef& im = images[ev.image];
        const Owner next = owner_of(ev.agent);
        const bool changed = next != owner || uint64_t(ev.epoch) != epoch;  // first: owner{} differs
        owner = next; epoch = ev.epoch;
        int reused = 0, first = 0;
        bool attempted = false;
        const uint64_t t0 = now_ns();
        pol.select(owner, epoch, tx);
        const Tier src = pol.restore(im.ids.data(), int(im.ids.size()), 0, reused, first, ap, tx, &attempted);
        if (src == Tier::miss)
            pol.save(im.ids.data(), int(im.ids.size()), 0, false, im.ids.size() * 128u, cap, tx);
        b.lat.push_back(now_ns() - t0);
        c.digest = fold(c.digest, ev);
        ++c.events; ++c.selects; ++c.restores;
        if (changed) ++c.changes;
        if (attempted) ++c.attempted;
        switch (src) {
            case Tier::hot: ++c.hot; break;
            case Tier::ram: ++c.ram; break;
            case Tier::disk: ++c.disk_hits; break;
            default: ++c.miss; ++c.saves;
        }
        (void)reused; (void)first;
    }
    b.hot_end = pol.bytes(Tier::hot);
    b.ram_end = pol.bytes(Tier::ram);
    stats(b.lat, &b.mean_ns, &b.p95_ns);
    return b;
}
static double rate(uint64_t hits, uint64_t events) { return events ? double(hits) / double(events) : 0.0; }
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && argv[1][0] == '-')) {
        std::fprintf(stderr, "usage: %s [output.json|-]\n", argv[0]);
        return 2;
    }
    const char* trace_name[2] = {"rotating", "fanout"};
    const std::vector<ImageDef> images = make_images();
    TraceSpec traces[2] = {make_rotating(kEvents, kSeed), make_fanout(kEvents, kSeed ^ 0xf00d5eedull)};
    const TraceSpec warm = make_rotating(kWarmup, kSeed ^ 0x5eed5eed5eed5eedull);
    std::vector<Block> blocks;
    blocks.reserve(size_t(kReps) * 8);
    auto warmpass = [&](bool freq) {
        if (freq) run_block<true>(warm, images, "wB", 1, 0, -1);
        else run_block<false>(warm, images, "wA", 0, 0, -1);
    };
    for (int rep = 0; rep < kReps; ++rep) {
        if (rep % 2 == 0) { warmpass(false); warmpass(true); }  // balanced warm-up, discarded
        else { warmpass(true); warmpass(false); }
        for (int t = 0; t < 2; ++t) {  // trace order also alternates with rep parity
            const int ti = rep % 2 == 0 ? t : 1 - t;
            blocks.push_back(run_block<false>(traces[ti], images, "A1", 0, ti, rep));
            blocks.push_back(run_block<true>(traces[ti], images, "B1", 1, ti, rep));
            blocks.push_back(run_block<true>(traces[ti], images, "B2", 1, ti, rep));
            blocks.push_back(run_block<false>(traces[ti], images, "A2", 0, ti, rep));
        }
    }
    // Operation parity: every block ran the identical schedule of its trace;
    // fail hard, emit no receipt otherwise. save==miss and apply/attempted==
    // hits mirror hit-rate differences; deterministic ops must be equal.
    bool ok = blocks.size() == size_t(kReps) * 8;
    for (const Block& b : blocks) {
        const uint64_t any = b.c.hot + b.c.ram + b.c.disk_hits;
        const TraceSpec& t = traces[b.trc];
        ok = ok && b.c.events == kEvents && b.c.selects == kEvents && b.c.restores == kEvents &&
             b.c.changes == t.changes && b.c.digest == t.digest &&
             b.c.hot + b.c.ram + b.c.disk_hits + b.c.miss == kEvents && b.c.saves == b.c.miss &&
             b.c.applies == any && b.c.attempted == any && b.lat.size() == kEvents &&
             b.hot_end <= kHotBytes && b.ram_end <= kRamBytes;
    }
    Counters tot[2][2]{};
    std::vector<uint64_t> pool[2][2];
    for (const Block& b : blocks) {
        add(tot[b.trc][b.arm], b.c);
        pool[b.trc][b.arm].insert(pool[b.trc][b.arm].end(), b.lat.begin(), b.lat.end());
    }
    for (int t = 0; t < 2; ++t)
        ok = ok && tot[t][0].events == tot[t][1].events && tot[t][0].selects == tot[t][1].selects &&
             tot[t][0].restores == tot[t][1].restores && tot[t][0].changes == tot[t][1].changes;
    if (!ok) { std::fprintf(stderr, "operation-parity checks failed; no receipt written\n"); return 1; }
    FILE* out = stdout;
    if (argc == 2 && std::strcmp(argv[1], "-") != 0) {
        out = std::fopen(argv[1], "wb");
        if (!out) { std::perror("receipt"); return 3; }
    }
    std::fprintf(out, "{\"schema\":\"ls-q4-tier-abba/3\",\"method\":\"measured; policy CPU only; "
                      "stub payload copies; wall-clock CLOCK_MONOTONIC per event; no win claim\",\n");
    std::fprintf(out, " \"budget_bytes\":{\"hot\":%zu,\"ram\":%zu,\"disk\":0},\n", kHotBytes, kRamBytes);
    std::fprintf(out, " \"protocol\":{\"per_repetition\":\"balanced warm-up (A,B alternating by "
                      "rep), then A1 B1 B2 A2 per trace; trace order alternates by rep\","
                      "\"repetitions\":%d,\"warmup_events_per_run\":%zu,"
                      "\"fresh_policy_state_per_block\":true},\n", kReps, kWarmup);
    std::fprintf(out, " \"traces\":{\n");
    for (int t = 0; t < 2; ++t)
        std::fprintf(out, "  \"%s\":{\"seed\":%llu,\"events\":%zu,\"event_digest\":\"0x%016llx\","
                          "\"owner_epoch_changes\":%zu,\"description\":\"%s\"}%s\n", trace_name[t],
                     (unsigned long long)traces[t].seed, kEvents,
                     (unsigned long long)traces[t].digest, traces[t].changes,
                     traces[t].description, t == 0 ? "," : "");
    std::fprintf(out, " },\n \"results\":{\n");
    for (int t = 0; t < 2; ++t) {
        std::fprintf(out, "  \"%s\":{\n", trace_name[t]);
        for (int a = 0; a < 2; ++a) {
            const Counters& c = tot[t][a];
            double mean = 0;
            uint64_t p95 = 0;
            stats(pool[t][a], &mean, &p95);
            std::fprintf(out, "   \"%s\":{\"policy\":\"LsQ4TieredImages<StubImage, %s>\","
                              "\"blocks\":%zu,\"events\":%llu,\"hot_hit_rate\":%.6f,"
                              "\"any_tier_hit_rate\":%.6f,\"mean_ns\":%.3f,\"p95_ns\":%llu,"
                              "\"ops\":{\"selects\":%llu,\"owner_epoch_changes\":%llu,"
                              "\"restores\":%llu,\"saves\":%llu,\"captures\":%llu,"
                              "\"transfers\":%llu,\"applies\":%llu}}%s\n", a == 0 ? "A" : "B",
                         a == 0 ? "false" : "true", size_t(kReps) * 2,
                         (unsigned long long)c.events, rate(c.hot, c.events),
                         rate(c.hot + c.ram + c.disk_hits, c.events), mean,
                         (unsigned long long)p95, (unsigned long long)c.selects,
                         (unsigned long long)c.changes, (unsigned long long)c.restores,
                         (unsigned long long)c.saves, (unsigned long long)c.captures,
                         (unsigned long long)c.transfers, (unsigned long long)c.applies,
                         a == 0 ? "," : "");
        }
        std::fprintf(out, "  }%s\n", t == 0 ? "," : "");
    }
    std::fprintf(out, " },\n \"blocks\":[\n");
    for (size_t i = 0; i < blocks.size(); ++i) {
        const Block& b = blocks[i];
        std::fprintf(out, "  {\"trace\":\"%s\",\"label\":\"%s\",\"arm\":\"%s\",\"rep\":%d,"
                          "\"events\":%zu,\"hot_hits\":%llu,\"ram_hits\":%llu,\"misses\":%llu,"
                          "\"hot_hit_rate\":%.6f,\"any_tier_hit_rate\":%.6f,\"mean_ns\":%.3f,"
                          "\"p95_ns\":%llu,\"saves\":%llu,\"transfers\":%llu}%s\n",
                     trace_name[b.trc], b.label, b.arm == 0 ? "A" : "B", b.rep, size_t(kEvents),
                     (unsigned long long)b.c.hot, (unsigned long long)b.c.ram,
                     (unsigned long long)b.c.miss, rate(b.c.hot, b.c.events),
                     rate(b.c.hot + b.c.ram + b.c.disk_hits, b.c.events), b.mean_ns,
                     (unsigned long long)b.p95_ns, (unsigned long long)b.c.saves,
                     (unsigned long long)b.c.transfers, i + 1 < blocks.size() ? "," : "");
    }
    std::fprintf(out, " ],\n \"checks\":{\"all_passed\":true,\"detail\":\"every block: events/selects/"
                      "restores == trace events; owner-epoch changes and event digest match its "
                      "trace; restore outcomes sum to events; save_calls == misses; "
                      "apply/attempted == any-tier hits; budgets respected at block end; per trace, "
                      "A and B totals equal on events/selects/restores/changes\"}\n}\n");
    std::fclose(out);
    return 0;
}
