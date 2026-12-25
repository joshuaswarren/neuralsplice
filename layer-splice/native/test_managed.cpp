#include "ls_managed.h"
#include "chonk.h"
#include "verify_rows.h"
#include <cstring>
#include <unistd.h>
#include <cassert>
#include <cstdio>

static void test_chonk() {
    for (const char * bad : {"", "0", "-1", "+1", "1.5", "1GB", " 12", "18446744073709551615"})
        assert(!chonk_cache_bytes(bad));
    assert(chonk_cache_bytes("4096") == (uint64_t(4) << 30));
    setenv("LLAMA_MOE_CACHE_TRACE", "trace", 1);
    assert(!chonk_configure(true));
    unsetenv("LLAMA_MOE_CACHE_TRACE");
    assert(chonk_configure(true));
    assert(!strcmp(getenv("LLAMA_NEMOCHONK_GDP3"), "compact"));
    assert(!strcmp(getenv("LLAMA_NEMOCHONK_MOE_PREFETCH"), "1"));
    assert(chonk_configure(false));
    assert(!strcmp(getenv("LLAMA_CHONK_MOE_PREFETCH"), "0"));
    assert(!strcmp(getenv("LLAMA_NEMOCHONK_MOE_PREFETCH"), "0"));

    assert(managed_request_ok(9, 2, 10, 256, 259, CHONK_K));
    assert(managed_request_ok(9, 0, 10, 258, 259, CHONK_K));
    assert(!managed_request_ok(9, 3, 10, 0, 259, CHONK_K));
    assert(!managed_request_ok(10, 1, 10, 0, 259, CHONK_K));
    assert(!managed_request_ok(9, 2, 10, 257, 259, CHONK_K));
    assert(!managed_request_ok(9, UINT32_MAX, 10, 0, 259, CHONK_K));

    char path[] = "/tmp/ls-chonk-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    auto * writer = lsp1_channel_create(path, "managed", 64, LSP1_DTYPE_U32, 3);
    auto * reader = lsp1_channel_open(path, false, 1);
    unlink(path);
    assert(reader && writer);
    const uint32_t draft[] = {7, 8};
    for (uint32_t offered = 0; offered <= CHONK_K; ++offered) {
        for (uint32_t keep = 0; keep <= offered; ++keep) {
            uint32_t target[] = {7, 8, 9};
            target[keep] = 99; // correction or full-accept bonus; later matches are not emitted
            const auto r = managed_resolve(draft, offered, target, offered + 1, 0);
            assert(r.ok && r.emit == keep + 1 && r.trim == offered - keep && r.accepted == keep);
            const uint32_t shape[] = {1, r.emit, 1};
            const uint32_t end = (offered + 1) << LSP1_EOG_SHIFT;
            const uint32_t reply = managed_reply_flags(LSP1_MANAGED, end, r.emit);
            assert(lsp1_produce(writer, target, r.emit * 4, shape, reply, false));
            uint32_t payload[LSP1_MANAGED_STATS], dims[3], flags;
            assert(lsp1_consume(reader, payload, sizeof(payload), dims, &flags, 1) == 1);
            assert(flags == (LSP1_MANAGED_DONE | (keep == offered ? end : 0)));
            assert(dims[1] == keep + 1 && payload[keep] == 99);
            const uint32_t stats[] = {offered, r.accepted, offered + 1, 11, 22, 33};
            assert(managed_send_stats(writer, stats));
            assert(lsp1_consume(reader, payload, sizeof(payload), dims, &flags, 1) == 1);
            assert(!flags && dims[0] == 1 && dims[1] == 6 && dims[2] == 1);
            assert(payload[0] == offered && payload[1] == keep && payload[2] - payload[1] - 1 == r.trim);
        }
    }
    lsp1_channel_close(reader);
    lsp1_channel_close(writer);
    std::puts("PASS Chonk budget, controls and LSP1 K=0..2 acceptance, correction, EOG and stats");
}

static void test_recurrent_verify() {
    int pos = 0, n = 0, last_width = 0, fault = 0;
    float logits[3][2];
    auto reset = [&] { pos = last_width = 0; };
    auto submit = [&](int start, int rows, bool output) {
        assert(start == pos);
        pos += rows;
        if (!output) return true;
        assert(rows <= 3);
        n = rows;
        for (int i = 0; i < rows; ++i) {
            logits[i][0] = float(start + i);
            logits[i][1] = -1.0f;
        }
        if (fault == 1 && rows == 2) logits[0][1] = std::nextafter(-1.f, 0.f);
        if (fault == 2 && last_width == 3) logits[0][1] = 0.f;
        if (fault == 3) logits[rows - 1][0] = INFINITY;
        last_width = rows;
        return fault != 4;
    };
    auto row = [&](int i) -> const float * {
        assert(i >= 0 && i < n);
        return fault == 5 ? nullptr : logits[i];
    };
    auto probe = [&] { return verify_rows(2, {1, 48, 253}, 3, true, true, reset, submit, row); };
    assert(probe() == 0);
    for (fault = 1; fault <= 5; ++fault) assert(probe() != 0);
    std::puts("PASS recurrent VERIFY: every logit, continuation, nonfinite, decode and missing-row controls");
}

// Managed rounds on a replay ring, end to end over a toy recurrence: draft, one batched VERIFY, trim. The cache follows
// llama.cpp's rs_replay: one committed state plus the last batch's inputs; a trim reaches only into that batch, once.
static void test_ring_rounds() {
    constexpr int width = 8, tokens = 6000;
    struct Ring {
        uint32_t state = 1;
        std::vector<uint32_t> pending;
        size_t budget = 0;
        static uint32_t step(uint32_t s, uint32_t token) { return (s ^ token) * 2654435761u + 12345u; }
        std::vector<uint32_t> submit(const std::vector<uint32_t> & rows) {
            for (uint32_t t : pending) state = step(state, t);
            pending.clear();
            std::vector<uint32_t> argmax;
            uint32_t s = state;
            for (uint32_t t : rows) argmax.push_back((s = step(s, t)) >> 20);
            const bool keep = rows.size() >= 2 && rows.size() <= (size_t) width;
            if (keep) pending = rows;
            else state = s;
            budget = keep ? rows.size() - 1 : 0;
            return argmax;
        }
        bool trim(size_t n) {
            if (n > budget) return false;
            pending.resize(pending.size() - n);
            budget = 0;
            return true;
        }
    };
    std::vector<uint32_t> plain = { 7 };
    for (Ring serial; plain.size() <= (size_t) tokens + width;) plain.push_back(serial.submit({ plain.back() })[0]);

    // Every miss-th proposal is wrong (0: none), so rounds end at every depth and on both sides of a pad block.
    for (uint32_t miss : { 0u, 1u, 2u, 5u, 11u }) {
        for (int k : { 1, 4, 7 }) {
            Ring ring;
            std::vector<uint32_t> out = { 7 };
            uint32_t passes = 0, draws = 0;
            while (out.size() <= (size_t) tokens) {
                const int pos = (int) out.size() - 1;
                const int cap = kv_block_rows(pos, std::min(k, width - 1) + 1) - 1;
                std::vector<uint32_t> rows = { out.back() };
                for (int i = 0; i < cap; ++i) rows.push_back(plain[pos + 1 + i] ^ (miss && ++draws % miss == 0));
                assert(rows.size() <= (size_t) width && pos / 256 == (pos + cap) / 256);
                const auto argmax = ring.submit(rows);
                ++passes;
                const auto r = managed_resolve(rows.data() + 1, cap, argmax.data(), rows.size(), 0);
                assert(r.ok && (!r.trim || ring.trim(r.trim)));   // never deeper than the ring
                out.insert(out.end(), argmax.begin(), argmax.begin() + r.emit);
                assert(out.size() <= plain.size() && std::equal(out.begin(), out.end(), plain.begin()));
            }
            assert(miss == 1 ? passes == tokens : passes < tokens);   // accepted proposals save target passes
            if (!miss && k == 7) assert(passes == tokens / width);
        }
    }
    Ring once;
    once.submit({ 1, 2, 3 });
    assert(!once.trim(3) && once.trim(1) && !once.trim(1));   // too deep, then single use
    std::puts("PASS replay-ring rounds: serial tokens at every acceptance, no trim past the last batch");
}

static void test_chained_kv_boundary() {
    const uint32_t draft[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    for (int pos = 248; pos <= 257; ++pos) {
        // The first physical submit may be short, e.g. pos=253 => [3, 8, 5].
        for (uint32_t reject = 0; reject <= 15; ++reject) {
            uint32_t target[16];
            std::copy_n(draft, 15, target);
            target[15] = 16;
            if (reject < 15) target[reject] = 99;
            int start = 0, end = 0;
            do {
                start = end;
                end += kv_block_rows(pos + start, std::min(8, 16 - start));
            } while (end <= (int) reject);
            const auto r = managed_resolve(draft, 15, target, end, start, true);
            assert(r.ok && r.accepted == reject && r.emit == reject + 1);
            assert(r.trim == end - r.emit && r.trim < (uint32_t) (end - start));
            if (end < 16) {
                // Without chain mode, an early reply is invalid. In chain mode,
                // actually submitting any later block would overrun the ring.
                assert(!managed_resolve(draft, 15, target, end, 0).ok);
                assert(!managed_resolve(draft, 15, target, 16, end, true).ok);
            }
        }
    }
}

int main() {
    test_recurrent_verify();
    test_ring_rounds();
    test_chained_kv_boundary();
    const uint32_t draft[] = { 5, 6, 7 };
    {   // Full accept: all three proposals plus the target's next token, nothing to trim.
        const uint32_t argmax[] = { 5, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 0);
        assert(r.ok && r.accepted == 3 && r.emit == 4 && r.trim == 0);
    }
    {   // Reject at the second proposal: the correction replaces it, two rows roll back.
        const uint32_t argmax[] = { 5, 9, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 0);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 2);
    }
    {   // A later match never rescues a proposal behind a rejection.
        const uint32_t argmax[] = { 4, 6, 7, 8 };
        const auto r = managed_resolve(draft, 3, argmax, 4, 0);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 3);
    }
    {   // Scalar prefix verify stopped on the mismatch: its rows are all kept.
        const uint32_t argmax[] = { 5, 9 };
        const auto r = managed_resolve(draft, 3, argmax, 2, 1, true);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 0);
    }
    {   // No proposal is a plain decode step.
        const uint32_t argmax[] = { 8 };
        const auto r = managed_resolve(draft, 0, argmax, 1, 0);
        assert(r.ok && r.accepted == 0 && r.emit == 1 && r.trim == 0);
    }
    {   // A short verify that did not end on a mismatch has no correction token to emit.
        const uint32_t argmax[] = { 5, 6 };
        assert(!managed_resolve(draft, 3, argmax, 2, 1, true).ok);
        assert(!managed_resolve(draft, 3, argmax, 0, 0, true).ok);
        const uint32_t early[] = { 4, 6 };   // stopped one submit after the mismatch
        assert(!managed_resolve(draft, 3, early, 2, 1, true).ok);
        const uint32_t wide[] = { 5, 6, 7, 8, 9 };
        assert(!managed_resolve(draft, 3, wide, 5, 4, true).ok);
    }
    {   // A draft wider than one submit is verified in width-row blocks, and the chain stops after
        // the block that holds the first rejection: the rows to trim stay inside the last submit.
        const uint32_t d7[] = { 1, 2, 3, 4, 5, 6, 7 };
        const uint32_t all[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        auto r = managed_resolve(d7, 7, all, 8, 4, true);
        assert(r.ok && r.accepted == 7 && r.emit == 8 && r.trim == 0);
        const uint32_t first[] = { 1, 9, 3, 4 };          // rejected in the first block: one submit
        r = managed_resolve(d7, 7, first, 4, 0, true);
        assert(r.ok && r.accepted == 1 && r.emit == 2 && r.trim == 2);
        const uint32_t edge[] = { 1, 2, 3, 9 };           // the first block rejects the next block's first row
        r = managed_resolve(d7, 7, edge, 4, 0, true);
        assert(r.ok && r.accepted == 3 && r.emit == 4 && r.trim == 0);
        const uint32_t second[] = { 1, 2, 3, 4, 5, 9, 7, 8 };
        r = managed_resolve(d7, 7, second, 8, 4, true);
        assert(r.ok && r.accepted == 5 && r.emit == 6 && r.trim == 2);
        const uint32_t ran_on[] = { 1, 9, 3, 4, 5, 6, 7, 8 };   // kept submitting past the rejection
        assert(!managed_resolve(d7, 7, ran_on, 8, 4, true).ok);
        const uint32_t d4[] = { 1, 2, 3, 4 };                   // 4 + 1 rows
        const uint32_t five[] = { 1, 2, 3, 4, 5 };
        r = managed_resolve(d4, 4, five, 5, 4, true);
        assert(r.ok && r.accepted == 4 && r.emit == 5 && r.trim == 0);
    }
    {   // Split VERIFY: on by default exactly when a drafter is attached; the flag overrides both ways.
        assert(q4_split_wanted(nullptr, true) && !q4_split_wanted(nullptr, false));
        assert(q4_split_wanted("1", false) && q4_split_wanted("1", true));
        assert(!q4_split_wanted("0", true) && !q4_split_wanted("0", false) && !q4_split_wanted("", true));
    }
    std::puts("PASS managed round resolution");
    test_chonk();
}
