// Exact token-prefix reuse and explicit root leases for the Strata Q4 worker.
#pragma once

#include "ls_q4_images.h"
#include "lsp1.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct LsQ4Prefix {
    std::vector<int32_t> prompt;
    int first = 0;
    bool leased = false;
    bool append = false;
    bool tagged = false;
    std::array<uint8_t, 32> owner{};
    uint64_t epoch = 0;

    void set_owner(const std::array<uint8_t, 32>& id, uint64_t e) {
        tagged = true;
        owner = id;
        epoch = e;
        leased = append = false;
        prompt.clear();
        first = 0;
    }
    void clear_owner() {
        tagged = false;
        owner.fill(0);
        epoch = 0;
        leased = append = false;
        prompt.clear();
        first = 0;
    }
    void drop() {
        leased = append = false;
        prompt.clear();
        first = 0;
    }

    template<class Eng>
    void sync_owner(Eng& eng) const {
        if (tagged) eng.snapshots_set_owner(owner, epoch);
        else eng.snapshots_clear_owner();
    }

    template<class Eng>
    uint32_t root(Eng& eng, uint32_t flags) {
        sync_owner(eng);
        if ((flags & LSP1_ROOT_DROP) && (flags & LSP1_ROOT_RESTORE)) return 2;
        if (flags & LSP1_ROOT_DROP) {
            eng.snapshots_clear_owner();
            drop();
            return 0;
        }
        if (flags & LSP1_ROOT_SNAP) {
            const int chunk = std::max(1, eng.chunk_size());
            const bool boundary = prompt.size() < static_cast<size_t>(chunk) ||
                                  prompt.size() % static_cast<size_t>(chunk) == 0;
            if (prompt.empty() || eng.pos() != static_cast<int>(prompt.size())) return 2;
            const bool saved_ok = eng.snapshot_has_exact(prompt.data(), eng.pos()) ||
                eng.save_prefix(prompt.data(), eng.pos(), first, boundary);
            leased = saved_ok;
            eng.reset_suffix(prompt.data(), eng.pos());
            append = true;
            return saved_ok ? 0 : 2;
        }
        if (flags & LSP1_ROOT_RESTORE) {
            if (!leased || prompt.empty()) return 1;
            int restored_first = 0;
            if (!eng.restore_prefix_exact(prompt.data(), static_cast<int>(prompt.size()), restored_first)) {
                eng.reset();
                drop();
                return 4;
            }
            first = restored_first;
            append = true;
            return 0;
        }
        return 1;
    }

    template<class Eng>
    bool prefill(Eng& eng, const int32_t* ids, int n, std::vector<float>* logits,
                 int& next, int& reused, std::string& err) {
        if (!ids || n <= 0) { err = "empty Q4 prefix"; return false; }
        sync_owner(eng);
        auto feed = [&](int offset, int count) {
            return count == 0 || eng.prefill(ids + offset, count, logits, next, err);
        };
        if (append) {
            append = false;
            reused = eng.pos();
            return feed(0, n);
        }

        const int chunk = std::max(1, eng.chunk_size());
        const int boundary = n < chunk ? n : n - n % chunk;
        reused = 0;
        bool attempted_restore = false;
        const bool restored = !logits && eng.snapshot_restore(ids, n, chunk, reused, next,
            [&](const auto& image, int count) { return eng.restore_prefix(ids, count, image); },
            &attempted_restore);
        if (!restored && (eng.pos() || attempted_restore)) eng.reset();
        if (logits) {
            prompt.assign(ids, ids + n);
            const bool ok = feed(0, n);
            first = next;
            return ok;
        }
        if (boundary > reused) {
            if (!feed(reused, boundary - reused)) return false;
            eng.save_prefix(ids, boundary, next, true);
        }
        prompt.assign(ids, ids + n);
        const int suffix_start = std::max(boundary, reused);
        if (n > suffix_start && !feed(suffix_start, n - suffix_start)) return false;
        first = next;
        return true;
    }
};
