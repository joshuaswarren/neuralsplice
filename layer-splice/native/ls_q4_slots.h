// ls_q4_slots.h: per-slot state and the batched LSP1 serve loop of
// ls-worker-strata-q4 --slots N (N > 1). Host-independent: the engine sits
// behind a small adapter, so the loop also runs against a fake in CI.
//
// --slots 1 never enters this file's loop; it stays on ls_strata_q4_serve.
//
// Engine adapter:
//   int  slots() const;
//   int  slot_pos(int slot) const;
//   bool slot_reset(int slot, std::string & err);
//   bool slot_prefill(int slot, const int32_t * ids, int n, int & next, std::string & err);
//   bool slot_step(const int * slots, const int * ids, int rows, int * next, std::string & err);
//
// Wire records are in layer-splice/ABI.md under LSP1_SLOTS.
#pragma once

#include "ls_strata_q4_loop.h"

#include <cerrno>
#include <limits>

// The engine's logits buffer holds 16 rows, one per slot of a batched step.
#define LS_Q4_MAX_SLOTS 16

static inline bool ls_q4_parse_slots(const char * s, int & out) {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1 || v > LS_Q4_MAX_SLOTS) return false;
    out = static_cast<int>(v);
    return true;
}

static inline int ls_q4_slot_batch_limit(int exact_rows, int max_tokens) {
    return std::max(1, std::min(exact_rows, max_tokens));
}

static inline const char * ls_q4_slots_cap(bool has_engine, bool has_batch_exact) {
    if (!has_engine) return "stub";
    return has_batch_exact
        ? "supported (--slots 2..16: greedy, no drafter, no prefix cache)"
        : "requires-strata-q4-batch-exact.patch";
}

struct LsQ4SlotTable {
    struct Slot {
        bool live = false;
        int pos = 0;  // tokens in this slot's KV, checked against the engine after every step
    };
    std::vector<Slot> slots;
    uint64_t batched_steps = 0;

    explicit LsQ4SlotTable(int n) : slots(static_cast<size_t>(n)) {}

    bool valid(uint32_t k) const { return k < slots.size(); }

    template <class Eng>
    bool reset(Eng & eng, int k, std::string & err) {
        if (!eng.slot_reset(k, err)) return false;
        slots[static_cast<size_t>(k)] = Slot{};
        return check(eng, err);
    }

    template <class Eng>
    bool prefill(Eng & eng, int k, const int32_t * ids, int n, int & next, std::string & err) {
        Slot & s = slots[static_cast<size_t>(k)];
        if (s.live) { err = "slot " + std::to_string(k) + " is live: reset it before a new prompt"; return false; }
        if (!eng.slot_prefill(k, ids, n, next, err)) return false;
        s.live = true;
        s.pos = n;
        return check(eng, err);
    }

    // One token for each row, each in its own live slot.
    template <class Eng>
    bool step(Eng & eng, const std::vector<int> & rows, const std::vector<int> & ids,
              std::vector<int> & next, std::string & err) {
        std::vector<int> target = rows;
#ifdef LS_Q4_PLANT_SLOT_MIXUP
        // Negative control, test builds only: one batched step runs its first
        // two rows on each other's KV. Positions stay right; only IDs can tell.
        if (rows.size() > 1 && batched_steps == 2) std::swap(target[0], target[1]);
#endif
        next.assign(rows.size(), -1);
        if (!eng.slot_step(target.data(), ids.data(), static_cast<int>(rows.size()), next.data(), err)) return false;
        for (int k : rows) slots[static_cast<size_t>(k)].pos += 1;
        if (rows.size() > 1) ++batched_steps;
        return check(eng, err);
    }

private:
    template <class Eng>
    bool check(const Eng & eng, std::string & err) const {
        for (size_t k = 0; k < slots.size(); ++k) {
            const int at = eng.slot_pos(static_cast<int>(k));
            if (at == slots[k].pos) continue;
            err = "slot " + std::to_string(k) + " is at " + std::to_string(at) + ", expected " +
                  std::to_string(slots[k].pos);
            return false;
        }
        return true;
    }
};

template <typename Eng>
static LsStrataQ4Stats ls_strata_q4_serve_slots(Eng & eng, lsp1_channel * in, lsp1_channel * out,
                                                const std::vector<int32_t> & eog_ids,
                                                const std::atomic_bool * stop = nullptr) {
    using Clock = std::chrono::steady_clock;
    if (lsp1_channel_dtype(in) != LSP1_DTYPE_U32 || lsp1_channel_dtype(out) != LSP1_DTYPE_U32)
        LS_STRATA_Q4_DIE("slot channels must be u32");
    LsQ4SlotTable table(eng.slots());
    LsStrataQ4Stats st;
    std::string err;
    std::vector<int> rows, ids, next;
    std::vector<uint32_t> words, reply;

    for (;;) {
        words.resize(lsp1_channel_capacity(in) / sizeof(uint32_t));
        uint32_t shape[3] = {}, flags = 0;
        // 1 s ticks so that a stop order is seen while idle, as in ls_strata_q4_serve.
        const auto idle_end = Clock::now() + std::chrono::hours(1);
        for (;;) {
            if (stop && *stop) return st;
            const int rc = lsp1_consume(in, words.data(), words.size() * sizeof(uint32_t), shape, &flags, 1.0);
            if (rc > 0) break;
            if (rc < 0) LS_STRATA_Q4_DIE("consume error");
            if (Clock::now() >= idle_end) LS_STRATA_Q4_DIE("consume timeout");
        }
        if (stop && *stop) return st;
        const bool end = (flags & LSP1_END_OF_SESSION) != 0;
        const uint32_t op = flags & ~LSP1_END_OF_SESSION;

        if (end && op == 0) return st;

        if (op == (LSP1_SLOTS | LSP1_COMMIT | LSP1_RESET)) {
            if (shape[0] != 1 || shape[1] != 2 || shape[2] != 0 || words.size() < 2 ||
                words[0] != UINT32_MAX || !table.valid(words[1]))
                LS_STRATA_Q4_DIE("invalid slot reset");
            if (!table.reset(eng, static_cast<int>(words[1]), err))
                LS_STRATA_Q4_DIE(("slot reset failed: " + err).c_str());
            if (end) return st;
            continue;
        }
        if (op != LSP1_SLOTS)
            LS_STRATA_Q4_DIE("a --slots worker takes LSP1_SLOTS records only");

        const uint32_t B = shape[0], W = shape[1];
        if (B < 1 || B > table.slots.size() || W < 2 || shape[2] != 0 || (B > 1 && W != 2) ||
            static_cast<uint64_t>(B) * W > words.size() ||
            W - 1 > static_cast<uint32_t>(std::numeric_limits<int>::max()))
            LS_STRATA_Q4_DIE("invalid slot record shape");
        rows.clear();
        ids.clear();
        for (uint32_t r = 0; r < B; ++r) {
            const uint32_t k = words[static_cast<size_t>(r) * W];
            if (!table.valid(k)) LS_STRATA_Q4_DIE("slot out of range");
            if (std::find(rows.begin(), rows.end(), static_cast<int>(k)) != rows.end())
                LS_STRATA_Q4_DIE("a slot twice in one step");
            if (B > 1 && !table.slots[k].live) LS_STRATA_Q4_DIE("batched step on an empty slot");
            rows.push_back(static_cast<int>(k));
            ids.push_back(static_cast<int>(words[static_cast<size_t>(r) * W + 1]));
        }

        if (B == 1 && (W > 2 || !table.slots[static_cast<size_t>(rows[0])].live)) {
            next.assign(1, -1);
            if (!table.prefill(eng, rows[0], reinterpret_cast<const int32_t *>(words.data() + 1),
                               static_cast<int>(W - 1), next[0], err))
                LS_STRATA_Q4_DIE(("slot prefill failed: " + err).c_str());
            st.total_reqs += 1;
        } else {
            if (!table.step(eng, rows, ids, next, err))
                LS_STRATA_Q4_DIE(("slot step failed: " + err).c_str());
            st.total_rounds += 1;
        }

        reply.clear();
        for (uint32_t r = 0; r < B; ++r) {
            reply.push_back(static_cast<uint32_t>(rows[r]));
            reply.push_back(static_cast<uint32_t>(next[r]));
            reply.push_back(std::binary_search(eog_ids.begin(), eog_ids.end(), next[r]) ? 1u : 0u);
        }
        const uint32_t rshape[3] = { B, 3, 1 };
        if (!ls_q4_produce(out, reply.data(), reply.size() * sizeof(uint32_t), rshape, LSP1_SLOTS, end, stop)) return st;
        if (end) return st;
    }
}
