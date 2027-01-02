// ls_q4_slots.h: per-slot state for ls-worker-strata-q4.
//
// Two halves share this header:
//  - The batched LSP1 serve loop of `--slots N` (N > 1): LsQ4SlotTable and
//    ls_strata_q4_serve_slots. `--slots 1` never enters that loop; it stays on
//    ls_strata_q4_serve. Wire records are in layer-splice/ABI.md under
//    LSP1_SLOTS. Engine adapter: slots(), slot_pos(), slot_reset(),
//    slot_prefill(), slot_step().
//  - The parity/gate instrumentation of `--slots-parity-test`: fault
//    injection, GPU-memory probes and ls_q4_run_slots_parity_selftest*, the
//    matched c=1/2/4/8 sweep behind tools/dgx_spark_strata_q4_gate.py.
//    Engine adapter: slots(), select_slot(), reset(), forward(),
//    forward_batch(), step_ms(), gpu_mem(), state_bytes().
//
// Host-independent: the engine sits behind small adapters, so both loops also
// run against fakes in CI.
#pragma once

#include "ls_q4_kv.h"
#include "ls_strata_q4_loop.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#include <unistd.h>

// The engine's logits buffer holds 16 rows, one per slot of a batched step.
#define LS_Q4_MAX_SLOTS 16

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

        if (op == (LSP1_SLOTS | LSP1_COMMIT | LSP1_RESET)) {
            if (shape[0] != 1 || shape[1] != 2 || shape[2] != 0 || words[0] != UINT32_MAX || !table.valid(words[1]))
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
            static_cast<uint64_t>(B) * W > words.size())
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


enum class LsQ4SlotFault : int {
    None = 0,
    SwapKvSlots = 1,        // routes slot 0's decode token into slot 1's KV/GDN state
    AliasKvSlots = 2,       // decodes every active slot against slot 0's KV/GDN state
    CorruptNeighborPos = 3, // advances slot 1's position by +1 before batched decode
};

inline bool ls_q4_parse_slots(const char * raw, int & out_slots) {
    if (!raw || !raw[0]) return false;
    char * end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (!end || *end != '\0' || val < 1 || val > 64) return false;
    out_slots = static_cast<int>(val);
    return true;
}

inline const char * ls_q4_slot_fault_name(LsQ4SlotFault fault) {
    switch (fault) {
        case LsQ4SlotFault::None: return "none";
        case LsQ4SlotFault::SwapKvSlots: return "swap-slots";
        case LsQ4SlotFault::AliasKvSlots: return "alias-slot0";
        case LsQ4SlotFault::CorruptNeighborPos: return "corrupt-neighbor-pos";
    }
    return "unknown";
}

inline bool ls_q4_parse_slot_fault(const char * raw, LsQ4SlotFault & out) {
    if (!raw || !raw[0]) return false;
    if (std::strcmp(raw, "none") == 0) { out = LsQ4SlotFault::None; return true; }
    if (std::strcmp(raw, "swap-slots") == 0) { out = LsQ4SlotFault::SwapKvSlots; return true; }
    if (std::strcmp(raw, "alias-slot0") == 0) { out = LsQ4SlotFault::AliasKvSlots; return true; }
    if (std::strcmp(raw, "corrupt-neighbor-pos") == 0) { out = LsQ4SlotFault::CorruptNeighborPos; return true; }
    return false;
}

inline int ls_q4_effective_max_ctx(int requested_max_ctx, int slots, int kv_format) {
    if (requested_max_ctx > 0) return requested_max_ctx;
    return (slots > 1 && kv_format == LS_Q4_KV_FP16) ? 16384 : 262144;
}

inline int ls_q4_effective_logits_rows(int requested_logits_rows, int slots) {
    return slots > 1 ? std::max(requested_logits_rows, std::max(16, slots)) : requested_logits_rows;
}

struct LsQ4GpuMem {
    bool valid = false;
    uint64_t used_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool integrated = false;
};

inline double ls_q4_bytes_to_gib(uint64_t bytes) {
    return static_cast<double>(bytes) / 1073741824.0;
}

inline LsQ4GpuMem ls_q4_gpu_mem_delta(const LsQ4GpuMem & mem, uint64_t baseline_used_bytes,
                                      uint64_t model_resident_bytes) {
    if (!mem.valid) return LsQ4GpuMem{};
    LsQ4GpuMem out = mem;
    if (baseline_used_bytes > 0 && mem.used_bytes > baseline_used_bytes) {
        out.used_bytes = mem.used_bytes - baseline_used_bytes;
    } else if (model_resident_bytes > 0) {
        out.used_bytes = model_resident_bytes;
    }
    return out;
}

template <class Eng, class MemProbe>
inline LsQ4GpuMem ls_q4_probe_gpu_mem(Eng & eng, MemProbe && probe, uint64_t baseline_used_bytes,
                                      uint64_t model_resident_bytes) {
    LsQ4GpuMem m = eng.gpu_mem();
    if constexpr (!std::is_same_v<std::decay_t<MemProbe>, std::nullptr_t>) {
        if (!m.valid && probe) {
            m = probe();
        }
    }
    return ls_q4_gpu_mem_delta(m, baseline_used_bytes, model_resident_bytes);
}

inline LsQ4GpuMem ls_q4_peak_gpu_mem(const LsQ4GpuMem & a, const LsQ4GpuMem & b) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    LsQ4GpuMem out = a;
    if (b.used_bytes > out.used_bytes) out.used_bytes = b.used_bytes;
    if (b.total_bytes > out.total_bytes) out.total_bytes = b.total_bytes;
    if (out.total_bytes >= out.used_bytes) {
        out.free_bytes = out.total_bytes - out.used_bytes;
    }
    out.integrated = a.integrated || b.integrated;
    return out;
}

inline std::string ls_q4_gpu_mem_json(const LsQ4GpuMem & m) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    if (!m.valid) return "null";
    os << std::fixed << std::setprecision(3) << ls_q4_bytes_to_gib(m.used_bytes);
    return os.str();
}

inline bool ls_q4_parse_concurrencies(const char * raw, std::vector<int> & out_levels) {
    out_levels.clear();
    if (!raw || !raw[0]) return false;
    const char * p = raw;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        char * end = nullptr;
        const long val = std::strtol(p, &end, 10);
        if (end == p || val < 1 || val > 64) {
            out_levels.clear();
            return false;
        }
        const int iv = static_cast<int>(val);
        if (std::find(out_levels.begin(), out_levels.end(), iv) != out_levels.end()) {
            out_levels.clear();
            return false;
        }
        out_levels.push_back(iv);
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ',') {
            ++p;
        } else if (*p != '\0') {
            out_levels.clear();
            return false;
        }
    }
    return !out_levels.empty();
}

inline uint64_t ls_q4_kv_multi_slot_pool_bytes(int n_attn_layers, int n_kv_heads, int head_dim,
                                               int n_tokens_per_slot, int slots, int fmt) {
    if (slots <= 0) return 0;
    const uint64_t one = ls_q4_kv_pool_bytes(n_attn_layers, n_kv_heads, head_dim, n_tokens_per_slot, fmt);
    return one * static_cast<uint64_t>(slots);
}

// Build the slot-index routing vector for one batched decode step, applying an
// optional fault-injection hook (used by tests to verify cross-slot KV mix-ups
// fail the parity check).
inline bool ls_q4_route_batch_slots(const int * logical_slots, int B, int total_slots,
                                    LsQ4SlotFault fault, std::vector<int> & routed,
                                    std::string & err) {
    if (!logical_slots || B < 1 || B > total_slots) {
        err = "invalid batch slot count " + std::to_string(B) + " for " + std::to_string(total_slots) + " slots";
        return false;
    }
    routed.assign(logical_slots, logical_slots + B);
    if (fault == LsQ4SlotFault::SwapKvSlots && B >= 2) {
        for (int i = 0; i + 1 < B; i += 2) {
            std::swap(routed[static_cast<size_t>(i)], routed[static_cast<size_t>(i + 1)]);
        }
    } else if (fault == LsQ4SlotFault::AliasKvSlots && B >= 2 && total_slots >= B) {
        // Plant a cross-slot KV mix-up by routing logical slot i to physical slot
        // (i + 1) % B while keeping all routed physical slots distinct so
        // forward_batch executes and causes a genuine parity mismatch.
        for (int i = 0; i < B; ++i) {
            routed[static_cast<size_t>(i)] = logical_slots[static_cast<size_t>((i + 1) % B)];
        }
    }
    for (int i = 0; i < B; ++i) {
        const int k = routed[static_cast<size_t>(i)];
        if (k < 0 || k >= total_slots) {
            err = "batch slot out of range: " + std::to_string(k);
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (routed[static_cast<size_t>(j)] == k) {
                err = "duplicate batch slot: " + std::to_string(k);
                return false;
            }
        }
    }
    return true;
}

template <class Eng>
inline bool ls_q4_engine_prefill(Eng & eng, const int32_t * ids, int S,
                                 std::vector<float> * logits, int & next_tok, std::string & err) {
    return eng.forward(ids, S, 1, logits, err, logits ? nullptr : &next_tok);
}

template <class Eng>
inline bool ls_q4_engine_decode_plain(Eng & eng, const int32_t * ids, int S,
                                      std::vector<float> * logits, int & next_tok, std::string & err) {
    return eng.forward(ids, S, 1, logits, err, logits ? nullptr : &next_tok);
}

template <class Eng>
inline double ls_q4_engine_step_ms(const Eng & eng) {
    return static_cast<double>(eng.step_ms());
}

// PR #692's SDK patch defines Q4LITE_BATCH_EXACT_ROWS: the widest forward_batch
// call that stays bit-identical to lone decode (above it the packed GEMVs sum
// in another order and a near-tie can pick another token). On an SDK with the
// patch, batches wider than that are stepped in exact-width passes, matching
// what the --slots serve loop sends per engine pass. Chunking applies only
// when logits are not requested: fault-injection builds inspect whole-batch
// logits on the fake engine, which is exact at any width. A batch wider than
// the exact width completes in ceil(B / width) passes; its first-token time is
// recorded when the last pass returns.
#ifndef LS_Q4_BATCH_EXACT_ROWS
#  ifdef Q4LITE_BATCH_EXACT_ROWS
#    define LS_Q4_BATCH_EXACT_ROWS Q4LITE_BATCH_EXACT_ROWS
#  else
#    define LS_Q4_BATCH_EXACT_ROWS 0
#  endif
#endif

template <class Eng>
inline bool ls_q4_forward_batch_rows(Eng & eng, const int * slots_arr, const int32_t * ids, int B,
                                     std::vector<float> * logits, int32_t * next, double * pass_ms,
                                     std::string & err) {
#if LS_Q4_BATCH_EXACT_ROWS > 0
    if (logits == nullptr && B > LS_Q4_BATCH_EXACT_ROWS) {
        for (int r = 0; r < B; r += LS_Q4_BATCH_EXACT_ROWS) {
            const int n = std::min<int>(LS_Q4_BATCH_EXACT_ROWS, B - r);
            if (!eng.forward_batch(slots_arr + r, ids + r, n, nullptr, err, next ? next + r : nullptr)) {
                return false;
            }
            if (pass_ms) *pass_ms += ls_q4_engine_step_ms(eng);
        }
        return true;
    }
#endif
    if (!eng.forward_batch(slots_arr, ids, B, logits, err, next)) return false;
    if (pass_ms) *pass_ms += ls_q4_engine_step_ms(eng);
    return true;
}

template <class Eng>
inline bool ls_q4_slot_prefill(Eng & eng, int slot, const int32_t * ids, int S,
                               std::vector<float> * logits, int & next_tok, std::string & err) {
    if (!eng.select_slot(slot)) {
        err = "select_slot failed for slot " + std::to_string(slot);
        return false;
    }
    eng.reset();
    return ls_q4_engine_prefill(eng, ids, S, logits, next_tok, err);
}

struct LsQ4SlotBatchMetrics {
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double step_ms = 0.0;
    std::vector<double> ttft_s;
    LsQ4GpuMem peak_gpu_mem;
};

struct LsQ4SelftestOpts {
    LsQ4SlotFault fault = LsQ4SlotFault::None;
    const char * report_json = nullptr;
    std::vector<int> active_concurrencies;
    bool lockstep_ttft = false;
    uint64_t baseline_used_bytes = 0;
    uint64_t model_resident_bytes = 0;
};

template <class Eng, class MemProbe>
inline bool ls_q4_batch_greedy_decode_ex(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                         int gen, std::vector<std::vector<int32_t>> & out_tokens,
                                         LsQ4SlotBatchMetrics * metrics, std::string & err,
                                         LsQ4SlotFault fault = LsQ4SlotFault::None,
                                         bool lockstep_ttft = false,
                                         uint64_t baseline_used_bytes = 0,
                                         uint64_t model_resident_bytes = 0,
                                         MemProbe && mem_probe = nullptr) {
    const int B = static_cast<int>(prompts.size());
    if (B < 1 || B > eng.slots()) {
        err = "batch_greedy: " + std::to_string(B) + " prompts for " + std::to_string(eng.slots()) + " slots";
        return false;
    }
    if (gen < 1) {
        err = "batch_greedy: gen must be >= 1";
        return false;
    }
    for (int p = 0; p < B; ++p) {
        if (prompts[static_cast<size_t>(p)].empty()) {
            err = "batch_greedy: empty prompt at index " + std::to_string(p);
            return false;
        }
    }

    out_tokens.assign(static_cast<size_t>(B), {});
    std::vector<int> logical_slots(static_cast<size_t>(B));
    for (int p = 0; p < B; ++p) {
        logical_slots[static_cast<size_t>(p)] = p;
    }
    std::vector<int32_t> cur(static_cast<size_t>(B), -1);
    std::vector<int32_t> nxt(static_cast<size_t>(B), -1);
    std::vector<float> logits_buf;
    std::vector<float> * logits_ptr = (fault == LsQ4SlotFault::None || B < 2) ? nullptr : &logits_buf;

    const auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<double> ttft_s(static_cast<size_t>(B), 0.0);
    LsQ4GpuMem peak_mem = ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes);

    if (lockstep_ttft && B > 1 && fault != LsQ4SlotFault::CorruptNeighborPos) {
        // Interleave chunked prefill across all active slots up to min_len - 1,
        // then finish remaining prompts in length-sorted waves so concurrent
        // prefills emit their first token via forward_batch (matching decode
        // batch numerics and measuring concurrent TTFT without distortion).
        std::vector<size_t> off(static_cast<size_t>(B), 0);
        std::vector<bool> first_done(static_cast<size_t>(B), false);
        const size_t chunk = 64;
        for (int p = 0; p < B; ++p) {
            if (!eng.select_slot(p)) {
                err = "select_slot failed for slot " + std::to_string(p);
                return false;
            }
            eng.reset();
        }
        size_t min_len = prompts[0].size();
        for (int p = 1; p < B; ++p) {
            min_len = std::min(min_len, prompts[static_cast<size_t>(p)].size());
        }
        const size_t phase1_target = (min_len > 1) ? (min_len - 1) : 0;
        while (off[0] < phase1_target) {
            const size_t nb = std::min(chunk, phase1_target - off[0]);
            for (int p = 0; p < B; ++p) {
                const auto & prompt = prompts[static_cast<size_t>(p)];
                const size_t pos = off[static_cast<size_t>(p)];
                if (!eng.select_slot(p)) {
                    err = "select_slot failed for slot " + std::to_string(p);
                    return false;
                }
                int tok = -1;
                if (!ls_q4_engine_prefill(eng, prompt.data() + pos, static_cast<int>(nb),
                                          nullptr, tok, err)) {
                    return false;
                }
                off[static_cast<size_t>(p)] = pos + nb;
                peak_mem = ls_q4_peak_gpu_mem(
                    peak_mem,
                    ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes));
            }
        }
        std::vector<int> order(static_cast<size_t>(B));
        for (int p = 0; p < B; ++p) order[static_cast<size_t>(p)] = p;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return prompts[static_cast<size_t>(a)].size() < prompts[static_cast<size_t>(b)].size();
        });
        // Partition remaining slots into two length-ordered waves so shorter prompts
        // do not wait for the longest prompt's full prefill while still batching
        // every multi-slot first-token step through forward_batch.
        std::vector<std::vector<int>> waves;
        if (B >= 2 && prompts[static_cast<size_t>(order[0])].size() <
                          prompts[static_cast<size_t>(order[B - 1])].size()) {
            const size_t split = static_cast<size_t>(B / 2);
            waves.emplace_back(order.begin(), order.begin() + static_cast<ptrdiff_t>(split));
            waves.emplace_back(order.begin() + static_cast<ptrdiff_t>(split), order.end());
        } else {
            waves.push_back(order);
        }
        for (const std::vector<int> & wave : waves) {
            std::vector<int> wave_logical;
            std::vector<int32_t> wave_ids;
            std::vector<int> wave_indices;
            for (int q : wave) {
                if (first_done[static_cast<size_t>(q)]) continue;
                const auto & prompt = prompts[static_cast<size_t>(q)];
                size_t pos = off[static_cast<size_t>(q)];
                const size_t target = prompt.size() > 1 ? (prompt.size() - 1) : 0;
                if (pos < target) {
                    if (!eng.select_slot(q)) {
                        err = "select_slot failed for slot " + std::to_string(q);
                        return false;
                    }
                    int tok = -1;
                    if (!ls_q4_engine_prefill(eng, prompt.data() + pos, static_cast<int>(target - pos),
                                              nullptr, tok, err)) {
                        return false;
                    }
                    off[static_cast<size_t>(q)] = target;
                    peak_mem = ls_q4_peak_gpu_mem(
                        peak_mem,
                        ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes));
                }
                wave_logical.push_back(q);
                wave_ids.push_back(prompt.back());
                wave_indices.push_back(q);
                first_done[static_cast<size_t>(q)] = true;
            }
            if (wave_indices.empty()) continue;
            if (wave_indices.size() == 1 && fault == LsQ4SlotFault::None) {
                const int p = wave_indices[0];
                int tok = -1;
                if (!eng.select_slot(p) ||
                    !ls_q4_engine_prefill(eng, &wave_ids[0], 1, nullptr, tok, err)) {
                    return false;
                }
                cur[static_cast<size_t>(p)] = tok;
                out_tokens[static_cast<size_t>(p)].push_back(tok);
                ttft_s[static_cast<size_t>(p)] =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
            } else {
                if (!eng.select_slot(0)) {
                    err = "select_slot(0) failed before first-token batch";
                    return false;
                }
                std::vector<int> routed;
                if (!ls_q4_route_batch_slots(wave_logical.data(), static_cast<int>(wave_logical.size()),
                                             eng.slots(), fault, routed, err)) {
                    return false;
                }
                std::vector<int32_t> wave_nxt(wave_indices.size(), -1);
                if (!ls_q4_forward_batch_rows(eng, routed.data(), wave_ids.data(),
                                              static_cast<int>(wave_indices.size()),
                                              logits_ptr, wave_nxt.data(), nullptr, err)) {
                    return false;
                }
                peak_mem = ls_q4_peak_gpu_mem(
                    peak_mem, ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes));
                const double elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                for (size_t i = 0; i < wave_indices.size(); ++i) {
                    const int p = wave_indices[i];
                    cur[static_cast<size_t>(p)] = wave_nxt[i];
                    out_tokens[static_cast<size_t>(p)].push_back(wave_nxt[i]);
                    ttft_s[static_cast<size_t>(p)] = elapsed;
                }
            }
        }
    } else {
        for (int p = 0; p < B; ++p) {
            logical_slots[static_cast<size_t>(p)] = p;
            const auto t_req0 = std::chrono::steady_clock::now();
            if (!ls_q4_slot_prefill(eng, p, prompts[static_cast<size_t>(p)].data(),
                                    static_cast<int>(prompts[static_cast<size_t>(p)].size()),
                                    nullptr, cur[static_cast<size_t>(p)], err)) {
                return false;
            }
            out_tokens[static_cast<size_t>(p)].push_back(cur[static_cast<size_t>(p)]);
            double req_ttft = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req0).count();
            if (req_ttft <= 0.0) req_ttft = 1e-6;
            ttft_s[static_cast<size_t>(p)] = req_ttft;
            peak_mem = ls_q4_peak_gpu_mem(
                peak_mem,
                ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes));
        }
    }

    if (fault == LsQ4SlotFault::CorruptNeighborPos && B >= 2) {
        // Advance slot 1 by one dummy token so its KV length diverges from slot 0's solo run.
        int dummy_next = -1;
        if (!eng.select_slot(1) || !ls_q4_engine_decode_plain(eng, &cur[1], 1, nullptr, dummy_next, err)) {
            return false;
        }
        cur[1] = dummy_next;
    }
    if (!eng.select_slot(0)) {
        err = "select_slot(0) failed after prefill";
        return false;
    }

    double pf_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

    std::vector<int> routed;
    double total_step_ms = 0.0;
    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int g = 1; g < gen; ++g) {
        const LsQ4SlotFault step_fault = (B >= 2) ? fault : LsQ4SlotFault::None;
        if (!ls_q4_route_batch_slots(logical_slots.data(), B, eng.slots(), step_fault, routed, err)) {
            return false;
        }
        if (B == 1 && fault == LsQ4SlotFault::None) {
            if (!eng.select_slot(0) || !ls_q4_engine_decode_plain(eng, &cur[0], 1, nullptr, nxt[0], err)) {
                return false;
            }
            total_step_ms += ls_q4_engine_step_ms(eng);
        } else {
            if (!ls_q4_forward_batch_rows(eng, routed.data(), cur.data(), B, logits_ptr, nxt.data(),
                                          &total_step_ms, err)) {
                return false;
            }
        }
        peak_mem = ls_q4_peak_gpu_mem(
            peak_mem, ls_q4_probe_gpu_mem(eng, mem_probe, baseline_used_bytes, model_resident_bytes));
        for (int p = 0; p < B; ++p) {
            cur[static_cast<size_t>(p)] = nxt[static_cast<size_t>(p)];
            out_tokens[static_cast<size_t>(p)].push_back(cur[static_cast<size_t>(p)]);
        }
    }
    double dec_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (dec_elapsed <= 0.0 && gen > 1) {
        // Coarse steady_clock ticks can produce 0 delta on fast CPU stub loops;
        // fall back to the measured GPU step time (ms -> s) when available.
        dec_elapsed = total_step_ms > 0.0 ? (total_step_ms / 1000.0) : 1e-6;
    }
    if (pf_elapsed < 1e-6) {
        pf_elapsed = 1e-6;
    }
    if (dec_elapsed < 1e-6 && gen > 1) {
        // Coarse steady_clock ticks can round to 0.000000 at 6 decimals on fast
        // CPU stub loops; fall back to GPU step time (ms -> s) or 1 us floor.
        dec_elapsed = total_step_ms >= 0.001 ? (total_step_ms / 1000.0) : 1e-6;
    }
    for (double & t : ttft_s) {
        if (t < 1e-6) t = pf_elapsed;
    }
    if (metrics) {
        metrics->prefill_s = pf_elapsed;
        metrics->decode_s = dec_elapsed;
        metrics->step_ms = total_step_ms;
        metrics->ttft_s = std::move(ttft_s);
        metrics->peak_gpu_mem = peak_mem;
    }
    return true;
}

// Prefill prompts into slots 0..B-1 and run `gen` greedy decode steps using
// Q4Engine::forward_batch (for B > 1) or single-slot decode (for B == 1).
template <class Eng>
inline bool ls_q4_batch_greedy_decode(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                      int gen, std::vector<std::vector<int32_t>> & out_tokens,
                                      double * prefill_s, double * decode_s, double * step_ms_out,
                                      std::string & err, LsQ4SlotFault fault = LsQ4SlotFault::None) {
    LsQ4SlotBatchMetrics m;
    if (!ls_q4_batch_greedy_decode_ex(eng, prompts, gen, out_tokens, &m, err, fault, false, 0, 0, nullptr)) {
        return false;
    }
    if (prefill_s) *prefill_s = m.prefill_s;
    if (decode_s) *decode_s = m.decode_s;
    if (step_ms_out) *step_ms_out = m.step_ms;
    return true;
}

// Run active concurrency levels (default 1, 2, 4, 8; clamped to eng.slots())
// with prompts of different lengths, comparing every slot's greedy token IDs
// against running that exact prompt alone at slots == 1 (slot 0 single-request
// forward path).
template <class Eng, class MemProbe>
inline int ls_q4_run_slots_parity_selftest_ex(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                              int gen, int kv_format, const LsQ4SelftestOpts & opts,
                                              MemProbe && mem_probe) {
    std::string err;
    const int max_s = eng.slots();
    std::vector<int> levels = opts.active_concurrencies.empty()
                                  ? std::vector<int>{1, 2, 4, 8}
                                  : opts.active_concurrencies;
    int max_c = 0;
    for (int c : levels) {
        if (c < 1) {
            fprintf(stderr, "slots-parity: invalid concurrency %d\n", c);
            return 2;
        }
        if (c > max_c) max_c = c;
    }
    const int eff_max = std::min(max_s, max_c);
    if (static_cast<int>(prompts.size()) < eff_max) {
        fprintf(stderr, "slots-parity: need at least %d prompts, got %zu\n", eff_max, prompts.size());
        return 2;
    }

    // 1. Reference greedy token IDs: every prompt run ALONE at single-slot path (slot 0).
    std::vector<std::vector<int32_t>> solo_tokens(prompts.size());
    double solo_c1_decode_s = 0.0;
    double solo_c1_step_ms = 0.0;
    int solo_c1_decode_steps = 0;
    for (size_t i = 0; i < prompts.size(); ++i) {
        if (!eng.select_slot(0)) {
            fprintf(stderr, "slots-parity: select_slot(0) failed\n");
            return 1;
        }
        eng.reset();
        int cur = -1;
        const auto t_pf0 = std::chrono::steady_clock::now();
        if (!ls_q4_engine_prefill(eng, prompts[i].data(), static_cast<int>(prompts[i].size()), nullptr, cur, err)) {
            fprintf(stderr, "slots-parity: solo prefill[%zu] failed: %s\n", i, err.c_str());
            return 1;
        }
        solo_tokens[i].push_back(cur);
        const auto t_dec0 = std::chrono::steady_clock::now();
        (void)t_pf0;
        for (int g = 1; g < gen; ++g) {
            int nxt = -1;
            if (!ls_q4_engine_decode_plain(eng, &cur, 1, nullptr, nxt, err)) {
                fprintf(stderr, "slots-parity: solo decode[%zu] step %d failed: %s\n", i, g, err.c_str());
                return 1;
            }
            solo_c1_step_ms += ls_q4_engine_step_ms(eng);
            ++solo_c1_decode_steps;
            cur = nxt;
            solo_tokens[i].push_back(cur);
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (i == 0) solo_c1_decode_s = dt;
        eng.reset();
    }
    const double solo_c1_wall_tps = solo_c1_decode_steps > 0 && solo_c1_decode_s > 0.0
                                        ? static_cast<double>(solo_c1_decode_steps) / solo_c1_decode_s
                                        : 0.0;
    const double solo_c1_gpu_tps = solo_c1_step_ms > 0.0
                                       ? static_cast<double>(solo_c1_decode_steps) * 1000.0 / solo_c1_step_ms
                                       : 0.0;
    (void)solo_c1_wall_tps;

    // 2. Runs for each concurrency level.
    //    When a cross-slot fault is injected, validate it on multi-slot batches (B >= 2)
    //    so a fault that leaves slot 0 untouched still proves the multi-slot parity check catches it.
    int total_same = 0;
    int total_all = 0;
    bool multi_slot_mismatch = false;
    std::ostringstream groups_os;
    groups_os.imbue(std::locale::classic());
    groups_os << "[" << std::fixed;
    bool first_json = true;

    for (size_t ci = 0; ci < levels.size(); ++ci) {
        const int want = levels[ci];
        const int B = std::min(want, max_s);
        if (opts.fault != LsQ4SlotFault::None && B < 2) continue;
        std::vector<std::vector<int32_t>> grp(prompts.begin(), prompts.begin() + B);
        std::vector<std::vector<int32_t>> bat;
        LsQ4SlotBatchMetrics m;
        if (!ls_q4_batch_greedy_decode_ex(eng, grp, gen, bat, &m, err, opts.fault,
                                          opts.lockstep_ttft, opts.baseline_used_bytes,
                                          opts.model_resident_bytes, mem_probe)) {
            fprintf(stderr, "slots-parity: slots=%d failed: %s\n", B, err.c_str());
            return 1;
        }
        int same = 0;
        int first_diff_prompt = -1;
        int first_diff_tok = -1;
        int first_diff_solo = -1;
        int first_diff_batch = -1;
        for (int p = 0; p < B; ++p) {
            ++total_all;
            if (bat[static_cast<size_t>(p)] == solo_tokens[static_cast<size_t>(p)]) {
                ++same;
                ++total_same;
            } else {
                if (first_diff_prompt < 0) {
                    first_diff_prompt = p;
                    const auto & s_vec = solo_tokens[static_cast<size_t>(p)];
                    const auto & b_vec = bat[static_cast<size_t>(p)];
                    size_t d = 0;
                    while (d < s_vec.size() && d < b_vec.size() && s_vec[d] == b_vec[d]) ++d;
                    first_diff_tok = static_cast<int>(d);
                    first_diff_solo = d < s_vec.size() ? s_vec[d] : -1;
                    first_diff_batch = d < b_vec.size() ? b_vec[d] : -1;
                }
                fprintf(stderr,
                        "slots-parity: MISMATCH slots=%d prompt=%d (len=%zu) first_diff=%d solo=%d batch=%d\n",
                        B, p, grp[static_cast<size_t>(p)].size(),
                        first_diff_tok, first_diff_solo, first_diff_batch);
            }
        }
        if (B >= 2 && same != B) multi_slot_mismatch = true;

        const int dec_steps = gen - 1;
        const double per_slot_wall_tps = dec_steps > 0 && m.decode_s > 0.0
                                             ? static_cast<double>(dec_steps) / m.decode_s
                                             : 0.0;
        const double solo_ref_tps = solo_c1_decode_steps > 0 && solo_c1_step_ms > 0.0
                                        ? static_cast<double>(solo_c1_decode_steps) * 1000.0 / solo_c1_step_ms
                                        : 0.0;
        const double agg_wall_tps = dec_steps > 0 && m.decode_s > 0.0
                                        ? static_cast<double>(B * dec_steps) / m.decode_s
                                        : 0.0;
        const double per_slot_gpu_tps = m.step_ms > 0.0 && dec_steps > 0
                                            ? static_cast<double>(dec_steps) * 1000.0 / m.step_ms
                                            : 0.0;
        const double agg_gpu_tps = per_slot_gpu_tps * static_cast<double>(B);

        double ttft_mean_s = 0.0;
        double ttft_p50_s = 0.0;
        double ttft_p95_s = 0.0;
        double ttft_max_s = 0.0;
        std::vector<double> sorted_ttft = m.ttft_s;
        if (!sorted_ttft.empty()) {
            std::sort(sorted_ttft.begin(), sorted_ttft.end());
            double sum_ttft = 0.0;
            for (double v : sorted_ttft) sum_ttft += v;
            ttft_mean_s = sum_ttft / static_cast<double>(sorted_ttft.size());
            const size_t p50_idx = (sorted_ttft.size() - 1) / 2;
            const size_t p95_idx = std::min(sorted_ttft.size() - 1,
                                            static_cast<size_t>(0.95 * static_cast<double>(sorted_ttft.size() - 1) + 0.5));
            ttft_p50_s = sorted_ttft[p50_idx];
            ttft_p95_s = sorted_ttft[p95_idx];
            ttft_max_s = sorted_ttft.back();
        }

        const double peak_state_mib = static_cast<double>(eng.state_bytes()) / 1048576.0;
        const double gpu_gib = m.peak_gpu_mem.valid ? ls_q4_bytes_to_gib(m.peak_gpu_mem.used_bytes) : 0.0;

        fprintf(stderr,
                "slots-parity: c=%d eo.slots=%d identical=%d/%d prefill_s=%.3f ttft_p50_ms=%.1f decode_s=%.3f "
                "solo_c1_tps=%.2f c1_wall_tps=%.2f c1_gpu_tps=%.2f agg_wall_tps=%.2f agg_gpu_tps=%.2f "
                "gpu_gib=%.3f state_mib=%.2f\n",
                want, max_s, same, B, m.prefill_s, ttft_p50_s * 1000.0, m.decode_s,
                solo_ref_tps, per_slot_wall_tps, per_slot_gpu_tps,
                agg_wall_tps, agg_gpu_tps, gpu_gib, peak_state_mib);

        if (!first_json) groups_os << ",";
        first_json = false;
        groups_os << std::setprecision(6)
                  << "{\"concurrency\":" << want
                  << ",\"slots\":" << B
                  << ",\"eo_slots\":" << max_s
                  << ",\"active_slots\":" << B
                  << ",\"identical\":" << same
                  << ",\"total\":" << B
                  << ",\"prefill_s\":" << m.prefill_s
                  << ",\"decode_s\":" << m.decode_s
                  << ",\"c1_wall_tps\":" << std::setprecision(2) << per_slot_wall_tps
                  << ",\"c1_gpu_tps\":" << per_slot_gpu_tps
                  << ",\"agg_wall_tps\":" << agg_wall_tps
                  << ",\"agg_gpu_tps\":" << agg_gpu_tps
                  << ",\"ttft_s\":{\"mean\":" << std::setprecision(6) << ttft_mean_s
                  << ",\"p50\":" << ttft_p50_s
                  << ",\"p95\":" << ttft_p95_s
                  << ",\"max\":" << ttft_max_s
                  << ",\"per_request\":[";
        for (size_t p = 0; p < m.ttft_s.size(); ++p) {
            if (p) groups_os << ",";
            groups_os << std::setprecision(6) << m.ttft_s[p];
        }
        groups_os << "]}"
                  << ",\"gpu_gib\":" << ls_q4_gpu_mem_json(m.peak_gpu_mem)
                  << ",\"state_mib\":" << std::setprecision(2) << peak_state_mib
                  << ",\"first_diff_prompt\":" << first_diff_prompt
                  << ",\"first_diff_tok\":" << first_diff_tok
                  << ",\"first_diff_solo\":" << first_diff_solo
                  << ",\"first_diff_batch\":" << first_diff_batch
                  << "}";
        groups_os << std::setprecision(6);

        for (int p = 0; p < B; ++p) {
            eng.select_slot(p);
            eng.reset();
        }
    }
    groups_os << "]";

    if (opts.report_json && opts.report_json[0]) {
        const std::string tmp_path = std::string(opts.report_json) + ".tmp";
        FILE * rf = std::fopen(tmp_path.c_str(), "w");
        if (rf) {
            std::fprintf(
                rf,
                "{\"slots_max\":%d,\"eo_slots\":%d,\"mode\":\"%s\",\"gen\":%d,\"kv_format\":\"%s\","
                "\"fault\":\"%s\",\"identical\":%d,\"total\":%d,\"pass\":%s,"
                "\"solo_c1_decode_s\":%.4f,\"solo_c1_wall_tps\":%.2f,\"solo_c1_gpu_tps\":%.2f,"
                "\"state_bytes\":%zu,\"groups\":%s}\n",
                max_s, max_s, opts.lockstep_ttft ? "concurrency-gate" : "slots-parity-sweep",
                gen, ls_q4_kv_format_name(kv_format), ls_q4_slot_fault_name(opts.fault),
                total_same, total_all, (total_same == total_all) ? "true" : "false",
                solo_c1_decode_s, solo_c1_wall_tps, solo_c1_gpu_tps,
                eng.state_bytes(), groups_os.str().c_str());
            std::fclose(rf);
            if (std::rename(tmp_path.c_str(), opts.report_json) != 0) {
                std::remove(tmp_path.c_str());
                fprintf(stderr, "slots-parity: failed to rename %s -> %s\n",
                        tmp_path.c_str(), opts.report_json);
                return 1;
            }
        } else {
            fprintf(stderr, "slots-parity: failed to open %s for write\n", tmp_path.c_str());
            return 1;
        }
    }

    fprintf(stderr, "slots-parity: SUMMARY identical=%d/%d fault=%s\n",
            total_same, total_all, ls_q4_slot_fault_name(opts.fault));
    if (opts.fault != LsQ4SlotFault::None) {
        return (total_same < total_all && multi_slot_mismatch) ? 3 : 0;
    }
    return (total_same == total_all && !multi_slot_mismatch) ? 0 : 3;
}

template <class Eng>
inline int ls_q4_run_slots_parity_selftest(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                           int gen, int kv_format,
                                           LsQ4SlotFault fault = LsQ4SlotFault::None,
                                           const char * report_json = nullptr) {
    LsQ4SelftestOpts opts;
    opts.fault = fault;
    opts.report_json = report_json;
    return ls_q4_run_slots_parity_selftest_ex(eng, prompts, gen, kv_format, opts, nullptr);
}
