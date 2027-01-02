// Per-slot KV/recurrent state and batched decode driver for ls-worker-strata-q4
// when eo.slots > 1. Keeps the eo.slots == 1 path completely unchanged.
#pragma once

#include "ls_q4_kv.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

// Prefill prompts into slots 0..B-1 and run `gen` greedy decode steps using
// Q4Engine::forward_batch (for B > 1) or single-slot decode (for B == 1).
template <class Eng>
inline bool ls_q4_batch_greedy_decode(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                      int gen, std::vector<std::vector<int32_t>> & out_tokens,
                                      double * prefill_s, double * decode_s, double * step_ms_out,
                                      std::string & err, LsQ4SlotFault fault = LsQ4SlotFault::None) {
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
    std::vector<int32_t> cur(static_cast<size_t>(B), -1);
    std::vector<int32_t> nxt(static_cast<size_t>(B), -1);
    std::vector<float> logits_buf;
    std::vector<float> * logits_ptr = (fault == LsQ4SlotFault::None || B < 2) ? nullptr : &logits_buf;

    const auto t_pf0 = std::chrono::steady_clock::now();
    for (int p = 0; p < B; ++p) {
        logical_slots[static_cast<size_t>(p)] = p;
        if (!ls_q4_slot_prefill(eng, p, prompts[static_cast<size_t>(p)].data(),
                                static_cast<int>(prompts[static_cast<size_t>(p)].size()),
                                nullptr, cur[static_cast<size_t>(p)], err)) {
            return false;
        }
        out_tokens[static_cast<size_t>(p)].push_back(cur[static_cast<size_t>(p)]);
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
    if (prefill_s) {
        *prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    }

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
            if (!eng.forward_batch(routed.data(), cur.data(), B, logits_ptr, err, nxt.data())) {
                return false;
            }
            total_step_ms += ls_q4_engine_step_ms(eng);
        }
        for (int p = 0; p < B; ++p) {
            cur[static_cast<size_t>(p)] = nxt[static_cast<size_t>(p)];
            out_tokens[static_cast<size_t>(p)].push_back(cur[static_cast<size_t>(p)]);
        }
    }
    const double dec_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (decode_s) *decode_s = dec_elapsed;
    if (step_ms_out) *step_ms_out = total_step_ms;
    return true;
}

// Run 1, 2, 4, and 8 slots (clamped to eng.slots()) with prompts of different
// lengths, comparing every slot's greedy token IDs against running that exact
// prompt alone at slots == 1 (slot 0 single-request forward path).
template <class Eng>
inline int ls_q4_run_slots_parity_selftest(Eng & eng, const std::vector<std::vector<int32_t>> & prompts,
                                           int gen, int kv_format,
                                           LsQ4SlotFault fault = LsQ4SlotFault::None,
                                           const char * report_json = nullptr) {
    std::string err;
    const int max_s = eng.slots();
    const int test_counts[4] = {1, 2, 4, 8};
    if (static_cast<int>(prompts.size()) < std::min(max_s, 8)) {
        fprintf(stderr, "slots-parity: need at least %d prompts, got %zu\n",
                std::min(max_s, 8), prompts.size());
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
        if (!ls_q4_engine_prefill(eng, prompts[i].data(), static_cast<int>(prompts[i].size()), nullptr, cur, err)) {
            fprintf(stderr, "slots-parity: solo prefill[%zu] failed: %s\n", i, err.c_str());
            return 1;
        }
        solo_tokens[i].push_back(cur);
        const auto t0 = std::chrono::steady_clock::now();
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
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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

    // 2. Batched runs for 1, 2, 4, 8 slots.
    //    When a cross-slot fault is injected, validate it on multi-slot batches (B >= 2)
    //    so a fault that leaves slot 0 untouched still proves the multi-slot parity check catches it.
    int total_same = 0;
    int total_all = 0;
    bool multi_slot_mismatch = false;
    std::string json_groups = "[";
    bool first_json = true;

    for (int ci = 0; ci < 4; ++ci) {
        const int want = test_counts[ci];
        const int B = std::min(want, max_s);
        if (fault != LsQ4SlotFault::None && B < 2) continue;
        std::vector<std::vector<int32_t>> grp(prompts.begin(), prompts.begin() + B);
        std::vector<std::vector<int32_t>> bat;
        double pf_s = 0.0, dec_s = 0.0, step_ms = 0.0;
        if (!ls_q4_batch_greedy_decode(eng, grp, gen, bat, &pf_s, &dec_s, &step_ms, err, fault)) {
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
        const double per_slot_wall_tps = dec_steps > 0 && dec_s > 0.0
                                             ? static_cast<double>(dec_steps) / dec_s
                                             : 0.0;
        const double solo_ref_tps = solo_c1_decode_steps > 0 && solo_c1_step_ms > 0.0
                                        ? static_cast<double>(solo_c1_decode_steps) * 1000.0 / solo_c1_step_ms
                                        : 0.0;
        const double agg_wall_tps = dec_steps > 0 && dec_s > 0.0
                                        ? static_cast<double>(B * dec_steps) / dec_s
                                        : 0.0;
        const double per_slot_gpu_tps = step_ms > 0.0 && dec_steps > 0
                                            ? static_cast<double>(dec_steps) * 1000.0 / step_ms
                                            : 0.0;
        const double agg_gpu_tps = per_slot_gpu_tps * static_cast<double>(B);

        fprintf(stderr,
                "slots-parity: slots=%d identical=%d/%d prefill_s=%.3f decode_s=%.3f "
                "solo_c1_tps=%.2f c1_wall_tps=%.2f c1_gpu_tps=%.2f agg_wall_tps=%.2f agg_gpu_tps=%.2f state_mib=%.2f\n",
                B, same, B, pf_s, dec_s, solo_ref_tps, per_slot_wall_tps, per_slot_gpu_tps,
                agg_wall_tps, agg_gpu_tps, static_cast<double>(eng.state_bytes()) / 1048576.0);

        if (!first_json) json_groups += ",";
        first_json = false;
        char gbuf[512];
        std::snprintf(gbuf, sizeof(gbuf),
                      "{\"slots\":%d,\"identical\":%d,\"total\":%d,\"prefill_s\":%.4f,"
                      "\"decode_s\":%.4f,\"c1_wall_tps\":%.2f,\"c1_gpu_tps\":%.2f,"
                      "\"agg_wall_tps\":%.2f,\"agg_gpu_tps\":%.2f,"
                      "\"first_diff_prompt\":%d,\"first_diff_tok\":%d,"
                      "\"first_diff_solo\":%d,\"first_diff_batch\":%d}",
                      B, same, B, pf_s, dec_s, per_slot_wall_tps, per_slot_gpu_tps,
                      agg_wall_tps, agg_gpu_tps, first_diff_prompt, first_diff_tok,
                      first_diff_solo, first_diff_batch);
        json_groups += gbuf;

        for (int p = 0; p < B; ++p) {
            eng.select_slot(p);
            eng.reset();
        }
    }
    json_groups += "]";

    if (report_json && report_json[0]) {
        FILE * rf = std::fopen(report_json, "w");
        if (rf) {
            std::fprintf(
                rf,
                "{\"slots_max\":%d,\"gen\":%d,\"kv_format\":\"%s\",\"fault\":\"%s\","
                "\"identical\":%d,\"total\":%d,\"pass\":%s,"
                "\"solo_c1_decode_s\":%.4f,\"solo_c1_wall_tps\":%.2f,\"solo_c1_gpu_tps\":%.2f,"
                "\"state_bytes\":%zu,\"groups\":%s}\n",
                max_s, gen, ls_q4_kv_format_name(kv_format), ls_q4_slot_fault_name(fault),
                total_same, total_all, (total_same == total_all) ? "true" : "false",
                solo_c1_decode_s, solo_c1_wall_tps, solo_c1_gpu_tps,
                eng.state_bytes(), json_groups.c_str());
            std::fclose(rf);
        }
    }

    fprintf(stderr, "slots-parity: SUMMARY identical=%d/%d fault=%s\n",
            total_same, total_all, ls_q4_slot_fault_name(fault));
    if (fault != LsQ4SlotFault::None) {
        return (total_same < total_all && multi_slot_mismatch) ? 3 : 0;
    }
    return (total_same == total_all && !multi_slot_mismatch) ? 0 : 3;
}
