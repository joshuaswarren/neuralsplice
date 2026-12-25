#pragma once
#include <cstring>

// Rows one VERIFY pass may decode before any startup calibration raises it. 0 = the whole record.
// A batched pass can round differently from the one-row passes of plain greedy decode, so a GPU starts
// at 1 and only a check that finds no differing logit may raise it. That covers Metal, which has no
// such check yet. CPU repack switches GEMV to GEMM at 4 rows. Vulkan keeps its unchecked 0.
inline int ls_start_verify_limit(bool cpu_only, bool cuda, bool vulkan) {
    if (cpu_only) return 3;
    return vulkan && !cuda ? 0 : 1;
}

// Remainders and short drafts use smaller physical submits. A successful
// full-width ring rollback does not establish that those submits can rewind.
template<class Probe>
inline int ls_check_q4_rollback_widths(int max_width, bool kv_blocks, Probe probe) {
    if (max_width < 2 || max_width > 256) return -1;
    for (int width = 2; width <= max_width; ++width) {
        const int prefix = kv_blocks ? 256 - width : 255;
        if (const int failures = probe(width, prefix)) return failures;
    }
    return 0;
}

// Hybrid trunks whose recurrent layers llama.cpp can roll back without a replay pass (rs_replay): it keeps one
// committed state plus the last batch's inputs, and the next batch first re-runs the inputs a trim kept.
//   qwen4: Qwen4-exp, on patched CUDA or Vulkan.
//   gdn:   Qwen3.5 / 3.8 gated delta-net trunks. Patched CUDA with F16 KV only: there each batched attention row is
//          the launch a one-row decode makes. Elsewhere the kernel depends on the row count and the KV depth.
// This only says who may try. Startup calibration decides, and a mismatch keeps one row per pass.
enum class LsRing { none, qwen4, gdn };
inline LsRing ls_ring_kind(const char * arch, bool cuda_split, bool vulkan_split, bool kv_f16) {
    if (!strcmp(arch, "qwen4exp")) return cuda_split || vulkan_split ? LsRing::qwen4 : LsRing::none;
    if (!strcmp(arch, "qwen35") || !strcmp(arch, "qwen35moe"))
        return cuda_split && kv_f16 ? LsRing::gdn : LsRing::none;
    return LsRing::none;
}
