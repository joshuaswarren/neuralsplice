#pragma once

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
