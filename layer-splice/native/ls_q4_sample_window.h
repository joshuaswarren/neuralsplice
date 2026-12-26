// Included after Strata SDK headers and ls_q4_rejection.h.
#pragma once

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "ls_q4_repair.h"

#if LS_STRATA_Q4_ENGINE
struct LsQ4SampleScratch {
    std::vector<float> logits;
    std::vector<uint16_t> fp16;
    ls_q4::Distribution target;
};

template <class Eng>
bool ls_q4_sample_window(Eng &a, int anchor, int k, const LsQ4Sampling *params,
                         int *out, int &n, int &offered, int &rows,
                         uint32_t &draft_us, uint32_t &verify_us, uint32_t &repaired_at, std::string &err) {
    n = offered = rows = 0;
    draft_us = verify_us = repaired_at = 0;
    const int engine_vocab = a.eng.vocab();
    const uint32_t vocab = params ? params->vocab : a.verify_vocab;
    if ((params && !ls_q4::valid(*params)) || vocab == 0 || vocab > static_cast<uint32_t>(engine_vocab) ||
        !out || k < 0) {
        err = "invalid Q4 sampling parameters";
        return false;
    }
    const auto elapsed = [](auto t0, auto t1) {
        return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    };
    const int pos0 = a.eng.pos();
    const int room = std::min({k + 1, a.eng.opt.max_ctx - pos0, a.tree_n, 8, a.eng.opt.logits_rows});
    int win[8] = {anchor};
    if (room >= 2 && a.df2.ready()) {
        const auto d0 = std::chrono::steady_clock::now();
        const int count = std::min(a.df2.ndraft(), room - 1);
        if (!a.df2.draft_initial(anchor, pos0, a.eng.stream(), err)) return false;
        if (cudaMemcpyAsync(win + 1, a.df2.d_b1_tok(), count * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, a.eng.stream()) != cudaSuccess ||
            cudaStreamSynchronize(a.eng.stream()) != cudaSuccess) {
            err = "Q4 DFlash2 proposal copy failed";
            return false;
        }
        while (offered < count && static_cast<uint32_t>(win[offered + 1]) < vocab) ++offered;
        while (offered && !a.eng.window_ok(offered + 1)) --offered;
        draft_us = elapsed(d0, std::chrono::steady_clock::now());
    }
    const auto v0 = std::chrono::steady_clock::now();
    auto &scratch = a.sampling;
    if (params) scratch.fp16.resize(vocab);
    std::mt19937_64 rng(params ? params->seed : 0);
    ls_q4::RepairRound r;
    int start = pos0;
    bool speculative = false;
    const auto launch = [&](const int *inputs, int count) {
        start = a.eng.pos();
        speculative = count > 1;
        scratch.logits.resize(static_cast<size_t>(count) * engine_vocab);
        if (!speculative) return a.eng.forward(inputs, 1, 1, &scratch.logits, err);
        return a.eng.spec_launch(inputs, count, err, true) &&
               a.eng.spec_logits(scratch.logits.data(), count, err);
    };
    const auto pick = [&](int j, int &token) {
        const float *src = scratch.logits.data() + static_cast<size_t>(j) * engine_vocab;
        if (!params) {
            token = static_cast<int>(std::max_element(src, src + vocab) - src);
            return true;
        }
        std::transform(src, src + vocab, scratch.fp16.begin(), ls_q4_f32_to_f16);
        if (!ls_q4::distribution(scratch.fp16.data(), *params, scratch.target)) {
            err = "invalid sampled target logits";
            return false;
        }
        token = static_cast<int>(ls_q4::draw(scratch.target, rng));
        return true;
    };
    const auto keep = [&](int count, int next) {
        if (speculative) {
            if (!a.eng.spec_commit_keep(count, next, err)) return false;
            a.eng.spec_finish(count);
        }
        return a.df2.ingest_taps(a.eng.taps_dev(), count, start, a.eng.stream(), err);
    };
    const auto fits = [&](int count) { return a.eng.window_ok(count); };
    const auto stop = [&](int token) {
        return a.repair_mode != ls_q4::RepairMode::legacy &&
               std::find(a.stop_ids.begin(), a.stop_ids.end(), token) != a.stop_ids.end();
    };
    if (!ls_q4::verify_linear(win, offered + 1, out, a.repair_mode == ls_q4::RepairMode::single,
                              r, launch, pick, keep, fits, stop))
        return false;
    n = r.emitted;
    rows = r.rows;
    repaired_at = r.repaired_at;
    verify_us = elapsed(v0, std::chrono::steady_clock::now());
    return true;
}
#endif
