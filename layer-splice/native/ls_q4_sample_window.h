// Included after Strata SDK headers and ls_q4_rejection.h.
#pragma once

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#if LS_STRATA_Q4_ENGINE
struct LsQ4SampleScratch {
    std::vector<float> logits;
    std::vector<uint16_t> fp16;
    ls_q4::Distribution target;
};

template <class Eng>
bool ls_q4_sample_window(Eng &a, int anchor, int k, const LsQ4Sampling &params,
                         int *out, int &n, int &offered, int &rows,
                         uint32_t &draft_us, uint32_t &verify_us, std::string &err) {
    n = offered = rows = 0;
    draft_us = verify_us = 0;
    const int engine_vocab = a.eng.vocab();
    if (!ls_q4::valid(params) || params.vocab > static_cast<uint32_t>(engine_vocab) || !out || k < 0) {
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
        while (offered < count && static_cast<uint32_t>(win[offered + 1]) < params.vocab) ++offered;
        while (offered && !a.eng.window_ok(offered + 1)) --offered;
        draft_us = elapsed(d0, std::chrono::steady_clock::now());
    }
    rows = offered + 1;

    const auto v0 = std::chrono::steady_clock::now();
    auto &scratch = a.sampling;
    scratch.logits.resize(static_cast<size_t>(rows) * engine_vocab);
    if (offered) {
        if (!a.eng.spec_launch(win, rows, err, true) || !a.eng.spec_logits(scratch.logits.data(), rows, err))
            return false;
    } else if (!a.eng.forward(&anchor, 1, 1, &scratch.logits, err)) return false;

    std::mt19937_64 rng(params.seed);
    scratch.fp16.resize(params.vocab);
    n = ls_q4::sample_rows(win + 1, offered, out, rng, scratch.target, [&](int j) {
        const float *src = scratch.logits.data() + static_cast<size_t>(j) * engine_vocab;
        ls_q4_f16_row(src, scratch.fp16.data(), params.vocab);
        return ls_q4::distribution(scratch.fp16.data(), params, scratch.target);
    });
    if (!n) { err = "invalid sampled target logits"; return false; }
    if (offered) {
        if (!a.eng.spec_commit_keep(n, out[n - 1], err)) return false;
        a.eng.spec_finish(n);
    }
    if (!a.df2.ingest_taps(a.eng.taps_dev(), n, pos0, a.eng.stream(), err)) return false;
    verify_us = elapsed(v0, std::chrono::steady_clock::now());
    return true;
}
#endif
