// CPU-only comparison of the port's split-row layout with a dense recurrence.
#include "engine/src/q4lite/q4_gdn_qualia.cuh"
#include "engine/src/q4lite/q4_gdn_qualia.cuh"

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

namespace {
namespace gdn = strata::q4lite::qualia_gdn;
constexpr int width = 128, hk = 2, hv = 4, tokens = 79;

float sample(int coordinate, int salt) {
    return float((coordinate * 13 + salt * 7) % 23 - 11) / 256;
}

struct Inputs {
    std::vector<float> q, k, v;
    std::array<float, tokens * hv> alpha, beta;

    Inputs() : q(tokens * hk * width), k(q.size()), v(tokens * hv * width) {
        for (int i = 0; i < static_cast<int>(q.size()); ++i) {
            q[i] = sample(i, 1);
            k[i] = sample(i, 4);
        }
        for (int i = 0; i < static_cast<int>(v.size()); ++i) v[i] = sample(i, 7);
        for (int i = 0; i < tokens * hv; ++i) {
            alpha[i] = std::exp(-0.02f * float(1 + i % 7));
            beta[i] = float(1 + i % 3) / 4;
        }
    }
};

void dense(const Inputs &in, std::vector<float> &state, std::vector<float> &out) {
    for (int step = 0; step < tokens; ++step) {
        for (int head = 0; head < hv; ++head) {
            const int t = step * hv + head;
            const int qbase = (step * hk + head / 2) * width;
            for (int row = 0; row < width; ++row) {
                float sk = 0;
                for (int col = 0; col < width; ++col)
                    sk = std::fma(state[(col * hv + head) * width + row], in.k[qbase + col], sk);
                const float delta = in.beta[t] * (in.v[t * width + row] - in.alpha[t] * sk);
                float sq = 0;
                for (int col = 0; col < width; ++col) {
                    auto &s = state[(col * hv + head) * width + row];
                    s = std::fma(in.alpha[t], s, delta * in.k[qbase + col]);
                    sq = std::fma(s, in.q[qbase + col], sq);
                }
                out[t * width + row] = sq / std::sqrt(float(width));
            }
        }
    }
}

float tree(const std::array<float, 4> &parts) {
    return (parts[0] + parts[1]) + (parts[2] + parts[3]);
}

void split(const Inputs &in, int begin, int end, std::vector<float> &state, std::vector<float> &out) {
    for (int head = 0; head < hv; ++head) {
        for (int tc = begin; tc < end; tc += gdn::kChunk) {
            const int count = end - tc < gdn::kChunk ? end - tc : gdn::kChunk;
            std::array<float, gdn::kChunk * width> k{}, q{};
            for (int c = 0; c < count; ++c) {
                const int base = ((tc + c) * hk + head / 2) * width;
                for (int j = 0; j < width; ++j) {
                    k[c * width + gdn::staged_index(j)] = in.k[base + j];
                    q[c * width + gdn::staged_index(j)] = in.q[base + j];
                }
            }
            for (int c = 0; c < count; ++c) {
                const int t = (tc + c) * hv + head;
                for (int row = 0; row < width; ++row) {
                    std::array<float, 4> sk{}, sq{};
                    for (int part = 0; part < 4; ++part) {
                        for (int j = 0; j < gdn::kSlice; ++j) {
                            const auto s = gdn::state_index(part * gdn::kSlice + j, head, hv, row);
                            sk[part] = std::fma(state[s], k[c * width + 4 * j + part], sk[part]);
                        }
                    }
                    const float delta = in.beta[t] * (in.v[t * width + row] - in.alpha[t] * tree(sk));
                    for (int part = 0; part < 4; ++part) {
                        for (int j = 0; j < gdn::kSlice; ++j) {
                            auto &s = state[gdn::state_index(part * gdn::kSlice + j, head, hv, row)];
                            s = gdn::advance(s, in.alpha[t], delta, k[c * width + 4 * j + part]);
                            sq[part] = std::fma(s, q[c * width + 4 * j + part], sq[part]);
                        }
                    }
                    out[t * width + row] = tree(sq) / std::sqrt(float(width));
                }
            }
        }
    }
}

void near(const std::vector<float> &reference, const std::vector<float> &other) {
    for (std::size_t i = 0; i < reference.size(); ++i)
        assert(std::abs(reference[i] - other[i]) <= 2e-6f + 2e-5f * std::abs(reference[i]));
}
}  // namespace

int main() {
    const Inputs data;
    std::vector<float> initial(width * hv * width), reference_out(tokens * hv * width);
    for (int i = 0; i < static_cast<int>(initial.size()); ++i) initial[i] = sample(i, 9);
    auto dense_state = initial, split_state = initial, resumed_state = initial;
    auto split_out = reference_out, resumed_out = reference_out;
    dense(data, dense_state, reference_out);
    split(data, 0, tokens, split_state, split_out);
    // Split at a non-boundary so both calls have an incomplete staging chunk.
    split(data, 0, 67, resumed_state, resumed_out);
    split(data, 67, tokens, resumed_state, resumed_out);
    near(dense_state, split_state);
    near(reference_out, split_out);
    assert(split_state == resumed_state && split_out == resumed_out);
}
