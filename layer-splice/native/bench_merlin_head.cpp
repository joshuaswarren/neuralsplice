// Matched cross-commit ABBA benchmark harness for merlin_head.h.
// Build identically against origin/main's merlin_head.h and HEAD's merlin_head.h:
//   g++ -O2 -Wall -Wextra -Werror -std=c++17 -I <inc> bench_merlin_head.cpp -o bench_merlin
// Prints per-case wall ns, thread-CPU ns, Stage-2 fdot evals, and a 64-bit
// FNV-1a digest over all exact argmax token IDs for bit-exact parity checking.
#include "merlin_head.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <vector>

static uint64_t fnv_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

static uint64_t thread_cpu_ns() {
    struct timespec ts {};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static std::vector<float> rand_orthonormal(int32_t d, int32_t r, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<double>> q(r, std::vector<double>(d));
    for (int32_t j = 0; j < r; j++) {
        for (int32_t i = 0; i < d; i++) q[j][i] = nd(rng);
        for (int32_t k = 0; k < j; k++) {
            double s = 0.0;
            for (int32_t i = 0; i < d; i++) s += q[j][i] * q[k][i];
            for (int32_t i = 0; i < d; i++) q[j][i] -= s * q[k][i];
        }
        double n = 0.0;
        for (int32_t i = 0; i < d; i++) n += q[j][i] * q[j][i];
        n = std::sqrt(n);
        for (int32_t i = 0; i < d; i++) q[j][i] /= n;
    }
    std::vector<float> Q((size_t) r * d);
    for (int32_t j = 0; j < r; j++)
        for (int32_t i = 0; i < d; i++) Q[(size_t) j * d + i] = (float) q[j][i];
    return Q;
}

struct ArgmaxCase {
    const char * name;
    uint32_t V;
    int32_t d;
    int32_t r;
    float res_scale;
    float h_perp_scale;
    int n_queries;
    int reps;
    uint32_t seed;
};

static void run_argmax_case(const ArgmaxCase & c, int scale_reps) {
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);

    auto Q = rand_orthonormal(c.d, c.r, rng);

    // Construct a consistent MerlinHead directly from (proj, res_norm) plus a
    // compact orthogonal residual direction per row so exact fdot() matches
    // <proj_v, h*Q> + <r_v, h_perp> with ||r_v|| = res_norm[v] without
    // allocating a 500 MB dense W matrix for V=248320.
    MerlinHead ix;
    ix.d = c.d;
    ix.r = c.r;
    ix.V = c.V;
    ix.q = Q;
    ix.proj.resize((size_t) c.V * c.r);
    ix.res_norm.resize(c.V);
    ix.ub.resize(c.V);
    ix.rows.resize(c.V);
    ix.start.assign(4097, 0);

    std::vector<float> res_sign(c.V);
    for (uint32_t v = 0; v < c.V; v++) {
        for (int32_t j = 0; j < c.r; j++) ix.proj[(size_t) v * c.r + j] = nd(rng);
        ix.res_norm[v] = (double) (c.res_scale * ud(rng));
        res_sign[v] = (v & 1u) ? 0.5f : -0.5f;
    }

    // Build orthonormal residual unit vector u_perp orthogonal to col(Q).
    std::vector<double> u_perp(c.d);
    for (int32_t i = 0; i < c.d; i++) u_perp[i] = nd(rng);
    for (int32_t j = 0; j < c.r; j++) {
        double s = 0.0;
        for (int32_t i = 0; i < c.d; i++) s += u_perp[i] * (double) Q[(size_t) j * c.d + i];
        for (int32_t i = 0; i < c.d; i++) u_perp[i] -= s * (double) Q[(size_t) j * c.d + i];
    }
    double un = 0.0;
    for (int32_t i = 0; i < c.d; i++) un += u_perp[i] * u_perp[i];
    un = std::sqrt(un);
    for (int32_t i = 0; i < c.d; i++) u_perp[i] /= un;

    // Build n_queries hidden states and their exact projections for fdot.
    std::vector<std::vector<float>> hs(c.n_queries, std::vector<float>(c.d, 0.f));
    std::vector<std::vector<double>> hqs(c.n_queries, std::vector<double>(c.r, 0.0));
    std::vector<double> h_u_dots(c.n_queries, 0.0);
    for (int q = 0; q < c.n_queries; q++) {
        for (int32_t j = 0; j < c.r; j++) {
            const float a = nd(rng);
            for (int32_t i = 0; i < c.d; i++) hs[q][i] += a * Q[(size_t) j * c.d + i];
        }
        const float perp_amp = c.h_perp_scale * (0.8f + 0.4f * (float) (q % 3));
        for (int32_t i = 0; i < c.d; i++) hs[q][i] += (float) (perp_amp * u_perp[i]);
        for (int32_t j = 0; j < c.r; j++) {
            double s = 0.0;
            for (int32_t i = 0; i < c.d; i++) s += (double) hs[q][i] * (double) Q[(size_t) j * c.d + i];
            hqs[q][j] = s;
        }
        double hu = 0.0;
        for (int32_t i = 0; i < c.d; i++) hu += (double) hs[q][i] * u_perp[i];
        h_u_dots[q] = hu;
    }

    auto run_once = [&](uint64_t & digest, double & total_evals) {
        for (int q = 0; q < c.n_queries; q++) {
            const double * hq = hqs[q].data();
            const double hu = h_u_dots[q];
            auto fdot = [&](uint32_t v, const float *) -> double {
                const float * p = ix.proj.data() + (size_t) v * c.r;
                double s = 0.0;
                for (int32_t j = 0; j < c.r; j++) s += (double) p[j] * hq[j];
                return s + (double) res_sign[v] * ix.res_norm[v] * hu;
            };
            double ev = 0.0;
            const int32_t ans = merlin_argmax(ix, hs[q].data(), fdot, nullptr, &ev);
            digest = fnv_mix(digest, (uint64_t) (uint32_t) ans);
            total_evals += ev;
        }
    };

    // Warmup
    uint64_t warm_digest = 14695981039346656037ull;
    double warm_evals = 0.0;
    run_once(warm_digest, warm_evals);

    const int reps = std::max(1, c.reps * scale_reps);
    uint64_t digest = 14695981039346656037ull;
    double total_evals = 0.0;
    const uint64_t c0 = thread_cpu_ns();
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; rep++) run_once(digest, total_evals);
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t c1 = thread_cpu_ns();

    const double queries = (double) reps * (double) c.n_queries;
    const double wall_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / queries;
    const double cpu_ns = (double) (c1 - c0) / queries;
    std::printf("%-26s wall_ns=%11.1f cpu_ns=%11.1f evals=%7.1f digest=%016llx\n",
                c.name, wall_ns, cpu_ns, total_evals / queries,
                (unsigned long long) digest);
    std::fflush(stdout);
}

static void run_index_build_case(int scale_reps) {
    const uint32_t V = 16384;
    const int32_t d = 512, r = 32;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto Q = rand_orthonormal(d, r, rng);
    std::vector<float> W((size_t) V * d);
    for (auto & x : W) x = nd(rng);
    std::vector<float> h(d);
    for (auto & x : h) x = nd(rng);

    // Warmup
    auto warm = merlin_index_build(W.data(), V, d, r, Q.data());
    (void) warm.proj[0];

    const int reps = std::max(1, 2 * scale_reps);
    uint64_t digest = 14695981039346656037ull;
    const uint64_t c0 = thread_cpu_ns();
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; rep++) {
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        auto fdot = [&](uint32_t v, const float * hh) -> double {
            const float * w = W.data() + (size_t) v * d;
            double s = 0.0;
            for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) hh[i];
            return s;
        };
        const int32_t ans = merlin_argmax(ix, h.data(), fdot);
        digest = fnv_mix(digest, (uint64_t) (uint32_t) ans);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t c1 = thread_cpu_ns();

    const double wall_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
    const double cpu_ns = (double) (c1 - c0) / reps;
    std::printf("%-26s wall_ns=%11.1f cpu_ns=%11.1f evals=%7.1f digest=%016llx\n",
                "index_build_v16384_d512_r32", wall_ns, cpu_ns, 0.0,
                (unsigned long long) digest);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    const int scale_reps = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 1;
    const ArgmaxCase cases[] = {
        {"argmax_v128256_r16",       128256, 512, 16, 0.05f, 0.15f, 6, 3, 101},
        {"argmax_v151936_r32",       151936, 512, 32, 0.05f, 0.15f, 6, 3, 202},
        {"argmax_v248320_r32",       248320, 512, 32, 0.05f, 0.15f, 6, 3, 303},
        {"argmax_v248320_r64",       248320, 512, 64, 0.05f, 0.15f, 4, 2, 404},
        {"argmax_v248323_r29_tail",  248323, 512, 29, 0.05f, 0.15f, 4, 2, 505},
        {"argmax_v65536_r32_noisy",   65536, 512, 32, 1.20f, 1.50f, 6, 3, 606},
        {"argmax_v16384_r16_iso",     16384, 512, 16, 4.50f, 4.00f, 4, 2, 707},
    };
    for (const auto & c : cases) run_argmax_case(c, scale_reps);
    run_index_build_case(scale_reps);
    return 0;
}
