// ls_strata_q4_loop.h: Host-independent LSP1 protocol loop, inline PieceTable,
// and IEEE-754 fp16 logits serialization for ls-worker-strata-q4.
//
// Factored out of ls_worker_strata_q4.cpp (mirroring ls_strata_worker.h) so the
// exact managed-decode + SEND_LOGITS record loop can be tested offline against
// splice-core without CUDA or the Strata Q4Lite SDK.
#pragma once

#include "lsp1.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#ifndef LS_STRATA_Q4_DIE
#define LS_STRATA_Q4_DIE(msg)                                      \
    do {                                                           \
        fprintf(stderr, "ls-worker-strata-q4: %s\n", (msg));       \
        exit(1);                                                   \
    } while (0)
#endif

// IEEE-754 fp32 -> fp16 (round-to-nearest-even); matches ls_worker_llamacpp.cpp
// and ls_strata_worker.h for ABI.md SEND_LOGITS [1,1,V] fp16 records.
static inline uint16_t ls_q4_f32_to_f16(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const uint32_t exp_raw = (b >> 23) & 0xffu;
    const uint32_t m = b & 0x7fffffu;
    if (exp_raw == 0xffu) {
        if (m != 0) return static_cast<uint16_t>(sign | 0x7e00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7c00u);              // Inf
    }
    const int e = static_cast<int>(exp_raw) - 112;
    if (e <= 0) {
        // Gradual underflow into the fp16 subnormal field: mant = sig / 2^shift
        // with round-to-nearest-even. e < -10 always rounds to zero.
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        const uint32_t sig = 0x800000u | m;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t keep = sig >> shift;
        if (rem > half || (rem == half && (keep & 1u) != 0u)) ++keep;
        return static_cast<uint16_t>(sign | keep);
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> Inf
    return static_cast<uint16_t>(
        sign | ((static_cast<uint32_t>(e) << 10) + ((m + 0xfffu + ((m >> 13) & 1u)) >> 13)));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static inline void ls_q4_f16_blocks(const float* src, uint16_t* dst, size_t n) {
    const auto one = _mm256_set1_epi32(1);
    for (size_t i = 0; i < n; i += 8) {
        __m256i bits;
        std::memcpy(&bits, src + i, sizeof(bits));
        const auto mag = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
        const auto sign = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x8000));
        const auto e = _mm256_srli_epi32(mag, 23);

        const auto odd = _mm256_and_si256(_mm256_srli_epi32(mag, 13), one);
        const auto rebased = _mm256_sub_epi32(mag, _mm256_set1_epi32(0x38000000));
        const auto rounded = _mm256_add_epi32(rebased, _mm256_add_epi32(_mm256_set1_epi32(0xfff), odd));
        const auto normal = _mm256_min_epu32(_mm256_srli_epi32(rounded, 13), _mm256_set1_epi32(0x7c00));

        const auto sig = _mm256_or_si256(_mm256_and_si256(mag, _mm256_set1_epi32(0x7fffff)),
                                        _mm256_set1_epi32(0x800000));
        // Raw exponents below 102 always round to signed zero (scalar e < -10).
        // At shift 25 even the largest 24-bit sig is below halfway; keep
        // shifts 14..24 unchanged for gradual underflow and ties to even.
        const auto shift = _mm256_min_epu32(_mm256_sub_epi32(_mm256_set1_epi32(126), e),
                                            _mm256_set1_epi32(25));
        const auto half = _mm256_sllv_epi32(one, _mm256_sub_epi32(shift, one));
        const auto low_odd = _mm256_and_si256(_mm256_srlv_epi32(sig, shift), one);
        const auto bias = _mm256_sub_epi32(_mm256_add_epi32(half, low_odd), one);
        const auto subnormal = _mm256_srlv_epi32(_mm256_add_epi32(sig, bias), shift);

        const auto is_normal = _mm256_cmpgt_epi32(e, _mm256_set1_epi32(112));
        const auto is_nan = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f800000));
        const auto finite_or_inf = _mm256_blendv_epi8(subnormal, normal, is_normal);
        const auto result = _mm256_or_si256(sign, _mm256_blendv_epi8(finite_or_inf, _mm256_set1_epi32(0x7e00), is_nan));
        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
        std::memcpy(dst + i, &packed, sizeof(packed));
    }
}
#endif

// Integer rounding keeps the wire bits independent of the floating-point environment.
static inline void ls_q4_f16_row(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 8 && __builtin_cpu_supports("avx2")) {
        i = n - n % 8;
        ls_q4_f16_blocks(src, dst, i);
    }
#endif
    for (; i < n; ++i) dst[i] = ls_q4_f32_to_f16(src[i]);
}

// ------------------------------------------------------------------ PieceTable
// Minimal, dependency-free HuggingFace ByteLevel-BPE tokenizer.json decoder
// for inline LSP1_HAS_PIECES streaming (zero HTTP detokenize round-trips during
// SSE or buffered decode).
struct PieceTable {
    std::vector<std::string> pieces;
    bool loaded = false;

    static void build_byte_decoder(int rev[512]) {
        for (int i = 0; i < 512; ++i) rev[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) rev[b] = b;
            else rev[256 + n++] = b;
        }
    }

    static std::string decode_byte_level(const std::string & s, const int rev[512]) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp = 0;
            unsigned char c0 = static_cast<unsigned char>(s[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
                cp = ((c0 & 0x07u) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                out.push_back(s[i++]);
                continue;
            }
            if (cp < 512 && rev[cp] >= 0) {
                out.push_back(static_cast<char>(rev[cp]));
            } else {
                if (cp < 0x80) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else if (cp < 0x10000) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
            }
        }
        return out;
    }

    static bool parse_json_string(const std::string & src, size_t & p, std::string & out) {
        if (p >= src.size() || src[p] != '"') return false;
        ++p;
        out.clear();
        auto hex4 = [&](uint32_t & val) -> bool {
            if (p + 4 > src.size()) return false;
            val = 0;
            for (int k = 0; k < 4; ++k) {
                char ch = src[p++];
                val <<= 4;
                if (ch >= '0' && ch <= '9') val |= static_cast<uint32_t>(ch - '0');
                else if (ch >= 'a' && ch <= 'f') val |= static_cast<uint32_t>(ch - 'a' + 10);
                else if (ch >= 'A' && ch <= 'F') val |= static_cast<uint32_t>(ch - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto append_utf8 = [&](uint32_t cp) {
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        };
        while (p < src.size()) {
            char c = src[p++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= src.size()) return false;
            char esc = src[p++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 2 <= src.size() && src[p] == '\\' && src[p + 1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                    append_utf8(cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    static void skip_ws(const std::string & s, size_t & p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }

    bool load_tokenizer_json(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (src.empty()) return false;

        int rev[512];
        build_byte_decoder(rev);

        const size_t vpos = src.find("\"vocab\"");
        if (vpos == std::string::npos) return false;
        size_t p = src.find('{', vpos + 7);
        if (p == std::string::npos) return false;
        ++p;
        pieces.clear();
        pieces.reserve(262144);
        std::string key;
        while (p < src.size()) {
            skip_ws(src, p);
            if (p >= src.size() || src[p] == '}') { ++p; break; }
            if (src[p] == ',') { ++p; continue; }
            if (!parse_json_string(src, p, key)) return false;
            skip_ws(src, p);
            if (p >= src.size() || src[p] != ':') return false;
            ++p;
            skip_ws(src, p);
            char * endp = nullptr;
            long id = std::strtol(src.c_str() + p, &endp, 10);
            if (endp == src.c_str() + p || id < 0) return false;
            p = static_cast<size_t>(endp - src.c_str());
            if (static_cast<size_t>(id) >= pieces.size()) pieces.resize(static_cast<size_t>(id) + 1);
            pieces[static_cast<size_t>(id)] = decode_byte_level(key, rev);
        }

        const size_t apos = src.find("\"added_tokens\"");
        if (apos != std::string::npos) {
            size_t q = src.find('[', apos + 14);
            if (q != std::string::npos) {
                ++q;
                while (q < src.size()) {
                    skip_ws(src, q);
                    if (q >= src.size() || src[q] == ']') break;
                    if (src[q] == ',') { ++q; continue; }
                    if (src[q] != '{') break;
                    ++q;
                    long aid = -1;
                    std::string content;
                    int depth = 1;
                    while (q < src.size() && depth > 0) {
                        skip_ws(src, q);
                        if (q >= src.size()) break;
                        if (src[q] == '}') { --depth; ++q; break; }
                        if (src[q] == ',') { ++q; continue; }
                        std::string fk;
                        if (!parse_json_string(src, q, fk)) break;
                        skip_ws(src, q);
                        if (q >= src.size() || src[q] != ':') break;
                        ++q;
                        skip_ws(src, q);
                        if (fk == "id") {
                            char * ep = nullptr;
                            aid = std::strtol(src.c_str() + q, &ep, 10);
                            q = static_cast<size_t>(ep - src.c_str());
                        } else if (fk == "content") {
                            parse_json_string(src, q, content);
                        } else if (src[q] == '"') {
                            std::string dummy;
                            parse_json_string(src, q, dummy);
                        } else {
                            while (q < src.size() && src[q] != ',' && src[q] != '}') ++q;
                        }
                    }
                    if (aid >= 0) {
                        if (static_cast<size_t>(aid) >= pieces.size()) pieces.resize(static_cast<size_t>(aid) + 1);
                        pieces[static_cast<size_t>(aid)] = content;
                    }
                }
            }
        }
        loaded = !pieces.empty();
        return loaded;
    }

    const std::string * get(uint32_t id) const {
        if (!loaded || id >= pieces.size()) return nullptr;
        return &pieces[id];
    }
};

static inline bool ls_q4_produce(lsp1_channel *out, const void *data, uint64_t bytes,
                                const uint32_t shape[3], uint32_t flags, bool end,
                                const std::atomic_bool *stop) {
    while (!(stop && *stop)) {
        if (lsp1_produce_timeout(out, data, bytes, shape, flags, end, 1.0)) return true;
        if (errno == E2BIG) LS_STRATA_Q4_DIE("output record exceeds channel capacity");
    }
    return false;
}

static inline bool ls_q4_produce_tokens(lsp1_channel * out, const uint32_t * ids, uint32_t n,
                                        uint32_t flags, bool end, const PieceTable & pt,
                                        const std::atomic_bool *stop) {
    constexpr uint32_t stride = 1 + LSP1_PIECE_BYTES / 4;
    constexpr uint32_t width = 1 + stride;
    uint32_t shape[3] = { 1, n, 1 };
    flags &= ~LSP1_END_OF_SESSION;
    if ((flags & LSP1_WANT_PIECES) && pt.loaded && n <= 16 &&
        static_cast<uint64_t>(n) * width * 4 <= lsp1_channel_capacity(out)) {
        uint32_t packet[16 * width];
        std::memcpy(packet, ids, n * 4);
        bool ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            const std::string * pc = pt.get(ids[i]);
            if (!pc || pc->size() > LSP1_PIECE_BYTES) { ok = false; break; }
            uint32_t * slot = packet + n + i * stride;
            char * data = reinterpret_cast<char *>(slot + 1);
            slot[0] = static_cast<uint32_t>(pc->size());
            std::memcpy(data, pc->data(), pc->size());
            if (pc->size() < LSP1_PIECE_BYTES)
                std::memset(data + pc->size(), 0, LSP1_PIECE_BYTES - pc->size());
        }
        if (ok) {
            shape[2] = width;
            return ls_q4_produce(out, packet, static_cast<uint64_t>(n) * width * 4, shape,
                                 flags | LSP1_HAS_PIECES, end, stop);
        }
    }
    return ls_q4_produce(out, ids, static_cast<uint64_t>(n) * 4, shape, flags, end, stop);
}

struct LsStrataQ4Stats {
    uint64_t total_reqs = 0;
    uint64_t total_rounds = 0;
    uint64_t total_offered = 0;
    uint64_t total_accepted = 0;
};

#include "ls_q4_prefix.h"
#include "ls_q4_rejection.h"

template <typename Eng>
static LsStrataQ4Stats ls_strata_q4_serve(Eng & eng, lsp1_channel * in, lsp1_channel * out,
                                          const PieceTable & pt, const std::vector<int32_t> & eog_ids,
                                          const std::atomic_bool * stop = nullptr) {
    auto is_eog = [&](int32_t tok) -> bool {
        return std::binary_search(eog_ids.begin(), eog_ids.end(), tok);
    };
    auto eog_at = [&](const uint32_t * toks, uint32_t n) -> uint32_t {
        for (uint32_t i = 0; i < n; ++i)
            if (is_eog(static_cast<int32_t>(toks[i])))
                return static_cast<uint32_t>(i + 1) << LSP1_EOG_SHIFT;
        return 0u;
    };

    std::vector<uint8_t> buf(lsp1_channel_capacity(in));
    std::vector<float> logits_f32;
    std::vector<uint16_t> logits_f16;
    bool in_request = false;
    bool in_sampled = false;
    LsQ4Prefix prefix;
    LsStrataQ4Stats st;
    std::string err;

    for (;;) {
        if (stop && *stop) return st;
        uint32_t shape[3] = {}, flags = 0;
        if (buf.size() < lsp1_channel_capacity(in)) buf.resize(lsp1_channel_capacity(in));
        // Poll in 1 s ticks instead of one long park: lsp1_wait swallows EINTR
        // inside its futex retry, so a bare signal can never wake the old
        // single 3600 s consume — SIGTERM hung until the next frame or the
        // full hour. Same idle bound as before: 3600 s of silence still dies.
        int rc;
        const double idle_deadline = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now().time_since_epoch()).count() + 3600.0;
        for (;;) {
            rc = lsp1_consume(in, buf.data(), buf.size(), shape, &flags, 1.0);
            if (rc > 0)
                break;
            if (stop && *stop)
                return st;
            if (rc < 0)
                LS_STRATA_Q4_DIE("consume error");
            if (std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()).count() >= idle_deadline)
                LS_STRATA_Q4_DIE("consume timeout");
        }
        if (stop && *stop) return st;
        const bool pending_end = (flags & LSP1_END_OF_SESSION) != 0;

        if (flags & LSP1_COMMIT) {
            const uint32_t n_trim = *reinterpret_cast<const uint32_t *>(buf.data());
            if ((flags & LSP1_RESET) || n_trim == UINT32_MAX) {
                if (flags & LSP1_RESET_OWNER) {
                    if (shape[0] != 1 || shape[1] != 11 || shape[2] != 0 || buf.size() < 44)
                        LS_STRATA_Q4_DIE("invalid owner reset");
                    std::array<uint8_t, 32> owner;
                    uint64_t epoch;
                    std::memcpy(owner.data(), buf.data() + 4, owner.size());
                    std::memcpy(&epoch, buf.data() + 36, sizeof(epoch));
                    prefix.set_owner(owner, epoch);
                } else {
                    prefix.clear_owner();
                }
                in_request = false;
                in_sampled = false;
            } else if (n_trim > 0) {
                // A mid-sequence KV rewind is a door-side rollback the
                // engine cannot honor (the managed round already committed
                // its KV). Silently dropping it leaves door text and worker
                // state permanently diverged, so refuse loudly.
                LS_STRATA_Q4_DIE("COMMIT trim unsupported: managed Q4 cannot rewind committed KV");
            }
            if (pending_end) break;
            continue;
        }

        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
            const uint32_t status = prefix.root(eng, flags);
            in_request = false;
            in_sampled = false;
            const uint32_t reply[2] = { status, static_cast<uint32_t>(eng.pos()) };
            const uint32_t rshape[3] = { 1, 2, 1 };
            if (!ls_q4_produce(out, reply, sizeof(reply), rshape, 0, pending_end, stop)) return st;
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_MANAGED) {
            if (flags & LSP1_SEND_LOGITS)
                LS_STRATA_Q4_DIE("LSP1_MANAGED does not support SEND_LOGITS");
            const bool sampled = (flags & LSP1_SAMPLE_MANAGED) != 0;
            const uint32_t words = sampled ? 9 : 2;
            if (!in_request || sampled != in_sampled || shape[0] != 1 || shape[1] != words ||
                shape[2] != 0 || buf.size() < words * 4)
                LS_STRATA_Q4_DIE("invalid managed round");
            const auto * request = reinterpret_cast<const uint32_t *>(buf.data());
            const int32_t anchor = static_cast<int32_t>(request[0]);
            const uint32_t K = request[1];
            uint32_t out_u32[16] = {};
            int out_i32[16] = {};
            int n_out = 0, n_off = 0, n_rows = 1;
            uint32_t draft_us = 0, verify_us = 0;
            if (sampled) {
                LsQ4Sampling params;
                std::memcpy(&params.temperature, request + 2, sizeof(double));
                std::memcpy(&params.top_p, request + 4, sizeof(double));
                std::memcpy(&params.seed, request + 6, sizeof(uint64_t));
                params.vocab = request[8];
                if (!eng.has_df2() || K > 7 || !ls_q4::valid(params) ||
                    params.vocab != logits_f16.size() || request[0] >= params.vocab)
                    LS_STRATA_Q4_DIE("invalid managed sampling parameters");
                if (!eng.step_sampled(anchor, static_cast<int>(K), params, out_i32, n_out, n_off, n_rows,
                                      draft_us, verify_us, err))
                    LS_STRATA_Q4_DIE(("sampled step failed: " + err).c_str());
            } else if (!eng.step_managed(anchor, static_cast<int>(K), out_i32, n_out, n_off, n_rows,
                                         draft_us, verify_us, err)) {
                LS_STRATA_Q4_DIE(("managed step failed: " + err).c_str());
            }
            const uint32_t emit = static_cast<uint32_t>(n_out);
            for (uint32_t i = 0; i < emit; ++i) out_u32[i] = static_cast<uint32_t>(out_i32[i]);
            const uint32_t offered = static_cast<uint32_t>(n_off);
            const uint32_t repaired_at = eng.round_repaired_at();
            const uint32_t accepted = emit - 1u - (repaired_at != 0);
            const uint32_t rows = static_cast<uint32_t>(n_rows);
            st.total_rounds += 1;
            st.total_offered += offered;
            st.total_accepted += accepted;
            const uint32_t reply_flags = (flags & LSP1_WANT_PIECES) | LSP1_MANAGED_DONE | eog_at(out_u32, emit);
            if (!ls_q4_produce_tokens(out, out_u32, emit, reply_flags, false, pt, stop)) return st;
            const uint32_t stats[LSP1_MANAGED_STATS + 1] = {
                offered, accepted, rows, draft_us, verify_us, 0u, repaired_at
            };
            const uint32_t words_out = LSP1_MANAGED_STATS + (repaired_at != 0);
            const uint32_t sshape[3] = { 1, words_out, 1 };
            if (!ls_q4_produce(out, stats, words_out * sizeof(uint32_t), sshape, 0, pending_end, stop)) return st;
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_VERIFY)
            LS_STRATA_Q4_DIE("LSP1_VERIFY unsupported: use LSP1_MANAGED");

        // Plain token record: prefill (start of request) or single-token plain/sampled decode step.
        const int S = static_cast<int>(shape[1] ? shape[1] : shape[0]);
        if (S <= 0) LS_STRATA_Q4_DIE("empty token record");
        const int32_t * ids = reinterpret_cast<const int32_t *>(buf.data());
        const bool want_logits = (flags & LSP1_SEND_LOGITS) != 0;
        const bool just_prefilled = !in_request;
        int next_tok = 0;

        if (just_prefilled) {
            st.total_reqs += 1;
            const auto start = std::chrono::steady_clock::now();
            int reused = 0;
            if (!prefix.prefill(eng, ids, S, want_logits ? &logits_f32 : nullptr, next_tok, reused, err))
                LS_STRATA_Q4_DIE(("prefill failed: " + err).c_str());
            if (eng.has_df2() && !want_logits) eng.start_greedy(next_tok);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            fprintf(stderr, "ls-worker-strata-q4: prefill pos=%d reused=%d ms=%.3f\n",
                    eng.pos(), reused, std::chrono::duration<double, std::milli>(elapsed).count());
            in_request = true;
            in_sampled = want_logits;
        } else {
            if (!eng.decode_plain(ids, S, want_logits ? &logits_f32 : nullptr, next_tok, err))
                LS_STRATA_Q4_DIE(("plain decode failed: " + err).c_str());
        }

        const uint32_t tok_u32 = static_cast<uint32_t>(next_tok);
        uint32_t reply_flags = (flags & ~(LSP1_END_OF_SESSION)) | eog_at(&tok_u32, 1);
        if (want_logits) {
            // Sampled steps (runSampledPipeline / sampleStep) ignore worker pieces and
            // expect a plain [1,1,1] u32 argmax record followed by [1,1,V] fp16 logits.
            reply_flags &= ~(LSP1_WANT_PIECES | LSP1_CAN_SAMPLE_MANAGED);
            if (just_prefilled && eng.has_df2()) reply_flags |= LSP1_CAN_SAMPLE_MANAGED;
        }
        if (!ls_q4_produce_tokens(out, &tok_u32, 1, reply_flags, want_logits ? false : pending_end, pt, stop)) return st;

        if (want_logits) {
            const size_t full_v = logits_f32.size();
            const size_t eng_v = static_cast<size_t>(std::max(0, eng.vocab()));
            if (full_v == 0 || (eng_v > 0 && full_v < eng_v))
                LS_STRATA_Q4_DIE("SEND_LOGITS returned empty or short logits");
            // When tokenizer.json is loaded, emit up to its unpadded vocabulary size so
            // shape[2] matches strata_tokenizer_srv GET /vocab (e.g. 248077 vs padded 248320)
            // and sampling can never draw an unmapped padding row.
            size_t n_emit = eng_v > 0 ? eng_v : full_v;
            if (pt.loaded && !pt.pieces.empty() && pt.pieces.size() < n_emit)
                n_emit = pt.pieces.size();
            logits_f16.resize(n_emit);
            ls_q4_f16_row(logits_f32.data(), logits_f16.data(), n_emit);
            const uint32_t lshape[3] = { 1, 1, static_cast<uint32_t>(n_emit) };
            if (!ls_q4_produce(out, logits_f16.data(), static_cast<uint64_t>(n_emit) * 2, lshape, 0, pending_end, stop)) return st;
        } else if (just_prefilled && eng.has_df2()) {
            // Overlap initial DFlash2 draft after sending the prefill token so GPU work
            // runs while splice-core processes the prefill reply and sends LSP1_MANAGED.
            eng.after_prefill_reply();
        }
        if (pending_end) break;
    }
    return st;
}
