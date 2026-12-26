// Attention over cached rows that lie in system RAM, computed by the CPU where they are. The card reads RAM at 7 to 9 GB/s, the CPU at 30 or more, and the card can
// attend to its own rows meanwhile: attn_out (kernels_hybrid.hpp) adds up parts anyway, and this makes one more. A prototype: bench_cpu_attn.cpp measures it.
//
// Two rounds, as in kernels_team.hpp: the scores of all rows, then, with the largest known, the values of those rows that count. Needs AVX2 and AVX-VNNI.
// A row of tq4 holds 256 values in 64 low and 64 high bytes: bits 2i and 2i + 1 of byte b, low and high, are value b / 4 * 16 + i * 4 + b % 4. The queries are put into
// that order, not the rows. dpbusd wants unsigned bytes on one side, so each value has 128 added, and 128 times the query's sum is taken off again.
#pragma once
#include "cpu_experts.hpp"
#include <algorithm>
#include <cstring>

namespace b4a::cpu {
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
struct Rows { const uint8_t *k, *v; const uint16_t *ks, *vs; int n; };  // as KvHalf's second half: rows of all key heads side by side, scales in fp16

inline __m256 exp8(__m256 x) {  // good to about 2e-7, for -87 .. 0
    const __m256 z = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), 8); x = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.693359375f), x); x = _mm256_fnmadd_ps(z, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f); for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f}) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), _mm256_slli_epi32(_mm256_cvtps_epi32(z), 23)));
}
inline __m256 sums8(const __m256i* a) {  // the sum of each of 8 registers
    auto two = [](const __m256i* p) { return _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3])); }; const __m256i x = two(a), y = two(a + 4);
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_permute2x128_si256(x, y, 0x20), _mm256_permute2x128_si256(x, y, 0x31)));
}
constexpr int ORDER(bool tq, int at) { return tq ? at % 64 / 4 * 16 + at / 64 * 4 + at % 4 : at; }  // which value of a row is number `at` of the unpacked ones
// One row as 256 bytes, each the value + 128 (OFFSET) or the value. tq4: [bit pair][byte].
template <bool TQ, bool OFFSET> inline void unpack(const uint8_t* p, __m256i* o) {
    if constexpr (!TQ) { for (int i = 0; i < 8; i++) { o[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p) + i); if (OFFSET) o[i] = _mm256_xor_si256(o[i], _mm256_set1_epi8(char(0x80))); } }
    else { constexpr int z = OFFSET ? 128 : 0; const __m256i level = _mm256_broadcastsi128_si256(_mm_setr_epi8(char(6 + z), char(18 + z), char(31 + z), char(44 + z), char(58 + z), char(75 + z), char(97 + z), char(127 + z), char(-6 + z), char(-18 + z), char(-31 + z), char(-44 + z), char(-58 + z), char(-75 + z), char(-97 + z), char(-127 + z)));
        const __m256i three = _mm256_set1_epi8(3), twelve = _mm256_set1_epi8(12);
        for (int h = 0; h < 2; h++) { const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p) + h), hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64) + h);
            auto put = [&](int i, __m256i l, __m256i u) { o[i * 2 + h] = _mm256_shuffle_epi8(level, _mm256_or_si256(_mm256_and_si256(l, three), _mm256_and_si256(u, twelve))); };
            put(0, lo, _mm256_slli_epi16(hi, 2)); put(1, _mm256_srli_epi16(lo, 2), hi); put(2, _mm256_srli_epi16(lo, 4), _mm256_srli_epi16(hi, 2)); put(3, _mm256_srli_epi16(lo, 6), _mm256_srli_epi16(hi, 4)); } }
}

// The rows that counted at one pass, to be read alone at the next ones. The idea of using a choice for several tokens is StrideKV's (arXiv 2612.35527); no code is from there.
// stable: rows from here on were written by that pass or later, a draft's may have changed since, and all of them are always read.
struct Picks { std::vector<int> rows; int stable = -1; };

// KVH key heads, C queries for each (heads that share it, times the tokens of a draft), a multiple of 8. until[c]: the last row that query c may see.
template <int KVH, bool TQ> class Attention {
    static constexpr int G = TQ ? 2 : 4, KW = TQ ? 128 : 256, SPAN = 512, AT_ONCE = 16; int C; std::vector<float> score, best, part_sum, part_val; std::vector<int8_t> qi; std::vector<float> qf, qb; std::vector<int> list; std::vector<std::vector<int>> found;
    // unpacked register r belongs to scale: int8 r / 2; tq4: byte half r % 2, as 128 values are words 0 .. 7 of each bit pair
    static constexpr int scale_of(int r) { return TQ ? r % 2 : r / 2; }
public:
    double spent[2] = {}; std::atomic<int64_t> counted{0};
    explicit Attention(int queries) : C(queries), qi(size_t(KVH) * C * 256 + 32), qf(size_t(KVH) * C * G), qb(qf.size()) { if (C % 8 || C > 128) throw std::invalid_argument("queries must be a multiple of 8, at most 128"); }
    // q: [KVH][C][256] in the order of the cache's values, qs: [KVH][C][G]. out: top [KVH][C], sum of the weights exp(score - top) [KVH][C], and the weighted values [KVH][C][256], still rotated for tq4.
    // picks: with again, only its rows and the newer ones are read; without, it receives the rows below `stable` that count for any query.
    void run(Pool& pool, const Rows& R, const int8_t* q, const float* qs, const int* until, float* top, float* sum, float* val, Picks* picks = nullptr, bool again = false, int stable = 0) {
        const int* L = nullptr; int N = R.n; if (picks && again) { list = picks->rows; for (int p = std::max(0, picks->stable); p < R.n; p++) list.push_back(p); L = list.data(); N = int(list.size()); }
        const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; double t = now(); const int parts = (N + SPAN - 1) / SPAN; score.resize(size_t(parts) * SPAN * KVH * C + 8); best.resize(size_t(parts) * KVH * C);
        int8_t* Q = reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(qi.data()) + 31) & ~uintptr_t(31));  // [KVH][8 queries][register][query][32]
        for (int k = 0; k < KVH; k++) for (int c = 0; c < C; c++) { const int8_t* from = q + size_t(k * C + c) * 256; int s[4] = {}; for (int at = 0; at < 256; at++) { const int8_t x = from[ORDER(TQ, at)]; Q[(size_t(k) * C + c / 8 * 8) * 256 + (at / 32 * 8 + c % 8) * 32 + at % 32] = x; s[scale_of(at / 32)] += x; }
            for (int g = 0; g < G; g++) { qf[(k * C + c / 8 * 8) * G + g * 8 + c % 8] = qs[(k * C + c) * G + g]; qb[(k * C + c / 8 * 8) * G + g * 8 + c % 8] = float(s[g] * 128); } }
        pool.run(parts, [&](int part) { const int a = part * SPAN, b = std::min(N, a + SPAN); alignas(32) __m256 most[KVH * 16]; const __m256 none = _mm256_set1_ps(-std::numeric_limits<float>::max()); for (int i = 0; i < KVH * C / 8; i++) most[i] = none;
            for (int p = a; p < b; p++) for (int k = 0; k < KVH; k++) { const int here = L ? L[p] : p; const size_t row = size_t(here) * KVH + k; const uint8_t* at = R.k + row * KW;
                if (!L) { _mm_prefetch(reinterpret_cast<const char*>(at + 1024), _MM_HINT_T0); _mm_prefetch(reinterpret_cast<const char*>(at + 1088), _MM_HINT_T0); } else if (p + 6 < N) for (int z = 0; z < KW; z += 64) _mm_prefetch(reinterpret_cast<const char*>(R.k + (size_t(L[p + 6]) * KVH + k) * KW + z), _MM_HINT_T0);
                __m256i x[8]; unpack<TQ, true>(at, x); alignas(16) float ks[4]; _mm_store_ps(ks, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(R.ks + row * G))));
                for (int j = 0; j < C / 8; j++) { const size_t block = size_t(k) * C + j * 8; const __m256i* w = reinterpret_cast<const __m256i*>(Q + block * 256); __m256 s = _mm256_setzero_ps();
                    for (int g = 0; g < G; g++) { __m256i acc[8]; for (auto& y : acc) y = _mm256_setzero_si256();
                        for (int n = 0; n < 8 / G; n++) { const int r = TQ ? n * 2 + g : g * 2 + n; for (int c = 0; c < 8; c++) acc[c] = _mm256_dpbusd_avx_epi32(acc[c], x[r], w[r * 8 + c]); }
                        s = _mm256_fmadd_ps(_mm256_sub_ps(sums8(acc), _mm256_loadu_ps(&qb[block * G + g * 8])), _mm256_mul_ps(_mm256_loadu_ps(&qf[block * G + g * 8]), _mm256_set1_ps(ks[g])), s); }
                    s = _mm256_blendv_ps(s, none, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(here), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(until + j * 8)))));
                    most[k * (C / 8) + j] = _mm256_max_ps(most[k * (C / 8) + j], s); _mm256_storeu_ps(&score[(size_t(p) * KVH + k) * C + j * 8], s); } }
            for (int i = 0; i < KVH * C / 8; i++) _mm256_storeu_ps(&best[size_t(part) * KVH * C + i * 8], most[i]); });
        for (int i = 0; i < KVH * C; i++) { float m = -std::numeric_limits<float>::max(); for (int p = 0; p < parts; p++) m = std::max(m, best[size_t(p) * KVH * C + i]); top[i] = m < -1e38f ? 0.0f : m; }
        spent[0] += now() - t; t = now(); const int big = std::min(parts, pool.size() * 4); part_sum.assign(size_t(big) * KVH * C, 0.0f); part_val.assign(size_t(big) * KVH * C * 256, 0.0f); const bool pick = picks && !again; if (pick) { found.resize(std::max(found.size(), size_t(big))); for (auto& f : found) f.clear(); }
        pool.run(big, [&](int job) { const int a = int(int64_t(parts) * job / big) * SPAN, b = std::min(N, int(int64_t(parts) * (job + 1) / big) * SPAN); int64_t seen = 0; const __m256 low = _mm256_set1_ps(-20.7f);
            for (int k = 0; k < KVH; k++) { float *S = &part_sum[(size_t(job) * KVH + k) * C], *V = &part_val[(size_t(job) * KVH + k) * C * 256]; alignas(32) float v[AT_ONCE][256], w[AT_ONCE][128]; int have = 0;  // rows that count, unpacked, and their weights
                auto add = [&] { for (int c = 0; c < C; c++) { unsigned live = 0; for (int r = 0; r < have; r++) live |= unsigned(w[r][c] > 0) << r; if (!live) continue; float* o = V + size_t(c) * 256;
                        for (int i = 0; i < 256; i += 64) { __m256 y[8]; for (int z = 0; z < 8; z++) y[z] = _mm256_loadu_ps(o + i + z * 8);
                            for (unsigned m = live; m; m &= m - 1) { const int r = std::countr_zero(m); const __m256 f = _mm256_set1_ps(w[r][c]); for (int z = 0; z < 8; z++) y[z] = _mm256_fmadd_ps(f, _mm256_load_ps(v[r] + i + z * 8), y[z]); }
                            for (int z = 0; z < 8; z++) _mm256_storeu_ps(o + i + z * 8, y[z]); } } have = 0; };
                for (int p = a; p < b; p++) { const int here = L ? L[p] : p; const size_t row = size_t(here) * KVH + k; const float* s = &score[(size_t(p) * KVH + k) * C]; int any = 0;
                    for (int j = 0; j < C; j += 8) any |= _mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(_mm256_loadu_ps(s + j), _mm256_loadu_ps(top + k * C + j)), low, _CMP_GE_OQ)); if (!any) continue; seen++; if (pick && here < stable) found[job].push_back(here);
                    for (int j = 0; j < C; j += 8) { const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(s + j), _mm256_loadu_ps(top + k * C + j)), e = _mm256_and_ps(exp8(_mm256_max_ps(x, _mm256_set1_ps(-24.0f))), _mm256_cmp_ps(x, low, _CMP_GE_OQ)); _mm256_store_ps(w[have] + j, e); _mm256_storeu_ps(S + j, _mm256_add_ps(_mm256_loadu_ps(S + j), e)); }
                    __m256i u[8]; unpack<TQ, false>(R.v + row * KW, u); alignas(16) float vs[4]; _mm_store_ps(vs, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(R.vs + row * G))));
                    for (int r = 0; r < 8; r++) { const __m256 f = _mm256_set1_ps(vs[scale_of(r)]); const __m128i half_[2] = {_mm256_castsi256_si128(u[r]), _mm256_extracti128_si256(u[r], 1)}; for (int i = 0; i < 4; i++) { const __m128i h = half_[i / 2]; _mm256_store_ps(v[have] + r * 32 + i * 8, _mm256_mul_ps(f, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i % 2 ? _mm_srli_si128(h, 8) : h)))); } }
                    if (++have == AT_ONCE) add(); }
                if (have) add(); }
            if (pick) { auto& f = found[job]; std::sort(f.begin(), f.end()); f.erase(std::unique(f.begin(), f.end()), f.end()); } counted += seen; });
        if (pick) { picks->rows.clear(); picks->stable = stable; for (int j = 0; j < big; j++) picks->rows.insert(picks->rows.end(), found[j].begin(), found[j].end()); }
        for (int i = 0; i < KVH * C; i++) { alignas(32) float o[256] = {}; float s = 0; for (int job = 0; job < big; job++) { s += part_sum[size_t(job) * KVH * C + i]; const float* from = &part_val[(size_t(job) * KVH * C + i) * 256]; for (int at = 0; at < 256; at++) o[at] += from[at]; } sum[i] = s; for (int at = 0; at < 256; at++) val[size_t(i) * 256 + ORDER(TQ, at)] = o[at]; }
        spent[1] += now() - t;
    }
};
#pragma clang attribute pop
} // namespace b4a::cpu
