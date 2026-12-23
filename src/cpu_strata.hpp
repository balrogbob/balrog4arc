// Computes experts of .strata files on the CPU, from RAM and in the file's own layout: 256 weights are a fp16 scale, 4 bytes that scale 64 weights each, and the
// weights' bits. q: 3 to 6 bits, meaning q - (2^bits - 1) / 2, or int8. The inputs are int8 with a scale for every 64.
#pragma once
#include "cpu_experts.hpp"
#include "mixed_format.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>
namespace b4a::cpu {
#define B4A_S1 __attribute__((target("avx2,fma,f16c"), always_inline)) static inline
#define B4A_S2 __attribute__((target("avx2,fma,f16c")))
#define B4A_S3 __attribute__((target("avx2,fma,f16c,avxvnni")))
struct SAct { const int8_t* q; const float* d; const int* s; };  // 64 values each: scale, sum of q
constexpr int s_bytes(int bits) { return bits == 8 ? 262 : 6 + bits * 32; }

B4A_S2 static inline void s_input(const float* x, int K, int8_t* q, float* d, int* s) {
    const __m256 sign = _mm256_set1_ps(-0.0f); for (int g = 0; g < K / 64; g++, x += 64, q += 64) { __m256 m = _mm256_setzero_ps(); for (int i = 0; i < 64; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i))); alignas(32) float t[8]; _mm256_store_ps(t, m); float top = 0; for (float v : t) top = std::max(top, v);
        d[g] = top / 127; const __m256 inv = _mm256_set1_ps(top > 0 ? 127 / top : 0); int sum = 0; for (int i = 0; i < 64; i += 32) { __m256i v[4]; for (int k = 0; k < 4; k++) v[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + k * 8), inv)); const __m256i a = _mm256_add_epi32(_mm256_add_epi32(v[0], v[1]), _mm256_add_epi32(v[2], v[3])); alignas(32) int z[8]; _mm256_store_si256(reinterpret_cast<__m256i*>(z), a); for (int e : z) sum += e;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))); } s[g] = sum; }
}
// 32 bits to 32 bytes of 0 or `value`.
B4A_S1 __m256i s_bits(const uint8_t* p, char value) { int v; std::memcpy(&v, p, 4); const __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32(v), _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)), m = _mm256_set1_epi64x(int64_t(0x8040201008040201ull)); return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(x, m), m), _mm256_set1_epi8(value)); }
// 64 bits to 32 bytes of 2 bits each.
B4A_S1 __m256i s_pairs(const uint8_t* p) { const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)); __m256i y = _mm256_cvtepu8_epi32(x); y = _mm256_or_si256(y, _mm256_slli_epi32(y, 12)); return _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi32(y, 6)), _mm256_set1_epi8(3)); }
// Weights i .. i + 31 of a block's payload, as unsigned bytes.
template <int B> B4A_S1 __m256i s_weights(const uint8_t* p, int i) {
    if constexpr (B == 8) return _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), _mm256_set1_epi8(char(0x80)));
    else if constexpr (B == 3) return _mm256_or_si256(s_pairs(p + i / 4), s_bits(p + 64 + i / 8, 4));
    else { const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i / 2)); __m256i y = _mm256_cvtepu8_epi16(x); y = _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi16(y, 4)), _mm256_set1_epi8(15)); if constexpr (B == 5) y = _mm256_or_si256(y, s_bits(p + 128 + i / 8, 16)); if constexpr (B == 6) y = _mm256_or_si256(y, _mm256_slli_epi16(s_pairs(p + 128 + i / 4), 4)); return y; }
}
#define B4A_ROWS(NAME, TARGET, DOT) \
template <int B> TARGET void NAME(const uint8_t* w, int K, int r0, int r1, const SAct* x, int T, float* const* y) { \
    constexpr int S = s_bytes(B); const float half = B == 8 ? 128.0f : float((1 << B) - 1) * 0.5f; const __m256i ones = _mm256_set1_epi16(1); (void)ones; \
    for (int r = r0; r < r1; r++) { const uint8_t* p = w + size_t(r) * (K / 256) * S; __m128 sum[8]; for (int t = 0; t < T; t++) sum[t] = _mm_setzero_ps(); \
        for (int b = 0; b < K / 256; b++, p += S) { _mm_prefetch(reinterpret_cast<const char*>(p + 1024), _MM_HINT_T0); _mm_prefetch(reinterpret_cast<const char*>(p + 1088), _MM_HINT_T0); if (S > 128) _mm_prefetch(reinterpret_cast<const char*>(p + 1152), _MM_HINT_T0); \
            const float d = _cvtsh_ss(uint16_t(p[0] | p[1] << 8)) * (1.0f / 255); int us; std::memcpy(&us, p + 2, 4); const __m128 e = _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(us)))); __m256i q[8]; for (int k = 0; k < 8; k++) q[k] = s_weights<B>(p + 6, k * 32); \
            for (int t = 0; t < T; t++) { const int8_t* v = x[t].q + b * 256; __m256i a[4]; for (int g = 0; g < 4; g++) { const __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + g * 64)), i1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + g * 64 + 32)); a[g] = DOT; } \
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3])); const __m128i c = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)); \
                const __m128 z = _mm_fnmadd_ps(_mm_set1_ps(half), _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[t].s + b * 4))), _mm_cvtepi32_ps(c)); sum[t] = _mm_fmadd_ps(_mm_mul_ps(e, _mm_loadu_ps(x[t].d + b * 4)), z, sum[t]); } } \
        for (int t = 0; t < T; t++) { alignas(16) float f[4]; _mm_store_ps(f, sum[t]); y[t][r] = f[0] + f[1] + f[2] + f[3]; } } }
B4A_ROWS(s_rows_vnni, B4A_S3, _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q[g * 2], i0), q[g * 2 + 1], i1))
// Without that instruction: pairs are added in 16 bits, which holds 2 * 63 * 127. With int8 weights that could overflow, so they go through 16 bits.
B4A_S1 __m256i s_pair16(__m256i u, __m256i i) { const __m256i lo = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(i))), hi = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(i, 1))); return _mm256_add_epi32(lo, hi); }
B4A_ROWS(s_rows_avx2, B4A_S2, (B == 8 ? _mm256_add_epi32(s_pair16(q[g * 2], i0), s_pair16(q[g * 2 + 1], i1)) : _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q[g * 2], i0), ones), _mm256_madd_epi16(_mm256_maddubs_epi16(q[g * 2 + 1], i1), ones))))
// y[t][r] = row r times x[t], for rows r0 .. r1 - 1. T: up to 8.
inline void s_rows(int bits, const uint8_t* w, int K, int r0, int r1, const SAct* x, int T, float* const* y, Isa on = isa()) {
    auto go = [&]<int B> { if (on == Isa::Vnni) s_rows_vnni<B>(w, K, r0, r1, x, T, y); else s_rows_avx2<B>(w, K, r0, r1, x, T, y); }; switch (bits) { case 3: go.template operator()<3>(); break; case 4: go.template operator()<4>(); break; case 5: go.template operator()<5>(); break; case 6: go.template operator()<6>(); break; default: go.template operator()<8>(); }
}
// e^x to about 1e-7, for |x| < 87.
B4A_S1 __m256 s_exp(__m256 x) { x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(87)), _mm256_set1_ps(-87)); const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), 8); __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x); r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r); __m256 p = _mm256_set1_ps(1.9875691500e-4f); for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23))); }
// Between the matrices: silu(gate), at most `limit`, times up, within it, divided by the expert's scales (fp16); then, if `fold`, the Hadamard transform of every 128. limit 0: none.
B4A_S2 static inline void s_between(const float* g, const float* u, const uint8_t* scales, int n, float limit, bool fold, float* o) {
    const __m256 top = _mm256_set1_ps(limit > 0 ? limit : 3e38f), low = _mm256_sub_ps(_mm256_setzero_ps(), top), one = _mm256_set1_ps(1); for (int i = 0; i < n; i += 8) { const __m256 a = _mm256_loadu_ps(g + i), s = _mm256_div_ps(a, _mm256_add_ps(one, s_exp(_mm256_sub_ps(_mm256_setzero_ps(), a)))); _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_mul_ps(_mm256_min_ps(s, top), _mm256_max_ps(low, _mm256_min_ps(_mm256_loadu_ps(u + i), top))), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scales + i * 2))))); }
    if (fold) for (int b = 0; b < n; b += 128) { float* v = o + b; for (int i = 0; i < 128; i += 8) { alignas(32) float t[8]; _mm256_storeu_ps(t, _mm256_loadu_ps(v + i)); for (int h = 1; h < 8; h *= 2) for (int k = 0; k < 8; k++) if (!(k & h)) { const float p = t[k], q = t[k + h]; t[k] = p + q; t[k + h] = p - q; } _mm256_storeu_ps(v + i, _mm256_load_ps(t)); }
        for (int h = 8; h < 128; h *= 2) for (int i = 0; i < 128; i += 8) if (!(i & h)) { const __m256 p = _mm256_loadu_ps(v + i), q = _mm256_loadu_ps(v + i + h); _mm256_storeu_ps(v + i, _mm256_add_ps(p, q)); _mm256_storeu_ps(v + i + h, _mm256_sub_ps(p, q)); } const __m256 k = _mm256_set1_ps(0.08838834764831845f); for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(k, _mm256_loadu_ps(v + i))); }
}
struct SExpert { const uint8_t* at; int gu, dn; uint32_t down; }; struct SUse { int expert, token; };  // the uses are in the experts' order
// y[use] = expert(x[token]), O values each. An expert goes from K over 2 * M and M to O values.
class SExperts {
    std::vector<float> g, h, d; std::vector<int8_t> q; std::vector<int> s, first;
public:
    void run(Pool& pool, const std::vector<SExpert>& ex, const std::vector<SUse>& uses, const SAct* x, int K, int M, int O, float limit, bool fold, float* y) {
        const int N = int(uses.size()), E = int(ex.size()); if (!N) return; g.resize(size_t(N) * 2 * M); h.resize(size_t(N) * M); q.resize(h.size()); d.resize(h.size() / 64); s.resize(d.size()); first.assign(E + 1, N); for (int i = N - 1; i >= 0; i--) first[uses[i].expert] = i; for (int e = E - 1; e >= 0; e--) if (first[e] == N) first[e] = first[e + 1];
        constexpr int ROWS = 128; auto each = [&](int e, auto f) { for (int i = first[e]; i < first[e + 1]; i += 8) f(i, std::min(8, first[e + 1] - i)); };
        const int P = 2 * M / ROWS; pool.run(E * P, [&](int j) { const int e = j / P, a = j % P * ROWS; each(e, [&](int i, int n) { SAct in[8]; float* to[8]; for (int k = 0; k < n; k++) { in[k] = x[uses[i + k].token]; to[k] = &g[size_t(i + k) * 2 * M]; } s_rows(ex[e].gu, ex[e].at + 2 * M, K, a, a + ROWS, in, n, to); }); });
        pool.run(N, [&](int i) { const size_t o = size_t(i) * M; s_between(&g[o * 2], &g[o * 2 + M], ex[uses[i].expert].at, M, limit, fold, &h[o]); s_input(&h[o], M, &q[o], &d[o / 64], &s[o / 64]); });
        const int R = O / ROWS; pool.run(E * R, [&](int j) { const int e = j / R, a = j % R * ROWS; each(e, [&](int i, int n) { SAct in[8]; float* to[8]; for (int k = 0; k < n; k++) { const size_t o = size_t(i + k) * M; in[k] = {&q[o], &d[o / 64], &s[o / 64]}; to[k] = y + size_t(i + k) * O; } s_rows(ex[e].dn, ex[e].at + ex[e].down, M, a, a + ROWS, in, n, to); }); });
    }
};
} // namespace b4a::cpu
