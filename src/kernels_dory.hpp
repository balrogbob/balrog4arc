// Kernels for Dory2.0 beside those of kernels_xe.hpp: its recurrent layers (a gated delta net with three updates for each token) and what its loop needs.
// The calculation follows the draft for Dory2.0 in llama.cpp (pull request 32766, MIT): see third_party/NOTICE.txt.
#pragma once
#include "kernels_xe.hpp"

namespace b4a::xe {
constexpr float LOG2E = 1.4426950408889634f;
template <int N> SYCL_ESIMD_FUNCTION inline es::simd<float, N> sigmoid(es::simd<float, N> x) { es::simd<float, N> e = es::exp2(es::simd<float, N>(x * -LOG2E)); return 1.f / (1.f + e); }
SYCL_ESIMD_FUNCTION inline float square_sum(const float* row, int K) { es::simd<float, 64> z = 0.f; for (int i = 0; i < K; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(row + i); z += a * a; } return es::reduce<float>(z, std::plus<>()); }

// ---- The loop. All rows have K floats; vectors in capitals of the same length are the same for every row.
// out = rmsnorm(x) * SCALE + SHIFT (+ h * MIX)
inline void shifted_norm(sycl::queue& q, const float* x, const float* scale, const float* shift, float eps, const float* h, const float* mix, float* out, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), s = it.get_group(1) * SUPER; const float f = es::rsqrt(square_sum(x + n * K, K) / K + eps);
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> v = es::block_load<float, 64>(x + n * K + s + i), a = es::block_load<float, 64>(scale + s + i), b = es::block_load<float, 64>(shift + s + i); v = v * a * f + b;
            if (h) { es::simd<float, 64> u = es::block_load<float, 64>(h + n * K + s + i), m = es::block_load<float, 64>(mix + s + i); v += u * m; } es::block_store(out + n * K + s + i, v); }
    });
}
// The same without h, and right away also as int8 with its scales, as quant() leaves them.
inline void shifted_quant(sycl::queue& q, const float* x, const float* scale, const float* shift, float eps, float* out, int K, int N, int8_t* xq, float* rec) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), b = it.get_group(1), s = b * SUPER; const float f = es::rsqrt(square_sum(x + n * K, K) / K + eps); es::simd<float, SUPER> v = es::block_load<float, SUPER>(x + n * K + s), a = es::block_load<float, SUPER>(scale + s); v *= a; v *= f; a = es::block_load<float, SUPER>(shift + s); v += a;
        es::block_store(out + n * K + s, v); to_int8(v, xq + n * K + s, rec + (n * (K / SUPER) + b) * REC); });
}
// x += y * GATE
inline void add_gated(sycl::queue& q, const float* y, const float* gate, float* x, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t s = it.get_group(1) * SUPER, at = it.get_group(0) * K + s;
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> v = es::block_load<float, 64>(y + at + i), g = es::block_load<float, 64>(gate + s + i), o = es::block_load<float, 64>(x + at + i); o += v * g; es::block_store(x + at + i, o); }
    });
}
// out = a + b
inline void add_rows(sycl::queue& q, const float* a, const float* b, float* out, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t at = it.get_group(0) * K + it.get_group(1) * SUPER; es::simd<float, SUPER> u = es::block_load<float, SUPER>(a + at), v = es::block_load<float, SUPER>(b + at); u += v; es::block_store(out + at, u); });
}
// The state after a loop: s += sigmoid(u) * (x - s) * GATE
inline void advance(sycl::queue& q, const float* u, const float* x, const float* gate, float* s, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t b = it.get_group(1) * SUPER, at = it.get_group(0) * K + b;
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> w = es::block_load<float, 64>(u + at + i), g = es::block_load<float, 64>(gate + b + i), v = es::block_load<float, 64>(x + at + i), o = es::block_load<float, 64>(s + at + i); o += sigmoid<64>(w) * (v - o) * g; es::block_store(s + at + i, o); }
    });
}

// ---- The recurrent layers: 96 value heads of 32 numbers, 8 key heads of 64, 3 updates for each token.
// A row of `raw` is what the matrices give for one token: values [3][96][32], keys [3][8][64], queries [8][64], then alpha [96] and beta [3][96].
// The three rows before the new ones are in `tail`. Kernels take L layers at once: their raw rows and tails lie `apart` floats from each other.
namespace gdp {
constexpr int VH = 96, SV = 32, KH = 8, SK = 64, UP = 3, VALUES = UP * VH * SV, KEYS = UP * KH * SK, QUERIES = KH * SK, CONV = VALUES + KEYS + QUERIES, ALPHA = CONV, BETA = ALPHA + VH, ROW = BETA + UP * VH, STATE = VH * SV * SK, TAIL = 3;
static_assert(CONV % SUPER == 0);
// The convolution over four tokens, SiLU, and for keys and queries the length 1. w: [4][CONV], the oldest token first. out: [L][n][CONV]
inline void mix(sycl::queue& q, const float* raw, const float* tail, size_t apart, int L, int n, const float* const* w, float* out, bool queries = true) {
    q.parallel_for(sycl::nd_range<3>({size_t(L), size_t(n), size_t((queries ? CONV : CONV - QUERIES) / SUPER)}, {1, 1, 1}), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const size_t l = it.get_group(0), b = it.get_group(2) * SUPER; const int t = it.get_group(1); const float *weights = w[l], *r = raw + l * apart, *old = tail + l * apart; es::simd<float, SUPER> a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) { const int p = t - 3 + j; const float* from = p < 0 ? old + size_t(TAIL + p) * ROW : r + size_t(p) * ROW; es::simd<float, SUPER> u = es::block_load<float, SUPER>(from + b), v = es::block_load<float, SUPER>(weights + size_t(j) * CONV + b); a += u * v; }
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> v = a.template select<64, 1>(i); v *= sigmoid<64>(v); if (b >= VALUES) { es::simd<float, 64> z = v * v; const float f = es::rsqrt(es::reduce<float>(z, std::plus<>()) + 1e-6f); v *= f; } a.template select<64, 1>(i) = v; }
        es::block_store(out + (l * n + t) * CONV + b, a); });
}
// The updates, a token after the other. A thread has 8 of the 32 numbers of a value head, for all 64 keys: 2 KB of state, which stay in its registers.
// state: [L][96][4][64][8]. decay, shift: [96] for each layer. out: [n][96 x 32], or null when only the state counts (then for one layer).
inline void run(sycl::queue& q, const float* in, float* state, const float* cv, const float* raw, size_t apart, int L, int n, const float* const* decay, const float* const* shift, float* out) {
    q.parallel_for(sycl::nd_range<3>({size_t(L), size_t(VH), 4}, {1, 1, 1}), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const size_t l = it.get_group(0), h = it.get_group(1), part = it.get_group(2), kh = h / (VH / KH), at = l * STATE + (h * 4 + part) * SK * 8; es::simd<float, SK * 8> S;
#pragma unroll
        for (int i = 0; i < 2; i++) S.template select<256, 1>(i * 256) = es::block_load<float, 256>(in + at + i * 256);
        const float a = decay[l][h], dt = shift[l][h];
        for (int t = 0; t < n; t++) { const float *c = cv + (l * n + t) * CONV, *r = raw + l * apart + size_t(t) * ROW;
            { es::simd<float, 1> u = r[ALPHA + h] + dt, m = es::abs(u); es::simd<float, 1> e = es::exp2(es::simd<float, 1>(m * -LOG2E)), g = es::log2(es::simd<float, 1>(e + 1.f)); const float pos = float(u[0]) > 0.f ? float(u[0]) : 0.f;  // e to the power of softplus(u) * a
              es::simd<float, 1> d = es::exp2(es::simd<float, 1>((g + pos * LOG2E) * a)); S *= float(d[0]); }
#pragma unroll
            for (int k = 0; k < UP; k++) { es::simd<float, SK> key = es::block_load<float, SK>(c + VALUES + (k * KH + kh) * SK); es::simd<float, 8> v = es::block_load<float, 8>(c + (k * VH + h) * SV + part * 8), p = 0.f; const float w = float(sigmoid<1>(es::simd<float, 1>(r[BETA + k * VH + h]))[0]);
#pragma unroll
                for (int i = 0; i < SK; i++) p += S.template select<8, 1>(i * 8) * float(key[i]);
                p = (v - p) * w;
#pragma unroll
                for (int i = 0; i < SK; i++) S.template select<8, 1>(i * 8) += p * float(key[i]); }
            if (out) { es::simd<float, SK> key = es::block_load<float, SK>(c + VALUES + KEYS + kh * SK); es::simd<float, 8> p = 0.f;
#pragma unroll
                for (int i = 0; i < SK; i++) p += S.template select<8, 1>(i * 8) * float(key[i]);
                p *= 0.125f; es::block_store(out + size_t(t) * VH * SV + h * SV + part * 8, p); } }
#pragma unroll
        for (int i = 0; i < 2; i++) es::block_store(state + at + i * 256, es::simd<float, 256>(S.template select<256, 1>(i * 256))); });
}
// x = rmsnorm(x * SiLU(z)) * NORM, the norm over each eighth of a row
inline void close(sycl::queue& q, float* x, const float* z, const float* norm, float eps, int N) {
    constexpr int K = VH * SV, G = K / KH; static_assert(G == 384);
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(KH)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t g = it.get_group(1) * G, at = it.get_group(0) * K + g; es::simd<float, G> v; es::simd<float, 64> s = 0.f;
#pragma unroll
        for (int i = 0; i < G; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(x + at + i), b = es::block_load<float, 64>(z + at + i); a *= b * sigmoid<64>(b); s += a * a; v.template select<64, 1>(i) = a; }
        const float f = es::rsqrt(es::reduce<float>(s, std::plus<>()) / G + eps);
#pragma unroll
        for (int i = 0; i < G; i += 64) { es::simd<float, 64> a = v.template select<64, 1>(i), w = es::block_load<float, 64>(norm + g + i); es::block_store(x + at + i, es::simd<float, 64>(a * w * f)); } });
}
// The last three rows once n tokens count.
inline void keep_tail(sycl::queue& q, const float* raw, float* tail, size_t apart, int L, int n) {
    q.parallel_for(sycl::nd_range<2>({size_t(L), size_t(CONV / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t l = it.get_group(0) * apart, b = it.get_group(1) * SUPER; es::simd<float, TAIL * SUPER> a;
#pragma unroll
        for (int j = 0; j < TAIL; j++) { const int p = n - TAIL + j; a.template select<SUPER, 1>(j * SUPER) = es::block_load<float, SUPER>((p < 0 ? tail + l + size_t(TAIL + p) * ROW : raw + l + size_t(p) * ROW) + b); }
#pragma unroll
        for (int j = 0; j < TAIL; j++) es::block_store(tail + l + size_t(j) * ROW + b, es::simd<float, SUPER>(a.template select<SUPER, 1>(j * SUPER))); });
}
} // namespace gdp
} // namespace b4a::xe
