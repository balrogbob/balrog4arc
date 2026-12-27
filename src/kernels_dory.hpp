// Kernels for Dory2.0 beside those of kernels_xe.hpp: its recurrent layers (a gated delta net with three updates for each token) and what its loop needs.
// The calculation follows the draft for Dory2.0 in llama.cpp (pull request 32766, MIT): see third_party/NOTICE.txt.
#pragma once
#include "kernels_xe.hpp"

namespace b4a::xe {
constexpr float LOG2E = 1.4426950408889634f;
template <int N> SYCL_ESIMD_FUNCTION inline es::simd<float, N> sigmoid(es::simd<float, N> x) { es::simd<float, N> e = es::exp2(es::simd<float, N>(x * -LOG2E)); return 1.f / (1.f + e); }
SYCL_ESIMD_FUNCTION inline float square_sum(const float* row, int K) { es::simd<float, 64> z = 0.f; for (int i = 0; i < K; i += SUPER) { es::simd<float, SUPER> a = es::block_load<float, SUPER>(row + i);
#pragma unroll
    for (int j = 0; j < SUPER; j += 64) { es::simd<float, 64> v = a.template select<64, 1>(j); z += v * v; } } return es::reduce<float>(z, std::plus<>()); }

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

// ---- Several steps in one launch, for passes of a few tokens: there a launch costs more than what it calculates. They give what the kernels apart from each other give.
// The input of a looped layer: v = rmsnorm(x) * SCALE + SHIFT, then v + UP((DOWN v) * ADAPTER). a = DOWN v, the first of two launches. A thread takes 16 rows and 256 columns.
template <Fmt F> SYCL_ESIMD_FUNCTION inline void block(const uint8_t* p, const half* u, es::simd<int8_t, SUPER>& o, es::simd<float, REC>& r, es::simd<float, RT>& acc) {
    constexpr int SV = SVS<F>, L = LOW<F>, M = REST<F>; es::simd<float, 32> dm = es::block_load<half, 32>(u);
#pragma unroll
    for (int h = 0; h < 2; h++) { es::simd<float, SV> sv = r.template select<SV, 1>(h * 16 + 16 - SV); es::simd<uint32_t, 4 * L> lo; es::simd<uint32_t, 4 * M> rest;
#pragma unroll
        for (int i = 0; i < 4; i++) { const uint32_t* from = reinterpret_cast<const uint32_t*>(p + (h * 4 + i) * PIECE<F>); lo.template select<L, 1>(i * L) = es::block_load<uint32_t, L>(from); rest.template select<M, 1>(i * M) = es::block_load<uint32_t, M>(from + L); }
#pragma unroll
        for (int i = 0; i < 4; i++) { es::simd<int32_t, 8> xv = o.template bit_cast_view<int32_t>().template select<8, 1>((h * 4 + i) * 8); piece<F, 1>(lo.template select<L, 1>(i * L), rest.template select<M, 1>(i * M), dm, xv, sv, h * 4 + i, acc); } }
}
// 32 numbers to int8, as piece b of the 256 whose bytes and scales begin at x and rec: what to_int8() does for all 8 of them.
SYCL_ESIMD_FUNCTION inline void piece_int8(es::simd<float, 32> y, int b, int8_t* x, float* rec) {
    es::simd<float, 32> ab = es::abs(y); const float most = es::hmax<float>(ab), d = most / 127.f, inv = most > 0 ? 127.f / most : 0.f; es::simd<int32_t, 32> i = es::rnde<float>(es::simd<float, 32>(y * inv)); es::simd<int8_t, 32> o = i; es::simd<int32_t, 16> i0 = i.template select<16, 1>(0), i1 = i.template select<16, 1>(16);
    es::simd<float, 2> s; s[0] = float(es::reduce<int32_t>(i0, std::plus<>())) * d; s[1] = float(es::reduce<int32_t>(i1, std::plus<>())) * d; es::simd<float, 1> d1 = d, both = float(s[0]) + float(s[1]);
    float* r = rec + b / 4 * 16; const int j = b % 4; es::block_store(x + size_t(b) * 32, o); es::block_store(r + 2 * j, s); es::block_store(r + 8 + j, d1); es::block_store(r + 12 + j, both);
}
template <Fmt F> void adapt_down(sycl::queue& q, const uint8_t* w, const half* sup, int R, int K, const float* x, const float* scale, const float* shift, float eps, float* a, int N) {
    const int parts = split(N * R / RT, K / SUPER);
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(R / RT) * parts}, {1, size_t(parts)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        es::slm_init<16 * RT * 4>(); const size_t n = it.get_group(0), g = it.get_group(1); const int U = K / SUPER, me = it.get_local_id(1), S0 = U / parts * me; const float f = es::rsqrt(square_sum(x + n * K, K) / K + eps); es::simd<float, RT> acc = 0.f;
        for (int s = S0; s < S0 + U / parts; s++) { es::simd<float, SUPER> v = es::block_load<float, SUPER>(x + n * K + s * SUPER), b = es::block_load<float, SUPER>(scale + s * SUPER); v *= b; v *= f; b = es::block_load<float, SUPER>(shift + s * SUPER); v += b;
            es::simd<int8_t, SUPER> o; es::simd<float, REC> r; to_int8(v, o, r); block<F>(w + (g * U + s) * 8 * PIECE<F>, sup + (g * U + s) * 32, o, r, acc); }
        if (gather<RT>(acc, me, parts)) es::block_store(a + n * R + g * RT, acc); });
}
// The second: the result as int8 with its scales. A pair of threads makes 32 numbers, which share a scale.
template <Fmt F> void adapt_up(sycl::queue& q, const uint8_t* w, const half* sup, int K, const float* x, const float* scale, const float* shift, float eps, const float* a, const float* adapter, int N, int8_t* xq, float* rec) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / RT)}, {1, 2}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        es::slm_init<2 * RT * 4>(); const size_t n = it.get_group(0), row = it.get_global_id(1), k = it.get_group(1), at = k * 32; es::simd<int8_t, SUPER> o; es::simd<float, REC> r; es::simd<float, RT> acc = 0.f;
        { es::simd<float, SUPER> b = es::block_load<float, SUPER>(a + n * SUPER), v = es::block_load<float, SUPER>(adapter); v *= b; to_int8(v, o, r); } block<F>(w + row * 8 * PIECE<F>, sup + row * 32, o, r, acc);
        es::slm_block_store<float, RT>(row % 2 * RT * 4, acc); es::barrier(); if (row % 2) return;  // one barrier for both: two threads that wait at different ones hang the card, whose units run them in lockstep
        const float f = es::rsqrt(square_sum(x + n * K, K) / K + eps); es::simd<float, 32> v = es::block_load<float, 32>(x + n * K + at), b = es::block_load<float, 32>(scale + at); v *= b; v *= f; b = es::block_load<float, 32>(shift + at); v += b;
        v.template select<RT, 1>(0) += acc; acc = es::slm_block_load<float, RT>(RT * 4); v.template select<RT, 1>(RT) += acc; piece_int8(v, k % 8, xq + n * K + k / 8 * SUPER, rec + (n * (K / SUPER) + k / 8) * REC); });
}
// w x, then the squares of what is above 0, as int8 with their scales. The threads of a work-group make 32 of them, which share a scale.
template <Fmt F, int T> void mul_square(sycl::queue& q, const uint8_t* w, const half* sup, int R, int K, const int8_t* x, const float* rec, int8_t* xq, float* out, int N) {
    const int parts = split(N / T * (R / RT), K / SUPER);
    q.parallel_for(sycl::nd_range<2>({size_t(N / T), size_t(R / RT) * parts}, {1, size_t(2 * parts)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        es::slm_init<32 * RT * T * 4>(); const int n = int(it.get_group(0)) * T, g = it.get_group(1), me = it.get_local_id(1); es::simd<float, RT * T> a, b; sums<F, T>(w, sup, K, x, rec, g * 2 + me / parts, n, a, me % parts, parts);
        es::slm_block_store<float, RT * T>(me * RT * T * 4, a); es::barrier(); if (me) return;
        for (int i = 1; i < parts; i++) a += es::slm_block_load<float, RT * T>(i * RT * T * 4);
        b = es::slm_block_load<float, RT * T>(parts * RT * T * 4); for (int i = 1; i < parts; i++) b += es::slm_block_load<float, RT * T>((parts + i) * RT * T * 4);
#pragma unroll
        for (int t = 0; t < T; t++) { es::simd<float, 32> y; y.template select<16, 1>(0) = a.template select<16, 1>(t * 16); y.template select<16, 1>(16) = b.template select<16, 1>(t * 16); y = es::max<float>(y, 0.f); y *= y; piece_int8(y, g % 8, xq + size_t(n + t) * R + size_t(g / 8) * SUPER, out + (size_t(n + t) * (R / SUPER) + g / 8) * REC); } });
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
// mix() and run() in one, for one layer: each thread makes the values, keys and queries it needs itself.
template <int M> SYCL_ESIMD_FUNCTION inline void mixed(const float* raw, const float* tail, const float* w, int t, size_t b, bool one, es::simd<float, M>& a) {
    a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) { const int p = t - 3 + j; const float* from = p < 0 ? tail + size_t(TAIL + p) * ROW : raw + size_t(p) * ROW; es::simd<float, M> u = es::block_load<float, M>(from + b), v = es::block_load<float, M>(w + size_t(j) * CONV + b); a += u * v; }
    a *= sigmoid<M>(a); if (one) { es::simd<float, M> z = a * a; a *= es::rsqrt(es::reduce<float>(z, std::plus<>()) + 1e-6f); }
}
inline void mix_run(sycl::queue& q, const float* in, float* state, const float* raw, const float* tail, const float* w, int n, const float* decay, const float* shift, float* out) {
    q.parallel_for(sycl::nd_range<2>({size_t(VH), 4}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t h = it.get_group(0), part = it.get_group(1), kh = h / (VH / KH), at = (h * 4 + part) * SK * 8; es::simd<float, SK * 8> S;
#pragma unroll
        for (int i = 0; i < 2; i++) S.template select<256, 1>(i * 256) = es::block_load<float, 256>(in + at + i * 256);
        const float a = decay[h], dt = shift[h];
        for (int t = 0; t < n; t++) { const float* r = raw + size_t(t) * ROW;
            { es::simd<float, 1> u = r[ALPHA + h] + dt, m = es::abs(u); es::simd<float, 1> e = es::exp2(es::simd<float, 1>(m * -LOG2E)), g = es::log2(es::simd<float, 1>(e + 1.f)); const float pos = float(u[0]) > 0.f ? float(u[0]) : 0.f; es::simd<float, 1> d = es::exp2(es::simd<float, 1>((g + pos * LOG2E) * a)); S *= float(d[0]); }
#pragma unroll
            for (int k = 0; k < UP; k++) { es::simd<float, SK> key; mixed<SK>(raw, tail, w, t, VALUES + (k * KH + kh) * SK, true, key); es::simd<float, 8> v, p = 0.f; mixed<8>(raw, tail, w, t, (k * VH + h) * SV + part * 8, false, v); const float by = float(sigmoid<1>(es::simd<float, 1>(r[BETA + k * VH + h]))[0]);
#pragma unroll
                for (int i = 0; i < SK; i++) p += S.template select<8, 1>(i * 8) * float(key[i]);
                p = (v - p) * by;
#pragma unroll
                for (int i = 0; i < SK; i++) S.template select<8, 1>(i * 8) += p * float(key[i]); }
            es::simd<float, SK> key; mixed<SK>(raw, tail, w, t, VALUES + KEYS + kh * SK, true, key); es::simd<float, 8> p = 0.f;
#pragma unroll
            for (int i = 0; i < SK; i++) p += S.template select<8, 1>(i * 8) * float(key[i]);
            p *= 0.125f; es::block_store(out + size_t(t) * VH * SV + h * SV + part * 8, p); }
#pragma unroll
        for (int i = 0; i < 2; i++) es::block_store(state + at + i * 256, es::simd<float, 256>(S.template select<256, 1>(i * 256))); });
}
// close(), and the result as int8. The norm goes over 384 numbers and a thread makes 256, so it sums up to two of those groups itself.
inline void close_quant(sycl::queue& q, const float* x, const float* z, const float* norm, float eps, int N, int8_t* xq, float* rec) {
    constexpr int K = VH * SV, G = K / KH; static_assert(G == 384 && K % SUPER == 0);
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), k = it.get_group(1), at = k * SUPER; const int first = at / G, last = (at + SUPER - 1) / G; es::simd<float, SUPER> v;
        for (int g = first; g <= last; g++) { es::simd<float, 64> s = 0.f;
            for (int i = 0; i < G; i += 64) { const size_t e = size_t(g) * G + i; es::simd<float, 64> a = es::block_load<float, 64>(x + n * K + e), b = es::block_load<float, 64>(z + n * K + e); a *= b * sigmoid<64>(b); s += a * a; if (e >= at && e < at + SUPER) v.template select<64, 1>(int(e - at)) = a; }
            const float f = es::rsqrt(es::reduce<float>(s, std::plus<>()) / G + eps);
#pragma unroll
            for (int i = 0; i < SUPER; i += 64) if (int((at + i) / G) == g) { es::simd<float, 64> w = es::block_load<float, 64>(norm + at + i); v.template select<64, 1>(i) *= w * f; } }
        to_int8(v, xq + n * K + at, rec + (n * (K / SUPER) + k) * REC); });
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
