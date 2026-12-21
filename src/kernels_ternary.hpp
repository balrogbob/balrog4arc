// Ternary weights (-1, 0, 1) for Xe-HPG: PrismML's PTQ1_0 (5 weights per byte) and PQ2_0 (2 bits per weight).
// Both have one fp16 scale per 128 weights, and expect activations that went through a sign flip and a Hadamard transform.
//
// The matrix units of this chip take 2-bit weights as they are, so both formats are stored with 2 bits and go from memory to the matrix
// unit without unpacking. SYCL's joint_matrix has no 2-bit type; ESIMD does. Bit order: measured with diag_xmx2.cpp.
// Tried first and slower: int8 dot products with one row per thread, with 2 to 8 rows per thread, and with one row per lane
// (results-ternary-a770m.txt).
#pragma once
#include "kernels_batch.hpp"
#include "ternary_format.hpp"
#include <sycl/ext/intel/esimd.hpp>

namespace b4a {
namespace es = sycl::ext::intel::esimd;

// Activations: flip signs, Hadamard transform in blocks of 1024 (normalized), then int8 with one scale per 128.
// All in natural order. x and the results hold T tokens, one after the other.
// 17408 = 17 blocks of 1024.
struct ActT { int8_t* q; float* d; int* s; };  // d: scale and s: sum, per 128. Token t follows token t - 1.
template <int K, int T = 1> void tern_quantize(sycl::queue& q, const float* x, const float* sign, ActT o) {
    q.parallel_for(sycl::nd_range<1>(T * K / 16, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), b = it.get_group_linear_id();
        auto& m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group()); float v[16];
        const float *xp = x + b * 1024 + g * 256, *sp = sign + b % (K / 1024) * 1024 + g * 256;
        _Pragma("unroll") for (int r = 0; r < 16; r++) v[r] = blk1(sg, xp + r * 16) * blk1(sg, sp + r * 16);
        _Pragma("unroll") for (int st = 1; st < 16; st <<= 1) _Pragma("unroll") for (int r = 0; r < 16; r++) if (!(r & st)) { const float a = v[r], c = v[r + st]; v[r] = a + c; v[r + st] = a - c; }
        _Pragma("unroll") for (int st = 1; st < 16; st <<= 1) _Pragma("unroll") for (int r = 0; r < 16; r++) { const float c = sycl::permute_group_by_xor(sg, v[r], st); v[r] = ln & st ? c - v[r] : v[r] + c; }
        _Pragma("unroll") for (int r = 0; r < 16; r++) m[g * 256 + r * 16 + ln] = v[r];
        sycl::group_barrier(it.get_group());
        _Pragma("unroll") for (int h = 0; h < 2; h++) {  // the last two stages join the four sub-groups; each then has two blocks of 128
            float t[8], mx = 0;
            _Pragma("unroll") for (int r = 0; r < 8; r++) { const int at = (h * 8 + r) * 16 + ln; const float a = m[at], c = m[256 + at], e = m[512 + at], f = m[768 + at];
                const float p0 = g & 1 ? a - c : a + c, p1 = g & 1 ? e - f : e + f; t[r] = (g & 2 ? p0 - p1 : p0 + p1) * (1.0f / 32.0f); mx = sycl::fmax(mx, sycl::fabs(t[r])); }
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f; int sum = 0; const int blkn = b * 8 + g * 2 + h;
            _Pragma("unroll") for (int r = 0; r < 8; r++) { const int qi = int(sycl::rint(t[r] * inv)); sum += qi; o.q[blkn * 128 + r * 16 + ln] = int8_t(qi); }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<int>()); if (ln == 0) { o.d[blkn] = mx * (1.0f / 127.0f); o.s[blkn] = sum; }
        }
    });
}

// One product: 8 rows, 32 columns. Always the 8-token form of the instruction, even for fewer tokens: with 2-bit weights, oneAPI 2025.3
// compiles the shorter forms wrongly or crashes on them (diag_tern.cpp). The unused tokens cost about 3 us in the largest layers.
template <int L, int T> ESIMD_INLINE void tern_part(es::simd<uint32_t, 128 * L>& wv, es::simd<int8_t, 128 * L * T>& xv, int b, int h, int j, es::simd<int, 64>& a) {
    using es::xmx::dpas_argument_type; es::simd<int8_t, 256> x; es::simd<uint32_t, 16> w = wv.template select<16, 1>(b * 128 + h * 64 + j * 16);
#pragma unroll
    for (int t = 0; t < T; t++) x.template select<32, 1>(t * 32) = xv.template select<32, 1>(t * 128 * L + b * 128 + j * 32);
    a = es::xmx::dpas<8, 8, int, int, uint32_t, int8_t, dpas_argument_type::u2, dpas_argument_type::s8>(a, w, x);
}

// L blocks of 128 columns: all their weights are requested before the first is used.
template <int L, int T> ESIMD_INLINE void tern_blocks(const uint32_t* w, const sycl::half* sc, const int8_t* xq, const float* xd, const int* xs, int K, es::simd<float, 16 * T>& acc) {
    es::simd<uint32_t, 128 * L> wv; es::simd<sycl::half, 16 * L> sv; es::simd<int8_t, 128 * L * T> xv; es::simd<float, L * T> d; es::simd<int, L * T> s;
#pragma unroll
    for (int i = 0; i < 2 * L; i++) wv.template select<64, 1>(i * 64) = es::block_load<uint32_t, 64>(w + i * 64);
#pragma unroll
    for (int i = 0; i < L; i++) sv.template select<16, 1>(i * 16) = es::block_load<sycl::half, 16>(sc + i * 16);
#pragma unroll
    for (int i = 0; i < T * L; i++) xv.template select<128, 1>(i * 128) = es::block_load<int8_t, 128>(xq + i / L * K + i % L * 128);
#pragma unroll
    for (int t = 0; t < T; t++) { d.template select<L, 1>(t * L) = es::block_load<float, L>(xd + t * (K / 128)); s.template select<L, 1>(t * L) = es::block_load<int, L>(xs + t * (K / 128)); }
#pragma unroll
    for (int b = 0; b < L; b++) {
        es::simd<float, 16> f = sv.template select<16, 1>(b * 16);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            es::simd<int, 64> a = 0;
#pragma unroll
            for (int t = 0; t < T; t++) a.template select<8, 1>(t * 8) = -int(s[t * L + b]);
#pragma unroll
            for (int j = 0; j < 4; j++) tern_part<L, T>(wv, xv, b, h, j, a);
#pragma unroll
            for (int t = 0; t < T; t++) { es::simd<float, 8> v = a.template select<8, 1>(t * 8); acc.template select<8, 1>(t * 16 + h * 8) += v * float(d[t * L + b]) * f.template select<8, 1>(h * 8); }
        }
    }
}
// y[t*N + n] = W[n, K] * x[t, K] for T tokens, 1 to 8. Q: threads sharing 16 rows, 1, 2, 4 or 8.
template <int K, int Q, int T = 1, int L = T == 1 ? 4 : T <= 4 ? 2 : 1> void tern_mv(sycl::queue& q, const uint8_t* w, size_t N, ActT x, float* y) {
    constexpr int B = K / 128, C = B / Q; static_assert(B % Q == 0 && T <= 8);
    q.parallel_for(sycl::nd_range<1>(N / 16 * Q, Q), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        if constexpr (Q > 1) es::slm_init<Q * 64 * T>();
        const int p = it.get_local_linear_id(), b0 = p * C; const size_t g = it.get_group_linear_id(); const uint8_t* row = w + g * tern_group(K);
        const auto* wp = reinterpret_cast<const uint32_t*>(row) + b0 * 128; const auto* sc = reinterpret_cast<const sycl::half*>(row + size_t(B) * 512) + b0 * 16; es::simd<float, 16 * T> acc(0.0f); int b = 0;
        for (; b + L <= C; b += L) tern_blocks<L, T>(wp + b * 128, sc + b * 16, x.q + (b0 + b) * 128, x.d + b0 + b, x.s + b0 + b, K, acc);
        if constexpr (C % L & 2) { tern_blocks<2, T>(wp + b * 128, sc + b * 16, x.q + (b0 + b) * 128, x.d + b0 + b, x.s + b0 + b, K, acc); b += 2; }
        if constexpr (C % L & 1) tern_blocks<1, T>(wp + b * 128, sc + b * 16, x.q + (b0 + b) * 128, x.d + b0 + b, x.s + b0 + b, K, acc);
        if constexpr (Q > 1) {
#pragma unroll
            for (int t = 0; t < T; t++) es::slm_block_store<float, 16>((p * T + t) * 64, acc.template select<16, 1>(t * 16));
            es::barrier(); if (p) return;
#pragma unroll
            for (int o = 1; o < Q; o++)
#pragma unroll
                for (int t = 0; t < T; t++) acc.template select<16, 1>(t * 16) += es::slm_block_load<float, 16>((o * T + t) * 64);
        }
#pragma unroll
        for (int t = 0; t < T; t++) es::block_store<float, 16>(y + t * N + g * 16, acc.template select<16, 1>(t * 16));
    });
}

// ---- The rest of a ternary layer, for n tokens in a row.
inline void put1(const sycl::sub_group& sg, float* p, float v) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v); }
// Transform and quantize 256 values per sub-group, v[r] = value r * 16 + lane with its sign already flipped. m: local memory for the
// sub-group's block of 1024, g: its place in there, out: where the block's results go.
inline void tern_finish(const sycl::nd_item<1>& it, const sycl::sub_group& sg, int ln, int g, float* m, float* v, int8_t* oq, float* od, int* os) {
    _Pragma("unroll") for (int st = 1; st < 16; st <<= 1) _Pragma("unroll") for (int r = 0; r < 16; r++) if (!(r & st)) { const float a = v[r], c = v[r + st]; v[r] = a + c; v[r + st] = a - c; }
    _Pragma("unroll") for (int st = 1; st < 16; st <<= 1) _Pragma("unroll") for (int r = 0; r < 16; r++) { const float c = sycl::permute_group_by_xor(sg, v[r], st); v[r] = ln & st ? c - v[r] : v[r] + c; }
    _Pragma("unroll") for (int r = 0; r < 16; r++) m[g * 256 + r * 16 + ln] = v[r];
    sycl::group_barrier(it.get_group());
    _Pragma("unroll") for (int h = 0; h < 2; h++) { float t[8], mx = 0;  // the last two stages join the four sub-groups; each then has two blocks of 128
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int at = (h * 8 + r) * 16 + ln; const float a = m[at], c = m[256 + at], e = m[512 + at], f = m[768 + at];
            const float p0 = g & 1 ? a - c : a + c, p1 = g & 1 ? e - f : e + f; t[r] = (g & 2 ? p0 - p1 : p0 + p1) * (1.0f / 32.0f); mx = sycl::fmax(mx, sycl::fabs(t[r])); }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f; int sum = 0; const int k = g * 2 + h;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int qi = int(sycl::rint(t[r] * inv)); sum += qi; oq[k * 128 + r * 16 + ln] = int8_t(qi); }
        sum = sum_sg(sg, sum); if (ln == 0) { od[k] = mx * (1.0f / 127.0f); os[k] = sum; } }
}
// load(sg, i): the values i .. i + 15 of all tokens' inputs, one per lane.
template <int K, class Load> void tern_input(sycl::queue& q, int n, const float* sign, ActT o, Load load) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 16, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), b = it.get_group_linear_id(); auto& m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group()); float v[16];
        const size_t at = size_t(b) * 1024 + g * 256; const float* sp = sign + b % (K / 1024) * 1024 + g * 256; _Pragma("unroll") for (int r = 0; r < 16; r++) v[r] = load(sg, at + r * 16) * blk1(sg, sp + r * 16);
        tern_finish(it, sg, ln, g, m, v, o.q + size_t(b) * 1024, o.d + b * 8, o.s + b * 8);
    });
}
// x += y (may be null), RMS norm, then the same. nf, if given, receives the normalized values before the sign flip.
template <int K> void tern_norm(sycl::queue& q, int n, float* x, const float* y, const float* w, const float* sign, float eps, ActT o, float* nf) {
    constexpr int B = K / 1024; q.parallel_for(sycl::nd_range<1>(size_t(n) * B * 64, B * 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), all = sg.get_group_linear_id(), b = all / 4, g = all % 4, t = it.get_group_linear_id(); auto& m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[B * 1024]>(it.get_group());
        float v[16], s = 0; const int at = all * 256; float* xp = x + size_t(t) * K + at; _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, xp + r * 16); if (y) { v[r] += blk1(sg, y + size_t(t) * K + at + r * 16); put1(sg, xp + r * 16, v[r]); } s += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / K + eps);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= f * blk1(sg, w + at + r * 16); if (nf) put1(sg, nf + size_t(t) * K + at + r * 16, v[r]); v[r] *= blk1(sg, sign + at + r * 16); }
        tern_finish(it, sg, ln, g, &m[b * 1024], v, o.q + size_t(t) * K + b * 1024, o.d + t * (K / 128) + b * 8, o.s + t * (K / 128) + b * 8);
    });
}
// alpha and beta of the recurrent layers: N rows each, not quantized. 8 sub-groups per row.
template <int K, int T> void tern_rates(sycl::queue& q, const float* wa, const float* wb, int N, const float* x, float* a, float* b) {
    static_assert(K % 512 == 0); constexpr int C = K / 8; q.parallel_for(sycl::nd_range<1>(size_t(2) * N * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int r = it.get_group_linear_id(), s = sg.get_group_linear_id(); const float* w = (r < N ? wa + size_t(r) * K : wb + size_t(r - N) * K) + s * C; float* o = r < N ? a + r : b + (r - N); float acc[T]; _Pragma("unroll") for (int t = 0; t < T; t++) acc[t] = 0;
        for (int c = 0; c < C; c += 64) { const auto wv = blk<float, 4>(sg, w + c); _Pragma("unroll") for (int t = 0; t < T; t++) { const auto xv = blk<float, 4>(sg, x + t * K + s * C + c); _Pragma("unroll") for (int j = 0; j < 4; j++) acc[t] = sycl::mad(wv[j], xv[j], acc[t]); } }
        _Pragma("unroll") for (int t = 0; t < T; t++) { const float v = sycl::reduce_over_group(it.get_group(), acc[t], sycl::plus<float>()); if (it.get_local_linear_id() == 0) o[t * N] = v; }
    });
}
// Per-head norm and gate of a recurrent layer. The output matrix was folded with the value heads that share a key head side by side.
template <int D, int KH, int VH, bool GROUPED = true, bool SIGMOID = false> void tern_gdn_out(sycl::queue& q, const float* o, const float* z, const float* w, float eps, float* to, int n) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * VH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t all = it.get_group_linear_id(), tok = all / VH; const int h = int(all % VH), p = GROUPED ? h % KH * (VH / KH) + h / KH : h; float v[D / 16], n2 = 0;
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) { v[j] = blk1(sg, o + all * D + j * 16); n2 += v[j] * v[j]; } const float r = sycl::rsqrt(sum_sg(sg, n2) / D + eps);
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) put1(sg, to + (tok * VH + p) * D + j * 16, v[j] * r * blk1(sg, w + j * 16) * (SIGMOID ? sigmoid(blk1(sg, z + all * D + j * 16)) : silu(blk1(sg, z + all * D + j * 16))));
    });
}

// y = W x for many tokens, n a multiple of 32. A thread multiplies 32 rows by 8 tokens. 64 threads cover 256 rows and 64 tokens, so both the
// weights and the activations are read 8 times each from the cache that the threads of one core share.
template <int K> void tern_batch(sycl::queue& q, const uint8_t* w, int N, ActT x, int n, float* y) {
    constexpr int B = K / 128; const int RG = (N + 255) / 256, TG = (n + 63) / 64;
    q.parallel_for(sycl::nd_range<1>(size_t(RG) * TG * 64, 64), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        const int g = it.get_group_linear_id(), id = it.get_local_linear_id(), r0 = g / TG * 256 + id / 8 * 32, t0 = g % TG * 64 + id % 8 * 8; if (r0 >= N || t0 >= n) return;
        es::properties hint{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const uint8_t* row[2] = {w + size_t(r0 / 16) * tern_group(K), w + size_t(r0 / 16 + 1) * tern_group(K)}; const int8_t* xq = x.q + size_t(t0) * K; es::simd<uint32_t, 8> at(0u, uint32_t(B * 4)); es::simd<float, 256> acc = 0.0f;
        for (int b = 0; b < B; b++) {
            es::simd<int8_t, 1024> xv;
#pragma unroll
            for (int t = 0; t < 8; t++) xv.template select<128, 1>(t * 128) = es::block_load<int8_t, 128>(xq + size_t(t) * K + b * 128, hint);
            es::simd<float, 8> d = es::gather<float, 8>(x.d + t0 * B + b, at); es::simd<int, 8> s = es::gather<int, 8>(x.s + t0 * B + b, at); es::simd<int, 64> bias;
#pragma unroll
            for (int t = 0; t < 8; t++) bias.template select<8, 1>(t * 8) = -int(s[t]);
#pragma unroll
            for (int u = 0; u < 2; u++) { es::simd<float, 16> f = es::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half*>(row[u] + size_t(B) * 512) + b * 16, hint);
#pragma unroll
                for (int h = 0; h < 2; h++) { es::simd<uint32_t, 64> wv = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(row[u]) + b * 128 + h * 64, hint); es::simd<int, 64> a = bias;
#pragma unroll
                    for (int j = 0; j < 4; j++) { es::simd<int8_t, 256> p;
#pragma unroll
                        for (int t = 0; t < 8; t++) p.template select<32, 1>(t * 32) = xv.template select<32, 1>(t * 128 + j * 32);
                        a = es::xmx::dpas<8, 8, int, int, uint32_t, int8_t, es::xmx::dpas_argument_type::u2, es::xmx::dpas_argument_type::s8>(a, es::simd<uint32_t, 16>(wv.template select<16, 1>(j * 16)), p); }
#pragma unroll
                    for (int t = 0; t < 8; t++) { es::simd<float, 8> v = a.template select<8, 1>(t * 8); acc.template select<8, 1>(t * 32 + u * 16 + h * 8) += v * float(d[t]) * f.template select<8, 1>(h * 8); } } }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) es::block_store<float, 32>(y + size_t(t0 + t) * N + r0, acc.template select<32, 1>(t * 32));
    });
}
} // namespace b4a
