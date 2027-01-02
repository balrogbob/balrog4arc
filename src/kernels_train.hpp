// The way back through a transformer block, for training LoRAs beside int8 weights that stay as they are. The kernels are our own.
// Gradients are 32-bit floats between the kernels. On the way through a large matrix they become int8, one scale per token, in one or two rounds (FINE: 16 bits, as a high
// and a low byte), and meet the same packed int8 weights that the forward pass uses: nothing is stored twice. Attention goes back in bf16, which has the range of a float.
#pragma once
#include "kernels_moss.hpp"

namespace b4a::train {
using namespace moss;
template <int N> MOSS_FN void storef(float* p, es::simd<float, N> v) { es::block_store<float, N>(p, v, es::properties{es::alignment<4>}); }
template <int N, class T> MOSS_FN es::simd<float, N> anyf(const T* p) { if constexpr (std::is_same_v<T, float>) return loadf<N>(p); else { es::simd<uint32_t, N / 2> u = es::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t*>(p), es::properties{es::alignment<4>}); return es::convert<float>(es::simd<T, N>(u.template bit_cast_view<T>())); } }

// out[token][N] = x[token][N] * by
inline sycl::event gated(sycl::queue& q, const float* x, const float* by, int N, int T, float* out) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = it.get_global_linear_id() * N; for (int c = 0; c < N; c += 64) storef<64>(out + at + c, es::simd<float, 64>(loadf<64>(x + at + c) * loadf<64>(by + c))); });
}

// ---- Gradients become bytes, times the matrix's row scales. The same order as quantize()'s, but nothing is turned: [token / 8][n / 32][token % 8][32].
template <bool FINE> sycl::event grade(sycl::queue& q, const float* g, const float* ws, int N, int T, int8_t* hi, int8_t* lo, float* scale) {
    if (N % 256) throw std::runtime_error("a matrix of this size has no kernel");
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int t = int(it.get_global_linear_id()); const float* G = g + size_t(t) * N; es::simd<float, 64> top = 0.0f; for (int c = 0; c < N; c += 64) top = es::max(top, es::abs(es::simd<float, 64>(loadf<64>(G + c) * loadf<64>(ws + c))));
        constexpr float MOST = FINE ? 32639.0f : 127.0f; const float mx = es::hmax<float>(top), inv = mx > 1e-30f ? MOST / mx : 0.0f; const size_t to = size_t(t / 8) * N * 8 + t % 8 * 32; es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        for (int b = 0; b < N / 256; b++) { es::simd<int8_t, 256> h, l;
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<float, 64> y = loadf<64>(G + b * 256 + c * 64) * loadf<64>(ws + b * 256 + c * 64); y *= inv; y = es::rnde<float, 64>(y); es::simd<int32_t, 64> n = es::convert<int32_t>(y);
                if constexpr (FINE) { es::simd<int32_t, 64> u = (n + 128) >> 8; h.template select<64, 1>(c * 64) = es::convert<int8_t>(u); n -= u << 8; l.template select<64, 1>(c * 64) = es::convert<int8_t>(n); } else h.template select<64, 1>(c * 64) = es::convert<int8_t>(n); }
            scatter64(reinterpret_cast<uint32_t*>(hi + to + size_t(b) * 2048), at, es::simd<uint32_t, 64>(h.template bit_cast_view<uint32_t>())); if constexpr (FINE) scatter64(reinterpret_cast<uint32_t*>(lo + to + size_t(b) * 2048), at, es::simd<uint32_t, 64>(l.template bit_cast_view<uint32_t>())); }
        es::simd<float, 1> s = mx * (1.0f / MOST); es::block_store<float, 1>(scale + t, s, es::properties{es::alignment<4>});
    });
}

// ---- out[token][K] (+)= factor * W^T g for the packed int8 matrix W [N][K] of matrix(). As there, one work-group of 64 threads serves 256 values by 128 tokens and shares what it
// fetches; each thread turns its two blocks of weights around on the way into local memory, from [4 columns][row][4] to [4 rows][column][4].
template <bool ADD> sycl::event back(sycl::queue& q, const int8_t* w, int N, int K, const int8_t* x, const float* xs, int PS, float* out, float factor) {
    if (N % 256 || K % 256 || PS % PAD) throw std::runtime_error("a matrix of this size has no kernel");
    const int KT = K / 256, ST = PS / 128, most = std::max(1, std::min(8, (8 << 20) / (256 * N)));
    return launch<64, kMatSlm>(q, size_t(KT) * ST, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kMatSlm>(); es::simd<int32_t, 512> acc = 0; const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id());
        const int band = g / (most * ST), left = KT - band * most, wide = left < most ? left : most, r = g - band * most * ST, k0 = (band * most + r % wide) * 256, s0 = r / wide * 128, tn = me & 7, ts = me >> 3, nb = me >> 2, kb = (me & 3) * 2;
        const int8_t *W = w + size_t(nb) * 8 * K + size_t(k0) * 8 + kb * 256, *X = x + size_t(s0) * N + size_t(me >> 2) * 8 * N + (me & 3) * 256;
        for (int n = 0; n < N / 128; n++) {
#pragma unroll
            for (int b = 0; b < 2; b++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(W + size_t(n) * 128 * K + b * 256)); es::simd<int8_t, 256> src = raw.template bit_cast_view<int8_t>(), dst;
#pragma unroll
                for (int e = 0; e < 4; e++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int j = 0; j < 4; j++) dst.template select<8, 4>(e * 64 + h * 32 + j) = src.template replicate_vs_w<2, 32, 4>(e * 64 + (h * 4 + j) * 4);
#pragma unroll
                for (int e = 0; e < 4; e++) { es::simd<int8_t, 64> v = dst.template select<64, 1>(e * 64); es::slm_block_store<uint32_t, 16>((((kb + b) * 4 + e) * 4 + nb / 4) * 256 + nb % 4 * 64, es::simd<uint32_t, 16>(v.template bit_cast_view<uint32_t>())); } }
            es::simd<uint32_t, 64> c = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(X + size_t(n) * 1024)); es::slm_block_store<uint32_t, 64>(32768 + me * 256, c);
            es::barrier();
#pragma unroll
            for (int i = 0; i < 4; i++) {
                es::simd<int8_t, 256> A0 = es::slm_block_load<int8_t, 256>(32768 + (ts * 2 * 4 + i) * 256), A1 = es::slm_block_load<int8_t, 256>(32768 + ((ts * 2 + 1) * 4 + i) * 256);
#pragma unroll
                for (int m = 0; m < 4; m++) { es::simd<int8_t, 256> B = es::slm_block_load<int8_t, 256>(((tn * 4 + m) * 4 + i) * 256);
                    acc.template select<64, 1>(m * 128) = macs<int32_t>(es::simd<int32_t, 64>(acc.template select<64, 1>(m * 128)), B, A0);
                    acc.template select<64, 1>(m * 128 + 64) = macs<int32_t>(es::simd<int32_t, 64>(acc.template select<64, 1>(m * 128 + 64)), B, A1); }
            }
            es::barrier();
        }
        const int tok0 = s0 + ts * 16; es::simd<float, 16> xsc = loadf<16>(xs + tok0) * factor;
#pragma unroll
        for (int t = 0; t < 16; t++) { es::simd<float, 32> y; const float f = xsc[t];
#pragma unroll
            for (int m = 0; m < 4; m++) y.template select<8, 1>(m * 8) = es::convert<float>(es::simd<int32_t, 8>(acc.template select<8, 1>(m * 128 + t * 8)));
            y *= f; float* p = out + size_t(tok0 + t) * K + k0 + tn * 32; if constexpr (ADD) y += loadf<32>(p); storef<32>(p, y); }
    });
}
// The weights were turned in groups of 256 before rounding; turning is its own inverse and its own transpose.
inline sycl::event turn(sycl::queue& q, float* x, int K, int T) {
    return launch<1, 0>(q, size_t(T) * (K / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { float* p = x + it.get_global_linear_id() * 256; es::simd<float, 256> v;
#pragma unroll
        for (int c = 0; c < 4; c++) v.template select<64, 1>(c * 64) = loadf<64>(p + c * 64);
        rotate256(v);
#pragma unroll
        for (int c = 0; c < 4; c++) storef<64>(p + c * 64, es::simd<float, 64>(v.template select<64, 1>(c * 64))); });
}
// Back through y = x / rms(x) * mul + add: gx[token][K] += what gy says about x. MEAN: y = (x - mean) / deviation * mul + add.
template <bool MEAN = false> sycl::event unnorm(sycl::queue& q, const float* x, const float* mul, const float* gy, int K, int T, float* gx) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t at = it.get_global_linear_id() * K; const float *X = x + at, *G = gy + at; float mean = 0.0f, low = 0.0f;
        if constexpr (MEAN) { es::simd<float, 64> a = 0.0f, b = 0.0f; for (int c = 0; c < K; c += 64) { a += loadf<64>(X + c); b += loadf<64>(G + c) * loadf<64>(mul + c); } mean = es::reduce<float>(a, std::plus<>()) / K; low = es::reduce<float>(b, std::plus<>()) / K; }
        es::simd<float, 64> s = 0.0f, d = 0.0f; for (int c = 0; c < K; c += 64) { es::simd<float, 64> v = loadf<64>(X + c); if constexpr (MEAN) v -= mean; s += v * v; d += v * loadf<64>(G + c) * loadf<64>(mul + c); }
        es::simd<float, 1> m = es::reduce<float>(s, std::plus<>()) / K + 1e-6f; m = es::rsqrt(m); const float r = m[0], f = es::reduce<float>(d, std::plus<>()) / K * r * r * r;
        for (int c = 0; c < K; c += 64) { es::simd<float, 64> v = loadf<64>(X + c), g = loadf<64>(G + c) * loadf<64>(mul + c); if constexpr (MEAN) { v -= mean; g -= low; } storef<64>(gx + at + c, es::simd<float, 64>(loadf<64>(gx + at + c) + g * r - v * f)); }
    });
}

// ---- The LoRA's own small matrices. Masters and gradients lie as [value][rank], for both halves: "down" turned on its side, "up" as it is.
// y[token][N] (+)= w x. w: bf16 in the order of pack_half(). K, N and T are multiples of 16.
template <bool ADD, class In> sycl::event small(sycl::queue& q, const bf16* w, const In* x, int K, int N, int T, float* out) {
    if (K % 16 || N % 16 || T % 16) throw std::runtime_error("a matrix of this size has no kernel"); const int GN = (N + 31) / 32, GT = T / 16; const bool odd = N % 32 != 0;
    return launch<1, 0>(q, size_t(GN) * GT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), n0 = id / GT * 32, t0 = id % GT * 16; const bool narrow = odd && id / GT == GN - 1; es::simd<float, 512> acc = 0.0f;
        for (int k = 0; k < K; k += 16) { es::simd<bf16, 256> b;
#pragma unroll
            for (int t = 0; t < 16; t++) b.template select<16, 1>(t * 16) = es::convert<bf16>(anyf<16>(x + size_t(t0 + t) * K + k));
#pragma unroll
            for (int g = 0; g < 4; g++) { es::simd<bf16, 128> a = bf16(0.0f); if (g < 2 || !narrow) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + size_t(n0 + g * 8) * K + size_t(k) * 8)); a = raw.template bit_cast_view<bf16>(); }
#pragma unroll
                for (int h = 0; h < 2; h++) acc.template select<64, 1>(g * 128 + h * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(g * 128 + h * 64)), a, es::simd<bf16, 128>(b.template select<128, 1>(h * 128))); } }
#pragma unroll
        for (int t = 0; t < 16; t++)
#pragma unroll
            for (int part = 0; part < 2; part++) { if (part && narrow) break; es::simd<float, 16> y; y.template select<8, 1>(0) = acc.template select<8, 1>(part * 256 + t * 8); y.template select<8, 1>(8) = acc.template select<8, 1>(part * 256 + 128 + t * 8); float* p = out + size_t(t0 + t) * N + n0 + part * 16; if constexpr (ADD) y += loadf<16>(p); storef<16>(p, y); }
    });
}
// out[n][r] += factor * sum over the tokens of a[token][n] b[token][r]. part > 0: only where n / part == r / own, see adam().
template <class A, class B> sycl::event outer(sycl::queue& q, const A* a, int N, const B* b, int R, int T, float* out, float factor, int part = 0, int own = 0) {
    if (N % 16 || R % 16 || T % 16) throw std::runtime_error("a matrix of this size has no kernel"); const int GR = R / 16;
    return launch<1, 0>(q, size_t(N / 16) * GR, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), n0 = id / GR * 16, r0 = id % GR * 16; es::simd<float, 256> acc = 0.0f;  // [8 values][8 ranks][rank][value]
        for (int t = 0; t < T; t += 16) { es::simd<bf16, 256> v, p;  // v [8 values][pair of tokens][value][2], p [rank][token]
#pragma unroll
            for (int i = 0; i < 16; i++) { es::simd<bf16, 16> x = es::convert<bf16>(anyf<16>(a + size_t(t + i) * N + n0)), y = es::convert<bf16>(anyf<16>(b + size_t(t + i) * R + r0));
#pragma unroll
                for (int g = 0; g < 2; g++) v.template select<8, 2>(g * 128 + i / 2 * 16 + i % 2) = x.template select<8, 1>(g * 8);
                p.template select<16, 16>(i) = y; }
#pragma unroll
            for (int g = 0; g < 2; g++)
#pragma unroll
                for (int h = 0; h < 2; h++) acc.template select<64, 1>(g * 128 + h * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(g * 128 + h * 64)), es::simd<bf16, 128>(v.template select<128, 1>(g * 128)), es::simd<bf16, 128>(p.template select<128, 1>(h * 128))); }
#pragma unroll
        for (int n = 0; n < 16; n++) { es::simd<float, 16> y; y.template select<8, 1>(0) = acc.template select<8, 8>(n / 8 * 128 + n % 8); y.template select<8, 1>(8) = acc.template select<8, 8>(n / 8 * 128 + 64 + n % 8); if (part) { es::simd<int, 16> rank(r0, 1); const int mine = (n0 + n) / part; es::simd_mask<16> off = rank < mine * own; off |= rank >= (mine + 1) * own; y.merge(0.0f, off); } float* to = out + size_t(n0 + n) * R + r0; storef<16>(to, es::simd<float, 16>(loadf<16>(to) + y * factor)); }
    });
}
// From a master [N][R] to the orders of pack_half(): "along" as the matrix N x R, "across" as the matrix R x N.
template <class T> MOSS_FN void put128(T* p, es::simd<T, 128> v) { es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, 64>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); }
template <class T> sycl::event along(sycl::queue& q, const float* m, int N, int R, float by, T* out) {
    return launch<1, 0>(q, size_t(N / 8) * (R / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), g = id / (R / 16), r = id % (R / 16); es::simd<T, 128> o;
#pragma unroll
        for (int n = 0; n < 8; n++) { es::simd<float, 16> v = loadf<16>(m + (g * 8 + n) * R + r * 16) * by; es::simd<T, 16> h = es::convert<T>(v); es::simd<uint32_t, 8> d = h.template bit_cast_view<uint32_t>(); o.template bit_cast_view<uint32_t>().template select<8, 8>(n) = d; }
        put128<T>(out + g * 8 * R + r * 128, o); });
}
template <class T> sycl::event across(sycl::queue& q, const float* m, int N, int R, float by, T* out) {
    return launch<1, 0>(q, size_t(N / 16) * (R / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), g = id / (R / 16), r = id % (R / 16); es::simd<T, 256> o;  // [8 ranks][pair][rank][2]
#pragma unroll
        for (int n = 0; n < 16; n++) { es::simd<float, 16> v = loadf<16>(m + (g * 16 + n) * R + r * 16) * by; es::simd<T, 16> h = es::convert<T>(v); o.template select<8, 2>(n / 2 * 16 + n % 2) = h.template select<8, 1>(0); o.template select<8, 2>(128 + n / 2 * 16 + n % 2) = h.template select<8, 1>(8); }
        put128<T>(out + (r * 2) * 8 * N + g * 128, es::simd<T, 128>(o.template select<128, 1>(0))); put128<T>(out + (r * 2 + 1) * 8 * N + g * 128, es::simd<T, 128>(o.template select<128, 1>(128))); });
}

// ---- The gated curve of MOSS-Image's feed-forward, y = 4 tanh(g / 4) sigmoid(g) 25 tanh(h / 25), and back. u: [token][2 N], 16 hidden values and their 16 gates in turns.
inline sycl::event bend(sycl::queue& q, const half* u, int N, int T, half* y) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); const half* U = u + t * 2 * N;
        for (int c = 0; c < N; c += 16) { es::simd<float, 32> v = es::convert<float>(loadh<32>(U + c * 2)); es::simd<float, 16> h = v.template select<16, 1>(0) * 0.08f, g = v.template select<16, 1>(16) * 0.5f; h = es::max(es::min(h, es::simd<float, 16>(40.0f)), es::simd<float, 16>(-40.0f)); g = es::max(es::min(g, es::simd<float, 16>(20.0f)), es::simd<float, 16>(-40.0f));
            es::simd<float, 16> e = es::exp(g), e2 = e * e, a = 4.0f - 8.0f * es::inv(es::simd<float, 16>(e + 1.0f)); a *= e2 * es::inv(es::simd<float, 16>(e2 + 1.0f)); es::simd<float, 16> x = es::exp(h); a *= 25.0f - 50.0f * es::inv(es::simd<float, 16>(x + 1.0f));
            es::simd<half, 16> o = es::convert<half>(a); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y + t * N + c), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<16>}); } });
}
inline sycl::event unbend(sycl::queue& q, const half* u, const float* gy, int N, int T, float* gu) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); const half* U = u + t * 2 * N;
        for (int c = 0; c < N; c += 16) { es::simd<float, 32> v = es::convert<float>(loadh<32>(U + c * 2)), o; es::simd<float, 16> h = v.template select<16, 1>(0) * 0.08f, g = v.template select<16, 1>(16) * 0.5f, y = loadf<16>(gy + t * N + c); h = es::max(es::min(h, es::simd<float, 16>(40.0f)), es::simd<float, 16>(-40.0f)); g = es::max(es::min(g, es::simd<float, 16>(20.0f)), es::simd<float, 16>(-40.0f));
            es::simd<float, 16> e = es::exp(g), e2 = e * e, a = 1.0f - 2.0f * es::inv(es::simd<float, 16>(e + 1.0f)), less = es::inv(es::simd<float, 16>(e2 + 1.0f)), s = e2 * less, x = es::exp(h), b = 1.0f - 2.0f * es::inv(es::simd<float, 16>(x + 1.0f));  // tanh(g / 4), 1 - sigmoid(g), sigmoid(g), tanh(h / 25)
            o.template select<16, 1>(0) = y * 4.0f * a * s * (1.0f - b * b); o.template select<16, 1>(16) = y * 25.0f * b * s * (1.0f - a * a + 4.0f * a * less); storef<32>(gu + t * 2 * N + c * 2, o); } });
}

// ---- Attention, back. With p the weights, o the result and go its gradient: what the scores get is ds = p (go v^T - go o), the queries get ds k, the keys ds^T q, the values p^T go.
// Sums over keys and sums over queries are two launches of the same kernel with the sides changed, so that no two threads add to the same place. Both work out p anew from the scores
// and the logarithm of each query's sum, which attention<.., LOG> leaves behind.
// Queries and keys as attention sees them: normalized per head, scaled, turned. qkv: [token][q | k | v], W values each. out: [token][2][W]
// only: 0 for the queries or 1 for the keys alone, -1 for both. row: how far the tokens of qkv are apart, if not 3 W. Without rope nothing is turned.
inline sycl::event ready(sycl::queue& q, const half* qkv, int W, const float* qw, const float* kw, const float* rope, int T, half* out, bool each = false, int only = -1, size_t row = 0) {
    const int H = W / HD, parts = only < 0 ? 2 : 1, first = only > 0 ? 1 : 0; if (!row) row = size_t(3) * W;
    return launch<1, 0>(q, size_t(T) * H * parts, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / (H * parts), part = id % (H * parts) / H + first, h = id % H; const float* w = (part ? kw : qw) + (each ? h * HD : 0);
        es::simd<float, 128> v = es::convert<float>(loadh<128>(qkv + t * row + part * W + h * HD)); es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; v *= r; v.template select<64, 1>(0) *= loadf<64>(w); v.template select<64, 1>(64) *= loadf<64>(w + 64);
        if (rope) { es::simd<float, 64> co = loadf<64>(rope + t * 128), si = loadf<64>(rope + t * 128 + 64), a = v.template select<64, 1>(0), b = v.template select<64, 1>(64); v.template select<64, 1>(0) = a * co - b * si; v.template select<64, 1>(64) = b * co + a * si; }
        put128<half>(out + t * 2 * W + part * W + h * HD, es::simd<half, 128>(es::convert<half>(v))); });
}
// g: [token][q | k | v], the gradients behind ready(); the first two become those of qkv itself.
inline sycl::event unready(sycl::queue& q, const half* qkv, int W, const float* qw, const float* kw, const float* rope, int T, float* g, bool each = false, int only = -1, size_t row = 0) {
    const int H = W / HD, parts = only < 0 ? 2 : 1, first = only > 0 ? 1 : 0; if (!row) row = size_t(3) * W;
    return launch<1, 0>(q, size_t(T) * H * parts, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / (H * parts), part = id % (H * parts) / H + first, h = id % H, at = t * row + part * W + h * HD; const float* w = (part ? kw : qw) + (each ? h * HD : 0);
        es::simd<float, 128> x = es::convert<float>(loadh<128>(qkv + at)), u; es::simd<float, 64> co = 1.0f, si = 0.0f; if (rope) { co = loadf<64>(rope + t * 128); si = loadf<64>(rope + t * 128 + 64); } es::simd<float, 64> a = loadf<64>(g + at), b = loadf<64>(g + at + 64);
        u.template select<64, 1>(0) = (a * co + b * si) * loadf<64>(w); u.template select<64, 1>(64) = (b * co - a * si) * loadf<64>(w + 64);
        es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(x * x), std::plus<>()) * (1.0f / HD) + 1e-6f; m = es::rsqrt(m); const float r = m[0], f = es::reduce<float>(es::simd<float, 128>(x * u), std::plus<>()) * (1.0f / HD) * r * r * r; u = u * r - x * f;
        storef<64>(g + at, es::simd<float, 64>(u.template select<64, 1>(0))); storef<64>(g + at + 64, es::simd<float, 64>(u.template select<64, 1>(64))); });
}
// The three orders in which matrix instructions want tokens by channels, per head. x: [token][row], the heads' 128 channels side by side.
//   Plain [t / 8][c / 16][t % 8][16]    Pairs [t / 8][c / 16][pair of channels][t % 8][2]    Down [t / 16][c / 8][pair of tokens][c % 8][2]
enum class Lay { Plain, Pairs, Down };
template <Lay F, class T, class In> sycl::event lay(sycl::queue& q, const In* x, size_t row, int H, int PS, T* out) {
    return launch<1, 0>(q, size_t(H) * (PS / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / (PS / 16), t0 = id % (PS / 16) * 16; const size_t plane = size_t(PS) * HD; es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, in = i & 7u;
        auto get = [&](int t) SYCL_ESIMD_FUNCTION -> es::simd<T, 128> { const In* p = x + size_t(t) * row + h * HD; es::simd<float, 128> v; v.template select<64, 1>(0) = anyf<64>(p); v.template select<64, 1>(64) = anyf<64>(p + 64); return es::convert<T>(v); };
        if constexpr (F == Lay::Down) for (int t = t0; t < t0 + 16; t += 2) { es::simd<T, 256> z;
#pragma unroll
            for (int k = 0; k < 2; k++) z.template select<128, 2>(k) = get(t + k);
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(out + h * plane + size_t(t0) * HD); es::simd<uint32_t, 64> at = step + uint32_t((t & 15) / 2 * 32) + in * 4u; scatter64(to, at, es::simd<uint32_t, 64>(d.template select<64, 1>(0))); scatter64(to, es::simd<uint32_t, 64>(at + 2048u), es::simd<uint32_t, 64>(d.template select<64, 1>(64))); }
        else for (int t = t0; t < t0 + 16; t++) { const uint32_t r = uint32_t(t & 7); es::simd<T, 128> v = get(t); es::simd<uint32_t, 64> at = F == Lay::Plain ? es::simd<uint32_t, 64>(step + r * 32u + in * 4u) : es::simd<uint32_t, 64>(step + in * 32u + r * 4u); scatter64(reinterpret_cast<uint32_t*>(out + h * plane + size_t(t / 8) * 8 * HD), at, es::simd<uint32_t, 64>(v.template bit_cast_view<uint32_t>())); } });
}
// out[head][token] = the products of a and b, summed over a head's channels
inline sycl::event dots(sycl::queue& q, const float* a, const half* b, int H, int T, int PS, float* out) {
    return launch<1, 0>(q, size_t(H) * T, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), h = id / T, t = id % T, at = t * H * HD + h * HD; es::simd<float, 64> s = loadf<64>(a + at) * anyf<64>(b + at) + loadf<64>(a + at + 64) * anyf<64>(b + at + 64); es::simd<float, 1> v = es::reduce<float>(s, std::plus<>()); es::block_store<float, 1>(out + h * PS + t, v, es::properties{es::alignment<4>}); });
}
// Ask: the rows X are queries, of which XS are counted, the columns Y keys. Key and Value: the rows are keys, the columns queries.
//   xs, ys: queries and keys, Plain and Pairs, fp16. xg, yg: go and v (Ask) or v and go (Key), Plain and Pairs. yt: what is summed up, Down: keys (Ask), queries (Key), go (Value).
//   logs, sums: [head][query] logarithm of the sum, and go o. nx, ny: how many of the XS rows and YS columns count. out: [row token][stride], from the first head's first channel on.
// The bell curve of the feed-forwards that use it, y = x Phi(x), back: g becomes the gradient of x. The same approximation of erf as pixal::gelu().
inline sycl::event ungelu(sycl::queue& q, const half* x, float* g, size_t n) {
    return launch<1, 0>(q, n / 256, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = it.get_global_linear_id() * 256;
        for (int c = 0; c < 256; c += 64) { es::simd<float, 64> v = es::convert<float>(loadh<64>(x + at + c)), a = es::abs(v) * 0.7071067811865476f, t = es::inv(es::simd<float, 64>(a * 0.3275911f + 1.0f)), y = t * 1.061405429f - 1.453152027f, e = es::exp(es::max(es::simd<float, 64>(-a * a), es::simd<float, 64>(-80.0f))); y = y * t + 1.421413741f; y = y * t - 0.284496736f; y = y * t + 0.254829592f;
            y = 1.0f - y * t * e; y.merge(es::simd<float, 64>(-y), v < 0.0f); storef<64>(g + at + c, es::simd<float, 64>(loadf<64>(g + at + c) * ((y + 1.0f) * 0.5f + v * e * 0.3989422804014327f))); } });
}
enum class Side { Ask, Key, Value };
template <Side M> sycl::event unattend(sycl::queue& q, const half* xs, const bf16* xg, const half* ys, const bf16* yg, const bf16* yt, const float* logs, const float* sums, int H, int XS, int nx, int YS, int ny, float* out, size_t stride) {
    if (XS % 64 || YS % 128) throw std::runtime_error("an attention of this size has no kernel"); const int B = XS / 64; constexpr int SLM = 49152; constexpr bool ASK = M == Side::Ask, VALUE = M == Side::Value;
    return launch<32, SLM>(q, size_t(H) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()), h = g / B, x0 = g % B * 64, part = me >> 4, mine = me & 15; const size_t px = size_t(h) * XS * HD, py = size_t(h) * YS * HD;
        const auto bring = [&](const auto* from, int to) SYCL_ESIMD_FUNCTION { const uint32_t* p = reinterpret_cast<const uint32_t*>(from + px + size_t(x0) * HD + me * 256); es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(p), b = es::block_load<uint32_t, 64>(p + 64); es::slm_block_store<uint32_t, 64>(to + me * 512, a); es::slm_block_store<uint32_t, 64>(to + me * 512 + 256, b); };
        bring(xs, 0); if constexpr (!VALUE) bring(xg, 16384); es::barrier();
        const half* Y = ys + py + size_t(mine) * 8 * HD; const bf16 *G = yg + py + size_t(mine) * 8 * HD, *V = yt + py + mine * 128; const float *L = logs + size_t(h) * (ASK ? XS : YS), *C = sums + size_t(h) * (ASK ? XS : YS);
        es::simd<float, 256> acc = 0.0f; es::simd<uint32_t, 32> i(0u, 1u), put = (i >> 2) * 32u + (i & 3u) * 4u; es::simd<float, 32> lx = 0.0f, cx = 0.0f; if constexpr (ASK) { lx = loadf<32>(L + x0 + part * 32); cx = loadf<32>(C + x0 + part * 32); }
        for (int st = 0; st < YS / 128; st++) { const int y0 = st * 128 + mine * 8; es::simd<float, 8> ly = 0.0f, cy = 0.0f; if constexpr (!ASK) { ly = loadf<8>(L + y0); if constexpr (!VALUE) cy = loadf<8>(C + y0); } es::simd<int, 8> at(y0, 1); es::simd_mask<8> past = at >= ny;
#pragma unroll
            for (int two = 0; two < 2; two++) { es::simd<float, 128> s = 0.0f, d = 0.0f;
#pragma unroll
                for (int c = 0; c < 8; c++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Y + size_t(st) * 128 * HD + c * 128)); es::simd<half, 128> k = raw.template bit_cast_view<half>();
#pragma unroll
                    for (int b = 0; b < 2; b++) { es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(((part * 4 + two * 2 + b) * 8 + c) * 256); s.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(b * 64)), k, es::simd<half, 128>(x.template bit_cast_view<half>())); } }
                if constexpr (!VALUE) {
#pragma unroll
                    for (int c = 0; c < 8; c++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(G + size_t(st) * 128 * HD + c * 128)); es::simd<bf16, 128> k = raw.template bit_cast_view<bf16>();
#pragma unroll
                        for (int b = 0; b < 2; b++) { es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(16384 + ((part * 4 + two * 2 + b) * 8 + c) * 256); d.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(d.template select<64, 1>(b * 64)), k, es::simd<bf16, 128>(x.template bit_cast_view<bf16>())); } } }
#pragma unroll
                for (int b = 0; b < 2; b++) { es::simd<float, 64> e = s.template select<64, 1>(b * 64), w = d.template select<64, 1>(b * 64);
#pragma unroll
                    for (int r = 0; r < 8; r++) { if constexpr (ASK) { const float l = lx[two * 16 + b * 8 + r], c = cx[two * 16 + b * 8 + r]; e.template select<8, 1>(r * 8) -= l; w.template select<8, 1>(r * 8) -= c; } else { e.template select<8, 1>(r * 8) -= ly; w.template select<8, 1>(r * 8) -= cy; } e.template select<8, 1>(r * 8).merge(-1e30f, past); }
                    es::simd_mask<64> low = e < -86.0f; e = es::exp(es::max(es::min(e, es::simd<float, 64>(1.0f)), es::simd<float, 64>(-86.0f))); e.merge(0.0f, low); if constexpr (!VALUE) e *= w;
                    es::simd<bf16, 64> z = es::convert<bf16>(e); es::slm_scatter<uint32_t, 32>(es::simd<uint32_t, 32>(put + uint32_t(32768 + ((part * 4 + two * 2 + b) * 8 + (mine >> 1)) * 256 + (mine & 1) * 16)), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); } }
            es::barrier();
#pragma unroll
            for (int k = 0; k < 8; k++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + (size_t(st) * 8 + k) * 16 * HD)); es::simd<bf16, 128> v = raw.template bit_cast_view<bf16>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> w = es::slm_block_load<uint32_t, 64>(32768 + ((part * 4 + b) * 8 + k) * 256); acc.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(b * 64)), v, es::simd<bf16, 128>(w.template bit_cast_view<bf16>())); } }
            es::barrier();
        }
#pragma unroll
        for (int r = 0; r < 32; r++) { const int x = x0 + part * 32 + r; es::simd<float, 8> v = acc.template select<8, 1>(r * 8); if (x >= nx) v = 0.0f; storef<8>(out + size_t(x) * stride + h * HD + mine * 8, v); }
    });
}

// ---- AdamW. Blocks of 16 values by 16 ranks. The LoRA itself stays in floats; the two averages are kept in 8 bits each: a sign and a logarithm for the first, a logarithm for the root
// of the second, both relative to the largest of the block. Which of the two nearest steps a value takes is drawn by lot, weighted by the distance, so that small changes add up and
// do not get lost to rounding. part > 0: only the places where value / part == rank / own may change, as q, k and v share one matrix here but are three LoRAs. Ranks from `used` on are padding.
struct Adam { float lr = 1e-4f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, decay = 0.01f, scale = 1.0f; int step = 1; };  // scale: for the gradients, such as for clipping
MOSS_FN es::simd<float, 16> lot(es::simd<uint32_t, 16> x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; x >>= 8; return es::convert<float>(x) * (1.0f / 16777216.0f); }
constexpr float STEP_M = 0.125f, STEP_V = 0.08f;  // in powers of two: 127 steps of 1/8 and 255 of 0.08
// y = |value| / largest, 0 .. 1 -> 0 (nothing) or 1 .. MOST
template <int MOST> MOSS_FN es::simd<int32_t, 16> to_log(es::simd<float, 16> y, float step, es::simd<float, 16> die) {
    es::simd<float, 1> e1 = -step * (MOST - 1), e2 = step; e1 = es::exp2(e1); e2 = es::exp2(e2); const float least = e1[0], wider = e2[0]; es::simd<float, 16> c = es::log2(es::max(y, es::simd<float, 16>(least))) * (1.0f / step) + float(MOST); es::simd<float, 16> f = es::rndd<float, 16>(c); f = es::max(es::min(f, es::simd<float, 16>(float(MOST))), es::simd<float, 16>(1.0f));
    es::simd<float, 16> a = es::exp2(es::simd<float, 16>((f - float(MOST)) * step)), b = a * wider, p = (y - a) * es::inv(es::simd<float, 16>(b - a)); es::simd_mask<16> up = die < p; f.merge(f + 1.0f, up); f = es::min(f, es::simd<float, 16>(float(MOST)));
    es::simd_mask<16> tiny = y < least; es::simd<float, 16> z = 0.0f; es::simd_mask<16> kept = die * least < y; z.merge(1.0f, kept); f.merge(z, tiny); return es::convert<int32_t>(f);
}
template <int MOST> MOSS_FN es::simd<float, 16> from_log(es::simd<int32_t, 16> c, float step) { es::simd<float, 16> y = es::exp2(es::simd<float, 16>((es::convert<float>(c) - float(MOST)) * step)); es::simd_mask<16> none = c == 0; y.merge(0.0f, none); return y; }
template <bool EIGHT> sycl::event adam(sycl::queue& q, float* w, const float* g, int N, int R, void* m, void* v, float* top, Adam a, int used, int part, int own, uint32_t seed) {
    const float fix1 = 1.0f / (1.0f - std::pow(a.b1, float(a.step))), fix2 = 1.0f / std::sqrt(1.0f - std::pow(a.b2, float(a.step))); const int GR = R / 16;
    return launch<1, 0>(q, size_t(N / 16) * GR, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t id = it.get_global_linear_id(); const int n0 = int(id / GR) * 16, r0 = int(id % GR) * 16; es::simd<float, 2> tops = 0.0f; if constexpr (EIGHT) tops = es::block_load<float, 2>(top + id * 2, es::properties{es::alignment<4>}); const float tm = tops[0], tv = tops[1];
        es::simd<float, 256> M, V; es::simd<int, 16> rank(r0, 1); es::simd<float, 16> most1 = 0.0f, most2 = 0.0f;
        for (int n = 0; n < 16; n++) { const size_t at = id * 256 + n * 16; es::simd<float, 16> x, y, d = loadf<16>(g + size_t(n0 + n) * R + r0) * a.scale;
            if constexpr (EIGHT) { es::simd<int8_t, 16> c = es::block_load<int8_t, 16>(static_cast<int8_t*>(m) + at, es::properties{es::alignment<16>}); es::simd<int32_t, 16> i = es::convert<int32_t>(c), s = es::abs(i); x = from_log<127>(s, STEP_M) * tm; es::simd_mask<16> below = i < 0; x.merge(-x, below);
                es::simd<uint8_t, 16> u = es::block_load<uint8_t, 16>(static_cast<uint8_t*>(v) + at, es::properties{es::alignment<16>}); y = from_log<255>(es::simd<int32_t, 16>(es::convert<int32_t>(u)), STEP_V) * tv; y *= y; }
            else { x = loadf<16>(static_cast<float*>(m) + at); y = loadf<16>(static_cast<float*>(v) + at); }
            es::simd_mask<16> may = rank < used; if (part) { const int mine = (n0 + n) / part; may &= rank >= mine * own; may &= rank < (mine + 1) * own; } es::simd_mask<16> not_ = !may; d.merge(0.0f, not_);
            x = x * a.b1 + d * (1.0f - a.b1); y = y * a.b2 + d * d * (1.0f - a.b2); es::simd<float, 16> root = es::sqrt(y), old = loadf<16>(w + size_t(n0 + n) * R + r0), to = old * (1.0f - a.lr * a.decay) - x * fix1 * a.lr * es::inv(es::simd<float, 16>(root * fix2 + a.eps)); to.merge(old, not_); storef<16>(w + size_t(n0 + n) * R + r0, to);
            if constexpr (EIGHT) { M.template select<16, 1>(n * 16) = x; V.template select<16, 1>(n * 16) = root; most1 = es::max(most1, es::abs(x)); most2 = es::max(most2, root); } else { storef<16>(static_cast<float*>(m) + at, x); storef<16>(static_cast<float*>(v) + at, y); } }
        if constexpr (EIGHT) { tops[0] = es::hmax<float>(most1); tops[1] = es::hmax<float>(most2); const float n1 = tops[0], n2 = tops[1], i1 = n1 > 0 ? 1.0f / n1 : 0.0f, i2 = n2 > 0 ? 1.0f / n2 : 0.0f; es::block_store<float, 2>(top + id * 2, tops, es::properties{es::alignment<4>}); es::simd<uint32_t, 16> lane(0u, 1u);
            for (int n = 0; n < 16; n++) { const size_t at = id * 256 + n * 16; es::simd<float, 16> x = M.template select<16, 1>(n * 16), y = V.template select<16, 1>(n * 16); es::simd<uint32_t, 16> key = (lane + uint32_t(at)) * 2654435761u + seed; es::simd<int32_t, 16> c = to_log<127>(es::simd<float, 16>(es::abs(x) * i1), STEP_M, lot(key)), u = to_log<255>(es::simd<float, 16>(y * i2), STEP_V, lot(key ^ 0x9e3779b9u)); es::simd_mask<16> below = x < 0.0f; c.merge(-c, below);
                es::block_store<int8_t, 16>(static_cast<int8_t*>(m) + at, es::simd<int8_t, 16>(es::convert<int8_t>(c)), es::properties{es::alignment<16>}); es::block_store<uint8_t, 16>(static_cast<uint8_t*>(v) + at, es::simd<uint8_t, 16>(es::convert<uint8_t>(u)), es::properties{es::alignment<16>}); } }
    });
}
// out[k] = the sum of the squares of g[4096 k ..]
inline sycl::event squares(sycl::queue& q, const float* g, size_t n, float* out) {
    return launch<1, 0>(q, (n + 4095) / 4096, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), end = std::min(n, (id + 1) * 4096); es::simd<float, 16> s = 0.0f; for (size_t i = id * 4096; i < end; i += 16) { es::simd<float, 16> v = loadf<16>(g + i); s += v * v; } es::simd<float, 1> o = es::reduce<float>(s, std::plus<>()); es::block_store<float, 1>(out + id, o, es::properties{es::alignment<4>}); });
}
} // namespace b4a::train
