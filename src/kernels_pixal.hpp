// Kernels for Pixal3D: heads with 3D positions, a small attention to five rows, convolutions over voxels of which only some exist, and the picture reader's small parts.
// The int8 matrices and the attention are MOSS-Image's (kernels_moss.hpp). The networks follow TencentARC/Pixal3D and microsoft/TRELLIS.2 (MIT); the kernels are our own.
#pragma once
#include "vae_flux2.hpp"

namespace b4a::pixal {
using namespace b4a::moss;
constexpr int W3 = 1536, H3 = 12, F3 = 8192;  // the transformers' width, heads of 128 channels, and feed-forward
MOSS_FN es::simd<int, 16> loadi(const int* p) { return es::block_load<int, 16>(p, es::properties{es::alignment<4>}); }
MOSS_FN void store16(half* p, es::simd<half, 16> v) { es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, 8>(v.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); }

// Queries, keys and values of T tokens from t0 on, in attention()'s layout. y: [T][q, k, v][H][D]. D is 128, or 64 with the upper half of every head left empty.
// NORM: q and k are normalized per head; then qw and kw, [H][128], hold their factors (the queries' with 1 / sqrt(128)). Otherwise only 1 / sqrt(D) is applied.
// SPLIT: channel c turns together with c + D / 2, otherwise with its neighbour c ^ 1. rope: [token][cos of 64, sin of 64]
template <int H, int D, bool NORM, bool SPLIT> sycl::event heads_at(sycl::queue& q, const half* y, const float* bias, const float* qw, const float* kw, const float* rope, int t0, int T, int PS, half* qs, half* ks, bf16* vs) {
    return launch<1, 0>(q, size_t(H) * (T / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), h = id / (T / 16), r0 = id % (T / 16) * 16; const size_t plane = size_t(PS) * HD; es::simd<uint32_t, 64> i(0u, 1u), step = (i >> 3) * 256u, in = i & 7u;
        auto fetch = [&](const half* p, const float* b) SYCL_ESIMD_FUNCTION -> es::simd<float, 128> { es::simd<float, 128> v = 0.0f; v.template select<64, 1>(0) = es::convert<float>(loadh<64>(p)) + loadf<64>(b); if constexpr (D == 128) v.template select<64, 1>(64) = es::convert<float>(loadh<64>(p + 64)) + loadf<64>(b + 64); return v; };
        auto turn = [&](const half* p, const float* b, const float* w, int t, bool query) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, 64> { es::simd<float, 128> v = fetch(p, b);
            if constexpr (NORM) { es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-12f; m = es::rsqrt(m); const float r = m[0]; v *= r; v.template select<64, 1>(0) *= loadf<64>(w + h * HD); v.template select<64, 1>(64) *= loadf<64>(w + h * HD + 64); } else if (query) v *= D == 64 ? 0.125f : 0.08838834764831845f;
            es::simd<float, 64> co = loadf<64>(rope + size_t(t) * 128), si = loadf<64>(rope + size_t(t) * 128 + 64), a, c;
            if constexpr (!SPLIT) { a = v.template select<64, 2>(0); c = v.template select<64, 2>(1); } else if constexpr (D == 128) { a = v.template select<64, 1>(0); c = v.template select<64, 1>(64); } else { a = 0.0f; c = 0.0f; a.template select<32, 1>(0) = v.template select<32, 1>(0); c.template select<32, 1>(0) = v.template select<32, 1>(32); }
            v.template select<64, 1>(0) = a * co - c * si; v.template select<64, 1>(64) = c * co + a * si; es::simd<half, 128> o = es::convert<half>(v); return o.template bit_cast_view<uint32_t>(); };
        for (int k = 0; k < 16; k++) { const int t = t0 + r0 + k; const half* p = y + size_t(r0 + k) * 3 * H * D + h * D; const uint32_t r = uint32_t(t & 7);
            scatter64(reinterpret_cast<uint32_t*>(qs + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + r * 32u + in * 4u), turn(p, bias + h * D, qw, t, true));
            scatter64(reinterpret_cast<uint32_t*>(ks + h * plane + size_t(t / 8) * 8 * HD), es::simd<uint32_t, 64>(step + in * 32u + r * 4u), turn(p + H * D, bias + H * D + h * D, kw, t, false)); }
        for (int k = 0; k < 16; k += 2) { es::simd<bf16, 256> z;
#pragma unroll
            for (int e = 0; e < 2; e++) { es::simd<float, 128> v = fetch(y + size_t(r0 + k + e) * 3 * H * D + 2 * H * D + h * D, bias + 2 * H * D + h * D); z.template select<128, 2>(e) = es::convert<bf16>(v); }
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(vs + h * plane + size_t(t0 + r0) * HD); es::simd<uint32_t, 64> at = step + uint32_t(k / 2 * 32) + in * 4u;
            scatter64(to, at, es::simd<uint32_t, 64>(d.template select<64, 1>(0))); scatter64(to, es::simd<uint32_t, 64>(at + 2048u), es::simd<uint32_t, 64>(d.template select<64, 1>(64))); }
    });
}
// Every token asks the same five rows, the pictures' summary. y: [T][W3], the queries without bias. kv: [5][keys, normalized and scaled; values][W3]. out: [T][W3]
constexpr int SUMMARY = 5;
inline sycl::event ask(sycl::queue& q, const half* y, const float* bias, const float* qw, const float* kv, int T, half* out) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int t = int(it.get_global_linear_id());
        for (int h = 0; h < H3; h++) { const int c = h * HD; const half* p = y + size_t(t) * W3 + c; es::simd<float, 128> v; v.template select<64, 1>(0) = es::convert<float>(loadh<64>(p)) + loadf<64>(bias + c); v.template select<64, 1>(64) = es::convert<float>(loadh<64>(p + 64)) + loadf<64>(bias + c + 64);
            es::simd<float, 1> m = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>()) * (1.0f / HD) + 1e-12f; m = es::rsqrt(m); const float r = m[0]; v *= r; v.template select<64, 1>(0) *= loadf<64>(qw + c); v.template select<64, 1>(64) *= loadf<64>(qw + c + 64);
            es::simd<float, 8> s = -1e30f;
#pragma unroll
            for (int k = 0; k < SUMMARY; k++) { es::simd<float, 64> d = v.template select<64, 1>(0) * loadf<64>(kv + k * 2 * W3 + c); d += v.template select<64, 1>(64) * loadf<64>(kv + k * 2 * W3 + c + 64); s[k] = es::reduce<float>(d, std::plus<>()); }
            const float top = es::hmax<float>(s); s = es::exp(es::max(es::simd<float, 8>(s - top), es::simd<float, 8>(-80.0f))); s.template select<3, 1>(5) = 0.0f; const float sum = es::reduce<float>(s, std::plus<>()); es::simd<float, 1> one = es::inv(es::simd<float, 1>(sum)); const float f = one[0]; s *= f;
            v = 0.0f;
#pragma unroll
            for (int k = 0; k < SUMMARY; k++) { const float w = s[k]; v.template select<64, 1>(0) += loadf<64>(kv + (k * 2 + 1) * W3 + c) * w; v.template select<64, 1>(64) += loadf<64>(kv + (k * 2 + 1) * W3 + c + 64) * w; }
            storeh64(out + size_t(t) * W3 + c, es::convert<half>(es::simd<float, 64>(v.template select<64, 1>(0)))); storeh64(out + size_t(t) * W3 + c + 64, es::convert<half>(es::simd<float, 64>(v.template select<64, 1>(64)))); } });
}

// ---- Fp16 rows [token][C], C a multiple of 16.
// b = curve((a - mean) / deviation * mul + add). mul and add may be missing. SILU: x / (1 + exp(-x)).
template <bool NORM, bool SILU> sycl::event smooth(sycl::queue& q, const half* a, const float* mul, const float* add, float eps, int C, int T, half* b) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); const half* A = a + t * C; float mean = 0.0f, r = 1.0f;
        if constexpr (NORM) { es::simd<float, 16> s = 0.0f, d = 0.0f; for (int c = 0; c < C; c += 16) s += es::convert<float>(loadh<16>(A + c)); mean = es::reduce<float>(s, std::plus<>()) / C; for (int c = 0; c < C; c += 16) { es::simd<float, 16> v = es::convert<float>(loadh<16>(A + c)) - mean; d += v * v; } es::simd<float, 1> m = es::reduce<float>(d, std::plus<>()) / C + eps; m = es::rsqrt(m); r = m[0]; }
        for (int c = 0; c < C; c += 16) { es::simd<float, 16> v = es::convert<float>(loadh<16>(A + c)); if constexpr (NORM) { v = (v - mean) * r; if (mul) v *= loadf<16>(mul + c); if (add) v += loadf<16>(add + c); }
            if constexpr (SILU) { es::simd<float, 16> e = es::exp(es::max(es::min(es::simd<float, 16>(-v), es::simd<float, 16>(80.0f)), es::simd<float, 16>(-80.0f))); v *= es::inv(es::simd<float, 16>(e + 1.0f)); }
            store16(b + t * C + c, es::convert<half>(v)); } });
}
// a = a (1 + erf(a / sqrt 2)) / 2, the exact form of GELU; erf by Abramowitz and Stegun's 7.1.26, good to 1.5e-7.
inline sycl::event gelu(sycl::queue& q, half* a, size_t n) {
    return launch<1, 0>(q, n / 256, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { half* p = a + it.get_global_linear_id() * 256;
        for (int c = 0; c < 256; c += 64) { es::simd<float, 64> v = es::convert<float>(loadh<64>(p + c)), x = es::abs(v) * 0.7071067811865476f, t = es::inv(es::simd<float, 64>(x * 0.3275911f + 1.0f)), y = t * 1.061405429f - 1.453152027f; y = y * t + 1.421413741f; y = y * t - 0.284496736f; y = y * t + 0.254829592f;
            y = 1.0f - y * t * es::exp(es::max(es::simd<float, 64>(-x * x), es::simd<float, 64>(-80.0f))); y.merge(es::simd<float, 64>(-y), v < 0.0f); storeh64(p + c, es::convert<half>(es::simd<float, 64>(v * (y + 1.0f) * 0.5f))); } });
}
// c = a + b
inline sycl::event join(sycl::queue& q, const half* a, const half* b, int C, int T, half* c) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id() * C; for (int k = 0; k < C; k += 16) store16(c + t + k, es::convert<half>(es::simd<float, 16>(es::convert<float>(loadh<16>(a + t + k)) + es::convert<float>(loadh<16>(b + t + k))))); });
}
// A child voxel takes over an eighth of its parent's channels, each four times: a[i][c] += x[parent[i]][sub[i] C / 8 + c / 4], C the parent's channels; a has C / 2.
inline sycl::event inherit(sycl::queue& q, const half* x, const int* parent, const int* sub, int C, int T, half* a) {
    return launch<1, 0>(q, size_t(T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_global_linear_id(); const int p = es::block_load<int, 1>(parent + t, es::properties{es::alignment<4>})[0], s = es::block_load<int, 1>(sub + t, es::properties{es::alignment<4>})[0]; const half* X = x + size_t(p) * C + s * (C / 8);
        for (int c = 0; c < C / 8; c += 16) { es::simd<half, 16> v = loadh<16>(X + c);
#pragma unroll
            for (int k = 0; k < 4; k++) { es::simd<half, 4> f = v.template select<4, 1>(k * 4); es::simd<half, 16> u = f.template replicate_vs_w_hs<4, 1, 4, 0>(0); half* to = a + t * (C / 2) + c * 4 + k * 16; store16(to, es::convert<half>(es::simd<float, 16>(es::convert<float>(u) + es::convert<float>(loadh<16>(to))))); } } });
}

// ---- A convolution of 3 x 3 x 3 over voxels of which only some exist. x: [voxel][C]; one row of it, `none`, is all zeros. near: [place][voxel], the rows of the 27 neighbours, or none;
// a list of ROW numbers per place. w: [n / 8][place][k / 16][pair][n % 8][2]. Slot i works on voxel who[i] and writes row to[i] of out; without the lists, i. A negative who leaves the slot out.
// One thread makes 32 channels of 16 voxels. T is a multiple of 16. N 32s, C 16s.
inline sycl::event surround(sycl::queue& q, const half* w, const float* bias, const half* x, const int* beside, int ROW, int none, const int* who, const int* to, int C, int N, int T, half* out) {
    if (C % 16 || N % 32 || T % 16) throw std::runtime_error("a convolution of this size has no kernel");
    const int GT = T / 16;
    return launch<1, 0>(q, size_t(N / 32) * GT, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), n0 = id / GT * 32, t0 = id % GT * 16; es::simd<float, 512> acc = 0.0f; es::simd<int, 16> v(t0, 1); if (who) v = loadi(who + t0); es::simd_mask<16> off = v < 0; v.merge(0, off); const half* W = w + size_t(n0) * 27 * C;
        for (int s = 0; s < 27; s++) { es::simd<int, 16> r; if (who) { es::simd<uint32_t, 16> at = es::convert<uint32_t>(v) * 4u; r = es::gather<int, 16>(beside + size_t(s) * ROW, at); r.merge(none, off); } else r = loadi(beside + size_t(s) * ROW + t0);
            es::simd_mask<16> gone = r == none; if (gone.all()) continue;
            for (int k = 0; k < C; k += 16) { es::simd<half, 256> b;
#pragma unroll
                for (int t = 0; t < 16; t++) { const int row = r[t]; b.template select<16, 1>(t * 16) = loadh<16>(x + size_t(row) * C + k); }
#pragma unroll
                for (int g = 0; g < 4; g++) { es::simd<half, 128> a = loadh<128>(W + (size_t(g) * 27 * C + s * C + k) * 8);
#pragma unroll
                    for (int h = 0; h < 2; h++) acc.template select<64, 1>(g * 128 + h * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(g * 128 + h * 64)), a, es::simd<half, 128>(b.template select<128, 1>(h * 128))); } } }
        es::simd<float, 32> bi = loadf<32>(bias + n0); es::simd<int, 16> o(t0, 1); if (to) o = loadi(to + t0);
#pragma unroll
        for (int t = 0; t < 16; t++) { if (off[t]) continue; const int row = o[t]; es::simd<float, 32> y;
#pragma unroll
            for (int g = 0; g < 4; g++) y.template select<8, 1>(g * 8) = acc.template select<8, 1>(g * 128 + t * 8);
            y += bi; es::simd<half, 32> h = es::convert<half>(y); es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(out + size_t(row) * N + n0), es::simd<uint32_t, 16>(h.template bit_cast_view<uint32_t>()), es::properties{es::alignment<4>}); }
    });
}

// ---- For the guide of the upsampler: a border that repeats the row and column next to the edge ("reflect").
inline sycl::event mirror_border(sycl::queue& q, Picture a) {
    const size_t R = a.row(), P = a.plane(); half* p = a.p; const int H = a.h, W = a.w; const auto one = [&](int part) { return launch<1, 0>(q, size_t(a.c / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { half* c = p + it.get_global_linear_id() * P;
        if (part) { for (int y = 0; y < H; y++) { half* r = c + size_t(y + 1) * R; store16(r, loadh<16>(r + 32)); store16(r + size_t(W + 1) * 16, loadh<16>(r + size_t(W - 1) * 16)); } }
        else for (size_t x = 0; x < R; x += 16) { store16(c + x, loadh<16>(c + 2 * R + x)); store16(c + size_t(H + 1) * R + x, loadh<16>(c + size_t(H - 1) * R + x)); } }); };
    one(1); return one(0);
}
} // namespace b4a::pixal
