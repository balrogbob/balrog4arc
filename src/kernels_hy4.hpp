// The kernels of Hy4 Flash: four residual streams that every layer mixes anew for each token (hyper-connections), attention over compressed rows (MLA) with a
// window of 512 tokens or an index of the 2048 best, an n-gram memory in 4 layers, and 512 experts in a layer, 16 of which run per token.
// Reference: Strata's engine/src/hy4flash/cpu/hy4_cpu.cpp (MIT); these kernels are our own. n: tokens, t: token, h: head, p: position.
// Passes are of 1 token, or of a multiple of 16; the caller fills up the last ones.
#pragma once
#include "kernels_expert.hpp"
#include "kernels_nemo.hpp"
#include "kernels_tq.hpp"
namespace b4a::hy4 {
constexpr int E = 3072, STREAMS = 4, WIDE = E * STREAMS, LATENT = 512, ROPE = 64, ROW = LATENT + ROPE, HD = 256, NOPE = HD - ROPE, QR = 1024, SWA = 512;
constexpr int IH = 16, ID = 128, TOPG = 511, GROUPS = 512, SWA_GROUPS = 132;  // rows are looked at in groups of 4: those of the index, and the token's own
constexpr int EXPERTS = 512, USED = 16, LAT = 1536, GRAM = 1536; constexpr float EPS = 1e-5f, HC_EPS = 1e-6f, HC_MAG = 2.0f, GRAM_EPS = 1.1920929e-7f, EXPERT_SCALE = 3.998f, LIMIT = 10.0f;
using nemo::put; using nemo::per_token; using nemo::Sums; using nemo::Out;

// ---- Streams, x: [t][stream][E].
// How much of each stream a layer reads (4) and what it writes back to each (4), from all four streams. o: [t][8]. C: 8, or 4 for the output's reading.
template <int C> void mix(sycl::queue& q, int n, const float* x, const float* fn, const float* scale, const float* base, float* o) {
    constexpr int WG = WIDE / 16, G = WG / 16; q.submit([&](sycl::handler& hd) { sycl::local_accessor<float, 1> m(size_t(G) * (C + 1), hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), me = it.get_local_linear_id(); const size_t t = it.get_group_linear_id(); float v[16], s = 0; _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, x + t * WIDE + b * 256 + r * 16); s += v[r] * v[r]; }
        s = sum_sg(sg, s); if (sg.get_local_linear_id() == 0) m[b] = s;
        for (int c = 0; c < C; c++) { float d = 0; const float* f = fn + size_t(c) * WIDE + b * 256; _Pragma("unroll") for (int r = 0; r < 16; r++) d += v[r] * blk1(sg, f + r * 16); d = sum_sg(sg, d); if (sg.get_local_linear_id() == 0) m[(c + 1) * G + b] = d; }
        sycl::group_barrier(it.get_group()); if (me >= C) return; float all = 0, d = 0; for (int i = 0; i < G; i++) { all += m[i]; d += m[(me + 1) * G + i]; }
        const float z = sigmoid(d * sycl::rsqrt(all / WIDE + EPS) * scale[me / 4] + base[me]); o[t * 8 + me] = (me < 4 ? z : HC_MAG * z) + HC_EPS; }); });
}
// The streams put together by w, RMS norm, weights.
inline void read(sycl::queue& q, int n, const float* x, const float* w, const float* norm, Out o) {
    per_token<E>(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); const float* from = x + t * WIDE + b * 128; const float a[4] = {w[t * 8], w[t * 8 + 1], w[t * 8 + 2], w[t * 8 + 3]}; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = a[0] * blk1(sg, from + r * 16) + a[1] * blk1(sg, from + E + r * 16) + a[2] * blk1(sg, from + 2 * E + r * 16) + a[3] * blk1(sg, from + 3 * E + r * 16); s += v[r] * v[r]; }
        sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16);
        if (o.a.q) m_quant<E, false>(sg, ln, v, t, b, o.a); if (o.h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.h + t * E + b * 128 + r * 16, half(v[r])); });
}
// Every stream gets its share of the normalized u (+ u2, if given).
inline void write(sycl::queue& q, int n, float* x, const float* w, const float* u, const float* u2, const float* norm) {
    per_token<E>(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 128; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, u + at + r * 16); if (u2) v[r] += blk1(sg, u2 + at + r * 16); s += v[r] * v[r]; } sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS);
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16);
        for (int i = 0; i < STREAMS; i++) { float* to = x + t * WIDE + i * E + b * 128; const float a = w[t * 8 + 4 + i]; _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, to + r * 16, blk1(sg, to + r * 16) + a * v[r]); } });
}
// The n-gram memory for stream i: a value, weighted by how well the stream and a key fit, plus a fixed weight. ok: [t], 0 for tokens that have no n-gram.
struct Gram { const float *key_bias, *key_norm, *query_norm, *scale, *value_bias, *gamma; };
inline void remember(sycl::queue& q, int n, int i, float* x, const float* key, const float* value, Gram g, const float* ok) {
    per_token<E>(q, n, 4, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), c = b * 128; const size_t t = it.get_group_linear_id(); if (ok[t] == 0) return; float* to = x + t * WIDE + i * E + c; float v[8], z[8], s[4] = {};
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int o = r * 16; const float k = blk1(sg, key + t * E + c + o) + blk1(sg, g.key_bias + c + o); z[r] = blk1(sg, to + o); v[r] = blk1(sg, value + t * E + c + o) + blk1(sg, g.value_bias + c + o); s[0] += k * k; s[1] += z[r] * z[r]; s[2] += v[r] * v[r]; s[3] += k * blk1(sg, g.key_norm + c + o) * z[r] * blk1(sg, g.query_norm + c + o); }
        for (int k = 0; k < 4; k++) sums.give(it, k, s[k]); sycl::group_barrier(it.get_group()); const float d = sums.take(3) * sycl::rsqrt(sums.take(0) / E + GRAM_EPS) * sycl::rsqrt(sums.take(1) / E + GRAM_EPS) / sycl::sqrt(float(E)), f = sycl::rsqrt(sums.take(2) / E + GRAM_EPS), root = sycl::sqrt(sycl::fmax(sycl::fabs(d), 1e-6f)), a = sigmoid(d < 0 ? -root : root);
        _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, to + r * 16, z[r] + v[r] * f * blk1(sg, g.gamma + c + r * 16) * (a + blk1(sg, g.scale + c + r * 16))); });
}
template <int K> void norm(sycl::queue& q, int n, const float* x, const float* w, ActM o, half* h) {  // RMS norm of K values
    static_assert(K % 128 == 0 && K <= 2048); q.parallel_for(sycl::nd_range<1>(size_t(n) * (K / 8), K / 8), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(); float v[8], s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, x + t * K + b * 128 + r * 16); s += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / K + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, w + b * 128 + r * 16); if constexpr (K % 256 == 0) if (o.q) m_quant<K, false>(sg, sg.get_local_linear_id(), v, t, b, o); if (h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, h + t * K + b * 128 + r * 16, half(v[r])); });
}
// Turns pair d / 2 of 64 values for position p. other: the pair's other value.
// Positions: [token][3], for a text token three times the same, for a piece of an image its time, row and column. Each pair of values follows one of them.
struct At { const int* p; int style; int of(int token, int d) const { const int i = d / 2; return p[size_t(token) * 3 + (style ? (i < 30 ? i % 3 : 0) : i < 24 ? 1 + i % 2 : 0)]; } };  // style: 1 Hy4, 0 Ling
inline float turned(float v, float other, int d, int p, float log_base) { const float a = float(p) * sycl::exp(-float(d & ~1) / ROPE * log_base), c = sycl::cos(a), s = sycl::sin(a); return d & 1 ? other * s + v * c : v * c - other * s; }

// ---- Attention. A cache row is 512 compressed values and the turned 64 of the shared key, as 16-bit floats. Heads never see their keys: each one's question is
// taken through the matrix that would have made them (its transpose), so that it can be compared with the rows as they are. Values likewise: the rows are blended first.
// rows: how many the cache has. Windowed layers use it as a ring.
// BITS: 16, or 4, 3 or 2 for the 512 values, which are mixed first, while the 64 take 8 bits (kernels_tq.hpp: store_pieces). The matrices that make the questions and
// the values must then be mixed as well: the engines do it while loading them.
template <int BITS = 16> void keep(sycl::queue& q, int n, int p0, int rows, const float* x, const float* norm, float log_base, At at, half* cache, float eps = EPS) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); const float* from = x + t * ROW; half* to = cache + size_t((p0 + int(t)) % rows) * ROW; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, from + b * 128 + r * 16); s += v[r] * v[r]; } const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / LATENT + eps);
        if constexpr (BITS != 16) { uint8_t* row = reinterpret_cast<uint8_t*>(cache) + size_t((p0 + int(t)) % rows) * mla_bytes(BITS); half* scale = reinterpret_cast<half*>(row + 64 * BITS + 64); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16); tq_mix<8>(sg, v, false); const float s4 = store_pieces<BITS>(sg, v, reinterpret_cast<uint32_t*>(row + b * 16 * BITS)); if (ln == 0) scale[b] = half(s4);
            const int d = b * 16 + ln; const float y = turned(from[LATENT + d], from[LATENT + (d ^ 1)], d, at.of(p0 + int(t), d), log_base), m = float(half(sycl::reduce_over_group(it.get_group(), sycl::fabs(y), sycl::maximum<float>()) * (1.0f / 127.0f))); reinterpret_cast<int8_t*>(row + 64 * BITS)[d] = int8_t(sycl::clamp(m > 0 ? sycl::rint(y / m) : 0.0f, -127.0f, 127.0f)); if (d == 0) scale[4] = half(m); return; }
        _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, to + b * 128 + r * 16, half(v[r] * f * blk1(sg, norm + b * 128 + r * 16)));
        const int d = b * 16 + ln; const float y = turned(from[LATENT + d], from[LATENT + (d ^ 1)], d, at.of(p0 + int(t), d), log_base); to[LATENT + d] = half(y); });
}
// Questions, x: [t][H][NP + 64]. nope: their first NP values for `question`, [t][H][NP]. scale: 1 / sqrt(NP + 64). ask: what the matrix unit compares with the rows,
// [t][8 heads][288 pairs of values][head][2], of which this writes the last 32 pairs.
template <int NP = NOPE> void split(sycl::queue& q, int n, int H, int p0, const float* x, float log_base, At at, half* nope, half* ask, float scale = 1.0f / 16) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / H; const int h = int(id % H), ln = sg.get_local_linear_id(); const float* from = x + id * (NP + ROPE); _Pragma("unroll") for (int r = 0; r < NP / 16; r++) put(sg, nope + id * NP + r * 16, half(blk1(sg, from + r * 16)));
        half* to = ask + (t * (H / 8) + h / 8) * ROW * 8; for (int r = 0; r < ROPE / 16; r++) { const int d = r * 16 + ln; to[size_t((LATENT + d) / 2) * 16 + h % 8 * 2 + d % 2] = half(turned(from[NP + d], from[NP + (d ^ 1)], d, at.of(p0 + int(t), d), log_base) * scale); } });
}
// The matrices of the heads, one after the other: [head][8 rows][16 columns][pair][row][2], as ink::half_pack makes them. LATENT rows of NP columns for the
// questions, V rows of LATENT for the values. C: groups of 8 rows per thread.
template <int C, int NP = NOPE> void question(sycl::queue& q, int n, int H, const half* w, const half* x, half* ask, float scale = 1.0f / 16) {
    constexpr int R = LATENT / 8 / C; const int B = (n + 7) / 8, HG = H / 8; q.parallel_for(sycl::nd_range<1>(size_t(B) * HG * R, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), r0 = id % R * C, hg = id / R % HG, b = id / R / HG; es::properties a4{es::alignment<4>};
        for (int r = r0; r < r0 + C; r++) { es::simd<half, 512> o;  // [token][4 pairs][head][2]
            for (int h = 0; h < 8; h++) { const half *m = w + (size_t(hg * 8 + h) * LATENT + r * 8) * NP, *xt = x + (size_t(b) * 8 * H + hg * 8 + h) * NP; es::simd<float, 64> acc = 0.0f;
                for (int s = 0; s < NP / 16; s++) { es::simd<uint32_t, 64> wv = ld<64>(m + s * 128), xv;
#pragma unroll
                    for (int t = 0; t < 8; t++) xv.template select<8, 1>(t * 8) = ld<8>(xt + size_t(t) * H * NP + s * 16);
                    acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(wv.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); }
                es::simd<half, 64> y = es::convert<half>(es::simd<float, 64>(acc * scale));
#pragma unroll
                for (int t = 0; t < 8; t++) { es::simd<half, 8> two = y.template select<8, 1>(t * 8); es::simd<uint32_t, 4> pair = two.template bit_cast_view<uint32_t>(); auto ow = o.template bit_cast_view<uint32_t>(); ow.template select<4, 8>(t * 32 + h) = pair; } }
#pragma unroll
            for (int t = 0; t < 8; t++) if (b * 8 + t < n) es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(ask + (size_t(b * 8 + t) * HG + hg) * ROW * 8 + size_t(r) * 64), es::simd<uint32_t, 32>(o.template bit_cast_view<uint32_t>().template select<32, 1>(t * 32)), a4); } });
}
template <int C, int V = HD> void values(sycl::queue& q, int n, int H, const half* w, const half* x, float* y) {
    constexpr int R = V / 8 / C; const int B = (n + 7) / 8; q.parallel_for(sycl::nd_range<1>(size_t(B) * H * R, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), r0 = id % R * C, h = id / R % H, b = id / R / H; es::properties a4{es::alignment<4>};
        for (int r = r0; r < r0 + C; r++) { const half *m = w + (size_t(h) * V + r * 8) * LATENT, *xt = x + (size_t(b) * 8 * H + h) * LATENT; es::simd<float, 64> acc = 0.0f;
            for (int s = 0; s < LATENT / 16; s++) { es::simd<uint32_t, 64> wv = ld<64>(m + s * 128), xv;
#pragma unroll
                for (int t = 0; t < 8; t++) xv.template select<8, 1>(t * 8) = ld<8>(xt + size_t(t) * H * LATENT + s * 16);
                acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(wv.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); }
#pragma unroll
            for (int t = 0; t < 8; t++) if (b * 8 + t < n) es::block_store<float, 8>(y + (size_t(b * 8 + t) * H + h) * V + r * 8, es::simd<float, 8>(acc.template select<8, 1>(t * 8)), a4); } });
}
// Which groups of 4 rows a token looks at: list [t][G], -1 for none, by position / 4. This one: the window, or all.
inline void near_groups(sycl::queue& q, int n, int G, int p0, int window, int* list) {
    q.parallel_for(sycl::range<1>(size_t(n) * G), [=](sycl::id<1> i) { const int p = p0 + int(i / G), g = std::max(0, p - window + 1) / 4 + int(i % G); list[i] = g <= p / 4 ? g : -1; });
}
// question . row for the listed groups, G of them, a multiple of 4. s: [t][H][G * 4]. Z threads share the work of 8 heads.
template <int BITS = 16> void weigh(sycl::queue& q, int n, int H, int G, int Z, int p0, int window, int rows, const half* ask, const int* list, const half* cache, float* s) {
    const int HG = H / 8, C = (G / 2 + Z - 1) / Z; q.parallel_for(sycl::nd_range<1>(size_t(n) * HG * Z, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / (HG * Z); const int z = int(id % Z), hg = int(id / Z % HG), p = p0 + int(t); const half* a = ask + (t * HG + hg) * ROW * 8; es::properties a4{es::alignment<4>};
        for (int c = z * C; c < std::min(G / 2, (z + 1) * C); c++) { es::simd<int, 2> g = es::block_load<int, 2>(list + t * G + c * 2, a4); es::simd<float, 64> acc = 0.0f; const int g0 = g[0], g1 = g[1];
            if constexpr (BITS != 16) { if (g0 >= 0 || g1 >= 0) { const uint8_t *c0 = reinterpret_cast<const uint8_t*>(cache) + size_t(std::max(g0, 0) * 4 % rows) * mla_bytes(BITS), *c1 = reinterpret_cast<const uint8_t*>(cache) + size_t(std::max(g1, 0) * 4 % rows) * mla_bytes(BITS);
                eight_rows<BITS>([=](int r) SYCL_ESIMD_FUNCTION { return (r < 4 ? c0 : c1) + (r & 3) * mla_bytes(BITS); }, [&](int d, es::simd<uint32_t, 64> xv) SYCL_ESIMD_FUNCTION { { es::simd<uint32_t, 64> av = ld<64>(a + d * 128); acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(av.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); } }); } }
            else if (g0 >= 0 || g1 >= 0) { const half *c0 = cache + size_t(std::max(g0, 0) * 4 % rows) * ROW, *c1 = cache + size_t(std::max(g1, 0) * 4 % rows) * ROW;
                for (int d = 0; d < ROW / 32; d++) { es::simd<uint32_t, 128> aw, x; aw.template select<64, 1>(0) = ld<64>(a + d * 256); aw.template select<64, 1>(64) = ld<64>(a + d * 256 + 128);
#pragma unroll
                    for (int r = 0; r < 8; r++) { es::simd<uint32_t, 16> v = ld<16>((r < 4 ? c0 : c1) + (r & 3) * ROW + d * 32); x.template select<8, 1>(r * 8) = v.template select<8, 1>(0); x.template select<8, 1>(64 + r * 8) = v.template select<8, 1>(8); }
#pragma unroll
                    for (int k = 0; k < 2; k++) { es::simd<uint32_t, 64> av = aw.template select<64, 1>(k * 64), xv = x.template select<64, 1>(k * 64); acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(av.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); } } }
            es::simd<int, 8> at, step(0, 1); at.template select<4, 1>(0) = g0 * 4 + step.template select<4, 1>(0); at.template select<4, 1>(4) = g1 * 4 + step.template select<4, 1>(0); es::simd_mask<8> none = (at < 0) | (at > p) | (at <= p - window);
#pragma unroll
            for (int h = 0; h < 8; h++) { es::simd<float, 8> v = acc.template select<8, 8>(h); v.merge(es::simd<float, 8>(-1e30f), none); es::block_store<float, 8>(s + ((t * H + hg * 8 + h) * G + c * 2) * 4, v, a4); } } });
}
// Softmax. Every head has a fixed score of its own beside those of the rows, which takes its share and gives nothing.
inline void softmax(sycl::queue& q, int n, int H, int G, const float* s, const float* sink, half* w) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(); es::properties a4{es::alignment<4>}; const float* from = s + id * G * 4; es::simd<float, 1> sk = es::block_load<float, 1>(sink + id % H, a4); es::simd<float, 16> m = float(sk[0]), sum = 0.0f;
        for (int i = 0; i < G * 4; i += 16) m = es::max(m, es::simd<float, 16>(es::block_load<float, 16>(from + i, a4))); const float top = es::hmax<float>(m);
        for (int i = 0; i < G * 4; i += 16) { es::simd<float, 16> v = es::block_load<float, 16>(from + i, a4); sum += es::exp(es::simd<float, 16>(es::max(es::simd<float, 16>(v - top), es::simd<float, 16>(-60.0f)))); }
        es::simd<float, 1> own = es::exp(es::simd<float, 1>(std::max(float(sk[0]) - top, -60.0f))); const float inv = 1.0f / (es::reduce<float>(sum, std::plus<>()) + float(own[0]));
        for (int i = 0; i < G * 4; i += 16) { es::simd<float, 16> v = es::block_load<float, 16>(from + i, a4); es::simd<float, 16> e = es::exp(es::simd<float, 16>(es::max(es::simd<float, 16>(v - top), es::simd<float, 16>(-60.0f)))) * inv; e.merge(es::simd<float, 16>(0.0f), v < -1e29f); es::simd<half, 16> y = es::convert<half>(e); es::block_store<half, 16>(w + id * G * 4 + i, y, a4); } });
}
// The listed rows' compressed values, weighted: [t][H][512]. A thread takes 8 heads and C times 32 columns.
template <int C, int BITS = 16> void blend(sycl::queue& q, int n, int H, int G, int rows, const half* w, const int* list, const half* cache, half* out) {
    constexpr int P = LATENT / 32 / C; const int HG = H / 8; q.parallel_for(sycl::nd_range<1>(size_t(n) * HG * P, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / (HG * P); const int hg = int(id / P % HG); es::properties a4{es::alignment<4>}; const half* wt = w + (t * H + hg * 8) * G * 4;
        for (int c = int(id % P) * C; c < int(id % P + 1) * C; c++) { es::simd<float, 256> acc = 0.0f;  // [8 columns][head][column]
            for (int g = 0; g < G; g += 4) { es::simd<int, 4> gs = es::block_load<int, 4>(list + t * G + g, a4); es::simd<half, 512> v;  // [8 columns][pair of rows][column][2]
                if (int(gs[0]) < 0 && int(gs[1]) < 0 && int(gs[2]) < 0 && int(gs[3]) < 0) continue;
                if constexpr (BITS != 16) {
#pragma unroll
                    for (int e = 0; e < 2; e++) { const uint8_t *c0 = reinterpret_cast<const uint8_t*>(cache) + size_t(std::max(int(gs[e * 2]), 0) * 4 % rows) * mla_bytes(BITS), *c1 = reinterpret_cast<const uint8_t*>(cache) + size_t(std::max(int(gs[e * 2 + 1]), 0) * 4 % rows) * mla_bytes(BITS); es::simd<uint32_t, 8 * BITS> raw; es::simd<float, 8> scale; one_piece<BITS>([=](int r) SYCL_ESIMD_FUNCTION { return (r < 4 ? c0 : c1) + (r & 3) * mla_bytes(BITS); }, c, raw, scale);
#pragma unroll
                        for (int j = 0; j < 2; j++) { es::simd<half, 128> x; if (j) x = open_piece<BITS, 1>(raw, scale); else x = open_piece<BITS, 0>(raw, scale);
#pragma unroll
                            for (int r = 0; r < 8; r++)
#pragma unroll
                                for (int k = 0; k < 2; k++) v.template select<8, 2>((j * 2 + k) * 128 + (e * 4 + r / 2) * 16 + r % 2) = x.template select<8, 1>(r * 16 + k * 8); } }
                } else
#pragma unroll
                for (int r = 0; r < 16; r++) { const int gr = gs[r / 4]; es::simd<uint32_t, 16> xw = ld<16>(cache + size_t(std::max(gr, 0) * 4 % rows + r % 4) * ROW + c * 32); es::simd<half, 32> x = xw.template bit_cast_view<half>();
#pragma unroll
                    for (int k = 0; k < 4; k++) v.template select<8, 2>(k * 128 + r / 2 * 16 + r % 2) = x.template select<8, 1>(k * 8); }
                es::simd<uint32_t, 64> p;
#pragma unroll
                for (int h = 0; h < 8; h++) p.template select<8, 1>(h * 8) = ld<8>(wt + (size_t(h) * G + g) * 4);
#pragma unroll
                for (int k = 0; k < 4; k++) { es::simd<float, 64> a = acc.template select<64, 1>(k * 64); acc.template select<64, 1>(k * 64) = es::xmx::dpas<8, 8, float>(a, es::simd<half, 128>(v.template select<128, 1>(k * 128)), es::simd<half, 128>(p.template bit_cast_view<half>())); } }
#pragma unroll
            for (int h = 0; h < 8; h++) { es::simd<float, 32> y;
#pragma unroll
                for (int k = 0; k < 4; k++) y.template select<8, 1>(k * 8) = acc.template select<8, 1>(k * 64 + h * 8);
                es::simd<half, 32> o = es::convert<half>(y); es::block_store<half, 32>(out + (t * H + hg * 8 + h) * LATENT + c * 32, o, a4); } } });
}
// What the heads found, times their gates.
template <int K> void gated(sycl::queue& q, int n, const float* x, const float* gate, ActM o) { mixed_input<K>(q, n, o, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i) * sigmoid(blk1(sg, gate + i)); }); }

// ---- The index of the layers that see everything. 4 tokens become one key: their vectors, weighted by gates among the four. keys: [group][128].
// raw: gates and vectors by position, a ring of `ring` rows of [256].
inline void index_rows(sycl::queue& q, int n, int p0, int ring, const float* gate, const float* vec, float* raw) { q.parallel_for(sycl::range<1>(size_t(n) * 2 * ID), [=](sycl::id<1> i) { const int t = int(i / (2 * ID)), d = int(i % (2 * ID)); raw[size_t((p0 + t) % ring) * 2 * ID + d] = d < ID ? gate[size_t(t) * ID + d] : vec[size_t(t) * ID + d - ID]; }); }
inline void index_keys(sycl::queue& q, int g0, int count, int ring, const float* raw, const float* ape, const float* norm, float log_base, At at, half* keys) {  // groups g0 .. g0 + count - 1
    if (count <= 0) return; q.parallel_for(sycl::nd_range<1>(size_t(count) * ID, ID), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const int g = g0 + int(it.get_group_linear_id()), d = int(it.get_local_linear_id()); float a[4], v = 0, m = -1e30f, s = 0;
        for (int k = 0; k < 4; k++) { a[k] = raw[size_t((g * 4 + k) % ring) * 2 * ID + d] + ape[k * ID + d]; m = sycl::fmax(m, a[k]); } for (int k = 0; k < 4; k++) { const float e = sycl::exp(a[k] - m); s += e; v += e * raw[size_t((g * 4 + k) % ring) * 2 * ID + ID + d]; } v /= s;
        v *= sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>()) / ID + EPS) * norm[d]; const float o = sycl::select_from_group(it.get_sub_group(), v, it.get_sub_group().get_local_linear_id() ^ 1); keys[size_t(g) * ID + d] = half(d < ID - ROPE ? v : turned(v, o, d - (ID - ROPE), at.of(g * 4, d - (ID - ROPE)), log_base)); });
}
// Questions to the index, [t][8 heads][64 pairs][head][2].
inline void index_ask(sycl::queue& q, int n, int p0, const float* x, float log_base, At at, half* ask) {
    q.parallel_for(sycl::range<1>(size_t(n) * IH * ID), [=](sycl::id<1> i) { const int d = int(i % ID), h = int(i / ID % IH); const size_t t = i / (IH * ID); const float v = x[i], y = d < ID - ROPE ? v : turned(v, x[i ^ 1], d - (ID - ROPE), at.of(p0 + int(t), d - (ID - ROPE)), log_base); ask[(t * 2 + h / 8) * ID * 8 + d / 2 * 16 + h % 8 * 2 + d % 2] = half(y); });
}
// The score of every finished group before the token's own: over the heads, weight * max(0, question . key). out: [t][stride].
inline void index_score(sycl::queue& q, int n, int p0, int stride, const half* ask, const float* weight, const half* keys, float* out) {
    constexpr int CELLS = 256; const int B = ((p0 + n - 1) / 4 + CELLS - 1) / CELLS; if (B < 1) return; q.parallel_for(sycl::nd_range<1>(size_t(n) * B, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / B; const int b = int(id % B), m = (p0 + int(t)) / 4; es::properties a4{es::alignment<4>}; if (b * CELLS >= m) return;
        es::simd<float, 16> hw = es::block_load<float, 16>(weight + t * IH, a4); hw *= 0.02209708691207961f;  // 1 / sqrt(2048)
        for (int g = b * CELLS; g < std::min(m, (b + 1) * CELLS); g += 8) { es::simd<float, 8> sum = 0.0f;
#pragma unroll
            for (int hg = 0; hg < 2; hg++) { es::simd<float, 64> acc = 0.0f;
#pragma unroll
                for (int d = 0; d < 8; d++) { es::simd<uint32_t, 64> a = ld<64>(ask + ((t * 2 + hg) * ID + d * 16) * 8), x;
#pragma unroll
                    for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) = ld<8>(keys + size_t(g + r) * ID + d * 16);
                    acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(a.template bit_cast_view<half>()), es::simd<half, 128>(x.template bit_cast_view<half>())); }
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<float, 8> v = acc.template select<8, 8>(h); sum += es::max(v, es::simd<float, 8>(0.0f)) * float(hw[hg * 8 + h]); } }
            es::block_store<float, 8>(out + t * stride + g, sum, a4); } });
}
// The 511 best groups of each token, then its own. Three rounds of counting on the bits of the score, as nemo::choose. list: [t][GROUPS].
inline void index_choose(sycl::queue& q, int n, int p0, int stride, const float* sc, int* list) {
    constexpr int WG = 1024, BINS = 2048; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> bin(BINS, hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); auto grp = it.get_group(); const int me = it.get_local_linear_id(), sub = sg.get_group_linear_id(), t = int(it.get_group_linear_id()), m = (p0 + t) / 4; int* to = list + size_t(t) * GROUPS; if (me == 0) to[TOPG] = m;
        if (m <= TOPG) { if (me < TOPG) to[me] = me < m ? me : -1; return; } const float* row = sc + size_t(t) * stride;
        auto key = [=](int i) { const uint32_t f = sycl::bit_cast<uint32_t>(blk1(sg, row + i + sub * 16) + 0.0f); return f >> 31 ? ~f : f | 0x80000000u; };
        uint32_t prefix = 0; const int need = TOPG; int above = 0;
        for (int round = 0; round < 3; round++) { const int shift = round == 0 ? 21 : round == 1 ? 10 : 0, bins = round == 2 ? 1024 : 2048, done = round == 0 ? 32 : round == 1 ? 21 : 10; for (int i = me; i < BINS; i += WG) bin[i] = 0; sycl::group_barrier(grp);
            for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m && (done == 32 || k >> done == prefix)) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(bin[(k >> shift) & (bins - 1)]).fetch_add(1); }
            sycl::group_barrier(grp); int at = 0, more = 0, have = above;
            for (int hi = bins - 1; hi >= 0; hi -= WG) { const int c = bin[hi - me], before = have + sycl::exclusive_scan_over_group(grp, c, sycl::plus<int>()); const bool hit = before < need && before + c >= need; at += hit ? hi - me : 0; more += hit ? before : 0; have += sycl::reduce_over_group(grp, c, sycl::plus<int>()); }
            at = sycl::reduce_over_group(grp, at, sycl::plus<int>()); above = sycl::reduce_over_group(grp, more, sycl::plus<int>()); prefix = round == 0 ? uint32_t(at) : prefix << (round == 1 ? 11 : 10) | uint32_t(at); }
        int more = 0, same = 0; for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { more += k > prefix; same += k == prefix; } }
        int a = sycl::exclusive_scan_over_group(grp, more, sycl::plus<int>()), b = above + sycl::exclusive_scan_over_group(grp, same, sycl::plus<int>()); for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { if (k > prefix) to[a++] = i + me; else if (k == prefix) { if (b < need) to[b] = i + me; b++; } } } }); });
}

// ---- Experts.
// Picks 16 of 512 by sigmoid(score) + bias. Their shares are the plain sigmoids, made to add up to 3.998.
inline void route(sycl::queue& q, int n, const float* sc, const float* bias, int* ids, float* share) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); constexpr int R = EXPERTS / 16; float v[R], got[USED], all = 0; int id[USED];
        for (int r = 0; r < R; r++) v[r] = sigmoid(blk1(sg, sc + t * EXPERTS + r * 16)) + blk1(sg, bias + r * 16);
        for (int k = 0; k < USED; k++) { float m = -1e30f; int at = 0; for (int r = 0; r < R; r++) if (v[r] > m) { m = v[r]; at = r; } const float top = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const int best = sycl::reduce_over_group(sg, m == top ? at * 16 + ln : 1 << 20, sycl::minimum<int>()); if (best % 16 == ln) v[best / 16] = -1e30f;
            id[k] = best; got[k] = sigmoid(sc[t * EXPERTS + best]); all += got[k]; }
        ids[t * USED + ln] = id[ln]; share[t * USED + ln] = got[ln] / all * EXPERT_SCALE; });
}
// Between an expert's two matrices: silu(gate), at most 10, times up, within 10 of 0, divided by the scales at the expert's beginning. y: [job * T + t][2 * LAT], gates first.
inline void act(sycl::queue& q, int jobs, int T, const uint8_t* const* expert, const int* token, const float* y, ActM o) {
    constexpr int B = LAT / 128; q.parallel_for(sycl::nd_range<1>(size_t(jobs) * T * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), row = id / B, j = row / T; const int b = int(id % B), t = int(row % T); if (token[j * 8 + t] < 0) return; const half* sc = reinterpret_cast<const half*>(expert[j]) + b * 128; const float* g = y + row * 2 * LAT + b * 128; float v[8];
        _Pragma("unroll") for (int k = 0; k < 8; k++) v[k] = sycl::fmin(silu(blk1(sg, g + k * 16)), LIMIT) * sycl::clamp(blk1(sg, g + LAT + k * 16), -LIMIT, LIMIT) / float(blk1(sg, sc + k * 16)); m_quant<LAT, false>(sg, sg.get_local_linear_id(), v, j * 8 + t, b, o); });
}
// Every token's 16 results, weighted and added. where: [t][USED], rows of y.
inline void collect(sycl::queue& q, int n, const float* y, const int* where, const float* share, ActM o) {
    constexpr int B = LAT / 128; q.parallel_for(sycl::nd_range<1>(size_t(n) * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / B; const int b = int(id % B); float v[8] = {};
        for (int k = 0; k < USED; k++) { const int row = where[t * USED + k]; if (row < 0) continue; const float a = share[t * USED + k]; const float* p = y + size_t(row) * LAT + b * 128; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += a * blk1(sg, p + r * 16); } m_quant<LAT, false>(sg, sg.get_local_linear_id(), v, t, b, o); });
}
} // namespace b4a::hy4
