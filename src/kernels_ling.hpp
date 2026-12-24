// The kernels of Ling 3.2 Air: 35 of its 42 layers have a recurrent state (Kimi delta attention), the others attention over compressed rows as in kernels_hy4.hpp.
// Its experts' inputs pass a Hadamard transform of 128 values. Reference: Strata's engine/src/ling32/ling32_layers.cu (MIT); these kernels are our own.
#pragma once
#include "kernels_hy4.hpp"
namespace b4a::ling {
constexpr int E = 2560, H = 32, D = 128, CH = H * D, LATENT = 512, ROW = 576, NOPE = 128, QD = 192, LAT = 768, EXPERTS = 512, USED = 8, FF = 6144, STATE = CH * D, PAST = 9 * CH; constexpr float EPS = 1e-6f, EXPERT_SCALE = 2.5f;
using nemo::put; using nemo::per_token; using nemo::Sums;

// The orthonormal Hadamard transform of 128 values, 8 rows of a sub-group of 16.
inline void fold128(const sycl::sub_group& sg, float* v) {
    _Pragma("unroll") for (int h = 1; h < 8; h *= 2) _Pragma("unroll") for (int r = 0; r < 8; r++) if (!(r & h)) { const float a = v[r], b = v[r + h]; v[r] = a + b; v[r + h] = a - b; }
    const int ln = sg.get_local_linear_id(); _Pragma("unroll") for (int m = 1; m < 16; m *= 2) _Pragma("unroll") for (int r = 0; r < 8; r++) { const float o = sycl::permute_group_by_xor(sg, v[r], m); v[r] = ln & m ? o - v[r] : v[r] + o; }
    _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= 0.08838834764831845f;
}
// RMS norm of what a layer reads: for the matrix unit, transformed for the experts, and as 16-bit floats. Any may be missing.
inline void read(sycl::queue& q, int n, const float* x, const float* norm, ActM a, ActM folded, half* h) {
    per_token<E>(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); float v[8], s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, x + t * E + b * 128 + r * 16); s += v[r] * v[r]; }
        sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16);
        if (a.q) m_quant<E, false>(sg, ln, v, t, b, a); if (h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, h + t * E + b * 128 + r * 16, half(v[r])); if (folded.q) { fold128(sg, v); m_quant<E, false>(sg, ln, v, t, b, folded); } });
}
inline void add(sycl::queue& q, int n, float* x, const float* u, const float* u2) { q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { x[i] += u2 ? u[i] + u2[i] : u[i]; }); }

// ---- The recurrent layers. q, k and v pass a short convolution, each head's q and k are made of length 1 (q then of 1 / sqrt(128)).
// w: [q, k, v][4 taps, oldest first][CH]. past: the last 3 inputs, [q, k, v][oldest first][CH]. out: [t][q, k, v][CH].
inline void conv(sycl::queue& q, int n, const float* qf, const float* kf, const float* vf, const float* w, const float* past, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 3 * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(); const int t = int(id / (3 * H)), j = int(id / H % 3), c = int(id % H) * D; const float *x = (j == 0 ? qf : j == 1 ? kf : vf) + c, *wj = w + j * 4 * CH + c, *pj = past + j * 3 * CH + c; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int o = r * 16; float a = 0; _Pragma("unroll") for (int k = 0; k < 4; k++) { const int i = t - 3 + k; a += blk1(sg, wj + k * CH + o) * blk1(sg, i >= 0 ? x + size_t(i) * CH + o : pj + (3 + i) * CH + o); } v[r] = silu(a); s += v[r] * v[r]; }
        const float f = j == 2 ? 1.0f : sycl::rsqrt(sum_sg(sg, s) + 1e-6f) * (j == 0 ? 0.08838834764831845f : 1.0f); _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, out + (size_t(t) * 3 + j) * CH + c + r * 16, v[r] * f); });
}
inline void keep_past(sycl::queue& q, int n, const float* qf, const float* kf, const float* vf, float* past) {
    q.parallel_for(sycl::range<1>(size_t(3) * CH), [=](sycl::id<1> i) { const int j = int(i / CH), c = int(i % CH); const float* x = (j == 0 ? qf : j == 1 ? kf : vf) + c; float* p = past + j * 3 * CH + c; float v[3]; for (int k = 0; k < 3; k++) { const int t = n - 3 + k; v[k] = t >= 0 ? x[size_t(t) * CH] : p[(3 + t) * CH]; } for (int k = 0; k < 3; k++) p[k * CH] = v[k]; });
}
// How much of each row of the state stays, by token: [t][CH], in place of f. beta: [t][H].
inline void rates(sycl::queue& q, int n, float* f, const float* a, const float* dt, float* beta) {
    q.parallel_for(sycl::range<1>(size_t(n) * CH), [=](sycl::id<1> i) { const int c = int(i % CH); f[i] = sycl::exp(-5.0f * sigmoid(sycl::exp(a[c / D]) * (f[i] + dt[c]))); }); q.parallel_for(sycl::range<1>(size_t(n) * H), [=](sycl::id<1> i) { beta[i] = sigmoid(beta[i]); });
}
// State of a head: 128 x 128. A thread keeps 4 of the columns in its registers for all tokens. state: [head][32][4 columns][128]. o: [t][CH].
inline void scan(sycl::queue& q, int n, const float* x, const float* keep, const float* beta, float* state, float* o) {
    launch_esimd<1, 64>(q, size_t(H) * 32, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / 32, g = id % 32; es::properties al{es::alignment<64>}; es::properties a4{es::alignment<4>}; float* mine = state + size_t(id) * 512; es::simd<float, 512> s;
#pragma unroll
        for (int i = 0; i < 8; i++) s.template select<64, 1>(i * 64) = es::block_load<float, 64>(mine + i * 64, al);
        for (int t = 0; t < n; t++) { const float* row = x + size_t(t) * 3 * CH + h * D; const float* kr = keep + size_t(t) * CH + h * D; es::simd<float, 128> k, e; es::simd<float, 4> v = es::block_load<float, 4>(row + 2 * CH + g * 4, a4), y; es::simd<float, 1> b = es::block_load<float, 1>(beta + size_t(t) * H + h, a4);
            k.template select<64, 1>(0) = es::block_load<float, 64>(row + CH, a4); k.template select<64, 1>(64) = es::block_load<float, 64>(row + CH + 64, a4); e.template select<64, 1>(0) = es::block_load<float, 64>(kr, a4); e.template select<64, 1>(64) = es::block_load<float, 64>(kr + 64, a4);
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<float, 16> d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) { s.template select<16, 1>(c * 128 + i * 16) *= e.template select<16, 1>(i * 16); d += s.template select<16, 1>(c * 128 + i * 16) * k.template select<16, 1>(i * 16); }
                const float u = float(b[0]) * (float(v[c]) - es::reduce<float>(d, std::plus<>()));
#pragma unroll
                for (int i = 0; i < 8; i++) s.template select<16, 1>(c * 128 + i * 16) += k.template select<16, 1>(i * 16) * u; }
            k.template select<64, 1>(0) = es::block_load<float, 64>(row, a4); k.template select<64, 1>(64) = es::block_load<float, 64>(row + 64, a4);
#pragma unroll
            for (int c = 0; c < 4; c++) { es::simd<float, 16> d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) d += s.template select<16, 1>(c * 128 + i * 16) * k.template select<16, 1>(i * 16);
                y[c] = es::reduce<float>(d, std::plus<>()); }
            es::block_store<float, 4>(o + size_t(t) * CH + h * D + g * 4, y, a4); }
#pragma unroll
        for (int i = 0; i < 8; i++) es::block_store<float, 64>(mine + i * 64, es::simd<float, 64>(s.template select<64, 1>(i * 64)), al); });
}
// Each head's RMS made 1, the norm's weights (the same for every head), and gates.
inline void close(sycl::queue& q, int n, const float* o, const float* gate, const float* norm, ActM out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(); float v[8], s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, o + id * D + r * 16); s += v[r] * v[r]; } const float f = sycl::rsqrt(sum_sg(sg, s) / D + EPS);
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + r * 16) * sigmoid(blk1(sg, gate + id * D + r * 16)); m_quant<CH, false>(sg, int(sg.get_local_linear_id()), v, id / H, int(id % H), out); });
}

// ---- Experts.
// Picks 8 of 512 by sigmoid(score) + bias, from the 4 of 8 groups whose best two add up to the most. Their shares are the plain sigmoids, made to add up to 2.5.
inline void route(sycl::queue& q, int n, const float* sc, const float* bias, int* ids, float* share) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); constexpr int R = EXPERTS / 16; float v[R], two[8], got[USED], all = 0; int id[USED];
        for (int r = 0; r < R; r++) v[r] = sigmoid(blk1(sg, sc + t * EXPERTS + r * 16)) + blk1(sg, bias + r * 16);
        for (int g = 0; g < 8; g++) { float a = -1e30f, b = -1e30f; for (int r = g * 4; r < g * 4 + 4; r++) { const float x = v[r]; b = sycl::fmax(b, sycl::fmin(a, x)); a = sycl::fmax(a, x); }
            for (int m = 1; m < 16; m *= 2) { const float a2 = sycl::permute_group_by_xor(sg, a, m), b2 = sycl::permute_group_by_xor(sg, b, m); b = sycl::fmax(sycl::fmin(a, a2), sycl::fmax(b, b2)); a = sycl::fmax(a, a2); } two[g] = a + b; }
        for (int g = 0; g < 8; g++) { int better = 0; for (int o = 0; o < 8; o++) better += two[o] > two[g] || (two[o] == two[g] && o < g); if (better >= 4) for (int r = g * 4; r < g * 4 + 4; r++) v[r] = -1e30f; }
        for (int k = 0; k < USED; k++) { float m = -1e30f; int at = 0; for (int r = 0; r < R; r++) if (v[r] > m) { m = v[r]; at = r; } const float top = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const int best = sycl::reduce_over_group(sg, m == top ? at * 16 + ln : 1 << 20, sycl::minimum<int>()); if (best % 16 == ln) v[best / 16] = -1e30f; id[k] = best; got[k] = sigmoid(sc[t * EXPERTS + best]); all += got[k]; }
        if (ln < USED) { ids[t * USED + ln] = id[ln]; share[t * USED + ln] = got[ln] / (all + 1e-20f) * EXPERT_SCALE; } });
}
inline float glu(float g, float u, float limit) { return limit > 0 ? sycl::fmin(silu(g), limit) * sycl::clamp(u, -limit, limit) : silu(g) * u; }
// Between an expert's two matrices: gated, divided by the scales at the expert's beginning, transformed. y: [job * T + t][2 * LAT], gates first.
inline void act(sycl::queue& q, int jobs, int T, const uint8_t* const* expert, const int* token, const float* y, float limit, ActM o) {
    constexpr int B = LAT / 128; q.parallel_for(sycl::nd_range<1>(size_t(jobs) * T * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), row = id / B, j = row / T; const int b = int(id % B), t = int(row % T); if (token[j * 8 + t] < 0) return; const half* sc = reinterpret_cast<const half*>(expert[j]) + b * 128; const float* g = y + row * 2 * LAT + b * 128; float v[8];
        _Pragma("unroll") for (int k = 0; k < 8; k++) v[k] = glu(blk1(sg, g + k * 16), blk1(sg, g + LAT + k * 16), limit) / float(blk1(sg, sc + k * 16)); fold128(sg, v); m_quant<LAT, false>(sg, sg.get_local_linear_id(), v, j * 8 + t, b, o); });
}
// Every token's 8 results, weighted and added. where: [t][USED], rows of y.
inline void collect(sycl::queue& q, int n, const float* y, const int* where, const float* share, float* o) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / (E / 16), c = id % (E / 16) * 16; float v = 0; for (int k = 0; k < USED; k++) if (const int row = where[t * USED + k]; row >= 0) v += share[t * USED + k] * blk1(sg, y + size_t(row) * E + c); put(sg, o + t * E + c, v); });
}

// ---- Attention over every row up to the token's own, for all 32 heads at once: each stretch of the cache is read once for them. hy4:: has the steps before and after.
// R: rows looked at, a multiple of 16. Scores: [t][8 heads][8 rows][head][row]; weights: [t][8 heads][16 rows][head][row]; so that a block is one load.
constexpr int HG = H / 8;
template <int BITS = 16> void weigh(sycl::queue& q, int n, int R, int Z, int p0, const half* ask, const half* cache, float* s) {  // Z threads share the rows
    const int B = R / 8, C = (B + Z - 1) / Z; q.parallel_for(sycl::nd_range<1>(size_t(n) * Z, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / Z; const int z = int(id % Z), p = p0 + int(t); const half* a = ask + t * HG * ROW * 8; float* to = s + t * H * R; es::properties a4{es::alignment<4>};
        for (int b = z * C; b < std::min(B, (z + 1) * C); b++) { const half* from = cache + size_t(b) * 8 * ROW; es::simd<float, 64 * HG> acc = 0.0f;
            if constexpr (BITS != 16) { const uint8_t* rows = reinterpret_cast<const uint8_t*>(cache) + size_t(b) * 8 * mla_bytes(BITS); if (b * 8 <= p) eight_rows<BITS>([=](int r) SYCL_ESIMD_FUNCTION { return rows + r * mla_bytes(BITS); }, [&](int d, es::simd<uint32_t, 64> xv) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int g = 0; g < HG; g++) { es::simd<float, 64> y = acc.template select<64, 1>(g * 64);
                    { es::simd<uint32_t, 64> aw = ld<64>(a + size_t(g) * ROW * 8 + d * 128); y = es::xmx::dpas<8, 8, float>(y, es::simd<half, 128>(aw.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); }
                    acc.template select<64, 1>(g * 64) = y; } }); }
            else if (b * 8 <= p) for (int d = 0; d < ROW / 32; d++) { es::simd<uint32_t, 128> x;
#pragma unroll
                for (int r = 0; r < 8; r++) { es::simd<uint32_t, 16> v = ld<16>(from + r * ROW + d * 32); x.template select<8, 1>(r * 8) = v.template select<8, 1>(0); x.template select<8, 1>(64 + r * 8) = v.template select<8, 1>(8); }
#pragma unroll
                for (int g = 0; g < HG; g++) { const half* w = a + size_t(g) * ROW * 8 + d * 256; es::simd<float, 64> y = acc.template select<64, 1>(g * 64);
#pragma unroll
                    for (int k = 0; k < 2; k++) { es::simd<uint32_t, 64> aw = ld<64>(w + k * 128), xv = x.template select<64, 1>(k * 64); y = es::xmx::dpas<8, 8, float>(y, es::simd<half, 128>(aw.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); }
                    acc.template select<64, 1>(g * 64) = y; } }
            es::simd<int, 8> at(b * 8, 1); es::simd_mask<8> late = at > p;
#pragma unroll
            for (int g = 0; g < HG; g++) { es::simd<float, 64> o;
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<float, 8> v = acc.template select<8, 8>(g * 64 + h); v.merge(es::simd<float, 8>(-1e30f), late); o.template select<8, 1>(h * 8) = v; }
                es::block_store<float, 64>(to + (size_t(g) * B + b) * 64, o, a4); } } });
}
// MOST: the greatest W. A group that uses shared memory takes a part of the little that a core has, so few of them run at a time.
// W threads share the rows of 8 heads: the greatest score, then the sum, then the weights.
template <int MOST> void softmax(sycl::queue& q, int n, int R, int W, const float* s, half* w) {
    const int B = R / 16, C = (B + W - 1) / W; q.parallel_for(sycl::nd_range<1>(size_t(n) * HG * W, W), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { if constexpr (MOST > 1) es::slm_init<MOST * 64>(); const size_t id = it.get_group_linear_id(); const int me = int(it.get_local_linear_id()), b0 = me * C, b1 = std::min(B, b0 + C); const float* from = s + id * 8 * R; half* to = w + id * 8 * R; es::properties a4{es::alignment<4>};
        es::simd<float, 64> m = -1e30f; for (int i = b0 * 2; i < b1 * 2; i++) m = es::max(m, es::simd<float, 64>(es::block_load<float, 64>(from + size_t(i) * 64, a4))); es::simd<float, 8> top = -1e30f, sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) top = es::max(top, es::simd<float, 8>(m.template select<8, 8>(k)));
        if constexpr (MOST > 1) { es::slm_block_store<float, 8>(me * 64, top); es::barrier(); for (int j = 0; j < W; j++) top = es::max(top, es::simd<float, 8>(es::slm_block_load<float, 8>(j * 64))); es::barrier(); } es::simd<float, 64> tops;
#pragma unroll
        for (int h = 0; h < 8; h++) tops.template select<8, 1>(h * 8) = float(top[h]);
        m = 0.0f; for (int i = b0 * 2; i < b1 * 2; i++) { es::simd<float, 64> v = es::block_load<float, 64>(from + size_t(i) * 64, a4); m += es::exp(es::simd<float, 64>(es::max(es::simd<float, 64>(v - tops), es::simd<float, 64>(-60.0f)))); }
#pragma unroll
        for (int k = 0; k < 8; k++) sum += es::simd<float, 8>(m.template select<8, 8>(k));
        if constexpr (MOST > 1) { es::slm_block_store<float, 8>(me * 64, sum); es::barrier(); sum = 0.0f; for (int j = 0; j < W; j++) sum += es::slm_block_load<float, 8>(j * 64); } es::simd<float, 64> inv;
#pragma unroll
        for (int h = 0; h < 8; h++) inv.template select<8, 1>(h * 8) = 1.0f / float(sum[h]);
        for (int b = b0; b < b1; b++) { es::simd<half, 128> o;
#pragma unroll
            for (int j = 0; j < 2; j++) { es::simd<float, 64> v = es::block_load<float, 64>(from + (size_t(b) * 2 + j) * 64, a4), e = es::exp(es::simd<float, 64>(es::max(es::simd<float, 64>(v - tops), es::simd<float, 64>(-60.0f)))) * inv; e.merge(es::simd<float, 64>(0.0f), v < -1e29f); es::simd<half, 64> y = es::convert<half>(e);
#pragma unroll
                for (int h = 0; h < 8; h++) o.template select<8, 1>(h * 16 + j * 8) = y.template select<8, 1>(h * 8); }
            es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(to + size_t(b) * 128), es::simd<uint32_t, 64>(o.template bit_cast_view<uint32_t>()), a4); } });
}
// The rows' values, weighted: [t][H][LATENT]. A group does 16 columns; its W threads share the rows.
template <int MOST, int BITS = 16> void blend(sycl::queue& q, int n, int R, int W, const half* w, const half* cache, half* out) {
    constexpr int P = LATENT / 16; const int B = R / 16, C = (B + W - 1) / W; q.parallel_for(sycl::nd_range<1>(size_t(n) * P * W, W), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { if constexpr (MOST > 1) es::slm_init<MOST * 2048>(); const size_t id = it.get_group_linear_id(), t = id / P; const int c = int(id % P) * 16, me = int(it.get_local_linear_id()); const half* wt = w + t * H * R; es::simd<float, 128 * HG> acc = 0.0f; es::properties a4{es::alignment<4>};
        for (int b = me * C; b < std::min(B, (me + 1) * C); b++) { const half* from = cache + size_t(b) * 16 * ROW + c; es::simd<half, 256> v;  // [8 columns][pair of rows][column][2]
            if constexpr (BITS != 16) {
#pragma unroll
                for (int e = 0; e < 2; e++) { const uint8_t* rows = reinterpret_cast<const uint8_t*>(cache) + (size_t(b) * 16 + e * 8) * mla_bytes(BITS); es::simd<uint32_t, 8 * BITS> raw; es::simd<float, 8> scale; one_piece<BITS>([=](int r) SYCL_ESIMD_FUNCTION { return rows + r * mla_bytes(BITS); }, c / 32, raw, scale); es::simd<half, 128> x; if (c & 16) x = open_piece<BITS, 1>(raw, scale); else x = open_piece<BITS, 0>(raw, scale);
#pragma unroll
                    for (int r = 0; r < 8; r++)
#pragma unroll
                        for (int k = 0; k < 2; k++) v.template select<8, 2>(k * 128 + (e * 4 + r / 2) * 16 + r % 2) = x.template select<8, 1>(r * 16 + k * 8); }
            } else
#pragma unroll
            for (int r = 0; r < 16; r++) { es::simd<uint32_t, 8> xw = ld<8>(from + r * ROW); es::simd<half, 16> x = xw.template bit_cast_view<half>();
#pragma unroll
                for (int k = 0; k < 2; k++) v.template select<8, 2>(k * 128 + r / 2 * 16 + r % 2) = x.template select<8, 1>(k * 8); }
#pragma unroll
            for (int g = 0; g < HG; g++) { es::simd<uint32_t, 64> p = ld<64>(wt + (size_t(g) * B + b) * 128);
#pragma unroll
                for (int k = 0; k < 2; k++) { es::simd<float, 64> a = acc.template select<64, 1>(g * 128 + k * 64); acc.template select<64, 1>(g * 128 + k * 64) = es::xmx::dpas<8, 8, float>(a, es::simd<half, 128>(v.template select<128, 1>(k * 128)), es::simd<half, 128>(p.template bit_cast_view<half>())); } } }
        if constexpr (MOST > 1) {
#pragma unroll
            for (int i = 0; i < HG * 2; i++) es::slm_block_store<float, 64>(me * 2048 + i * 256, es::simd<float, 64>(acc.template select<64, 1>(i * 64)));
            es::barrier(); if (me) return; for (int j = 1; j < W; j++) {
#pragma unroll
                for (int i = 0; i < HG * 2; i++) acc.template select<64, 1>(i * 64) += es::slm_block_load<float, 64>(j * 2048 + i * 256); } }
#pragma unroll
        for (int h = 0; h < H; h++) { es::simd<float, 16> y; y.template select<8, 1>(0) = acc.template select<8, 1>(h / 8 * 128 + h % 8 * 8); y.template select<8, 1>(8) = acc.template select<8, 1>(h / 8 * 128 + 64 + h % 8 * 8); es::simd<half, 16> o = es::convert<half>(y); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(out + (t * H + h) * LATENT + c), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), a4); } });
}
} // namespace b4a::ling
