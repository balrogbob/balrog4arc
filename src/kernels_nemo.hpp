// The kernels of Mistral 5 Nano ("NemoChonk"): three residual streams, layers with a recurrent state (GDP), attention over the 2048 positions
// that fit a token best (MQA with an indexer), and experts of 768 -> 4096 -> 768 in MXFP4.
// Reference: llama.cpp src/models/nemochonk.cpp. n: tokens, t: token, h: head. Buffers that XMX instructions read hold groups of 8 tokens.
#pragma once
#include "kernels_mixed.hpp"
#include "kernels_tq.hpp"
#include <emmintrin.h>
namespace b4a::nemo {
constexpr int E = 3072, STREAMS = 3;
constexpr int H = 24, D = 128, DV = 64, UPDATES = 3, QD = H * D, KD = UPDATES * QD, INNER = H * DV, VD = UPDATES * INNER, CH = QD + KD + VD, PAST = 16, STATE = H * D * DV;
constexpr int QH = 16, HD = 256, IH = 4, ID = 128, TOP = 2048;
constexpr int LAT = 768, FF = 4096, EXPERTS = 512, USED = 10; constexpr float EPS = 1e-5f, LN_EPS = 1e-6f, EXPERT_SCALE = 3.16f;
template <class T> inline void put(const sycl::sub_group& sg, T* p, T v) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v); }
inline float act(float u) { const float a = sycl::fmax(16.0f * sycl::tanh(u * (1.0f / 16.0f)), 0.0f); return a * a; }
// What changes from pass to pass; recorded kernels read it from memory. pos: tokens before this pass. from: which row of the states (and of the
// last pass's outputs) belongs to the last token kept. cell: where the MTP layer's first token goes.
struct Win { int pos, from, cell, pad[13]; };

// ---- The streams. Work-groups of K / 8 items handle one token: each sub-group 128 values.
template <int K> struct Sums { static constexpr int G = K / 128; sycl::local_accessor<float, 1> m;
    void give(const sycl::nd_item<1>& it, int at, float v) const { auto sg = it.get_sub_group(); const float s = sum_sg(sg, v); if (sg.get_local_linear_id() == 0) m[at * G + sg.get_group_linear_id()] = s; }
    float take(int at) const { float s = 0; for (int i = 0; i < G; i++) s += m[at * G + i]; return s; } };
template <int K, class Fn> void per_token(sycl::queue& q, int n, int sums, Fn&& f) {
    static_assert(K % 128 == 0 && K / 8 <= 1024); q.submit([&](sycl::handler& h) { Sums<K> s{sycl::local_accessor<float, 1>(size_t(sums) * (K / 128), h)}; h.parallel_for(sycl::nd_range<1>(size_t(n) * (K / 8), K / 8), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { f(it, s); }); });
}
struct Out { ActM a{}; half* h = nullptr; float* f = nullptr; };  // int8 for XMX, 16-bit floats, plain floats
struct Mixed { const float* s[STREAMS]; float w[STREAMS]; };
// y = weight * RMS norm of the weighted sum of the streams. W, at: y is a part of a wider int8 input, W values wide, from value `at`.
template <int W = E, int AT = 0> void read(sycl::queue& q, int n, Mixed m, const float* norm, Out o) {
    per_token<E>(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(), ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 128; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = m.w[0] * blk1(sg, m.s[0] + at + r * 16); if (m.s[1]) v[r] += m.w[1] * blk1(sg, m.s[1] + at + r * 16) + m.w[2] * blk1(sg, m.s[2] + at + r * 16); s += v[r] * v[r]; }
        sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16);
        if (o.a.q) m_quant<W>(sg, ln, v, t, AT / 128 + b, o.a); if (o.h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.h + at + r * 16, half(v[r])); if (o.f) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.f + at + r * 16, v[r]); });
}
struct Blend { float mix[STREAMS][STREAMS], write[STREAMS]; };
// Every stream becomes a mix of the three, plus its share of the update u (and u2, if given).
inline void write(sycl::queue& q, int n, std::array<float*, STREAMS> s, Blend b, const float* u, const float* u2) {
    float *s0 = s[0], *s1 = s[1], *s2 = s[2]; q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() & ~size_t(15);
        const float a = blk1(sg, s0 + g), c = blk1(sg, s1 + g), d = blk1(sg, s2 + g); float x = blk1(sg, u + g); if (u2) x += blk1(sg, u2 + g);
        put(sg, s0 + g, b.mix[0][0] * a + b.mix[0][1] * c + b.mix[0][2] * d + b.write[0] * x); put(sg, s1 + g, b.mix[1][0] * a + b.mix[1][1] * c + b.mix[1][2] * d + b.write[1] * x); put(sg, s2 + g, b.mix[2][0] * a + b.mix[2][1] * c + b.mix[2][2] * d + b.write[2] * x); });
}
inline void add(sycl::queue& q, int n, const float* a, const float* b, const float* c, float* out) { q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { out[i] = a[i] + b[i] + (c ? c[i] : 0.0f); }); }
// Layer norm: (x - mean) / deviation * w + b.
inline void layer_norm(sycl::queue& q, int n, const float* x, const float* w, const float* bias, ActM o) {
    per_token<E>(q, n, 2, [=](const sycl::nd_item<1>& it, const Sums<E>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 128; float v[8], s = 0, z = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, x + at + r * 16); s += v[r]; z += v[r] * v[r]; } sums.give(it, 0, s); sums.give(it, 1, z); sycl::group_barrier(it.get_group());
        const float mean = sums.take(0) / E, f = sycl::rsqrt(sycl::fmax(sums.take(1) / E - mean * mean, 0.0f) + LN_EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = (v[r] - mean) * f * blk1(sg, w + b * 128 + r * 16) + blk1(sg, bias + b * 128 + r * 16); m_quant<E>(sg, sg.get_local_linear_id(), v, t, b, o); });
}

// ---- GDP: a recurrent layer. q, k and v pass a short convolution; k and v then change the state three times per token, and q reads it.
// w: [4 taps, oldest first][channel]. past: the last 16 inputs, by position; a guess that turns out wrong is overwritten later.
inline void conv(sycl::queue& q, int n, const float* qf, const float* kf, const float* vf, const float* w, float* past, float* out, const Win* win) {
    constexpr int B = CH / 128; q.parallel_for(sycl::nd_range<1>(size_t(n) * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(); const int t = int(id / B), b = int(id % B), c = b * 128, p = win->pos + t;
        const float* x; int step; if (b < QD / 128) { x = qf + c; step = QD; } else if (b < (QD + KD) / 128) { x = kf + (c - QD); step = KD; } else { x = vf + (c - QD - KD); step = VD; } float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int o = r * 16; const float now = blk1(sg, x + size_t(t) * step + o); float a = now * blk1(sg, w + 3 * CH + c + o);
            for (int k = 1; k < 4; k++) a += blk1(sg, w + (3 - k) * CH + c + o) * blk1(sg, t >= k ? x + size_t(t - k) * step + o : past + size_t((p - k) & (PAST - 1)) * CH + c + o);
            v[r] = silu(a); s += v[r] * v[r]; if (n <= 8) put(sg, past + size_t(p & (PAST - 1)) * CH + c + o, now); }
        const float f = b < (QD + KD) / 128 ? sycl::rsqrt(sum_sg(sg, s) + 1e-6f) : 1.0f; _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, out + size_t(t) * CH + c + r * 16, v[r] * f); });
}
inline void keep_past(sycl::queue& q, int n, const float* qf, const float* kf, const float* vf, float* past, const Win* win) {  // after a batch: its last 3 inputs
    q.parallel_for(sycl::range<1>(size_t(3) * CH), [=](sycl::id<1> i) { const int r = int(i / CH), c = int(i % CH), t = n - 3 + r; past[size_t((win->pos + t) & (PAST - 1)) * CH + c] = c < QD ? qf[size_t(t) * QD + c] : c < QD + KD ? kf[size_t(t) * KD + c - QD] : vf[size_t(t) * VD + c - QD - KD]; });
}
// How much of the state stays, and how strong each update is. gate: [t][head], beta: [t][update][head].
inline void rates(sycl::queue& q, int n, const float* alpha, const float* dt, const float* a, float* keep, float* beta) {
    q.parallel_for(sycl::range<1>(size_t(n) * H), [=](sycl::id<1> i) { const int h = int(i % H); const float x = alpha[i] + dt[h]; keep[i] = sycl::exp(a[h] * (sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x))))); }); q.parallel_for(sycl::range<1>(size_t(n) * H * UPDATES), [=](sycl::id<1> i) { beta[i] = sigmoid(beta[i]); });
}
// State of a head: 128 x 64. A thread keeps 4 of the 64 columns in its registers for all tokens. states: [row][head][16][4 columns][128].
// Passes write a row after every token, so that guesses can be taken back; batches only the last one, to row 0.
inline void scan(sycl::queue& q, int n, const float* x, const float* keep, const float* beta, float* states, float* out, const Win* win) {
    launch_esimd<1, 64>(q, size_t(H) * 16, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), h = id / 16, g = id % 16; es::properties al{es::alignment<64>}; es::properties a4{es::alignment<4>}; es::simd<int, 1> from = es::block_load<int, 1>(&win->from, a4); const size_t mine = size_t(id) * 512; es::simd<float, 512> s;
#pragma unroll
        for (int i = 0; i < 8; i++) s.template select<64, 1>(i * 64) = es::block_load<float, 64>(states + size_t(int(from[0])) * STATE + mine + i * 64, al);
        for (int t = 0; t < n; t++) { const float* row = x + size_t(t) * CH; { es::simd<float, 1> f = es::block_load<float, 1>(keep + size_t(t) * H + h, a4); s *= float(f[0]); }
#pragma unroll
            for (int j = 0; j < UPDATES; j++) { es::simd<float, 128> k; k.template select<64, 1>(0) = es::block_load<float, 64>(row + QD + j * QD + h * D, a4); k.template select<64, 1>(64) = es::block_load<float, 64>(row + QD + j * QD + h * D + 64, a4);
                es::simd<float, 4> v = es::block_load<float, 4>(row + QD + KD + j * INNER + h * DV + g * 4, a4); es::simd<float, 1> b = es::block_load<float, 1>(beta + (size_t(t) * UPDATES + j) * H + h, a4);
#pragma unroll
                for (int c = 0; c < 4; c++) { es::simd<float, 16> d = s.template select<16, 1>(c * 128) * k.template select<16, 1>(0);
#pragma unroll
                    for (int i = 1; i < 8; i++) d += s.template select<16, 1>(c * 128 + i * 16) * k.template select<16, 1>(i * 16);
                    const float u = float(b[0]) * (float(v[c]) - es::reduce<float>(d, std::plus<>()));
#pragma unroll
                    for (int i = 0; i < 8; i++) s.template select<16, 1>(c * 128 + i * 16) += k.template select<16, 1>(i * 16) * u; } }
            { es::simd<float, 128> k; k.template select<64, 1>(0) = es::block_load<float, 64>(row + h * D, a4); k.template select<64, 1>(64) = es::block_load<float, 64>(row + h * D + 64, a4); es::simd<float, 4> o;
#pragma unroll
                for (int c = 0; c < 4; c++) { es::simd<float, 16> d = s.template select<16, 1>(c * 128) * k.template select<16, 1>(0);
#pragma unroll
                    for (int i = 1; i < 8; i++) d += s.template select<16, 1>(c * 128 + i * 16) * k.template select<16, 1>(i * 16);
                    o[c] = es::reduce<float>(d, std::plus<>()) * 0.08838834764831845f; }  // 1 / sqrt(128)
                es::block_store<float, 4>(out + size_t(t) * INNER + h * DV + g * 4, o, a4); }
            if (n <= 8 || t == n - 1) { float* to = states + size_t(n <= 8 ? t : 0) * STATE + mine;
#pragma unroll
                for (int i = 0; i < 8; i++) es::block_store<float, 64>(to + i * 64, es::simd<float, 64>(s.template select<64, 1>(i * 64)), al); } } });
}
// o * silu(gate), each head's RMS made 1, then the norm's weights.
inline void close(sycl::queue& q, int n, const float* o, const float* gate, const float* norm, ActM out) {
    constexpr int B = INNER / 128; q.parallel_for(sycl::nd_range<1>(size_t(n) * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / B; const int b = int(id % B); float v[8], s[2] = {};
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, o + id * 128 + r * 16) * silu(blk1(sg, gate + id * 128 + r * 16)); s[r / 4] += v[r] * v[r]; } const float f[2] = {sycl::rsqrt(sum_sg(sg, s[0]) / DV + EPS), sycl::rsqrt(sum_sg(sg, s[1]) / DV + EPS)};
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f[r / 4] * blk1(sg, norm + b * 128 + r * 16); m_quant<INNER>(sg, int(sg.get_local_linear_id()), v, t, b, out); });
}

// ---- MQA: 16 heads ask, one key and one value of 256 answer. The indexer picks the 2048 positions a token may look at.
// Everything is stored as int8, one row per position, with one scale per row. BITS 4, 3 or 2: that many bits a value (kernels_tq.hpp), still one scale per row; questions are mixed too, and tq_unmix undoes it for the answers.
struct Cache { int8_t *k, *v, *i; float *ks, *vs, *is; };
constexpr int row_bytes(int bits) { return (2 * HD + ID) * bits / 8 + 12; }
// cell: the first row. MTP: its rows start one before the pass, and there is none before the first token.
template <int BITS = 8> void keep_kv(sycl::queue& q, int n, const float* kf, const float* vf, const float* xf, const float* norm, const float* bias, Cache c, const Win* win, bool mtp) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 3 * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / 3; const int what = int(id % 3), ln = sg.get_local_linear_id(), row = (mtp ? win->cell : win->pos) + int(t); if (row < 0) return;
        float v[16], mx = 0; const int R = what == 2 ? ID / 16 : HD / 16; const float* x = what == 0 ? kf + t * HD : what == 1 ? vf + t * HD : xf + t * ID; for (int r = 0; r < R; r++) v[r] = blk1(sg, x + r * 16);
        if (what == 2) { float s = 0, z = 0; for (int r = 0; r < R; r++) s += v[r]; const float mean = sum_sg(sg, s) / ID; for (int r = 0; r < R; r++) { v[r] -= mean; z += v[r] * v[r]; } const float f = sycl::rsqrt(sum_sg(sg, z) / ID + LN_EPS); for (int r = 0; r < R; r++) v[r] = v[r] * f * blk1(sg, norm + r * 16) + blk1(sg, bias + r * 16); }
        if constexpr (BITS < 8) { float s; if (what == 2) { tq_mix<8>(sg, v, false); s = store_tq<BITS, 8>(sg, v, c.i + size_t(row) * (ID * BITS / 8)); } else { tq_mix<16>(sg, v, false); s = store_tq<BITS, 16>(sg, v, (what == 0 ? c.k : c.v) + size_t(row) * (HD * BITS / 8)); } if (ln == 0) (what == 0 ? c.ks : what == 1 ? c.vs : c.is)[row] = s; return; }
        for (int r = 0; r < R; r++) mx = sycl::fmax(mx, sycl::fabs(v[r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f; int8_t* to = what == 0 ? c.k + size_t(row) * HD : what == 1 ? c.v + size_t(row) * HD : c.i + size_t(row) * ID;
        for (int r = 0; r < R; r++) put(sg, to + r * 16, int8_t(sycl::rint(v[r] * inv))); if (ln == 0) (what == 0 ? c.ks : what == 1 ? c.vs : c.is)[row] = mx * (1.0f / 127.0f); });
}
// Questions as the matrix unit wants them, 8 columns together: [column group][32 values][8 words][column][4]. C columns of K values per token.
template <int K, int C, int BITS = 8> void ask(sycl::queue& q, int n, const float* x, const float* weight, float gain, int8_t* o, float* scale) {
    const int cols = (n * C + 7) / 8 * 8; q.parallel_for(sycl::nd_range<1>(size_t(cols) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int col = int(it.get_group_linear_id()), ln = sg.get_local_linear_id(); const bool real = col < n * C; float v[K / 16], mx = 0;
        for (int r = 0; r < K / 16; r++) v[r] = real ? blk1(sg, x + size_t(col) * K + r * 16) : 0.0f; if constexpr (BITS < 8) tq_mix<K / 16>(sg, v, false); for (int r = 0; r < K / 16; r++) mx = sycl::fmax(mx, sycl::fabs(v[r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f; int8_t* to = o + size_t(col / 8) * K * 8 + col % 8 * 4;
        for (int r = 0; r < K / 16; r++) { const int d = r * 16 + ln; to[d / 32 * 256 + d % 32 / 4 * 32 + d % 4] = int8_t(sycl::rint(v[r] * inv)); } if (ln == 0) scale[col] = real ? mx * (gain / 127.0f) * (weight ? weight[col] : 1.0f) : 0.0f; });
}
// t0: the first token of this slice of a batch.
// The indexer's score of every position for every token: sum over 4 heads of weight * max(0, question . key). score: [t][stride].
template <int BITS = 8> void score(sycl::queue& q, int n, int stride, const int8_t* qi, const float* qs, Cache c, float* out, const Win* win, int t0, bool mtp) {
    constexpr int CELLS = 128; const int P = (n + 1) / 2, B = (stride + CELLS - 1) / CELLS; launch_esimd<1, 64>(q, size_t(P) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(); const int b = int(id / P), p = int(id % P); es::properties a4{es::alignment<4>};
        es::simd<int, 4> w = es::block_load<int, 4>(&win->pos, a4); const int all = (mtp ? int(w[2]) : int(w[0])) + t0 + n; if (all <= TOP || b * CELLS >= all) return; es::simd<uint32_t, 256> qv = ld<256>(qi + size_t(p) * ID * 8); F8 sc = es::block_load<float, 8>(qs + p * 8, a4);
        for (int at = b * CELLS; at < std::min(all, (b + 1) * CELLS); at += 8) { es::simd<uint32_t, 32 * BITS> rows = ld<32 * BITS>(c.i + size_t(at) * (ID * BITS / 8)); F8 ks = es::block_load<float, 8>(c.is + at, a4); es::simd<int, 64> acc = 0;
#pragma unroll
            for (int part = 0; part < ID / 32; part++) { es::simd<uint32_t, 64> x; if constexpr (BITS < 8) x = tq_part<BITS>(rows, part); else
#pragma unroll
                for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) = rows.template select<8, 1>(r * 32 + part * 8);
                es::simd<uint32_t, 64> y = qv.template select<64, 1>(part * 64); acc = es::xmx::dpas<8, 8, int>(acc, es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
            F8 s0, s1;
#pragma unroll
            for (int r = 0; r < 8; r++) { F8 z = es::convert<float>(es::max(es::simd<int, 8>(acc.template select<8, 1>(r * 8)), es::simd<int, 8>(0))) * sc; es::simd<float, 4> l = z.template select<4, 1>(0), u = z.template select<4, 1>(4); s0[r] = es::reduce<float>(l, std::plus<>()); s1[r] = es::reduce<float>(u, std::plus<>()); }
            es::block_store<float, 8>(out + size_t(p * 2) * stride + at, F8(s0 * ks), a4); if (p * 2 + 1 < n) es::block_store<float, 8>(out + size_t(p * 2 + 1) * stride + at, F8(s1 * ks), a4); } });
}
// The TOP best positions of each token, by three rounds of counting on the bits of the score. Which of several equal scores win is fixed, but not by position.
// src/test_choose.cpp checks this kernel. A first version searched the bins in one sub-group only and always found bin 0.
// ids: [t][TOP], in no order that means anything, but always the same one. With TOP positions or fewer, all of them.
inline void choose(sycl::queue& q, int n, int stride, const float* sc, int* ids, const Win* win, int t0, bool mtp) {
    constexpr int WG = 1024, BINS = 2048; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> bin(BINS, hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); auto grp = it.get_group(); const int me = it.get_local_linear_id(), ln = sg.get_local_linear_id(), sub = sg.get_group_linear_id(), t = int(it.get_group_linear_id()), first = (mtp ? win->cell : win->pos) + t0, m = first + t + 1; int* to = ids + size_t(t) * TOP;
        if (first + n <= TOP) { for (int i = me; i < TOP; i += WG) to[i] = i < m ? i : -1; return; } const float* row = sc + size_t(t) * stride;
        auto key = [=](int i) { const uint32_t f = sycl::bit_cast<uint32_t>(blk1(sg, row + i + sub * 16) + 0.0f); return f >> 31 ? ~f : f | 0x80000000u; };  // + 0: turns -0 into 0
        uint32_t prefix = 0; int need = std::min(TOP, m), above = 0;
        for (int round = 0; round < 3; round++) { const int shift = round == 0 ? 21 : round == 1 ? 10 : 0, bins = round == 2 ? 1024 : 2048, done = round == 0 ? 32 : round == 1 ? 21 : 10;
            for (int i = me; i < BINS; i += WG) bin[i] = 0; sycl::group_barrier(grp);
            for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m && (done == 32 || k >> done == prefix)) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(bin[(k >> shift) & (bins - 1)]).fetch_add(1); }
            sycl::group_barrier(grp); int at = 0, more = 0, have = above;  // from the highest bin down, a work-group of bins at a time: where the count reaches what is needed
            for (int hi = bins - 1; hi >= 0; hi -= WG) { const int c = bin[hi - me], before = have + sycl::exclusive_scan_over_group(grp, c, sycl::plus<int>()); const bool hit = before < need && before + c >= need; at += hit ? hi - me : 0; more += hit ? before : 0; have += sycl::reduce_over_group(grp, c, sycl::plus<int>()); }
            at = sycl::reduce_over_group(grp, at, sycl::plus<int>()); above = sycl::reduce_over_group(grp, more, sycl::plus<int>()); prefix = round == 0 ? uint32_t(at) : prefix << (round == 1 ? 11 : 10) | uint32_t(at); }
        int more = 0, same = 0; for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { more += k > prefix; same += k == prefix; } }
        int a = sycl::exclusive_scan_over_group(grp, more, sycl::plus<int>()), b = above + sycl::exclusive_scan_over_group(grp, same, sycl::plus<int>()); for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { if (k > prefix) to[a++] = i + me; else if (k == prefix) { if (b < need) to[b] = i + me; b++; } } }
        for (int i = need + me; i < TOP; i += WG) to[i] = -1; }); });
}
// question . key / 16 for the chosen positions. A thread: one token, 8 heads, 128 positions. w: [t][head][TOP].
template <int BITS = 8> void weigh(sycl::queue& q, int n, const int8_t* qi, const float* qs, const int* ids, Cache c, float* w) {
    constexpr int CELLS = 128, B = TOP / CELLS; launch_esimd<1, 64>(q, size_t(n) * 2 * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), t = id / (2 * B); const int g = int(id / B % 2), b = int(id % B); es::properties a4{es::alignment<4>}; const size_t group = t * 2 + g; F8 sc = es::block_load<float, 8>(qs + group * 8, a4);
        for (int at = b * CELLS; at < (b + 1) * CELLS; at += 8) { es::simd<int, 8> id8 = es::block_load<int, 8>(ids + t * TOP + at, a4); es::simd<int, 64> acc = 0; F8 ks = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; r++) if (const int i = id8[r]; i >= 0) ks.template select<1, 1>(r) = es::block_load<float, 1>(c.ks + i, a4);
#pragma unroll
            for (int h = 0; h < 2; h++) { es::simd<uint32_t, 256> rows = 0u;
                if constexpr (BITS < 8) {
#pragma unroll
                    for (int f = 0; f < 8; f += 4) { es::simd<uint32_t, 16 * BITS> raw = 0u;  // four rows at a time, to need fewer registers
#pragma unroll
                        for (int r = 0; r < 4; r++) if (const int i = id8[f + r]; i >= 0) raw.template select<4 * BITS, 1>(r * 4 * BITS) = ld<4 * BITS>(c.k + size_t(i) * (HD * BITS / 8) + h * 16 * BITS);
                        rows.template select<128, 1>(f * 32) = open_tq<BITS, 4>(raw); }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; r++) if (const int i = id8[r]; i >= 0) rows.template select<32, 1>(r * 32) = ld<32>(c.k + size_t(i) * HD + h * 128); }
#pragma unroll
                for (int part = 0; part < 4; part++) { es::simd<uint32_t, 64> x, y = ld<64>(qi + group * HD * 8 + (h * 4 + part) * 256);
#pragma unroll
                    for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) = rows.template select<8, 1>(r * 32 + part * 8);
                    acc = es::xmx::dpas<8, 8, int>(acc, es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); } }
#pragma unroll
            for (int h = 0; h < 8; h++) { es::simd<int, 8> z = acc.template select<8, 8>(h); F8 v = es::convert<float>(z) * ks * float(sc[h]); v.merge(F8(-1e30f), id8 < 0); es::block_store<float, 8>(w + (t * QH + g * 8 + h) * TOP + at, v, a4); } } });
}
// Softmax over the chosen positions, and the values weighted by it. Z threads share a token's 4 heads and half of the 256 channels.
template <int Z, int BITS = 8> void blend(sycl::queue& q, int n, const float* w, const int* ids, Cache c, float* out) {
    constexpr int N = TOP / Z, LOT = 4 * (128 + 2) * 4; static_assert(Z * LOT <= kMaxSlm); launch_esimd<Z, Z * LOT>(q, size_t(n) * 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<Z * LOT>(); const int z = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), hs = g % 8 / 2 * 4, part = g % 2; const size_t t = g / 8; es::properties a4{es::alignment<4>};
        es::simd<float, 4> top = -1e30f, sum = 0.0f; es::simd<float, 512> acc = 0.0f; const int* mine = ids + t * TOP + z * N;
#pragma unroll
        for (int h = 0; h < 4; h++) { es::simd<float, 16> m = -1e30f; for (int i = 0; i < N; i += 16) m = es::max(m, es::simd<float, 16>(es::block_load<float, 16>(w + (t * QH + hs + h) * TOP + z * N + i, a4))); top[h] = es::hmax<float>(m); }
        for (int i = 0; i < N; i += 8) { es::simd<int, 8> id8 = es::block_load<int, 8>(mine + i, a4); if (int(id8[0]) < 0) break; es::simd<float, 32> p;
#pragma unroll
            for (int h = 0; h < 4; h++) { F8 v = es::block_load<float, 8>(w + (t * QH + hs + h) * TOP + z * N + i, a4); v = es::exp(F8(es::max(F8(v - float(top[h])), F8(-60.0f)))); v.merge(F8(0.0f), id8 < 0); p.template select<8, 1>(h * 8) = v; sum[h] += es::reduce<float>(v, std::plus<>()); }
            for (int r = 0; r < 8; r++) { const int at = id8[r]; if (at < 0) break; es::simd<float, 1> s = es::block_load<float, 1>(c.vs + at, a4); es::simd<uint32_t, 32> raw; if constexpr (BITS < 8) raw = open_tq<BITS, 1>(ld<4 * BITS>(c.v + size_t(at) * (HD * BITS / 8) + part * 16 * BITS)); else raw = ld<32>(c.v + size_t(at) * HD + part * 128); es::simd<float, 128> v = es::convert<float>(es::simd<int8_t, 128>(raw.template bit_cast_view<int8_t>()));
#pragma unroll
                for (int h = 0; h < 4; h++) acc.template select<128, 1>(h * 128) += v * (float(p[h * 8 + r]) * float(s[0])); } }
        const int at = z * LOT; es::slm_block_store<float, 4>(at, top); es::slm_block_store<float, 4>(at + 16, sum);
#pragma unroll
        for (int i = 0; i < 8; i++) es::slm_block_store<float, 64>(at + 32 + i * 256, es::simd<float, 64>(acc.template select<64, 1>(i * 64)));
        es::barrier(); if (z >= 4) return;  // one thread per head puts the parts together
        float best = -1e30f, all = 0; es::simd<float, 128> o = 0.0f; for (int k = 0; k < Z; k++) { es::simd<float, 4> m = es::slm_block_load<float, 4>(k * LOT); best = std::max(best, float(m[z])); }
        for (int k = 0; k < Z; k++) { es::simd<float, 4> m = es::slm_block_load<float, 4>(k * LOT), s = es::slm_block_load<float, 4>(k * LOT + 16); es::simd<float, 1> f = es::exp(es::simd<float, 1>(std::max(float(m[z]) - best, -60.0f))); all += float(s[z]) * float(f[0]);
            es::simd<float, 128> v; v.template select<64, 1>(0) = es::slm_block_load<float, 64>(k * LOT + 32 + z * 512); v.template select<64, 1>(64) = es::slm_block_load<float, 64>(k * LOT + 32 + z * 512 + 256); o += v * float(f[0]); }
        o *= 1.0f / all; float* to = out + (t * QH + hs + z) * HD + part * 128; es::block_store<float, 64>(to, es::simd<float, 64>(o.template select<64, 1>(0)), a4); es::block_store<float, 64>(to + 64, es::simd<float, 64>(o.template select<64, 1>(64)), a4); });
}

// ---- Experts.
// Picks 10 of 512 by sigmoid(score) + bias. Their shares are the plain sigmoids, made to add up to 3.16.
inline void route(sycl::queue& q, int n, const float* sc, const float* bias, int* ids, float* share) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); constexpr int R = EXPERTS / 16; float v[R], got[USED], all = 0; int id[USED];
        for (int r = 0; r < R; r++) v[r] = sigmoid(blk1(sg, sc + t * EXPERTS + r * 16)) + blk1(sg, bias + r * 16);
        for (int k = 0; k < USED; k++) { float m = -1e30f; int at = 0; for (int r = 0; r < R; r++) if (v[r] > m) { m = v[r]; at = r; } const float top = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const int best = sycl::reduce_over_group(sg, m == top ? at * 16 + ln : 1 << 20, sycl::minimum<int>()); if (best % 16 == ln) v[best / 16] = -1e30f;
            id[k] = best; got[k] = sigmoid(sc[t * EXPERTS + best]); all += got[k]; }
        if (ln < USED) { ids[t * USED + ln] = id[ln]; share[t * USED + ln] = got[ln] / sycl::fmax(all, 6.1e-5f) * EXPERT_SCALE; } });
}
// A job is one expert with up to 8 tokens. expert: [job], token: [job][8], both -1 where unused. where: [t][USED], the row of the results.
struct Jobs { int *expert, *token, *where, *rank; };
inline int max_jobs(int n) { return n == 1 ? USED : std::min(n * USED, n * USED / 8 + EXPERTS); }
// uses: counts per expert, for choosing which ones go to VRAM.
inline void make_jobs(sycl::queue& q, int n, const int* ids, Jobs o, uint32_t* uses) {
    const int J = max_jobs(n), N = n * USED; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> count(EXPERTS, hd), start(EXPERTS, hd); hd.parallel_for(sycl::nd_range<1>(512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const int me = it.get_local_linear_id(); count[me] = 0; sycl::group_barrier(it.get_group());
        for (int i = me; i < N; i += 512) o.rank[i] = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(count[ids[i]]).fetch_add(1);
        sycl::group_barrier(it.get_group()); if (me == 0) { int at = 0; for (int e = 0; e < EXPERTS; e++) { start[e] = at; at += (count[e] + 7) / 8; } } sycl::group_barrier(it.get_group()); const int c = count[me]; uses[me] += uint32_t(c);
        for (int i = 0; i < (c + 7) / 8; i++) o.expert[start[me] + i] = me; for (int i = c; i < (c + 7) / 8 * 8; i++) o.token[start[me] * 8 + i] = -1;
        const int total = start[EXPERTS - 1] + (count[EXPERTS - 1] + 7) / 8; for (int i = total + me; i < J; i += 512) o.expert[i] = -1; for (int i = total * 8 + me; i < J * 8; i += 512) o.token[i] = -1;
        for (int i = me; i < N; i += 512) { const int row = start[ids[i]] * 8 + o.rank[i]; o.token[row] = i / USED; o.where[i] = row; } }); });
}
inline void count_uses(sycl::queue& q, const int* ids, uint32_t* uses) { q.parallel_for(sycl::range<1>(USED), [=](sycl::id<1> i) { uses[ids[i]] += 1; }); }
// Brings the tokens of every job together: [job][24 parts of 32][token][32] from the same layout by token.
inline void gather(sycl::queue& q, int n, Jobs o, ActM x, int8_t* xj, float* dj) {
    constexpr int B = LAT / 256; q.parallel_for(sycl::nd_range<1>(size_t(max_jobs(n)) * B, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), j = id / B; const int u = int(id % B); es::properties a4{es::alignment<4>}; es::simd<int, 1> ex = es::block_load<int, 1>(o.expert + j, a4); if (int(ex[0]) < 0) return;
        es::simd<int, 8> tk = es::block_load<int, 8>(o.token + j * 8, a4); es::simd<uint32_t, 512> b = 0u; es::simd<float, 16> dv = 0.0f;
#pragma unroll
        for (int t = 0; t < 8; t++) if (const int s = tk[t]; s >= 0) {
#pragma unroll
            for (int p = 0; p < 8; p++) b.template select<8, 1>(p * 64 + t * 8) = ld<8>(x.q + size_t(s / 8) * LAT * 8 + size_t(u * 8 + p) * 256 + s % 8 * 32);
#pragma unroll
            for (int h = 0; h < 2; h++) dv.template select<1, 1>(h * 8 + t) = es::block_load<float, 1>(x.d + size_t(s / 8) * (LAT / 16) + (u * 2 + h) * 8 + s % 8, a4); }
#pragma unroll
        for (int p = 0; p < 8; p++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(xj + j * LAT * 8 + (u * 8 + p) * 256), es::simd<uint32_t, 64>(b.template select<64, 1>(p * 64)), a4);
        es::block_store<float, 16>(dj + j * (LAT / 16) + u * 16, dv, a4); });
}
// MXFP4: 32 columns share a power of two; a weight is one of 0, 1, 2, 3, 4, 6, 8, 12 with a sign. Units of 16 rows x 128 columns:
// [4 parts][16 rows] exponents, then [4 parts][4 words][16 rows], laid out as Q4_0 (mixed_format.hpp).
constexpr int FP4_UNIT = 64 + 1024; constexpr size_t MAT = size_t(FF / 16) * (LAT / 128) * FP4_UNIT, BLOB = 2 * MAT;  // both matrices are the same size
inline void fp4_pack(const uint8_t* src, int N, int K, uint8_t* dst) {  // -0 becomes 0
    const size_t rb = size_t(K / 32) * 17; const __m128i top = _mm_set1_epi8(char(0x88)), low = _mm_set1_epi8(0x77);
    for (int r0 = 0; r0 < N; r0 += 16) for (int p = 0; p < K / 32; p++) { uint8_t* u = dst + (size_t(r0 / 16) * (K / 128) + p / 4) * FP4_UNIT; const uint8_t* b = src + r0 * rb + size_t(p) * 17; char* to = reinterpret_cast<char*>(u + 64 + p % 4 * 256);
        for (int r = 0; r < 16; r += 4) { __m128i x[4]; for (int k = 0; k < 4; k++) { const uint8_t* a = b + (r + k) * rb; u[p % 4 * 16 + r + k] = std::max<uint8_t>(a[0], 1); const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 1)); x[k] = _mm_xor_si128(v, _mm_andnot_si128(_mm_add_epi8(_mm_and_si128(v, low), low), _mm_and_si128(v, top))); }
            const __m128i a = _mm_unpacklo_epi32(x[0], x[1]), c = _mm_unpacklo_epi32(x[2], x[3]), d = _mm_unpackhi_epi32(x[0], x[1]), e = _mm_unpackhi_epi32(x[2], x[3]); auto put4 = [&](int w, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(to + (w * 16 + r) * 4), v); };
            put4(0, _mm_unpacklo_epi64(a, c)); put4(1, _mm_unpackhi_epi64(a, c)); put4(2, _mm_unpacklo_epi64(d, e)); put4(3, _mm_unpackhi_epi64(d, e)); } }
}
B4A_ESIMD U16 fp4(U16 x) {  // four weights, one per byte, from their low 4 bits
    U16 m = x & 0x07070707u, s = (x >> 3) & 0x01010101u, big = (m >> 2) & 0x01010101u, two = (m >> 1) & 0x01010101u, v = ((m & 0x01010101u) << 1) | 0x04040404u; v += v & ((two << 8) - two); v = m ^ ((m ^ v) & ((big << 8) - big)); return (v ^ ((s << 8) - s)) + s;
}
// acc: [token][16 rows] += 16 rows of w by T tokens, over units u0 .. u1 - 1. x: [32 columns][8 tokens][32], d: [128 columns][8 tokens].
template <int T> B4A_ESIMD void fp4_product(const uint8_t* w, const int8_t* x, const float* d, int u0, int u1, es::simd<float, 16 * T>& acc) {
    w += size_t(u0) * FP4_UNIT; for (int u = u0; u < u1; u++, w += FP4_UNIT) { es::simd<uint32_t, 16> eb = ld<16>(w); es::simd<uint8_t, 64> ex = eb.template bit_cast_view<uint8_t>(); F8 dx = es::block_load<float, 8>(d + size_t(u) * 8, es::properties{es::alignment<4>});
#pragma unroll
        for (int p = 0; p < 4; p++) { es::simd<uint32_t, 64> b = ld<64>(w + 64 + p * 256); es::simd<uint32_t, 128> v;
#pragma unroll
            for (int k = 0; k < 4; k++) { U16 z = b.template select<16, 1>(k * 16), lo = fp4(z), hi = fp4(z >> 4); v.template select<8, 1>(k * 8) = lo.template select<8, 1>(0); v.template select<8, 1>(64 + k * 8) = lo.template select<8, 1>(8); v.template select<8, 1>(32 + k * 8) = hi.template select<8, 1>(0); v.template select<8, 1>(96 + k * 8) = hi.template select<8, 1>(8); }
            es::simd<uint32_t, T * 8> xw = ld<T * 8>(x + (size_t(u) * 4 + p) * 256); es::simd<int8_t, T * 32> xv = xw.template bit_cast_view<int8_t>(); U16 e = (es::convert<uint32_t>(es::simd<uint8_t, 16>(ex.template select<16, 1>(p * 16))) - 1u) << 23; F16 f = e.template bit_cast_view<float>();
#pragma unroll
            for (int r = 0; r < 2; r++) { es::simd<uint32_t, 64> y = v.template select<64, 1>(r * 64); es::simd<int, 8 * T> o = es::xmx::dpas<8, T, int>(es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>()), xv); F8 g = f.template select<8, 1>(r * 8);
#pragma unroll
                for (int t = 0; t < T; t++) { F8 a = es::convert<float>(es::simd<int, 8>(o.template select<8, 1>(t * 8))); acc.template select<8, 1>(t * 16 + r * 8) += a * (g * float(dx[t])); } } } }
}
// One expert matrix (N x K) for each of J jobs. list: which jobs, or null for 0 .. J - 1; expert[job] < 0: nothing to do. T = 1: all jobs share
// the one token's input when `shared`. off: where in the expert the matrix begins. By list: is y laid out by place in the list, or by job?
// A thread takes G groups of 16 rows, or Q threads share one.
struct Run { const int *list, *expert; uint8_t* const* table; int jobs; };
template <int N, int K, int T, int Q, int G> void expert_mat(sycl::queue& q, Run r, size_t off, const int8_t* x, const float* d, bool shared, bool in_place, float* y, bool out_place) {
    static_assert(Q == 1 || G == 1); constexpr int R = N / 16 / G, U = K / 128, C = U / Q; static_assert(U % Q == 0 && N / 16 % G == 0); launch_esimd<Q, Q * 64 * T>(q, size_t(r.jobs) * R, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { if constexpr (Q > 1) es::slm_init<Q * 64 * T>(); es::properties a4{es::alignment<4>};
        const int me = int(it.get_local_linear_id()), id = int(it.get_group_linear_id()), at = id / R; int j = at; if (r.list) { es::simd<int, 1> l = es::block_load<int, 1>(r.list + at, a4); j = l[0]; } es::simd<int, 1> ex = es::block_load<int, 1>(r.expert + j, a4); const int e = ex[0]; if (e < 0) return; es::simd<uint64_t, 1> tp = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(r.table + e), es::properties{es::alignment<8>}); if (uint64_t(tp[0]) == 0) return;  // the CPU computes this one
        const uint8_t* w = reinterpret_cast<const uint8_t*>(uint64_t(tp[0])) + off; const size_t in = shared ? 0 : in_place ? at : j, to = out_place ? at : j;
        for (int g = id % R * G; g < (id % R + 1) * G; g++) { es::simd<float, 16 * T> acc = 0.0f; fp4_product<T>(w + size_t(g) * U * FP4_UNIT, x + in * K * 8, d + in * (K / 16), me * C, (me + 1) * C, acc);
            if constexpr (Q > 1) { es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T); }
#pragma unroll
            for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (to * T + t) * N + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), a4); } });
}
// The activation between the two matrices, as int8 in groups of 8 tokens, one job each. By place in the list.
inline void expert_act(sycl::queue& q, Run r, int T, const int* token, const float* y, ActM o) {
    constexpr int B = FF / 128; q.parallel_for(sycl::nd_range<1>(size_t(r.jobs) * T * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), row = id / B, at = row / T; const int b = int(id % B), t = int(row % T), j = r.list ? r.list[at] : int(at); if (r.expert[j] < 0 || !r.table[r.expert[j]] || (T > 1 && token[j * 8 + t] < 0)) return;
        float v[8]; _Pragma("unroll") for (int k = 0; k < 8; k++) v[k] = act(blk1(sg, y + id * 128 + k * 16)); m_quant<FF, false>(sg, sg.get_local_linear_id(), v, at * 8 + t, b, o); });
}
// Every token's 10 results, weighted, added and normalized. where = null: a single token, whose results are the rows in order. T: rows per job.
// table: if given, experts without a place in VRAM have no row here; what they add, already weighted, is in cpu.
inline void collect(sycl::queue& q, int n, int T, const float* y, const int* where, const float* share, const float* norm, ActM o, uint8_t* const* table = nullptr, const int* ids = nullptr, const float* cpu = nullptr) {
    per_token<LAT>(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums<LAT>& sums) { auto sg = it.get_sub_group(); const int b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(); float v[8] = {}, s = 0;
        if (cpu) { _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, cpu + t * LAT + b * 128 + r * 16); }
        for (int k = 0; k < USED; k++) { if (table && !table[ids[t * USED + k]]) continue; const float a = share[t * USED + k]; int row = k; if (where) { row = where[t * USED + k]; row = row / 8 * T + row % 8; } const float* p = y + size_t(row) * LAT + b * 128; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += a * blk1(sg, p + r * 16); }
        _Pragma("unroll") for (int r = 0; r < 8; r++) s += v[r] * v[r]; sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / LAT + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16); m_quant<LAT>(sg, sg.get_local_linear_id(), v, t, b, o); });
}
} // namespace b4a::nemo
