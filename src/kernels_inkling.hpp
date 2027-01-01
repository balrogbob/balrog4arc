// The kernels of an Inkling 2 model, with or without its loop. One set serves both a pass of a few tokens and a prompt in batches.
// Reference: llama.cpp src/models/inkling2.cpp and inkling2-loop.cpp.
// n: tokens, t: token, h: head. Buffers that XMX instructions read hold groups of 8 tokens, so they are always a multiple of 8 long.
#pragma once
#include "kernels_mixed.hpp"
#include "kernels_tq.hpp"

namespace b4a::ink {
constexpr int E = 2304, H = 24, KVH = 8, D = 128, QD = H * D, KV = KVH * D, REL = 16, EXTENT = 1024, FF = 1152, EXPERTS = 128, USED = 8, RANK = 64, CONV = 4, PAST = 16;
constexpr int CHANNELS = 2 * KV + 2 * E;                // what the convolutions of one layer remember: k, v, attention output, FFN output
constexpr int EDGE = 16, BIAS_ROW = 1088;               // a row of the position table: EDGE values before the 1024 distances, the rest after them
constexpr float CLIP = 22.627416610717773f, REL_CLIP = 8.0f, SITU = 4.0f, SITU_LINEAR = 25.0f, EXPERT_SCALE = 8.0f, SOFTCAP = 30.0f, EPS = 1e-6f;
template <class T> inline void put(const sycl::sub_group& sg, T* p, T v) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v); }
// What changes from pass to pass. Recorded kernels read it from memory.
struct Win { int pos, pad[14], base; };  // base: the first position that the layers without a window find in their rows, a multiple of 64 (0, unless older ones are packed: far_inkling.hpp)

// ---- Matrices of 16-bit floats, for the small ones that steer a layer. Weights: [8 rows][16 columns][pair of columns][row][2].
struct HJob { const half* w; const half* x; float* y; };
struct HJobs { HJob j[3]; };
inline size_t half_size(int N, int K) { return size_t((N + 7) / 8) * K * 8; }
inline void half_pack(const float* row, int r, int K, half* dst) { half* g = dst + size_t(r / 8) * K * 8; for (int k = 0; k < K; k++) g[(k / 16 * 64 + (k % 16) / 2 * 8 + r % 8) * 2 + k % 2] = half(row[k]); }
// The same for 64 columns and many rows, which must be a multiple of 8: one thread takes G blocks of 8 rows. With a thread per block, a batch of 1024
// tokens started 221,000 threads of 4 matrix steps each for the loop's controllers. On the A770M that step was the first one unfinished in a driver reset.
inline void half_up(sycl::queue& q, int J, HJobs jobs, int N, int n) {
    constexpr int K = 64; const int R = N / 8, B = (n + 7) / 8, G = std::min(n <= 8 ? 4 : 16, R), P = (R + G - 1) / G; if (N % 8) throw std::logic_error("half_up: bad shape");
    const half *w0 = jobs.j[0].w, *w1 = jobs.j[1].w, *w2 = jobs.j[2].w, *x0 = jobs.j[0].x, *x1 = jobs.j[1].x, *x2 = jobs.j[2].x; float *y0 = jobs.j[0].y, *y1 = jobs.j[1].y, *y2 = jobs.j[2].y;
    q.parallel_for(sycl::nd_range<1>(size_t(J) * P * B, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), first = id % P * G, b = id / P % B, at = id / P / B; const half *w = (at == 0 ? w0 : at == 1 ? w1 : w2) + size_t(first) * K * 8, *x = (at == 0 ? x0 : at == 1 ? x1 : x2) + size_t(b) * 8 * K; float* y = (at == 0 ? y0 : at == 1 ? y1 : y2) + size_t(b) * 8 * N;
        es::simd<uint32_t, 256> xv;  // [16 columns][token][pair]
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
            for (int t = 0; t < 8; t++) xv.template select<8, 1>(s * 64 + t * 8) = ld<8>(x + t * K + s * 16);
        const int end = std::min(first + G, R), tokens = std::min(8, n - b * 8);
        for (int r = first; r < end; r++, w += K * 8) { es::simd<float, 64> acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; s++) { es::simd<uint32_t, 64> wv = ld<64>(w + s * 128), xs = xv.template select<64, 1>(s * 64); acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(wv.template bit_cast_view<half>()), es::simd<half, 128>(xs.template bit_cast_view<half>())); }
#pragma unroll
            for (int t = 0; t < 8; t++) if (t < tokens) es::block_store<float, 8>(y + size_t(t) * N + r * 8, es::simd<float, 8>(acc.template select<8, 1>(t * 8)), es::properties{es::alignment<4>}); }
    });
}
// y[t][N] = W x[t] for J matrices of the same shape. Q threads share 8 rows. Rows of y past N - 1 are not written.
template <int Q> void half_mm(sycl::queue& q, int J, HJobs jobs, int N, int K, int n) {
    const int R = (N + 7) / 8, B = (n + 7) / 8, S = K / 16 / Q; if (K % 16 || K / 16 % Q) throw std::logic_error("half_mm: bad shape"); if constexpr (Q == 1) if (K == 64 && N % 8 == 0) return half_up(q, J, jobs, N, n);
    // Chosen from plain values: indexing an array of jobs put it in private memory.
    const half *w0 = jobs.j[0].w, *w1 = jobs.j[1].w, *w2 = jobs.j[2].w, *x0 = jobs.j[0].x, *x1 = jobs.j[1].x, *x2 = jobs.j[2].x; float *y0 = jobs.j[0].y, *y1 = jobs.j[1].y, *y2 = jobs.j[2].y;
    q.parallel_for(sycl::nd_range<1>(size_t(J) * R * B * Q, Q), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        if constexpr (Q > 1) es::slm_init<Q * 256>(); const int me = int(it.get_local_linear_id()), id = int(it.get_group_linear_id()), r = id % R, b = id / R % B, at = id / R / B; const half *jw = at == 0 ? w0 : at == 1 ? w1 : w2, *jx = at == 0 ? x0 : at == 1 ? x1 : x2; float* jy = at == 0 ? y0 : at == 1 ? y1 : y2;
        const half* w = jw + (size_t(r) * K / 16 + me * S) * 128; const half* x = jx + size_t(b) * 8 * K + me * S * 16; es::simd<float, 64> acc = 0.0f;  // [token][row]
        for (int s = 0; s < S; s++, w += 128, x += 16) { es::simd<uint32_t, 64> wv = ld<64>(w), xv;
#pragma unroll
            for (int t = 0; t < 8; t++) xv.template select<8, 1>(t * 8) = ld<8>(x + t * K);
            acc = es::xmx::dpas<8, 8, float>(acc, es::simd<half, 128>(wv.template bit_cast_view<half>()), es::simd<half, 128>(xv.template bit_cast_view<half>())); }
        if constexpr (Q > 1) { es::slm_block_store<float, 64>(me * 256, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 64>(o * 256); }
        const int left = N - r * 8;
#pragma unroll
        for (int t = 0; t < 8; t++) if (b * 8 + t < n) { float* y = jy + size_t(b * 8 + t) * N + r * 8; es::simd<float, 8> v = acc.template select<8, 1>(t * 8); if (left >= 8) es::block_store<float, 8>(y, v, es::properties{es::alignment<4>}); else es::scatter<float, 8>(y, es::simd<uint32_t, 8>(0u, 4u), v, es::simd<uint32_t, 8>(0u, 1u) < uint32_t(left)); }
    });
}

// ---- The residual stream. Work-groups of 288 items handle one token: each sub-group 128 of the 2304 values.
constexpr int LINE = E / 8, GROUPS = LINE / 16;
// Adds up one value per sub-group over the whole work-group, through local memory. at: which of several sums.
struct Sums { sycl::local_accessor<float, 1> m; void give(const sycl::nd_item<1>& it, int at, float v) const { auto sg = it.get_sub_group(); const float s = sum_sg(sg, v); if (sg.get_local_linear_id() == 0) m[at * GROUPS + sg.get_group_linear_id()] = s; }
    float take(int at) const { float s = 0; for (int i = 0; i < GROUPS; i++) s += m[at * GROUPS + i]; return s; } };
template <class Fn> void per_token(sycl::queue& q, int n, int sums, Fn&& f) {
    q.submit([&](sycl::handler& h) { Sums s{sycl::local_accessor<float, 1>(size_t(sums) * GROUPS, h)}; h.parallel_for(sycl::nd_range<1>(size_t(n) * LINE, LINE), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { f(it, s); }); });
}
// out = x / rms(x), for a block that later layers mix in.
inline void keep_norm(sycl::queue& q, int n, const float* x, float* out) {
    per_token(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums& sums) { auto sg = it.get_sub_group(); const size_t at = it.get_group_linear_id() * E + sg.get_group_linear_id() * 128; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, x + at + r * 16); s += v[r] * v[r]; } sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS);
        _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, out + at + r * 16, v[r] * f); });
}
struct Mix { const float* state[5]; int states; const float* query; int queries; };  // state: normalized blocks; the current one is added to them. queries: [queries][E], or null for no mixing
// Where a normalized input goes: int8 for XMX in groups of 8 tokens, 16-bit floats, or int8 token by token (for the experts, which regroup it).
struct Input { ActM a{}; half* h = nullptr; int8_t* tq = nullptr; float* td = nullptr; float* f = nullptr; };
struct Inputs { Input i[3]; };
inline void give(const sycl::sub_group& sg, int ln, const float* v, size_t t, int b, const Input& o) {
    if (o.a.q) m_quant<E>(sg, ln, v, t, b, o.a);
    if (o.h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.h + t * E + b * 128 + r * 16, half(v[r]));
    if (o.f) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.f + t * E + b * 128 + r * 16, v[r]);
    if (o.tq) { float mx = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) mx = sycl::fmax(mx, sycl::fabs(v[r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.tq + t * E + b * 128 + r * 16, int8_t(sycl::rint(v[r] * inv))); if (ln == 0) o.td[t * GROUPS + b] = mx * (1.0f / 127.0f); }
}
// Attention over the depth: scores the earlier blocks and x against a learned query and adds them up. Then either normalizes and quantizes the
// result (norms set), or leaves it in plain for the loop's controllers.
inline void mix_in(sycl::queue& q, int n, Mix m, const float* x, std::array<const float*, 3> norms, Inputs out, float* plain) {
    const int S = m.states, Q = m.queries; const bool mixing = m.query != nullptr;
    per_token(q, n, 1 + 5 * 3, [=](const sycl::nd_item<1>& it, const Sums& sums) { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 128; float cur[8], f = 1, w[3][5] = {};
        { float s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { cur[r] = blk1(sg, x + at + r * 16); s += cur[r] * cur[r]; } sums.give(it, 0, s); }
        if (mixing) {
            for (int k = 0; k < Q; k++) { const float* qp = m.query + size_t(k) * E + b * 128; float d = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) d += cur[r] * blk1(sg, qp + r * 16); sums.give(it, 1 + k * 5 + S, d);
                for (int j = 0; j < S; j++) { float e = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) e += blk1(sg, m.state[j] + at + r * 16) * blk1(sg, qp + r * 16); sums.give(it, 1 + k * 5 + j, e); } }
            sycl::group_barrier(it.get_group()); f = sycl::rsqrt(sums.take(0) / E + EPS);
            for (int k = 0; k < Q; k++) { float top = -1e30f, all = 0; for (int j = 0; j <= S; j++) { w[k][j] = sums.take(1 + k * 5 + j) * (j == S ? f : 1.0f) * (1.0f / 48.0f); top = sycl::fmax(top, w[k][j]); } for (int j = 0; j <= S; j++) { w[k][j] = sycl::exp(w[k][j] - top); all += w[k][j]; } for (int j = 0; j <= S; j++) w[k][j] /= all; }
            sycl::group_barrier(it.get_group());
        }
        for (int k = 0; k < Q; k++) { float v[8], s = 0;
            if (mixing) { _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = cur[r] * f * w[k][S]; for (int j = 0; j < S; j++) _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += w[k][j] * blk1(sg, m.state[j] + at + r * 16); }
            else _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = cur[r];
            if (plain) { _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, plain + size_t(k) * n * E + at + r * 16, v[r]); continue; }
            _Pragma("unroll") for (int r = 0; r < 8; r++) s += v[r] * v[r]; sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float g = sycl::rsqrt(sums.take(0) / E + EPS); sycl::group_barrier(it.get_group());
            _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= g * blk1(sg, norms[k] + b * 128 + r * 16); give(sg, ln, v, t, b, out.i[k]); }
    });
}
// The loop's messages. From the pass before, two states are kept: its last block and its output. Each controller mixes them with its own query.
// z: [norm(input) | norm(message)] for the controller's first matrix. x: [cx][n][E], one input for all controllers (cx = 1) or one each.
inline void messages(sycl::queue& q, int n, int C, const float* s0, const float* s1, const float* query, const float* x, int cx, float* msg, half* z) {
    per_token(q, n * C, 4, [=](const sycl::nd_item<1>& it, const Sums& sums) { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(), t = g % n, c = g / n; const int b = sg.get_group_linear_id(); const size_t at = t * E + b * 128; const float *qp = query + c * E + b * 128, *xp = x + (cx > 1 ? c : 0) * n * E + at;
        float d0 = 0, d1 = 0, v[8], u[8], s = 0, r2 = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { const float y = blk1(sg, qp + r * 16); d0 += y * blk1(sg, s0 + at + r * 16); d1 += y * blk1(sg, s1 + at + r * 16); u[r] = blk1(sg, xp + r * 16); s += u[r] * u[r]; }
        sums.give(it, 0, d0); sums.give(it, 1, d1); sums.give(it, 2, s); sycl::group_barrier(it.get_group()); const float w1 = 1.0f / (1.0f + sycl::exp((sums.take(0) - sums.take(1)) * (1.0f / 48.0f))), w0 = 1.0f - w1, fx = sycl::rsqrt(sums.take(2) / E + EPS);
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = w0 * blk1(sg, s0 + at + r * 16) + w1 * blk1(sg, s1 + at + r * 16); r2 += v[r] * v[r]; put(sg, msg + c * n * E + at + r * 16, v[r]); }
        sums.give(it, 3, r2); sycl::group_barrier(it.get_group()); const float fm = sycl::rsqrt(sums.take(3) / E + EPS); half* to = z + g * 2 * E + b * 128; if (n % 8) to = z + (c * ((n + 7) / 8 * 8) + t) * 2 * E + b * 128;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { put(sg, to + r * 16, half(u[r] * fx)); put(sg, to + E + r * 16, half(v[r] * fm)); } });
}
// The 64 numbers between a controller's two matrices, as 16-bit floats.
inline void to_half(sycl::queue& q, const float* x, half* y, size_t n) { q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { y[i] = half(x[i]); }); }
// input <- (1 - tanh(forget)) * input + tanh(gain) * message, then the norm. gf: [c][t][gain E | forget E].
inline void control(sycl::queue& q, int n, int C, const float* x, int cx, const float* msg, const float* gf, std::array<const float*, 3> norms, Inputs out) {
    per_token(q, n * C, 1, [=](const sycl::nd_item<1>& it, const Sums& sums) { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(), t = g % n, c = g / n; const int ln = sg.get_local_linear_id(), b = sg.get_group_linear_id(); const size_t at = t * E + b * 128; const float *xp = x + (cx > 1 ? c : 0) * n * E + at, *mp = msg + c * n * E + at, *gp = gf + g * 2 * E + b * 128; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const float u = blk1(sg, xp + r * 16); v[r] = u - sycl::tanh(blk1(sg, gp + E + r * 16)) * u + sycl::tanh(blk1(sg, gp + r * 16)) * blk1(sg, mp + r * 16); s += v[r] * v[r]; }
        sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float f = sycl::rsqrt(sums.take(0) / E + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norms[c] + b * 128 + r * 16); give(sg, ln, v, t, b, out.i[c]); });
}

// ---- Short convolutions over this token and the 3 before it. past: the last 16 inputs, by position. Passes of up to 8 tokens store theirs here,
// where a guess that turns out wrong is simply overwritten; batches call keep_past afterwards.
inline float before(const float* in, const float* past, int pos, int t, int c, int back) { return t >= back ? in[size_t(t - back) * 0 + 0] : past[0]; }
inline void keep_past(sycl::queue& q, int n, int C, const float* in, float* past, int channel, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(3) * C, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const size_t i = it.get_global_linear_id(), r = i / C, c = i % C; past[size_t((win->pos + n - 3 + int(r)) & (PAST - 1)) * CHANNELS + channel + c] = in[(size_t(n) - 3 + r) * C + c]; });
}
// out = (x + conv(x)) / sqrt(5) + add. w: [4 taps, oldest first][E].
inline void conv_add(sycl::queue& q, int n, const float* x, const float* w, float* past, int channel, const float* add, float* out, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() & ~size_t(15), t = g / E, c = g % E; const float* ring = past + channel + c; const int p = win->pos + int(t);
        const float v = blk1(sg, x + g); float s = v + v * blk1(sg, w + 3 * E + c); _Pragma("unroll") for (int b = 1; b < CONV; b++) s += blk1(sg, w + (3 - b) * E + c) * blk1(sg, int(t) >= b ? x + g - size_t(b) * E : ring + size_t((p - b) & (PAST - 1)) * CHANNELS);
        s *= 0.4472135954999579f; if (add) s += blk1(sg, add + g); put(sg, out + g, s); if (n <= 8) put(sg, past + size_t(p & (PAST - 1)) * CHANNELS + channel + c, v); });
}

// ---- The cache. Keys: [8 positions][head][32 words][position], values: [16 positions][head][channel][position], as the matrix unit reads them.
struct Cache { int8_t *k, *v; half *ks, *vs; int mask; };  // ks, vs: one scale per head and position. mask: the layers with a window reuse their rows
constexpr int row_bytes(int bits) { return 2 * KV * bits / 8 + 4 * KVH; }
// BITS 4, 3 or 2, only for layers without a window: that many bits a value (kernels_tq.hpp). Keys: [8 positions][head][4 * BITS words of a row][position], values: [16 positions][head][4 * BITS words][position].
template <int BITS> inline void keep_tq(const sycl::sub_group& sg, const float* v, bool isv, size_t at, int h, Cache c) { const float s = store_tq<BITS>(sg, v, isv ? c.v + ((at / 16) * KVH + h) * 256 * BITS + at % 16 * 4 : c.k + ((at / 8) * KVH + h) * 128 * BITS + at % 8 * 4, isv ? 16 : 8); if (sg.get_local_linear_id() == 0) (isv ? c.vs : c.ks)[at * KVH + h] = half(s); }
// Convolves k and v, limits the length of k, normalizes v, and stores both. dk, dv: extra taps that depend on the input, [t][head][4, newest first], or null.
template <int BITS = 8> void keep_kv(sycl::queue& q, int n, const float* ki, const float* vi, const float* kw, const float* vw, const float* dk, const float* dv, float* past, Cache c, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 2 * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / (2 * KVH), h = g % KVH; const bool isv = g % (2 * KVH) >= KVH;
        const float *in = isv ? vi : ki, *w = isv ? vw : kw, *dyn = isv ? dv : dk; const int p = win->pos + t; float* ring = past + (isv ? KV : 0) + h * D; float v[8], tap[4] = {}; if (dyn) _Pragma("unroll") for (int b = 0; b < CONV; b++) tap[b] = dyn[(size_t(t) * KVH + h) * CONV + b];
        const float f = dyn ? 1.0f / 3.0f : 0.4472135954999579f; float s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int c0 = h * D + r * 16; const float x = blk1(sg, in + size_t(t) * KV + c0); float a = x + x * (blk1(sg, w + 3 * KV + c0) + tap[0]);
            _Pragma("unroll") for (int b = 1; b < CONV; b++) a += (blk1(sg, w + (3 - b) * KV + c0) + tap[b]) * blk1(sg, t >= b ? in + size_t(t - b) * KV + c0 : ring + size_t((p - b) & (PAST - 1)) * CHANNELS + r * 16);
            v[r] = a * f; s += v[r] * v[r]; if (n <= 8) put(sg, ring + size_t(p & (PAST - 1)) * CHANNELS + r * 16, x); }
        s = sum_sg(sg, s); const float z = isv ? sycl::rsqrt(s / D + EPS) : CLIP / sycl::fmax(sycl::sqrt(s), CLIP); float m = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] *= z; m = sycl::fmax(m, sycl::fabs(v[r])); } if constexpr (BITS < 8) { tq_mix<8>(sg, v, false); keep_tq<BITS>(sg, v, isv, size_t(p & c.mask), h, c); return; } m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
        const float inv = m > 0 ? 127.0f / m : 0.0f; const size_t at = size_t(p & c.mask); if (ln == 0) (isv ? c.vs : c.ks)[at * KVH + h] = half(m * (1.0f / 127.0f));
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int ch = r * 16 + ln; const int8_t x = int8_t(sycl::rint(v[r] * inv)); if (isv) c.v[((at / 16) * KVH + h) * 2048 + ch * 16 + at % 16] = x; else c.k[((at / 8) * KVH + h) * 1024 + (ch / 4) * 32 + (at % 8) * 4 + ch % 4] = x; } });
}
// Queries: scaled per channel, limited in length, int8: [8 tokens][head][32 channels][token][32]. Also the weights of the 16 position curves.
template <int BITS = 8> void ask(sycl::queue& q, int n, const float* qf, const float* rel, int rel_row, const float* qw, const float* rw, bool log_scaled, int8_t* qo, float* qs, half* ro, const float* tau) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / H, h = g % H; float v[8], s = 0, m = 0; const float scale = log_scaled ? tau[t] : 1.0f;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = blk1(sg, qf + size_t(g) * D + r * 16) * blk1(sg, qw + h * D + r * 16); s += v[r] * v[r]; } const float z = scale * CLIP / sycl::fmax(sycl::sqrt(sum_sg(sg, s)), CLIP);
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= z; if constexpr (BITS < 8) tq_mix<8>(sg, v, false); _Pragma("unroll") for (int r = 0; r < 8; r++) m = sycl::fmax(m, sycl::fabs(v[r])); m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const float inv = m > 0 ? 127.0f / m : 0.0f; const size_t at = size_t(t / 8) * H + h; if (ln == 0) qs[at * 8 + t % 8] = m * (1.0f / 127.0f) * 0.08838834764831845f;
        _Pragma("unroll") for (int r = 0; r < 8; r++) qo[at * 1024 + r / 2 * 256 + t % 8 * 32 + r % 2 * 16 + ln] = int8_t(sycl::rint(v[r] * inv));
        const float u = blk1(sg, rel + size_t(t) * rel_row + h * REL) * blk1(sg, rw + h * REL), y = REL_CLIP / sycl::fmax(sycl::sqrt(sum_sg(sg, u * u)), REL_CLIP); put(sg, ro + size_t(g) * REL, half(u * y * scale)); });
}
// What each distance adds to a score: [t][head][EDGE | farthest .. nearest | past the token]. In a layer with a window, the entries before the
// window are minus infinity, as are those after the token itself in every layer. curves: half_pack of the 1024 rows, farthest first.
inline void position_bias(sycl::queue& q, int n, const half* ro, const half* curves, bool window, half* out) {
    const int B = (n + 7) / 8 * 8; q.parallel_for(sycl::nd_range<1>(size_t(B) * (H / 8) * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int g = int(it.get_group_linear_id()), e = int(it.get_local_linear_id()); const half* x = ro + size_t(g) * 8 * REL; half* to = out + size_t(g) * 8 * BIAS_ROW; es::simd<uint32_t, 64> xw = ld<64>(x); es::simd<half, 128> xv = xw.template bit_cast_view<half>(); es::simd<half, 512> o;  // [head][64 distances]
#pragma unroll
        for (int r = 0; r < 8; r++) { es::simd<uint32_t, 64> cw = ld<64>(curves + (e * 8 + r) * 128); es::simd<float, 64> y = es::xmx::dpas<8, 8, float>(es::simd<half, 128>(cw.template bit_cast_view<half>()), xv); es::simd<half, 64> yh = es::convert<half>(y);
#pragma unroll
            for (int h = 0; h < 8; h++) o.template select<8, 1>(h * 64 + r * 8) = yh.template select<8, 1>(h * 8); }
        const half none = half(-std::numeric_limits<float>::infinity());
#pragma unroll
        for (int h = 0; h < 8; h++) { es::simd<half, 64> line = o.template select<64, 1>(h * 64); es::block_store<half, 64>(to + h * BIAS_ROW + EDGE + e * 64, line, es::properties{es::alignment<4>});
            if (e == 0) es::block_store<half, EDGE>(to + h * BIAS_ROW, es::simd<half, EDGE>(window ? none : half(0.0f)), es::properties{es::alignment<4>}); if (e == 15) es::block_store<half, 32>(to + h * BIAS_ROW + EDGE + 1024, es::simd<half, 32>(none), es::properties{es::alignment<4>}), es::block_store<half, 16>(to + h * BIAS_ROW + EDGE + 1056, es::simd<half, 16>(none), es::properties{es::alignment<4>}); }
    });
}
B4A_ESIMD es::simd<float, 16> bias_at(const half* row, int e) {  // entries e .. e + 15, where 0 is the farthest distance
    e = (e < -EDGE ? -EDGE : e > EXTENT ? EXTENT : e) + EDGE; es::simd<uint32_t, 16> w = ld<16>(row + (e & ~1)); es::simd<half, 32> a = w.template bit_cast_view<half>(); es::simd<half, 16> r; if (e & 1) r = a.template select<16, 1>(1); else r = a.template select<16, 1>(0); return es::convert<float>(r);
}
// One head for 8 tokens through the whole history, or the last 1024 positions. P teams share the positions. A team is 4 threads: each scores 16
// of the round's 64 positions and leaves their weights in local memory, then sums 32 of the 128 value channels over all 64.
// Every token may also look at nothing: that choice has its own score, sink, and adds zeros. The softmax runs against the largest score so far.
template <int P, int BITS = 8> void attend(sycl::queue& q, int n, bool window, const int8_t* qi, const float* qs, const half* bias, const float* sink, int sink_row, Cache c, float* out, const Win* win, float* tops = nullptr, float* sums = nullptr) {  // tops, sums: each token's and head's largest score and sum of weights, for joining this with packed tokens
    constexpr int WG = 4 * P, TEAM = 4 * 256 + 4 * 32 + 4 * 32, SLM = P * TEAM + WG * (1024 + 64); const int G = (n + 7) / 8;
    launch_esimd<WG, SLM>(q, size_t(G) * H, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int g = int(it.get_group_linear_id()), id = int(it.get_local_linear_id()), me = id & 3, team = id >> 2, h = g % H, tg = g / H, kvh = h / (H / KVH), p0 = win->pos + tg * 8, first = window ? (p0 > 1023 ? p0 - 1023 : 0) : win->base, last = win->pos + (n < tg * 8 + 8 ? n : tg * 8 + 8) - 1;
        const int r0 = first >> 6, rounds = (last >> 6) - r0 + 1, turns = (rounds + P - 1) / P, WT = team * TEAM, MX = WT + 1024, SM = MX + 128; const int8_t* Q = qi + size_t(g) * 1024; es::simd<int8_t, BITS < 8 ? 1 : 1024> query;  // less than 8 bits needs the registers for other things, and reads the questions again each time
        if constexpr (BITS == 8)
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<uint32_t, 64> w = ld<64>(Q + i * 256); query.template select<256, 1>(i * 256) = w.template bit_cast_view<int8_t>(); }
        es::simd<float, 8> scale = es::block_load<float, 8>(qs + size_t(g) * 8, es::properties{es::alignment<4>}), M = -1e9f, S = 0.0f; es::simd<float, 256> acc = 0.0f;  // [channel][token]
        for (int turn = 0; turn < turns; turn++) { const int r = r0 + turn * P + team, base = r * 64 + me * 16; const bool on = r - r0 < rounds; es::simd<float, 128> s; es::simd<float, 8> m = -1e30f;  // s: [token][position]
            if (on) { const size_t row = size_t(base & c.mask); es::simd<uint32_t, 4 * KVH> kw = ld<4 * KVH>(c.ks + row * KVH), kx = ld<4 * KVH>(c.ks + (row + 8) * KVH);
#pragma unroll
                for (int b = 0; b < 2; b++) { const int8_t* K = c.k + ((row / 8 + b) * KVH + kvh) * 128 * BITS; es::simd<int, 64> o = 0;
#pragma unroll
                    for (int i = 0; i < 4; i++) { es::simd<uint32_t, 64> w; if constexpr (BITS < 8) { es::simd<uint32_t, 16> lo = ld<16>(K + i * 64), hi = 0u; if constexpr (BITS == 4) hi = ld<16>(K + 256 + i * 64); else if constexpr (BITS == 3) { es::simd<uint32_t, 8> up = ld<8>(K + 256 + i * 32); hi.template select<8, 1>(0) = up & 0xFFFFu; hi.template select<8, 1>(8) = up >> 16; }
#pragma unroll
                            for (int j = 0; j < 4; j++) { es::simd<uint32_t, 16> u = values4v<tq_format(BITS), 16>(lo, hi, j); w.template select<8, 1>(j * 8) = u.template select<8, 1>(0); w.template select<8, 1>(32 + j * 8) = u.template select<8, 1>(8); } } else w = ld<64>(K + i * 256); if constexpr (BITS < 8) { es::simd<uint32_t, 64> y = ld<64>(Q + i * 256); o = es::xmx::dpas<8, 8, int32_t>(o, es::simd<int8_t, 256>(w.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>())); }
                        else o = es::xmx::dpas<8, 8, int32_t>(o, es::simd<int8_t, 256>(w.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(query.template select<256, 1>(i * 256))); }
                    es::simd<half, 8 * KVH> kh; if (b) kh = kx.template bit_cast_view<half>(); else kh = kw.template bit_cast_view<half>(); es::simd<half, 8> ksh = kh.template select<8, KVH>(kvh); es::simd<float, 8> ks = es::convert<float>(ksh); es::simd<float, 64> f = es::convert<float>(o);
#pragma unroll
                    for (int t = 0; t < 8; t++) s.template select<8, 1>(t * 16 + b * 8) = f.template select<8, 1>(t * 8) * ks * float(scale[t]); }
#pragma unroll
                for (int t = 0; t < 8; t++) { s.template select<16, 1>(t * 16) += bias_at(bias + (size_t(tg * 8 + t) * H + h) * BIAS_ROW, base - (p0 + t) + 1023); m[t] = es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(t * 16))); } }
            es::slm_block_store<float, 8>(MX + me * 32, m); es::barrier(); es::simd<float, 32> all = es::slm_block_load<float, 32>(MX); es::simd<float, 8> top = M;
#pragma unroll
            for (int i = 0; i < 4; i++) top = es::max(top, es::simd<float, 8>(all.template select<8, 1>(i * 8)));
            es::simd<float, 8> keep = es::exp(es::max(es::simd<float, 8>(M - top), -80.0f)), mine = 0.0f; M = top;
            if (on) { es::simd<half, 128> w;  // [pair of positions][token][2]
#pragma unroll
                for (int t = 0; t < 8; t++) { es::simd<float, 16> x = s.template select<16, 1>(t * 16) - float(top[t]); es::simd_mask<16> off = x < -16.1f; x = es::exp(es::max(x, -20.0f)); x.merge(0.0f, off); mine[t] = es::reduce<float>(x, std::plus<>()); es::simd<half, 16> y = es::convert<half>(x);
                    w.template select<8, 16>(t * 2) = y.template select<8, 2>(0); w.template select<8, 16>(t * 2 + 1) = y.template select<8, 2>(1); }
                es::slm_block_store<uint32_t, 64>(WT + me * 256, es::simd<uint32_t, 64>(w.template bit_cast_view<uint32_t>())); }
            es::slm_block_store<float, 8>(SM + me * 32, mine); es::barrier(); all = es::slm_block_load<float, 32>(SM); S *= keep;
#pragma unroll
            for (int i = 0; i < 32; i++) acc.template select<8, 1>(i * 8) *= keep;
            if (on)
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<float, 8> part = all.template select<8, 1>(b * 8); if (es::hmax<float>(part) > 0.0f) { S += part; const size_t row = size_t((r * 64 + b * 16) & c.mask); es::simd<uint32_t, 8 * KVH> sw = ld<8 * KVH>(c.vs + row * KVH); es::simd<half, 16 * KVH> sh = sw.template bit_cast_view<half>(); es::simd<half, 16> vsh = sh.template select<16, KVH>(kvh); es::simd<float, 16> vs = es::convert<float>(vsh);
                es::simd<uint32_t, 64> ww = es::slm_block_load<uint32_t, 64>(WT + b * 256); es::simd<half, 128> w = ww.template bit_cast_view<half>(); const int8_t* V = c.v + ((row / 16) * KVH + kvh) * 256 * BITS + me * (BITS < 8 ? 128 : 512);
#pragma unroll
                for (int i = 0; i < 4; i++) { es::simd<int8_t, 128> x; if constexpr (BITS < 8) { es::simd<uint32_t, 16> l = ld<16>(V + i / 2 * 64), h2 = 0u; if constexpr (BITS == 4) h2 = ld<16>(V + 512 + i / 2 * 64); else if constexpr (BITS == 3) { h2 = ld<16>(V + 512 - me * 64); if (i / 2) h2 >>= 16; else h2 &= 0xFFFFu; }
#pragma unroll
                        for (int j = 0; j < 2; j++) { es::simd<uint32_t, 16> u = values4v<tq_format(BITS), 16>(l, h2, i % 2 * 2 + j); es::simd<int8_t, 64> y = u.template bit_cast_view<int8_t>();
#pragma unroll
                            for (int k = 0; k < 4; k++) x.template select<16, 1>((j * 4 + k) * 16) = y.template select<16, 4>(k); } } else { es::simd<uint32_t, 32> u = ld<32>(V + i * 128); x = u.template bit_cast_view<int8_t>(); } es::simd<half, 128> A;
#pragma unroll
                    for (int k = 0; k < 8; k++) { es::simd<int8_t, 16> xb = x.template select<16, 1>(k * 16); es::simd<float, 16> xf = es::convert<float>(xb); xf *= vs; A.template select<16, 1>(k * 16) = es::convert<half>(xf); }
                    es::simd<float, 64> old = acc.template select<64, 1>(i * 64); acc.template select<64, 1>(i * 64) = es::xmx::dpas<8, 8, float>(old, w, A); } } }
            es::barrier(); }
        if (P > 1) { constexpr int AT = P * TEAM;
            es::slm_block_store<float, 8>(AT + WG * 1024 + id * 64, M); es::slm_block_store<float, 8>(AT + WG * 1024 + id * 64 + 32, S);
#pragma unroll
            for (int i = 0; i < 4; i++) es::slm_block_store<float, 64>(AT + id * 1024 + i * 256, es::simd<float, 64>(acc.template select<64, 1>(i * 64)));
            es::barrier(); if (team) return; es::simd<float, 8> top = M; for (int o = 1; o < P; o++) top = es::max(top, es::slm_block_load<float, 8>(AT + WG * 1024 + (o * 4 + me) * 64)); es::simd<float, 8> k = es::exp(es::max(es::simd<float, 8>(M - top), -80.0f)); S *= k;
#pragma unroll
            for (int i = 0; i < 32; i++) acc.template select<8, 1>(i * 8) *= k;
            for (int o = 1; o < P; o++) { const int from = o * 4 + me; es::simd<float, 8> z = es::exp(es::max(es::simd<float, 8>(es::slm_block_load<float, 8>(AT + WG * 1024 + from * 64) - top), -80.0f)); S += z * es::slm_block_load<float, 8>(AT + WG * 1024 + from * 64 + 32);
#pragma unroll
                for (int i = 0; i < 4; i++) { es::simd<float, 64> a = es::slm_block_load<float, 64>(AT + from * 1024 + i * 256);
#pragma unroll
                    for (int j = 0; j < 8; j++) acc.template select<8, 1>(i * 64 + j * 8) += a.template select<8, 1>(j * 8) * z; } }
            M = top; }
#pragma unroll
        for (int t = 0; t < 8; t++) if (tg * 8 + t < n) { es::simd<float, 1> zs = es::exp(es::min(es::max(es::simd<float, 1>(sink[size_t(tg * 8 + t) * sink_row + h] - float(M[t])), -80.0f), 80.0f)); const float zero = zs[0]; if (tops && me == 0) { const size_t at = size_t(tg * 8 + t) * H + h; es::block_store<float, 1>(tops + at, es::simd<float, 1>(float(M[t]))); es::block_store<float, 1>(sums + at, es::simd<float, 1>(float(S[t]) + zero)); } es::simd<float, 32> v = acc.template select<32, 8>(t) * (1.0f / (float(S[t]) + zero)); es::block_store<float, 32>(out + (size_t(tg * 8 + t) * H + h) * D + me * 32, v, es::properties{es::alignment<4>}); }
    });
}

// ---- Experts.
// Picks 8 of 128 by sigmoid(score) + bias. Their shares are the plain sigmoids, made to add up to 8.
inline void route(sycl::queue& q, int n, const float* score, const float* bias, int* ids, float* share) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); float v[8], got[USED], all = 0; int id[USED];
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = sigmoid(blk1(sg, score + t * EXPERTS + r * 16)) + blk1(sg, bias + r * 16);
        for (int k = 0; k < USED; k++) { float m = -1e30f; int at = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) if (v[r] > m) { m = v[r]; at = r; } const float top = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const int best = sycl::reduce_over_group(sg, m == top ? at * 16 + ln : 1 << 20, sycl::minimum<int>()); if (best % 16 == ln) v[best / 16] = -1e30f;
            id[k] = best; got[k] = sigmoid(score[t * EXPERTS + best]); all += got[k]; }
        if (ln < USED) { ids[t * USED + ln] = id[ln]; share[t * USED + ln] = got[ln] / (all + 1e-20f) * EXPERT_SCALE; } });
}
// A job is one expert with up to 8 tokens. expert: [job], token: [job][8], both -1 where unused. where: [t][8], the row of the results.
struct Jobs { int *expert, *token, *where, *rank; };
inline int max_jobs(int n) { return n == 1 ? USED : std::min(n * USED, n + EXPERTS); }  // full jobs, and one that is not for every expert
inline void make_jobs(sycl::queue& q, int n, const int* ids, Jobs o) {
    const int J = max_jobs(n), N = n * USED; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> count(EXPERTS, hd), start(EXPERTS, hd); hd.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const int me = it.get_local_linear_id(); 
        if (me < EXPERTS) count[me] = 0; sycl::group_barrier(it.get_group()); int total = 0;  // group_barrier, not nd_item::barrier: with that one entries went missing here
        for (int i = me; i < N; i += 256) o.rank[i] = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(count[ids[i]]).fetch_add(1);
        sycl::group_barrier(it.get_group()); if (me == 0) { int at = 0; for (int e = 0; e < EXPERTS; e++) { start[e] = at; at += (count[e] + 7) / 8; } } sycl::group_barrier(it.get_group());
        if (me < EXPERTS) { for (int i = 0; i < (count[me] + 7) / 8; i++) o.expert[start[me] + i] = me; for (int i = count[me]; i < (count[me] + 7) / 8 * 8; i++) o.token[start[me] * 8 + i] = -1; }
        total = start[EXPERTS - 1] + (count[EXPERTS - 1] + 7) / 8; for (int i = total + me; i < J; i += 256) o.expert[i] = -1; for (int i = total * 8 + me; i < J * 8; i += 256) o.token[i] = -1;
        for (int i = me; i < N; i += 256) { const int row = start[ids[i]] * 8 + o.rank[i]; o.token[row] = i / USED; o.where[i] = row; } }); });
}
// Brings the tokens of every job together: [job][32 columns][token][32] from [t][E].
inline void gather(sycl::queue& q, int n, Jobs o, const int8_t* x, const float* d, int8_t* xj, float* dj) {
    q.parallel_for(sycl::nd_range<1>(size_t(max_jobs(n)) * 9, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), j = id / 9; const int u = int(id % 9); if (o.expert[j] < 0) return; es::simd<int, 8> tk = es::block_load<int, 8>(o.token + j * 8, es::properties{es::alignment<4>}); es::simd<uint32_t, 512> b; es::simd<float, 16> dv = 0.0f; b = 0u;
#pragma unroll
        for (int t = 0; t < 8; t++) if (const int s = tk[t]; s >= 0) { es::simd<uint32_t, 64> r = ld<64>(x + size_t(s) * E + u * 256); es::simd<float, 2> f = es::block_load<float, 2>(d + size_t(s) * GROUPS + u * 2, es::properties{es::alignment<4>}); dv.template select<2, 8>(t) = f;
#pragma unroll
            for (int p = 0; p < 8; p++) b.template select<8, 1>(p * 64 + t * 8) = r.template select<8, 1>(p * 8); }
#pragma unroll
        for (int p = 0; p < 8; p++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(xj + j * E * 8 + (u * 8 + p) * 256), es::simd<uint32_t, 64>(b.template select<64, 1>(p * 64)), es::properties{es::alignment<4>});
        es::block_store<float, 16>(dj + j * (E / 16) + u * 16, dv, es::properties{es::alignment<4>}); });
}
// Gate and up of one expert, 2304 rows. T = 1: all jobs share the one token's input. Q threads share 16 rows; with Q > 1 the codebook is read from local memory.
template <MFmt F, int T, int Q> void gate_up(sycl::queue& q, int J, const int* expert, uint8_t* const* table, const int8_t* x, const float* d, float* y, const void* tab) {
    static_assert(Q == 1 || Q == 3); constexpr bool LOCAL = Q > 1; constexpr int R = E / 16, TAB = LOCAL ? m_table<F>() : 0, P = TAB ? 16 : 1, WG = P * Q, SLM = TAB + WG * 64 * T, C = 9 / Q; static_assert(SLM <= kMaxSlm);
    q.parallel_for(sycl::nd_range<1>(size_t(J) * R / P * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        if constexpr (LOCAL) es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), p = me % Q, id = int(it.get_group_linear_id()) * P + me / Q, j = id / R, g = id % R, e = expert[j]; if constexpr (TAB > 0) m_load_table<F>(tab, me, WG); es::simd<float, 16 * T> acc = 0.0f;
        if (e >= 0) m_product<F, T, 1, LOCAL>(tab, table[e] + size_t(g) * 9 * m_unit<F>(), x + (T == 1 ? 0 : size_t(j) * E * 8), d + (T == 1 ? 0 : size_t(j) * (E / 16)), nullptr, size_t(E), p * C, (p + 1) * C, acc);
        if constexpr (Q > 1) { es::slm_block_store<float, 16 * T>(TAB + me * 64 * T, acc); es::barrier(); if (p) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(TAB + (me + o) * 64 * T); }
        if (e < 0) return;
#pragma unroll
        for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (size_t(j) * T + t) * E + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), es::properties{es::alignment<4>}); });
}
// 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25), as int8 in groups of 8 tokens, one job each.
inline void situ(sycl::queue& q, int J, int T, const int* expert, const int* token, const float* y, ActM o) {
    q.parallel_for(sycl::nd_range<1>(size_t(J) * T * 9 * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), row = id / 9, j = row / T; const int b = id % 9, t = row % T; if (expert[j] < 0 || (T > 1 && token[row] < 0)) return; const float* g = y + row * E + b * 128; float v[8];
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const float a = blk1(sg, g + r * 16), u = blk1(sg, g + FF + r * 16); v[r] = SITU * sycl::tanh(a * (1 / SITU)) * sigmoid(a) * SITU_LINEAR * sycl::tanh(u * (1 / SITU_LINEAR)); }
        m_quant<FF, false>(sg, sg.get_local_linear_id(), v, j * 8 + t, b, o); });
}
// The down matrix, 2304 x 1152, in one of two formats. 16 rows together: [scales, fp16][4 words][row]. NL4: 32 columns, TWO: 64 columns of 2 bits.
enum class Down { NL4, TWO };
constexpr int DOWN_UNIT = 32 + 256; template <Down F> constexpr int down_units() { return F == Down::NL4 ? FF / 32 : FF / 64; } template <Down F> constexpr size_t down_bytes() { return size_t(E / 16) * down_units<F>() * DOWN_UNIT; }
template <Down F> void down_pack(const uint8_t* src, uint8_t* dst) {  // both formats have blocks of 18 bytes: scale, 16 bytes of weights
    for (int r = 0; r < E; r++) for (int u = 0; u < down_units<F>(); u++) { const uint8_t* b = src + (size_t(r) * down_units<F>() + u) * 18; uint8_t* d = dst + (size_t(r / 16) * down_units<F>() + u) * DOWN_UNIT; std::memcpy(d + r % 16 * 2, b, 2); uint32_t w[4] = {};
        if (F == Down::NL4) { auto nib = [&](int k) { return uint32_t(b[2 + (k & 15)] >> (k < 16 ? 0 : 4) & 15); }; for (int k = 0; k < 16; k++) w[k / 4] |= (nib(2 * k) | nib(2 * k + 1) << 4) << (8 * (k & 3)); }
        else for (int k = 0; k < 64; k++) w[k / 16] |= uint32_t(b[2 + k / 4] >> (2 * (k & 3)) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3));
        for (int k = 0; k < 4; k++) std::memcpy(d + 32 + (k * 16 + r % 16) * 4, w + k, 4); }
}
template <Down F, int T, int Q> void down(sycl::queue& q, int J, const int* expert, uint8_t* const* table, size_t off, ActM x, float* y, const void* pairs) {
    constexpr int R = E / 16, U = down_units<F>(), PARTS = F == Down::NL4 ? 1 : 2, G = T, C = U / Q; static_assert(U % Q == 0);
    q.parallel_for(sycl::nd_range<1>(size_t(J) * R * Q, Q), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        if constexpr (Q > 1) es::slm_init<Q * 64 * T>(); const int me = int(it.get_local_linear_id()), id = int(it.get_group_linear_id()), j = id / R, g = id % R, e = expert[j]; es::simd<float, 16 * T> acc = 0.0f; const size_t in = size_t(j);
        if (e >= 0) { const uint8_t* w = table[e] + off + (size_t(g) * U + me * C) * DOWN_UNIT; for (int u = me * C; u < (me + 1) * C; u++, w += DOWN_UNIT) { es::simd<uint32_t, 72> b = ld<72>(w); es::simd<half, 16> dh = b.template select<8, 1>(0).template bit_cast_view<half>(); F16 d = es::convert<float>(dh);
#pragma unroll
            for (int p = 0; p < PARTS; p++) { const int part = u * PARTS + p; es::simd<uint32_t, 128> v;
#pragma unroll
                for (int k = 0; k < 8; k++) { U16 o; if constexpr (F == Down::NL4) { U16 z = U16(b.template select<16, 1>(8 + (k >> 1) * 16)) >> (16 * (k & 1)); es::simd<uint16_t, 16> l = m_look<uint16_t, false>(pairs, U16((z & 255) * 2)), m = m_look<uint16_t, false>(pairs, U16(((z >> 8) & 255) * 2)); o = es::convert<uint32_t>(l) | (es::convert<uint32_t>(m) << 16); }
                    else { U16 z = (U16(b.template select<16, 1>(8 + (p * 2 + (k >> 2)) * 16)) >> (2 * (k & 3))) & 0x03030303u; o = ((z | 0x80808080u) - 0x01010101u) ^ 0x80808080u; } v.template select<8, 1>(k * 8) = o.template select<8, 1>(0); v.template select<8, 1>(64 + k * 8) = o.template select<8, 1>(8); }
                es::simd<int8_t, 256> xv; { es::simd<uint32_t, G * 8> xw = ld<G * 8>(x.q + in * FF * 8 + size_t(part) * 256); xv.template select<G * 32, 1>(0) = xw.template bit_cast_view<int8_t>(); } F8 dx = es::block_load<float, 8>(x.d + in * (FF / 16) + part / 4 * 8, es::properties{es::alignment<4>});
#pragma unroll
                for (int r = 0; r < 2; r++) { es::simd<int, 64> o = m_dpas(es::simd<uint32_t, 64>(v.template select<64, 1>(r * 64)), xv); F8 f = d.template select<8, 1>(r * 8);
#pragma unroll
                    for (int t = 0; t < T; t++) { F8 z = es::convert<float>(es::simd<int, 8>(o.template select<8, 1>(t * 8))); acc.template select<8, 1>(t * 16 + r * 8) += z * (f * float(dx[t])); } } } } }
        if constexpr (Q > 1) { es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T); }
        if (e < 0) return;
#pragma unroll
        for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (in * T + t) * E + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), es::properties{es::alignment<4>}); });
}
// Every token's 8 results, weighted and added. where = null: a single token, whose results are the 8 rows in order.
inline void collect(sycl::queue& q, int n, const float* y, const int* where, const float* share, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() & ~size_t(15), t = g / E, c = g % E; float s = 0; _Pragma("unroll") for (int k = 0; k < USED; k++) s += share[t * USED + k] * blk1(sg, y + size_t(where ? where[t * USED + k] : k) * E + c); put(sg, out + g, s); });
}
} // namespace b4a::ink
