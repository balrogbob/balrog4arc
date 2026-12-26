// The kernels of Muse-Glimmer 1.5: a dense model with 32 heads for questions and 2 for keys and values, where three of four layers see only the last 2048 tokens.
// Reference: llama.cpp src/models/muse-glimmer.cpp (MIT).
// The 32 heads of a token make 4 groups of 8 that share their keys. A step of the matrix unit scores a whole group, so that a group has one token and one limit to what it sees.
// t: token, g: group (4 to a token), h: head.
#pragma once
#include "kernels_mixed.hpp"
#include "kernels_tq.hpp"

namespace b4a::muse {
constexpr int E = 6656, FF = 19968, H = 32, KVH = 2, D = 128, QD = H * D, KV = KVH * D, SEEN = 2048, PER = 4;  // PER: groups per token
constexpr float POST_EPS = 1e-8f;
template <class T> inline void put(const sycl::sub_group& sg, T* p, T v) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v); }
struct Win { int pos, pad[15]; };  // what changes from pass to pass; recorded kernels read it from memory
// Keys: [8 positions][head][32 words][position], values: [16 positions][head][channel][position]. ks, vs: one scale per head and position. tq4 as in kernels_inkling.hpp:
// keys [8 positions][head][16 words of a row][position], values [16 positions][head][16 words][position]. tq3: 12 words, tq2: 8 (store_tq). BITS: 8 for int8, or 4, 3, 2.
// mask: layers with a window reuse their rows.
struct Cache { int8_t *k, *v; half *ks, *vs; int mask; };

// Adds a block's output to the stream, x += norm(y) * post, and prepares the next block's input, norm(x) * next, as int8 (o), or as floats (f). y = null: only the latter.
inline void add_norm(sycl::queue& q, int n, float* x, const float* y, const float* post, const float* next, float eps, ActM o, float* f) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E / 16, E / 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 256; float v[16], s = 0; auto all = [&](float z) { return sycl::reduce_over_group(it.get_group(), z, sycl::plus<float>()); };
        if (y) { float u[16]; _Pragma("unroll") for (int r = 0; r < 16; r++) { u[r] = blk1(sg, y + at + r * 16); s += u[r] * u[r]; } const float z = sycl::rsqrt(all(s) / E + POST_EPS); s = 0;
            _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, x + at + r * 16) + u[r] * z * blk1(sg, post + b * 256 + r * 16); put(sg, x + at + r * 16, v[r]); s += v[r] * v[r]; } }
        else _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, x + at + r * 16); s += v[r] * v[r]; }
        const float z = sycl::rsqrt(all(s) / E + eps); _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= z * blk1(sg, next + b * 256 + r * 16); if (f) put(sg, f + at + r * 16, v[r]); }
        if (o.q) _Pragma("unroll") for (int h = 0; h < 2; h++) m_quant<E>(sg, ln, v + h * 8, t, b * 2 + h, o);
    });
}

// Positions turn neighbouring values. In two steps, so that the angles stay exact: [1024 fine | 1024 coarse][64][cos, sin].
inline std::vector<float> turn_table(double base) { std::vector<float> o(2048 * 128); for (int i = 0; i < 2048; i++) for (int j = 0; j < 64; j++) { const double a = double(i < 1024 ? i : (i - 1024) * 1024) * std::pow(base, -double(j) / 64); o[(size_t(i) * 64 + j) * 2] = float(std::cos(a)); o[(size_t(i) * 64 + j) * 2 + 1] = float(std::sin(a)); } return o; }
inline void turn(const sycl::sub_group& sg, float* v, const float* w, const float* table, int pos, float eps) {  // norm of one head, then its position
    const int ln = sg.get_local_linear_id(); float s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) s += v[r] * v[r]; const float f = sycl::rsqrt(sum_sg(sg, s) / D + eps); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, w + r * 16);
    if (!table) return;  // layers that see the whole context have no positions
    const float *p = table + size_t(pos & 1023) * 128, *c = table + size_t(1024 + (pos >> 10)) * 128;
    _Pragma("unroll") for (int r = 0; r < 8; r++) { const float a = blk1(sg, p + r * 16), b = blk1(sg, c + r * 16), a2 = sycl::permute_group_by_xor(sg, a, 1), b2 = sycl::permute_group_by_xor(sg, b, 1), other = sycl::permute_group_by_xor(sg, v[r], 1);  // even lanes hold the cosines, odd ones the sines
        v[r] = ln & 1 ? v[r] * (a2 * b2 - a * b) + other * (a2 * b + a * b2) : v[r] * (a * b - a2 * b2) - other * (a * b2 + a2 * b); }
}
inline float head_int8(const sycl::sub_group& sg, float* v) { float m = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) m = sycl::fmax(m, sycl::fabs(v[r])); m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const float inv = m > 0 ? 127.0f / m : 0.0f; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = sycl::rint(v[r] * inv); return m * (1.0f / 127.0f); }
template <int BITS> void keep(sycl::queue& q, int n, const float* ki, const float* vi, const float* kw, const float* table, float eps, Cache c, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 2 * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / (2 * KVH), h = g % KVH, p = win->pos + t; const bool isv = g % (2 * KVH) >= KVH;
        const float* in = (isv ? vi : ki) + size_t(t) * KV + h * D; float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, in + r * 16); if (!isv) turn(sg, v, kw, table, p, eps); const size_t at = size_t(p & c.mask); half* scale = (isv ? c.vs : c.ks) + at * KVH + h;
        if constexpr (BITS != 8) { tq_mix<8>(sg, v, false); const float s = store_tq<BITS>(sg, v, isv ? c.v + ((at / 16) * KVH + h) * (256 * BITS) + at % 16 * 4 : c.k + ((at / 8) * KVH + h) * (128 * BITS) + at % 8 * 4, isv ? 16 : 8); if (ln == 0) *scale = half(s); return; }
        const float d = head_int8(sg, v); if (ln == 0) *scale = half(d);
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int ch = r * 16 + ln; if (isv) c.v[((at / 16) * KVH + h) * 2048 + ch * 16 + at % 16] = int8_t(v[r]); else c.k[((at / 8) * KVH + h) * 1024 + (ch / 4) * 32 + (at % 8) * 4 + ch % 4] = int8_t(v[r]); } });
}
// Questions as int8: [group][32 channels][head][32], and their scales, which bring 1 / sqrt(128) with them.
template <bool TQ> void ask(sycl::queue& q, int n, const float* qf, const float* qw, const float* table, float eps, int8_t* qo, float* qs, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t id = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, qf + id * D + r * 16);
        turn(sg, v, qw, table, win->pos + int(id / H), eps); if constexpr (TQ) tq_mix<8>(sg, v, false); const float d = head_int8(sg, v); if (ln == 0) qs[id] = d * 0.08838834764831845f; int8_t* to = qo + id / 8 * 1024 + id % 8 * 32; _Pragma("unroll") for (int r = 0; r < 8; r++) to[r / 2 * 256 + r % 2 * 16 + ln] = int8_t(v[r]); });
}

// Attention of n tokens, one work-group for each group of heads and part. C parts share the positions, and in a part P teams. A team is 4 threads: each scores 16 of a
// round's 64 positions and leaves their weights in local memory, then sums 32 of the 128 value channels over all 64. The softmax runs against the largest score so far.
// C = 1: out receives the heads. Otherwise join() does that from the parts' sums: [group][part][4][M: 8 | S: 8 | 32 channels x 8 heads].
constexpr int PART = 16 + 256;
template <int P, int BITS> void attend(sycl::queue& q, int n, int C, bool window, const int8_t* qi, const float* qs, Cache c, float* out, float* parts, const Win* win) {
    constexpr bool TQ = BITS != 8; constexpr KvQ F = tq_format(BITS); constexpr int WG = 4 * P, TEAM = 4 * 256 + 4 * 32 + 4 * 32, SLM = P * TEAM + WG * (1024 + 64);
    launch_esimd<WG, SLM>(q, size_t(n) * PER * C, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int gid = int(it.get_group_linear_id()), g = gid / C, part = gid % C, id = int(it.get_local_linear_id()), me = id & 3, team = id >> 2, kvh = g % PER / 2, last = win->pos + g / PER, first = window && last > SEEN - 1 ? last - (SEEN - 1) : 0;
        const int r0 = first >> 6, rounds = (last >> 6) - r0 + 1, step = C * P, mine = part * P, turns = mine >= rounds ? 0 : (rounds - mine + step - 1) / step, WT = team * TEAM, MX = WT + 1024, SM = MX + 128; const int8_t* Q = qi + size_t(g) * 1024; es::simd<int8_t, TQ ? 1 : 1024> query;  // TQ needs the registers for other things, and reads the questions again each time
        if constexpr (!TQ)
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<uint32_t, 64> w = ld<64>(Q + i * 256); query.template select<256, 1>(i * 256) = w.template bit_cast_view<int8_t>(); }
        es::simd<float, 8> scale = es::block_load<float, 8>(qs + size_t(g) * 8, es::properties{es::alignment<4>}), M = -1e9f, S = 0.0f; es::simd<float, 256> acc = 0.0f;  // [channel][head]
        for (int turn = 0; turn < turns; turn++) { const int r = r0 + turn * step + mine + team, base = r * 64 + me * 16; const bool on = r - r0 < rounds; es::simd<float, 128> s; es::simd<float, 8> m = -1e30f;  // s: [head][position]
            if (on) { const size_t row = size_t(base & c.mask); es::simd<uint32_t, 8 * KVH> kw = ld<8 * KVH>(c.ks + row * KVH); es::simd<half, 16 * KVH> kh = kw.template bit_cast_view<half>(); es::simd<half, 16> ksh = kh.template select<16, KVH>(kvh); es::simd<float, 16> ks = es::convert<float>(ksh);
#pragma unroll
                for (int b = 0; b < 2; b++) { const int8_t* K = c.k + ((row / 8 + b) * KVH + kvh) * (128 * BITS); es::simd<int, 64> o = 0;
#pragma unroll
                    for (int i = 0; i < 4; i++) { es::simd<uint32_t, 64> w; if constexpr (TQ) { es::simd<uint32_t, 16> lo = ld<16>(K + i * 64), hi = 0u; if constexpr (BITS == 4) hi = ld<16>(K + 256 + i * 64); else if constexpr (BITS == 3) { es::simd<uint32_t, 8> t = ld<8>(K + 256 + i * 32); hi.template select<8, 1>(0) = t & 0xFFFFu; hi.template select<8, 1>(8) = t >> 16; }
#pragma unroll
                            for (int j = 0; j < 4; j++) { es::simd<uint32_t, 16> u = values4v<F, 16>(lo, hi, j); w.template select<8, 1>(j * 8) = u.template select<8, 1>(0); w.template select<8, 1>(32 + j * 8) = u.template select<8, 1>(8); }
                            es::simd<uint32_t, 64> y = ld<64>(Q + i * 256); o = es::xmx::dpas<8, 8, int32_t>(o, es::simd<int8_t, 256>(w.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>())); }
                        else { w = ld<64>(K + i * 256); o = es::xmx::dpas<8, 8, int32_t>(o, es::simd<int8_t, 256>(w.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(query.template select<256, 1>(i * 256))); } }
                    es::simd<float, 64> f = es::convert<float>(o); es::simd<float, 8> kb = ks.template select<8, 1>(b * 8);
#pragma unroll
                    for (int h = 0; h < 8; h++) s.template select<8, 1>(h * 16 + b * 8) = f.template select<8, 1>(h * 8) * kb * float(scale[h]); }
                es::simd<int, 16> at(base, 1); es::simd_mask<16> off = (at < first) | (at > last); es::simd<float, 16> none = -1e30f;
#pragma unroll
                for (int h = 0; h < 8; h++) { s.template select<16, 1>(h * 16).merge(none, off); m[h] = es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(h * 16))); } }
            es::slm_block_store<float, 8>(MX + me * 32, m); es::barrier(); es::simd<float, 32> all = es::slm_block_load<float, 32>(MX); es::simd<float, 8> top = M;
#pragma unroll
            for (int i = 0; i < 4; i++) top = es::max(top, es::simd<float, 8>(all.template select<8, 1>(i * 8)));
            es::simd<float, 8> less = es::exp(es::max(es::simd<float, 8>(M - top), -80.0f)), sum = 0.0f; M = top;
            if (on) { es::simd<half, 128> w;  // [pair of positions][head][2]
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<float, 16> x = s.template select<16, 1>(h * 16) - float(top[h]); es::simd_mask<16> low = x < -16.1f; x = es::exp(es::max(x, -20.0f)); x.merge(0.0f, low); sum[h] = es::reduce<float>(x, std::plus<>()); es::simd<half, 16> y = es::convert<half>(x);
                    w.template select<8, 16>(h * 2) = y.template select<8, 2>(0); w.template select<8, 16>(h * 2 + 1) = y.template select<8, 2>(1); }
                es::slm_block_store<uint32_t, 64>(WT + me * 256, es::simd<uint32_t, 64>(w.template bit_cast_view<uint32_t>())); }
            es::slm_block_store<float, 8>(SM + me * 32, sum); es::barrier(); all = es::slm_block_load<float, 32>(SM); S *= less;
#pragma unroll
            for (int i = 0; i < 32; i++) acc.template select<8, 1>(i * 8) *= less;
            if (on)
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<float, 8> here = all.template select<8, 1>(b * 8); if (es::hmax<float>(here) > 0.0f) { S += here; const size_t row = size_t((r * 64 + b * 16) & c.mask); es::simd<uint32_t, 8 * KVH> sw = ld<8 * KVH>(c.vs + row * KVH); es::simd<half, 16 * KVH> sh = sw.template bit_cast_view<half>(); es::simd<half, 16> vsh = sh.template select<16, KVH>(kvh); es::simd<float, 16> vs = es::convert<float>(vsh);
                es::simd<uint32_t, 64> ww = es::slm_block_load<uint32_t, 64>(WT + b * 256); es::simd<half, 128> w = ww.template bit_cast_view<half>(); const int8_t* V = c.v + ((row / 16) * KVH + kvh) * (256 * BITS) + me * (TQ ? 128 : 512);
#pragma unroll
                for (int i = 0; i < 4; i++) { es::simd<int8_t, 128> x; if constexpr (TQ) { es::simd<uint32_t, 16> lo = ld<16>(V + i / 2 * 64), hi = 0u; if constexpr (BITS == 4) hi = ld<16>(V + 512 + i / 2 * 64); else if constexpr (BITS == 3) { hi = ld<16>(V + 512 - me * 64); if (i / 2) hi >>= 16; else hi &= 0xFFFFu; }
#pragma unroll
                        for (int j = 0; j < 2; j++) { es::simd<uint32_t, 16> u = values4v<F, 16>(lo, hi, i % 2 * 2 + j); es::simd<int8_t, 64> y = u.template bit_cast_view<int8_t>();
#pragma unroll
                            for (int k = 0; k < 4; k++) x.template select<16, 1>((j * 4 + k) * 16) = y.template select<16, 4>(k); } } else { es::simd<uint32_t, 32> u = ld<32>(V + i * 128); x = u.template bit_cast_view<int8_t>(); } es::simd<half, 128> A;
#pragma unroll
                    for (int k = 0; k < 8; k++) { es::simd<int8_t, 16> xb = x.template select<16, 1>(k * 16); es::simd<float, 16> xf = es::convert<float>(xb); xf *= vs; A.template select<16, 1>(k * 16) = es::convert<half>(xf); }
                    es::simd<float, 64> old = acc.template select<64, 1>(i * 64); acc.template select<64, 1>(i * 64) = es::xmx::dpas<8, 8, float>(old, w, A); } } }
            es::barrier(); }
        if constexpr (P > 1) { constexpr int AT = P * TEAM;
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
        const es::properties a4{es::alignment<4>};
        if (C > 1) { float* to = parts + (size_t(gid) * 4 + me) * PART; es::block_store<float, 8>(to, M, a4); es::block_store<float, 8>(to + 8, S, a4);
#pragma unroll
            for (int i = 0; i < 4; i++) es::block_store<float, 64>(to + 16 + i * 64, es::simd<float, 64>(acc.template select<64, 1>(i * 64)), a4);
            return; }
#pragma unroll
        for (int h = 0; h < 8; h++) { es::simd<float, 32> v = acc.template select<32, 8>(h) * (1.0f / float(S[h])); es::block_store<float, 32>(out + (size_t(g) * 8 + h) * D + me * 32, v, a4); }
    });
}
inline void join(sycl::queue& q, int n, int C, const float* parts, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * PER * 4, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), g = id >> 2, me = id & 3; const es::properties a4{es::alignment<4>}; auto from = [&](int c) SYCL_ESIMD_FUNCTION -> const float* { return parts + ((size_t(g) * C + c) * 4 + me) * PART; };
        es::simd<float, 8> top = -1e9f, S = 0.0f; for (int c = 0; c < C; c++) top = es::max(top, es::block_load<float, 8>(from(c), a4)); es::simd<float, 256> acc = 0.0f;
        for (int c = 0; c < C; c++) { const float* p = from(c); es::simd<float, 8> M = es::block_load<float, 8>(p, a4), z = es::exp(es::max(es::simd<float, 8>(M - top), -80.0f)); S += z * es::block_load<float, 8>(p + 8, a4);
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 64> a = es::block_load<float, 64>(p + 16 + i * 64, a4);
#pragma unroll
                for (int j = 0; j < 8; j++) acc.template select<8, 1>(i * 64 + j * 8) += a.template select<8, 1>(j * 8) * z; } }
#pragma unroll
        for (int h = 0; h < 8; h++) { es::simd<float, 32> v = acc.template select<32, 8>(h) * (1.0f / float(S[h])); es::block_store<float, 32>(out + (size_t(g) * 8 + h) * D + me * 32, v, a4); } });
}
} // namespace b4a::muse
