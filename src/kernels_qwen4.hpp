// What a Qwen4 model has beyond a Qwen3.5 one. Reference: llama.cpp src/models/qwen4exp.cpp (MIT).
//   Hyper-connections: four residual streams instead of one. Before each block a small gate mixes them into its input, after it another
//     adds the block's output to each stream in its own measure. They replace the layer norms.
//   Sparse attention: every 4 tokens make a block with one short key. A token attends to the 512 blocks that suit it best, and to the
//     up to 3 tokens after the last whole block.
//   N-gram memory: in one layer, vectors looked up by the last 2 and 3 tokens are gated into the streams.
// n: tokens, t: token, s: stream.
#pragma once
#include "kernels_batch.hpp"
#include "kernels_ternary.hpp"
#include "kernels_mixed.hpp"

#ifndef B4A_Q4_WIDTHS  // embedding, low rank, shared expert; the bigger models' config.hpp has their own
#define B4A_Q4_WIDTHS 2048, 256, 512
#endif
namespace b4a::q4 {
constexpr int WIDTHS[3] = {B4A_Q4_WIDTHS}, E = WIDTHS[0], S = 4, R = S * E, LOW = WIDTHS[1], LO = LOW + S, FF = WIDTHS[2];  // LO: the low-rank values, then one gate per stream
constexpr int LOWP = (LOW + 255) / 256 * 256, FFP = (FF + 255) / 256 * 256;                 // with the zeros that make them a multiple of 256, as the matrices have
constexpr int ID = 128, IH = 4, TOP = 512, LIST = TOP + 1, ROT = 64, RAW = ID + ROT;     // indexer: head size, heads, blocks kept
constexpr int RAW_RING = 16, GRAM_RING = 32, GRAM_PAST = 9, GRAM_STEP = 3;               // rows remembered: raw keys, and inputs of the n-gram convolution
template <class T> inline void put(const sycl::sub_group& sg, T* p, T v) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v); }
// Rows by position: a ring (mask = size - 1), or a plain array that begins at position `base` (mask = -1).
template <int WIDTH> struct Rows { float* p; int base, mask; float* at(int pos) const { return p + size_t((pos - base) & mask) * WIDTH; } };
using RawRows = Rows<RAW>; using GramRows = Rows<R>;
template <int WIDTH> void copy_rows(sycl::queue& q, Rows<WIDTH> from, Rows<WIDTH> to, int first, int n) { q.parallel_for(sycl::range<2>(n, WIDTH), [=](sycl::id<2> i) { to.at(first + int(i[0]))[i[1]] = from.at(first + int(i[0]))[i[1]]; }); }

// ---- Hyper-connections
inline void spread(sycl::queue& q, int n, const float* e, float* x) { q.parallel_for(sycl::range<2>(size_t(n) * S, E), [=](sycl::id<2> i) { x[i[0] * E + i[1]] = e[i[0] / S * E + i[1]]; }); }
// Adds the last block's output (y1 + y2, either may be null) to the streams, then norms each: int8 in o, floats in xn. Without o.q only the former.
inline void fold_norm(sycl::queue& q, int n, float* x, const float* y1, const float* y2, const float* lo, const float* w, float eps, ActM o, float* xn) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * S * E / 16, E / 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), s = int(it.get_group_linear_id() % S), at = s * E + g * 256; const size_t t = it.get_group_linear_id() / S; float* xp = x + t * R + at; float v[16], a = 0;
        _Pragma("unroll") for (int r = 0; r < 16; r++) v[r] = blk1(sg, xp + r * 16);
        if (y1) { const float gain = 2.0f * sigmoid(lo[t * LO + LOW + s] * 0.25f); _Pragma("unroll") for (int r = 0; r < 16; r++) { float y = blk1(sg, y1 + t * E + g * 256 + r * 16); if (y2) y += blk1(sg, y2 + t * E + g * 256 + r * 16); v[r] += gain * y; put(sg, xp + r * 16, v[r]); } }
        if (!o.q) return; _Pragma("unroll") for (int r = 0; r < 16; r++) a += v[r] * v[r]; const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>()) / E + eps);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= f * blk1(sg, w + at + r * 16); put(sg, xn + t * R + at + r * 16, v[r]); }
        _Pragma("unroll") for (int h = 0; h < 2; h++) m_quant<R>(sg, ln, v + h * 8, t, s * (E / 128) + g * 2 + h, o);
    });
}
inline void low_in(sycl::queue& q, int n, const float* lo, int stride, ActM o) { mixed_input<LOWP>(q, n, o, [=](const sycl::sub_group& sg, size_t i) { const size_t c = i % LOWP; return c < LOW ? silu(0.25f * blk1(sg, lo + i / LOWP * stride + c)) : 0.0f; }); }
// The plain mean of the streams: the state a drafter reads.
inline void mean(sycl::queue& q, int n, const float* x, float* out) { q.parallel_for(sycl::range<2>(n, E), [=](sycl::id<2> i) { const float* p = x + i[0] * R + i[1]; out[i[0] * E + i[1]] = 0.25f * (p[0] + p[E] + p[2 * E] + p[3 * E]); }); }
// The block's input: the mean of the gated streams. It can go to several places.
struct To { ActM m{}; ActK k{}; ActB b{}; float* f = nullptr; };
inline void mix_out(sycl::queue& q, int n, const float* xn, const float* gate, To o) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = int(it.get_group_linear_id() % (E / 128)), at = b * 128; const size_t t = it.get_group_linear_id() / (E / 128); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = 0;
        _Pragma("unroll") for (int s = 0; s < S; s++) { const size_t p = t * R + s * E + at; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += 0.25f * blk1(sg, xn + p + r * 16) * sigmoid(blk1(sg, gate + p + r * 16)); }
        if (o.f) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.f + t * E + at + r * 16, v[r]);
        if (o.m.q) m_quant<E>(sg, ln, v, t, b, o.m);
        if (o.k.q) _Pragma("unroll") for (int m = 0; m < 4; m++) store_block<E>(sg, ln, b * 4 + m, v[2 * m], v[2 * m + 1], o.k.at(int(t), E));
        if (o.b.q) _Pragma("unroll") for (int m = 0; m < 4; m++) store_block<E>(sg, ln, b * 4 + m, v[2 * m], v[2 * m + 1], o.b.at(int(t), E));
    });
}
// low_in, the up matrix (Q8_0 as packed by m_pack, LOW columns, R rows) and mix_out in one kernel, for a few tokens. The SiLU values stay
// floats. A work-group of 32 sub-groups takes 128 positions of one token: sub-group 8 s + r makes rows s E + at + 16 r + lane of the up
// matrix and gates them with xn, and sub-group 0 adds the four streams and writes what mix_out writes.
inline void mix_up(sycl::queue& q, int n, const float* lo, int stride, const uint8_t* up, const float* xn, To o) {
    constexpr int UNIT = 256 + 8 * 64 * 8, UNITS = LOWP / 256; static_assert(LOW % 32 == 0 && LOW <= 512);
    q.submit([&](sycl::handler& cg) { sycl::local_accessor<float, 1> act(LOW, cg), part(S * 8 * 16, cg);
        cg.parallel_for(sycl::nd_range<1>(size_t(n) * (E / 128) * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), me = sg.get_group_linear_id(), id = int(it.get_local_linear_id()), b = int(it.get_group_linear_id() % (E / 128)), at = b * 128; const size_t t = it.get_group_linear_id() / (E / 128);
            if (id < LOW) act[id] = silu(0.25f * lo[t * stride + id]); sycl::group_barrier(it.get_group());
            { const int s = me / 8, r = me % 8;
                const uint8_t* u = up + size_t((s * E + at) / 16 + r) * UNITS * UNIT; float g = 0;
                for (int c0 = 0; c0 < LOW; c0 += 32) { float a = 0; const int j = c0 / 32 % 8; const auto* sc = reinterpret_cast<const sycl::half*>(u + c0 / 256 * UNIT); const auto* pl = reinterpret_cast<const uint32_t*>(u + c0 / 256 * UNIT + 256);
                    _Pragma("unroll") for (int k = 0; k < 8; k++) { const uint32_t w = pl[(j * 8 + k) * 16 + ln]; const int c = c0 + k * 4;
                        a += float(int8_t(w)) * act[c] + float(int8_t(w >> 8)) * act[c + 1] + float(int8_t(w >> 16)) * act[c + 2] + float(int8_t(w >> 24)) * act[c + 3]; }
                    g += float(sc[j * 16 + ln]) * a; }
                const size_t p = t * R + s * E + at + r * 16 + ln; part[(s * 8 + r) * 16 + ln] = 0.25f * xn[p] * sigmoid(g); }
            sycl::group_barrier(it.get_group()); if (me) return;
            float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = part[r * 16 + ln] + part[(8 + r) * 16 + ln] + part[(16 + r) * 16 + ln] + part[(24 + r) * 16 + ln];
            if (o.f) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.f + t * E + at + r * 16, v[r]);
            if (o.m.q) m_quant<E>(sg, ln, v, t, b, o.m);
            if (o.k.q) _Pragma("unroll") for (int m = 0; m < 4; m++) store_block<E>(sg, ln, b * 4 + m, v[2 * m], v[2 * m + 1], o.k.at(int(t), E));
            if (o.b.q) _Pragma("unroll") for (int m = 0; m < 4; m++) store_block<E>(sg, ln, b * 4 + m, v[2 * m], v[2 * m + 1], o.b.at(int(t), E));
        }); });
}
// The input of the MTP layer: row 4 t + s is [enorm(emb_t) | hnorm(stream s of h_t)], 2 E values, quantized. hnorm's norm covers the
// stream alone when `each` (llama.cpp's graph) or all four streams of the token (Strata's default); its weight has R values either way.
inline void mtp_in(sycl::queue& q, int n, const float* emb, const float* h, const float* we, const float* wh, bool each, float eps, ActM o) {
    constexpr int HALF = E / 128, WG = 2 * HALF * 16; static_assert(E % WG == 0 && WG <= 1024); q.parallel_for(sycl::nd_range<1>(size_t(n) * S * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = sg.get_group_linear_id(), id = int(it.get_local_linear_id()); const size_t row = it.get_group_linear_id(), t = row / S; const int s = int(row % S);
        const float *e = emb + t * E, *hs = h + t * R + (each ? s * E : 0); const int hn = each ? E : R; float ae = 0, ah = 0;
        for (int i = id; i < E; i += WG) ae += e[i] * e[i]; for (int i = id; i < hn; i += WG) ah += hs[i] * hs[i];
        ae = sycl::reduce_over_group(it.get_group(), ae, sycl::plus<float>()); ah = sycl::reduce_over_group(it.get_group(), ah, sycl::plus<float>());
        const float fe = sycl::rsqrt(ae / E + eps), fh = sycl::rsqrt(ah / hn + eps); const int c = (b % HALF) * 128; float v[8];
        if (b < HALF) { _Pragma("unroll") for (int r = 0; r < 8; r++) { const int i = c + r * 16 + ln; v[r] = e[i] * fe * we[i]; } }
        else { _Pragma("unroll") for (int r = 0; r < 8; r++) { const int i = s * E + c + r * 16 + ln; v[r] = h[t * R + i] * fh * wh[i]; } }
        m_quant<2 * E>(sg, ln, v, row, b, o);
    });
}
// SiLU(gate) * up of the shared expert, scaled by its own gate.
inline void shared_act(sycl::queue& q, int n, const float* g, const float* u, const float* w, const float* x, ActM o) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * FFP / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / (FFP / 128), at = t * FF + id % (FFP / 128) * 128; const bool real = id % (FFP / 128) < FF / 128; float a = 0, v[8]; for (int i = 0; i < E; i += 128) { const auto wv = blk<float, 8>(sg, w + i), xv = blk<float, 8>(sg, x + t * E + i); _Pragma("unroll") for (int j = 0; j < 8; j++) a += wv[j] * xv[j]; }
        const float gain = sigmoid(sum_sg(sg, a)); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = real ? gain * silu(blk1(sg, g + at + r * 16)) * blk1(sg, u + at + r * 16) : 0.0f; m_quant<FFP>(sg, int(sg.get_local_linear_id()), v, t, int(id % (FFP / 128)), o); });
}

// ---- Sparse attention
// Keeps the tokens' raw keys, with the rotations of their positions.
inline void raw_store(sycl::queue& q, int n, const float* k, const Step<ROT>* st, RawRows to) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t t = it.get_group_linear_id(); float* o = to.at(st[t].pos);
        _Pragma("unroll") for (int r = 0; r < ID / 16; r++) put(sg, o + r * 16, blk1(sg, k + t * ID + r * 16)); _Pragma("unroll") for (int r = 0; r < 2; r++) { put(sg, o + ID + r * 16, blk1(sg, st[t].c + r * 16)); put(sg, o + ID + 32 + r * 16, blk1(sg, st[t].s + r * 16)); } });
}
inline void turn(const sycl::sub_group& sg, float* v, const float* w, const float* c, const float* s, float eps) {  // norm, then the rotary position
    float a = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) a += v[r] * v[r]; const float f = sycl::rsqrt(sum_sg(sg, a) / ID + eps); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, w + r * 16);
    _Pragma("unroll") for (int r = 0; r < 2; r++) { const float cs = blk1(sg, c + r * 16), sn = blk1(sg, s + r * 16), x = v[r], y = v[r + 2]; v[r] = x * cs - y * sn; v[r + 2] = x * sn + y * cs; }
}
// A token that completes a block writes the block's key: the mean of its four, at the position of the first.
inline void pool(sycl::queue& q, int n, const Step<ROT>* st, RawRows from, const float* w, float eps, half* keys) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int p = st[it.get_group_linear_id()].pos; if ((p & 3) != 3) return; const float* first = from.at(p - 3); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = 0;
        for (int i = 0; i < 4; i++) { const float* k = from.at(p - 3 + i); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += 0.25f * blk1(sg, k + r * 16); } turn(sg, v, w, first + ID, first + ID + 32, eps);
        _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, keys + size_t((p + st[it.get_group_linear_id()].first) >> 2) * ID + r * 16, half(v[r])); });
}
inline void queries(sycl::queue& q, int n, const Step<ROT>* st, const float* in, const float* w, float eps, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * IH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(); const auto* me = st + g / IH; float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, in + g * ID + r * 16);
        turn(sg, v, w, me->c, me->s, eps); _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, out + g * ID + r * 16, v[r]); });
}
inline int whole_blocks(const Step<ROT>* st, size_t t) { return (st[t].first + st[t].pos + 1) >> 2; }  // counted from the first token of the conversation
// score[t][block]. Nothing to do for a token with no more blocks than it may keep.
inline void score(sycl::queue& q, int n, const Step<ROT>* st, const float* qs, const half* keys, int blocks, float* out) {
    const int G = (blocks + 15) / 16; q.parallel_for(sycl::nd_range<1>(size_t(n) * G * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / G; const int b0 = int(id % G) * 16, N = whole_blocks(st, t); if (N <= TOP || b0 >= N) return;
        sycl::vec<float, 8> qv[IH]; _Pragma("unroll") for (int h = 0; h < IH; h++) qv[h] = blk<float, 8>(sg, qs + (t * IH + h) * ID); float mine = 0;
        for (int j = 0; j < sycl::min(16, N - b0); j++) { const auto k = blk<half, 8>(sg, keys + size_t(b0 + j) * ID); float a = 0; _Pragma("unroll") for (int h = 0; h < IH; h++) { float d = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) d = sycl::mad(qv[h][r], float(k[r]), d); a += sycl::fmax(sum_sg(sg, d), 0.0f); } if (int(sg.get_local_linear_id()) == j) mine = a; }
        if (b0 + int(sg.get_local_linear_id()) < N) out[t * blocks + b0 + sg.get_local_linear_id()] = mine; });
}
// The blocks each token attends to: its best TOP whole ones (the earlier one first where two are equal), and the unfinished one it stands in.
// As a list in order of position, or as bits, or both: bits[block / 32 * stride + t]. Where older tokens are packed, the list has only the blocks that are rows, counted from row 0; the bits have all.
inline void select(sycl::queue& q, int n, const Step<ROT>* st, const float* sc, int blocks, int* list, int* count, uint32_t* bits, int stride) {
    constexpr int WG = 256; q.submit([&](sycl::handler& cg) { sycl::local_accessor<uint32_t, 1> hist(256, cg); cg.parallel_for(sycl::nd_range<1>(size_t(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto wg = it.get_group(); const size_t t = it.get_group_linear_id(); const int me = int(it.get_local_linear_id()), N = whole_blocks(st, t), M = N + (((st[t].pos + 1) & 3) != 0), c = ((M + WG - 1) / WG + 31) & ~31, a = sycl::min(M, me * c), b = sycl::min(M, a + c); const float* s = sc + t * blocks;
        uint32_t edge = 0; int need = 0; const bool all = N <= TOP; auto key = [&](int i) { return sycl::bit_cast<uint32_t>(s[i]); };
        if (!all) { need = TOP;  // finds the TOP-th largest score, 8 bits at a time: scores are never negative, so their bits sort like numbers. 64 bits, since the first shift is by 32
            for (int sh = 24; sh >= 0; sh -= 8) { hist[me] = 0; sycl::group_barrier(wg);
                for (int i = a; i < sycl::min(b, N); i++) { const uint32_t k = key(i); if ((uint64_t(k) >> (sh + 8)) == edge) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(hist[(k >> sh) & 255])++; }
                sycl::group_barrier(wg); int bin = 0; if (me == 0) { bin = 255; while (bin > 0 && int(hist[bin]) < need) need -= int(hist[bin--]); } bin = sycl::group_broadcast(wg, bin); need = sycl::group_broadcast(wg, need); edge = edge << 8 | uint32_t(bin); sycl::group_barrier(wg); } }
        int eq = 0, up = 0; if (!all) for (int i = a; i < sycl::min(b, N); i++) { const uint32_t k = key(i); eq += k == edge; up += k > edge; }
        const int before = sycl::exclusive_scan_over_group(wg, eq, sycl::plus<int>()), skip = st[t].first >> 2; int mine = all ? b - a : up + sycl::clamp(need - before, 0, eq) + (N >= a && N < b ? 1 : 0); const auto chosen = [&](int i, int& ties) { if (all || i == N) return true; const uint32_t k = key(i); return k > edge || (k == edge && ties-- > 0); };
        if (skip) { int ties = sycl::clamp(need - before, 0, eq); mine = 0; for (int i = a; i < b; i++) mine += int(chosen(i, ties) && i >= skip); }
        int at = sycl::exclusive_scan_over_group(wg, mine, sycl::plus<int>()), left = sycl::clamp(need - before, 0, eq); const int total = sycl::reduce_over_group(wg, mine, sycl::plus<int>());
        uint32_t word = 0; for (int i = a; i < b; i++) { const bool on = chosen(i, left); if (list && on && i >= skip) list[t * LIST + at++] = i - skip; if (bits) { word |= uint32_t(on) << (i & 31); if ((i & 31) == 31 || i == b - 1) { bits[size_t(i >> 5) * stride + t] = word; word = 0; } } }
        if (me == 0 && count) count[t] = total; }); });
}
// attn_score() of kernels_hybrid.hpp over the listed blocks. Each sub-group handles one head and 4 of them.
template <int D, int H, int KVH, KvQ KF, KvQ VF, int T> void attn_listed(sycl::queue& q, const int8_t* qv, const float* qs, KvHalf kc, KvHalf vc, const Step<ROT>* st, const int* list, const int* count, int parts, float* pmax, float* psum, float* pval) {
    static_assert(D == 256);
    q.parallel_for(sycl::nd_range<1>(size_t(T) * H * parts * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), id = it.get_group_linear_id(), c = id / (T * H), tok = id % (T * H) / H, h = id % H, t = (tok * H + h) * parts + c, n = st[tok].pos + 1, kvh = h / (H / KVH), nb = count[tok];
        if (c * 4 >= nb) return; constexpr int KW = KVH * kv_bytes(KF), KS = KVH * kv_scales(KF), VW = KVH * kv_bytes(VF), VS = KVH * kv_scales(VF); const float none = -std::numeric_limits<float>::infinity();
        constexpr int kg = kv_rotated(KF) ? 3 : 2, vg = kv_rotated(VF) ? 3 : 2; const auto qq = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(qv + (tok * H + h) * D)); float qf[4]; const float* qt = qs + (tok * H + h) * 4;
        if constexpr (KF == KvQ::Int8) { _Pragma("unroll") for (int b = 0; b < 4; b++) qf[b] = qt[b] * (1.0f / 16.0f); } else qf[0] = qt[ln >> kg] * (1.0f / 16.0f);
        int from[4], len[4]; _Pragma("unroll") for (int u = 0; u < 4; u++) { from[u] = c * 4 + u < nb ? list[tok * LIST + c * 4 + u] * 4 : n; len[u] = sycl::clamp(n - from[u], 0, 4); }
        float mine = none, acc[16]; _Pragma("unroll") for (int j = 0; j < 16; j++) acc[j] = 0;
        for (int u = 0; u < 4; u++) { if (!len[u]) continue; const int8_t* kr = kc.row<KF, KVH>(from[u], kvh); const half* ks = kc.scale<KF, KVH>(from[u], kvh);
            for (int p = 0; p < len[u]; p++) { const half* sc = ks + p * KS; float s = 0;
                if constexpr (KF == KvQ::Int8) { const auto k = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(kr + p * KW)); _Pragma("unroll") for (int b = 0; b < 4; b++) s += float(sycl::ext::oneapi::dot_acc(int(qq[b]), int(k[b]), 0)) * (qf[b] * float(sc[b])); }
                else { const Code w = load_code<KF>(sg, kr + p * KW); int d = 0; _Pragma("unroll") for (int i = 0; i < 4; i++) d = sycl::ext::oneapi::dot_acc(values4<KF>(w, i), int(qq[i]), d); s = float(d) * (qf[0] * float(sc[ln >> kg])); }
                s = sum_sg(sg, s); if (ln == u * 4 + p) mine = s; } }
        const float M = sycl::reduce_over_group(sg, mine, sycl::maximum<float>()), e = (ln & 3) < len[ln >> 2] ? sycl::exp(mine - M) : 0.0f, Z = sum_sg(sg, e);
        for (int u = 0; u < 4; u++) { if (!len[u]) continue; const int8_t* vr = vc.row<VF, KVH>(from[u], kvh); const half* vs = vc.scale<VF, KVH>(from[u], kvh);
            for (int p = 0; p < len[u]; p++) { const float w = sycl::group_broadcast(sg, e, u * 4 + p); if (w < 1e-9f) continue; const half* sc = vs + p * VS;
                if constexpr (VF != KvQ::Int8) { const Code x = load_code<VF>(sg, vr + p * VW); const float f = w * float(sc[ln >> vg]);
                    _Pragma("unroll") for (int i = 0; i < 4; i++) { const int y = values4<VF>(x, i); acc[i * 4] += f * float(int8_t(y)); acc[i * 4 + 1] += f * float(int8_t(y >> 8)); acc[i * 4 + 2] += f * float(int8_t(y >> 16)); acc[i * 4 + 3] += f * float(y >> 24); } }
                else { const auto v = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(vr + p * VW));
                    _Pragma("unroll") for (int b = 0; b < 4; b++) { const float f = w * float(sc[b]); const int x = int(v[b]); acc[b * 4] += f * float(int8_t(x)); acc[b * 4 + 1] += f * float(int8_t(x >> 8)); acc[b * 4 + 2] += f * float(int8_t(x >> 16)); acc[b * 4 + 3] += f * float(x >> 24); } } } }
        if (ln == 0) { pmax[t] = M; psum[t] = Z; } float* o = pval + size_t(t) * D;
        if constexpr (VF != KvQ::Int8) { _Pragma("unroll") for (int i = 0; i < 16; i++) o[ln * 16 + i] = acc[i]; }
        else { _Pragma("unroll") for (int b = 0; b < 4; b++) _Pragma("unroll") for (int i = 0; i < 4; i++) o[b * 64 + ln * 4 + i] = acc[b * 4 + i]; }
    });
}

// ---- N-gram memory. key: [n][R], value: [n][E], made from the looked-up vectors.
// Adds each stream's gated value, and leaves it normalized in `rows` for the convolution.
inline void gram_gate(sycl::queue& q, int n, const Step<ROT>* st, float* x, const float* key, const float* value, const float* wk, const float* wq, const float* wc, float eps, GramRows rows) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * S * E / 16, E / 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int g = sg.get_group_linear_id(), s = int(it.get_group_linear_id() % S), at = s * E + g * 256; const size_t t = it.get_group_linear_id() / S; float xv[16], v[16]; sycl::float4 a(0.0f);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { const int i = at + r * 16; const float k = blk1(sg, key + t * R + i); xv[r] = blk1(sg, x + t * R + i); v[r] = blk1(sg, value + t * E + g * 256 + r * 16); a += sycl::float4(k * k, xv[r] * xv[r], v[r] * v[r], k * blk1(sg, wk + i) * xv[r] * blk1(sg, wq + i)); }
        const auto wg = it.get_group(); const float kk = sycl::reduce_over_group(wg, a[0], sycl::plus<float>()), xx = sycl::reduce_over_group(wg, a[1], sycl::plus<float>()), vv = sycl::reduce_over_group(wg, a[2], sycl::plus<float>()), kx = sycl::reduce_over_group(wg, a[3], sycl::plus<float>());
        const float d = kx * sycl::rsqrt(kk / E + eps) * sycl::rsqrt(xx / E + eps) * (E == 2048 ? 0.022097086912079608f : 0.019764235376052371f), m = sycl::sqrt(sycl::fmax(sycl::fabs(d), 1e-6f)), gate = sigmoid(d < 0 ? -m : d > 0 ? m : 0.0f), f = sycl::rsqrt(gate * gate * vv / E + eps); float* o = rows.at(st[t].pos);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { const float y = gate * v[r]; put(sg, x + t * R + at + r * 16, xv[r] + y); put(sg, o + at + r * 16, y * f * blk1(sg, wc + at + r * 16)); } });
}
// Each channel: a convolution over this token and those 3, 6 and 9 before it.
inline void gram_conv(sycl::queue& q, int n, const Step<ROT>* st, float* x, const float* w, GramRows rows) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * R / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), at = int(it.get_group_linear_id() % (R / 128)) * 128; const size_t t = it.get_group_linear_id() / (R / 128); const int p = st[t].pos; float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = 0;
        _Pragma("unroll") for (int i = 0; i < 4; i++) { const float* h = rows.at(p - GRAM_STEP * (3 - i)) + at; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] += w[(at + r * 16 + ln) * 4 + i] * blk1(sg, h + r * 16); }
        _Pragma("unroll") for (int r = 0; r < 8; r++) { float* o = x + t * R + at + r * 16; put(sg, o, blk1(sg, o) + silu(v[r])); } });
}
} // namespace b4a::q4
