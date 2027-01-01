// The non-matrix kernels of a Qwen3.5-style hybrid model, for T tokens in a row (up to WINDOW): norms, gated delta net, attention, routing.
// Reference: llama.cpp src/models/qwen35moe.cpp and delta-net-base.cpp.
#pragma once
#include "kernels_dense.hpp"

namespace b4a {
template <class T> inline T sum_sg(const sycl::sub_group& sg, T v) { return sycl::reduce_over_group(sg, v, sycl::plus<T>()); }
inline float silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// A pass covers T tokens. When some of them were guesses, only the first few turn out to be real, which the next pass learns
// in `accepted`. The cache simply overwrites the others. The recurrent layers keep their state from before the pass, and begin the
// next one by applying the accepted tokens for good. flip: which half of the double buffers this pass writes.
#ifndef B4A_WINDOW
#define B4A_WINDOW 4
#endif
constexpr int WINDOW = B4A_WINDOW;
// What changes with each token: the rotation for its position, and its place in the cache.
template <int ROT> struct Step { float c[ROT / 2], s[ROT / 2]; int pos, first, pad[14]; };  // pos: the token's row in the cache. first: which token row 0 is (0, unless older ones are packed: rotquant.hpp); only kernels_qwen4.hpp needs it
template <int ROT> struct Window { int accepted, flip, pad[14]; Step<ROT> s[WINDOW]; };

// Writes one sub-block of 32 activations as int8: lane ln holds values ln (a) and 16 + ln (b). gain scales the result.
template <int K> inline void store_block(const sycl::sub_group& sg, int ln, int sb, float a, float b, const ActK& o, float gain = 1.0f) {
    constexpr int I = sub_per_lane(K); static_assert(K != 256); const int l = sb / I, i = sb % I;
    const float mx = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>()), inv = mx > 0 ? 127.0f / mx : 0.0f;
    const int qa = int(sycl::rint(a * inv)), qb = int(sycl::rint(b * inv)), sa = sum_sg(sg, qa), sb_ = sum_sg(sg, qb); const uint32_t sh = 8 * (ln & 3);
    uint32_t wa = uint32_t(qa & 255) << sh, wb = uint32_t(qb & 255) << sh;
    wa |= sycl::permute_group_by_xor(sg, wa, 1); wa |= sycl::permute_group_by_xor(sg, wa, 2); wb |= sycl::permute_group_by_xor(sg, wb, 1); wb |= sycl::permute_group_by_xor(sg, wb, 2);
    if ((ln & 3) == 0) { o.q[(i * 8 + ln / 4) * 16 + l] = wa; o.q[(i * 8 + 4 + ln / 4) * 16 + l] = wb; }
    if (ln == 0) { o.d[i * 16 + l] = gain * mx * (1.0f / 127.0f); o.s[i * 16 + l] = uint32_t(sa & 0xFFFF) | uint32_t(sb_) << 16; }
}

// x += y1 + y2 (either may be null), then RMS norm, then int8. nf, if given, receives the normalized floats.
template <int K, int T, class Act = ActK> void add_norm_quant(sycl::queue& q, float* x, const float* y1, const float* y2, const float* w, float eps, Act o, float* nf, int n = T) {
    static_assert(K <= 2048, "one work-group must cover the whole vector");
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 2, K / 2), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int t = it.get_group_linear_id(), ln = sg.get_local_linear_id(), sb = sg.get_group_linear_id(), wa = sb * 32 + ln, ia = t * K + wa, ib = ia + 16;
        float a = x[ia], b = x[ib]; if (y1) { a += y1[ia]; b += y1[ib]; } if (y2) { a += y2[ia]; b += y2[ib]; } if (y1 || y2) { x[ia] = a; x[ib] = b; }
        const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), a * a + b * b, sycl::plus<float>()) / K + eps); a *= r * w[wa]; b *= r * w[wa + 16];
        if (nf) { nf[ia] = a; nf[ib] = b; }
        store_block<K>(sg, ln, sb, a, b, o.at(t, K));
    });
}

// The MTP layer's input: [normalized embedding | normalized hidden state] as int8, 2 * K wide. The RMS norm ignores overall scale, so
// a hidden state that should be normalized first only needs that norm's weights, hw (or null).
template <int K, int T, class Act = ActK> void mtp_input(sycl::queue& q, const float* emb, const float* hid, const float* ew, const float* hn, const float* hw, float eps, Act o, int n = T) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K, K / 2), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int g = it.get_group_linear_id(), t = g / 2, h = g % 2, ln = sg.get_local_linear_id(), sb = sg.get_group_linear_id(), i = sb * 32 + ln; const float* x = (h ? hid : emb) + t * K; const float* w = h ? hn : ew;
        float a = x[i], b = x[i + 16]; if (h && hw) { a *= hw[i]; b *= hw[i + 16]; } const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), a * a + b * b, sycl::plus<float>()) / K + eps);
        store_block<2 * K>(sg, ln, sb + h * (K / 32), a * r * w[i], b * r * w[i + 16], o.at(t, 2 * K));
    });
}

// ---- Gated delta net. D: state size (128). KH, VH: key and value heads. Channels are [q | k | v].
// Causal convolution over the last 4 tokens, SiLU, unit-length q and k. hist: 3 past tokens, oldest first, then the last pass's inputs.
// out: two sets of WINDOW rows, this pass's and the last one's.
template <int D, int KH, int VH, int T, int ROT> void gdn_conv(sycl::queue& q, const float* in, float* hist, const float* conv, float* out, float eps, const Window<ROT>* win) {
    constexpr int H = 2 * KH + VH, C = H * D; const float qs = 1.0f / sycl::sqrt(float(D));
    q.parallel_for(sycl::nd_range<1>(H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), h = it.get_group_linear_id(), skip = win->accepted; float* to = out + size_t(win->flip) * WINDOW * C;
        _Pragma("unroll") for (int t = 0; t < T; t++) { float v[D / 16], n2 = 0;
            _Pragma("unroll") for (int j = 0; j < D / 16; j++) { const int c = h * D + j * 16 + ln; float a = 0;
                _Pragma("unroll") for (int i = 0; i < 4; i++) a += (t + i < 3 ? hist[(skip + t + i) * C + c] : in[(t + i - 3) * C + c]) * conv[4 * c + i]; v[j] = silu(a); n2 += v[j] * v[j]; }
            float s = 1; if (h < 2 * KH) { s = 1.0f / sycl::fmax(sycl::sqrt(sum_sg(sg, n2)), eps); if (h < KH) s *= qs; }
            _Pragma("unroll") for (int j = 0; j < D / 16; j++) to[t * C + h * D + j * 16 + ln] = v[j] * s; }
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) { const int c = h * D + j * 16 + ln; const float h0 = hist[skip * C + c], h1 = hist[(skip + 1) * C + c], h2 = hist[(skip + 2) * C + c]; hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
            _Pragma("unroll") for (int t = 0; t < T; t++) hist[(3 + t) * C + c] = in[t * C + c]; }
    });
}

// State update and read-out. One sub-group per state row. state: [VH][D rows of v][D columns of k]. First applies the last pass's
// accepted tokens and stores that; this pass's own updates stay provisional. ab: the same double buffer for alpha and beta.
// Value head v belongs to key head v % KH, as newer converters order them, or to v / (VH / KH) in files that keep the original order (BY_KEY: Qwen3-Next).
template <int KH, int VH, bool BY_KEY> constexpr int key_head(int v) { return BY_KEY ? v / (VH / KH) : v % KH; }
template <int D, int KH, int VH, int T, bool BY_KEY = false, int ROT> void gdn_state(sycl::queue& q, const float* qkv, const float* alpha, const float* dt, const float* a, const float* beta, float* ab, float* state, float* out, const Window<ROT>* win) {
    q.parallel_for(sycl::nd_range<1>(VH * D * 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), t = it.get_global_linear_id() >> 4, h = t / D, r = t % D; constexpr int V = 8, C = (2 * KH + VH) * D; static_assert(D == V * 16);
        float* row = state + size_t(t) * D; auto s = blk<float, V>(sg, row); const int now = win->flip, n = win->accepted;
        auto update = [&](const float* x, float al, float be) __attribute__((always_inline)) { const auto k = blk<float, V>(sg, x + (KH + key_head<KH, VH, BY_KEY>(h)) * D); const float decay = sycl::exp(sycl::log1p(sycl::exp(al + dt[h])) * a[h]), b = sigmoid(be);
            float sk = 0; _Pragma("unroll") for (int j = 0; j < V; j++) { s[j] *= decay; sk += s[j] * k[j]; } const float d = (x[(2 * KH + h) * D + r] - sum_sg(sg, sk)) * b; _Pragma("unroll") for (int j = 0; j < V; j++) s[j] += k[j] * d; };
        const float* old = qkv + size_t(1 - now) * WINDOW * C; const float* oab = ab + (1 - now) * WINDOW * 2 * VH;
        for (int i = 0; i < n; i++) update(old + i * C, oab[i * 2 * VH + h], oab[i * 2 * VH + VH + h]);
        if (n) sg.store<V>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(row), s);
        const float* cur = qkv + size_t(now) * WINDOW * C; float* nab = ab + now * WINDOW * 2 * VH;
        _Pragma("unroll") for (int i = 0; i < T; i++) { const float al = alpha[i * VH + h], be = beta[i * VH + h]; update(cur + i * C, al, be); const auto qq = blk<float, V>(sg, cur + i * C + key_head<KH, VH, BY_KEY>(h) * D);
            float o = 0; _Pragma("unroll") for (int j = 0; j < V; j++) o += s[j] * qq[j]; o = sum_sg(sg, o); if (ln == 0) { out[i * VH * D + t] = o; if (r == 0) { nab[i * 2 * VH + h] = al; nab[i * 2 * VH + VH + h] = be; } } }
    });
}

// Per-head RMS norm, times SiLU of the gate, then int8 for the output projection.
template <int D, int VH, int T, class Act = ActK> void gdn_out(sycl::queue& q, const float* o, const float* z, const float* w, float eps, Act act, int n = T) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * VH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), all = it.get_group_linear_id(), tok = all / VH, h = all % VH; float v[D / 16], n2 = 0;
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) { v[j] = o[all * D + j * 16 + ln]; n2 += v[j] * v[j]; }
        const float r = sycl::rsqrt(sum_sg(sg, n2) / D + eps);
        _Pragma("unroll") for (int j = 0; j < D / 16; j++) v[j] *= r * w[j * 16 + ln] * silu(z[all * D + j * 16 + ln]);
        _Pragma("unroll") for (int m = 0; m < D / 32; m++) store_block<VH * D>(sg, ln, h * (D / 32) + m, v[2 * m], v[2 * m + 1], act.at(tok, VH * D));
    });
}

// ---- Attention. H heads of D = 256, each KV head shared by H / KVH query heads.
// Each half of the cache (K or V) has its own format. Sizes are bytes per position and KV head, for 256 values:
//   Int8  264  one fp16 scale per 64 values
//   Int4  136  the same, 4 bits
//   TQ4/3/2  132 / 100 / 68  TurboQuant (arXiv 2504.19874), after the llama-cpp-turboquant-SYCL kernels: rotate each group of 128
//              by a Walsh-Hadamard transform with random signs, which makes the values near-Gaussian, then keep the 16, 8 or 4
//              levels that suit a Gaussian best, and one fp16 scale that preserves the group's length.
// The levels are rounded to small integers, so the Arc's int8 dot products apply to every format.
// The first `split` positions live in VRAM and the rest in system RAM, which the GPU reads directly.
enum class KvQ { Int8, Int4, TQ4, TQ3, TQ2 };
constexpr int kv_bytes(KvQ f) { return f == KvQ::Int8 ? 256 : f == KvQ::TQ3 ? 96 : f == KvQ::TQ2 ? 64 : 128; }
constexpr bool kv_rotated(KvQ f) { return f >= KvQ::TQ4; }
constexpr int kv_scales(KvQ f) { return kv_rotated(f) ? 2 : 4; }
constexpr const char* kv_name(KvQ f) { constexpr const char* n[] = {"int8", "int4", "tq4", "tq3", "tq2"}; return n[int(f)]; }
struct KvHalf {
    int8_t* d[2]; half* s[2]; int split; KvQ fmt;
    template <KvQ F, int KVH> int8_t* row(int pos, int h) const { const int f = pos >= split; return d[f] + (size_t(pos - (f ? split : 0)) * KVH + size_t(h)) * kv_bytes(F); }
    template <KvQ F, int KVH> half* scale(int pos, int h) const { const int f = pos >= split; return s[f] + (size_t(pos - (f ? split : 0)) * KVH + size_t(h)) * kv_scales(F); }
};

// Values are held as v[16] per lane: value j * 16 + lane.
inline void store_int8(const sycl::sub_group& sg, int ln, const float* v, int8_t* row, half* scale) {
    _Pragma("unroll") for (int b = 0; b < 4; b++) { float m = 0; _Pragma("unroll") for (int j = 0; j < 4; j++) m = sycl::fmax(m, sycl::fabs(v[b * 4 + j]));
        m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const half h = half(m * (1.0f / 127.0f)); const float r = float(h), inv = r > 0 ? 1.0f / r : 0.0f;
        _Pragma("unroll") for (int j = 0; j < 4; j++) row[(b * 4 + j) * 16 + ln] = int8_t(sycl::clamp(int(sycl::rint(v[b * 4 + j] * inv)), -127, 127)); if (ln == 0) scale[b] = h; }
}
inline float flip(int i, float x) { constexpr uint32_t r[4] = {0x9E3779B9u, 0x7F4A7C15u, 0xF39CC060u, 0x5CEDC834u}; return (r[(i >> 5) & 3] >> (i & 31)) & 1 ? -x : x; }
// Walsh-Hadamard transform of two groups of 128: 4 index bits across lanes, 3 within a lane. Length-preserving, and its own inverse.
inline void hadamard(const sycl::sub_group& sg, int ln, float* v) {
    _Pragma("unroll") for (int j = 0; j < 16; j++) { float x = v[j]; _Pragma("unroll") for (int h = 1; h < 16; h *= 2) { const float o = sycl::permute_group_by_xor(sg, x, h); x = ln & h ? o - x : x + o; } v[j] = x; }
    _Pragma("unroll") for (int h = 1; h < 8; h *= 2) _Pragma("unroll") for (int j = 0; j < 16; j++) if (!(j & h)) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    _Pragma("unroll") for (int j = 0; j < 16; j++) v[j] *= 0.08838834764831845f;
}
inline void rotate_in(const sycl::sub_group& sg, int ln, float* v) { _Pragma("unroll") for (int j = 0; j < 16; j++) v[j] = flip((j & 7) * 16 + ln, v[j]); hadamard(sg, ln, v); }
inline void rotate_out(const sycl::sub_group& sg, int ln, float* v) { hadamard(sg, ln, v); _Pragma("unroll") for (int j = 0; j < 16; j++) v[j] = flip((j & 7) * 16 + ln, v[j]); }
// Every format but Int8 is stored as bit planes. Word w covers values 16 * w .. 16 * w + 15; value 4 * i + b of a word sits in
// byte b, bit pair i. The first 16 words hold each code's low two bits. Four-bit codes keep the rest in 16 more words, TQ3 its
// sign in 16 half-words. A TurboQuant code is a level number with the sign on top.
struct Code { uint32_t lo, hi; };
template <KvQ F> inline Code load_code(const sycl::sub_group& sg, const int8_t* row) {
    Code c{blk1(sg, reinterpret_cast<const uint32_t*>(row)), 0};
    if constexpr (F == KvQ::TQ3) c.hi = blk1(sg, reinterpret_cast<const uint16_t*>(row + 64)); else if constexpr (F != KvQ::TQ2) c.hi = blk1(sg, reinterpret_cast<const uint32_t*>(row + 64)); return c;
}
// Four values as signed bytes. Every multiplication stays inside its byte.
template <KvQ F> inline int values4(Code c, int i) {
    constexpr uint32_t one = 0x01010101u; const uint32_t a = (c.lo >> (2 * i)) & one, b = (c.lo >> (2 * i + 1)) & one;
    if constexpr (F == KvQ::Int4) { const uint32_t u = a + 2 * b + 4 * ((c.hi >> (2 * i)) & (3 * one)); return int(((u | 128 * one) - 8 * one) ^ (128 * one)); }
    uint32_t m, n;
    if constexpr (F == KvQ::TQ2) { m = 3 * one + 7 * a; n = b; }
    else if constexpr (F == KvQ::TQ3) { m = 11 * one + 23 * a + 50 * b + 14 * (a & b); n = (((c.hi >> (4 * i)) & 15) * 0x00204081u) & one; }
    else { const uint32_t d = (c.hi >> (2 * i)) & one; n = (c.hi >> (2 * i + 1)) & one; m = 6 * one + 12 * a + 25 * b + (a & b) + 52 * d + 5 * (a & d) + 14 * (b & d) + 12 * (a & b & d); }
    return int((m ^ (n * 255)) + n);
}
inline void store_planes(const sycl::sub_group& sg, int ln, int j, uint32_t code, int8_t* row, KvQ f) {
    const int sh = (ln & 3) * 8 + (ln >> 2) * 2; const uint32_t lo = sum_sg(sg, (code & 3) << sh); if (ln == 0) reinterpret_cast<uint32_t*>(row)[j] = lo;
    if (f == KvQ::TQ3) { const uint32_t hi = sum_sg(sg, (code >> 2) << ln); if (ln == 0) reinterpret_cast<uint16_t*>(row + 64)[j] = uint16_t(hi); }
    else if (f != KvQ::TQ2) { const uint32_t hi = sum_sg(sg, (code >> 2) << sh); if (ln == 0) reinterpret_cast<uint32_t*>(row + 64)[j] = hi; }
}
template <KvQ F> inline void store_kv(const sycl::sub_group& sg, int ln, float* v, int8_t* row, half* scale) {
    if constexpr (F == KvQ::Int8) { store_int8(sg, ln, v, row, scale); return; }
    else if constexpr (F == KvQ::Int4) {
        _Pragma("unroll") for (int g = 0; g < 4; g++) { float m = 0; _Pragma("unroll") for (int j = 0; j < 4; j++) m = sycl::fmax(m, sycl::fabs(v[g * 4 + j]));
            const half h = half(sycl::reduce_over_group(sg, m, sycl::maximum<float>()) * (1.0f / 7.5f)); const float r = float(h), inv = r > 0 ? 1.0f / r : 0.0f; if (ln == 0) scale[g] = h;
            _Pragma("unroll") for (int j = 0; j < 4; j++) store_planes(sg, ln, g * 4 + j, uint32_t(sycl::clamp(int(sycl::rint(v[g * 4 + j] * inv)), -8, 7) + 8), row, F); }
    } else {
        rotate_in(sg, ln, v);
        _Pragma("unroll") for (int g = 0; g < 2; g++) { float n = 0; _Pragma("unroll") for (int j = 0; j < 8; j++) n += v[g * 8 + j] * v[g * 8 + j]; n = sycl::sqrt(sum_sg(sg, n)); const float inv = n > 0 ? 11.313708498984761f / n : 0.0f; int rec = 0;
            _Pragma("unroll") for (int j = 0; j < 8; j++) { const float x = sycl::fabs(v[g * 8 + j]) * inv; uint32_t id; int m;  // x is in standard deviations
                if constexpr (F == KvQ::TQ2) { id = x > 0.981f; m = id ? 10 : 3; id |= v[g * 8 + j] < 0 ? 2 : 0; }
                else if constexpr (F == KvQ::TQ3) { id = (x > 0.493f) + (x > 1.038f) + (x > 1.745f); m = id == 0 ? 11 : id == 1 ? 34 : id == 2 ? 61 : 98; id |= v[g * 8 + j] < 0 ? 4 : 0; }
                else { id = (x > 0.258f) + (x > 0.522f) + (x > 0.800f) + (x > 1.099f) + (x > 1.437f) + (x > 1.848f) + (x > 2.405f); m = id < 4 ? (id < 2 ? (id ? 18 : 6) : id == 2 ? 31 : 44) : id < 6 ? (id == 4 ? 58 : 75) : id == 6 ? 97 : 127; id |= v[g * 8 + j] < 0 ? 8 : 0; }
                rec += m * m; store_planes(sg, ln, g * 8 + j, id, row, F); }
            // Keeps the group's length. The unbiased scale |x|^2 / <x, rounded x> was tried for TQ2 and was no better (KL 0.099 against 0.090).
            const float q = n / sycl::sqrt(float(sum_sg(sg, rec))); if (ln == 0) scale[g] = half(q); }
    }
}
// The query: int8, in the order the dot products read it. Rotated if the keys are. One scale per 128 values, or per 64 without rotation.
constexpr int query_at(int i) { return (i % 16 / 4 * 16 + i / 16) * 4 + i % 4; }  // where value i of a query lies, for every format but Int8
template <KvQ F> inline void store_query(const sycl::sub_group& sg, int ln, float* v, int8_t* row, float* scale) {
    if constexpr (kv_rotated(F)) rotate_in(sg, ln, v); constexpr int G = kv_scales(F), J = 16 / G;
    _Pragma("unroll") for (int g = 0; g < G; g++) { float m = 0; _Pragma("unroll") for (int j = 0; j < J; j++) m = sycl::fmax(m, sycl::fabs(v[g * J + j])); m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()) * (1.0f / 127.0f); const float inv = m > 0 ? 1.0f / m : 0.0f;
        _Pragma("unroll") for (int j = 0; j < J; j++) { const int w = g * J + j; row[F == KvQ::Int8 ? w * 16 + ln : query_at(w * 16 + ln)] = int8_t(sycl::rint(v[w] * inv)); } if (ln == 0) scale[g] = m; }
}

// Norms, rotary positions, and the cache write. qg: each head's query then its gate.
template <int D, int H, int KVH, int ROT, KvQ KF, KvQ VF, int T> void attn_prepare(sycl::queue& q, const float* qg, const float* kin, const float* vin, const float* qn, const float* kn, float eps, const Step<ROT>* st, int8_t* qout, float* qscale, KvHalf kc, KvHalf vc) {
    static_assert(D == 256 && ROT % 32 == 0);
    q.parallel_for(sycl::nd_range<1>(T * (H + 2 * KVH) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), all = it.get_group_linear_id(), tok = all / (H + 2 * KVH), g = all % (H + 2 * KVH); const Step<ROT>* me = st + tok; const int pos = me->pos; constexpr int V = D / 16, R = ROT / 32; float v[V];
        const bool isv = g >= H + KVH, isq = g < H; const int h = isq ? g : isv ? g - H - KVH : g - H; const float* in = isq ? qg + (tok * H + g) * 2 * D : (isv ? vin : kin) + (tok * KVH + h) * D;
        _Pragma("unroll") for (int j = 0; j < V; j++) v[j] = in[j * 16 + ln];
        if (isv) { store_kv<VF>(sg, ln, v, vc.row<VF, KVH>(pos, h), vc.scale<VF, KVH>(pos, h)); return; }
        const float* w = isq ? qn : kn; float n2 = 0; _Pragma("unroll") for (int j = 0; j < V; j++) n2 += v[j] * v[j];
        const float r = sycl::rsqrt(sum_sg(sg, n2) / D + eps); _Pragma("unroll") for (int j = 0; j < V; j++) v[j] *= r * w[j * 16 + ln];
        _Pragma("unroll") for (int j = 0; j < R; j++) { const float c = me->c[j * 16 + ln], s = me->s[j * 16 + ln], x0 = v[j], x1 = v[j + R]; v[j] = x0 * c - x1 * s; v[j + R] = x0 * s + x1 * c; }
        if (isq) store_query<KF>(sg, ln, v, qout + (tok * H + g) * D, qscale + (tok * H + g) * 4); else store_kv<KF>(sg, ln, v, kc.row<KF, KVH>(pos, h), kc.scale<KF, KVH>(pos, h));
    });
}

// Each sub-group handles one head and 16 * runs positions: softmax over its own part, kept as (max, sum, weighted values).
// Values of positions whose weight is below 1e-9 of the largest so far are not read.
// Work for the same positions is launched together, over all heads and tokens, so the cache rows come from VRAM once.
template <int D, int H, int KVH, KvQ KF, KvQ VF, int T, int ROT> void attn_score(sycl::queue& q, const int8_t* qv, const float* qs, KvHalf kc, KvHalf vc, const Step<ROT>* st, int parts, int runs, float* pmax, float* psum, float* pval) {
    static_assert(D == 256);
    q.parallel_for(sycl::nd_range<1>(size_t(T) * H * parts * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), id = it.get_group_linear_id(), c = id / (T * H), tok = id % (T * H) / H, h = id % H, t = (tok * H + h) * parts + c, n = st[tok].pos + 1, kvh = h / (H / KVH);
        const int first = c * runs * 16; if (first >= n) return; constexpr int KW = KVH * kv_bytes(KF), KS = KVH * kv_scales(KF), VW = KVH * kv_bytes(VF), VS = KVH * kv_scales(VF); const float none = -std::numeric_limits<float>::infinity();
        // Int8: lane ln holds bytes 4 * ln .. 4 * ln + 3 of each block of 64. Other formats: lane ln holds word ln, so one scale.
        constexpr int kg = kv_rotated(KF) ? 3 : 2, vg = kv_rotated(VF) ? 3 : 2; const auto qq = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(qv + (tok * H + h) * D)); float qf[4]; const float* qt = qs + (tok * H + h) * 4;
        if constexpr (KF == KvQ::Int8) { _Pragma("unroll") for (int b = 0; b < 4; b++) qf[b] = qt[b] * (1.0f / 16.0f); } else qf[0] = qt[ln >> kg] * (1.0f / 16.0f);
        float M = none, S = 0, acc[16]; _Pragma("unroll") for (int j = 0; j < 16; j++) acc[j] = 0;
        for (int r = 0; r < runs; r++) { const int p0 = first + r * 16; if (p0 >= n) break; const int cnt = sycl::min(16, n - p0); float mine = none;
            const int8_t* kr = kc.row<KF, KVH>(p0, kvh); const half* ks = kc.scale<KF, KVH>(p0, kvh);
            for (int p = 0; p < cnt; p++) { const half* sc = ks + p * KS; float s = 0;
                if constexpr (KF == KvQ::Int8) { const auto k = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(kr + p * KW)); _Pragma("unroll") for (int b = 0; b < 4; b++) s += float(sycl::ext::oneapi::dot_acc(int(qq[b]), int(k[b]), 0)) * (qf[b] * float(sc[b])); }
                else { const Code w = load_code<KF>(sg, kr + p * KW); int d = 0; _Pragma("unroll") for (int i = 0; i < 4; i++) d = sycl::ext::oneapi::dot_acc(values4<KF>(w, i), int(qq[i]), d); s = float(d) * (qf[0] * float(sc[ln >> kg])); }
                s = sum_sg(sg, s); if (ln == p) mine = s; }
            const float m = sycl::reduce_over_group(sg, mine, sycl::maximum<float>()), top = sycl::fmax(M, m), keep = S > 0 ? sycl::exp(M - top) : 0.0f, e = ln < cnt ? sycl::exp(mine - top) : 0.0f; M = top;
            S = S * keep + sum_sg(sg, e); _Pragma("unroll") for (int j = 0; j < 16; j++) acc[j] *= keep;
            const int8_t* vr = vc.row<VF, KVH>(p0, kvh); const half* vs = vc.scale<VF, KVH>(p0, kvh);
            for (int p = 0; p < cnt; p++) { const float w = sycl::group_broadcast(sg, e, p); if (w < 1e-9f) continue; const half* sc = vs + p * VS;
                if constexpr (VF != KvQ::Int8) { const Code x = load_code<VF>(sg, vr + p * VW); const float f = w * float(sc[ln >> vg]);
                    _Pragma("unroll") for (int i = 0; i < 4; i++) { const int y = values4<VF>(x, i); acc[i * 4] += f * float(int8_t(y)); acc[i * 4 + 1] += f * float(int8_t(y >> 8)); acc[i * 4 + 2] += f * float(int8_t(y >> 16)); acc[i * 4 + 3] += f * float(y >> 24); } }
                else { const auto v = blk<uint32_t, 4>(sg, reinterpret_cast<const uint32_t*>(vr + p * VW));
                    _Pragma("unroll") for (int b = 0; b < 4; b++) { const float f = w * float(sc[b]); const int x = int(v[b]); acc[b * 4] += f * float(int8_t(x)); acc[b * 4 + 1] += f * float(int8_t(x >> 8)); acc[b * 4 + 2] += f * float(int8_t(x >> 16)); acc[b * 4 + 3] += f * float(x >> 24); } } } }
        if (ln == 0) { pmax[t] = M; psum[t] = S; } float* o = pval + size_t(t) * D;
        if constexpr (VF != KvQ::Int8) { _Pragma("unroll") for (int i = 0; i < 16; i++) o[ln * 16 + i] = acc[i]; }
        else { _Pragma("unroll") for (int b = 0; b < 4; b++) _Pragma("unroll") for (int i = 0; i < 4; i++) o[b * 64 + ln * 4 + i] = acc[b * 4 + i]; }
    });
}

// What the CPU made of the cached rows in system RAM (cpu_attn.hpp): one more part for each head, in memory the card can read. scale: how much larger the card's own sums are.
struct FarPart { const float *top, *sum, *val; float scale; };
// Combines the parts of each head, applies the sigmoid gate, and quantizes for the output projection.
// With act = float*, the values are stored as they are.
template <int D, int H, KvQ VF, int T, class Act = ActK, int ROT> void attn_out(sycl::queue& q, const float* qg, const Step<ROT>* st, int parts, int runs, const float* pmax, const float* psum, const float* pval, Act act, const int* listed = nullptr, FarPart away = {}) {  // listed: blocks of 4 positions in use, for kernels_qwen4.hpp
    q.parallel_for(sycl::nd_range<1>(T * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), h = it.get_group_linear_id(), tok = h / H, used = listed ? (listed[tok] + 3) / 4 : st[tok].pos / (16 * runs) + 1; constexpr int V = D / 16;
        float M = -std::numeric_limits<float>::infinity(); for (int c = ln; c < used; c += 16) M = sycl::fmax(M, pmax[h * parts + c]); M = sycl::reduce_over_group(sg, M, sycl::maximum<float>()); if (away.top) M = sycl::fmax(M, away.top[h]);
        float v[V], S = 0; _Pragma("unroll") for (int j = 0; j < V; j++) v[j] = 0;
        if (away.top) { const float w = sycl::exp(away.top[h] - M) * away.scale; S = w * away.sum[h]; const float* p = away.val + size_t(h) * D; _Pragma("unroll") for (int j = 0; j < V; j++) v[j] = w * p[j * 16 + ln]; }
        for (int c = 0; c < used; c++) { const int t = h * parts + c; const float w = sycl::exp(pmax[t] - M); S += w * psum[t]; const float* p = pval + size_t(t) * D; _Pragma("unroll") for (int j = 0; j < V; j++) v[j] += w * p[j * 16 + ln]; }
        if constexpr (kv_rotated(VF)) rotate_out(sg, ln, v);
        _Pragma("unroll") for (int j = 0; j < V; j++) v[j] *= sigmoid(qg[(2 * h + 1) * D + j * 16 + ln]) / S;
        if constexpr (std::is_same_v<Act, float*>) { _Pragma("unroll") for (int j = 0; j < V; j++) act[h * D + j * 16 + ln] = v[j]; }
        else { _Pragma("unroll") for (int m = 0; m < D / 32; m++) store_block<H * D>(sg, ln, h % H * (D / 32) + m, v[2 * m], v[2 * m + 1], act.at(tok, H * D)); }
    });
}

// ---- Expert routing: the U largest of N logits, and their softmax weights among themselves. uses counts every choice.
template <int N, int U, int T> void route(sycl::queue& q, const float* logits, int* ids, float* wt, uint32_t* uses, int n = T) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), tok = it.get_group_linear_id(); constexpr int P = N / 16; const float none = -std::numeric_limits<float>::infinity(); float v[P]; _Pragma("unroll") for (int j = 0; j < P; j++) v[j] = logits[tok * N + j * 16 + ln];
        float top[U], S = 0;
        _Pragma("unroll") for (int u = 0; u < U; u++) { float b = none; int bj = 0; _Pragma("unroll") for (int j = 0; j < P; j++) if (v[j] > b) { b = v[j]; bj = j; }
            const float m = sycl::reduce_over_group(sg, b, sycl::maximum<float>()); const int id = sycl::reduce_over_group(sg, b == m ? bj * 16 + ln : N - 1, sycl::minimum<int>());
            _Pragma("unroll") for (int j = 0; j < P; j++) if (j * 16 + ln == id) v[j] = none; if (ln == 0) { ids[tok * U + u] = id; sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(uses[id])++; } top[u] = sycl::exp(u ? m - top[0] : 0.0f); if (u == 0) { S = 1; top[0] = m; } else S += top[u]; }
        if (ln == 0) { float* o = wt + tok * U; o[0] = 1.0f / S; _Pragma("unroll") for (int u = 1; u < U; u++) o[u] = top[u] / S; }
    });
}

// SiLU(gate) * up for a dense feed-forward layer, as int8. With w, the output is also scaled by sigmoid(w . x).
template <int K, int E, int T, class Act = ActK> void gated_act(sycl::queue& q, const float* g, const float* u, const float* w, const float* x, Act o, int n = T) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 2, K / 2), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int tok = it.get_group_linear_id(), ln = sg.get_local_linear_id(), sb = sg.get_group_linear_id(), id = it.get_local_linear_id(); float gain = 1;
        if (w) { float s = 0; for (int i = id; i < E; i += K / 2) s += w[i] * x[tok * E + i]; gain = sigmoid(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>())); }
        const int a = tok * K + sb * 32 + ln, b = a + 16; store_block<K>(sg, ln, sb, silu(g[a]) * u[a], silu(g[b]) * u[b], o.at(tok, K), gain);
    });
}

// Index of the largest of N values. tmp: 2 * (N / 1024 + 1) floats.
inline void argmax(sycl::queue& q, const float* v, int N, float* tmp, int* out) {
    const int G = (N + 1023) / 1024;
    q.parallel_for(sycl::nd_range<1>(G * 256, 256), [=](sycl::nd_item<1> it) { const int g = it.get_group_linear_id(), l = it.get_local_linear_id(); float b = -std::numeric_limits<float>::infinity(); int bi = N; for (int i = g * 1024 + l; i < sycl::min(N, (g + 1) * 1024); i += 256) if (v[i] > b) { b = v[i]; bi = i; }
        const float m = sycl::reduce_over_group(it.get_group(), b, sycl::maximum<float>()); const int mi = sycl::reduce_over_group(it.get_group(), b == m ? bi : N, sycl::minimum<int>()); if (l == 0) { tmp[2 * g] = m; tmp[2 * g + 1] = sycl::bit_cast<float>(mi); } });
    q.single_task([=] { float b = -std::numeric_limits<float>::infinity(); int bi = 0; for (int g = 0; g < G; g++) if (tmp[2 * g] > b) { b = tmp[2 * g]; bi = sycl::bit_cast<int>(tmp[2 * g + 1]); } *out = bi; });
}
} // namespace b4a
