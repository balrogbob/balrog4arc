// The kernels of DSpark, the drafter of Inkling 2: three layers that see a block of 8 places at once, and a small recurrent head that picks the
// guesses one after the other. Its context is a mix of the big model's state at four depths. Runs on the caches and attention of kernels_inkling.hpp.
// Reference: llama.cpp src/models/dspark.cpp and dflash.cpp (MIT).
#pragma once
#include "kernels_inkling.hpp"

namespace b4a::ink {
constexpr int BLOCK = 8, TAPS = 4, SFF = 9216, MR = 256, JOINT = 2 * MR + 2 * E; constexpr size_t W1_ROW = MR / 32 * 34;
// Positions are turned in two steps, so that the angles stay exact: [1024 fine | 1024 coarse][64][cos, sin].
inline std::vector<float> turn_table(double base) { std::vector<float> o(2048 * 128); for (int i = 0; i < 2048; i++) for (int j = 0; j < 64; j++) { const double a = double(i < 1024 ? i : (i - 1024) * 1024) * std::pow(base, -double(j) / 64); o[(size_t(i) * 64 + j) * 2] = float(std::cos(a)); o[(size_t(i) * 64 + j) * 2 + 1] = float(std::sin(a)); } return o; }
inline void turn(const sycl::sub_group& sg, int ln, float* v, const float* w, const float* table, int pos) {  // norm of one head, then its position
    float s = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) s += v[r] * v[r]; const float f = sycl::rsqrt(sum_sg(sg, s) / D + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, w + r * 16);
    const float *p = table + size_t(pos & 1023) * 128, *c = table + size_t(1024 + (pos >> 10)) * 128; _Pragma("unroll") for (int r = 0; r < 4; r++) { const int j = (r * 16 + ln) * 2; const float x = p[j] * c[j] - p[j + 1] * c[j + 1], y = p[j] * c[j + 1] + p[j + 1] * c[j], a = v[r], b = v[r + 4]; v[r] = a * x - b * y; v[r + 4] = a * y + b * x; }
}
inline float head_int8(const sycl::sub_group& sg, float* v) { float m = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) m = sycl::fmax(m, sycl::fabs(v[r])); m = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); const float inv = m > 0 ? 127.0f / m : 0.0f; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = sycl::rint(v[r] * inv); return m * (1.0f / 127.0f); }
// Keys and values of n tokens, into a cache as keep_kv writes it.
template <int BITS = 8> void keep_turned(sycl::queue& q, int n, const float* ki, const float* vi, const float* kw, const float* table, Cache c, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 2 * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / (2 * KVH), h = g % KVH, p = win->pos + t; const bool isv = g % (2 * KVH) >= KVH; const float* in = (isv ? vi : ki) + size_t(t) * KV + h * D; float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, in + r * 16);
        if (!isv) turn(sg, ln, v, kw, table, p); const size_t at = size_t(p & c.mask); if constexpr (BITS < 8) { tq_mix<8>(sg, v, false); keep_tq<BITS>(sg, v, isv, at, h, c); return; } const float d = head_int8(sg, v); if (ln == 0) (isv ? c.vs : c.ks)[at * KVH + h] = half(d);
        _Pragma("unroll") for (int r = 0; r < 8; r++) { const int ch = r * 16 + ln; if (isv) c.v[((at / 16) * KVH + h) * 2048 + ch * 16 + at % 16] = int8_t(v[r]); else c.k[((at / 8) * KVH + h) * 1024 + (ch / 4) * 32 + (at % 8) * 4 + ch % 4] = int8_t(v[r]); } });
}
template <int BITS = 8> void ask_turned(sycl::queue& q, const float* qf, const float* qw, const float* table, int8_t* qo, float* qs, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * H * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / H, h = g % H; float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, qf + size_t(g) * D + r * 16);
        turn(sg, ln, v, qw, table, win->pos + t); if constexpr (BITS < 8) tq_mix<8>(sg, v, false); const float d = head_int8(sg, v); if (ln == 0) qs[h * 8 + t] = d * 0.08838834764831845f; _Pragma("unroll") for (int r = 0; r < 8; r++) qo[size_t(h) * 1024 + r / 2 * 256 + t * 32 + r % 2 * 16 + ln] = int8_t(v[r]); });
}
// The block's places see all of each other, later ones too: position_bias with 0 where a place may look, minus infinity elsewhere.
inline std::vector<half> block_bias(bool window) {
    const half none = half(-std::numeric_limits<float>::infinity()); std::vector<half> o(size_t(BLOCK) * H * BIAS_ROW, none); for (int t = 0; t < BLOCK; t++) for (int h = 0; h < H; h++) { half* row = &o[(size_t(t) * H + h) * BIAS_ROW]; for (int e = window ? 0 : -EDGE; t + e - 1023 < BLOCK; e++) row[EDGE + e] = half(0.0f); } return o; }
// A mix of the big model's states, normalized: the context of a layer (int8), or of the recurrent head (f).
inline void mix_taps(sycl::queue& q, int n, std::array<const float*, TAPS> x, std::array<float, TAPS> w, const float* nw, ActM o, float* f) {
    per_token(q, n, 1, [=](const sycl::nd_item<1>& it, const Sums& sums) { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = sg.get_group_linear_id(); const size_t t = it.get_group_linear_id(), at = t * E + b * 128; float v[8], s = 0;
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = 0; _Pragma("unroll") for (int i = 0; i < TAPS; i++) v[r] += w[i] * blk1(sg, x[i] + at + r * 16); s += v[r] * v[r]; } sums.give(it, 0, s); sycl::group_barrier(it.get_group()); const float g = sycl::rsqrt(sums.take(0) / E + EPS);
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] *= g * blk1(sg, nw + b * 128 + r * 16); if (f) put(sg, f + at + r * 16, v[r]); } if (o.q) m_quant<E, false>(sg, ln, v, t, b, o); });
}
// One step of the recurrent head. Its input: its state, the token before (a row of w1 in Q8_0), the block's state at this place, the context's.
inline void step_in(sycl::queue& q, int i, const float* state, const uint8_t* w1, const int* prev, const float* hidden, const float* context, const Win* win, ActM o) {
    q.parallel_for(sycl::nd_range<1>(JOINT / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = it.get_group_linear_id(); float v[8];
        if (b >= 2 && b < 4) { const uint8_t* row = w1 + size_t(i == 1 ? win->pad[1] : prev[i - 1]) * W1_ROW; _Pragma("unroll") for (int r = 0; r < 8; r++) { const int c = (b - 2) * 128 + r * 16 + ln; const uint8_t* k = row + c / 32 * 34; v[r] = float(*reinterpret_cast<const half*>(k)) * float(int8_t(k[2 + c % 32])); } }
        else { const float* x = b < 2 ? state + b * 128 : b < 4 + E / 128 ? hidden + size_t(i) * E + (b - 4) * 128 : context + size_t(win->pad[0]) * E + (b - 4 - E / 128) * 128; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, x + r * 16); }
        m_quant<JOINT, false>(sg, ln, v, 0, b, o); });
}
inline void step_out(sycl::queue& q, const float* y, const float* bias, float* state, ActM o) {  // the new state, and what the output matrix of the head reads
    q.parallel_for(sycl::nd_range<1>(MR / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), b = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) { const int c = b * 128 + r * 16; auto at = [&](int k) { return blk1(sg, y + k * MR + c) + blk1(sg, bias + k * MR + c); };
            const float g = sigmoid(at(0)), x = sycl::tanh(at(1)), s = blk1(sg, state + c); put(sg, state + c, x + g * (s - x)); v[r] = sycl::tanh(at(2)); } m_quant<MR, false>(sg, ln, v, 0, b, o); });
}
} // namespace b4a::ink
