// Cache rows of 4, 3 or 2 bits a value for the engines that keep one row per token (TurboQuant, arXiv 2504.19874; see kernels_hybrid.hpp for the levels).
// A row is first mixed by a Walsh-Hadamard transform with random signs, which spreads its large values evenly. That changes no product of two vectors that are both mixed.
// So the questions are mixed like the keys, and answers put together from mixed rows are mixed back (or the matrix that reads them is mixed instead, once, while loading).
#pragma once
#include "kernels_batch.hpp"
namespace b4a {
// R * 16 values in v[R], R a power of two. back: undoes it.
inline float tq_sign(int j, int ln, float x) { return flip(j * 16 + (j >> 3) * 37 + ln, x); }
template <int R> inline void tq_mix(const sycl::sub_group& sg, float* v, bool back) {
    const int ln = sg.get_local_linear_id(); if (!back) _Pragma("unroll") for (int j = 0; j < R; j++) v[j] = tq_sign(j, ln, v[j]);
    _Pragma("unroll") for (int j = 0; j < R; j++) { float x = v[j]; _Pragma("unroll") for (int h = 1; h < 16; h *= 2) { const float o = sycl::permute_group_by_xor(sg, x, h); x = ln & h ? o - x : x + o; } v[j] = x; }
    _Pragma("unroll") for (int h = 1; h < R; h *= 2) _Pragma("unroll") for (int j = 0; j < R; j++) if (!(j & h)) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    static_assert(R == 8 || R == 16); constexpr float F = R == 8 ? 0.08838834764831845f : 0.0625f; _Pragma("unroll") for (int j = 0; j < R; j++) { v[j] *= F; if (back) v[j] = tq_sign(j, ln, v[j]); }
}
// The same on the CPU, for every 128 of n values.
inline void tq_mix_host(float* x, size_t n) {
    for (size_t at = 0; at + 128 <= n; at += 128) { float* v = x + at; for (int i = 0; i < 128; i++) v[i] = flip(i, v[i]); for (int h = 1; h < 128; h *= 2) for (int i = 0; i < 128; i++) if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; } for (int i = 0; i < 128; i++) v[i] *= 0.08838834764831845f; }
}
// Undoes the mixing of `rows` rows of R * 16 values in place.
template <int R> void tq_unmix(sycl::queue& q, size_t rows, float* x) {
    q.parallel_for(sycl::nd_range<1>(rows * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); float* p = x + it.get_group_linear_id() * R * 16; const int ln = sg.get_local_linear_id(); float v[R]; _Pragma("unroll") for (int r = 0; r < R; r++) v[r] = blk1(sg, p + r * 16); tq_mix<R>(sg, v, true); _Pragma("unroll") for (int r = 0; r < R; r++) p[r * 16 + ln] = v[r]; });
}
constexpr KvQ tq_format(int bits) { return bits == 4 ? KvQ::TQ4 : bits == 3 ? KvQ::TQ3 : KvQ::TQ2; }
// Mixed values to codes: a level number with the sign on top. Returns the scale that keeps the row's length.
template <int BITS, int R> inline float tq_codes(const sycl::sub_group& sg, const float* v, uint32_t* id) {
    float z = 0; int rec = 0; _Pragma("unroll") for (int j = 0; j < R; j++) z += v[j] * v[j]; z = sycl::sqrt(sum_sg(sg, z)); const float inv = z > 0 ? (R == 8 ? 11.313708498984761f : 16.0f) / z : 0.0f;
    _Pragma("unroll") for (int j = 0; j < R; j++) { const float x = sycl::fabs(v[j]) * inv; uint32_t c; int m;  // x is in standard deviations
        if constexpr (BITS == 2) { c = x > 0.981f; m = c ? 10 : 3; }
        else if constexpr (BITS == 3) { c = (x > 0.493f) + (x > 1.038f) + (x > 1.745f); m = c == 0 ? 11 : c == 1 ? 34 : c == 2 ? 61 : 98; }
        else { c = (x > 0.258f) + (x > 0.522f) + (x > 0.800f) + (x > 1.099f) + (x > 1.437f) + (x > 1.848f) + (x > 2.405f); m = c < 4 ? (c < 2 ? (c ? 18 : 6) : c == 2 ? 31 : 44) : c < 6 ? (c == 4 ? 58 : 75) : c == 6 ? 97 : 127; }
        id[j] = c | (v[j] < 0 ? 1u << (BITS - 1) : 0u); rec += m * m; }
    return z / sycl::sqrt(float(sum_sg(sg, rec)));
}

// ---- 4 bits, 64 bytes for 128 values: the low two bits of the codes, then the high two, each as 8 words in the order of kernels_hybrid.hpp's bit planes.
// step: how many words lie between two of a row, where the words of several rows are kept side by side. Returns the scale.
template <int R = 8> inline float store_tq4(const sycl::sub_group& sg, const float* v, int8_t* to, int step = 1) {
    const int ln = sg.get_local_linear_id(), sh = (ln & 3) * 8 + (ln >> 2) * 2; uint32_t id[R]; const float q = tq_codes<4, R>(sg, v, id); uint32_t* w = reinterpret_cast<uint32_t*>(to);
    _Pragma("unroll") for (int j = 0; j < R; j++) { const uint32_t lo = sum_sg(sg, (id[j] & 3) << sh), hi = sum_sg(sg, (id[j] >> 2) << sh); const int at = j / 8 * 16 + j % 8; if (ln == 0) { w[at * step] = lo; w[(at + 8) * step] = hi; } } return q;
}
// The same for 4, 3 or 2 bits: 4 * BITS words. 3 bits: the third bits of two times 16 values share a word; 2 bits: only the first 8 words.
template <int BITS, int R = 8> inline float store_tq(const sycl::sub_group& sg, const float* v, int8_t* to, int step = 1) {
    static_assert(BITS >= 2 && BITS <= 4); if constexpr (BITS == 4) return store_tq4<R>(sg, v, to, step);
    else { const int ln = sg.get_local_linear_id(), sh = (ln & 3) * 8 + (ln >> 2) * 2; uint32_t id[R]; const float q = tq_codes<BITS, R>(sg, v, id); uint32_t* w = reinterpret_cast<uint32_t*>(to);
        _Pragma("unroll") for (int j = 0; j < R; j++) { const uint32_t lo = sum_sg(sg, (id[j] & 3) << sh); if (ln == 0) w[(j / 8 * 4 * BITS + j % 8) * step] = lo; }
        if constexpr (BITS == 3) _Pragma("unroll") for (int j = 0; j < R / 2; j++) { const uint32_t hi = sum_sg(sg, (id[2 * j] >> 2) << ln | (id[2 * j + 1] >> 2) << (16 + ln)); if (ln == 0) w[(j / 4 * 12 + 8 + j % 4) * step] = hi; }
        return q; }
}
// R rows of 128 values as signed bytes, in plain order. raw: their 16 words each.
template <int R> B4A_ESIMD es::simd<uint32_t, 32 * R> open_tq4(es::simd<uint32_t, 16 * R> raw) {
    es::simd<uint32_t, 8 * R> lo, hi; es::simd<uint32_t, 32 * R> o;
#pragma unroll
    for (int r = 0; r < R; r++) { lo.template select<8, 1>(r * 8) = raw.template select<8, 1>(r * 16); hi.template select<8, 1>(r * 8) = raw.template select<8, 1>(r * 16 + 8); }
#pragma unroll
    for (int i = 0; i < 4; i++) o.template select<8 * R, 4>(i) = values4v<KvQ::TQ4, 8 * R>(lo, hi, i);
    return o;
}
// The same for rows of 4, 3 or 2 bits, 4 * BITS words each.
template <int BITS, int R> B4A_ESIMD es::simd<uint32_t, 32 * R> open_tq(es::simd<uint32_t, 4 * BITS * R> raw) {
    static_assert(BITS >= 2 && BITS <= 4); if constexpr (BITS == 4) return open_tq4<R>(raw);
    else { es::simd<uint32_t, 8 * R> lo, hi = 0u; es::simd<uint32_t, 32 * R> o;
#pragma unroll
        for (int r = 0; r < R; r++) { lo.template select<8, 1>(r * 8) = raw.template select<8, 1>(r * 4 * BITS); if constexpr (BITS == 3) { es::simd<uint32_t, 4> up = raw.template select<4, 1>(r * 12 + 8); hi.template select<4, 2>(r * 8) = up & 0xFFFFu; hi.template select<4, 2>(r * 8 + 1) = up >> 16; } }
#pragma unroll
        for (int i = 0; i < 4; i++) o.template select<8 * R, 4>(i) = values4v<tq_format(BITS), 8 * R>(lo, hi, i);
        return o; }
}
// Only values part * 32 .. part * 32 + 31 of 8 such rows, [row][8 words].
B4A_ESIMD es::simd<uint32_t, 64> tq4_part(es::simd<uint32_t, 128>& raw, int part) {
    es::simd<uint32_t, 16> lo, hi; es::simd<uint32_t, 64> o;
#pragma unroll
    for (int r = 0; r < 8; r++) { lo.template select<2, 1>(r * 2) = raw.template select<2, 1>(r * 16 + part * 2); hi.template select<2, 1>(r * 2) = raw.template select<2, 1>(r * 16 + 8 + part * 2); }
#pragma unroll
    for (int i = 0; i < 4; i++) { es::simd<uint32_t, 16> u = values4v<KvQ::TQ4, 16>(lo, hi, i); o.template select<8, 8>(i) = u.template select<8, 2>(0); o.template select<8, 8>(4 + i) = u.template select<8, 2>(1); }
    return o;
}

template <int BITS> B4A_ESIMD es::simd<uint32_t, 64> tq_part(es::simd<uint32_t, 32 * BITS>& raw, int part) {
    if constexpr (BITS == 4) return tq4_part(raw, part);
    else { es::simd<uint32_t, 16> lo, hi = 0u; es::simd<uint32_t, 64> o;
#pragma unroll
        for (int r = 0; r < 8; r++) { lo.template select<2, 1>(r * 2) = raw.template select<2, 1>(r * 4 * BITS + part * 2); if constexpr (BITS == 3) { const uint32_t up = raw[r * 12 + 8 + part]; hi[r * 2] = up & 0xFFFFu; hi[r * 2 + 1] = up >> 16; } }
#pragma unroll
        for (int i = 0; i < 4; i++) { es::simd<uint32_t, 16> u = values4v<tq_format(BITS), 16>(lo, hi, i); o.template select<8, 8>(i) = u.template select<8, 2>(0); o.template select<8, 8>(4 + i) = u.template select<8, 2>(1); }
        return o; }
}

// ---- Compressed attention rows (MLA) of 512 values and the 64 of the position key. 32 of the 512 make a piece of BITS words: the low two bits of the codes (2 words), then
// the rest: 2 words, 2 half-words, or nothing. After the 16 pieces: the 64 as int8, a half as scale for each 128, one for the 64, and 6 bytes to fill up.
constexpr int mla_bytes(int bits) { return bits == 16 ? 576 * 2 : 64 * bits + 80; }
template <int BITS> inline float store_pieces(const sycl::sub_group& sg, const float* v, uint32_t* to) {  // v[8]: 128 mixed values, 4 pieces
    const int ln = sg.get_local_linear_id(), sh = (ln & 3) * 8 + (ln >> 2) * 2; uint32_t id[8]; const float q = tq_codes<BITS, 8>(sg, v, id);
    _Pragma("unroll") for (int p = 0; p < 4; p++) { const uint32_t a = id[2 * p], b = id[2 * p + 1], l0 = sum_sg(sg, (a & 3) << sh), l1 = sum_sg(sg, (b & 3) << sh); uint32_t* w = to + p * BITS; if (ln == 0) { w[0] = l0; w[1] = l1; }
        if constexpr (BITS == 4) { const uint32_t h0 = sum_sg(sg, (a >> 2) << sh), h1 = sum_sg(sg, (b >> 2) << sh); if (ln == 0) { w[2] = h0; w[3] = h1; } } else if constexpr (BITS == 3) { const uint32_t h = sum_sg(sg, (a >> 2) << ln | (b >> 2) << (16 + ln)); if (ln == 0) w[2] = h; } }
    return q;
}
B4A_ESIMD es::simd<half, 128> scaled(es::simd<int8_t, 128> b, es::simd<float, 8> scale) {  // [row][16]
    es::simd<half, 128> o;
#pragma unroll
    for (int r = 0; r < 8; r++) { es::simd<int8_t, 16> x = b.template select<16, 1>(r * 16); es::simd<float, 16> f = es::convert<float>(x); f *= float(scale[r]); o.template select<16, 1>(r * 16) = es::convert<half>(f); }
    return o;
}
// The first (AT = 0) or last 16 columns of the same piece of 8 rows, [row][column]. raw: [row][BITS words].
template <int BITS, int AT> B4A_ESIMD es::simd<half, 128> open_piece(es::simd<uint32_t, 8 * BITS> raw, es::simd<float, 8> scale) {
    es::simd<uint32_t, 8> lo = raw.template select<8, BITS>(AT), hi = 0u; es::simd<uint32_t, 32> w;
    if constexpr (BITS == 4) hi = raw.template select<8, 4>(2 + AT); else if constexpr (BITS == 3) { hi = raw.template select<8, 3>(2); if constexpr (AT) hi >>= 16; else hi &= 0xFFFFu; }
#pragma unroll
    for (int i = 0; i < 4; i++) w.template select<8, 4>(i) = values4v<tq_format(BITS), 8>(lo, hi, i);
    return scaled(es::simd<int8_t, 128>(w.template bit_cast_view<int8_t>()), scale);
}
// 8 whole rows, 16 columns at a time: take(d, x) for d = 0 .. 35, x: [row][8 pairs of 16-bit floats]. from(r): where row r begins. Little is held at a time: the callers need most registers.
template <int BITS, class From, class Take> B4A_ESIMD void eight_rows(From from, Take take) {
    es::simd<float, 40> scale;  // [part of a row][row]
#pragma unroll
    for (int r = 0; r < 8; r++) { es::simd<uint32_t, 4> w = ld<4>(from(r) + 64 * BITS + 64); es::simd<half, 8> h = w.template bit_cast_view<half>(); es::simd<float, 8> f = es::convert<float>(h); scale.template select<5, 8>(r) = f.template select<5, 1>(0); }
#pragma unroll
    for (int d = 0; d < 4; d++) { es::simd<uint32_t, 32> b;
#pragma unroll
        for (int r = 0; r < 8; r++) b.template select<4, 1>(r * 4) = ld<4>(from(r) + 64 * BITS + d * 16);
        es::simd<half, 128> x = scaled(es::simd<int8_t, 128>(b.template bit_cast_view<int8_t>()), scale.template select<8, 1>(32)); take(32 + d, es::simd<uint32_t, 64>(x.template bit_cast_view<uint32_t>())); }
#pragma unroll
    for (int g = 0; g < 8; g++) { es::simd<uint32_t, 16 * BITS> raw; es::simd<float, 8> s = scale.template select<8, 1>(g / 2 * 8);  // two pieces
#pragma unroll
        for (int r = 0; r < 8; r++) raw.template select<2 * BITS, 1>(r * 2 * BITS) = ld<2 * BITS>(from(r) + g * 8 * BITS);
#pragma unroll
        for (int d = 0; d < 2; d++) { es::simd<uint32_t, 8 * BITS> part;
#pragma unroll
            for (int r = 0; r < 8; r++) part.template select<BITS, 1>(r * BITS) = raw.template select<BITS, 1>((r * 2 + d) * BITS);
            { es::simd<half, 128> x = open_piece<BITS, 0>(part, s); take(g * 4 + d * 2, es::simd<uint32_t, 64>(x.template bit_cast_view<uint32_t>())); }
            { es::simd<half, 128> x = open_piece<BITS, 1>(part, s); take(g * 4 + d * 2 + 1, es::simd<uint32_t, 64>(x.template bit_cast_view<uint32_t>())); } } }
}
// 8 rows' words of piece c, and their scales.
template <int BITS, class From> B4A_ESIMD void one_piece(From from, int c, es::simd<uint32_t, 8 * BITS>& raw, es::simd<float, 8>& scale) {
#pragma unroll
    for (int r = 0; r < 8; r++) { const uint8_t* p = from(r); raw.template select<BITS, 1>(r * BITS) = ld<BITS>(p + c * BITS * 4); es::simd<uint32_t, 1> w = ld<1>(p + 64 * BITS + 64 + c / 8 * 4); es::simd<half, 2> h = w.template bit_cast_view<half>(); es::simd<float, 2> f = es::convert<float>(h); scale[r] = c / 4 % 2 ? float(f[1]) : float(f[0]); }
}
} // namespace b4a
