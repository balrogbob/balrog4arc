// Dense models whose matrices come in many formats at once ("mixed"): how we keep them in VRAM, and the CPU side of it.
// 16 rows are packed together, so that one instruction unpacks the same 4 columns of 16 rows, in the order the matrix unit wants them.
#pragma once
#include "dense_formats.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>

namespace b4a {
// Numbered apart from Fmt and DFmt: see dense_formats.hpp.
enum class MFmt { Q8_0 = 200, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, Q4_0, S3_K, S4_K, S5_K, S6_K, S8_K, S1_K, S2_E };

// A unit is 256 columns of 16 rows: [head][8 parts of 32 columns, each `words` x 16 rows of u32].
// The head holds, each 16 rows wide: fp16 d (and dmin) | scale bytes: part, or half part when `two` | minimum bytes | high index bytes.
//   two: the first and the last 16 columns of a part have their own scale. In Q2_K, IQ2_XS and IQ2_S both share a byte; IQ3_S keeps two
//   parts in a byte. IQ2_XXS and IQ3_XXS have their scales among the sign bits. Q8_0 and Q4_0 have fp16 scales, one for each part.
template <MFmt F> struct MTr;
#define B4A_MTR(f, t, src_, words_, sb, mb, hb, two_, mins) template <> struct MTr<MFmt::f> { static constexpr int type = t, src = src_, words = words_, scale = sb, min = mb, hi = hb; static constexpr bool two = two_, mn = mins; static constexpr const char* name = #f; };
B4A_MTR(Q8_0, 8, 272, 8, 256, 0, 0, false, false)
B4A_MTR(Q2_K, 10, 84, 2, 128, 128, 0, true, true)
B4A_MTR(Q3_K, 11, 110, 3, 256, 0, 0, true, false)
B4A_MTR(Q4_K, 12, 144, 4, 128, 128, 0, false, true)
B4A_MTR(Q5_K, 13, 176, 5, 128, 128, 0, false, true)
B4A_MTR(Q6_K, 14, 210, 6, 256, 0, 0, true, false)
B4A_MTR(IQ4_XS, 23, 136, 4, 128, 0, 0, false, false)
B4A_MTR(IQ2_XXS, 16, 66, 2, 0, 0, 0, false, false)
B4A_MTR(IQ2_XS, 17, 74, 2, 128, 0, 0, true, false)
B4A_MTR(IQ2_S, 22, 82, 2, 128, 0, 128, true, false)
B4A_MTR(IQ3_XXS, 18, 98, 3, 0, 0, 0, false, false)
B4A_MTR(IQ3_S, 21, 110, 3, 64, 0, 128, false, false)
B4A_MTR(IQ1_S, 19, 50, 1, 128, 0, 128, false, false)  // its 16 bits per part: high byte as scale, low byte as high index byte
B4A_MTR(Q4_0, 2, 144, 4, 256, 0, 0, false, false)
// Strata's S_K: an fp16 scale for 256 columns and one byte of finer scale for 64. Their weights are odd multiples of half a step (S8_K: whole steps).
B4A_MTR(S3_K, 1003, 102, 3, 64, 0, 0, false, false)
B4A_MTR(S4_K, 1004, 134, 4, 64, 0, 0, false, false)
B4A_MTR(S5_K, 1005, 166, 5, 64, 0, 0, false, false)
B4A_MTR(S6_K, 1006, 198, 6, 64, 0, 0, false, false)
B4A_MTR(S8_K, 1008, 262, 8, 64, 0, 0, false, false)
// Strata's two smallest, for experts, with the same scales. S1_K: -1, 0 or 1, five to a byte. S2_E: 8 weights take a row of a table of sizes (e8p_table) and a byte of signs.
B4A_MTR(S1_K, 1001, 58, 8, 64, 0, 0, false, false)  // 8 words once unpacked to bytes; stored as 13 blocks of 64 bytes, see m_pack
B4A_MTR(S2_E, 1007, 70, 2, 64, 0, 0, false, false)
#undef B4A_MTR
template <MFmt F> constexpr bool m_strata() { return F >= MFmt::S3_K && F <= MFmt::S8_K; }
template <MFmt F> constexpr int m_dd() { return F == MFmt::Q8_0 || F == MFmt::Q4_0 ? 0 : MTr<F>::mn ? 64 : 32; }
template <MFmt F> constexpr int m_head() { return m_dd<F>() + MTr<F>::scale + MTr<F>::min + MTr<F>::hi; }
template <MFmt F> constexpr int m_unit() { return m_head<F>() + (F == MFmt::S1_K ? 13 * 64 : 8 * 64 * MTr<F>::words); }
inline std::vector<uint8_t>& e8p_table() { static std::vector<uint8_t> t(2048); return t; }  // [256][8], from the model file
template <MFmt F> constexpr size_t m_bytes(size_t N, int K) { return (N + 15) / 16 * (K / 256) * m_unit<F>(); }

template <class Fn> bool with_mfmt(uint32_t t, Fn&& f) {
    return [&]<size_t... I>(std::index_sequence<I...>) { return ((MTr<MFmt(200 + I)>::type == int(t) && (f.template operator()<MFmt(200 + I)>(), true)) || ...); }(std::make_index_sequence<21>{});
}

// Packs row r (0 to 15) of a unit. p: its 256 weights in the file.
template <MFmt F> void m_pack(const uint8_t* p, uint8_t* dst, int r) {
    auto* d = reinterpret_cast<uint16_t*>(dst); uint8_t *sc = dst + m_dd<F>(), *mn = sc + MTr<F>::scale, *hi = mn + MTr<F>::min; auto* pl = reinterpret_cast<uint32_t*>(dst + m_head<F>()); constexpr int W = MTr<F>::words;
    auto put = [&](int j, int k, uint32_t v) { pl[(j * W + k) * 16 + r] = v; };
    if constexpr (m_strata<F>()) { d[r] = rd16(p); for (int i = 0; i < 4; i++) sc[i * 16 + r] = p[2 + i]; const uint8_t *l = p + 6, *h = l + (F == MFmt::S3_K ? 64 : 128);
        for (int j = 0; j < 8; j++) { uint32_t w[8] = {}; if constexpr (F == MFmt::S8_K) { for (int k = 0; k < 8; k++) w[k] = rd32(l + j * 32 + k * 4); }
            else for (int k = 0; k < 32; k++) { const int i = j * 32 + k; const uint32_t one = h[i / 8] >> (i % 8) & 1, two = h[i / 4] >> (2 * (i % 4)) & 3;  // the layouts of Q3_K to Q6_K
                if constexpr (F == MFmt::S3_K) { w[k / 16] |= uint32_t(l[i / 4] >> (2 * (i % 4)) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3)); w[2] |= one << (8 * (k & 3) + k / 4); } else w[k / 4 & 3] |= uint32_t(l[i / 2] >> (4 * (i & 1)) & 15) << (8 * (k & 3) + (k < 16 ? 0 : 4));
                if constexpr (F == MFmt::S5_K) w[4] |= one << (8 * (k & 3) + k / 4); if constexpr (F == MFmt::S6_K) w[4 + k / 16] |= two << (8 * (k & 3) + 2 * (k / 4 & 3)); }
            for (int k = 0; k < W; k++) put(j, k, w[k]); } }
    else if constexpr (F == MFmt::S1_K) { d[r] = rd16(p); for (int i = 0; i < 4; i++) sc[i * 16 + r] = p[2 + i];
        // Block i of 13 holds columns 4 g .. 4 g + 3 for g = i, i + 13, .. i + 52, the first of them in the highest digit, scaled so that a multiplication
        // by 3 pushes out one digit after the other (the idea of llama.cpp's TQ1_0).
        static const auto digits = [] { std::array<std::array<uint8_t, 5>, 256> t{}; for (int v = 0; v < 256; v++) for (int k = 0, x = v; k < 5; k++, x /= 3) t[v][k] = uint8_t(x % 3); return t; }(); static constexpr int P3[5] = {81, 27, 9, 3, 1};
        uint8_t w[260]; for (int b = 0; b < 52; b++) std::memcpy(w + b * 5, digits[p[6 + b]].data(), 5); for (int i = 0; i < 13; i++) { uint32_t o = 0; for (int c = 0; c < 4; c++) { int v = 0; for (int k = 0; k < 5; k++) { const int g = i + 13 * k; v += (g < 64 ? w[g * 4 + c] : 1) * P3[k]; } o |= uint32_t((v * 256 + 242) / 243) << (8 * c); } pl[i * 16 + r] = o; } }
    else if constexpr (F == MFmt::S2_E) { d[r] = rd16(p); for (int i = 0; i < 4; i++) sc[i * 16 + r] = p[2 + i]; for (int j = 0; j < 8; j++) { uint32_t ix = 0, sg = 0; for (int k = 0; k < 4; k++) { ix |= uint32_t(p[6 + j * 8 + k * 2]) << (8 * k); sg |= uint32_t(p[7 + j * 8 + k * 2]) << (8 * k); } put(j, 0, ix); put(j, 1, sg); } }
    else if constexpr (F == MFmt::Q8_0) { for (int j = 0; j < 8; j++) { const uint8_t* b = p + j * 34; std::memcpy(sc + (j * 16 + r) * 2, b, 2); for (int k = 0; k < 8; k++) put(j, k, rd32(b + 2 + k * 4)); } }
    else if constexpr (F == MFmt::Q4_0) { for (int j = 0; j < 8; j++) { const uint8_t* b = p + j * 18; std::memcpy(sc + (j * 16 + r) * 2, b, 2); for (int k = 0; k < 4; k++) put(j, k, rd32(b + 2 + k * 4)); } }
    else if constexpr (F == MFmt::Q2_K) {  // word h: columns 16 h + 4 q + b at bits 8 b + 2 q
        d[r] = rd16(p + 80); d[16 + r] = rd16(p + 82);
        for (int j = 0; j < 8; j++) { const uint8_t *c = p + 2 * j, *l = p + 16 + j / 4 * 32; sc[j * 16 + r] = uint8_t((c[0] & 15) | (c[1] & 15) << 4); mn[j * 16 + r] = uint8_t(c[0] >> 4 | (c[1] & 0xF0));
            uint32_t w[2] = {}; for (int k = 0; k < 32; k++) w[k / 16] |= uint32_t(l[k] >> (2 * (j & 3)) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3)); put(j, 0, w[0]); put(j, 1, w[1]); }
    } else if constexpr (F == MFmt::Q3_K) { d[r] = rd16(p + 108);
        for (int j = 0; j < 8; j++) { uint32_t w[3] = {}; for (int k = 0; k < 32; k++) { w[k / 16] |= uint32_t(p[32 + j / 4 * 32 + k] >> (2 * (j & 3)) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3)); w[2] |= uint32_t(p[k] >> j & 1) << (8 * (k & 3) + k / 4); }
            for (int k = 0; k < 3; k++) put(j, k, w[k]); for (int h = 0; h < 2; h++) sc[(j * 2 + h) * 16 + r] = uint8_t(int8_t(q3_scale(p + 96, 2 * j + h))); }
    } else if constexpr (F == MFmt::Q4_K || F == MFmt::Q5_K) { d[r] = rd16(p); d[16 + r] = rd16(p + 2); const uint8_t *c = p + 4, *h = p + 16, *l = F == MFmt::Q5_K ? p + 48 : p + 16;
        for (int j = 0; j < 8; j++) { sc[j * 16 + r] = j < 4 ? c[j] & 63 : (c[j + 4] & 15) | (c[j - 4] >> 6) << 4; mn[j * 16 + r] = j < 4 ? c[j + 4] & 63 : (c[j + 4] >> 4) | (c[j] >> 6) << 4; uint32_t w[5] = {};
            for (int k = 0; k < 32; k++) { w[k / 4 & 3] |= uint32_t(l[j / 2 * 32 + k] >> (4 * (j & 1)) & 15) << (8 * (k & 3) + (k < 16 ? 0 : 4)); if (F == MFmt::Q5_K) w[4] |= uint32_t(h[k] >> j & 1) << (8 * (k & 3) + k / 4); } for (int k = 0; k < W; k++) put(j, k, w[k]); }
    } else if constexpr (F == MFmt::Q6_K) { d[r] = rd16(p + 208);
        for (int j = 0; j < 8; j++) { const int g = j / 4, q = j & 3; uint32_t w[6] = {}; for (int k = 0; k < 32; k++) { w[k / 4 & 3] |= uint32_t(p[g * 64 + (q & 1) * 32 + k] >> (q < 2 ? 0 : 4) & 15) << (8 * (k & 3) + (k < 16 ? 0 : 4)); w[4 + k / 16] |= uint32_t(p[128 + g * 32 + k] >> (2 * q) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3)); }
            for (int k = 0; k < 6; k++) put(j, k, w[k]); sc[2 * j * 16 + r] = p[192 + 2 * j]; sc[(2 * j + 1) * 16 + r] = p[193 + 2 * j]; }
    } else if constexpr (F == MFmt::IQ4_XS) { d[r] = rd16(p);
        for (int j = 0; j < 8; j++) { sc[j * 16 + r] = uint8_t(int8_t(((p[4 + j / 2] >> (4 * (j & 1)) & 15) | (rd16(p + 2) >> (2 * j) & 3) << 4) - 32)); const uint8_t* l = p + 8 + j * 16; auto nib = [&](int k) { return uint32_t(l[k & 15] >> (k < 16 ? 0 : 4) & 15); };
            uint32_t w[4] = {}; for (int k = 0; k < 16; k++) w[k / 4] |= (nib(2 * k) | nib(2 * k + 1) << 4) << (8 * (k & 3)); for (int k = 0; k < 4; k++) put(j, k, w[k]); }
    } else if constexpr (F == MFmt::IQ1_S) { d[r] = rd16(p); for (int j = 0; j < 8; j++) { put(j, 0, rd32(p + 2 + 4 * j)); hi[j * 16 + r] = p[34 + 2 * j]; sc[j * 16 + r] = p[35 + 2 * j]; }
    } else { d[r] = rd16(p); p += 2; auto spread = [](uint32_t a) { uint32_t x = 0; for (int l = 0; l < 4; l++) x |= (((a >> (7 * l)) & 127) | ((a >> (28 + l)) & 1) << 7) << (8 * l); return x; };  // as in iq_formats.hpp
        for (int j = 0; j < 8; j++) { uint32_t w[3] = {};
            if constexpr (F == MFmt::IQ2_XXS) { w[0] = rd32(p + 8 * j); w[1] = spread(rd32(p + 8 * j + 4)); }
            else if constexpr (F == MFmt::IQ2_XS) { for (int l = 0; l < 4; l++) { const uint32_t q = rd16(p + 8 * j + 2 * l); w[0] |= (q & 255) << (8 * l); w[1] |= ((q >> 9) | ((q >> 8) & 1) << 7) << (8 * l); } sc[j * 16 + r] = p[64 + j]; }
            else if constexpr (F == MFmt::IQ2_S) { w[0] = rd32(p + 4 * j); w[1] = rd32(p + 32 + 4 * j); hi[j * 16 + r] = p[64 + j]; sc[j * 16 + r] = p[72 + j]; }
            else if constexpr (F == MFmt::IQ3_XXS) { w[0] = rd32(p + 8 * j); w[1] = rd32(p + 8 * j + 4); w[2] = spread(rd32(p + 64 + 4 * j)); }
            else { w[0] = rd32(p + 8 * j); w[1] = rd32(p + 8 * j + 4); w[2] = rd32(p + 72 + 4 * j); hi[j * 16 + r] = p[64 + j]; sc[j / 2 * 16 + r] |= uint8_t((p[104 + j / 2] >> (4 * (j & 1)) & 15) << (4 * (j & 1))); }
            for (int k = 0; k < W; k++) put(j, k, w[k]); }
    }
}

inline constexpr int kNL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};  // the levels of IQ4_NL and IQ4_XS
// One row of any matrix as floats, decoded on the CPU.
inline void any_row(uint32_t type, const uint8_t* p, int K, float* out) {
    switch (type) {
        case 0: std::memcpy(out, p, size_t(K) * 4); return;
        case 1: for (int i = 0; i < K; i++) out[i] = half_to_float(rd16(p + 2 * i)); return;
        case 30: for (int i = 0; i < K; i++) { const uint32_t v = uint32_t(rd16(p + 2 * i)) << 16; std::memcpy(out + i, &v, 4); } return;
        case 2: for (int b = 0; b < K / 32; b++, p += 18) { const float s = half_to_float(rd16(p)); for (int i = 0; i < 16; i++) { out[b * 32 + i] = s * float((p[2 + i] & 15) - 8); out[b * 32 + 16 + i] = s * float((p[2 + i] >> 4) - 8); } } return;
        case 10: for (int b = 0; b < K / 256; b++, p += 84) { const float d = half_to_float(rd16(p + 80)), m = half_to_float(rd16(p + 82)); for (int i = 0; i < 256; i++) { const uint8_t c = p[i / 16]; out[b * 256 + i] = d * float(c & 15) * float(p[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3) - m * float(c >> 4); } } return;
        case 1003: case 1004: case 1005: case 1006: case 1008: for (int b = 0; b < K / 256; b++) { const float d = half_to_float(rd16(p)); const uint8_t *u = p + 2, *l = p + 6, *h = l + (type == 1003 ? 64 : 128); const int top = type == 1008 ? 0 : (1 << (type - 1000)) - 1;
            for (int i = 0; i < 256; i++) { int v; if (type == 1008) v = 2 * int(int8_t(l[i])); else { v = type == 1003 ? l[i / 4] >> (2 * (i % 4)) & 3 : l[i / 2] >> (4 * (i & 1)) & 15; const int one = h[i / 8] >> (i % 8) & 1; if (type == 1003) v |= one << 2; if (type == 1005) v |= one << 4; if (type == 1006) v |= (h[i / 4] >> (2 * (i % 4)) & 3) << 4; v = 2 * v - top; }
                out[b * 256 + i] = d * float(u[i / 64]) * (1.0f / 510.0f) * float(v); } p += type == 1003 ? 102 : type == 1004 ? 134 : type == 1005 ? 166 : type == 1006 ? 198 : 262; } return;
        case 1001: for (int b = 0; b < K / 256; b++, p += 58) { const float d = half_to_float(rd16(p)); for (int i = 0; i < 256; i++) { int v = p[6 + i / 5]; for (int k = 0; k < i % 5; k++) v /= 3; out[b * 256 + i] = d * float(p[2 + i / 64]) * (1.0f / 255.0f) * float(v % 3 - 1); } } return;
        case 1007: for (int b = 0; b < K / 256; b++, p += 70) { const float d = half_to_float(rd16(p)); for (int i = 0; i < 256; i++) { const uint8_t* g = p + 6 + i / 8 * 2; const float m = float(e8p_table()[size_t(g[0]) * 8 + i % 8]); out[b * 256 + i] = d * float(p[2 + i / 64]) * (1.0f / 255.0f) * (g[1] >> (i % 8) & 1 ? -m : m); } } return;
        case 29: for (int b = 0; b < K / 256; b++, p += 56) {  // IQ1_M: 8 weights share a grid entry of -1, 0, 1 and a shift of 1/8 up or down
            const uint8_t *qh = p + 32, *s = p + 48; uint16_t sc[4]; std::memcpy(sc, s, 8); const float d = half_to_float(uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)));
            for (int g = 0; g < 32; g++) { const int j = g / 4, h = qh[g / 2] >> (4 * (g & 1)) & 15; const uint32_t e = q4iq::h_iq1s_grid_gpu[p[g] | (h & 7) << 8]; const float dl = d * float(2 * (sc[j / 2] >> (6 * (j & 1) + 3 * (g % 4 / 2)) & 7) + 1);
                for (int i = 0; i < 8; i++) out[b * 256 + g * 8 + i] = dl * (float(int(e >> (8 * (i & 3) + (i < 4 ? 0 : 4)) & 15) - 1) + (h & 8 ? -0.125f : 0.125f)); } } return;
        case 19: for (int b = 0; b < K / 256; b++, p += 50) {  // IQ1_S: the same grid, with 8 weights to an entry and one scale and shift for 32
            const float d = half_to_float(rd16(p)); for (int g = 0; g < 32; g++) { const uint32_t h = rd16(p + 34 + g / 4 * 2), e = q4iq::h_iq1s_grid_gpu[p[2 + g] | ((h >> (3 * (g & 3))) & 7) << 8]; const float dl = d * float(2 * ((h >> 12) & 7) + 1);
                for (int i = 0; i < 8; i++) out[b * 256 + g * 8 + i] = dl * (float(int(e >> (8 * (i & 3) + (i < 4 ? 0 : 4)) & 15) - 1) + (h & 0x8000 ? -0.125f : 0.125f)); } } return;
        case 20: for (int b = 0; b < K / 32; b++, p += 18) { const float d = half_to_float(rd16(p)); for (int i = 0; i < 16; i++) { out[b * 32 + i] = d * float(kNL[p[2 + i] & 15]); out[b * 32 + 16 + i] = d * float(kNL[p[2 + i] >> 4]); } } return;
        case 42: for (int b = 0; b < K / 64; b++, p += 18) { const float d = half_to_float(rd16(p)); for (int i = 0; i < 64; i++) out[b * 64 + i] = d * float(int(p[2 + i / 4] >> (2 * (i & 3)) & 3) - 1); } return;
        default: break;
    }
    thread_local std::vector<int> w; thread_local std::vector<double> s, m; bool ok = false;
    if (type == 16 || type == 17 || type == 18 || type == 21 || type == 22) { auto run = [&]<Fmt F> { int8_t v[256]; float z[16]; for (int b = 0; b < K / 256; b++) { decode_block<F>(p + size_t(b) * Tr<F>::block, v, z); for (int i = 0; i < 256; i++) out[b * 256 + i] = z[i / 16] * float(v[i]); } };
        type == 16 ? run.operator()<Fmt::IQ2_XXS>() : type == 17 ? run.operator()<Fmt::IQ2_XS>() : type == 18 ? run.operator()<Fmt::IQ3_XXS>() : type == 21 ? run.operator()<Fmt::IQ3_S>() : run.operator()<Fmt::IQ2_S>(); return; }
    w.resize(K); s.resize(K / 16); m.resize(K / 16); ok = with_dfmt(type, [&]<DFmt F> { decode_row<F>(p, K, w.data(), s.data(), m.data()); });
    if (!ok) throw std::runtime_error("no decoder for matrix format " + std::to_string(type)); for (int i = 0; i < K; i++) out[i] = float(s[i / 16] * w[i] - m[i / 16]);
}
// A row as Q8_0, for the rare formats without a kernel of their own (IQ1_M, BF16). 34 bytes per 32 weights.
inline void to_q8(const float* x, int K, uint8_t* out) {
    for (int b = 0; b < K / 32; b++, x += 32, out += 34) { float mx = 0; for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(x[i])); const uint16_t h = sycl::bit_cast<uint16_t>(sycl::half(mx / 127.0f)); std::memcpy(out, &h, 2); const float d = half_to_float(h); for (int i = 0; i < 32; i++) out[2 + i] = uint8_t(int8_t(d > 0 ? std::clamp(int(std::lrint(x[i] / d)), -127, 127) : 0)); }
}
} // namespace b4a
