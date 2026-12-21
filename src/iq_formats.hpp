// GGML i-quant formats: scalar CPU reference, and the repacked layout the Arc kernels read.
#pragma once
#include "../third_party/ggml_iq_tables_host.hpp"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

namespace b4a {

enum class Fmt { IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, PTQ1_S };

// All formats store 256 weights per block, in 8 sub-blocks of 32. Repacking keeps the byte count.
//   idx_words  u32 of low codebook-index bits per sub-block
//   ksign      sign word holds 4 x 7 sign bits (8th is parity), with one spare bit per byte
//   hi_bytes   extra index-bit bytes per sub-block
//   sc_bits    separate scale bits per sub-block (0 = packed in the sign word)
template <Fmt F> struct Tr;
template <> struct Tr<Fmt::IQ2_XXS> { static constexpr int block = 66,  idx_words = 1, hi_bytes = 0, sc_bits = 0, grid = 256;  static constexpr bool ksign = true,  wide = true;  static constexpr const char* name = "IQ2_XXS"; };
template <> struct Tr<Fmt::IQ2_XS>  { static constexpr int block = 74,  idx_words = 1, hi_bytes = 0, sc_bits = 8, grid = 512;  static constexpr bool ksign = true,  wide = true;  static constexpr const char* name = "IQ2_XS"; };
template <> struct Tr<Fmt::IQ2_S>   { static constexpr int block = 82,  idx_words = 1, hi_bytes = 1, sc_bits = 8, grid = 1024; static constexpr bool ksign = false, wide = true;  static constexpr const char* name = "IQ2_S"; };
template <> struct Tr<Fmt::IQ3_XXS> { static constexpr int block = 98,  idx_words = 2, hi_bytes = 0, sc_bits = 0, grid = 256;  static constexpr bool ksign = true,  wide = false; static constexpr const char* name = "IQ3_XXS"; };
template <> struct Tr<Fmt::IQ3_S>   { static constexpr int block = 110, idx_words = 2, hi_bytes = 1, sc_bits = 4, grid = 512;  static constexpr bool ksign = false, wide = false; static constexpr const char* name = "IQ3_S"; };
// IQ1_M has 56 bytes per block in the file. Here its second word per sub-block holds 4 x (3 high index bits + shift), then two 3-bit scales.
template <> struct Tr<Fmt::IQ1_M>   { static constexpr int block = 66,  idx_words = 1, hi_bytes = 0, sc_bits = 0, grid = 2048; static constexpr bool ksign = false, wide = true;  static constexpr const char* name = "IQ1_M"; };

// PTQ1_S (ternary, ggml type 146) has 36 bytes per 128 weights in the file: 26 of base-3 digits, the fp16 d, and a 2-bit code for every 4
// weights, which stretches or shrinks them. Here every 4 weights and their code are one 9-bit index into a table of signed bytes, laid out
// like IQ3_S without its signs and scales, with a d per 128 weights: 76 bytes per 256.
template <> struct Tr<Fmt::PTQ1_S>  { static constexpr int block = 76,  idx_words = 2, hi_bytes = 1, sc_bits = 0, grid = 324;  static constexpr bool ksign = false, wide = false; static constexpr const char* name = "PTQ1_S"; };
template <Fmt F> constexpr int sign_words = F == Fmt::PTQ1_S ? 0 : 1;

template <Fmt F> constexpr int file_bytes(int K) { return K / 256 * (F == Fmt::IQ1_M ? 56 : F == Fmt::PTQ1_S ? 72 : Tr<F>::block); }
template <Fmt F> constexpr int row_bytes(int K) { return K / 256 * Tr<F>::block; }

// Row layout for I = K/512 sub-blocks per lane, 16 lanes. Lane l owns sub-blocks l*I .. l*I+I-1.
//   [planes: I x (idx_words + 1) u32 per lane, lane-interleaved][hi bytes][scale bits][fp16 d per block]
template <Fmt F> constexpr int off_hi(int K) { return K / 32 * 4 * (Tr<F>::idx_words + sign_words<F>); }
template <Fmt F> constexpr int off_sc(int K) { return off_hi<F>(K) + K / 32 * Tr<F>::hi_bytes; }
template <Fmt F> constexpr int off_d(int K)  { return off_sc<F>(K) + K / 32 * Tr<F>::sc_bits / 8; }
static_assert(off_d<Fmt::PTQ1_S>(2048) + 32 == row_bytes<Fmt::PTQ1_S>(2048) && off_d<Fmt::PTQ1_S>(512) + 8 == row_bytes<Fmt::PTQ1_S>(512));
static_assert(off_d<Fmt::IQ3_S>(2048) + 16 == row_bytes<Fmt::IQ3_S>(2048));
static_assert(off_d<Fmt::IQ3_S>(512) + 4 == row_bytes<Fmt::IQ3_S>(512));
static_assert(off_d<Fmt::IQ2_XS>(512) + 4 == row_bytes<Fmt::IQ2_XS>(512));
static_assert(off_d<Fmt::IQ2_XXS>(2048) + 16 == row_bytes<Fmt::IQ2_XXS>(2048));

inline float half_to_float(uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023; float s = h & 0x8000 ? -1.f : 1.f;
    if (e == 0) return s * std::ldexp(float(m), -24);
    return s * std::ldexp(float(m + 1024), e - 25);
}
inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// Plain scalar decode straight from the GGUF bytes. Independent of the repacked layout on purpose.
// w[256] gets signed integer weights, s[16] the scale of each run of 16 weights.
inline uint16_t iq1m_scale(const uint8_t* b) { return uint16_t(b[49] >> 4 | (b[51] & 0xF0) | (b[53] & 0xF0) << 4 | (b[55] & 0xF0) << 8); }  // the fp16 d, spread over 4 half-words
inline uint32_t iq1m_word(const uint8_t* b, int j) { return uint32_t(rd16(b + 32 + 2 * j)) | uint32_t(rd16(b + 48 + j / 2 * 2) >> (6 * (j & 1)) & 63) << 16; }
// A grid entry as two words of bytes: eight times the weights -1, 0, 1.
inline uint64_t iq1_entry(uint32_t i) { const uint32_t e = q4iq::h_iq1s_grid_gpu[i]; uint64_t v = 0; for (int k = 0; k < 8; k++) v |= uint64_t(uint8_t(int8_t(8 * (int(e >> (8 * (k & 3) + (k < 4 ? 0 : 4)) & 15) - 1)))) << (8 * k); return v; }
// PTQ1_S: how much a code (row) stretches a group of 4 with 0 to 4 nonzero weights (column). From llama.cpp's PTQ1_S patch by the format's author.
constexpr float kPtqGain[4][5] = {{0.5212848f, 0.5212848f, 0.66149724f, 0.7236136f, 0.7606424f}, {0.89164203f, 0.89164203f, 0.92337936f, 0.9374395f, 0.94582105f},
                                  {1.310256f, 1.310256f, 1.2193841f, 1.1791264f, 1.155128f}, {1.8389428f, 1.8389428f, 1.5932221f, 1.4843639f, 1.4194714f}};
constexpr float kPtqUnit = 127.0f / 1.8389428f;  // a table byte per d
// The 32 digits + 1 and codes of one 128-weight block of the file. Returns d.
inline uint16_t ptq_digits(const uint8_t* p, uint8_t* v, uint8_t* code) {
    static constexpr int pw[5] = {1, 3, 9, 27, 81}, run[3][2] = {{16, 5}, {8, 5}, {2, 4}}; int at = 0, first = 0;
    for (auto& r : run) { for (int d = 0; d < r[1]; d++) for (int b = 0; b < r[0]; b++) v[at++] = uint8_t(((p[first + b] * pw[d]) & 255) * 3 >> 8); first += r[0]; }
    for (int g = 0; g < 32; g++) code[g] = p[28 + g / 4] >> (2 * (g & 3)) & 3; return rd16(p + 26);
}
inline int ptq_index(const uint8_t* v, int code) { return code * 81 + v[0] + 3 * v[1] + 9 * v[2] + 27 * v[3]; }
inline int ptq_nonzero(const uint8_t* v) { return (v[0] != 1) + (v[1] != 1) + (v[2] != 1) + (v[3] != 1); }
template <Fmt F> void decode_block(const uint8_t* b, int8_t* w, float* s) {
    static_assert(F != Fmt::PTQ1_S, "its scales do not fit here: use ptq_row");
    if constexpr (F == Fmt::IQ1_M) { const float d = half_to_float(iq1m_scale(b)) * 0.125f;
        for (int j = 0; j < 8; j++) { const uint32_t a = iq1m_word(b, j); for (int l = 0; l < 4; l++) { const uint32_t h = a >> (4 * l); const uint64_t e = iq1_entry(b[4 * j + l] | (h & 7) << 8); for (int i = 0; i < 8; i++) w[32 * j + 8 * l + i] = int8_t(int8_t(e >> (8 * i)) + (h & 8 ? -1 : 1)); }
            s[2 * j] = d * float(2 * (a >> 16 & 7) + 1); s[2 * j + 1] = d * float(2 * (a >> 19 & 7) + 1); } return; }
    float d = half_to_float(rd16(b)); const uint8_t* p = b + 2;
    for (int g = 0; g < 8; g++) {
        uint8_t mag[32], sg[4]; float s0, s1;
        auto put8 = [&](int l, uint64_t v) { std::memcpy(mag + 8 * l, &v, 8); };
        auto put4 = [&](int k, uint32_t v) { std::memcpy(mag + 4 * k, &v, 4); };
        if constexpr (F == Fmt::IQ2_XXS) {
            uint32_t a = rd32(p + 8 * g + 4);
            for (int l = 0; l < 4; l++) { put8(l, q4iq::h_iq2xxs_grid[p[8 * g + l]]); sg[l] = q4iq::h_ksigns_iq2xs[(a >> (7 * l)) & 127]; }
            s0 = s1 = d * (0.5f + float(a >> 28)) * 0.25f;
        } else if constexpr (F == Fmt::IQ2_XS) {
            for (int l = 0; l < 4; l++) { uint16_t q = rd16(p + 8 * g + 2 * l); put8(l, q4iq::h_iq2xs_grid[q & 511]); sg[l] = q4iq::h_ksigns_iq2xs[q >> 9]; }
            uint8_t c = p[64 + g]; s0 = d * (0.5f + (c & 15)) * 0.25f; s1 = d * (0.5f + (c >> 4)) * 0.25f;
        } else if constexpr (F == Fmt::IQ2_S) {
            uint8_t h = p[64 + g];
            for (int l = 0; l < 4; l++) { put8(l, q4iq::h_iq2s_grid[rd32(p + (g * 4)) >> (8 * l) & 255 | ((h >> (2 * l)) & 3) << 8]); sg[l] = p[32 + 4 * g + l]; }
            uint8_t c = p[72 + g]; s0 = d * (0.5f + (c & 15)) * 0.25f; s1 = d * (0.5f + (c >> 4)) * 0.25f;
        } else if constexpr (F == Fmt::IQ3_XXS) {
            uint32_t a = rd32(p + 64 + 4 * g);
            for (int k = 0; k < 8; k++) put4(k, q4iq::h_iq3xxs_grid[p[8 * g + k]]);
            for (int l = 0; l < 4; l++) sg[l] = q4iq::h_ksigns_iq2xs[(a >> (7 * l)) & 127];
            s0 = s1 = d * (0.5f + float(a >> 28)) * 0.5f;
        } else {
            uint8_t h = p[64 + g];
            for (int k = 0; k < 8; k++) put4(k, q4iq::h_iq3s_grid[p[8 * g + k] | ((h >> k) & 1) << 8]);
            for (int l = 0; l < 4; l++) sg[l] = p[72 + 4 * g + l];
            s0 = s1 = d * float(1 + 2 * ((p[104 + g / 2] >> (4 * (g & 1))) & 15));
        }
        for (int i = 0; i < 32; i++) w[32 * g + i] = int8_t((sg[i / 8] >> (i & 7)) & 1 ? -int(mag[i]) : int(mag[i]));
        s[2 * g] = s0; s[2 * g + 1] = s1;
    }
}

// A PTQ1_S row as floats, exactly.
inline void ptq_row(const uint8_t* p, int K, float* out) {
    for (int b = 0; b < K / 128; b++, p += 36) { uint8_t v[128], c[32]; const float d = half_to_float(ptq_digits(p, v, c)); for (int i = 0; i < 128; i++) out[b * 128 + i] = d * kPtqGain[c[i / 4]][ptq_nonzero(v + i / 4 * 4)] * float(int(v[i]) - 1); }
}

template <Fmt F> void repack_row(const uint8_t* src, uint8_t* dst, int K) {
    const int I = K / 512, S = K / 32, W = Tr<F>::idx_words;
    std::memset(dst, 0, row_bytes<F>(K));
    auto* pl = reinterpret_cast<uint32_t*>(dst); uint8_t *hi = dst + off_hi<F>(K), *sc = dst + off_sc<F>(K);
    if constexpr (F == Fmt::PTQ1_S) { for (int b = 0; b < K / 128; b++) { uint8_t v[128], c[32]; const uint16_t d = ptq_digits(src + b * 36, v, c); std::memcpy(dst + off_d<F>(K) + 2 * b, &d, 2);
            for (int g = 0; g < 32; g++) { const int sb = b * 4 + g / 8, k = g % 8, ix = ptq_index(v + g * 4, c[g]); pl[(sb % I * 2 + k / 4) * 16 + sb / I] |= uint32_t(ix & 255) << (8 * (k & 3)); hi[sb] |= uint8_t(ix >> 8 << k); } } return; }
    if constexpr (F == Fmt::IQ1_M) { for (int b = 0; b < K / 256; b++) { const uint16_t d = iq1m_scale(src + b * 56); std::memcpy(dst + off_d<F>(K) + 2 * b, &d, 2); }
        for (int sb = 0; sb < S; sb++) { const uint8_t* p = src + sb / 8 * 56; const int lane = sb / I, i = sb % I; pl[i * 32 + lane] = rd32(p + 4 * (sb & 7)); pl[i * 32 + 16 + lane] = iq1m_word(p, sb & 7); } return; }
    for (int b = 0; b < K / 256; b++) std::memcpy(dst + off_d<F>(K) + 2 * b, src + b * Tr<F>::block, 2);
    auto spread = [](uint32_t a) {  // 4 x 7 sign bits + 4 scale bits -> one of each per byte
        uint32_t r = 0; for (int l = 0; l < 4; l++) r |= (((a >> (7 * l)) & 127) | ((a >> (28 + l)) & 1) << 7) << (8 * l); return r; };
    for (int sb = 0; sb < S; sb++) {
        const uint8_t* p = src + (sb / 8) * Tr<F>::block + 2; int g = sb & 7, lane = sb / I, i = sb % I;
        uint32_t w[3] = {0, 0, 0};
        if constexpr (F == Fmt::IQ2_XXS) { w[0] = rd32(p + 8 * g); w[1] = spread(rd32(p + 8 * g + 4)); }
        else if constexpr (F == Fmt::IQ2_XS) {
            for (int l = 0; l < 4; l++) { uint32_t q = rd16(p + 8 * g + 2 * l); w[0] |= (q & 255) << (8 * l); w[1] |= ((q >> 9) | ((q >> 8) & 1) << 7) << (8 * l); }
            sc[sb] = p[64 + g];
        } else if constexpr (F == Fmt::IQ2_S) { w[0] = rd32(p + 4 * g); w[1] = rd32(p + 32 + 4 * g); hi[sb] = p[64 + g]; sc[sb] = p[72 + g]; }
        else if constexpr (F == Fmt::IQ3_XXS) { w[0] = rd32(p + 8 * g); w[1] = rd32(p + 8 * g + 4); w[2] = spread(rd32(p + 64 + 4 * g)); }
        else { w[0] = rd32(p + 8 * g); w[1] = rd32(p + 8 * g + 4); w[2] = rd32(p + 72 + 4 * g); hi[sb] = p[64 + g];
               sc[sb / 2] |= ((p[104 + g / 2] >> (4 * (g & 1))) & 15) << (4 * (sb & 1)); }
        for (int k = 0; k <= W; k++) pl[(i * (W + 1) + k) * 16 + lane] = w[k];
    }
}

// Codebook as the GPU sees it: u32 per 4 weights (IQ3) or two u32 per 8 weights (IQ2).
template <Fmt F> std::vector<uint32_t> grid_table() {
    const int n = Tr<F>::grid * (Tr<F>::wide ? 2 : 1); std::vector<uint32_t> t(n);
    if constexpr (F == Fmt::IQ1_M) { for (int i = 0; i < Tr<F>::grid; i++) { const uint64_t v = iq1_entry(uint32_t(i)); t[2 * i] = uint32_t(v); t[2 * i + 1] = uint32_t(v >> 32); } return t; }
    if constexpr (F == Fmt::PTQ1_S) { for (int i = 0; i < n; i++) { uint8_t v[4]; for (int k = 0, r = i % 81; k < 4; k++, r /= 3) v[k] = uint8_t(r % 3); const int g = int(std::lround(kPtqGain[i / 81][ptq_nonzero(v)] * kPtqUnit)); for (int k = 0; k < 4; k++) t[i] |= uint32_t(uint8_t(int8_t(g * (int(v[k]) - 1)))) << (8 * k); } return t; }
    const void* s = F == Fmt::IQ2_XXS ? (const void*)q4iq::h_iq2xxs_grid : F == Fmt::IQ2_XS ? (const void*)q4iq::h_iq2xs_grid
                  : F == Fmt::IQ2_S ? (const void*)q4iq::h_iq2s_grid : F == Fmt::IQ3_XXS ? (const void*)q4iq::h_iq3xxs_grid : (const void*)q4iq::h_iq3s_grid;
    std::memcpy(t.data(), s, n * 4); return t;
}

// Codebook with the sign already applied: entry [index << 4 | sign nibble]. IQ3 only.
template <Fmt F> std::vector<uint32_t> signed_table() {
    auto g = grid_table<F>(); std::vector<uint32_t> t(g.size() * 16);
    for (size_t i = 0; i < t.size(); i++) { uint32_t v = 0; for (int b = 0; b < 4; b++) { int m = (g[i >> 4] >> (8 * b)) & 255; if ((i >> b) & 1) m = -m; v |= uint32_t(m & 255) << (8 * b); } t[i] = v; }
    return t;
}
} // namespace b4a
