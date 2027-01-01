// Matrix products on the CPU, for the formats that mixture-of-experts files use. AVX2, and VNNI where the CPU has it (Intel from the 12th generation on).
// Several rows lie together, so that one load serves 4 or 8 of them; a packed matrix is exactly as large as in the file.
// Adapted from ik_llama.cpp, Copyright (C) 2024-2025 Iwan Kawrakow, MIT licence: see third_party/NOTICE.txt.
#pragma once
#include "iq_formats.hpp"
#include "dense_formats.hpp"
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace b4a::cpu {
// One input as int8: a scale for every 32 columns, and that scale times the sum of their values. Some formats need the same scale for 256: scale_span().
struct Act { const int8_t* q; const float *d, *s; };
// The same in the order of the card's narrow experts (ActK in kernels_dense.hpp). s: two sums of 16 values each, as 16-bit numbers.
struct Lanes { const uint8_t* q; const float* d; const uint32_t* s; };
inline int rows_together(uint32_t type) { return type == 18 || type == 21 || type == 22 || type == 20 ? 4 : 8; }
inline int scale_span(uint32_t type) { return type == 20 || type == 42 || type == 2 || type == 8 || (type >= 12 && type <= 14) ? 32 : 256; }
inline size_t row_size(uint32_t type, int K) { switch (type) { case 10: return size_t(K) / 256 * 84; case 16: return size_t(K) / 256 * 66; case 18: return size_t(K) / 256 * 98; case 20: return size_t(K) / 32 * 18; case 21: return size_t(K) / 256 * 110; case 22: return size_t(K) / 256 * 82; case 23: return size_t(K) / 256 * 136; case 42: return size_t(K) / 64 * 18; case 39: return size_t(K) / 32 * 17; case 2: return size_t(K) / 32 * 18; case 8: return size_t(K) / 32 * 34; case 12: return size_t(K) / 256 * 144; case 13: return size_t(K) / 256 * 176; case 14: return size_t(K) / 256 * 210; } return 0; }
// Bytes of a packed row. As in the file, but for Q4_K and Q5_K, whose scales are kept unpacked (3% more).
inline size_t packed_row(uint32_t type, int K) { return type == 12 ? size_t(K) / 256 * 148 : type == 13 ? size_t(K) / 256 * 180 : row_size(type, K); }

// Q4_0, Q8_0 and the K formats: the codes of `width` columns of one row, and its scales.
inline void pack_plain(uint32_t type, const uint8_t* x, uint8_t* y, int k) {
    uint8_t c[256]; auto put = [&](uint8_t* to, int i) { std::memcpy(to + 4 * k, c + 4 * i, 4); }; auto pair = [&](uint8_t* to, int i) { for (int j = 0; j < 4; j++) to[4 * k + j] = uint8_t((c[4 * i + j] & 15) | ((c[4 * i + 4 + j] & 15) << 4)); };
    if (type == 8) { std::memcpy(y + 2 * k, x, 2); std::memcpy(c, x + 2, 32); for (int i = 0; i < 8; i++) put(y + 16 + 32 * i, i); return; }
    if (type == 2) { std::memcpy(y + 2 * k, x, 2); for (int i = 0; i < 16; i++) { c[i] = x[2 + i] & 15; c[16 + i] = x[2 + i] >> 4; } for (int i = 0; i < 4; i++) pair(y + 16 + 32 * i, 2 * i); return; }
    if (type == 14) { std::memcpy(y + 2 * k, x + 208, 2); for (int g = 0; g < 16; g++) y[16 + 8 * g + k] = x[192 + g];
        for (int b = 0; b < 2; b++) for (int j = 0; j < 32; j++) { const uint8_t *l = x + 64 * b + j, h = x[128 + 32 * b + j]; uint8_t* o = c + 128 * b + j; o[0] = uint8_t((l[0] & 15) | ((h & 3) << 4)); o[32] = uint8_t((l[32] & 15) | (((h >> 2) & 3) << 4)); o[64] = uint8_t((l[0] >> 4) | (((h >> 4) & 3) << 4)); o[96] = uint8_t((l[32] >> 4) | ((h >> 6) << 4)); }
        for (int g = 0; g < 16; g++) { uint8_t* u = y + 144 + 96 * g; pair(u, 4 * g); pair(u + 32, 4 * g + 2); for (int j = 0; j < 4; j++) { uint8_t h = 0; for (int i = 0; i < 4; i++) h |= uint8_t((c[16 * g + 4 * i + j] >> 4) << 2 * i); u[64 + 4 * k + j] = h; } } return; }
    const bool five = type == 13; std::memcpy(y + 2 * k, x, 2); std::memcpy(y + 16 + 2 * k, x + 2, 2); const uint8_t *s = x + 4, *h = x + 16, *q = x + (five ? 48 : 16);
    for (int g = 0; g < 8; g++) { y[32 + 8 * g + k] = g < 4 ? s[g] & 63 : uint8_t((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4)); y[96 + 8 * g + k] = g < 4 ? s[g + 4] & 63 : uint8_t((s[g + 4] >> 4) | ((s[g] >> 6) << 4)); }
    for (int g = 0; g < 8; g++) for (int j = 0; j < 32; j++) c[32 * g + j] = uint8_t(((q[32 * (g / 2) + j] >> 4 * (g & 1)) & 15) | (five ? ((h[j] >> g) & 1) << 4 : 0));
    for (int g = 0; g < 8; g++) for (int j = 0; j < 4; j++) pair(y + 160 + 128 * g + 32 * j, 8 * g + 2 * j);
    if (five) for (int i = 0; i < 64; i++) for (int j = 0; j < 4; j++) if (c[4 * i + j] & 16) y[1184 + 4 * i + (4 * k + j) / 8] |= uint8_t(1 << ((4 * k + j) % 8));
}
// N rows from the file's layout into ours, packed_row(type, K) bytes a row. False: not a format of ours.
inline bool pack(uint32_t type, const uint8_t* src, uint8_t* dst, int N, int K) {
    const size_t rb = row_size(type, K); const int G = rows_together(type); if (!rb || N % G || type == 10 || type == 16) return false;  // Q2_K and IQ2_XXS: only in experts, gate_rows and down_rows
    if (type <= 14) { const int B = type == 2 || type == 8 ? K / 32 : K / 256; const size_t one = rb / B, mine = packed_row(type, K) / B * G; std::memset(dst, 0, packed_row(type, K) * N); for (int r = 0; r < N; r++) for (int b = 0; b < B; b++) pack_plain(type, src + size_t(r) * rb + size_t(b) * one, dst + size_t(r / G) * mine * B + size_t(b) * mine, r % G); return true; }
    for (int r = 0; r < N; r += G) for (int b = 0, B = type == 20 ? K / 32 : type == 42 ? K / 64 : K / 256; b < B; b++) { const size_t one = rb / B; uint8_t* y = dst + size_t(r) * rb + size_t(b) * one * G; std::memset(y, 0, one * G);
        for (int k = 0; k < G; k++) { const uint8_t* x = src + size_t(r + k) * rb + size_t(b) * one; std::memcpy(y + 2 * k, x, 2);
            if (type == 18) for (int g = 0; g < 8; g++) { std::memcpy(y + 136 + g * 32 + k * 8, x + 2 + g * 8, 8); uint32_t a, o = 0; std::memcpy(&a, x + 66 + g * 4, 4);
                for (int i = 0; i < 4; i++) { const uint8_t m = q4iq::h_ksigns_iq2xs[(a >> (7 * i)) & 127]; uint32_t z = 0; for (int j = 0, was = 0; j < 7; j++) { was ^= (m >> j) & 1; z |= uint32_t(was) << j; } o |= ((z << 1) | ((a >> (28 + i)) & 1)) << (8 * i); }  // the kernel gets the eight signs m back as (z << 1) ^ z
                std::memcpy(y + 8 + g * 16 + k * 4, &o, 4); }
            else if (type == 21) { const uint8_t *q = x + 2, *h = x + 66, *s = x + 74, *c = x + 106; for (int g = 0; g < 4; g++) { const int j = 8 * g + k; y[424 + j % 16] |= uint8_t((c[g] & 15) << 4 * (j / 16)); y[424 + (j + 4) % 16] |= uint8_t((c[g] >> 4) << 4 * ((j + 4) / 16)); }
                for (int g = 0; g < 8; g++) { y[264 + 4 * g + k] = h[g]; for (int i = 0; i < 4; i++) { y[8 + 32 * g + k + 8 * i] = q[8 * g + i]; y[8 + 32 * g + k + 8 * i + 4] = q[8 * g + i + 4]; uint8_t z = 0; for (int j = 0; j < 4; j++) z |= uint8_t((((s[4 * g + j] >> i) & 1) << 2 * j) | (((s[4 * g + j] >> (4 + i)) & 1) << (2 * j + 1))); y[296 + 16 * g + 4 * k + i] = z; } } }
            else if (type == 22) for (int g = 0; g < 8; g++) { std::memcpy(y + 8 + 16 * g + 4 * k, x + 2 + 4 * g, 4); std::memcpy(y + 168 + 16 * g + 4 * k, x + 34 + 4 * g, 4); y[136 + 4 * g + k] = x[66 + g]; y[296 + 4 * g + k] = x[74 + g]; }
            else if (type == 23) { uint16_t h; std::memcpy(&h, x + 2, 2); for (int g = 0; g < 8; g++) { const int j = 8 * g + k; y[32 + j % 32] |= uint8_t(((x[4 + g / 2] >> 4 * (g % 2)) & 15) << 4 * (j / 32)); y[16 + j % 16] |= uint8_t(((h >> 2 * g) & 3) << 2 * (j / 16)); const uint8_t* q = x + 8 + 16 * g;
                for (int i = 0; i < 4; i++) { uint8_t* o = y + 64 + 128 * g + 4 * k + i; o[0] = uint8_t((q[i] & 15) | ((q[i + 4] & 15) << 4)); o[32] = uint8_t((q[i + 8] & 15) | ((q[i + 12] & 15) << 4)); o[64] = uint8_t((q[i] >> 4) | (q[i + 4] & 240)); o[96] = uint8_t((q[i + 8] >> 4) | (q[i + 12] & 240)); } } }
            else if (type == 20) for (int i = 0; i < 4; i++) { const uint8_t* q = x + 2 + i; uint8_t* o = y + 8 + 4 * k + i; o[0] = uint8_t((q[0] & 15) | ((q[8] & 15) << 4)); o[16] = uint8_t((q[0] >> 4) | (q[8] & 240)); o[32] = uint8_t((q[4] & 15) | ((q[12] & 15) << 4)); o[48] = uint8_t((q[4] >> 4) | (q[12] & 240)); }
            else for (int p = 0; p < 2; p++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { const uint8_t* q = x + 2 + 8 * p; y[16 + 64 * p + 4 * k + i] |= uint8_t(((q[j] >> 2 * i) & 3) << 2 * j); y[48 + 64 * p + 4 * k + i] |= uint8_t(((q[4 + j] >> 2 * i) & 3) << 2 * j); } } }
    return true;
}

#define B4A_CPU_FN static inline
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
#define B4A_VNNI 1
namespace vnni {
#include "cpu_kernels.inl"
}
#undef B4A_VNNI
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#define B4A_VNNI 0
namespace avx2 {
#include "cpu_kernels.inl"
}
#undef B4A_VNNI
#pragma clang attribute pop
#undef B4A_CPU_FN

enum class Isa { None, Avx2, Vnni };
// Windows 10 under Hyper-V hides the flag for VNNI on CPUs that have it. So the instruction is simply tried: a CPU without it raises a fault.
__attribute__((target("avx2,avxvnni"), noinline)) inline int try_vnni() { volatile int k = 3; const __m256i v = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(2), _mm256_set1_epi8(char(k))); return _mm256_extract_epi32(v, 5); }
__attribute__((noinline)) inline bool has_vnni() {
#ifdef _MSC_VER
    __try { return try_vnni() == 24; } __except (1) { return false; }
#else
    return false;
#endif
}
inline Isa isa() {
    static const Isa v = [] { int a[4]; __cpuidex(a, 0, 0); if (a[0] < 7) return Isa::None; __cpuidex(a, 1, 0); if ((a[2] & 0x38001000) != 0x38001000) return Isa::None;  // FMA, OSXSAVE, AVX, F16C
        if ((_xgetbv(0) & 6) != 6) return Isa::None; __cpuidex(a, 7, 0); if (!(a[1] & 32)) return Isa::None; if (a[0] >= 1) { __cpuidex(a, 7, 1); if (a[0] & 16) return Isa::Vnni; } __cpuidex(a, 1, 0); return a[2] < 0 && has_vnni() ? Isa::Vnni : Isa::Avx2; }();  // a[2] < 0: a hypervisor runs
    return v;
}
// y[t][r] = rows r0 .. r1 - 1 of the packed matrix by input t, for T inputs. r0 and r1: multiples of rows_together().
inline bool mul(uint32_t type, const uint8_t* w, int K, int r0, int r1, const Act* x, int T, float* const* y, Isa on = isa()) { const size_t rb = packed_row(type, K); return on == Isa::Vnni ? vnni::mul(type, w, rb, K, r0, r1, x, T, y) : on == Isa::Avx2 && avx2::mul(type, w, rb, K, r0, r1, x, T, y); }
// Rows r0 .. r1 - 1 (multiples of 16) of an expert's matrices, as they lie in RAM for the card (card: bytes of 16 rows) or as in the file (card = 0). Any scale for 128 columns of x will do.
inline bool gate_rows(uint32_t type, const uint8_t* w, size_t card, int K, int r0, int r1, const Act* x, int T, float* const* y, Isa on = isa()) { const size_t rb = row_size(type, K); return on == Isa::Vnni ? vnni::gate_rows_n(type, w, card, rb, K, r0, r1, x, T, y) : on == Isa::Avx2 && avx2::gate_rows_n(type, w, card, rb, K, r0, r1, x, T, y); }
inline bool down_rows(uint32_t type, const uint8_t* w, size_t card, int K, int r0, int r1, const Act& x, float* y, Isa on = isa()) { const size_t rb = row_size(type, K); return on == Isa::Vnni ? vnni::down_rows(type, w, card, rb, K, r0, r1, x, y) : on == Isa::Avx2 && avx2::down_rows(type, w, card, rb, K, r0, r1, x, y); }
// Rows r0 .. r1 - 1 (multiples of 8) of an expert's matrix of K = 2048 or 512 columns, packed by pack_matrix (dense_formats.hpp).
template <int K> bool lane_rows(uint32_t type, const uint8_t* w, int r0, int r1, const Lanes* x, int T, float* const* y, Isa on = isa()) { return on == Isa::Vnni ? vnni::lane_rows_n<K>(type, w, r0, r1, x, T, y) : on == Isa::Avx2 && avx2::lane_rows_n<K>(type, w, r0, r1, x, T, y); }
inline void to_int8(const float* x, int K, int span, int8_t* q, float* d, float* s) { avx2::to_int8(x, K, span, q, d, s); }
inline void silu_mul(const float* g, const float* u, float* o, int n) { avx2::silu_mul(g, u, o, n); }
inline void capped_square(const float* u, float* o, int n) { avx2::capped_square(u, o, n); }
inline void add_scaled(const float* x, float a, float* y, int n) { avx2::add_scaled(x, a, y, n); }
} // namespace b4a::cpu
