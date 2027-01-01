// The kernels of cpu_kernels.hpp. Included twice: once for AVX2 with VNNI (B4A_VNNI = 1), once for AVX2 alone.
// Adapted from ik_llama.cpp (iqk_gemm_iquants.cpp, iqk_gemm_kquants.cpp, iqk_gemm_legacy_quants.cpp),
// Copyright (C) 2024-2025 Iwan Kawrakow, MIT licence: see third_party/NOTICE.txt.

// sum += u * s, in groups of four bytes. u: 0 .. 127 (or |weights|), s: signed.
B4A_CPU_FN __m256i dot4(__m256i sum, __m256i u, __m256i s) {
#if B4A_VNNI
    return _mm256_dpbusd_avx_epi32(sum, u, s);
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(u, s)));
#endif
}
B4A_CPU_FN __m256i twice(__m128i x) { return _mm256_broadcastsi128_si256(x); }
B4A_CPU_FN __m256 half4(const uint8_t* p) { const __m128 d = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))); return _mm256_set_m128(d, d); }
B4A_CPU_FN __m256 half8(const uint8_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
// Four rows of eight sums, each row in one register: the total of each row, twice over (rows 0 1 2 3 in both halves, to be added up at the end).
B4A_CPU_FN __m256i rows4(const __m256i* s) {
    const __m256i a = _mm256_add_epi32(_mm256_unpacklo_epi32(s[0], s[1]), _mm256_unpackhi_epi32(s[0], s[1])), b = _mm256_add_epi32(_mm256_unpacklo_epi32(s[2], s[3]), _mm256_unpackhi_epi32(s[2], s[3]));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
}
B4A_CPU_FN void put4(float* y, __m256 a) { _mm_storeu_ps(y, _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1))); }
// Signs (+1 or -1 for each byte) of rows 0-3 from 16 bytes of sign bits, 4 bytes a row.
B4A_CPU_FN void sign_bits(__m128i bits, __m256i* s) {
    const __m256i one_bit = _mm256_set1_epi64x(int64_t(0x8040201008040201ull)), b = twice(bits); __m256i pick = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    for (int r = 0; r < 4; r++) { s[r] = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, pick), one_bit), one_bit), _mm256_set1_epi8(1)); pick = _mm256_add_epi8(pick, _mm256_set1_epi8(4)); }
}

// 4 rows by T inputs. Packed block of 4 x 256 weights: fp16 scale[4], sign and scale bits [8][4 rows][4], grid indices [8][4 rows][8].
template <int T> B4A_CPU_FN void iq3_xxs(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < K / 256; b++, w += 392) { const __m256 d = _mm256_mul_ps(half4(w), _mm256_set1_ps(0.25f)); __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) { const uint8_t* q = w + 136 + g * 32; __m256i v[4], s[4]; for (int r = 0; r < 4; r++, q += 8) v[r] = _mm256_set_epi32(int(q4iq::h_iq3xxs_grid[q[7]]), int(q4iq::h_iq3xxs_grid[q[6]]), int(q4iq::h_iq3xxs_grid[q[5]]), int(q4iq::h_iq3xxs_grid[q[4]]), int(q4iq::h_iq3xxs_grid[q[3]]), int(q4iq::h_iq3xxs_grid[q[2]]), int(q4iq::h_iq3xxs_grid[q[1]]), int(q4iq::h_iq3xxs_grid[q[0]]));
            const __m128i sas = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + g * 16)); __m128i m = _mm_maddubs_epi16(_mm_and_si128(sas, _mm_set1_epi8(1)), _mm_set1_epi32(0x10080402)); m = _mm_add_epi32(_mm_madd_epi16(_mm_set1_epi16(1), m), _mm_set1_epi32(1)); const __m256i mul = twice(m);
            __m128i bits = _mm_and_si128(sas, _mm_set1_epi8(-2)); bits = _mm_xor_si128(bits, _mm_srli_epi16(bits, 1)); sign_bits(bits, s);
            for (int t = 0; t < T; t++) { const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 256 + g * 32)); __m256i o[4]; for (int r = 0; r < 4; r++) o[r] = dot4(_mm256_setzero_si256(), v[r], _mm256_sign_epi8(xv, s[r])); sum[t] = _mm256_add_epi32(sum[t], _mm256_mullo_epi32(mul, rows4(o))); } }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8])), _mm256_cvtepi32_ps(sum[t]), acc[t]); }
    for (int t = 0; t < T; t++) put4(y[t], acc[t]);
}
// Packed: fp16 scale[4], low index bits [8][32], high [8][4 rows], signs [8][16], scales [16]. The four weights of one index lie together, so the sums need no reordering.
template <int T> B4A_CPU_FN void iq3_s(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i one = _mm256_set1_epi8(1);
    for (int b = 0; b < K / 256; b++, w += 440) { const __m256 d = half4(w); const uint8_t *q = w + 8, *h = w + 264, *sg = w + 296; const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 424)); alignas(32) uint32_t mul[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(mul), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(sb, 4), sb), _mm256_set1_epi8(15)), 1), one)); __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++, q += 32, h += 4) { uint32_t hw; std::memcpy(&hw, h, 4); __m128i hi = _mm_sllv_epi64(_mm_cvtepu8_epi16(_mm_set1_epi32(int(hw))), _mm_set_epi64x(4, 8)); __m256i v[4], s[4];
            for (int i = 0; i < 4; i++) { alignas(16) uint16_t k[8]; _mm_store_si128(reinterpret_cast<__m128i*>(k), _mm_or_si128(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8 * i))), _mm_and_si128(hi, _mm_set1_epi16(256)))); hi = _mm_srli_epi16(hi, 1);
                v[i] = _mm256_set_epi32(int(q4iq::h_iq3s_grid[k[7]]), int(q4iq::h_iq3s_grid[k[6]]), int(q4iq::h_iq3s_grid[k[5]]), int(q4iq::h_iq3s_grid[k[4]]), int(q4iq::h_iq3s_grid[k[3]]), int(q4iq::h_iq3s_grid[k[2]]), int(q4iq::h_iq3s_grid[k[1]]), int(q4iq::h_iq3s_grid[k[0]])); }
            const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sg + g * 16)); __m256i m = _mm256_set_m128i(_mm_srli_epi16(bits, 4), bits); for (int i = 0; i < 4; i++) { s[i] = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(m, one), one), one); m = _mm256_srli_epi16(m, 1); }
            const __m256i mg = _mm256_cvtepi8_epi32(_mm_set1_epi32(int(mul[g])));
            for (int t = 0; t < T; t++) { const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 256 + g * 32)); __m256i o = dot4(_mm256_setzero_si256(), v[0], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0x00), s[0])); o = dot4(o, v[1], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0x55), s[1])); o = dot4(o, v[2], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0xaa), s[2])); o = dot4(o, v[3], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0xff), s[3])); sum[t] = _mm256_add_epi32(sum[t], _mm256_mullo_epi32(o, mg)); } }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8])), _mm256_cvtepi32_ps(sum[t]), acc[t]); }
    for (int t = 0; t < T; t++) put4(y[t], acc[t]);
}
// Packed: fp16 scale[4], low index bits [8][4 rows][4], high [8][4 rows], signs [8][4 rows][4], scales [8][4 rows]. A scale for every 16 weights.
template <int T> B4A_CPU_FN void iq2_s(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); __m256i pick[4]; for (int r = 0; r < 4; r++) pick[r] = _mm256_set_m128i(_mm_set1_epi16(short(0x0302 + r * 0x0404)), _mm_set1_epi16(short(0x0100 + r * 0x0404)));
    for (int b = 0; b < K / 256; b++, w += 328) { const __m256 d = half4(w); const uint8_t *q = w + 8, *h = w + 136; __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++, h += 4) { __m256i v[4], s[4], m[4]; for (int r = 0; r < 4; r++, q += 4) { const unsigned u = h[r]; v[r] = _mm256_set_epi64x(int64_t(q4iq::h_iq2s_grid[q[3] | ((u << 2) & 768)]), int64_t(q4iq::h_iq2s_grid[q[2] | ((u << 4) & 768)]), int64_t(q4iq::h_iq2s_grid[q[1] | ((u << 6) & 768)]), int64_t(q4iq::h_iq2s_grid[q[0] | ((u << 8) & 768)])); }
            sign_bits(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 168 + g * 16)), s); int32_t sc; std::memcpy(&sc, w + 296 + g * 4, 4); __m128i c = _mm_set1_epi32(sc); c = _mm_and_si128(_mm_unpacklo_epi8(c, _mm_srli_epi16(c, 4)), _mm_set1_epi8(15)); c = _mm_or_si128(_mm_slli_epi16(c, 1), _mm_set1_epi8(1));
            const __m256i c16 = _mm256_cvtepi8_epi16(c); for (int r = 0; r < 4; r++) m[r] = _mm256_shuffle_epi8(c16, pick[r]);
            for (int t = 0; t < T; t++) { const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 256 + g * 32)); __m256i o[4]; for (int r = 0; r < 4; r++) o[r] = _mm256_madd_epi16(m[r], _mm256_maddubs_epi16(v[r], _mm256_sign_epi8(xv, s[r]))); sum[t] = _mm256_add_epi32(sum[t], rows4(o)); } }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8] * 0.125f)), _mm256_cvtepi32_ps(sum[t]), acc[t]); }
    for (int t = 0; t < T; t++) put4(y[t], acc[t]);
}
B4A_CPU_FN __m256i nl_values() { return twice(_mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)); }
// 16 columns of the rows in v (4 columns to a register) by the 16 values of xv, which are the same in both halves.
B4A_CPU_FN __m256i dot16(const __m256i* v, const __m256i* a, __m256i xv) {
    __m256i o = dot4(_mm256_setzero_si256(), a[0], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0x00), v[0])); o = dot4(o, a[1], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0x55), v[1])); o = dot4(o, a[2], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0xaa), v[2])); return dot4(o, a[3], _mm256_sign_epi8(_mm256_shuffle_epi32(xv, 0xff), v[3]));
}
// 8 rows. Packed: fp16 scale[8], high scale bits [16], low [32], weights [8][4][8 rows][4].
template <int T> B4A_CPU_FN void iq4_xs(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m4 = _mm256_set1_epi8(15), m30 = _mm256_set1_epi8(0x30), m32 = _mm256_set1_epi8(32), val = nl_values();
    for (int b = 0; b < K / 256; b++, w += 1088) { const __m256 d = half8(w); const __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)); const __m256i lb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)), sh = _mm256_set_m128i(_mm_srli_epi16(hb, 2), hb); alignas(32) int64_t sc[8]; __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        _mm256_store_si256(reinterpret_cast<__m256i*>(sc), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_and_si256(_mm256_slli_epi16(sh, 4), m30)), m32)); _mm256_store_si256(reinterpret_cast<__m256i*>(sc + 4), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_and_si256(sh, m30)), m32));
        for (int g = 0; g < 16; g++) { const __m256i mul = _mm256_cvtepi8_epi32(_mm_set1_epi64x(sc[g / 2])), p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64 + g * 64)), r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96 + g * 64));
            const __m256i v[4] = {_mm256_shuffle_epi8(val, _mm256_and_si256(p, m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(_mm256_srli_epi16(p, 4), m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(r, m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(_mm256_srli_epi16(r, 4), m4))}, a[4] = {_mm256_abs_epi8(v[0]), _mm256_abs_epi8(v[1]), _mm256_abs_epi8(v[2]), _mm256_abs_epi8(v[3])};
            for (int t = 0; t < T; t++) sum[t] = _mm256_add_epi32(sum[t], _mm256_mullo_epi32(mul, dot16(v, a, twice(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[t].q + b * 256 + g * 16)))))); }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8])), _mm256_cvtepi32_ps(sum[t]), acc[t]); }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}
// 4 rows. Packed block of 4 x 32 weights: fp16 scale[4], weights [4 rows][4] four times.
template <int T> B4A_CPU_FN void iq4_nl(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m4 = _mm256_set1_epi8(15), val = nl_values();
    for (int b = 0; b < K / 32; b++, w += 72) { const __m256 d = half4(w); const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 8)), r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 40));
        const __m256i v[4] = {_mm256_shuffle_epi8(val, _mm256_and_si256(p, m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(r, m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(_mm256_srli_epi16(p, 4), m4)), _mm256_shuffle_epi8(val, _mm256_and_si256(_mm256_srli_epi16(r, 4), m4))}, a[4] = {_mm256_abs_epi8(v[0]), _mm256_abs_epi8(v[1]), _mm256_abs_epi8(v[2]), _mm256_abs_epi8(v[3])};
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b])), _mm256_cvtepi32_ps(dot16(v, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 32)))), acc[t]); }
    for (int t = 0; t < T; t++) put4(y[t], acc[t]);
}
// 8 rows. Packed block of 8 x 64 weights: fp16 scale[8], then for each 32 columns two registers of 2-bit codes (-1, 0, 1, 2, stored as 0 .. 3).
template <int T> B4A_CPU_FN void q2_0(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m2 = _mm256_set1_epi8(3);
    for (int b = 0; b < K / 32; b++) { const uint8_t* u = w + b / 2 * 144; const __m256 d = half8(u); const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + 16 + b % 2 * 64)), r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + 48 + b % 2 * 64));
        const __m256i v[8] = {_mm256_and_si256(p, m2), _mm256_and_si256(_mm256_srli_epi16(p, 2), m2), _mm256_and_si256(_mm256_srli_epi16(p, 4), m2), _mm256_and_si256(_mm256_srli_epi16(p, 6), m2), _mm256_and_si256(r, m2), _mm256_and_si256(_mm256_srli_epi16(r, 2), m2), _mm256_and_si256(_mm256_srli_epi16(r, 4), m2), _mm256_and_si256(_mm256_srli_epi16(r, 6), m2)};
        for (int t = 0; t < T; t++) { __m256i o = _mm256_setzero_si256(); for (int j = 0; j < 8; j++) { int32_t c; std::memcpy(&c, x[t].q + b * 32 + j * 4, 4); o = dot4(o, v[j], _mm256_set1_epi32(c)); } acc[t] = _mm256_fmadd_ps(d, _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(x[t].d[b]), _mm256_cvtepi32_ps(o)), _mm256_set1_ps(x[t].s[b])), acc[t]); } }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}

// The formats below have 8 rows together, 4 columns of each row to a register. `lo`: 32 bytes with two registers of 4-bit codes.
B4A_CPU_FN __m256i load32(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
B4A_CPU_FN __m256i four(const Act& x, int c) { int32_t v; std::memcpy(&v, x.q + c, 4); return _mm256_set1_epi32(v); }
// Q8_0: fp16 scale[8], 8 registers.
template <int T> B4A_CPU_FN void q8_0(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; b++, w += 272) { const __m256 d = half8(w); __m256i o[T]; for (int t = 0; t < T; t++) o[t] = _mm256_setzero_si256();
        for (int j = 0; j < 8; j++) { const __m256i v = load32(w + 16 + j * 32), a = _mm256_abs_epi8(v); for (int t = 0; t < T; t++) o[t] = dot4(o[t], a, _mm256_sign_epi8(four(x[t], b * 32 + j * 4), v)); }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b])), _mm256_cvtepi32_ps(o[t]), acc[t]); }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}
// Q4_0: fp16 scale[8], 4 times two registers of codes, 8 more than the weight.
template <int T> B4A_CPU_FN void q4_0(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m4 = _mm256_set1_epi8(15);
    for (int b = 0; b < K / 32; b++, w += 144) { const __m256 d = half8(w); __m256i o[T]; for (int t = 0; t < T; t++) o[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) { const __m256i p = load32(w + 16 + j * 32), v0 = _mm256_and_si256(p, m4), v1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), m4); for (int t = 0; t < T; t++) o[t] = dot4(dot4(o[t], v0, four(x[t], b * 32 + j * 8)), v1, four(x[t], b * 32 + j * 8 + 4)); }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(d, _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(x[t].d[b]), _mm256_cvtepi32_ps(o[t])), _mm256_set1_ps(8 * x[t].s[b])), acc[t]); }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}
// Q4_K and Q5_K, 8 x 256 weights: fp16 scale[8], fp16 offset scale[8], scales [8 groups][8 rows], offsets [8][8], codes [8][4][32]; Q5_K: their fifth bits, [8][8 registers][4 bytes].
template <int T, bool FIVE> B4A_CPU_FN void q45_k(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m4 = _mm256_set1_epi8(15), pick = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0), bit = _mm256_set1_epi64x(int64_t(0x8040201008040201ull));
    for (int b = 0; b < K / 256; b++, w += FIVE ? 1440 : 1184) { const __m256 d = half8(w), dm = half8(w + 16); __m256 sum[T], off[T]; for (int t = 0; t < T; t++) { sum[t] = _mm256_setzero_ps(); off[t] = _mm256_setzero_ps(); }
        for (int g = 0; g < 8; g++) { __m256i o[T]; for (int t = 0; t < T; t++) o[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; j++) { const __m256i p = load32(w + 160 + g * 128 + j * 32); __m256i v[2] = {_mm256_and_si256(p, m4), _mm256_and_si256(_mm256_srli_epi16(p, 4), m4)};
                if constexpr (FIVE) for (int h = 0; h < 2; h++) { int32_t z; std::memcpy(&z, w + 1184 + g * 32 + j * 8 + h * 4, 4); v[h] = _mm256_or_si256(v[h], _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(z), pick), bit), bit), _mm256_set1_epi8(16))); }
                for (int t = 0; t < T; t++) { const int c = b * 256 + g * 32 + j * 8; o[t] = dot4(dot4(o[t], v[0], four(x[t], c)), v[1], four(x[t], c + 4)); } }
            const __m256i ls = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 32 + g * 8))); const __m256 lm = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 96 + g * 8))));
            for (int t = 0; t < T; t++) { sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(ls, o[t])), _mm256_set1_ps(x[t].d[b * 8 + g]), sum[t]); off[t] = _mm256_fmadd_ps(lm, _mm256_set1_ps(x[t].s[b * 8 + g]), off[t]); } }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fnmadd_ps(dm, off[t], _mm256_fmadd_ps(d, sum[t], acc[t])); }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}
// Q6_K, 8 x 256 weights: fp16 scale[8], scales [16 groups][8 rows], then for each 16 columns two times two registers of low bits and one of high bits (2 for each of the 4 registers).
template <int T> B4A_CPU_FN void q6_k(const uint8_t* w, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(0x30), m32 = _mm256_set1_epi8(32);
    for (int b = 0; b < K / 256; b++, w += 1680) { const __m256 d = half8(w); __m256 sum[T]; __m256i two[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_ps();
        for (int g = 0; g < 16; g++) { const uint8_t* u = w + 144 + g * 96; const __m256i p = load32(u), r = load32(u + 32), h = load32(u + 64);
            const __m256i v[4] = {_mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(p, m4), _mm256_and_si256(_mm256_slli_epi16(h, 4), m2)), m32), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p, 4), m4), _mm256_and_si256(_mm256_slli_epi16(h, 2), m2)), m32),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(r, m4), _mm256_and_si256(h, m2)), m32), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r, 4), m4), _mm256_and_si256(_mm256_srli_epi16(h, 2), m2)), m32)}, a[4] = {_mm256_abs_epi8(v[0]), _mm256_abs_epi8(v[1]), _mm256_abs_epi8(v[2]), _mm256_abs_epi8(v[3])};
            const __m256i mul = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 16 + g * 8)));
            for (int t = 0; t < T; t++) { const __m256i o = _mm256_mullo_epi32(mul, dot16(v, a, twice(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[t].q + b * 256 + g * 16))))); if (g % 2) sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(two[t], o)), _mm256_set1_ps(x[t].d[b * 8 + g / 2]), sum[t]); else two[t] = o; } }
        for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(d, sum[t], acc[t]); }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}

// ---- Experts as they lie in RAM for the card: 16 rows together, word by word (mixed_format.hpp: m_pack; kernels_wide.hpp: pack_down), or as in the file. So
// the CPU can compute an expert that is not on the card without another copy of it. CARD: w is a group of 16 rows and r a row in it; else w is row 0 of the
// matrix and rb the bytes of a row. Inputs have a scale for every 32 columns, the same for all 128.
struct Rows { const uint8_t* w; size_t rb; int r; };
template <bool CARD> B4A_CPU_FN __m128i word4(const Rows& m, size_t card, size_t file) {  // one 32-bit word of each of 4 rows. card: where that word of row 0 is
    if constexpr (CARD) return _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.w + card + m.r * 4)); else { int32_t v[4]; for (int i = 0; i < 4; i++) std::memcpy(v + i, m.w + (m.r + i) * m.rb + file, 4); return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v)); }
}
template <bool CARD> B4A_CPU_FN __m256i word8(const Rows& m, size_t card, size_t file) {
    if constexpr (CARD) return load32(m.w + card + m.r * 4); else { alignas(32) int32_t v[8]; for (int i = 0; i < 8; i++) std::memcpy(v + i, m.w + (m.r + i) * m.rb + file, 4); return load32(reinterpret_cast<const uint8_t*>(v)); }
}
template <bool CARD> B4A_CPU_FN uint32_t byte4(const Rows& m, size_t card, size_t file) { uint32_t v = 0; if constexpr (CARD) std::memcpy(&v, m.w + card + m.r, 4); else for (int i = 0; i < 4; i++) v |= uint32_t(m.w[(m.r + i) * m.rb + file]) << (8 * i); return v; }
template <bool CARD> B4A_CPU_FN __m128i scale8(const Rows& m, size_t card, size_t file) { if constexpr (CARD) return _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.w + card + m.r * 2)); else { uint16_t v[8]; for (int i = 0; i < 8; i++) std::memcpy(v + i, m.w + (m.r + i) * m.rb + file, 2); return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v)); } }

// Rows r .. r + 3 of a gate or up matrix in IQ2_XXS (16), IQ3_XXS (18), IQ3_S (21) or IQ2_S (22).
template <int F, bool CARD, int T> B4A_CPU_FN void grid4(Rows m, int K, const Act* x, float* const* y) {
    constexpr int W = F == 22 || F == 16 ? 2 : 3, HEAD = F == 18 || F == 16 ? 32 : F == 21 ? 224 : 288, UNIT = HEAD + 512 * W, BLOCK = F == 16 ? 66 : F == 18 ? 98 : F == 21 ? 110 : 82; const float unit = F == 18 ? 0.25f : F == 22 || F == 16 ? 0.125f : 1.0f;
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); __m256i pick[4]; for (int r = 0; r < 4; r++) pick[r] = _mm256_set_m128i(_mm_set1_epi16(short(0x0302 + r * 0x0404)), _mm_set1_epi16(short(0x0100 + r * 0x0404)));
    for (int b = 0; b < K / 256; b++, m.w += CARD ? UNIT : BLOCK) { uint16_t dh[4]; for (int i = 0; i < 4; i++) std::memcpy(dh + i, CARD ? m.w + (m.r + i) * 2 : m.w + (m.r + i) * m.rb, 2); const __m256 d = _mm256_mul_ps(half4(reinterpret_cast<const uint8_t*>(dh)), _mm256_set1_ps(unit)); __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        for (int j = 0; j < 8; j++) { const size_t at = HEAD + size_t(j) * W * 64; alignas(16) uint32_t i0[4], i1[4]; __m256i v[4], s[4]; __m128i bits; __m256i mul;
            if constexpr (F == 22) { _mm_store_si128(reinterpret_cast<__m128i*>(i0), word4<CARD>(m, at, 2 + 4 * j)); const uint32_t h = byte4<CARD>(m, 160 + j * 16, 66 + j); bits = word4<CARD>(m, at + 64, 34 + 4 * j);
                for (int r = 0; r < 4; r++) { const uint32_t q = i0[r], u = h >> (8 * r) & 255; v[r] = _mm256_set_epi64x(int64_t(q4iq::h_iq2s_grid[q >> 24 | ((u << 2) & 768)]), int64_t(q4iq::h_iq2s_grid[(q >> 16 & 255) | ((u << 4) & 768)]), int64_t(q4iq::h_iq2s_grid[(q >> 8 & 255) | ((u << 6) & 768)]), int64_t(q4iq::h_iq2s_grid[(q & 255) | ((u << 8) & 768)])); }
                __m128i c = _mm_set1_epi32(int(byte4<CARD>(m, 32 + j * 16, 74 + j))); c = _mm_and_si128(_mm_unpacklo_epi8(c, _mm_srli_epi16(c, 4)), _mm_set1_epi8(15)); mul = _mm256_cvtepi8_epi16(_mm_or_si128(_mm_slli_epi16(c, 1), _mm_set1_epi8(1))); }
            else { _mm_store_si128(reinterpret_cast<__m128i*>(i0), word4<CARD>(m, at, 2 + 8 * j)); if constexpr (F != 16) _mm_store_si128(reinterpret_cast<__m128i*>(i1), word4<CARD>(m, at + 64, 6 + 8 * j)); uint32_t h = 0; const uint32_t* g = F == 18 ? q4iq::h_iq3xxs_grid : q4iq::h_iq3s_grid; if constexpr (F == 21) h = byte4<CARD>(m, 96 + j * 16, 66 + j);
                if constexpr (F == 16) for (int r = 0; r < 4; r++) { const uint32_t p = i0[r]; v[r] = _mm256_set_epi64x(int64_t(q4iq::h_iq2xxs_grid[p >> 24]), int64_t(q4iq::h_iq2xxs_grid[p >> 16 & 255]), int64_t(q4iq::h_iq2xxs_grid[p >> 8 & 255]), int64_t(q4iq::h_iq2xxs_grid[p & 255])); }
                else for (int r = 0; r < 4; r++) { const uint32_t p = i0[r], q = i1[r], u = h >> (8 * r); v[r] = _mm256_set_epi32(int(g[q >> 24 | (u << 1 & 256)]), int(g[(q >> 16 & 255) | (u << 2 & 256)]), int(g[(q >> 8 & 255) | (u << 3 & 256)]), int(g[(q & 255) | (u << 4 & 256)]), int(g[p >> 24 | (u << 5 & 256)]), int(g[(p >> 16 & 255) | (u << 6 & 256)]), int(g[(p >> 8 & 255) | (u << 7 & 256)]), int(g[(p & 255) | (u << 8 & 256)])); }
                __m128i k; if constexpr (F == 18 || F == 16) { __m128i z = word4<CARD>(m, at + (F == 16 ? 64 : 128), F == 16 ? 6 + 8 * j : 66 + 4 * j);
                    if constexpr (!CARD) { alignas(16) uint32_t a[4]; _mm_store_si128(reinterpret_cast<__m128i*>(a), z); for (auto& q : a) { uint32_t o = 0; for (int l = 0; l < 4; l++) o |= (((q >> (7 * l)) & 127) | ((q >> (28 + l)) & 1) << 7) << (8 * l); q = o; } z = _mm_load_si128(reinterpret_cast<const __m128i*>(a)); }  // as m_pack spreads them
                    const __m128i seven = _mm_and_si128(z, _mm_set1_epi8(127)), odd = _mm_setr_epi8(0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0), n = _mm_set1_epi8(15), par = _mm_xor_si128(_mm_shuffle_epi8(odd, _mm_and_si128(seven, n)), _mm_shuffle_epi8(odd, _mm_and_si128(_mm_srli_epi16(seven, 4), n)));  // the eighth sign makes their number even
                    bits = _mm_or_si128(seven, _mm_slli_epi16(par, 7)); k = _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(z, 7), _mm_set1_epi8(1)), _mm_set1_epi32(0x10080402)); k = _mm_add_epi32(_mm_madd_epi16(_mm_set1_epi16(1), k), _mm_set1_epi32(1)); }
                else { bits = word4<CARD>(m, at + 128, 74 + 4 * j); const uint32_t c = byte4<CARD>(m, 32 + j / 2 * 16, 106 + j / 2) >> (4 * (j & 1)); k = _mm_add_epi32(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(c & 0x0f0f0f0f))), 1), _mm_set1_epi32(1)); }
                mul = twice(k); }
            sign_bits(bits, s); __m256i c[4]; if constexpr (F == 22) for (int r = 0; r < 4; r++) c[r] = _mm256_shuffle_epi8(mul, pick[r]);
            for (int t = 0; t < T; t++) { const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 256 + j * 32)); __m256i o[4]; for (int r = 0; r < 4; r++) { const __m256i xs = _mm256_sign_epi8(xv, s[r]); if constexpr (F == 22) o[r] = _mm256_madd_epi16(c[r], _mm256_maddubs_epi16(v[r], xs)); else o[r] = dot4(_mm256_setzero_si256(), v[r], xs); }
                sum[t] = _mm256_add_epi32(sum[t], F == 22 ? rows4(o) : _mm256_mullo_epi32(mul, rows4(o))); }
            if (j % 4 == 3) for (int t = 0; t < T; t++) { acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8 + j])), _mm256_cvtepi32_ps(sum[t]), acc[t]); sum[t] = _mm256_setzero_si256(); } } }
    for (int t = 0; t < T; t++) put4(y[t], acc[t]);
}
// 32 columns of 8 rows by one input, codebook IQ4_NL. xe: its values in the order of the codes: for each word, the columns of the low halves of its bytes, then of the high ones.
template <bool CARD> B4A_CPU_FN void levels(const Rows& m, size_t card, size_t step, size_t file, __m256i* v, __m256i* a) { const __m256i m4 = _mm256_set1_epi8(15), val = nl_values(); for (int k = 0; k < 4; k++) { const __m256i p = word8<CARD>(m, card + k * step, file + 4 * k); v[2 * k] = _mm256_shuffle_epi8(val, _mm256_and_si256(p, m4)); v[2 * k + 1] = _mm256_shuffle_epi8(val, _mm256_and_si256(_mm256_srli_epi16(p, 4), m4)); a[2 * k] = _mm256_abs_epi8(v[2 * k]); a[2 * k + 1] = _mm256_abs_epi8(v[2 * k + 1]); } }
template <bool CARD> B4A_CPU_FN __m256i order(__m256i x) {  // card: the low half of byte i is column 2 i, the high half column 2 i + 1. file: column i, and i + 16
    if constexpr (CARD) return _mm256_shuffle_epi8(x, _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15))); else return _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}
B4A_CPU_FN __m256i dot32(const __m256i* v, const __m256i* a, __m256i xo) { alignas(32) int32_t c[8]; _mm256_store_si256(reinterpret_cast<__m256i*>(c), xo); __m256i o = _mm256_setzero_si256(); for (int k = 0; k < 8; k++) o = dot4(o, a[k], _mm256_sign_epi8(_mm256_set1_epi32(c[k]), v[k])); return o; }
// Rows r .. r + 7 of a gate or up matrix in IQ4_XS.
template <bool CARD, int T> B4A_CPU_FN void xs8(Rows m, int K, const Act* x, float* const* y) {
    __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps(); constexpr size_t UNIT = 160 + 2048;
    for (int b = 0; b < K / 256; b++, m.w += CARD ? UNIT : 136) { const __m256 d = _mm256_cvtph_ps(scale8<CARD>(m, 0, 0)); __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
        for (int j = 0; j < 8; j++) { __m256i v[8], a[8]; levels<CARD>(m, 160 + size_t(j) * 256, 64, 8 + 16 * j, v, a); __m128i c; if constexpr (CARD) c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.w + 32 + j * 16 + m.r)); else { int8_t z[8]; for (int i = 0; i < 8; i++) { const uint8_t* p = m.w + (m.r + i) * m.rb; uint16_t h; std::memcpy(&h, p + 2, 2); z[i] = int8_t(((p[4 + j / 2] >> (4 * (j & 1)) & 15) | (h >> (2 * j) & 3) << 4) - 32); } c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(z)); }
            const __m256i mul = _mm256_cvtepi8_epi32(c); for (int t = 0; t < T; t++) sum[t] = _mm256_add_epi32(sum[t], _mm256_mullo_epi32(mul, dot32(v, a, order<CARD>(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].q + b * 256 + j * 32))))));
            if (j % 4 == 3) for (int t = 0; t < T; t++) { acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[t].d[b * 8 + j])), _mm256_cvtepi32_ps(sum[t]), acc[t]); sum[t] = _mm256_setzero_si256(); } } }
    for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
}
// Rows r .. r + 7 of a down matrix, one input each time: every token has an expert's result to itself. IQ4_NL (20) or Q2_0 (42). A scale for every 32 columns.
template <int F, bool CARD> B4A_CPU_FN void down8(Rows m, int K, const Act& x, float* y) {
    __m256 acc = _mm256_setzero_ps(); constexpr int COLS = F == 20 ? 32 : 64; const __m256i m2 = _mm256_set1_epi8(3);
    for (int b = 0; b < K / COLS; b++, m.w += CARD ? 288 : 18) { const __m256 d = _mm256_cvtph_ps(scale8<CARD>(m, 0, 0));
        if constexpr (F == 20) { __m256i v[8], a[8]; levels<CARD>(m, 32, 64, 2, v, a); acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x.d[b])), _mm256_cvtepi32_ps(dot32(v, a, order<CARD>(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + b * 32))))), acc); }
        else { __m256i o[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()}; const int8_t* q = x.q + b * 64;
            if constexpr (CARD) for (int k = 0; k < 4; k++) { const __m256i p = word8<CARD>(m, 32 + k * 64, 0); for (int s = 0; s < 4; s++) { int32_t c; std::memcpy(&c, q + 16 * k + 4 * s, 4); o[k / 2] = dot4(o[k / 2], _mm256_and_si256(_mm256_srl_epi16(p, _mm_cvtsi32_si128(2 * s)), m2), _mm256_set1_epi32(c)); } }
            else for (int k = 0; k < 4; k++) { const __m256i p = word8<CARD>(m, 0, 2 + 4 * k); for (int s = 0; s < 4; s++) { const int8_t* z = q + 16 * k + s; int32_t c; const int8_t f[4] = {z[0], z[4], z[8], z[12]}; std::memcpy(&c, f, 4); o[k / 2] = dot4(o[k / 2], _mm256_and_si256(_mm256_srl_epi16(p, _mm_cvtsi32_si128(2 * s)), m2), _mm256_set1_epi32(c)); } }
            for (int h = 0; h < 2; h++) acc = _mm256_fmadd_ps(d, _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(x.d[2 * b + h]), _mm256_cvtepi32_ps(o[h])), _mm256_set1_ps(x.s[2 * b + h])), acc); } }
    _mm256_storeu_ps(y, acc);
}
// Rows r .. r + 7 of a down matrix in Q2_K. s16: the inputs' sums (as int8) over 16 columns. Two groups of 16 columns share a scale of the inputs.
template <bool CARD> B4A_CPU_FN void down8_q2k(Rows m, int K, const Act& x, const int16_t* s16, float* y) {
    __m256 acc = _mm256_setzero_ps(); const __m256i m2 = _mm256_set1_epi8(3), n4 = _mm256_set1_epi32(15), low = _mm256_set1_epi32(0xffff);
    auto eight = [&](size_t card, size_t file) { __m128i c; if constexpr (CARD) c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.w + card + m.r)); else { alignas(8) uint8_t z[8]; for (int i = 0; i < 8; i++) z[i] = m.w[(m.r + i) * m.rb + file]; c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(z)); } return _mm256_cvtepu8_epi32(c); };
    auto both = [&](__m256i a, __m256i b) { return _mm256_or_si256(_mm256_and_si256(a, low), _mm256_slli_epi32(b, 16)); };  // two numbers of 16 bits for madd
    for (int b = 0; b < K / 256; b++, m.w += CARD ? 1344 : 84) { __m256 pos = _mm256_setzero_ps(), neg = pos;
        for (int j = 0; j < 8; j++) { __m256i o[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()}; const int8_t* q = x.q + b * 256 + j * 32;
            if constexpr (CARD) for (int h = 0; h < 2; h++) { const __m256i p = word8<true>(m, 320 + size_t(j) * 128 + h * 64, 0); for (int s = 0; s < 4; s++) { int32_t c; std::memcpy(&c, q + 16 * h + 4 * s, 4); o[h] = dot4(o[h], _mm256_and_si256(_mm256_srl_epi16(p, _mm_cvtsi32_si128(2 * s)), m2), _mm256_set1_epi32(c)); } }
            else for (int k = 0; k < 8; k++) { const __m256i p = word8<false>(m, 0, 16 + j / 4 * 32 + 4 * k); int32_t c; std::memcpy(&c, q + 4 * k, 4); o[k / 4] = dot4(o[k / 4], _mm256_and_si256(_mm256_srl_epi16(p, _mm_cvtsi32_si128(2 * (j & 3))), m2), _mm256_set1_epi32(c)); }
            __m256i sc, mn;  // of the first and the second 16 columns
            if constexpr (CARD) { const __m256i a = eight(64 + j * 16, 0), z = eight(192 + j * 16, 0); sc = both(_mm256_and_si256(a, n4), _mm256_srli_epi32(a, 4)); mn = both(_mm256_and_si256(z, n4), _mm256_srli_epi32(z, 4)); }
            else { const __m256i a = eight(0, 2 * j), z = eight(0, 2 * j + 1); sc = both(_mm256_and_si256(a, n4), _mm256_and_si256(z, n4)); mn = both(_mm256_srli_epi32(a, 4), _mm256_srli_epi32(z, 4)); }
            int32_t two; std::memcpy(&two, s16 + b * 16 + j * 2, 4); const __m256 d = _mm256_set1_ps(x.d[b * 8 + j]); pos = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(both(o[0], o[1]), sc)), pos); neg = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(mn, _mm256_set1_epi32(two))), neg); }
        acc = _mm256_fnmadd_ps(_mm256_cvtph_ps(scale8<CARD>(m, 32, 82)), neg, _mm256_fmadd_ps(_mm256_cvtph_ps(scale8<CARD>(m, 0, 80)), pos, acc)); }
    _mm256_storeu_ps(y, acc);
}
// Rows r .. r + 7 of an expert's matrix in MXFP4 (39): 32 columns share a power of two, a weight is one of 0, 1, 2, 3, 4, 6, 8, 12 with a sign. In the file a
// block is the exponent and 16 bytes, byte i with columns i and 16 + i. CARD: nemo::fp4_pack's units of 16 rows x 128 columns.
template <bool CARD, int T> B4A_CPU_FN void fp4x8(Rows m, int K, const Act* x, float* const* y) {
    const __m256i val = twice(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)), size = twice(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12)), m4 = _mm256_set1_epi8(15);
    if constexpr (CARD) { __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < K / 32; b++) { const uint8_t *u = m.w + size_t(b / 4) * 1088, *w = u + 64 + b % 4 * 256 + m.r * 4; const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(u + b % 4 * 16 + m.r))), _mm256_set1_epi32(1)), 23));
            if (b % 4 == 0) for (int l = 0; l < 17; l += 2) _mm_prefetch(reinterpret_cast<const char*>(u + 1088 + l * 64), _MM_HINT_T0);
            __m256i sum[T]; for (int t = 0; t < T; t++) sum[t] = _mm256_setzero_si256();
            for (int k = 0; k < 4; k++) { const __m256i p = load32(w + k * 64), lo = _mm256_and_si256(p, m4), hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), m4), vl = _mm256_shuffle_epi8(val, lo), vh = _mm256_shuffle_epi8(val, hi), al = _mm256_shuffle_epi8(size, lo), ah = _mm256_shuffle_epi8(size, hi);
                for (int t = 0; t < T; t++) { sum[t] = dot4(sum[t], al, _mm256_sign_epi8(four(x[t], b * 32 + k * 4), vl)); sum[t] = dot4(sum[t], ah, _mm256_sign_epi8(four(x[t], b * 32 + 16 + k * 4), vh)); } }
            for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(f, _mm256_set1_ps(x[t].d[b])), _mm256_cvtepi32_ps(sum[t]), acc[t]); }
        for (int t = 0; t < T; t++) _mm256_storeu_ps(y[t], acc[t]);
    } else for (int r = 0; r < 8; r++) { const uint8_t* w = m.w + size_t(m.r + r) * m.rb; __m256 acc[T]; for (int t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < K / 32; b++, w += 17) { const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)); const __m256i c = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), m4), v = _mm256_shuffle_epi8(val, c), a = _mm256_shuffle_epi8(size, c); const __m256 f = _mm256_castsi256_ps(_mm256_set1_epi32((w[0] ? w[0] - 1 : 0) << 23));
            for (int t = 0; t < T; t++) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(f, _mm256_set1_ps(x[t].d[b])), _mm256_cvtepi32_ps(dot4(_mm256_setzero_si256(), a, _mm256_sign_epi8(load32(reinterpret_cast<const uint8_t*>(x[t].q + b * 32)), v))), acc[t]); }
        for (int t = 0; t < T; t++) { __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1)); h = _mm_add_ps(h, _mm_movehl_ps(h, h)); y[t][r] = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1))); } }
}
// N rows (a multiple of 16) from r0 of a gate or up matrix by T inputs. w: the matrix; card: bytes of 16 rows, or 0 for the file's layout with rows of rb bytes.
template <int T> B4A_CPU_FN bool gate_rows(uint32_t type, const uint8_t* w, size_t card, size_t rb, int K, int r0, int r1, const Act* x, float* const* y) {
    float* at[T]; const int G = type == 23 || type == 39 ? 8 : 4; for (int r = r0; r < r1; r += G) { for (int t = 0; t < T; t++) at[t] = y[t] + r; const Rows m = card ? Rows{w + size_t(r / 16) * card, 0, r % 16} : Rows{w, rb, r};
        switch (type * 2 + (card != 0)) { case 32: grid4<16, false, T>(m, K, x, at); break; case 33: grid4<16, true, T>(m, K, x, at); break; case 36: grid4<18, false, T>(m, K, x, at); break; case 37: grid4<18, true, T>(m, K, x, at); break; case 42: grid4<21, false, T>(m, K, x, at); break; case 43: grid4<21, true, T>(m, K, x, at); break; case 44: grid4<22, false, T>(m, K, x, at); break; case 45: grid4<22, true, T>(m, K, x, at); break; case 46: xs8<false, T>(m, K, x, at); break; case 47: xs8<true, T>(m, K, x, at); break; case 78: fp4x8<false, T>(m, K, x, at); break; case 79: fp4x8<true, T>(m, K, x, at); break; default: return false; } } return true;
}
B4A_CPU_FN bool gate_rows_n(uint32_t type, const uint8_t* w, size_t card, size_t rb, int K, int r0, int r1, const Act* x, int T, float* const* y) { bool ok = true; while (T > 0 && ok) { const int n = T >= 4 ? 4 : T >= 2 ? 2 : 1; ok = n == 4 ? gate_rows<4>(type, w, card, rb, K, r0, r1, x, y) : n == 2 ? gate_rows<2>(type, w, card, rb, K, r0, r1, x, y) : gate_rows<1>(type, w, card, rb, K, r0, r1, x, y); x += n; y += n; T -= n; } return ok; }
B4A_CPU_FN bool down_rows(uint32_t type, const uint8_t* w, size_t card, size_t rb, int K, int r0, int r1, const Act& x, float* y) {
    alignas(32) int16_t s16[256]; if (type == 10) { if (K > 4096) return false; for (int g = 0; g < K / 16; g++) { int s = 0; for (int i = 0; i < 16; i++) s += x.q[g * 16 + i]; s16[g] = int16_t(s); } }
    for (int r = r0; r < r1; r += 8) { const Rows m = card ? Rows{w + size_t(r / 16) * card, 0, r % 16} : Rows{w, rb, r}; switch (type * 2 + (card != 0)) { case 20: down8_q2k<false>(m, K, x, s16, y + r); break; case 21: down8_q2k<true>(m, K, x, s16, y + r); break; case 40: down8<20, false>(m, K, x, y + r); break; case 41: down8<20, true>(m, K, x, y + r); break; case 84: down8<42, false>(m, K, x, y + r); break; case 85: down8<42, true>(m, K, x, y + r); break; case 78: { float* o = y + r; fp4x8<false, 1>(m, K, &x, &o); break; } case 79: { float* o = y + r; fp4x8<true, 1>(m, K, &x, &o); break; } default: return false; } } return true;
}

// x as int8, `span` columns (32 or 256) to a scale. s: scale times the sum, for each 32 columns.
B4A_CPU_FN void to_int8(const float* x, int K, int span, int8_t* q, float* d, float* s) {
    for (int b = 0; b < K; b += span) { __m256 m = _mm256_setzero_ps(); const __m256 sign = _mm256_set1_ps(-0.0f); for (int i = 0; i < span; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + b + i)));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)); h = _mm_max_ps(h, _mm_movehl_ps(h, h)); h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1)); const float mx = _mm_cvtss_f32(h), f = mx / 127.0f; const __m256 inv = _mm256_set1_ps(mx > 0 ? 127.0f / mx : 0.0f);
        for (int i = 0; i < span; i += 32) { __m256i v[4]; for (int k = 0; k < 4; k++) v[k] = _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(x + b + i + k * 8)));
            const __m256i o = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)); _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b + i), o);
            const __m256i t = _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(_mm256_set1_epi8(1), o)); __m128i u = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)); u = _mm_hadd_epi32(u, u); u = _mm_hadd_epi32(u, u); d[(b + i) / 32] = f; s[(b + i) / 32] = f * float(_mm_cvtsi128_si32(u)); } }
}
// o = SiLU(g) * u, n values.
B4A_CPU_FN void silu_mul(const float* g, const float* u, float* o, int n) {
    const __m256 ln2 = _mm256_set1_ps(0.693147181f), rln2 = _mm256_set1_ps(1.44269504f), lo = _mm256_set1_ps(-87.0f), hi = _mm256_set1_ps(87.0f), one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < n; i += 8) { const __m256 a = _mm256_loadu_ps(g + i), z = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_sub_ps(_mm256_setzero_ps(), a))), k = _mm256_round_ps(_mm256_mul_ps(z, rln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), r = _mm256_fnmadd_ps(k, ln2, z);
        __m256 e = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 720), _mm256_set1_ps(1.0f / 120)); e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 24)); e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 6)); e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(0.5f)); e = _mm256_fmadd_ps(e, r, one); e = _mm256_fmadd_ps(e, r, one);
        e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23))); _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_mul_ps(a, _mm256_loadu_ps(u + i)), _mm256_add_ps(one, e))); }
}
// o = max(16 tanh(u / 16), 0) squared, n values: Mistral 5 Nano's activation. 16 tanh(u / 16) = 16 (e - 1) / (e + 1), where e = exp(u / 8).
B4A_CPU_FN void capped_square(const float* u, float* o, int n) {
    const __m256 ln2 = _mm256_set1_ps(0.693147181f), rln2 = _mm256_set1_ps(1.44269504f), one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < n; i += 8) { const __m256 z = _mm256_min_ps(_mm256_set1_ps(80.0f), _mm256_mul_ps(_mm256_set1_ps(0.125f), _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(u + i)))), k = _mm256_round_ps(_mm256_mul_ps(z, rln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), r = _mm256_fnmadd_ps(k, ln2, z);
        __m256 e = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 720), _mm256_set1_ps(1.0f / 120)); for (float c : {1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(c));
        e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23))); const __m256 a = _mm256_mul_ps(_mm256_set1_ps(16.0f), _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one))); _mm256_storeu_ps(o + i, _mm256_mul_ps(a, a)); }
}
B4A_CPU_FN void add_scaled(const float* x, float a, float* y, int n) { const __m256 v = _mm256_set1_ps(a); for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(v, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i))); }

// Rows r0 .. r1 - 1 (multiples of 8) of a matrix as it lies for the card's experts of 2048 x 512 (dense_formats.hpp: one row after the other, its 16 lanes side by side), by T inputs
// in the card's own order. So lane i of a register here is lane i there.
template <DFmt F, int K, int T> B4A_CPU_FN void lane_rows(const uint8_t* w, int r0, int r1, const Lanes* x, float* const* y) {
    constexpr int I = sub_per_lane(K), W = DTr<F>::words; constexpr size_t RB = unit_bytes<F>(K); static_assert(I == 1 || I == 4);
    constexpr bool two = F == DFmt::Q6_K, mins = DTr<F>::mn != 0, grid = F == DFmt::IQ4_XS; const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(3), m1 = _mm256_set1_epi8(1);
    const __m256i val = twice(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIQ4))), size = _mm256_abs_epi8(val), wide = twice(_mm_setr_epi8(0, 0, 1, 1, 4, 4, 5, 5, 8, 8, 9, 9, 12, 12, 13, 13)), wide2 = twice(_mm_setr_epi8(2, 2, 3, 3, 6, 6, 7, 7, 10, 10, 11, 11, 14, 14, 15, 15));
    for (int r = r0; r < r1; r += 8) { __m256 row[T][8];
        for (int n = 0; n < 8; n++) { const uint8_t* p = w + size_t(r + n) * RB; for (int t = 0; t < T; t++) row[t][n] = _mm256_setzero_ps();
            for (int h = 0; h < 2; h++) { __m256 acc[T], low[T]; for (int t = 0; t < T; t++) acc[t] = low[t] = _mm256_setzero_ps();
                for (int i = 0; i < I; i++) { const uint8_t* b = p + size_t(i) * W * 64 + h * 32; auto word = [&](int k) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k * 64)); };
                    auto byte = [&](size_t off) { if constexpr (I == 1) return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + off + h * 8))); else return _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off + h * 32)), _mm_cvtsi32_si128(8 * i)), _mm256_set1_epi32(255)); };
                    auto number = [&](__m256i v) { if constexpr (!mins) v = _mm256_srai_epi32(_mm256_slli_epi32(v, 24), 24); return _mm256_cvtepi32_ps(v); };
                    __m256i u[8], v[8]; const __m256 f0 = number(byte(off_scale<F>(K))), f1 = two ? number(byte(off_scale<F>(K) + I * 16)) : f0, lo = mins ? number(byte(off_min<F>(K))) : f0;
                    if constexpr (grid) for (int k = 0; k < 8; k++) { const __m256i z = _mm256_shuffle_epi8(word(k / 2), k & 1 ? wide2 : wide), c = _mm256_or_si256(_mm256_and_si256(z, _mm256_set1_epi16(15)), _mm256_and_si256(_mm256_srli_epi16(z, 4), _mm256_set1_epi16(0x0F00))); u[k] = _mm256_shuffle_epi8(size, c); v[k] = _mm256_shuffle_epi8(val, c); }
                    else for (int k = 0; k < 4; k++) { const __m256i z = word(k); u[k] = _mm256_and_si256(z, m4); u[k + 4] = _mm256_and_si256(_mm256_srli_epi16(z, 4), m4); }
                    if constexpr (F == DFmt::Q5_K) { const __m256i z = word(4); for (int k = 0; k < 8; k++) u[k] = _mm256_or_si256(u[k], _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(z, _mm_cvtsi32_si128(k)), m1), 4)); }
                    if constexpr (two) { const __m256i z[2] = {word(4), word(5)}; for (int k = 0; k < 8; k++) u[k] = _mm256_or_si256(u[k], _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(z[k / 4], _mm_cvtsi32_si128(2 * (k & 3))), m2), 4)); }
                    for (int t = 0; t < T; t++) { const uint8_t* q = x[t].q + size_t(i) * 512 + h * 32; __m256i a[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()}; const __m256 d = _mm256_loadu_ps(x[t].d + i * 16 + h * 8);
                        for (int k = 0; k < 8; k++) { __m256i z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k * 64)); if constexpr (grid) z = _mm256_sign_epi8(z, v[k]); a[k / 4] = dot4(a[k / 4], u[k], z); }
                        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[t].s + i * 16 + h * 8)), s0 = _mm256_srai_epi32(_mm256_slli_epi32(s, 16), 16), s1 = _mm256_srai_epi32(s, 16);
                        if constexpr (two) acc[t] = _mm256_fmadd_ps(d, _mm256_fmadd_ps(f0, _mm256_cvtepi32_ps(_mm256_sub_epi32(a[0], _mm256_slli_epi32(s0, 5))), _mm256_mul_ps(f1, _mm256_cvtepi32_ps(_mm256_sub_epi32(a[1], _mm256_slli_epi32(s1, 5))))), acc[t]);
                        else acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, f0), _mm256_cvtepi32_ps(_mm256_add_epi32(a[0], a[1])), acc[t]);
                        if constexpr (mins) low[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, lo), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), low[t]); } }
                // The scale of 256 columns: 8 of these to a row of 2048, one for two lanes; 2 to a row of 512, one for 8 lanes.
                const uint8_t* dd = p + off_dd<F>(K); __m256 d, m = _mm256_setzero_ps(); auto one = [&](int i) { uint16_t z; std::memcpy(&z, dd + i * 2, 2); return _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(z)))); };
                if constexpr (I == 1) { d = one(mins ? 2 * h : h); if constexpr (mins) m = one(2 * h + 1); }
                else if constexpr (mins) { const __m256 z = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dd + h * 16))); d = _mm256_moveldup_ps(z); m = _mm256_movehdup_ps(z); }
                else { const __m128 z = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dd + h * 8))); d = _mm256_set_m128(_mm_unpackhi_ps(z, z), _mm_unpacklo_ps(z, z)); }
                for (int t = 0; t < T; t++) { row[t][n] = _mm256_fmadd_ps(acc[t], d, row[t][n]); if constexpr (mins) row[t][n] = _mm256_fnmadd_ps(low[t], m, row[t][n]); } } }
        for (int t = 0; t < T; t++) { const __m256* z = row[t]; const __m256 a = _mm256_hadd_ps(_mm256_hadd_ps(z[0], z[1]), _mm256_hadd_ps(z[2], z[3])), b = _mm256_hadd_ps(_mm256_hadd_ps(z[4], z[5]), _mm256_hadd_ps(z[6], z[7])); _mm256_storeu_ps(y[t] + r, _mm256_add_ps(_mm256_permute2f128_ps(a, b, 0x20), _mm256_permute2f128_ps(a, b, 0x31))); } }
}
template <int K, int T> B4A_CPU_FN bool lane_rows(uint32_t type, const uint8_t* w, int r0, int r1, const Lanes* x, float* const* y) {
    switch (type) { case 12: lane_rows<DFmt::Q4_K, K, T>(w, r0, r1, x, y); return true; case 13: lane_rows<DFmt::Q5_K, K, T>(w, r0, r1, x, y); return true; case 14: lane_rows<DFmt::Q6_K, K, T>(w, r0, r1, x, y); return true; case 23: lane_rows<DFmt::IQ4_XS, K, T>(w, r0, r1, x, y); return true; default: return false; }
}
template <int K> B4A_CPU_FN bool lane_rows_n(uint32_t type, const uint8_t* w, int r0, int r1, const Lanes* x, int T, float* const* y) { bool ok = true; while (T > 0 && ok) { const int n = T >= 2 ? 2 : 1; ok = n == 2 ? lane_rows<K, 2>(type, w, r0, r1, x, y) : lane_rows<K, 1>(type, w, r0, r1, x, y); x += n; y += n; T -= n; } return ok; }

template <int T> B4A_CPU_FN bool some(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1, const Act* x, float* const* y) {
    float* at[T]; const int G = rows_together(type); for (int r = r0; r < r1; r += G) { for (int t = 0; t < T; t++) at[t] = y[t] + r; const uint8_t* p = w + size_t(r) * rb;
        switch (type) { case 18: iq3_xxs<T>(p, K, x, at); break; case 21: iq3_s<T>(p, K, x, at); break; case 22: iq2_s<T>(p, K, x, at); break; case 23: iq4_xs<T>(p, K, x, at); break; case 20: iq4_nl<T>(p, K, x, at); break; case 42: q2_0<T>(p, K, x, at); break; case 8: q8_0<T>(p, K, x, at); break; case 2: q4_0<T>(p, K, x, at); break; case 12: q45_k<T, false>(p, K, x, at); break; case 13: q45_k<T, true>(p, K, x, at); break; case 14: q6_k<T>(p, K, x, at); break; default: return false; } } return true;
}
B4A_CPU_FN bool mul(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1, const Act* x, int T, float* const* y) {
    bool ok = true; while (T > 0 && ok) { const int n = T >= 4 ? 4 : T >= 2 ? 2 : 1; ok = n == 4 ? some<4>(type, w, rb, K, r0, r1, x, y) : n == 2 ? some<2>(type, w, rb, K, r0, r1, x, y) : some<1>(type, w, rb, K, r0, r1, x, y); x += n; y += n; T -= n; } return ok;
}
