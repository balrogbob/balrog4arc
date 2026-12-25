// Dense models in mixed formats (mixed_format.hpp) for Xe-HPG. Works for every width that is a multiple of 256: the width only sets how
// long the loops run. The same unpacking serves both kernels: a few tokens with all threads on one matrix, or a prompt in slices.
#pragma once
#include <array>
#include "kernels_batch.hpp"
#include "mixed_format.hpp"

namespace b4a {
// int8 activations, 8 tokens together, as the matrix unit reads them: q [32 columns][token][32], d: scale [128 columns][token],
// s: scale * sum of the bytes [16 columns][token].
struct ActM { int8_t* q; float *d, *s; };
using U16 = es::simd<uint32_t, 16>; using F16 = es::simd<float, 16>;

// The codebook formats look their weights up in a table. For a few tokens each work-group first copies it to local memory, which is read faster
// (32-bit addresses; this card has to calculate 64-bit ones piece by piece). Batches read it from where it is: there the need for whole
// work-groups costs more than it saves. The IQ3_XXS table has the signs applied: entry [index << 4 | sign of each of the 4 weights].
// For IQ3_S that table would take 32 KB, and reading it was slower than applying the signs.
template <MFmt F> constexpr bool m_signed() { return F == MFmt::IQ3_XXS; }
template <MFmt F> constexpr int m_table() { return F == MFmt::IQ3_S ? 2048 : F == MFmt::IQ3_XXS || F == MFmt::IQ1_S ? 16384 : F == MFmt::IQ2_S ? 8192 : F == MFmt::IQ2_XS ? 4096 : F == MFmt::IQ2_XXS || F == MFmt::S2_E ? 2048 : F == MFmt::IQ4_XS ? 512 : 0; }
inline std::vector<uint8_t> m_table_data(uint32_t type) {
    std::vector<uint8_t> o; auto set = [&](const auto& v) { o.resize(v.size() * sizeof(v[0])); std::memcpy(o.data(), v.data(), o.size()); };
    if (type == 1007) set(e8p_table()); else if (type == 23) set(iq4_pair_table()); else if (type == 21) set(grid_table<Fmt::IQ3_S>()); else if (type == 18) set(signed_table<Fmt::IQ3_XXS>()); else if (type == 16) set(grid_table<Fmt::IQ2_XXS>()); else if (type == 17) set(grid_table<Fmt::IQ2_XS>()); else if (type == 22) set(grid_table<Fmt::IQ2_S>());
    else if (type == 19) { o.resize(16384); for (int e = 0; e < 2048; e++) for (int i = 0; i < 8; i++) o[e * 8 + i] = uint8_t(int8_t(8 * (int(q4iq::h_iq1s_grid_gpu[e] >> (8 * (i & 3) + (i < 4 ? 0 : 4)) & 15) - 1))); }  // eight times the weights -1, 0, 1
    return o;
}
template <MFmt F> B4A_ESIMD void m_load_table(const void* tab, int me, int threads) {
    if constexpr (m_table<F>() > 0) { for (int i = me; i < m_table<F>() / 256; i += threads) es::slm_block_store<uint32_t, 64>(i * 256, es::block_load<uint32_t, 64>(static_cast<const uint32_t*>(tab) + i * 64, es::properties{es::alignment<4>})); es::barrier(); }
}
// Entries at byte offsets off, from local memory or from tab. V values of type E each.
template <class E, bool LOCAL, int V = 1> B4A_ESIMD es::simd<E, 16 * V> m_look(const void* tab, U16 off) { if constexpr (LOCAL) return es::slm_gather<E, 16 * V, V>(off); else return es::gather<E, 16 * V, V>(static_cast<const E*>(tab), off); }
template <MFmt F> struct MHead {  // the head of a unit
    es::simd<uint32_t, (m_head<F>() + 3) / 4> b;
    B4A_ESIMD F16 half16(int at) { es::simd<half, 16> h = b.template select<8, 1>(at / 4).template bit_cast_view<half>(); return es::convert<float>(h); }
    B4A_ESIMD U16 bytes(int at) { es::simd<uint8_t, 16> v = b.template select<4, 1>(at / 4).template bit_cast_view<uint8_t>(); return es::convert<uint32_t>(v); }
    B4A_ESIMD F16 sbytes(int at) { es::simd<int8_t, 16> v = b.template select<4, 1>(at / 4).template bit_cast_view<int8_t>(); return es::convert<float>(v); }
};
// Parts a .. a + L - 1 of a unit whose weights begin at p. A part of S1_K takes 8 of the unit's 13 blocks.
template <MFmt F, int L> B4A_ESIMD es::simd<uint32_t, L * MTr<F>::words * 16> m_parts(const uint8_t* p, int a) {
    constexpr int W = MTr<F>::words; if constexpr (F != MFmt::S1_K) return ld<L * W * 16>(p + a * W * 64);
    else { es::simd<uint32_t, L * W * 16> o;
#pragma unroll
        for (int k = 0; k < L * 8; k++) o.template select<16, 1>(k * 16) = ld<16>(p + (a * 8 + k) % 13 * 64);
        return o; }
}
// Part j of a unit: the bytes of rows 0-7, then of rows 8-15, each [word][row]. value = f0 * byte - m0, and with f1 and m1 for the last 16 columns.
template <MFmt F, int W, bool LOCAL> B4A_ESIMD void m_unpack(const void* tab, MHead<F>& h, es::simd<uint32_t, W * 16> w, int j, const F16& d, const F16& dm, es::simd<uint32_t, 128>& v, F16& f0, F16& f1, F16& m0, F16& m1) {
    constexpr int SC = m_dd<F>(), MN = SC + MTr<F>::scale, HI = MN + MTr<F>::min; auto word = [&](int k) SYCL_ESIMD_FUNCTION -> U16 { return w.template select<16, 1>(k * 16); };
    auto put = [&](int k, U16 x) SYCL_ESIMD_FUNCTION { v.template select<8, 1>(k * 8) = x.template select<8, 1>(0); v.template select<8, 1>(64 + k * 8) = x.template select<8, 1>(8); };
    if constexpr (F == MFmt::Q8_0 || F == MFmt::S8_K) {
#pragma unroll
        for (int k = 0; k < 8; k++) put(k, word(k));
        if constexpr (F == MFmt::Q8_0) f0 = h.half16(SC + j * 32); else f0 = d * (1.0f / 255.0f) * es::convert<float>(h.bytes(SC + j / 2 * 16));
    } else if constexpr (m_strata<F>()) {
#pragma unroll
        for (int k = 0; k < 4; k++) { U16 a, b;
            if constexpr (F == MFmt::S3_K) { a = ((word(0) >> (2 * k)) & 0x03030303u) | (((word(2) >> k) & 0x01010101u) << 2); b = ((word(1) >> (2 * k)) & 0x03030303u) | (((word(2) >> (k + 4)) & 0x01010101u) << 2); }
            else { a = word(k) & 0x0F0F0F0Fu; b = (word(k) >> 4) & 0x0F0F0F0Fu; }
            if constexpr (F == MFmt::S5_K) { a |= ((word(4) >> k) & 0x01010101u) << 4; b |= ((word(4) >> (k + 4)) & 0x01010101u) << 4; }
            if constexpr (F == MFmt::S6_K) { a |= ((word(4) >> (2 * k)) & 0x03030303u) << 4; b |= ((word(5) >> (2 * k)) & 0x03030303u) << 4; }
            constexpr uint32_t top = 0x01010101u * ((1u << (MTr<F>::type - 1000)) - 1); a = (((a << 1) | 0x80808080u) - top) ^ 0x80808080u; b = (((b << 1) | 0x80808080u) - top) ^ 0x80808080u; put(k, a); put(k + 4, b); }  // 2 q - top
        f0 = d * (1.0f / 510.0f) * es::convert<float>(h.bytes(SC + j / 2 * 16));
    } else if constexpr (F == MFmt::S1_K) {
#pragma unroll
        for (int k = 0; k < 8; k++) { const uint32_t m = uint32_t(0x511B090301ull >> (8 * ((j * 8 + k) / 13))) & 255; U16 x = word(k), lo = ((x & 0x00FF00FFu) * m) & 0x00FF00FFu, hi = (((x >> 8) & 0x00FF00FFu) * m) & 0x00FF00FFu;  // two bytes to a word, so that nothing runs over
            lo = ((lo * 3u) >> 8) & 0x00030003u; hi = (hi * 3u) & 0x03000300u; put(k, (((lo | hi) | 0x80808080u) - 0x01010101u) ^ 0x80808080u); }
        f0 = d * (1.0f / 255.0f) * es::convert<float>(h.bytes(SC + j / 2 * 16));
    } else if constexpr (F == MFmt::S2_E) { U16 ix = word(0), s = word(1); auto sign = [&](U16 x, U16 nib) SYCL_ESIMD_FUNCTION -> U16 { U16 m = ((nib * 0x00204081u) & 0x01010101u) * 255u; return ((x | 0x80808080u) - ((x & m) << 1)) ^ 0x80808080u; };  // sizes can be 0
#pragma unroll
        for (int l = 0; l < 4; l++) { U16 off = ((ix >> (8 * l)) & 255) * 8; es::simd<uint32_t, 32> g = m_look<uint32_t, LOCAL, 2>(tab, off); put(l * 2, sign(g.template select<16, 1>(0), (s >> (8 * l)) & 15)); put(l * 2 + 1, sign(g.template select<16, 1>(16), (s >> (8 * l + 4)) & 15)); }
        f0 = d * (1.0f / 255.0f) * es::convert<float>(h.bytes(SC + j / 2 * 16));
    } else if constexpr (F == MFmt::IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 8; k++) { U16 b = word(k >> 1) >> (16 * (k & 1)), lo = (b & 255) * 2, hi = ((b >> 8) & 255) * 2; es::simd<uint16_t, 16> x = m_look<uint16_t, LOCAL>(tab, lo), y = m_look<uint16_t, LOCAL>(tab, hi); put(k, es::convert<uint32_t>(x) | (es::convert<uint32_t>(y) << 16)); }
        f0 = d * h.sbytes(SC + j * 16);
    } else if constexpr (F == MFmt::Q2_K) {
#pragma unroll
        for (int k = 0; k < 8; k++) put(k, (word(k >> 2) >> (2 * (k & 3))) & 0x03030303u);
        U16 s = h.bytes(SC + j * 16), m = h.bytes(MN + j * 16); f0 = d * es::convert<float>(U16(s & 15)); f1 = d * es::convert<float>(U16(s >> 4)); m0 = dm * es::convert<float>(U16(m & 15)); m1 = dm * es::convert<float>(U16(m >> 4));
    } else if constexpr (F == MFmt::Q3_K || F == MFmt::Q4_K || F == MFmt::Q5_K || F == MFmt::Q6_K || F == MFmt::Q4_0) {
#pragma unroll
        for (int k = 0; k < 4; k++) { U16 a, b;
            if constexpr (F == MFmt::Q3_K) { a = ((word(0) >> (2 * k)) & 0x03030303u) | (((word(2) >> k) & 0x01010101u) << 2); b = ((word(1) >> (2 * k)) & 0x03030303u) | (((word(2) >> (k + 4)) & 0x01010101u) << 2); }
            else { a = word(k) & 0x0F0F0F0Fu; b = (word(k) >> 4) & 0x0F0F0F0Fu; }
            if constexpr (F == MFmt::Q5_K) { a |= ((word(4) >> k) & 0x01010101u) << 4; b |= ((word(4) >> (k + 4)) & 0x01010101u) << 4; }
            if constexpr (F == MFmt::Q6_K) { a |= ((word(4) >> (2 * k)) & 0x03030303u) << 4; b |= ((word(5) >> (2 * k)) & 0x03030303u) << 4; }
            if constexpr (!MTr<F>::mn) { constexpr uint32_t bias = F == MFmt::Q6_K ? 0x20202020u : F == MFmt::Q4_0 ? 0x08080808u : 0x04040404u; a = ((a | 0x80808080u) - bias) ^ 0x80808080u; b = ((b | 0x80808080u) - bias) ^ 0x80808080u; }
            put(k, a); put(k + 4, b); }
        if constexpr (F == MFmt::Q4_0) f0 = h.half16(SC + j * 32); else if constexpr (MTr<F>::mn) { f0 = d * h.sbytes(SC + j * 16); m0 = dm * h.sbytes(MN + j * 16); } else { f0 = d * h.sbytes(SC + j * 32); f1 = d * h.sbytes(SC + j * 32 + 16); }
    } else if constexpr (F == MFmt::IQ1_S) { U16 lo = h.bytes(HI + j * 16), up = h.bytes(SC + j * 16), q = lo | (up << 8);
#pragma unroll
        for (int l = 0; l < 4; l++) { U16 off = (((word(0) >> (8 * l)) & 255) | (((q >> (3 * l)) & 7) << 8)) * 8; es::simd<uint32_t, 32> g = m_look<uint32_t, LOCAL, 2>(tab, off);
#pragma unroll
            for (int s = 0; s < 2; s++) { U16 x = g.template select<16, 1>(s * 16); x = (x ^ 0x80808080u) + 0x01010101u; U16 y = x - 0x02020202u; x.merge(y, (up & 128) != 0); put(l * 2 + s, x ^ 0x80808080u); } }  // adds or takes one eighth
        f0 = d * 0.125f * es::convert<float>(U16(((up >> 4) & 7) * 2 + 1));
    } else {
        constexpr bool wide = F == MFmt::IQ2_XXS || F == MFmt::IQ2_XS || F == MFmt::IQ2_S, ksign = F == MFmt::IQ2_XXS || F == MFmt::IQ2_XS || F == MFmt::IQ3_XXS; U16 s = word(W - 1), spare = 0, hi = 0;
        auto sign = [&](U16 x, U16 nib) SYCL_ESIMD_FUNCTION -> U16 { U16 m = (nib * 0x00204081u) & 0x01010101u; return (x ^ ((m << 8) - m)) + m; };
        if constexpr (MTr<F>::hi) hi = h.bytes(HI + j * 16);
        if constexpr (ksign) { spare = (s >> 7) & 0x01010101u; s &= 0x7F7F7F7Fu; U16 p = s ^ (s >> 4); p ^= p >> 2; p ^= p >> 1; s |= (p & 0x01010101u) << 7; }
        if constexpr (!wide) {
#pragma unroll
            for (int k = 0; k < 8; k++) { es::simd<uint8_t, 64> q = w.template select<16, 1>((k >> 2) * 16).template bit_cast_view<uint8_t>(), z = s.template bit_cast_view<uint8_t>(); U16 ix = es::convert<uint32_t>(es::simd<uint8_t, 16>(q.template select<16, 4>(k & 3))), n = es::convert<uint32_t>(es::simd<uint8_t, 16>(z.template select<16, 4>(k >> 1)));
                if constexpr (F == MFmt::IQ3_S) ix |= ((hi >> k) & 1) << 8; U16 off; if constexpr (!m_signed<F>()) { off = ix << 2; if (k & 1) n >>= 4; else n &= 15; put(k, sign(m_look<uint32_t, LOCAL>(tab, off), n)); continue; } if (k & 1) off = (ix << 6) | ((n >> 2) & 60); else off = (ix << 6) | ((n & 15) << 2); put(k, m_look<uint32_t, LOCAL>(tab, off)); }
        } else {
#pragma unroll
            for (int l = 0; l < 4; l++) { U16 ix = (word(0) >> (8 * l)) & 255; if constexpr (F == MFmt::IQ2_S) ix |= ((hi >> (2 * l)) & 3) << 8; if constexpr (F == MFmt::IQ2_XS) ix |= ((spare >> (8 * l)) & 1) << 8; U16 off = ix * 8;
                es::simd<uint32_t, 32> g = m_look<uint32_t, LOCAL, 2>(tab, off); put(l * 2, sign(g.template select<16, 1>(0), (s >> (8 * l)) & 15)); put(l * 2 + 1, sign(g.template select<16, 1>(16), (s >> (8 * l + 4)) & 15)); }
        }
        if constexpr (F == MFmt::IQ3_S) f0 = d * es::convert<float>(U16(((h.bytes(SC + j / 2 * 16) >> (4 * (j & 1))) & 15) * 2 + 1));
        else if constexpr (MTr<F>::two) { U16 c = h.bytes(SC + j * 16); f0 = d * 0.25f * (es::convert<float>(U16(c & 15)) + 0.5f); f1 = d * 0.25f * (es::convert<float>(U16(c >> 4)) + 0.5f); }
        else f0 = d * (es::convert<float>(U16(((spare * 0x01020408u) >> 24) & 15)) + 0.5f) * (wide ? 0.25f : 0.5f);
    }
}
B4A_ESIMD es::simd<int, 64> m_dpas(es::simd<uint32_t, 64> w, es::simd<int8_t, 256>& x) { return es::xmx::dpas<8, 8, int32_t>(es::simd<int8_t, 256>(w.template bit_cast_view<int8_t>()), x); }  // [token][row]

// 16 rows by the first T tokens of each of M groups of 8, over units u0 .. u1 - 1. acc: [group][token][row]. stride: bytes between the groups' inputs, for one column.
template <MFmt F, int T, int M, bool LOCAL = M == 1> B4A_ESIMD void m_product(const void* tab, const uint8_t* w, const int8_t* xq, const float* xd, const float* xs, size_t K, int u0, int u1, es::simd<float, 16 * T * M>& acc) {
    constexpr int W = MTr<F>::words, L = M > 1 ? 1 : T > 2 ? (W <= 4 ? 2 : 1) : W <= 4 ? 4 : 2, G = T <= 2 ? T : T <= 4 ? 4 : 8; w += size_t(u0) * m_unit<F>();  // L: parts read ahead
    for (int u = u0; u < u1; u++, w += m_unit<F>()) {
        MHead<F> h; h.b = ld<(m_head<F>() + 3) / 4>(w); F16 d = 0, dm = 0; if constexpr (m_dd<F>() > 0) d = h.half16(0); if constexpr (MTr<F>::mn) dm = h.half16(32);
        for (int a = 0; a < 8; a += L) { es::simd<uint32_t, L * W * 16> pl = m_parts<F, L>(w + m_head<F>(), a); es::simd<int8_t, L * M * G * 32> xv; es::simd<float, M * 8> dx;
#pragma unroll
            for (int m = 0; m < M; m++) { dx.template select<8, 1>(m * 8) = es::block_load<float, 8>(xd + m * K / 16 + (u * 2 + a / 4) * 8, es::properties{es::alignment<32>});
#pragma unroll
                for (int l = 0; l < L; l++) xv.template select<G * 32, 1>((m * L + l) * G * 32) = es::block_load<int8_t, G * 32>(xq + m * K * 8 + (u * 8 + a + l) * 256, es::properties{es::alignment<32>}); }
#pragma unroll
            for (int l = 0; l < L; l++) { const int j = a + l; es::simd<uint32_t, 128> v; F16 f0, f1, m0, m1; m_unpack<F, W, LOCAL>(tab, h, pl.template select<W * 16, 1>(l * W * 16), j, d, dm, v, f0, f1, m0, m1);
#pragma unroll
                for (int m = 0; m < M; m++) { es::simd<int8_t, 256> x; x.template select<G * 32, 1>(0) = xv.template select<G * 32, 1>((m * L + l) * G * 32);
#pragma unroll
                    for (int half = 0; half < (MTr<F>::two ? 2 : 1); half++)
#pragma unroll
                        for (int r = 0; r < 2; r++) { es::simd<uint32_t, 64> b; if constexpr (MTr<F>::two) { b = 0u; b.template select<32, 1>(half * 32) = v.template select<32, 1>(r * 64 + half * 32); } else b = v.template select<64, 1>(r * 64);
                            es::simd<int, 64> o = m_dpas(b, x); F8 f = half ? f1.template select<8, 1>(r * 8) : f0.template select<8, 1>(r * 8);
#pragma unroll
                            for (int t = 0; t < T; t++) { F8 z = es::convert<float>(es::simd<int, 8>(o.template select<8, 1>(t * 8))); acc.template select<8, 1>((m * T + t) * 16 + r * 8) += z * (f * float(dx[m * 8 + t])); } }
                    if constexpr (MTr<F>::mn) { es::simd<float, 16> s = es::block_load<float, 16>(xs + m * K / 2 + (u * 8 + j) * 16, es::properties{es::alignment<64>});
#pragma unroll
                        for (int t = 0; t < T; t++) { if constexpr (MTr<F>::two) acc.template select<16, 1>((m * T + t) * 16) -= m0 * float(s[t]) + m1 * float(s[8 + t]); else acc.template select<16, 1>((m * T + t) * 16) -= m0 * float(s[t] + s[8 + t]); } } } } }
    }
}
// y[0 .. 15] = v, up to the matrix's last row.
B4A_ESIMD void m_store(float* y, int left, F16 v) { if (left >= 16) es::block_store<float, 16>(y, v, es::properties{es::alignment<4>}); else for (int i = 0; i < left; i++) es::block_store<float, 1>(y + i, es::simd<float, 1>(float(v[i])), es::properties{es::alignment<4>}); }

// y[t * N + n] = W[n, K] * x[t, K] for T tokens, 1 to 8. Q threads share 16 rows; Q must divide K / 256.
template <MFmt F, int T> void mixed_mv(sycl::queue& q, const uint8_t* w, int N, int K, int Q, ActM x, float* y, const void* tab) {
    constexpr int TAB = m_table<F>(), SLM = TAB + kMaxGroup * 64 * T; static_assert(T <= 8 && SLM <= kMaxSlm); const int R = (N + 15) / 16, C = K / 256 / Q; if (K % 256 || Q < 1 || Q > 32 || K / 256 % Q) throw std::logic_error("mixed_mv: bad shape");
    const int P = std::min(R, TAB ? kMaxGroup / Q : 1), WG = P * Q;  // P groups of rows share one copy of the table
    q.parallel_for(sycl::nd_range<1>(size_t((R + P - 1) / P) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), p = me % Q, g = int(it.get_group_linear_id()) * P + me / Q; m_load_table<F>(tab, me, WG); es::simd<float, 16 * T> acc = 0.0f;
        if (g < R) m_product<F, T, 1>(tab, w + size_t(g) * (K / 256) * m_unit<F>(), x.q, x.d, x.s, size_t(K), p * C, (p + 1) * C, acc);
        if (Q > 1) { es::slm_block_store<float, 16 * T>(TAB + me * 64 * T, acc); es::barrier(); if (p) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(TAB + (me + o) * 64 * T); }
        if (g >= R) return;
#pragma unroll
        for (int t = 0; t < T; t++) m_store(y + size_t(t) * N + g * 16, N - g * 16, acc.template select<16, 1>(t * 16));
    });
}
// The same for 16 tokens, which share the unpacking of the weights: hardly slower than 8.
template <MFmt F> void mixed_mv16(sycl::queue& q, const uint8_t* w, int N, int K, int Q, ActM x, float* y, const void* tab) {
    constexpr int TAB = m_table<F>(), EACH = 1024, MOST = std::min(kMaxGroup, (kMaxSlm - TAB) / EACH), SLM = TAB + MOST * EACH; const int R = (N + 15) / 16; while (Q > MOST) Q /= 2; while (K / 256 % Q) Q--; const int C = K / 256 / Q; if (K % 256 || Q < 1) throw std::logic_error("mixed_mv16: bad shape");
    const int P = std::min(R, TAB ? MOST / Q : 1), WG = P * Q;
    q.parallel_for(sycl::nd_range<1>(size_t((R + P - 1) / P) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), p = me % Q, g = int(it.get_group_linear_id()) * P + me / Q; m_load_table<F>(tab, me, WG); es::simd<float, 256> acc = 0.0f;
        if (g < R) m_product<F, 8, 2, true>(tab, w + size_t(g) * (K / 256) * m_unit<F>(), x.q, x.d, x.s, size_t(K), p * C, (p + 1) * C, acc);
        if (Q > 1) { for (int i = 0; i < 4; i++) es::slm_block_store<float, 64>(TAB + me * EACH + i * 256, es::simd<float, 64>(acc.template select<64, 1>(i * 64))); es::barrier(); if (p) return; for (int o = 1; o < Q; o++) for (int i = 0; i < 4; i++) acc.template select<64, 1>(i * 64) += es::slm_block_load<float, 64>(TAB + (me + o) * EACH + i * 256); }
        if (g >= R) return;
        for (int t = 0; t < 16; t++) m_store(y + size_t(t) * N + g * 16, N - g * 16, acc.template select<16, 1>(t * 16));
    });
}
// Up to four matrices of one format that read the same input, in one launch: the rows of part i follow those of part i - 1.
struct MvPart { const uint8_t* w = nullptr; int N = 0; float* y = nullptr; };
template <MFmt F, int T, int NP> void mixed_mvs(sycl::queue& q, std::array<MvPart, NP> parts, int K, int Q, ActM x, const void* tab) {
    constexpr int TAB = m_table<F>(), SLM = TAB + kMaxGroup * 64 * T; static_assert(T <= 8 && SLM <= kMaxSlm && NP >= 1 && NP <= 4); if (K % 256 || Q < 1 || Q > 32 || K / 256 % Q) throw std::logic_error("mixed_mvs: bad shape");
    std::array<int, NP + 1> first{}; for (int i = 0; i < NP; i++) first[i + 1] = first[i] + (parts[i].N + 15) / 16; const int R = first[NP], C = K / 256 / Q;
    const int P = std::min(R, TAB ? kMaxGroup / Q : 1), WG = P * Q;
    q.parallel_for(sycl::nd_range<1>(size_t((R + P - 1) / P) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), p = me % Q, g = int(it.get_group_linear_id()) * P + me / Q; m_load_table<F>(tab, me, WG); es::simd<float, 16 * T> acc = 0.0f;
        int k = 0;
#pragma unroll
        for (int i = 1; i < NP; i++) k += g >= first[i];
        const int row = g - first[k]; const MvPart part = parts[k];
        if (g < R) m_product<F, T, 1>(tab, part.w + size_t(row) * (K / 256) * m_unit<F>(), x.q, x.d, x.s, size_t(K), p * C, (p + 1) * C, acc);
        if (Q > 1) { es::slm_block_store<float, 16 * T>(TAB + me * 64 * T, acc); es::barrier(); if (p) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(TAB + (me + o) * 64 * T); }
        if (g >= R) return;
#pragma unroll
        for (int t = 0; t < T; t++) m_store(part.y + size_t(t) * part.N + row * 16, part.N - row * 16, acc.template select<16, 1>(t * 16));
    });
}
// The same for n tokens, a multiple of 16. A thread multiplies 16 rows by 16 tokens.
template <MFmt F> void mixed_batch(sycl::queue& q, const uint8_t* w, int N, int K, ActM x, int n, float* y, const void* tab) {
    constexpr int M = 2; const int R = (N + 15) / 16, B = n / (8 * M); if (n % (8 * M) || K % 256) throw std::logic_error("mixed_batch: bad shape"); const int WG = B % 32 == 0 ? 32 : B % 16 == 0 ? 16 : B % 2 == 0 ? 2 : 1;
    q.parallel_for(sycl::nd_range<1>(size_t(R) * B, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t id = it.get_global_linear_id(); const int g = int(id / B), m = int(id % B) * M; es::simd<float, 16 * 8 * M> acc = 0.0f;
        m_product<F, 8, M>(tab, w + size_t(g) * (K / 256) * m_unit<F>(), x.q + size_t(m) * K * 8, x.d + size_t(m) * (K / 16), x.s + size_t(m) * (K / 2), size_t(K), 0, K / 256, acc);
        for (int t = 0; t < 8 * M; t++) m_store(y + size_t(m * 8 + t) * N + g * 16, N - g * 16, acc.template select<16, 1>(t * 16));
    });
}

// ---- Inputs. v: the 128 values of block b of token t, v[r] = value r * 16 + lane.
template <int K, bool SUMS = true> inline void m_quant(const sycl::sub_group& sg, int ln, const float* v, size_t t, int b, const ActM& o) {
    float mx = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) mx = sycl::fmax(mx, sycl::fabs(v[r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f, d = mx * (1.0f / 127.0f); const size_t g = t / 8, e = t % 8;
    int8_t* to = o.q + g * K * 8 + size_t(b) * 1024 + e * 32 + ln; float* so = o.s + g * (K / 2) + size_t(b) * 64 + e;
    _Pragma("unroll") for (int r = 0; r < 8; r++) { const int x = int(sycl::rint(v[r] * inv)); to[r / 2 * 256 + (r & 1) * 16] = int8_t(x); if (!SUMS) continue; const int s = sum_sg(sg, x); if (ln == 0) so[r * 8] = d * float(s); } if (ln == 0) o.d[g * (K / 16) + size_t(b) * 8 + e] = d;
}
// load(sg, i): the values i .. i + 15 of all tokens' inputs, one per lane.
template <int K, class Load> void mixed_input(sycl::queue& q, int n, ActM o, Load load) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = load(sg, g * 128 + r * 16); m_quant<K>(sg, int(sg.get_local_linear_id()), v, g / (K / 128), int(g % (K / 128)), o); });
}
// x += y (may be null), RMS norm, then the same. nf, if given, receives the normalized values.
template <int K> void mixed_norm(sycl::queue& q, int n, float* x, const float* y, const float* w, float eps, ActM o, float* nf) {
    static_assert(K % 256 == 0 && K / 16 <= 512); q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 16, K / 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), at = g * 256; const size_t t = it.get_group_linear_id(); float v[16], s = 0; float* xp = x + t * K + at;
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, xp + r * 16); if (y) { v[r] += blk1(sg, y + t * K + at + r * 16); sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(xp + r * 16), v[r]); } s += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / K + eps);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= f * blk1(sg, w + at + r * 16); if (nf) sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(nf + t * K + at + r * 16), v[r]); }
        _Pragma("unroll") for (int h = 0; h < 2; h++) m_quant<K>(sg, ln, v + h * 8, t, g * 2 + h, o);
    });
}
// How many threads share 16 rows: as many as it takes to keep the card busy with a matrix this short. The output matrix has rows enough,
// but with 8 tokens one thread per 16 rows took 9.3 ms and 10 threads 1.7 (src/bench_mixed.cpp --head).
inline int mixed_split(int K, int N) { const int units = K / 256, rows = (N + 15) / 16; int best = 1; for (int s = 2; s <= 32; s++) if (units % s == 0 && (rows * s <= 6500 || (rows > 4000 && s <= 10))) best = s; return best; }
} // namespace b4a
