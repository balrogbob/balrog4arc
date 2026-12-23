// Experts of .strata files (Hy4 Flash, Ling), whose matrices are in the S_K formats of mixed_format.hpp. In RAM and on the drive they are as in the file;
// the card packs them for its matrix unit when they arrive, so that the CPU only has to move bytes. The packed form takes exactly as much room.
#pragma once
#include "kernels_mixed.hpp"
namespace b4a {
// One matrix of N x K for each of `count` experts: from[i] + off, as in the file, to to[i] + off, packed. A thread takes one row.
template <MFmt F> void expert_pack(sycl::queue& q, int count, const uint8_t* const* from, uint8_t* const* to, size_t off, int N, int K) {
    static_assert(m_strata<F>()); if (N % 16 || K % 256) throw std::logic_error("expert_pack: bad shape"); const int U = K / 256; q.parallel_for(sycl::nd_range<1>(size_t(count) * N, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr int W = MTr<F>::words, B = MTr<F>::src; const size_t id = it.get_global_linear_id(); const int row = int(id % N), r = row % 16; es::properties a8{es::alignment<8>}; es::simd<uint64_t, 1> a = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(from) + id / N, a8), b = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(to) + id / N, a8);
        for (int u = 0; u < U; u++) { const uint64_t src = uint64_t(a[0]) + off + (size_t(row) * U + u) * B; uint8_t* dst = reinterpret_cast<uint8_t*>(uint64_t(b[0]) + off + (size_t(row / 16) * U + u) * m_unit<F>());
            es::simd<uint32_t, (B + 2) / 4> raw = ld<(B + 2) / 4>(reinterpret_cast<const void*>(src & ~uint64_t(3))); es::simd<uint16_t, B / 2> h; if (src & 2) h = raw.template bit_cast_view<uint16_t>().template select<B / 2, 1>(1); else h = raw.template bit_cast_view<uint16_t>().template select<B / 2, 1>(0);
            es::simd<uint16_t, W * 16> pay = h.template select<W * 16, 1>(3); auto w = pay.template bit_cast_view<uint32_t>(); es::simd<uint32_t, W * 8> o = 0u;  // [part][word]
            auto to_bytes = [](U8 x) SYCL_ESIMD_FUNCTION -> U8 { x &= 0xFFFFu; x = (x | (x << 8)) & 0x00FF00FFu; return (x | (x << 4)) & 0x0F0F0F0Fu; };                       // 4 x 4 bits
            auto pairs = [](U8 x) SYCL_ESIMD_FUNCTION -> U8 { x &= 255u; x = (x | (x << 12)) & 0x000F000Fu; return (x | (x << 6)) & 0x03030303u; };                            // 4 x 2 bits
            if constexpr (F == MFmt::S8_K) o = w; else if constexpr (F != MFmt::S3_K) {
#pragma unroll
                for (int k = 0; k < 4; k++) { U8 lo = w.template select<8, 4>(k / 2), up = w.template select<8, 4>(2 + k / 2); if (k & 1) { lo >>= 16; up >>= 16; } o.template select<8, W>(k) = to_bytes(lo) | (to_bytes(up) << 4); } }
            if constexpr (F == MFmt::S3_K || F == MFmt::S6_K) { constexpr int at = F == MFmt::S3_K ? 0 : 32, out = F == MFmt::S3_K ? 0 : 4;
#pragma unroll
                for (int k = 0; k < 2; k++) { U8 x = w.template select<8, 2>(at + k), y = 0u;
#pragma unroll
                    for (int m = 0; m < 4; m++) y |= pairs(x >> (8 * m)) << (2 * m);
                    o.template select<8, W>(out + k) = y; } }
            if constexpr (F == MFmt::S3_K || F == MFmt::S5_K) { U8 x = w.template select<8, 1>(F == MFmt::S3_K ? 16 : 32), y = 0u;
#pragma unroll
                for (int m = 0; m < 8; m++) y |= ((((x >> (4 * m)) & 15u) * 0x00204081u) & 0x01010101u) << m;
                o.template select<8, W>(W - 1) = y; }
            uint32_t* pl = reinterpret_cast<uint32_t*>(dst + m_head<F>()) + r;
#pragma unroll
            for (int j = 0; j < W / 2; j++) es::scatter<uint32_t, 16>(pl + j * 256, es::simd<uint32_t, 16>(0u, 64u), es::simd<uint32_t, 16>(o.template select<16, 1>(j * 16)));
            if constexpr (W % 2) es::scatter<uint32_t, 8>(pl + W / 2 * 256, es::simd<uint32_t, 8>(0u, 64u), es::simd<uint32_t, 8>(o.template select<8, 1>(W / 2 * 16)));
            es::simd<uint16_t, 1> d = h.template select<1, 1>(0); es::scatter<uint16_t, 1>(reinterpret_cast<uint16_t*>(dst) + r, es::simd<uint32_t, 1>(0u), d); es::simd<uint16_t, 2> sc = h.template select<2, 1>(1); es::simd<uint8_t, 4> s = sc.template bit_cast_view<uint8_t>(); es::scatter<uint8_t, 4>(dst + 32 + r, es::simd<uint32_t, 4>(0u, 16u), s); } });
}
// Bytes from RAM the card can read, as they are: n bytes for each of `count` experts, n a multiple of 64.
inline sycl::event experts_in(sycl::queue& q, int count, const uint8_t* const* from, uint8_t* const* to, size_t n) {
    const size_t P = (n + 1023) / 1024; return q.parallel_for(sycl::nd_range<1>((count * P + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), e = id / P, at = id % P * 1024; if (e >= size_t(count)) return; es::properties a8{es::alignment<8>}; es::properties al{es::alignment<16>};
        es::simd<uint64_t, 1> f = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(from) + e, a8), g = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(to) + e, a8); const uint8_t* a = reinterpret_cast<const uint8_t*>(uint64_t(f[0])) + at; uint8_t* b = reinterpret_cast<uint8_t*>(uint64_t(g[0])) + at;
        if (at + 1024 <= n) { es::simd<uint32_t, 256> v;
#pragma unroll
            for (int i = 0; i < 4; i++) v.template select<64, 1>(i * 64) = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(a + i * 256), al);
#pragma unroll
            for (int i = 0; i < 4; i++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(b + i * 256), es::simd<uint32_t, 64>(v.template select<64, 1>(i * 64)), al); }
        else for (size_t i = 0; at + i < n; i += 64) es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(b + i), es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(a + i), al), al); });
}
// One matrix, N x K at `off`, for each of J jobs. A job is an expert with T tokens (1, or up to 8). x: a group of 8 tokens' input per job, or one for all when `shared`.
// y: [job * T + t][N]. A thread takes G groups of 16 rows.
template <MFmt F, int T, int G> void expert_mat(sycl::queue& q, int J, const uint8_t* const* expert, size_t off, int N, int K, ActM x, bool shared, float* y) {
    const int R = N / 16 / G, U = K / 256; if (N % (16 * G) || K % 256) throw std::logic_error("expert_mat: bad shape"); q.parallel_for(sycl::nd_range<1>(size_t(J) * R, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), j = id / R, in = shared ? 0 : j; es::simd<uint64_t, 1> p = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(expert) + j, es::properties{es::alignment<8>});
        const uint8_t* w = reinterpret_cast<const uint8_t*>(uint64_t(p[0])) + off; for (int g = int(id % R) * G; g < int(id % R + 1) * G; g++) { es::simd<float, 16 * T> acc = 0.0f; m_product<F, T, 1>(nullptr, w + size_t(g) * U * m_unit<F>(), x.q + in * K * 8, x.d + in * (K / 16), nullptr, size_t(K), 0, U, acc);
#pragma unroll
            for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (j * T + t) * N + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), es::properties{es::alignment<4>}); } });
}
// Brings the tokens of every job together, from the same layout by token. token: [job][8], -1 for none.
inline void expert_gather(sycl::queue& q, int J, int K, const int* token, ActM x, ActM o) {
    const int B = K / 256; q.parallel_for(sycl::nd_range<1>(size_t(J) * B, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), j = id / B; const int u = int(id % B); es::properties a4{es::alignment<4>}; es::simd<int, 8> tk = es::block_load<int, 8>(token + j * 8, a4); es::simd<uint32_t, 512> b = 0u; es::simd<float, 16> dv = 0.0f;
#pragma unroll
        for (int t = 0; t < 8; t++) if (const int s = tk[t]; s >= 0) {
#pragma unroll
            for (int p = 0; p < 8; p++) b.template select<8, 1>(p * 64 + t * 8) = ld<8>(x.q + size_t(s / 8) * K * 8 + size_t(u * 8 + p) * 256 + s % 8 * 32);
#pragma unroll
            for (int h = 0; h < 2; h++) dv.template select<1, 1>(h * 8 + t) = es::block_load<float, 1>(x.d + size_t(s / 8) * (K / 16) + (u * 2 + h) * 8 + s % 8, a4); }
#pragma unroll
        for (int p = 0; p < 8; p++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(o.q + j * K * 8 + (u * 8 + p) * 256), es::simd<uint32_t, 64>(b.template select<64, 1>(p * 64)), a4);
        es::block_store<float, 16>(o.d + j * (K / 16) + u * 16, dv, a4); });
}
} // namespace b4a
