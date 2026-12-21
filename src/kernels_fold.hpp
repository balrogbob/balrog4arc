// Pack-of-Pups (PTQ1_S experts): its expert matrices were made ternary after a rotation, W' = W H D, with H the Walsh-Hadamard transform of
// every 512 columns and D a sign per column. So their inputs want the same: x' = D H x, and only then become bytes. One hardware thread
// handles 512 values. Reference: the prism.hadamard.* metadata of the model file ("explicit-post").
#pragma once
#include "kernels_batch.hpp"
#include "kernels_mixed.hpp"

namespace b4a {
constexpr int kFold = 512;
// Length-preserving. The six low index bits take six equal steps, each of which moves one bit to the top, so the order comes out right again.
B4A_ESIMD void hadamard512(es::simd<float, 512>& v) {
#pragma unroll
    for (int c = 0; c < 8; c++) { es::simd<float, 64> x = v.template select<64, 1>(c * 64);
#pragma unroll
        for (int s = 0; s < 6; s++) { es::simd<float, 32> a = x.template select<32, 2>(0), b = x.template select<32, 2>(1); x.template select<32, 1>(0) = a + b; x.template select<32, 1>(32) = a - b; }
        v.template select<64, 1>(c * 64) = x * 0.044194173824159216f; }
#pragma unroll
    for (int h = 1; h < 8; h *= 2)
#pragma unroll
        for (int c = 0; c < 8; c++) if (!(c & h)) { es::simd<float, 64> a = v.template select<64, 1>(c * 64), b = v.template select<64, 1>((c + h) * 64); v.template select<64, 1>(c * 64) = a + b; v.template select<64, 1>((c + h) * 64) = a - b; }
}
// Vectors a .. b - 1 of K values, transformed and stored as bytes with a scale per 32: in ActK's layout, or in ActB's.
template <int K, class In, class Out> void fold(sycl::queue& q, const In* x, int a, int b, const float* signs, Out o) {
    static_assert(K % kFold == 0 && (K == 512 || K == 2048)); constexpr int P = K / kFold, I = sub_per_lane(K); constexpr bool batch = std::is_same_v<Out, ActB>;
    q.parallel_for(sycl::range<1>(size_t(b - a) * P), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
        const int t = a + int(id[0] / P), part = int(id[0] % P); es::simd<float, 512> v; const In* from = x + size_t(t) * K + part * kFold;
#pragma unroll
        for (int c = 0; c < 8; c++) { if constexpr (std::is_same_v<In, float>) { es::simd<uint32_t, 64> w = ld<64>(from + c * 64); v.template select<64, 1>(c * 64) = w.template bit_cast_view<float>(); }
            else { es::simd<uint32_t, 32> w = ld<32>(from + c * 64); es::simd<half, 64> h = w.template bit_cast_view<half>(); v.template select<64, 1>(c * 64) = es::convert<float>(h); } }
        hadamard512(v); es::simd<int8_t, 512> z; es::simd<float, 16> d, sum;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            es::simd<float, 32> y = v.template select<32, 1>(j * 32); es::simd<uint32_t, 32> sw = ld<32>(signs + part * kFold + j * 32); es::simd<float, 32> s = sw.template bit_cast_view<float>(); y *= s; const float mx = es::hmax<float>(es::simd<float, 32>(es::abs(y))), inv = mx > 0 ? 127.0f / mx : 0.0f;
            es::simd<int32_t, 32> i = es::convert<int32_t>(es::rnde<float, 32>(es::simd<float, 32>(y * inv))); z.template select<32, 1>(j * 32) = es::convert<int8_t>(i); d[j] = mx * (1.0f / 127.0f); if constexpr (batch) sum[j] = float(es::reduce<int>(i, std::plus<>()));
        }
        // Sub-block j of this part belongs to lane (part * 16 + j) / I, as its (j % I)th.
        constexpr uint32_t SH = I == 4 ? 2 : 0; static_assert(I == 1 || I == 4); U16 j(0u, 1u), inner = j & uint32_t(I - 1), at = inner * 16 + ((j + uint32_t(part * 16)) >> SH); auto w = z.template bit_cast_view<uint32_t>();
        if constexpr (batch) { const ActB m = o.at(t, K);
#pragma unroll
            for (int k = 0; k < 8; k++) es::scatter<uint32_t, 16>(reinterpret_cast<uint32_t*>(m.q), U16(at * 256 + uint32_t(k * 32)), es::simd<uint32_t, 16>(w.template select<16, 8>(k)));
            es::scatter<float, 16>(m.s, U16(at * 64), d); es::scatter<float, 16>(m.s, U16(at * 64 + 32), es::simd<float, 16>(d * sum));
        } else { uint32_t* to = o.q + size_t(t) * (K / 4); float* sc = o.d + size_t(t) * (K / 32);
#pragma unroll
            for (int k = 0; k < 8; k++) es::scatter<uint32_t, 16>(to, U16((inner * 128 + uint32_t(k * 16) + ((j + uint32_t(part * 16)) >> SH)) * 4), es::simd<uint32_t, 16>(w.template select<16, 8>(k)));
            es::scatter<float, 16>(sc, U16(at * 4), d);
        }
    });
}
} // namespace b4a
