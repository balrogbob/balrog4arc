// Attention for LTX-2.5's video and audio rows, beside the matrices of kernels_moss.hpp: 32 heads of 128 or 64 channels, with as many queries as wanted over
// other keys (the video's rows over themselves, the prompt or the sound). Queries and keys are normalized over all heads together, then turned by their
// place in time and picture; each head's result has a gate of its own for every token. The forward pass follows Hugging Face diffusers'
// transformer_ltx2.py (Apache-2.0); the kernels are our own.
#pragma once
#include "kernels_moss.hpp"

namespace b4a::video {
using namespace b4a::moss;
constexpr int VH = 32;  // heads
template <int N> MOSS_FN void put32(uint32_t* p, es::simd<uint32_t, N> at, es::simd<uint32_t, N> v) { if constexpr (N == 64) scatter64(p, at, v); else es::scatter<uint32_t, 32>(p, at, v); }

// Queries (KEY false) or keys. y: fp16 [token][32 * HD]. w: the norm's factors, for queries times 1 / sqrt(HD). rope: fp16 [token][cos of 16 * HD | sin of 16 * HD], or none.
// out: queries [head][q / 8][d / 16][q % 8][16], keys [head][k / 8][d / 16][pair][k % 8][2]
template <int HD, bool KEY> sycl::event turn(sycl::queue& q, const half* y, const float* bias, const float* w, const half* rope, int S, half* out) {
    constexpr int D = VH * HD; if (S % 8) throw std::runtime_error("the number of tokens must be a multiple of 8");
    return launch<1, 0>(q, size_t(S) / 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t g = it.get_global_linear_id(), plane = size_t(S) * HD; es::simd<uint32_t, HD / 2> i(0u, 1u), step = (i >> 3) * 256u, in = i & 7u;
        for (int t = 0; t < 8; t++) { const size_t row = (g * 8 + t) * D; const half* Y = y + row; es::simd<float, 64> sum = 0.0f; for (int c = 0; c < D; c += 64) { es::simd<float, 64> v = es::convert<float>(loadh<64>(Y + c)) + loadf<64>(bias + c); sum += v * v; }
            es::simd<float, 1> m = es::reduce<float>(sum, std::plus<>()) * (1.0f / D) + 1e-6f; m = es::rsqrt(m); const float r = m[0]; const es::simd<uint32_t, HD / 2> at = KEY ? es::simd<uint32_t, HD / 2>(step + in * 32u + uint32_t(t) * 4u) : es::simd<uint32_t, HD / 2>(step + uint32_t(t) * 32u + in * 4u);
            for (int h = 0; h < VH; h++) { es::simd<float, HD> v;
#pragma unroll
                for (int c = 0; c < HD; c += 32) { es::simd<float, 32> x = es::convert<float>(loadh<32>(Y + h * HD + c)) + loadf<32>(bias + h * HD + c); x *= r; v.template select<32, 1>(c) = x * loadf<32>(w + h * HD + c); }
                if (rope) { const half* R = rope + row + h * (HD / 2); es::simd<float, HD / 2> co = es::convert<float>(loadh<HD / 2>(R)), si = es::convert<float>(loadh<HD / 2>(R + D / 2)), a = v.template select<HD / 2, 1>(0), b = v.template select<HD / 2, 1>(HD / 2); v.template select<HD / 2, 1>(0) = a * co - b * si; v.template select<HD / 2, 1>(HD / 2) = b * co + a * si; }
                es::simd<half, HD> o = es::convert<half>(v); put32<HD / 2>(reinterpret_cast<uint32_t*>(out + h * plane + g * 8 * HD), at, es::simd<uint32_t, HD / 2>(o.template bit_cast_view<uint32_t>())); } } });
}
// Values, bf16 [head][k / 16][c / 8][pair of keys][c % 8][2]
template <int HD> sycl::event values(sycl::queue& q, const half* y, const float* bias, int S, bf16* out) {
    constexpr int D = VH * HD; if (S % 16) throw std::runtime_error("the number of keys must be a multiple of 16");
    return launch<1, 0>(q, size_t(S) / 16, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t g = it.get_global_linear_id(), plane = size_t(S) * HD; es::simd<uint32_t, 64> i(0u, 1u), at = (i >> 3) * 256u + (i & 7u) * 4u;
        for (int h = 0; h < VH; h++) for (int p = 0; p < 8; p++) { es::simd<bf16, HD * 2> z;
#pragma unroll
            for (int k = 0; k < 2; k++) {
#pragma unroll
                for (int c = 0; c < HD; c += 64) { es::simd<float, 64> v = es::convert<float>(loadh<64>(y + (g * 16 + p * 2 + k) * D + h * HD + c)) + loadf<64>(bias + h * HD + c); z.template select<64, 2>(c * 2 + k) = es::convert<bf16>(v); } }
            auto d = z.template bit_cast_view<uint32_t>(); uint32_t* to = reinterpret_cast<uint32_t*>(out + h * plane + g * 16 * HD);
#pragma unroll
            for (int c = 0; c < HD; c += 64) scatter64(to, es::simd<uint32_t, 64>(at + uint32_t(p * 32 + c * 32)), es::simd<uint32_t, 64>(d.template select<64, 1>(c))); } });
}
// One work-group: 64 queries of one head over all KS keys (a multiple of 128, of which n count), 128 at a time, as in kernels_moss.hpp's attention: 32 threads score 32 queries
// against 8 keys each, then sum the values. With 128 channels each thread sums 8 of them; with 64, two threads share 8 channels and take half of the keys each.
// gate: [token][head] before the curve 2 / (1 + exp(-g)). out: fp16 [token][32 * HD]. QS is a multiple of 64.
template <int HD> sycl::event attend(sycl::queue& q, const half* qs, const half* ks, const bf16* vs, const float* gate, int QS, int KS, int n, half* out) {
    static_assert(HD == 64 || HD == 128); if (QS % 64 || KS % 128 || n > KS || n < 1) throw std::runtime_error("attention over this many tokens has no kernel"); const int B = QS / 64;
    return launch<32, kAttSlm>(q, size_t(VH) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<kAttSlm>(); constexpr int DS = HD / 16, SHARE = 128 / HD;
        const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()), h = g / B, q0 = g % B * 64, part = me >> 4, mine = me & 15, ch = mine % (HD / 8), own = mine / (HD / 8);
        const half *Q = qs + size_t(h) * QS * HD + size_t(q0) * HD, *K = ks + size_t(h) * KS * HD + size_t(mine) * 8 * HD; const bf16* V = vs + size_t(h) * KS * HD + ch * 128;
#pragma unroll
        for (int i = 0; i < HD / 64; i++) { es::simd<uint32_t, 64> a = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(Q + (me * (HD / 64) + i) * 128)); es::slm_block_store<uint32_t, 64>((me * (HD / 64) + i) * 256, a); }
        es::barrier();
        es::simd<float, 256> acc = 0.0f; es::simd<float, 32> S = 0.0f, best = -1e30f;
        for (int st = 0; st < KS / 128; st++) {
            { es::simd<float, 256> s = 0.0f;  // [8 queries][query][key]
#pragma unroll
            for (int d = 0; d < DS; d++) { es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(K + size_t(st) * 128 * HD + d * 128)); es::simd<half, 128> kk = raw.template bit_cast_view<half>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> qr = es::slm_block_load<uint32_t, 64>(((part * 4 + b) * DS + d) * 256); s.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(s.template select<64, 1>(b * 64)), kk, es::simd<half, 128>(qr.template bit_cast_view<half>())); } }
            const int k0 = st * 128 + mine * 8;
            if (k0 + 8 > n) { es::simd<int, 8> at(k0, 1); es::simd_mask<8> past = at >= n;
#pragma unroll
                for (int r = 0; r < 32; r++) s.template select<8, 1>(r * 8).merge(-1e30f, past); }
            es::simd<float, 32> top;
#pragma unroll
            for (int r = 0; r < 32; r++) top[r] = es::hmax<float>(es::simd<float, 8>(s.template select<8, 1>(r * 8)));
            es::slm_block_store<float, 32>(32768 + me * 128, top); es::barrier(); top = best;
#pragma unroll
            for (int k = 0; k < 16; k++) top = es::max(top, es::slm_block_load<float, 32>(32768 + (part * 16 + k) * 128));
            es::simd<float, 32> less = es::exp(es::max(es::simd<float, 32>(best - top), es::simd<float, 32>(-86.0f))); S *= less; best = top;
#pragma unroll
            for (int r = 0; r < 32; r++) { const float f = less[r], o = top[r]; acc.template select<8, 1>(r * 8) *= f; s.template select<8, 1>(r * 8) -= o; }
#pragma unroll
            for (int b = 0; b < 4; b++) { es::simd<float, 64> e = s.template select<64, 1>(b * 64); es::simd_mask<64> low = e < -86.0f; e = es::exp(es::max(e, es::simd<float, 64>(-86.0f))); e.merge(0.0f, low);
#pragma unroll
                for (int r = 0; r < 8; r++) S[b * 8 + r] += es::reduce<float>(es::simd<float, 8>(e.template select<8, 1>(r * 8)), std::plus<>());
                es::simd<bf16, 64> z = es::convert<bf16>(e); es::simd<uint32_t, 32> i(0u, 1u), put = (i >> 2) * 32u + (i & 3u) * 4u; es::slm_scatter<uint32_t, 32>(es::simd<uint32_t, 32>(put + uint32_t(16384 + ((part * 4 + b) * 8 + (mine >> 1)) * 256 + (mine & 1) * 16 + (st >> 20))), es::simd<uint32_t, 32>(z.template bit_cast_view<uint32_t>())); } }
            es::barrier();
#pragma unroll
            for (int j = 0; j < 8 / SHARE; j++) { const int k = own * (8 / SHARE) + j; es::simd<uint32_t, 64> raw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(V + (size_t(st) * 8 + k) * 16 * HD)); es::simd<bf16, 128> vv = raw.template bit_cast_view<bf16>();
#pragma unroll
                for (int b = 0; b < 4; b++) { es::simd<uint32_t, 64> wr = es::slm_block_load<uint32_t, 64>(16384 + ((part * 4 + b) * 8 + k) * 256); acc.template select<64, 1>(b * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(b * 64)), vv, es::simd<bf16, 128>(wr.template bit_cast_view<bf16>())); } }
            es::barrier();
        }
        es::slm_block_store<float, 32>(36864 + me * 128, S);
        if constexpr (SHARE == 2) {
#pragma unroll
            for (int b = 0; b < 4; b++) es::slm_block_store<float, 64>(me * 1024 + b * 256, es::simd<float, 64>(acc.template select<64, 1>(b * 64))); }
        es::barrier(); S = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; k++) S += es::slm_block_load<float, 32>(36864 + (part * 16 + k) * 128);
        if constexpr (SHARE == 2) { if (own) return;
#pragma unroll
            for (int b = 0; b < 4; b++) acc.template select<64, 1>(b * 64) += es::slm_block_load<float, 64>((me + 8) * 1024 + b * 256); }
        es::simd<float, 32> one = es::inv(S), gl; const size_t t0 = size_t(q0 + part * 32);
#pragma unroll
        for (int r = 0; r < 32; r++) gl[r] = loadf<1>(gate + (t0 + r) * VH + h)[0];
        gl = es::exp(es::max(es::min(es::simd<float, 32>(-gl), es::simd<float, 32>(80.0f)), es::simd<float, 32>(-80.0f))) + 1.0f; one *= es::inv(gl) * 2.0f; half* to = out + t0 * VH * HD + h * HD + ch * 8;
#pragma unroll
        for (int r = 0; r < 32; r++) { const float f = one[r]; es::simd<float, 8> v = acc.template select<8, 1>(r * 8) * f; es::simd<half, 8> o = es::convert<half>(v); es::block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(to + size_t(r) * VH * HD), es::simd<uint32_t, 4>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
    });
}
} // namespace b4a::video
