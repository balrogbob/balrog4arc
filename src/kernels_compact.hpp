// The experts of Qwen4 35B "Compact" (Strata): 2048 -> 2 x 512 -> 2048 in four formats, from 1.8 to 4.2 bits a weight, mixed within every layer. The lowest bits
// of an expert's entry in the pointer table say which it has. Their matrices were quantized after a Hadamard transform of every 128 columns, so their inputs
// want the same: y = down . H(silu(gate . H x) * (up . H x) / s), with 512 scales s at the expert's beginning.
// Reference for the arithmetic: Strata's engine/src/q4lite (MIT). The kernels are our own.
#pragma once
#include "compact_format.hpp"
#include "kernels_wide.hpp"

namespace b4a::compact {
constexpr int E = 2048, FF = 512, U = 8; using wide::a4;
// The orthonormal transform of 128 values: 8 rows of a sub-group of 16, or one ESIMD vector.
inline void fold128(const sycl::sub_group& sg, float* v) {
    _Pragma("unroll") for (int h = 1; h < 8; h *= 2) _Pragma("unroll") for (int r = 0; r < 8; r++) if (!(r & h)) { const float a = v[r], b = v[r + h]; v[r] = a + b; v[r + h] = a - b; }
    const int ln = sg.get_local_linear_id(); _Pragma("unroll") for (int m = 1; m < 16; m *= 2) _Pragma("unroll") for (int r = 0; r < 8; r++) { const float o = sycl::permute_group_by_xor(sg, v[r], m); v[r] = ln & m ? o - v[r] : v[r] + o; }
    _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= 0.08838834764831845f;
}
B4A_ESIMD void fold128(es::simd<float, 128>& v) {
#pragma unroll
    for (int c = 0; c < 2; c++) { es::simd<float, 64> x = v.template select<64, 1>(c * 64);
#pragma unroll
        for (int s = 0; s < 6; s++) { es::simd<float, 32> a = x.template select<32, 2>(0), b = x.template select<32, 2>(1); x.template select<32, 1>(0) = a + b; x.template select<32, 1>(32) = a - b; }  // see hadamard512
        v.template select<64, 1>(c * 64) = x; }
    es::simd<float, 64> a = v.template select<64, 1>(0), b = v.template select<64, 1>(64); v.template select<64, 1>(0) = (a + b) * 0.08838834764831845f; v.template select<64, 1>(64) = (a - b) * 0.08838834764831845f;
}
// What a layer's experts read, for n tokens: transformed, as bytes.
inline void input(sycl::queue& q, int n, const float* x, ActM o) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, x + g * 128 + r * 16);
        fold128(sg, v); m_quant<E, false>(sg, int(sg.get_local_linear_id()), v, g / (E / 128), int(g % (E / 128)), o); });
}
B4A_ESIMD const uint8_t* expert_at(const uint8_t* const* experts, const int* ids, int slot, int& kind) {
    es::simd<int, 1> id = es::block_load<int, 1>(ids + slot, a4); es::simd<uint32_t, 2> p = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(experts + int(id[0])), a4); const uint32_t lo = p[0]; kind = int(lo & 7); return reinterpret_cast<const uint8_t*>(uint64_t(lo & ~7u) | uint64_t(uint32_t(p[1])) << 32); }

// ---- A few tokens. A slot is one of a token's 8 experts; x holds the tokens, o the slots, each 8 together as the matrix unit reads them.
// A work-group makes 128 values of one slot: 8 x 16 rows of gate, as many of up, and Q threads for each of these share the columns.
template <int T> void gate_up(sycl::queue& q, const uint8_t* const* experts, const int* ids, ActM x, ActM o, const void* tab) {
    constexpr int Q = T == 1 ? 2 : 1, WG = 16 * Q, B = FF / 128; static_assert(T <= 8);
    q.parallel_for(sycl::nd_range<1>(size_t(T) * U * B * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<WG * 64>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), slot = g / B, b = g % B, t = slot / U, row = me / Q, p = me % Q, r = (row < 8 ? 0 : 32) + b * 8 + row % 8; int kind; const uint8_t* w = expert_at(experts, ids, slot, kind); F16 acc;
        auto run = [&]<MFmt F>() SYCL_ESIMD_FUNCTION { acc = wide::rows_by_one<F, false>(tab, w + SCALES + size_t(r) * 8 * m_unit<F>(), x, t, p * 8 / Q, (p + 1) * 8 / Q); };
        if (kind == 0) run.template operator()<MFmt::S1_K>(); else if (kind == 1) run.template operator()<MFmt::S2_E>(); else if (kind == 2) run.template operator()<MFmt::S3_K>(); else run.template operator()<MFmt::S4_K>();
        es::slm_block_store<float, 16>(me * 64, acc); es::barrier(); if (me) return; es::simd<float, 128> v; es::simd<uint32_t, 64> raw = ld<64>(w + b * 256); es::simd<half, 128> sh = raw.template bit_cast_view<half>(); es::simd<float, 128> s = es::convert<float>(sh);
#pragma unroll
        for (int h = 0; h < 8; h++) { F16 a = 0.0f, u = 0.0f;
#pragma unroll
            for (int i = 0; i < Q; i++) { a += es::slm_block_load<float, 16>((h * Q + i) * 64); u += es::slm_block_load<float, 16>(((h + 8) * Q + i) * 64); }
            v.template select<16, 1>(h * 16) = a * u * es::inv(F16(es::exp(F16(-a)) + 1.0f)); }
        v *= es::inv(s); fold128(v); const float mx = es::hmax<float>(es::simd<float, 128>(es::abs(v))), inv = mx > 0 ? 127.0f / mx : 0.0f; const size_t to = size_t(slot / 8); const int e = slot % 8;
#pragma unroll
        for (int c = 0; c < 4; c++) { es::simd<int, 32> z = es::convert<int>(es::rnde<float, 32>(es::simd<float, 32>(v.template select<32, 1>(c * 32) * inv))); es::block_store<int8_t, 32>(o.q + to * FF * 8 + (b * 4 + c) * 256 + e * 32, es::simd<int8_t, 32>(es::convert<int8_t>(z)), a4); }
        es::block_store<float, 1>(o.d + to * (FF / 16) + b * 8 + e, es::simd<float, 1>(mx * (1.0f / 127.0f)), a4);
    });
}
// y = the experts' outputs, weighted and added. A thread makes 32 rows of one slot.
template <int T> void down(sycl::queue& q, const uint8_t* const* experts, const int* ids, const float* wt, ActM x, float* y, const void* tab) {
    constexpr int PARTS = 4, WG = U * PARTS, G = E / 32 / PARTS;
    q.parallel_for(sycl::nd_range<1>(size_t(T) * G * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<WG * 128>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), t = g / G, s = me % U, slot = t * U + s, r = (g % G * PARTS + me / U) * 2; int kind; const uint8_t* w = expert_at(experts, ids, slot, kind); const ActM in{x.q + size_t(slot / 8) * FF * 8, x.d + size_t(slot / 8) * (FF / 16), nullptr}; es::simd<float, 32> acc;
        auto run = [&]<MFmt A, MFmt F>() SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int i = 0; i < 2; i++) acc.template select<16, 1>(i * 16) = wide::rows_by_one<F, false>(tab, w + down_at<A>() + size_t(r + i) * 2 * m_unit<F>(), in, slot % 8, 0, 2); };
        if (kind == 0) run.template operator()<MFmt::S1_K, MFmt::S1_K>(); else if (kind == 1) run.template operator()<MFmt::S2_E, MFmt::S2_E>(); else if (kind == 2) run.template operator()<MFmt::S3_K, MFmt::S4_K>(); else run.template operator()<MFmt::S4_K, MFmt::S4_K>();
        es::simd<float, 1> gain = es::block_load<float, 1>(wt + slot, a4); acc *= float(gain[0]); es::slm_block_store<float, 32>(me * 128, acc); es::barrier(); if (s) return;
#pragma unroll
        for (int i = 1; i < U; i++) acc += es::slm_block_load<float, 32>((me + i) * 128);
        es::block_store<float, 32>(y + size_t(t) * E + r * 16, acc, a4);
    });
}

// ---- A prompt, as in kernels_wide.hpp: jobs of 16 entries (token * U + slot) with the same expert, and all jobs of a launch with experts in one format.
// Job::at points behind the scales. Between the two matrices: v [entry][FF] is silu(gate) * up.
inline void between(sycl::queue& q, const wide::Job* jobs, int nj, const half* v, ActM o) {
    constexpr int B = FF / 128; q.parallel_for(sycl::nd_range<1>(size_t(nj) * 16 * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), i = id / B; const int b = int(id % B); const wide::Job j = jobs[i / 16]; const size_t e = size_t(j.first) + i % 16;
        const half *from = v + e * FF + b * 128, *s = reinterpret_cast<const half*>(j.at - SCALES) + b * 128; float x[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) x[r] = float(blk1(sg, from + r * 16)) / float(blk1(sg, s + r * 16)); fold128(sg, x); m_quant<FF, false>(sg, int(sg.get_local_linear_id()), x, e, b, o); });
}
// out: [token * U + slot][E], weighted. A thread makes 64 rows for the 16 entries of a job. at: where the matrix is, from Job::at.
template <MFmt F> void down_batch(sycl::queue& q, const wide::Job* jobs, int nj, const uint32_t* ent, const float* wt, size_t at, ActM x, half* out, const void* tab) {
    constexpr int G = E / 64; q.parallel_for(sycl::nd_range<1>(size_t(nj) * G, G), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const wide::Job j = wide::load_job(jobs + it.get_group_linear_id()); const int r0 = int(it.get_local_linear_id()) * 4; U16 en = ld<16>(ent + j.first); F16 gain;
#pragma unroll
        for (int e = 0; e < 16; e++) gain.template select<1, 1>(e) = es::block_load<float, 1>(wt + uint32_t(en[e]), a4);
        for (int r = r0; r < r0 + 4; r++) { es::simd<float, 256> acc = 0.0f; m_product<F, 8, 2, false>(tab, j.at + at + size_t(r) * 2 * m_unit<F>(), x.q + size_t(j.first) * FF, x.d + size_t(j.first) * (FF / 128), nullptr, size_t(FF), 0, 2, acc);
#pragma unroll
            for (int e = 0; e < 16; e++) { F16 b = acc.template select<16, 1>(e * 16) * float(gain[e]); es::block_store<half, 16>(out + size_t(uint32_t(en[e])) * E + r * 16, es::simd<half, 16>(es::convert<half>(b)), a4); } }
    });
}
} // namespace b4a::compact
