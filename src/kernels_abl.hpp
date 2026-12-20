// Fused single-token MoE for Xe-HPG: two kernels per layer.
//   moe_gate_up: 8 experts x 512 rows; gate and up dot products, SiLU(gate) * up, int8 quantization
//   moe_down:    2048 rows; down dot products over all 8 experts, weighted and summed
#pragma once
#include "../src/iq_formats.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>

namespace b4a::v1 {
using sycl::half;

// int8 activations, lane-interleaved to match the weight planes so they can be block-read.
//   q: word k of sub-block (lane, i) sits at [(i * 8 + k) * 16 + lane];  d: scale at [i * 16 + lane]
struct ActQ8 { uint32_t* q; float* d; };

template <class T, int N> inline sycl::vec<T, N> blk(const sycl::sub_group& sg, const T* p) {
    return sg.load<N>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p));
}
template <class T> inline T blk1(const sycl::sub_group& sg, const T* p) {
    return sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p));
}
inline int dp4(uint32_t a, uint32_t b, int c) { return sycl::ext::oneapi::dot_acc(int32_t(a), int32_t(b), c); }

// Negate the bytes of v whose bit is set in nibble n. Every magnitude is >= 4, so +1 never carries.
inline uint32_t apply_sign(uint32_t v, uint32_t n) {
    uint32_t m = (n * 0x00204081u) & 0x01010101u;
    return (v ^ ((m << 8) - m)) + m;
}

// Dot product of one lane's share of a row. BAKED selects the pre-signed codebook (IQ3 only).
template <Fmt F, int K, int BAKED>
inline float row_dot(const sycl::sub_group& sg, int ln, const uint8_t* row, const uint32_t* tab, const sycl::vec<uint32_t, 8>* x, const float* xd) {
    constexpr int I = K / 512, W = Tr<F>::idx_words;
    const uint8_t* hp = row + off_hi<F>(K); const uint8_t* sp = row + off_sc<F>(K);
    uint32_t hi = 0, sc = 0;
    if constexpr (I == 4) {
        if constexpr (Tr<F>::hi_bytes) hi = blk1(sg, reinterpret_cast<const uint32_t*>(hp));
        if constexpr (Tr<F>::sc_bits == 8) sc = blk1(sg, reinterpret_cast<const uint32_t*>(sp));
        if constexpr (Tr<F>::sc_bits == 4) sc = reinterpret_cast<const uint16_t*>(sp)[ln];
    } else {
        if constexpr (Tr<F>::hi_bytes) hi = hp[ln];
        if constexpr (Tr<F>::sc_bits == 8) sc = sp[ln];
        if constexpr (Tr<F>::sc_bits == 4) sc = uint32_t(sp[ln >> 1]) >> (4 * (ln & 1));
    }
    const float d = float(reinterpret_cast<const half*>(row + off_d<F>(K))[ln * I >> 3]);
    const auto* pl = reinterpret_cast<const uint32_t*>(row);
    float acc = 0;
    _Pragma("unroll") for (int i = 0; i < I; i++) {
        uint32_t q[2], s;
        if constexpr (W == 2) { auto v = blk<uint32_t, 2>(sg, pl + i * 48); q[0] = v[0]; q[1] = v[1]; s = blk1(sg, pl + i * 48 + 32); }
        else { auto v = blk<uint32_t, 2>(sg, pl + i * 32); q[0] = v[0]; s = v[1]; }
        const uint32_t h = hi >> (8 * i);
        uint32_t spare = 0;
        if constexpr (Tr<F>::ksign) {  // rebuild each byte's 8th sign bit as the parity of the other 7
            spare = (s >> 7) & 0x01010101u; s &= 0x7F7F7F7Fu;
            uint32_t p = s ^ (s >> 4); p ^= p >> 2; p ^= p >> 1; s |= (p & 0x01010101u) << 7;
        }
        int a0 = 0, a1 = 0;
        if constexpr (!Tr<F>::wide) {
            _Pragma("unroll") for (int k = 0; k < 8; k++) {
                uint32_t ix = (q[k >> 2] >> (8 * (k & 3))) & 255u;
                if constexpr (F == Fmt::IQ3_S) ix |= ((h >> k) & 1u) << 8;
                const uint32_t n = (s >> (4 * k)) & 15u;
                uint32_t w; if constexpr (BAKED == 1) w = tab[ix << 4 | n]; else if constexpr (BAKED == 2) w = apply_sign(ix * 0x00010101u + 0x04040404u, n); else if constexpr (BAKED == 3) w = tab[ix]; else if constexpr (BAKED == 4) w = ix ^ n; else w = apply_sign(tab[ix], n);
                a0 = dp4(w, x[i][k], a0);
            }
        } else {
            _Pragma("unroll") for (int l = 0; l < 4; l++) {
                uint32_t ix = (q[0] >> (8 * l)) & 255u;
                if constexpr (F == Fmt::IQ2_S) ix |= ((h >> (2 * l)) & 3u) << 8;
                if constexpr (F == Fmt::IQ2_XS) ix |= ((spare >> (8 * l)) & 1u) << 8;
                const auto g = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(tab)[ix];
                int& a = (Tr<F>::sc_bits == 8 && l >= 2) ? a1 : a0;
                a = dp4(apply_sign(g[0], (s >> (8 * l)) & 15u), x[i][2 * l], a);
                a = dp4(apply_sign(g[1], (s >> (8 * l + 4)) & 15u), x[i][2 * l + 1], a);
            }
        }
        float t;
        if constexpr (F == Fmt::IQ3_S) t = float(a0) * float(1 + 2 * ((sc >> (4 * i)) & 15u));
        else if constexpr (Tr<F>::sc_bits == 8) { const uint32_t c = sc >> (8 * i); t = (float(a0) * (0.5f + float(c & 15u)) + float(a1) * (0.5f + float((c >> 4) & 15u))) * 0.25f; }
        else { const uint32_t c = (spare * 0x01020408u) >> 24 & 15u; t = float(a0) * (0.5f + float(c)) * (Tr<F>::wide ? 0.25f : 0.5f); }
        acc += t * xd[i];
    }
    return acc * d;
}

struct MoeBlob { int gu_rb, dn_rb; size_t up_off, dn_off, bytes; };
template <Fmt G, Fmt D> constexpr MoeBlob moe_blob() {
    size_t g = size_t(512) * row_bytes<G>(2048), d = size_t(2048) * row_bytes<D>(512);
    return {row_bytes<G>(2048), row_bytes<D>(512), g, 2 * g, (2 * g + d + 63) & ~size_t(63)};
}

// experts: 256 pointers (VRAM or host USM). ids: the 8 chosen experts. out: K=512 activations, one per expert.
// One sub-group per output row, 32 rows per work-group: 4096 hardware threads, exactly one per A770 thread.
template <Fmt G, int BAKED>
sycl::event moe_gate_up(sycl::queue& q, const uint8_t* const* experts, const int* ids, ActQ8 x, ActQ8 out, const uint32_t* tab) {
    return q.parallel_for(sycl::nd_range<1>(8 * 512 * 16, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), r = sg.get_group_linear_id();
        const int wg = it.get_group_linear_id(), e = wg >> 4, b = wg & 15;
        constexpr int rb = row_bytes<G>(2048);
        const uint8_t* gp = experts[ids[e]] + size_t(b * 32 + r) * rb;
        sycl::vec<uint32_t, 8> xv[4]; float xd[4];
        _Pragma("unroll") for (int i = 0; i < 4; i++) { xv[i] = blk<uint32_t, 8>(sg, x.q + i * 128); xd[i] = blk1(sg, x.d + i * 16); }
        const float g = sycl::reduce_over_group(sg, row_dot<G, 2048, BAKED>(sg, ln, gp, tab, xv, xd), sycl::plus<float>());
        const float u = sycl::reduce_over_group(sg, row_dot<G, 2048, BAKED>(sg, ln, gp + size_t(512) * rb, tab, xv, xd), sycl::plus<float>());
        const float v = g / (1.0f + sycl::exp(-g)) * u;
        const float mx = sycl::reduce_over_group(it.get_group(), sycl::fabs(v), sycl::maximum<float>());
        const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        if (ln == 0) {
            reinterpret_cast<int8_t*>(out.q + e * 128 + (r >> 2) * 16 + b)[r & 3] = int8_t(sycl::rint(v * inv));
            if (r == 0) out.d[e * 16 + b] = mx * (1.0f / 127.0f);
        }
    });
}

template <Fmt G, int BAKED>
sycl::event moe_gate_up_2t(sycl::queue& q, const uint8_t* const* experts, const int* ids, ActQ8 x, ActQ8 out, const uint32_t* tab) {
    return q.parallel_for(sycl::nd_range<1>(8 * 1024 * 16, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), t = sg.get_group_linear_id(), r = t & 31, up = t >> 5;
        const int wg = it.get_group_linear_id(), e = wg >> 4, b = wg & 15; constexpr int rb = row_bytes<G>(2048);
        auto slm = sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
        const uint8_t* p = experts[ids[e]] + size_t(up * 512 + b * 32 + r) * rb; sycl::vec<uint32_t, 8> xv[4]; float xd[4];
        _Pragma("unroll") for (int i = 0; i < 4; i++) { xv[i] = blk<uint32_t, 8>(sg, x.q + i * 128); xd[i] = blk1(sg, x.d + i * 16); }
        const float g = sycl::reduce_over_group(sg, row_dot<G, 2048, BAKED>(sg, ln, p, tab, xv, xd), sycl::plus<float>());
        if (ln == 0) (*slm)[t] = g; sycl::group_barrier(it.get_group());
        if (t < 2) { float a = (*slm)[t * 16 + ln], c = (*slm)[32 + t * 16 + ln]; (*slm)[t * 16 + ln] = a / (1.0f + sycl::exp(-a)) * c; }
        sycl::group_barrier(it.get_group());
        if (t == 0) { float v0 = (*slm)[ln], v1 = (*slm)[16 + ln]; float mx = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>()), inv = mx > 0 ? 127.0f / mx : 0.0f;
            auto* o = out.q + e * 128; reinterpret_cast<int8_t*>(o + (ln >> 2) * 16 + b)[ln & 3] = int8_t(sycl::rint(v0 * inv)); reinterpret_cast<int8_t*>(o + (4 + (ln >> 2)) * 16 + b)[ln & 3] = int8_t(sycl::rint(v1 * inv));
            if (ln == 0) out.d[e * 16 + b] = mx * (1.0f / 127.0f); }
    });
}
} // namespace
