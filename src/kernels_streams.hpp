// Two hidden streams instead of one (manifold-constrained hyper-connections), as SenseNova-Loop has them. Before each half of a layer a
// router of 8 outputs reads both streams, and says how to blend them into the half's input and how the streams and its output y mix after it:
//   x = s0 a + s1 b,   a' = m a + n b + p y,   b' = (1 - m) a + (1 - n) b + r y
// The 2x2 mix is what 20 rounds of Sinkhorn normalization make of four of the outputs. Here it is computed directly (idea: blueswhen).
// Reference: modeling_sensenova_loop.py (SenseNova, Apache-2.0).
#pragma once
#include "kernels_mixed.hpp"

namespace b4a { namespace streams {
struct Mix { float m, n, p, r; };  // for one token: what to do with a half's output
inline float sig(float x) { return 1 / (1 + sycl::exp(-x)); }
inline float softplus(float x) { return sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x))); }
inline Mix mix_of(const float* l) {  // from all 8 outputs
    const float d0 = l[4] - l[5], d1 = l[6] - l[7], r = d0 - d1, s = 0.5f * (softplus(-d1) - softplus(-d0) + softplus(d1) - softplus(d0));
    const float u = 2 / (sycl::exp(sycl::fmin(sycl::fabs(s), 80.0f)) + 1), h = sycl::exp(sycl::fmin(0.5f * sycl::fabs(r), 80.0f)), w = h > 1 ? -sycl::expm1(38 * sycl::log1p(-2 / (h + 1))) : 1.0f, d = u + w - u * w;
    const float t = d > 1e-30f ? sycl::log((2 - d) / d) : 69.0f, z = s < 0 ? -t : t; return {sig(z + 0.5f * r), sig(z - 0.5f * r), 2 * sig(l[2]), 2 * sig(l[3])};
}
// The input of half a layer for n tokens, normalized and as int8. s: K values of stream a and K of b for each token. If `one` is given both
// start as one + y (y may be null); otherwise y is first mixed in as c says. Leaves the router's new mix in c. nf, if given, gets floats.
template <int K> void route(sycl::queue& q, int n, const float* one, const float* y, float* s, Mix* c, const float* w, const float* bias, const float* scale, float eps, ActM o, float* nf) {
    static_assert(K == 4096); constexpr int P = K / 128;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * P * 16, P * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), at = g * 128; const size_t t = it.get_group_linear_id(); float *pa = s + t * 2 * K + at, *pb = pa + K, a[8], b[8], v[8], sum[9];
        auto put = [&](float* p, float x) { sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), x); };
        auto& all = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[9 * P]>(it.get_group()); const Mix m = c[t];
        _Pragma("unroll") for (int r = 0; r < 8; r++) {
            const float z = y ? blk1(sg, y + t * K + at + r * 16) : 0.0f; if (one) a[r] = b[r] = blk1(sg, one + t * K + at + r * 16) + z;
            else { const float x0 = blk1(sg, pa + r * 16), x1 = blk1(sg, pb + r * 16); a[r] = m.m * x0 + m.n * x1 + m.p * z; b[r] = (1 - m.m) * x0 + (1 - m.n) * x1 + m.r * z; } put(pa + r * 16, a[r]); put(pb + r * 16, b[r]); }
        sum[8] = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) sum[8] += a[r] * a[r] + b[r] * b[r];
        _Pragma("unroll") for (int k = 0; k < 8; k++) { sum[k] = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) sum[k] += blk1(sg, w + k * 2 * K + at + r * 16) * a[r] + blk1(sg, w + k * 2 * K + K + at + r * 16) * b[r]; }
        _Pragma("unroll") for (int k = 0; k < 9; k++) { const float x = sycl::reduce_over_group(sg, sum[k], sycl::plus<float>()); if (ln == 0) all[k * P + g] = x; } sycl::group_barrier(it.get_group());
        float l[9]; _Pragma("unroll") for (int k = 0; k < 9; k++) { float x = 0; for (int j = ln; j < P; j += 16) x += all[k * P + j]; l[k] = sycl::reduce_over_group(sg, x, sycl::plus<float>()); }
        const float f = sycl::rsqrt(l[8] / (2 * K) + 1e-6f); _Pragma("unroll") for (int k = 0; k < 8; k++) l[k] = l[k] * f + bias[k];
        const float s0 = sig(l[0]), s1 = sig(l[1]); float x2 = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] = s0 * a[r] + s1 * b[r]; x2 += v[r] * v[r]; }
        const float e = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), x2, sycl::plus<float>()) / K + eps);
        _Pragma("unroll") for (int r = 0; r < 8; r++) { v[r] *= e * blk1(sg, scale + at + r * 16); if (nf) put(nf + t * K + at + r * 16, v[r]); }
        m_quant<K>(sg, ln, v, t, g, o); if (g == 0 && ln == 0) c[t] = mix_of(l);
    });
}
// The mean of the streams: with y, after mixing it in as c says (the parts of a and b always add up to one).
template <int K> void mean(sycl::queue& q, int n, const float* s, const float* y, const Mix* c, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * K, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t i = it.get_group_linear_id() * 16, t = i / K; const float* a = s + t * 2 * K + i % K; float v = blk1(sg, a) + blk1(sg, a + K);
        if (y) v += (c[t].p + c[t].r) * blk1(sg, y + i); sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(out + i), 0.5f * v); });
}
}} // namespace b4a::streams
