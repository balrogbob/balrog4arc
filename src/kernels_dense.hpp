// Single-token dense matrix-vector products for Xe-HPG: y[N] = W[N, K] * x[K].
#pragma once
#include "dense_formats.hpp"
#include "kernels_moe.hpp"
#include <stdexcept>

namespace b4a {

// int8 activations for a given K, lane-interleaved like the weights. For K = 256 lanes 8-15 repeat lanes 0-7.
//   q: word k of sub-block i at (i*8 + k)*16 + lane;  d: scale at i*16 + lane
//   s: at i*16 + lane, sum of the first 16 values in the low half and of the last 16 in the high half
struct ActK { uint32_t* q; float* d; uint32_t* s; ActK at(int token, int K) const { return {q + token * (K / 4), d + token * (K / 32), s + token * (K / 32)}; } };

template <int K> sycl::event quantize_act(sycl::queue& q, const float* x, ActK o) {
    constexpr int I = sub_per_lane(K), SB = K / 32;
    return q.parallel_for(sycl::nd_range<1>(SB * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), sb = it.get_group_linear_id(), lane = sb / I, i = sb % I;
        const float a = x[sb * 32 + ln], b = x[sb * 32 + 16 + ln]; const float mx = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>()), inv = mx > 0 ? 127.0f / mx : 0.0f;
        const int qa = int(sycl::rint(a * inv)), qb = int(sycl::rint(b * inv)); const int sa = sycl::reduce_over_group(sg, qa, sycl::plus<int>()), sc = sycl::reduce_over_group(sg, qb, sycl::plus<int>());
        const uint32_t sh = 8 * (ln & 3);
        uint32_t wa = uint32_t(qa & 255) << sh, wb = uint32_t(qb & 255) << sh;
        wa |= sycl::permute_group_by_xor(sg, wa, 1); wa |= sycl::permute_group_by_xor(sg, wa, 2); wb |= sycl::permute_group_by_xor(sg, wb, 1); wb |= sycl::permute_group_by_xor(sg, wb, 2);
        for (int rep = 0; rep < (K == 256 ? 2 : 1); rep++) { const int l = lane + 8 * rep;
            if ((ln & 3) == 0) { o.q[(i * 8 + ln / 4) * 16 + l] = wa; o.q[(i * 8 + 4 + ln / 4) * 16 + l] = wb; }
            if (ln == 0) { o.d[i * 16 + l] = mx * (1.0f / 127.0f); o.s[i * 16 + l] = uint32_t(sa & 0xFFFF) | uint32_t(sc) << 16; } }
    });
}

inline int dp4us(uint32_t a, uint32_t b, int c) { return sycl::ext::oneapi::dot_acc(a, int32_t(b), c); }  // unsigned weights, signed activations

// One lane's contribution from sub-blocks [i0, i0 + n).
template <DFmt F, int K, int n>
inline float dense_dot(const sycl::sub_group& sg, int ln, const uint8_t* row, int i0, const ActK& x, const uint16_t* tab) {
    constexpr int I = sub_per_lane(K), W = DTr<F>::words; static_assert(F == DFmt::Q8_0 || I == 1 || (I >= 4 && I <= 8));
    const auto* pl = reinterpret_cast<const uint32_t*>(row); float acc = 0, amin = 0;
    auto byte_at = [&](size_t off, int i) -> uint32_t { if constexpr (I == 1) return blk1(sg, row + off); else return blk1(sg, reinterpret_cast<const uint32_t*>(row + off) + i / 4 * 16) >> (8 * (i & 3)); };
    _Pragma("unroll") for (int j = 0; j < n; j++) {
        const int i = i0 + j; const uint32_t* p = pl + i * W * 16; const auto xv = blk<uint32_t, 8>(sg, x.q + i * 128); const float xd = blk1(sg, x.d + i * 16);
        int a0 = 0, a1 = 0;
        if constexpr (F == DFmt::Q8_0) {
            const auto w = blk<uint32_t, 8>(sg, p); _Pragma("unroll") for (int k = 0; k < 8; k++) a0 = dp4(w[k], xv[k], a0);
            acc += float(a0) * float(blk1(sg, reinterpret_cast<const half*>(row + off_scale<F>(K)) + i * 16)) * xd;
        } else {
            constexpr int L = F == DFmt::Q3_K ? 2 : 4; const auto w = blk<uint32_t, L>(sg, p);
            const uint32_t sc = byte_at(off_scale<F>(K), i);
            if constexpr (F == DFmt::Q4_K || F == DFmt::Q5_K) {
                uint32_t h = 0; if constexpr (F == DFmt::Q5_K) h = blk1(sg, p + 64);
                _Pragma("unroll") for (int k = 0; k < 4; k++) {
                    uint32_t lo = w[k] & 0x0F0F0F0Fu, hi = (w[k] >> 4) & 0x0F0F0F0Fu;
                    if constexpr (F == DFmt::Q5_K) { lo |= ((h >> k) & 0x01010101u) << 4; hi |= ((h >> (k + 4)) & 0x01010101u) << 4; }
                    a0 = dp4us(lo, xv[k], a0); a0 = dp4us(hi, xv[k + 4], a0); }
                const uint32_t mn = byte_at(off_min<F>(K), i); const uint32_t s = blk1(sg, x.s + i * 16);
                acc += float(a0 * int(sc & 255u)) * xd; amin += float((int(int16_t(s & 0xFFFFu)) + (int32_t(s) >> 16)) * int(mn & 255u)) * xd;
            } else if constexpr (F == DFmt::Q6_K) {
                const auto h = blk<uint32_t, 2>(sg, p + 64);
                _Pragma("unroll") for (int k = 0; k < 4; k++) {
                    a0 = dp4us((w[k] & 0x0F0F0F0Fu) | ((h[0] >> (2 * k)) & 0x03030303u) << 4, xv[k], a0);
                    a1 = dp4us(((w[k] >> 4) & 0x0F0F0F0Fu) | ((h[1] >> (2 * k)) & 0x03030303u) << 4, xv[k + 4], a1); }
                const uint32_t sc1 = byte_at(off_scale<F>(K) + I * 16, i); const uint32_t s = blk1(sg, x.s + i * 16);
                a0 -= 32 * int(int16_t(s & 0xFFFFu)); a1 -= 32 * (int32_t(s) >> 16);
                acc += float(a0 * int(int8_t(sc & 255u)) + a1 * int(int8_t(sc1 & 255u))) * xd;
            } else if constexpr (F == DFmt::Q3_K) {
                const uint32_t h = blk1(sg, p + 32);
                _Pragma("unroll") for (int k = 0; k < 4; k++) {
                    a0 = dp4us(((w[0] >> (2 * k)) & 0x03030303u) | ((h >> k) & 0x01010101u) << 2, xv[k], a0);
                    a1 = dp4us(((w[1] >> (2 * k)) & 0x03030303u) | ((h >> (k + 4)) & 0x01010101u) << 2, xv[k + 4], a1); }
                const uint32_t sc1 = byte_at(off_scale<F>(K) + I * 16, i); const uint32_t s = blk1(sg, x.s + i * 16);
                a0 -= 4 * int(int16_t(s & 0xFFFFu)); a1 -= 4 * (int32_t(s) >> 16);
                acc += float(a0 * int(int8_t(sc & 255u)) + a1 * int(int8_t(sc1 & 255u))) * xd;
            } else {
                _Pragma("unroll") for (int k = 0; k < 8; k++) { const uint32_t b = w[k >> 1] >> (16 * (k & 1)); a0 = dp4(uint32_t(tab[b & 255u]) | uint32_t(tab[(b >> 8) & 255u]) << 16, xv[k], a0); }
                acc += float(a0 * int(int8_t(sc & 255u))) * xd;
            }
        }
    }
    if constexpr (F == DFmt::Q8_0) return acc;
    else if constexpr (DTr<F>::mn) { const half* d = reinterpret_cast<const half*>(row + off_dd<F>(K)) + ((ln * I + i0) >> 3) * 2; return acc * float(d[0]) - amin * float(d[1]); }
    else return acc * float(reinterpret_cast<const half*>(row + off_dd<F>(K))[(ln * I + i0) >> 3]);
}

// The same for T tokens at once: the weights are read and unpacked once. Token t's activations follow token t - 1's.
template <DFmt F, int K, int n, int T>
inline void dense_dot_n(const sycl::sub_group& sg, int ln, const uint8_t* row, int i0, const ActK& x, const uint16_t* tab, float* out) {
    constexpr int I = sub_per_lane(K), W = DTr<F>::words; static_assert(K != 256 && (F == DFmt::Q8_0 || I == 1 || (I >= 4 && I <= 8)));
    constexpr bool sg_w = F == DFmt::Q8_0 || F == DFmt::IQ4_XS, two = F == DFmt::Q6_K || F == DFmt::Q3_K; constexpr int bias = F == DFmt::Q6_K ? 32 : 4;
    const auto* pl = reinterpret_cast<const uint32_t*>(row); float acc[T], amin[T]; _Pragma("unroll") for (int t = 0; t < T; t++) acc[t] = amin[t] = 0;
    auto byte_at = [&](size_t off, int i) -> uint32_t { if constexpr (I == 1) return blk1(sg, row + off); else return blk1(sg, reinterpret_cast<const uint32_t*>(row + off) + i / 4 * 16) >> (8 * (i & 3)); };
    _Pragma("unroll") for (int j = 0; j < n; j++) {
        const int i = i0 + j; const uint32_t* p = pl + i * W * 16; uint32_t u[8]; float f0 = 0, f1 = 0, m0 = 0;
        if constexpr (F == DFmt::Q8_0) { const auto w = blk<uint32_t, 8>(sg, p); _Pragma("unroll") for (int k = 0; k < 8; k++) u[k] = w[k]; f0 = float(blk1(sg, reinterpret_cast<const half*>(row + off_scale<F>(K)) + i * 16)); }
        else {
            constexpr int L = F == DFmt::Q3_K ? 2 : 4; const auto w = blk<uint32_t, L>(sg, p); const uint32_t sc = byte_at(off_scale<F>(K), i);
            if constexpr (F == DFmt::Q4_K || F == DFmt::Q5_K) { uint32_t h = 0; if constexpr (F == DFmt::Q5_K) h = blk1(sg, p + 64);
                _Pragma("unroll") for (int k = 0; k < 4; k++) { u[k] = w[k] & 0x0F0F0F0Fu; u[k + 4] = (w[k] >> 4) & 0x0F0F0F0Fu; if constexpr (F == DFmt::Q5_K) { u[k] |= ((h >> k) & 0x01010101u) << 4; u[k + 4] |= ((h >> (k + 4)) & 0x01010101u) << 4; } }
                f0 = float(int(sc & 255u)); m0 = float(int(byte_at(off_min<F>(K), i) & 255u)); }
            else if constexpr (F == DFmt::Q6_K) { const auto h = blk<uint32_t, 2>(sg, p + 64); _Pragma("unroll") for (int k = 0; k < 4; k++) { u[k] = (w[k] & 0x0F0F0F0Fu) | ((h[0] >> (2 * k)) & 0x03030303u) << 4; u[k + 4] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((h[1] >> (2 * k)) & 0x03030303u) << 4; } }
            else if constexpr (F == DFmt::Q3_K) { const uint32_t h = blk1(sg, p + 32); _Pragma("unroll") for (int k = 0; k < 4; k++) { u[k] = ((w[0] >> (2 * k)) & 0x03030303u) | ((h >> k) & 0x01010101u) << 2; u[k + 4] = ((w[1] >> (2 * k)) & 0x03030303u) | ((h >> (k + 4)) & 0x01010101u) << 2; } }
            else { _Pragma("unroll") for (int k = 0; k < 8; k++) { const uint32_t b = w[k >> 1] >> (16 * (k & 1)); u[k] = uint32_t(tab[b & 255u]) | uint32_t(tab[(b >> 8) & 255u]) << 16; } f0 = float(int(int8_t(sc & 255u))); }
            if constexpr (two) { f0 = float(int(int8_t(sc & 255u))); f1 = float(int(int8_t(byte_at(off_scale<F>(K) + I * 16, i) & 255u))); }
        }
        _Pragma("unroll") for (int t = 0; t < T; t++) {
            const auto xv = blk<uint32_t, 8>(sg, x.q + t * (K / 4) + i * 128); const float xd = blk1(sg, x.d + t * (K / 32) + i * 16); int a0 = 0, a1 = 0;
            _Pragma("unroll") for (int k = 0; k < 8; k++) { int& a = two && k >= 4 ? a1 : a0; if constexpr (sg_w) a = dp4(u[k], xv[k], a); else a = dp4us(u[k], xv[k], a); }
            if constexpr (sg_w) acc[t] += float(a0) * f0 * xd;
            else { const uint32_t s = blk1(sg, x.s + t * (K / 32) + i * 16); const int s0 = int(int16_t(s & 0xFFFFu)), s1 = int32_t(s) >> 16;
                if constexpr (two) acc[t] += (float(a0 - bias * s0) * f0 + float(a1 - bias * s1) * f1) * xd; else { acc[t] += float(a0) * f0 * xd; amin[t] += float(s0 + s1) * m0 * xd; } } }
    }
    if constexpr (F == DFmt::Q8_0) { _Pragma("unroll") for (int t = 0; t < T; t++) out[t] = acc[t]; }
    else if constexpr (DTr<F>::mn) { const half* d = reinterpret_cast<const half*>(row + off_dd<F>(K)) + ((ln * I + i0) >> 3) * 2; const float d0 = d[0], d1 = d[1]; _Pragma("unroll") for (int t = 0; t < T; t++) out[t] = acc[t] * d0 - amin[t] * d1; }
    else { const float d0 = float(reinterpret_cast<const half*>(row + off_dd<F>(K))[(ln * I + i0) >> 3]); _Pragma("unroll") for (int t = 0; t < T; t++) out[t] = acc[t] * d0; }
}
// Adds up the S parts of each row for T tokens and writes y[token * n + row].
template <int S, int T> inline void join_parts_n(const sycl::nd_item<1>& it, const sycl::sub_group& sg, int ln, size_t t, size_t n, const float* s, float* y) {
    if constexpr (S == 1) { if (ln == 0 && t < n) _Pragma("unroll") for (int k = 0; k < T; k++) y[k * n + t] = s[k]; }
    else {
        sycl::multi_ptr<float[16 * T], sycl::access::address_space::local_space> slm = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16 * T]>(it.get_group()); const int l = sg.get_group_linear_id();
        if (ln == 0) _Pragma("unroll") for (int k = 0; k < T; k++) (*slm)[l * T + k] = s[k];
        sycl::group_barrier(it.get_group());
        if (ln == 0 && l % S == 0 && t / S < n) _Pragma("unroll") for (int k = 0; k < T; k++) { float z = 0; for (int i = 0; i < S; i++) z += (*slm)[(l + i) * T + k]; y[k * n + t / S] = z; }
    }
}
template <DFmt F, int K, int S, int T> void dense_mv_n(sycl::queue& q, const uint8_t* w, size_t N, ActK x, float* y, const uint16_t* tab) {
    constexpr int I = sub_per_lane(K); static_assert(I % S == 0 && S <= 16 && rows_per_unit<F>(K) == 1); const size_t sgs = N * S, g = (sgs + 15) / 16 * 256;
    q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_global_linear_id() >> 4, u = t / S; float a[T]; _Pragma("unroll") for (int k = 0; k < T; k++) a[k] = 0;
        if (u < N) dense_dot_n<F, K, I / S, T>(sg, ln, w + u * unit_bytes<F>(K), int(t % S) * (I / S), x, tab, a);
        _Pragma("unroll") for (int k = 0; k < T; k++) a[k] = sycl::reduce_over_group(sg, a[k], sycl::plus<float>()); join_parts_n<S, T>(it, sg, ln, t, N, a, y);
    });
}

// Adds up the S parts of each row through local memory and writes y[t / S] for rows below n.
template <int S> inline void join_parts(const sycl::nd_item<1>& it, const sycl::sub_group& sg, int ln, size_t t, size_t n, float s, float* y) {
    if constexpr (S == 1) { if (ln == 0 && t < n) y[t] = s; }
    else {
        sycl::multi_ptr<float[16], sycl::access::address_space::local_space> slm = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(it.get_group()); const int l = sg.get_group_linear_id();
        if (ln == 0) (*slm)[l] = s;
        sycl::group_barrier(it.get_group());
        if (ln == 0 && l % S == 0 && t / S < n) { float z = 0; for (int k = 0; k < S; k++) z += (*slm)[l + k]; y[t / S] = z; }
    }
}

// S: sub-groups sharing each row. Raise it when N is small, so that all 4096 hardware threads have work.
template <DFmt F, int K, int S> sycl::event dense_mv(sycl::queue& q, const uint8_t* w, size_t N, ActK x, float* y, const uint16_t* tab) {
    constexpr int I = sub_per_lane(K); static_assert(I % S == 0 && S <= 16); const size_t units = N / rows_per_unit<F>(K), sgs = units * S, g = (sgs + 15) / 16 * 256;
    return q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_global_linear_id() >> 4, u = t / S;
        float a = u < units ? dense_dot<F, K, I / S>(sg, ln, w + u * unit_bytes<F>(K), int(t % S) * (I / S), x, tab) : 0.0f;
        if constexpr (K == 256) { _Pragma("unroll") for (int o = 4; o; o >>= 1) a += sycl::permute_group_by_xor(sg, a, o); if ((ln & 7) == 0 && u < units) y[u * 2 + (ln >> 3)] = a; }
        else join_parts<S>(it, sg, ln, t, units, sycl::reduce_over_group(sg, a, sycl::plus<float>()), y);
    });
}

// Picks the kernel at run time, with the fastest measured split for each shape (results-dense-a770m.txt).
inline void dense_run(sycl::queue& q, uint32_t ggml_type, int K, size_t N, const uint8_t* w, ActK x, float* y, const uint16_t* tab) {
    bool ok = false;
    with_dfmt(ggml_type, [&]<DFmt F> {
        ok = true;
        if (K == 512) dense_mv<F, 512, 1>(q, w, N, x, y, tab);
        else if (K == 2048 && N <= 1024) dense_mv<F, 2048, 4>(q, w, N, x, y, tab);
        else if (K == 2048) dense_mv<F, 2048, 1>(q, w, N, x, y, tab);
        else if (K == 4096) dense_mv<F, 4096, F == DFmt::IQ4_XS ? 2 : 4>(q, w, N, x, y, tab);
        else if constexpr (F == DFmt::Q8_0) { if (K == 8192) dense_mv<F, 8192, 16>(q, w, N, x, y, tab); else if (K == 256) dense_mv<F, 256, 1>(q, w, N, x, y, tab); else ok = false; }
        else ok = false; });
    if (!ok) throw std::runtime_error("no dense kernel for this format and width");
}

// Unquantized weights (BF16 as uint16_t, or float) in their original row order, with float activations.
template <class T, int K, int S> sycl::event float_mv(sycl::queue& q, const T* w, size_t N, const float* x, float* y) {
    constexpr int C = K / 16 / S; static_assert(C >= 1 && S <= 16); const size_t sgs = N * S, g = (sgs + 15) / 16 * 256;
    return q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_global_linear_id() >> 4, r = t / S; float a = 0;
        if (r < N) { const T* wr = w + r * K + (t % S) * C * 16; const float* xr = x + (t % S) * C * 16; constexpr int V = C < 8 ? C : 8;
            auto f = [](T v) { if constexpr (sizeof(T) == 2) return sycl::bit_cast<float>(uint32_t(v) << 16); else return v; };
            for (int c = 0; c < C; c += V) {
                if constexpr (V == 1) a += f(blk1(sg, wr + c * 16)) * blk1(sg, xr + c * 16);
                else { const auto wv = blk<T, V>(sg, wr + c * 16); const auto xv = blk<float, V>(sg, xr + c * 16); _Pragma("unroll") for (int k = 0; k < V; k++) a = sycl::mad(f(wv[k]), xv[k], a); } } }
        join_parts<S>(it, sg, ln, t, N, sycl::reduce_over_group(sg, a, sycl::plus<float>()), y);
    });
}

template <int K, int S, int T> void float_mv_n(sycl::queue& q, const float* w, size_t N, const float* x, float* y) {
    constexpr int C = K / 16 / S; static_assert(C >= 1 && C <= 8 && S <= 16); const size_t sgs = N * S, g = (sgs + 15) / 16 * 256;
    q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_global_linear_id() >> 4, r = t / S; float a[T]; _Pragma("unroll") for (int k = 0; k < T; k++) a[k] = 0;
        if (r < N) { const auto wv = blk<float, C>(sg, w + r * K + (t % S) * C * 16); _Pragma("unroll") for (int k = 0; k < T; k++) { const auto xv = blk<float, C>(sg, x + k * K + (t % S) * C * 16); _Pragma("unroll") for (int c = 0; c < C; c++) a[k] = sycl::mad(wv[c], xv[c], a[k]); } }
        _Pragma("unroll") for (int k = 0; k < T; k++) a[k] = sycl::reduce_over_group(sg, a[k], sycl::plus<float>()); join_parts_n<S, T>(it, sg, ln, t, N, a, y);
    });
}

// ---- Experts stored in the dense formats. Same two-kernel shape as kernels_moe.hpp, plus activation sums.
template <DFmt G, DFmt D> constexpr MoeBlob moe_blob_k() {
    size_t g = size_t(512) * unit_bytes<G>(2048), d = size_t(2048) * unit_bytes<D>(512);
    return {int(unit_bytes<G>(2048)), int(unit_bytes<D>(512)), g, 2 * g, (2 * g + d + 63) & ~size_t(63)};
}
// T tokens with U experts each: ids, weights and activations of token t follow those of token t - 1.
template <DFmt G, int T = 1, int U = 8> sycl::event moe_gate_up_k(sycl::queue& q, const uint8_t* const* experts, const int* ids, ActK x, ActK out, const uint16_t* tab) {
    return q.parallel_for(sycl::nd_range<1>(T * U * 512 * 16, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), r = sg.get_group_linear_id(), wg = it.get_group_linear_id(), e = wg >> 4, b = wg & 15;
        constexpr size_t rb = unit_bytes<G>(2048); const ActK xt{x.q + e / U * 512, x.d + e / U * 64, x.s + e / U * 64}; const uint8_t* gp = experts[ids[e]] + size_t(b * 32 + r) * rb;
        const float g = sycl::reduce_over_group(sg, dense_dot<G, 2048, 4>(sg, ln, gp, 0, xt, tab), sycl::plus<float>());
        const float u = sycl::reduce_over_group(sg, dense_dot<G, 2048, 4>(sg, ln, gp + size_t(512) * rb, 0, xt, tab), sycl::plus<float>());
        const float v = g / (1.0f + sycl::exp(-g)) * u, mx = sycl::reduce_over_group(it.get_group(), sycl::fabs(v), sycl::maximum<float>());
        const int qi = int(sycl::rint(v * (mx > 0 ? 127.0f / mx : 0.0f)));
        // Both half-sums in one reduction: biased so neither field goes negative.
        const uint32_t z = sycl::reduce_over_group(it.get_group(), ln == 0 ? uint32_t(qi + 128) << (r < 16 ? 0 : 16) : 0u, sycl::plus<uint32_t>());
        if (ln == 0) {
            reinterpret_cast<int8_t*>(out.q + e * 128 + (r >> 2) * 16 + b)[r & 3] = int8_t(qi);
            if (r == 0) { out.d[e * 16 + b] = mx * (1.0f / 127.0f); out.s[e * 16 + b] = ((z - 2048u) & 0xFFFFu) | ((z >> 16) - 2048u) << 16; }
        }
    });
}
template <DFmt D, int SPLIT, int T = 1, int U = 8> sycl::event moe_down_k(sycl::queue& q, const uint8_t* const* experts, const int* ids, const float* wt, size_t dn_off, ActK x, float* y, const uint16_t* tab) {
    return q.parallel_for(sycl::nd_range<1>(T * 2048 * SPLIT * 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t all = it.get_global_linear_id() >> 4, tok = all / (2048 * SPLIT), t = all % (2048 * SPLIT); static_assert(U % SPLIT == 0); constexpr int N = U / SPLIT; const int e0 = int(tok) * U + int(t % SPLIT) * N; float acc = 0;
        _Pragma("unroll") for (int j = 0; j < N; j++) { const int e = e0 + j; acc += wt[e] * dense_dot<D, 512, 1>(sg, ln, experts[ids[e]] + dn_off + (t / SPLIT) * unit_bytes<D>(512), 0, ActK{x.q + e * 128, x.d + e * 16, x.s + e * 16}, tab); }
        join_parts<SPLIT>(it, sg, ln, t, 2048, sycl::reduce_over_group(sg, acc, sycl::plus<float>()), y + tok * 2048);
    });
}
} // namespace b4a
