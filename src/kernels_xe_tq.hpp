// The attention cache of kernels_xe.hpp in 4, 3 or 2 bits a value (TurboQuant, arXiv 2504.19874), for heads of 128 values.
// Every row is first mixed by a Walsh-Hadamard transform with random signs, which spreads large values evenly and changes no product of two mixed rows. So the
// queries are mixed too, and the answers, sums of mixed values, are mixed back when the chunks are put together. Codes, levels and thresholds are those of kernels_tq.hpp.
#pragma once
#include "kernels_batch.hpp"
#include "kernels_xe.hpp"
namespace b4a::xe {
// values4v() of kernels_batch.hpp: four codes of each word as signed bytes. For 4 bits it uses bfn, which the Iris Xe does not have (CARD = false): there, plain steps.
template <int BITS, int N, bool CARD> SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> levels4(es::simd<uint32_t, N> lo, es::simd<uint32_t, N> hi, int i) {
    if constexpr (BITS != 4 || CARD) return values4v<BITS == 4 ? KvQ::TQ4 : BITS == 3 ? KvQ::TQ3 : KvQ::TQ2, N>(lo, hi, i);
    else { constexpr uint32_t one = 0x01010101u; auto wide = [](es::simd<uint32_t, N> x) SYCL_ESIMD_KERNEL { return es::simd<uint32_t, N>((x << 8) - x); };
        es::simd<uint32_t, N> a = wide((lo >> (2 * i)) & one), b = wide((lo >> (2 * i + 1)) & one), d = wide((hi >> (2 * i)) & one), s = (hi >> (2 * i + 1)) & one, ab = a & b;
        es::simd<uint32_t, N> m = (6 * one) ^ (a & (20 * one)) ^ (b & (25 * one)) ^ (ab & (39 * one)), t = (60 * one) ^ (a & (101 * one)) ^ (b & (66 * one)) ^ (ab & (72 * one)); m ^= t & d; return es::simd<uint32_t, N>((m ^ wide(s)) + s); }
}
constexpr int tq_words(int bits) { return 4 * bits; }  // of 32 bits in a row of 128 values: the low two bits of the codes in 8 words, then the rest
// Bytes of a key or a value with its scales. bits 0: int8.
constexpr size_t cache_row(int bits) { return bits ? tq_words(bits) * 4 + 4 : 128 + 4 * PARTS; }
SYCL_ESIMD_FUNCTION inline void flip_signs(es::simd<float, 128>& x) {
    constexpr uint32_t S[4] = {0x9E3779B9u, 0x7F4A7C15u, 0xF39CC060u, 0x5CEDC834u}; es::simd<uint32_t, 32> at(0, 1);
#pragma unroll
    for (int i = 0; i < 4; i++) { es::simd<uint32_t, 32> s = (es::simd<uint32_t, 32>(S[i]) >> at) & 1u; es::simd<float, 32> y = x.template select<32, 1>(i * 32); y.merge(es::simd<float, 32>(-y), s != 0u); x.template select<32, 1>(i * 32) = y; }
}
SYCL_ESIMD_FUNCTION inline void mix128(es::simd<float, 128>& x, bool back) {
    if (!back) flip_signs(x);
#pragma unroll
    for (int i = 0; i < 7; i++) { es::simd<float, 64> a = x.template select<64, 1>(0), b = x.template select<64, 1>(64); x.template select<64, 2>(0) = a + b; x.template select<64, 2>(1) = a - b; }  // seven of these are the whole transform, in its usual order
    x *= 0.08838834764831845f; if (back) flip_signs(x);
}
// Mixed values to codes. Returns the scale that keeps the row's length.
template <int BITS> SYCL_ESIMD_FUNCTION inline float to_codes(es::simd<float, 128> x, es::simd<uint32_t, 4 * BITS>& w) {
    constexpr int N = (1 << (BITS - 1)) - 1; constexpr float over[3][7] = {{0.981f}, {0.493f, 1.038f, 1.745f}, {0.258f, 0.522f, 0.800f, 1.099f, 1.437f, 1.848f, 2.405f}}; constexpr float level[3][8] = {{3, 10}, {11, 34, 61, 98}, {6, 18, 31, 44, 58, 75, 97, 127}};
    es::simd<float, 128> sq = x * x; const float z = float(es::simd<float, 1>(es::sqrt(es::simd<float, 1>(es::reduce<float>(sq, std::plus<>()))))[0]), inv = z > 0 ? 11.313708498984761f / z : 0.f; float rec = 0; const es::simd<uint32_t, 16> ln(0, 1), sh = (ln & 3u) * 8u + (ln >> 2) * 2u;
#pragma unroll
    for (int j = 0; j < 8; j++) { es::simd<float, 16> v = x.template select<16, 1>(j * 16), a = es::abs(v) * inv, m = level[BITS - 2][0]; es::simd<uint32_t, 16> c = 0u;
#pragma unroll
        for (int k = 0; k < N; k++) { es::simd_mask<16> up = a > over[BITS - 2][k]; c.merge(es::simd<uint32_t, 16>(uint32_t(k + 1)), up); m.merge(es::simd<float, 16>(level[BITS - 2][k + 1]), up); }
        es::simd<float, 16> mm = m * m; rec += es::reduce<float>(mm, std::plus<>()); c.merge(es::simd<uint32_t, 16>(c + (1u << (BITS - 1))), v < 0.f);
        es::simd<uint32_t, 16> lo = (c & 3u) << sh; w[j] = es::reduce<uint32_t>(lo, std::plus<>());
        if constexpr (BITS == 4) { es::simd<uint32_t, 16> hi = (c >> 2) << sh; w[8 + j] = es::reduce<uint32_t>(hi, std::plus<>()); }
        else if constexpr (BITS == 3) { es::simd<uint32_t, 16> hi = (c >> 2) << ln; const uint32_t h = es::reduce<uint32_t>(hi, std::plus<>()); if (j % 2) w[8 + j / 2] = uint32_t(w[8 + j / 2]) | h << 16; else w[8 + j / 2] = h; } }
    return z * float(es::simd<float, 1>(es::rsqrt(es::simd<float, 1>(rec)))[0]);
}
// Like prepare(). k: [head][16 rows together: words][16 rows], v: [head][row][words], ks, vs: [head][row].
template <int BITS> void prepare_tq(sycl::queue& q, const float* qf, const float* kf, const float* vf, int pos, int N, int H, int KH, int8_t* qi, float* qs, Cache<128> c, const float* cs = nullptr, const float* qn = nullptr, const float* kn = nullptr, float eps = 0) {
    constexpr int HD = 128, WORDS = tq_words(BITS);
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H + 2 * KH)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int n = it.get_group(0), j = it.get_group(1), what = j < H ? 0 : j < H + KH ? 1 : 2, h = what == 0 ? j : what == 1 ? j - H : j - H - KH; const size_t p = size_t(pos) + n, row = size_t(h) * c.rows + p;
        es::simd<float, HD> x = es::block_load<float, HD>(what == 0 ? qf + (size_t(n) * H + h) * HD : what == 1 ? kf + (size_t(n) * KH + h) * HD : vf + (size_t(n) * KH + h) * HD);
        const float* nw = what == 0 ? qn : what == 1 ? kn : nullptr; if (nw) normed<HD>(x, eps < 0 ? nw + size_t(h) * HD : nw, eps); if (cs && what < 2) turned<HD>(x, cs + p * HD); mix128(x, false);
        if (what == 0) { es::simd<int8_t, HD> o; es::simd<float, PARTS> d;
#pragma unroll
            for (int i = 0; i < PARTS; i++) { es::simd<float, 32> y = x.template select<32, 1>(i * 32), ab = es::abs(y); const float most = es::hmax<float>(ab), in = most > 0 ? 127.f / most : 0.f; es::simd<int32_t, 32> w = es::rnde<float>(es::simd<float, 32>(y * in)); o.template select<32, 1>(i * 32) = w; d[i] = most / 127.f; }
            es::block_store(qi + (size_t(n) * H + h) * HD, o); es::block_store(qs + (size_t(n) * H + h) * PARTS, d); return; }
        es::simd<uint32_t, WORDS> w; const es::simd<float, 1> s = to_codes<BITS>(x, w);
        if (what == 2) { es::block_store(reinterpret_cast<uint32_t*>(c.v) + row * WORDS, w); es::block_store(c.vs + row, s); }
        else { uint32_t* to = reinterpret_cast<uint32_t*>(c.k) + (size_t(h) * c.rows + p / 16 * 16) * WORDS + p % 16; es::simd<uint32_t, 4> at(0, 64);  // 4 at a time: the Iris Xe cannot scatter 12
#pragma unroll
            for (int i = 0; i < WORDS; i += 4) { es::simd<uint32_t, 4> y = w.template select<4, 1>(i); es::scatter<uint32_t, 4>(to + i * 16, at, y); } es::block_store(c.ks + row, s); }
    });
}
// The upper bits of 16 values' codes for R rows, as levels4() wants them. up: [the words after the first 8][row].
template <int BITS, int R> SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, R> upper(const es::simd<uint32_t, R>& up, int j) { if constexpr (BITS == 3) { if (j % 2) return up >> 16; return up & 0xFFFFu; } else return up; }
// attend() for this cache: leaves the chunks in `part`, still mixed. Returns how many there are.
// The kernel for the card says that it needs the matrix units, although it does not use them: so the compiler keeps it apart, and the Iris Xe's driver never sees it.
template <int BITS, int P, bool CARD> int attend_tq_on(sycl::queue& q, const int8_t* qi, const float* qs, Cache<128> c, int pos, int N, int H, int KH, int chunk, float* part, int window);
template <int BITS, int P> int attend_tq(sycl::queue& q, const int8_t* qi, const float* qs, Cache<128> c, int pos, int N, int H, int KH, int chunk, float* part, int window = 1 << 30) {
    if (BITS == 4 && q.get_device().has(sycl::aspect::ext_intel_matrix)) return attend_tq_on<BITS, P, BITS == 4>(q, qi, qs, c, pos, N, H, KH, chunk, part, window); return attend_tq_on<BITS, P, false>(q, qi, qs, c, pos, N, H, KH, chunk, part, window);
}
template <class F> struct OnCard { F f; [[sycl::device_has(sycl::aspect::ext_intel_matrix)]] void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL { f(it); } };
template <int BITS, int P, bool CARD> int attend_tq_on(sycl::queue& q, const int8_t* qi, const float* qs, Cache<128> c, int pos, int N, int H, int KH, int chunk, float* part, int window) {
    constexpr int HD = 128, WORDS = tq_words(BITS); const int skip = std::max(0, pos + 1 - window) / chunk, chunks = (pos + N + chunk - 1) / chunk - skip; const float f0 = 1.4426950408889634f / std::sqrt(float(HD));
    const sycl::nd_range<3> all({size_t(N), size_t(chunks), size_t(H / P)}, {1, 1, 1}); auto one = [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int n = it.get_group(0), ci = it.get_group(1), ch = ci + skip, p = it.get_group(2), kh = p * P / (H / KH), most = pos + n + 1, from = most > window ? most - window : 0, first = from / 16 * 16 > ch * chunk ? from / 16 * 16 : ch * chunk, end = most < (ch + 1) * chunk ? most : (ch + 1) * chunk; const size_t base = size_t(kh) * c.rows; const uint32_t *K = reinterpret_cast<const uint32_t*>(c.k), *V = reinterpret_cast<const uint32_t*>(c.v);
        es::simd<int32_t, HD / 4 * P> qv; es::simd<float, P * PARTS> f;
#pragma unroll
        for (int h = 0; h < P; h++) { qv.template select<HD / 4, 1>(h * HD / 4) = es::block_load<int32_t, HD / 4>(reinterpret_cast<const int32_t*>(qi + (size_t(n) * H + p * P + h) * HD)); f.template select<PARTS, 1>(h * PARTS) = es::block_load<float, PARTS>(qs + (size_t(n) * H + p * P + h) * PARTS) * f0; }
        es::simd<float, P * HD> acc = 0.f; es::simd<float, P> m = -1e30f, z = 0.f;
        for (int g = first; g < end; g += 16) {
            es::simd<float, 16 * P> sc = 0.f; es::simd<float, 16> ks = es::block_load<float, 16>(c.ks + base + g), vs = es::block_load<float, 16>(c.vs + base + g);
#pragma unroll
            for (int u = 0; u < PARTS; u++) { es::simd<int32_t, 16 * P> s = 0;
#pragma unroll
                for (int j = u * 2; j < u * 2 + 2; j++) { const uint32_t* at = K + (base + g) * WORDS; es::simd<uint32_t, 16> lo = es::block_load<uint32_t, 16>(at + j * 16), hi = 0u; if constexpr (BITS > 2) hi = upper<BITS, 16>(es::block_load<uint32_t, 16>(at + (8 + (BITS == 3 ? j / 2 : j)) * 16), j);
#pragma unroll
                    for (int i = 0; i < 4; i++) { es::simd<uint32_t, 16> w = levels4<BITS, 16, CARD>(lo, hi, i); es::simd<int32_t, 16> kv = w.template bit_cast_view<int32_t>();
#pragma unroll
                        for (int h = 0; h < P; h++) { es::simd<int32_t, 16> a = s.template select<16, 1>(h * 16), o = qv.template replicate_w<16, 1>(h * 32 + j * 4 + i); s.template select<16, 1>(h * 16) = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(a, kv, o); } } }
#pragma unroll
                for (int h = 0; h < P; h++) { es::simd<float, 16> y = s.template select<16, 1>(h * 16); sc.template select<16, 1>(h * 16) += y * float(f[h * PARTS + u]); } }
            es::simd<float, 16 * P> w; es::simd<int32_t, 16> at(g, 1);
#pragma unroll
            for (int h = 0; h < P; h++) { es::simd<float, 16> x = sc.template select<16, 1>(h * 16) * ks; x.merge(es::simd<float, 16>(-1e30f), at >= end || at < from); const float top = es::hmax<float>(x), was = m[h];
                if (top > was) { es::simd<float, 1> e = es::exp2(es::simd<float, 1>(was - top)); acc.template select<HD, 1>(h * HD) *= float(e[0]); z[h] = z[h] * float(e[0]); m[h] = top; }
                es::simd<float, 16> e = es::exp2(es::simd<float, 16>(x - float(m[h]))); z[h] = z[h] + es::reduce<float>(e, std::plus<>()); w.template select<16, 1>(h * 16) = e * vs; }
            for (int r = 0; r < 16; r += 2) { es::simd<uint32_t, 2 * WORDS> raw = es::block_load<uint32_t, 2 * WORDS>(V + (base + g + r) * WORDS);
#pragma unroll
                for (int k = 0; k < 2; k++) { es::simd<uint32_t, 8> lo = raw.template select<8, 1>(k * WORDS), hi = 0u; es::simd<uint32_t, 32> o;
                    if constexpr (BITS == 4) hi = raw.template select<8, 1>(k * WORDS + 8); else if constexpr (BITS == 3) { es::simd<uint32_t, 4> up = raw.template select<4, 1>(k * WORDS + 8); hi.template select<4, 2>(0) = up & 0xFFFFu; hi.template select<4, 2>(1) = up >> 16; }
#pragma unroll
                    for (int i = 0; i < 4; i++) o.template select<8, 4>(i) = levels4<BITS, 8, CARD>(lo, hi, i);
                    es::simd<int8_t, HD> v = o.template bit_cast_view<int8_t>();
#pragma unroll
                    for (int i = 0; i < HD; i += 16) { es::simd<float, 16> x = v.template select<16, 1>(i);
#pragma unroll
                        for (int h = 0; h < P; h++) acc.template select<16, 1>(h * HD + i) += x * float(w[h * 16 + r + k]); } } } }
#pragma unroll
        for (int h = 0; h < P; h++) { float* to = part + ((size_t(n) * H + p * P + h) * chunks + ci) * 132; es::simd<float, HD> a = acc.template select<HD, 1>(h * HD); es::block_store(to, a); es::simd<float, 4> t = 0.f; t[0] = m[h]; t[1] = z[h]; es::block_store(to + HD, t); }
    };
    if constexpr (CARD) q.parallel_for(all, OnCard<decltype(one)>{one}); else q.parallel_for(all, one);
    return chunks;
}
// Puts the chunks together and mixes back: as floats, or for two heads at once as int8 with scales, like join_quant().
inline void join_tq(sycl::queue& q, const float* part, int chunks, int H, int N, float* out) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { const size_t n = it.get_group(0), h = it.get_group(1); es::simd<float, 128> a; joined<128>(part + (n * H + h) * chunks * 132, chunks, a); mix128(a, true); es::block_store(out + (n * H + h) * 128, a); });
}
inline void join_quant_tq(sycl::queue& q, const float* part, int chunks, int H, int N, int8_t* xq, float* rec) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H / 2)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), k = it.get_group(1); es::simd<float, SUPER> v;
#pragma unroll
        for (int h = 0; h < 2; h++) { es::simd<float, 128> a; joined<128>(part + (n * H + k * 2 + h) * chunks * 132, chunks, a); mix128(a, true); v.template select<128, 1>(h * 128) = a; }
        to_int8(v, xq + (n * (H / 2) + k) * SUPER, rec + (n * (H / 2) + k) * REC); });
}
} // namespace b4a::xe
