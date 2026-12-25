// Kernels for graphics units without XMX, such as the Iris Xe inside a processor. They multiply with the 4-way dot product (dp4a).
// Such a unit shares the system RAM, so the weights stay in 4, 5 and 6 bits: Q4_K, Q5_K and Q6_K, repacked by 16 rows. The inputs become int8 with a scale for every 32.
// With one for every 256, as llama.cpp has on the CPU, VibeThinker-3B differs from a calculation without int8 about 8 times as much (mean KL 0.18 instead of 0.02).
#pragma once
#include "dense_formats.hpp"
#include <cmath>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace b4a::xe {
namespace es = sycl::ext::intel::esimd; using half = sycl::half;
enum class Fmt { Q4, Q5, Q6 };
constexpr int RT = 16, SUPER = 256, REC = 32;  // REC: floats per 256 inputs. For each half of them: 8 sums of 16 inputs (times the scale), 4 scales, 4 sums of 32

// 16 rows x 32 columns. 4 x 16 words: the low 4 bits of columns 8i to 8i+3 (low nibbles) and 8i+4 to 8i+7 (high nibbles).
// Q4: then 16 scales, 16 minimums.
// Q5: 16 words with the fifth bits (bit c of byte j for column 4c + j), 16 scales, 16 minimums.
// Q6: 2 x 16 words with the upper two bits (bits 2c of byte j for column 4c + j, a word for 16 columns), 2 x 16 scales.
// Besides: for every 16 rows x 256 columns 32 halves, the scales of the scales and of the minimums (Q6: only the first 16 are used).
template <Fmt F> constexpr size_t PIECE = F == Fmt::Q4 ? 288 : F == Fmt::Q5 ? 352 : 416;
constexpr size_t weight_bytes(Fmt f, int R, int K) { return size_t(R / RT) * (K / 32) * (f == Fmt::Q4 ? PIECE<Fmt::Q4> : f == Fmt::Q5 ? PIECE<Fmt::Q5> : PIECE<Fmt::Q6>); }
constexpr size_t scale_bytes(int R, int K) { return size_t(R / RT) * (K / SUPER) * 64; }
// Row r of a GGUF matrix into its place.
template <Fmt F> void pack_row(const uint8_t* row, int r, int K, uint8_t* w, half* sup) {
    const int l = r % RT, U = K / SUPER; w += size_t(r / RT) * U * 8 * PIECE<F>; sup += size_t(r / RT) * U * 32;
    for (int u = 0; u < U; u++, sup += 32) {
        int v[SUPER]; double s[16], m[16]; uint8_t sc[16], mn[8] = {}; const uint8_t* p = row + size_t(u) * (F == Fmt::Q4 ? 144 : F == Fmt::Q5 ? 176 : 210);
        if constexpr (F != Fmt::Q6) { decode_row<F == Fmt::Q4 ? DFmt::Q4_K : DFmt::Q5_K>(p, SUPER, v, s, m); const uint8_t* c = p + 4; for (int j = 0; j < 8; j++) { sc[j] = uint8_t(j < 4 ? c[j] & 63 : (c[j + 4] & 15) | (c[j - 4] >> 6) << 4); mn[j] = uint8_t(j < 4 ? c[j + 4] & 63 : (c[j + 4] >> 4) | (c[j] >> 6) << 4); } sup[l] = half(half_to_float(rd16(p))); sup[16 + l] = half(half_to_float(rd16(p + 2))); }
        else { decode_row<DFmt::Q6_K>(p, SUPER, v, s, m); for (int i = 0; i < SUPER; i++) v[i] += 32; std::memcpy(sc, p + 192, 16); sup[l] = half(half_to_float(rd16(p + 208))); sup[16 + l] = half(0.f); }
        for (int b = 0; b < 8; b++, w += PIECE<F>) {
            for (int i = 0; i < 32; i++) { const int x = v[b * 32 + i], c = i / 4, j = i % 4; w[c / 2 * 64 + l * 4 + j] |= uint8_t((x & 15) << (c & 1 ? 4 : 0)); if constexpr (F == Fmt::Q5) w[256 + l * 4 + j] |= uint8_t((x >> 4) << c); else if constexpr (F == Fmt::Q6) w[256 + c / 4 * 64 + l * 4 + j] |= uint8_t((x >> 4) << (2 * (c % 4))); }
            if constexpr (F != Fmt::Q6) { w[PIECE<F> - 32 + l] = sc[b]; w[PIECE<F> - 16 + l] = mn[b]; } else { w[384 + l] = sc[2 * b]; w[400 + l] = sc[2 * b + 1]; } } }
}

// y[n][R] = w x + bias (+ what is in y, with `add`), for N rows of x, T of them at a time.
template <Fmt F, int T> void mul(sycl::queue& q, const uint8_t* w, const half* sup, int R, int K, const int8_t* x, const float* rec, float* y, int N, const float* bias, bool add) {
    q.parallel_for(sycl::nd_range<2>({size_t(N / T), size_t(R / RT)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int g = it.get_group(1), n = int(it.get_group(0)) * T, U = K / SUPER; const uint8_t* p = w + size_t(g) * U * 8 * PIECE<F>; const half* u = sup + size_t(g) * U * 32;
        constexpr int SV = F != Fmt::Q6 ? 8 : 16, SD = SV - 8, REST = F == Fmt::Q4 ? 8 : F == Fmt::Q5 ? 24 : 40; es::simd<float, RT * T> acc = 0.f;
        for (int s = 0; s < U; s++, u += 32) { es::simd<float, 32> dm = es::block_load<half, 32>(u); es::simd<float, SV * T> sv;  // Q5: 4 scales, 4 sums of 32 inputs. Q6: 8 sums of 16 before them
            for (int b = 0; b < 8; b++, p += PIECE<F>) {
                if (b % 4 == 0) {
#pragma unroll
                    for (int t = 0; t < T; t++) sv.template select<SV, 1>(t * SV) = es::block_load<float, SV>(rec + (size_t(n + t) * U + s) * REC + b / 4 * 16 + 16 - SV); }
                es::simd<uint32_t, 64> lo = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(p)); es::simd<uint32_t, REST> rest = es::block_load<uint32_t, REST>(reinterpret_cast<const uint32_t*>(p + 256));
                es::simd<int32_t, 8 * T> xv; const size_t at = size_t(s) * SUPER + b * 32;
#pragma unroll
                for (int t = 0; t < T; t++) xv.template select<8, 1>(t * 8) = es::block_load<int32_t, 8>(reinterpret_cast<const int32_t*>(x + size_t(n + t) * K + at));
                es::simd<uint8_t, 32> sm = rest.template bit_cast_view<uint8_t>().template select<32, 1>((REST - 8) * 4);
#pragma unroll
                for (int part = 0; part < (F != Fmt::Q6 ? 1 : 2); part++) { constexpr int CS = F != Fmt::Q6 ? 8 : 4; es::simd<int32_t, RT * T> sum = 0; es::simd<uint32_t, 16> hb; if constexpr (F != Fmt::Q4) hb = rest.template select<16, 1>(part * 16);
#pragma unroll
                    for (int k = 0; k < CS; k++) { const int c = part * CS + k;
                        es::simd<uint32_t, 16> v = lo.template select<16, 1>(c / 2 * 16); if (c & 1) v >>= 4; v &= 0x0F0F0F0Fu; es::simd<uint32_t, 16> h;
                        if constexpr (F == Fmt::Q5) { if (k <= 4) h = hb << (4 - k); else h = hb >> (k - 4); v |= h & 0x10101010u; } else if constexpr (F == Fmt::Q6) { if (k <= 2) h = hb << (4 - 2 * k); else h = hb >> 2; v |= h & 0x30303030u; }
#pragma unroll
                        for (int t = 0; t < T; t++) { es::simd<int32_t, 16> a = sum.template select<16, 1>(t * 16), o = xv.template replicate_w<16, 1>(t * 8 + c); sum.template select<16, 1>(t * 16) = es::dp4a<int32_t, int32_t, uint32_t, int32_t, 16>(a, v, o); } }
                    es::simd<float, 16> sc, mn;
                    if constexpr (F != Fmt::Q6) { sc = es::simd<float, 16>(sm.template select<16, 1>(0)) * dm.template select<16, 1>(0); mn = es::simd<float, 16>(sm.template select<16, 1>(16)) * dm.template select<16, 1>(16); }
                    else { es::simd<int8_t, 16> i = sm.template bit_cast_view<int8_t>().template select<16, 1>(part * 16); sc = es::simd<float, 16>(i) * dm.template select<16, 1>(0); mn = sc * 32.f; }
#pragma unroll
                    for (int t = 0; t < T; t++) { es::simd<float, 16> f = sum.template select<16, 1>(t * 16), d = sc * float(sv[t * SV + SD + b % 4]); const float z = sv[t * SV + (F != Fmt::Q6 ? 4 + b % 4 : b % 4 * 2 + part)]; acc.template select<16, 1>(t * 16) += f * d - mn * z; } } } }
        es::simd<float, 16> extra = 0.f; if (bias) extra = es::block_load<float, 16>(bias + g * RT);
#pragma unroll
        for (int t = 0; t < T; t++) { float* to = y + size_t(n + t) * R + size_t(g) * RT; es::simd<float, 16> o = acc.template select<16, 1>(t * 16) + extra; if (add) o += es::block_load<float, 16>(to); es::block_store(to, o); }
    });
}
template <Fmt F> void mul(sycl::queue& q, const uint8_t* w, const half* sup, int R, int K, const int8_t* x, const float* rec, float* y, int N, const float* bias, bool add) {
    auto go = [&]<int T>(std::integral_constant<int, T>) { mul<F, T>(q, w, sup, R, K, x, rec, y, N, bias, add); };
    if (N % 8 == 0) { if (F != Fmt::Q6 && N % 16 == 0) go(std::integral_constant<int, F != Fmt::Q6 ? 16 : 8>{}); else go(std::integral_constant<int, 8>{}); } else if (N % 4 == 0) go(std::integral_constant<int, 4>{}); else if (N % 2 == 0) go(std::integral_constant<int, 2>{}); else go(std::integral_constant<int, 1>{});
}

// Rows of floats to int8. norm: weights of an RMS norm to apply first, or null. gate: rows to multiply with, after SiLU, or null.
inline void quant(sycl::queue& q, const float* in, const float* norm, float eps, const float* gate, int K, int N, int8_t* x, float* rec) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), s = it.get_group(1); const float* row = in + n * K; es::simd<float, SUPER> v = es::block_load<float, SUPER>(row + s * SUPER);
        if (norm) { es::simd<float, 64> z = 0.f; for (int i = 0; i < K; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(row + i); z += a * a; } const float f = es::rsqrt(es::reduce<float>(z, std::plus<>()) / K + eps); es::simd<float, SUPER> w = es::block_load<float, SUPER>(norm + s * SUPER); v *= w; v *= f; }
        if (gate) {
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 64> a = es::block_load<float, 64>(gate + n * K + s * SUPER + i * 64), e = es::exp2(a * -1.4426950408889634f); v.template select<64, 1>(i * 64) *= a / (1.f + e); } }
        es::simd<float, REC> r; es::simd<int8_t, SUPER> o;
#pragma unroll
        for (int b = 0; b < 8; b++) { es::simd<float, 32> y = v.template select<32, 1>(b * 32), ab = es::abs(y); const float most = es::hmax<float>(ab), d = most / 127.f, inv = most > 0 ? 127.f / most : 0.f; es::simd<int32_t, 32> w = es::rnde<float>(es::simd<float, 32>(y * inv)); o.template select<32, 1>(b * 32) = w;
            es::simd<int32_t, 16> w0 = w.template select<16, 1>(0), w1 = w.template select<16, 1>(16); const float s0 = float(es::reduce<int32_t>(w0, std::plus<>())) * d, s1 = float(es::reduce<int32_t>(w1, std::plus<>())) * d; const int at = b / 4 * 16, j = b % 4; r[at + 2 * j] = s0; r[at + 2 * j + 1] = s1; r[at + 8 + j] = d; r[at + 12 + j] = s0 + s1; }
        es::block_store(x + n * K + s * SUPER, o); es::block_store(rec + (n * (K / SUPER) + s) * REC, r); });
}

// ---- Attention. The cache holds int8. Keys: 16 rows together, [group][32 words][16 rows], so that a dot product with 16 of them needs no sums across lanes.
// Queries, keys and values have a scale for every 32 numbers (PARTS to a row): those of the keys are [group][part][16 rows], the others [row][part].
constexpr int PARTS = 4;
template <int HD> struct Cache { int8_t *k, *v; float *ks, *vs; int rows; };  // [key/value head][rows][HD]; scales: [head][rows][PARTS]
// Turns queries and keys to their positions (cs: [position][HD / 2] cosines, then as many sines) and stores keys and values.
// qn, kn: weights of an RMS norm over each head's queries and keys, before that, or null.
template <int HD> void prepare(sycl::queue& q, const float* qf, const float* kf, const float* vf, const float* cs, int pos, int N, int H, int KH, int8_t* qi, float* qs, Cache<HD> c, const float* qn = nullptr, const float* kn = nullptr, float eps = 0) {
    static_assert(HD == 128);
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H + 2 * KH)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int n = it.get_group(0), j = it.get_group(1), what = j < H ? 0 : j < H + KH ? 1 : 2, h = what == 0 ? j : what == 1 ? j - H : j - H - KH; const size_t p = size_t(pos) + n;
        es::simd<float, HD> x = es::block_load<float, HD>(what == 0 ? qf + (size_t(n) * H + h) * HD : what == 1 ? kf + (size_t(n) * KH + h) * HD : vf + (size_t(n) * KH + h) * HD);
        const float* nw = what == 0 ? qn : what == 1 ? kn : nullptr; if (nw) { es::simd<float, HD> sq = x * x, w = es::block_load<float, HD>(nw); const float f = es::rsqrt(es::reduce<float>(sq, std::plus<>()) / HD + eps); x *= w; x *= f; }
        if (what < 2) { es::simd<float, HD> r = es::block_load<float, HD>(cs + p * HD); es::simd<float, HD / 2> a = x.template select<HD / 2, 1>(0), b = x.template select<HD / 2, 1>(HD / 2), co = r.template select<HD / 2, 1>(0), si = r.template select<HD / 2, 1>(HD / 2); x.template select<HD / 2, 1>(0) = a * co - b * si; x.template select<HD / 2, 1>(HD / 2) = b * co + a * si; }
        es::simd<int8_t, HD> o; es::simd<float, PARTS> d;
#pragma unroll
        for (int i = 0; i < PARTS; i++) { es::simd<float, 32> y = x.template select<32, 1>(i * 32), ab = es::abs(y); const float most = es::hmax<float>(ab), inv = most > 0 ? 127.f / most : 0.f; es::simd<int32_t, 32> w = es::rnde<float>(es::simd<float, 32>(y * inv)); o.template select<32, 1>(i * 32) = w; d[i] = most / 127.f; }
        if (what == 0) { es::block_store(qi + (size_t(n) * H + h) * HD, o); es::block_store(qs + (size_t(n) * H + h) * PARTS, d); }
        else if (what == 2) { es::block_store(c.v + (size_t(h) * c.rows + p) * HD, o); es::block_store(c.vs + (size_t(h) * c.rows + p) * PARTS, d); }
        else { uint32_t* to = reinterpret_cast<uint32_t*>(c.k + (size_t(h) * c.rows + p / 16 * 16) * HD) + p % 16; es::simd<uint32_t, HD / 4> at(0, 64); es::simd<uint32_t, HD / 4> v = o.template bit_cast_view<uint32_t>(); es::scatter<uint32_t, HD / 4>(to, at, v); es::simd<uint32_t, PARTS> as(0, 64); es::scatter<float, PARTS>(c.ks + (size_t(h) * c.rows + p / 16 * 16) * PARTS + p % 16, as, d); }
    });
}
// Each thread takes two heads and up to `chunk` rows, reads those once, and leaves the sum of values under weights relative to its own largest score.
// Then the chunks are put together. part: [n][head][chunks][132], 128 sums, the largest score, the sum of the weights.
// window: how many positions a token sees, itself included.
template <int HD> void attend(sycl::queue& q, const int8_t* qi, const float* qs, Cache<HD> c, int pos, int N, int H, int KH, int chunk, float* part, float* out, int window = 1 << 30) {
    const int skip = std::max(0, pos + 1 - window) / chunk, chunks = (pos + N + chunk - 1) / chunk - skip; const float f0 = 1.4426950408889634f / std::sqrt(float(HD));
    q.parallel_for(sycl::nd_range<3>({size_t(N), size_t(chunks), size_t(H / 2)}, {1, 1, 1}), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int n = it.get_group(0), ci = it.get_group(1), ch = ci + skip, p = it.get_group(2), kh = p * 2 / (H / KH), most = pos + n + 1, from = most > window ? most - window : 0, first = from / 16 * 16 > ch * chunk ? from / 16 * 16 : ch * chunk, end = most < (ch + 1) * chunk ? most : (ch + 1) * chunk; const size_t base = size_t(kh) * c.rows;
        es::simd<int32_t, HD / 2> qv = es::block_load<int32_t, HD / 2>(reinterpret_cast<const int32_t*>(qi + (size_t(n) * H + p * 2) * HD)); es::simd<float, 2 * PARTS> f = es::block_load<float, 2 * PARTS>(qs + (size_t(n) * H + p * 2) * PARTS) * f0;
        es::simd<float, 2 * HD> acc = 0.f; es::simd<float, 2> m = -1e30f, z = 0.f;
        for (int g = first; g < end; g += 16) {
            es::simd<float, 32> sc = 0.f; es::simd<float, 16 * PARTS> ks = es::block_load<float, 16 * PARTS>(c.ks + (base + g) * PARTS), vs = es::block_load<float, 16 * PARTS>(c.vs + (base + g) * PARTS);
#pragma unroll
            for (int half_ = 0; half_ < 2; half_++) { es::simd<int32_t, 256> k = es::block_load<int32_t, 256>(reinterpret_cast<const int32_t*>(c.k + (base + g) * HD + half_ * 1024));
#pragma unroll
                for (int part_ = 0; part_ < 2; part_++) { es::simd<int32_t, 32> s = 0; const int u = half_ * 2 + part_;
#pragma unroll
                    for (int i = 0; i < 8; i++) { es::simd<int32_t, 16> kv = k.template select<16, 1>((part_ * 8 + i) * 16);
#pragma unroll
                        for (int h = 0; h < 2; h++) { es::simd<int32_t, 16> a = s.template select<16, 1>(h * 16), o = qv.template replicate_w<16, 1>(h * 32 + u * 8 + i); s.template select<16, 1>(h * 16) = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(a, kv, o); } }
#pragma unroll
                    for (int h = 0; h < 2; h++) { es::simd<float, 16> y = s.template select<16, 1>(h * 16); sc.template select<16, 1>(h * 16) += y * ks.template select<16, 1>(u * 16) * float(f[h * PARTS + u]); } } }
            es::simd<float, 32> w; es::simd<int32_t, 16> at(g, 1);
#pragma unroll
            for (int h = 0; h < 2; h++) { es::simd<float, 16> x = sc.template select<16, 1>(h * 16); x.merge(es::simd<float, 16>(-1e30f), at >= end || at < from); const float top = es::hmax<float>(x), was = m[h];
                if (top > was) { es::simd<float, 1> e = es::exp2(es::simd<float, 1>(was - top)); acc.template select<HD, 1>(h * HD) *= float(e[0]); z[h] = z[h] * float(e[0]); m[h] = top; }
                es::simd<float, 16> e = es::exp2(es::simd<float, 16>(x - float(m[h]))); z[h] = z[h] + es::reduce<float>(e, std::plus<>()); w.template select<16, 1>(h * 16) = e; }
            for (int r = 0; r < 16; r++) { es::simd<int8_t, HD> v = es::block_load<int8_t, HD>(c.v + (base + g + r) * HD); const float w0 = w[r], w1 = w[16 + r];
#pragma unroll
                for (int i = 0; i < HD; i += 16) { es::simd<float, 16> x = v.template select<16, 1>(i); x *= float(vs[r * PARTS + i / 32]); acc.template select<16, 1>(i) += x * w0; acc.template select<16, 1>(HD + i) += x * w1; } } }
#pragma unroll
        for (int h = 0; h < 2; h++) { float* to = part + ((size_t(n) * H + p * 2 + h) * chunks + ci) * 132; es::simd<float, HD> a = acc.template select<HD, 1>(h * HD); es::block_store(to, a); es::simd<float, 4> t = 0.f; t[0] = m[h]; t[1] = z[h]; es::block_store(to + HD, t); }
    });
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), h = it.get_group(1); const float* p = part + (n * H + h) * chunks * 132; float top = -1e30f, z = 0; for (int i = 0; i < chunks; i++) { const float m = p[size_t(i) * 132 + 128]; if (m > top) top = m; }
        es::simd<float, HD> a = 0.f; for (int i = 0; i < chunks; i++) { es::simd<float, 132> x = es::block_load<float, 132>(p + size_t(i) * 132); es::simd<float, 1> e = es::exp2(es::simd<float, 1>(float(x[128]) - top)); a += x.template select<HD, 1>(0) * float(e[0]); z += float(x[129]) * float(e[0]); }
        a *= 1.f / z; es::block_store(out + (n * H + h) * HD, a); });
}

// ---- For LFM3.
// x += rmsnorm(y) * norm
inline void add_normed(sycl::queue& q, const float* y, const float* norm, float eps, float* x, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), s = it.get_group(1); const float* row = y + n * K; es::simd<float, 64> z = 0.f; for (int i = 0; i < K; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(row + i); z += a * a; }
        const float f = es::rsqrt(es::reduce<float>(z, std::plus<>()) / K + eps); float* to = x + n * K + s * SUPER;
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> v = es::block_load<float, 64>(row + s * SUPER + i), w = es::block_load<float, 64>(norm + s * SUPER + i), o = es::block_load<float, 64>(to + i); o += v * w * f; es::block_store(to + i, o); }
    });
}
// The short convolution. in: [n][3][K], the parts b, c, x. The products b x of the last RING positions stay in `ring`, so that going back needs no copy of them.
// Then out = c * (sum over the last TAPS positions of ring and weights). w: [TAPS][K], the oldest position first.
constexpr int RING = 1024;
inline void conv_in(sycl::queue& q, const float* in, float* ring, int pos, int K, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t n = it.get_group(0), s = it.get_group(1) * SUPER; const float* b = in + n * 3 * K + s; float* to = ring + ((size_t(pos) + n) % RING) * K + s;
#pragma unroll
        for (int i = 0; i < SUPER; i += 64) { es::simd<float, 64> u = es::block_load<float, 64>(b + i), v = es::block_load<float, 64>(b + 2 * K + i); es::block_store(to + i, es::simd<float, 64>(u * v)); }
    });
}
template <int TAPS> void conv_out(sycl::queue& q, const float* in, const float* ring, const float* w, int pos, int K, int N, float* out) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / SUPER)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int n = it.get_group(0), s = it.get_group(1) * SUPER; es::simd<float, SUPER> a = 0.f;
#pragma unroll
        for (int t = 0; t < TAPS; t++) { const int p = pos + n - (TAPS - 1 - t); if (p >= 0) { es::simd<float, SUPER> u = es::block_load<float, SUPER>(ring + size_t(p % RING) * K + s), v = es::block_load<float, SUPER>(w + size_t(t) * K + s); a += u * v; } }
        es::simd<float, SUPER> c = es::block_load<float, SUPER>(in + (size_t(n) * 3 + 1) * K + s); es::block_store(out + size_t(n) * K + s, es::simd<float, SUPER>(a * c));
    });
}
// Each head's output times the sigmoid of its gate.
template <int HD> void gate_heads(sycl::queue& q, float* x, const float* gate, int H, int N) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(H)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t at = it.get_group(0) * H + it.get_group(1); es::simd<float, 1> g(gate + at), e = es::exp2(es::simd<float, 1>(g * -1.4426950408889634f)); const float f = 1.f / (1.f + float(e[0])); es::simd<float, HD> v = es::block_load<float, HD>(x + at * HD); v *= f; es::block_store(x + at * HD, v);
    });
}
} // namespace b4a::xe
