// Experts of Qwen3.8 Flash Next and its Coder: 2560 -> 640 -> 2560, 10 per token. 640 is no multiple of 256, so the layouts of
// kernels_moe.hpp do not fit. Gate and up are stored like the matrices of mixed_format.hpp; down has a layout of its own, below.
#pragma once
#include "kernels_mixed.hpp"

namespace b4a::wide {
// Down matrices: 16 rows together, in parts of 288 bytes: 16 fp16 scales, then 4 words for each row. IQ4_NL has 32 columns to a part, Q2_0 64.
enum class Down { IQ4_NL = 20, Q2_0 = 42 };
constexpr int PART = 288;
template <Down D> constexpr int cols() { return D == Down::IQ4_NL ? 32 : 64; }
template <class Fn> bool with_down(uint32_t t, Fn&& f) { if (t == 20) f.template operator()<Down::IQ4_NL>(); else if (t == 42) f.template operator()<Down::Q2_0>(); else return false; return true; }
template <Down D> constexpr size_t down_bytes(int N, int K) { return size_t(N / 16) * (K / cols<D>()) * PART; }
template <Down D> void pack_down(const uint8_t* src, uint8_t* dst, int N, int K) {
    const int P = K / cols<D>(); for (int r = 0; r < N; r++) for (int j = 0; j < P; j++, src += 18) { uint8_t* u = dst + (size_t(r / 16) * P + j) * PART; std::memcpy(u + r % 16 * 2, src, 2); const uint8_t* l = src + 2; uint32_t w[4] = {};
        if constexpr (D == Down::IQ4_NL) { auto nib = [&](int k) { return uint32_t(l[k & 15] >> (k < 16 ? 0 : 4) & 15); }; for (int k = 0; k < 16; k++) w[k / 4] |= (nib(2 * k) | nib(2 * k + 1) << 4) << (8 * (k & 3)); }
        else for (int k = 0; k < 64; k++) w[k / 16] |= uint32_t(l[k / 4] >> (2 * (k & 3)) & 3) << (8 * (k & 3) + 2 * (k / 4 & 3));
        for (int k = 0; k < 4; k++) std::memcpy(u + 32 + (k * 16 + r % 16) * 4, w + k, 4); }
}
// Columns 32 h .. 32 h + 31 of a part: the bytes of rows 0-7, then of rows 8-15, each [word][row].
template <Down D, bool LOCAL> B4A_ESIMD void unpack_down(const void* tab, es::simd<uint32_t, 72>& p, int h, es::simd<uint32_t, 128>& v) {
#pragma unroll
    for (int k = 0; k < 8; k++) { U16 x;
        if constexpr (D == Down::IQ4_NL) { U16 b = p.template select<16, 1>(8 + (k >> 1) * 16) >> (16 * (k & 1)), lo = (b & 255) * 2, hi = ((b >> 8) & 255) * 2; es::simd<uint16_t, 16> y = m_look<uint16_t, LOCAL>(tab, lo), z = m_look<uint16_t, LOCAL>(tab, hi); x = es::convert<uint32_t>(y) | (es::convert<uint32_t>(z) << 16); }
        else { U16 b = (p.template select<16, 1>(8 + (h * 2 + (k >> 2)) * 16) >> (2 * (k & 3))) & 0x03030303u; x = ((b | 0x80808080u) - 0x01010101u) ^ 0x80808080u; }
        v.template select<8, 1>(k * 8) = x.template select<8, 1>(0); v.template select<8, 1>(64 + k * 8) = x.template select<8, 1>(8); }
}
B4A_ESIMD F16 scales(es::simd<uint32_t, 72>& p) { es::simd<half, 16> h = p.template select<8, 1>(0).template bit_cast_view<half>(); return es::convert<float>(h); }
// 16 rows by one token, over 32 columns. The matrix unit is given 8 tokens, 7 of them zeros: asked for one alone (dpas<8, 1>) it left
// about half of the sums wrong, and different from run to run.
B4A_ESIMD F16 one(es::simd<uint32_t, 128>& v, es::simd<int8_t, 32> x) {
    es::simd<int, 16> o;
#pragma unroll
    for (int r = 0; r < 2; r++) { es::simd<uint32_t, 64> b = v.template select<64, 1>(r * 64); es::simd<int8_t, 256> y = int8_t(0); y.template select<32, 1>(0) = x; es::simd<int, 64> z = m_dpas(b, y); o.template select<8, 1>(r * 8) = z.template select<8, 1>(0); }
    return es::convert<float>(o);
}

// ---- One token, and only one: for 4 and 8 tokens these launched up to 32,000 short threads a kernel, and that reset the driver of an A770M three
// times (2026-12-21), with the experts in RAM and also with all of them in VRAM. Several tokens go through the grouped kernels below.
// A slot is one of the token's U experts. mid: the values between the two kernels, [slot][FF], with a scale for every 32.
struct Mid { int8_t* q; float* d; };
constexpr es::properties a4{es::alignment<4>};
// 16 rows by token t of x (t < 8), over units u0 .. u1 - 1.
template <MFmt F, bool LOCAL = true> B4A_ESIMD F16 rows_by_one(const void* tab, const uint8_t* w, ActM x, int t, int u0, int u1) {
    static_assert(!MTr<F>::mn); constexpr int W = MTr<F>::words, L = W <= 4 ? 4 : 2; F16 acc = 0.0f; w += size_t(u0) * m_unit<F>();
    for (int u = u0; u < u1; u++, w += m_unit<F>()) { MHead<F> h; h.b = ld<(m_head<F>() + 3) / 4>(w); F16 d = 0, dm = 0; if constexpr (m_dd<F>() > 0) d = h.half16(0);
        for (int a = 0; a < 8; a += L) { es::simd<uint32_t, L * W * 16> pl = m_parts<F, L>(w + m_head<F>(), a); es::simd<float, 1> dx = es::block_load<float, 1>(x.d + (u * 2 + a / 4) * 8 + t, a4);
#pragma unroll
            for (int l = 0; l < L; l++) { const int j = a + l; es::simd<uint32_t, 128> v; F16 f0, f1, m0, m1; m_unpack<F, W, LOCAL>(tab, h, pl.template select<W * 16, 1>(l * W * 16), j, d, dm, v, f0, f1, m0, m1);
                es::simd<int8_t, 32> xv = es::block_load<int8_t, 32>(x.q + (u * 8 + j) * 256 + t * 32, a4);
                if constexpr (MTr<F>::two) { es::simd<int8_t, 32> lo = xv, hi = xv; lo.template select<16, 1>(16) = int8_t(0); hi.template select<16, 1>(0) = int8_t(0); acc += (one(v, lo) * f0 + one(v, hi) * f1) * float(dx[0]); }
                else acc += one(v, xv) * f0 * float(dx[0]); } } }
    return acc;
}
// SiLU(gate) * up. A work-group makes 64 rows of one slot: for each 16 rows and either matrix, 5 threads share the columns.
template <MFmt F, int K, int FF, int U> void gate_up(sycl::queue& q, const uint8_t* const* experts, const int* ids, size_t up_off, ActM x, Mid o, const void* tab) {
    constexpr int TAB = m_table<F>(), Q = 5, WG = 8 * Q, G = FF / 64, C = K / 256 / Q, SLM = TAB + WG * 64; static_assert(K / 256 % Q == 0 && FF % 64 == 0 && WG <= kMaxGroup && SLM <= kMaxSlm);
    q.parallel_for(sycl::nd_range<1>(size_t(U) * G * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), slot = g / G, part = g % G, side = me / (4 * Q), r = me / Q % 4, p = me % Q, t = slot / U; m_load_table<F>(tab, me, WG);
        es::simd<int, 1> id = es::block_load<int, 1>(ids + slot, a4); es::simd<uint32_t, 2> at = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(experts + int(id[0])), a4); const auto* w = reinterpret_cast<const uint8_t*>(uint64_t(uint32_t(at[0])) | uint64_t(uint32_t(at[1])) << 32);
        if (!w) { if (me < 4 * Q && !p && !(r & 1)) es::block_store<float, 1>(o.d + size_t(slot) * (FF / 32) + part * 2 + r / 2, es::simd<float, 1>(0.0f), a4); return; }  // not in VRAM: the CPU computes it (cpu_experts.hpp)
        const ActM mine{x.q + size_t(t / 8) * K * 8, x.d + size_t(t / 8) * (K / 16), nullptr};
        F16 acc = rows_by_one<F>(tab, w + (side ? up_off : 0) + size_t(part * 4 + r) * (K / 256) * m_unit<F>(), mine, t % 8, p * C, (p + 1) * C);
        es::slm_block_store<float, 16>(TAB + me * 64, acc); es::barrier(); if (me >= 4 * Q || p || (r & 1)) return; es::simd<float, 32> v;
#pragma unroll
        for (int h = 0; h < 2; h++) { F16 a = 0.0f, b = 0.0f; for (int i = 0; i < Q; i++) { a += es::slm_block_load<float, 16>(TAB + (me + h * Q + i) * 64); b += es::slm_block_load<float, 16>(TAB + (me + (h + 4) * Q + i) * 64); }
            v.template select<16, 1>(h * 16) = a * b * es::inv(F16(es::exp(F16(-a)) + 1.0f)); }
        const float mx = es::hmax<float>(es::simd<float, 32>(es::abs(v))), inv = mx > 0 ? 127.0f / mx : 0.0f; es::simd<int, 32> z = es::convert<int>(es::rnde<float, 32>(es::simd<float, 32>(v * inv))); const int to = part * 2 + r / 2;
        es::block_store<int8_t, 32>(o.q + size_t(slot) * FF + to * 32, es::simd<int8_t, 32>(es::convert<int8_t>(z)), a4); es::block_store<float, 1>(o.d + size_t(slot) * (FF / 32) + to, es::simd<float, 1>(mx * (1.0f / 127.0f)), a4);
    });
}
// y = the experts' outputs, weighted and added. Two threads per slot share the columns of 16 rows.
template <Down D, int K, int FF, int U> void down(sycl::queue& q, const uint8_t* const* experts, const int* ids, const float* wt, size_t dn_off, Mid x, float* y, const void* tab) {
    constexpr int TAB = D == Down::IQ4_NL ? 512 : 0, TEAM = 2 * U, WG = 2 * TEAM, R = K / 32, P = FF / cols<D>(), SLM = TAB + WG * 64; static_assert(P % 2 == 0 && WG <= kMaxGroup && FF % cols<D>() == 0);
    q.parallel_for(sycl::nd_range<1>(size_t(R) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), t = g / R, r = g % R * 2 + me / TEAM, p = me % TEAM, slot = t * U + p / 2;
        if constexpr (TAB > 0) { if (me < TAB / 256) es::slm_block_store<uint32_t, 64>(me * 256, es::block_load<uint32_t, 64>(static_cast<const uint32_t*>(tab) + me * 64, a4)); es::barrier(); }
        es::simd<int, 1> id = es::block_load<int, 1>(ids + slot, a4); es::simd<uint32_t, 2> at = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(experts + int(id[0])), a4);
        const uint8_t* const here = reinterpret_cast<const uint8_t*>(uint64_t(uint32_t(at[0])) | uint64_t(uint32_t(at[1])) << 32); const uint8_t* w = here + dn_off + size_t(r) * P * PART; const int8_t* xq = x.q + size_t(slot) * FF; const float* xd = x.d + size_t(slot) * (FF / 32); F16 acc = 0.0f;
        const int first = here ? (p & 1) * (P / 2) : 0; if (here) {
#pragma unroll
        for (int i = 0; i < P / 2; i++) { const int j = first + i; es::simd<uint32_t, 72> u = ld<72>(w + j * PART); F16 f = scales(u), s = 0.0f; constexpr int H = cols<D>() / 32;
#pragma unroll
            for (int h = 0; h < H; h++) { es::simd<uint32_t, 128> v; unpack_down<D, true>(tab, u, h, v); es::simd<float, 1> d = es::block_load<float, 1>(xd + j * H + h, a4); s += one(v, es::block_load<int8_t, 32>(xq + (j * H + h) * 32, a4)) * float(d[0]); }
            acc += s * f; } }
        es::simd<float, 1> gain = es::block_load<float, 1>(wt + slot, a4); acc *= float(gain[0]); es::slm_block_store<float, 16>(TAB + me * 64, acc); es::barrier(); if (p) return;
        for (int i = 1; i < TEAM; i++) acc += es::slm_block_load<float, 16>(TAB + (me + i) * 64); es::block_store<float, 16>(y + size_t(t) * K + r * 16, acc, a4);
    });
}

// ---- A prompt. An entry is token * U + slot; the entries are in order of their expert, 16 to a job, the last one repeated as needed.
struct Job { const uint8_t* at; int first, pad; };
B4A_ESIMD Job load_job(const Job* j) { auto w = ld<4>(j); return {reinterpret_cast<const uint8_t*>(uint64_t(uint32_t(w[0])) | uint64_t(uint32_t(w[1])) << 32), int(w[2]), 0}; }
// Copies each entry's token from x to entry order.
template <int K, int U> void collect(sycl::queue& q, const uint32_t* ent, int total, ActM x, ActM o) {
    q.parallel_for(sycl::range<1>(size_t(total / 8) * (K / 256)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
        const size_t g = id[0] / (K / 256); const int u = int(id[0] % (K / 256)); U8 e = ld<8>(ent + g * 8); es::simd<int8_t, 2048> v; es::simd<float, 16> d;
#pragma unroll
        for (int i = 0; i < 8; i++) { const uint32_t t = uint32_t(e[i]) / U; const int8_t* from = x.q + size_t(t / 8) * K * 8 + size_t(u) * 2048 + t % 8 * 32; const float* fd = x.d + size_t(t / 8) * (K / 16) + u * 16 + t % 8;
#pragma unroll
            for (int j = 0; j < 8; j++) v.template select<32, 1>(j * 256 + i * 32) = es::block_load<int8_t, 32>(from + j * 256, a4);
            d.template select<1, 1>(i) = es::block_load<float, 1>(fd, a4); d.template select<1, 1>(8 + i) = es::block_load<float, 1>(fd + 8, a4); }
#pragma unroll
        for (int j = 0; j < 8; j++) es::block_store<int8_t, 256>(o.q + g * K * 8 + size_t(u) * 2048 + j * 256, es::simd<int8_t, 256>(v.template select<256, 1>(j * 256)), a4);
        es::block_store<float, 16>(o.d + g * (K / 16) + u * 16, d, a4);
    });
}
// out: [entry][FF]. A thread makes 16 rows for the 16 entries of a job.
template <MFmt F, int K, int FF> void gate_up_batch(sycl::queue& q, const Job* jobs, int nj, size_t up_off, ActM x, half* out, const void* tab) {
    constexpr int R = FF / 16; static_assert(R <= kMaxGroup); q.parallel_for(sycl::nd_range<1>(size_t(nj) * R, R), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<R * 512>(); const Job j = load_job(jobs + it.get_group_linear_id()); const int r = int(it.get_local_linear_id()); const uint8_t* w = j.at + size_t(r) * (K / 256) * m_unit<F>(); const ActM in{x.q + size_t(j.first) * K, x.d + size_t(j.first) * (K / 128), x.s};  // the gate's values wait in local memory
        { es::simd<float, 256> a = 0.0f; m_product<F, 8, 2, false>(tab, w, in.q, in.d, in.s, size_t(K), 0, K / 256, a);
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<float, 64> b = a.template select<64, 1>(i * 64); b *= es::inv(es::simd<float, 64>(es::exp(es::simd<float, 64>(-b)) + 1.0f)); es::slm_block_store<half, 64>(r * 512 + i * 128, es::simd<half, 64>(es::convert<half>(b))); } }
        es::simd<float, 256> a = 0.0f; m_product<F, 8, 2, false>(tab, w + up_off, in.q, in.d, in.s, size_t(K), 0, K / 256, a);
#pragma unroll
        for (int e = 0; e < 16; e++) { F16 b = a.template select<16, 1>(e * 16) * es::convert<float>(es::slm_block_load<half, 16>(r * 512 + e * 32)); es::block_store<half, 16>(out + size_t(j.first + e) * FF + r * 16, es::simd<half, 16>(es::convert<half>(b)), a4); }
    });
}
// int8 for entries a .. b - 1, both multiples of 8.
template <int FF> void quant_batch(sycl::queue& q, const half* v, int a, int b, ActM o) {
    constexpr int G = FF / 128; q.parallel_for(sycl::nd_range<1>(size_t(b - a) * G * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), e = a + id / G; const int c = int(id % G); float x[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) x[r] = float(blk1(sg, v + e * FF + c * 128 + r * 16)); m_quant<FF, false>(sg, int(sg.get_local_linear_id()), x, e, c, o); });
}
// out: [token * U + slot][K], weighted. A thread makes 64 rows for the 16 entries of a job: with fewer, the kernel would have hundreds of thousands of threads.
template <Down D, int K, int FF> void down_batch(sycl::queue& q, const Job* jobs, int nj, const uint32_t* ent, const float* wt, size_t dn_off, ActM x, half* out, const void* tab) {
    constexpr int G = K / 64, P = FF / cols<D>(), H = cols<D>() / 32; q.parallel_for(sycl::nd_range<1>(size_t(nj) * G, G), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const Job j = load_job(jobs + it.get_group_linear_id()); const int r0 = int(it.get_local_linear_id()) * 4; U16 en = ld<16>(ent + j.first); F16 gain;
#pragma unroll
        for (int e = 0; e < 16; e++) gain.template select<1, 1>(e) = es::block_load<float, 1>(wt + uint32_t(en[e]), a4);
        const int8_t* xq = x.q + size_t(j.first) * FF; const float* xd = x.d + size_t(j.first) * (FF / 128);
        for (int r = r0; r < r0 + 4; r++) { const uint8_t* w = j.at + dn_off + size_t(r) * P * PART; es::simd<float, 256> acc = 0.0f;
            for (int k = 0; k < P; k++) { es::simd<uint32_t, 72> u = ld<72>(w + k * PART); F16 f = scales(u);
#pragma unroll
                for (int h = 0; h < H; h++) { const int c = k * H + h; es::simd<uint32_t, 128> v; unpack_down<D, false>(tab, u, h, v);
#pragma unroll
                    for (int m = 0; m < 2; m++) { es::simd<int8_t, 256> xv = es::block_load<int8_t, 256>(xq + size_t(m) * FF * 8 + c * 256, a4); F8 dx = es::block_load<float, 8>(xd + m * (FF / 16) + c / 4 * 8, a4);
#pragma unroll
                        for (int s = 0; s < 2; s++) { es::simd<int, 64> o = m_dpas(v.template select<64, 1>(s * 64), xv); F8 fs = f.template select<8, 1>(s * 8);
#pragma unroll
                            for (int t = 0; t < 8; t++) acc.template select<8, 1>((m * 8 + t) * 16 + s * 8) += es::convert<float>(es::simd<int, 8>(o.template select<8, 1>(t * 8))) * (fs * float(dx[t])); } } } }
#pragma unroll
            for (int e = 0; e < 16; e++) { F16 b = acc.template select<16, 1>(e * 16) * float(gain[e]); es::block_store<half, 16>(out + size_t(uint32_t(en[e])) * K + r * 16, es::simd<half, 16>(es::convert<half>(b)), a4); } }
    });
}
// Adds up each token's U experts.
template <int K, int U> void sum_batch(sycl::queue& q, const half* v, int n, float* y) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * (K / 8), 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / (K / 128), at = id % (K / 128) * 128; float a[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) a[r] = 0;
        for (int s = 0; s < U; s++) { const auto x = blk<half, 8>(sg, v + (t * U + s) * K + at); _Pragma("unroll") for (int r = 0; r < 8; r++) a[r] += float(x[r]); }
        _Pragma("unroll") for (int r = 0; r < 8; r++) sg.store(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(y + t * K + at + r * 16), a[r]); });
}
// ---- 2 to 8 tokens, grouped by expert, so that every expert is read once, whoever chose it: from system RAM a second reading costs as much as the first.
// Group g works on expert who[g] (-1: no more groups) for all 8 tokens at once; slot[g * 8 + t] says where token t's result goes, -1: not wanted.
template <int U> void plan(sycl::queue& q, int n, const int* ids, int* who, int* slot) {
    const int N = n * U, WG = (N + 15) / 16 * 16; q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int i = int(it.get_local_linear_id()), id = i < N ? ids[i] : -1; int first = i < N; for (int j = 0; j < i && first; j++) if (ids[j] == id) first = 0;
        const int g = sycl::exclusive_scan_over_group(it.get_group(), first, sycl::plus<int>()), all = sycl::reduce_over_group(it.get_group(), first, sycl::plus<int>()); if (i < N && i >= all) who[i] = -1; if (!first) return;
        who[g] = id; for (int t = 0; t < 8; t++) { int at = -1; if (t < n) for (int u = 0; u < U; u++) if (ids[t * U + u] == id) at = t * U + u; slot[g * 8 + t] = at; } });
}
B4A_ESIMD const uint8_t* expert_at(const uint8_t* const* experts, int e) { es::simd<uint32_t, 2> at = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(experts + e), a4); return reinterpret_cast<const uint8_t*>(uint64_t(uint32_t(at[0])) | uint64_t(uint32_t(at[1])) << 32); }
// out: [group][token][FF]. A thread makes 16 rows for 8 tokens.
template <MFmt F, int K, int FF, int U> void gate_up_few(sycl::queue& q, int n, const uint8_t* const* experts, const int* who, size_t up_off, ActM x, half* out, const void* tab) {
    constexpr int R = FF / 16; static_assert(R <= kMaxGroup); q.parallel_for(sycl::nd_range<1>(size_t(n) * U * R, R), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t g = it.get_group_linear_id(); es::simd<int, 1> e = es::block_load<int, 1>(who + g, a4); if (e[0] < 0) return; const int r = int(it.get_local_linear_id()); const uint8_t* w = expert_at(experts, e[0]); if (!w) return; w += size_t(r) * (K / 256) * m_unit<F>();
        es::simd<float, 128> a = 0.0f, b = 0.0f; m_product<F, 8, 1, false>(tab, w, x.q, x.d, x.s, size_t(K), 0, K / 256, a); a *= es::inv(es::simd<float, 128>(es::exp(es::simd<float, 128>(-a)) + 1.0f)); m_product<F, 8, 1, false>(tab, w + up_off, x.q, x.d, x.s, size_t(K), 0, K / 256, b); b *= a;
#pragma unroll
        for (int t = 0; t < 8; t++) es::block_store<half, 16>(out + (g * 8 + t) * FF + r * 16, es::simd<half, 16>(es::convert<half>(es::simd<float, 16>(b.template select<16, 1>(t * 16)))), a4); });
}
// out: [token * U + slot][K], weighted. A thread makes 64 rows for 8 tokens. x: entry = group * 8 + token.
template <Down D, int K, int FF, int U> void down_few(sycl::queue& q, int n, const uint8_t* const* experts, const int* who, const int* slot, const float* wt, size_t dn_off, ActM x, half* out, const void* tab) {
    constexpr int G = K / 64, P = FF / cols<D>(), H = cols<D>() / 32; q.parallel_for(sycl::nd_range<1>(size_t(n) * U * G, G), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t g = it.get_group_linear_id(); es::simd<int, 1> e = es::block_load<int, 1>(who + g, a4); if (e[0] < 0) return; const uint8_t* base = expert_at(experts, e[0]); const int r0 = int(it.get_local_linear_id()) * 4; es::simd<int, 8> to = es::block_load<int, 8>(slot + g * 8, a4);
        if (!base) { for (int t = 0; t < 8; t++) if (const int s = to[t]; s >= 0) es::block_store<half, 64>(out + size_t(s) * K + r0 * 16, es::simd<half, 64>(half(0)), a4); return; } base += dn_off;  // not in VRAM: the CPU computes it
        const int8_t* xq = x.q + g * FF * 8; const float* xd = x.d + g * (FF / 16);
        for (int r = r0; r < r0 + 4; r++) { const uint8_t* w = base + size_t(r) * P * PART; es::simd<float, 128> acc = 0.0f;
            for (int k = 0; k < P; k++) { es::simd<uint32_t, 72> u = ld<72>(w + k * PART); F16 f = scales(u);
#pragma unroll
                for (int h = 0; h < H; h++) { const int c = k * H + h; es::simd<uint32_t, 128> v; unpack_down<D, false>(tab, u, h, v); es::simd<int8_t, 256> xv = es::block_load<int8_t, 256>(xq + c * 256, a4); F8 dx = es::block_load<float, 8>(xd + c / 4 * 8, a4);
#pragma unroll
                    for (int s = 0; s < 2; s++) { es::simd<int, 64> o = m_dpas(v.template select<64, 1>(s * 64), xv); F8 fs = f.template select<8, 1>(s * 8);
#pragma unroll
                        for (int t = 0; t < 8; t++) acc.template select<8, 1>(t * 16 + s * 8) += es::convert<float>(es::simd<int, 8>(o.template select<8, 1>(t * 8))) * (fs * float(dx[t])); } } }
            for (int t = 0; t < 8; t++) { const int s = to[t]; if (s < 0) continue; es::simd<float, 1> gain = es::block_load<float, 1>(wt + s, a4); es::block_store<half, 16>(out + size_t(s) * K + r * 16, es::simd<half, 16>(es::convert<half>(F16(F16(acc.template select<16, 1>(t * 16)) * float(gain[0])))), a4); } } });
}
// The whole of it. who: [n * U], slot: [n * U * 8], hf: [n * U * 8][FF], hq: as many entries, ye: [n * U][K].
struct Few { int *who, *slot; half* hf; ActM hq; half* ye; };
// y[t][N] = W x for a few tokens and a matrix of floats: 8 sub-groups share a row.
template <int K, int T> void route_mv(sycl::queue& q, const float* w, int N, const float* x, float* y) {
    static_assert(K % 512 == 0); constexpr int C = K / 8; q.parallel_for(sycl::nd_range<1>(size_t(N) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const size_t r = it.get_group_linear_id(); const int s = sg.get_group_linear_id(); const float* wr = w + r * K + s * C; float a[T]; _Pragma("unroll") for (int t = 0; t < T; t++) a[t] = 0;
        for (int c = 0; c < C; c += 64) { const auto wv = blk<float, 4>(sg, wr + c); _Pragma("unroll") for (int t = 0; t < T; t++) { const auto xv = blk<float, 4>(sg, x + t * K + s * C + c); _Pragma("unroll") for (int j = 0; j < 4; j++) a[t] = sycl::mad(wv[j], xv[j], a[t]); } }
        _Pragma("unroll") for (int t = 0; t < T; t++) { const float v = sycl::reduce_over_group(it.get_group(), a[t], sycl::plus<float>()); if (it.get_local_linear_id() == 0) y[size_t(t) * N + r] = v; } });
}
} // namespace b4a::wide
